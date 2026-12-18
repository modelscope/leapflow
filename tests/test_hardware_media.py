# Copyright (c) Alibaba, Inc. and its affiliates.
"""Media devices: discovery, the frame protocol, the privacy gate, and the preview lease.

Hermetic by construction. Nothing here opens a camera, a microphone or a display: the
capture path is exercised through a fake frame source, and the enumeration path through
the platform tables with the real binaries absent. That is a requirement rather than a
convenience -- on macOS, opening a capture device raises a system permission dialog, and
a test suite that does so mid-run is worse than the coverage it buys.

Four contracts are load-bearing and each is here because its absence was a real defect
or would be one:

1. A camera read is *not* SAFE. Effect class cannot distinguish a thermometer from a
   webcam, so the declared ``PrivacyTier`` decides -- and before it did, anything that
   could name the device could turn it on.
2. The gate fails closed on absence and on exception, and *before* the transport is
   touched, because touching it is what raises the platform dialog.
3. A frame channel is never sampled into stored history, and a read of one never
   returns bytes.
4. A preview releases the device on silence. A browser tab closing is not an event the
   daemon can observe, so nothing else would ever power the camera down.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from leapflow.hardware.context import (
    Channel,
    ContextProvenance,
    ContextSource,
    Direction,
    Envelope,
    HardwareContext,
    HardwareEffect,
    PrivacyTier,
    Representation,
    TransportRef,
)
from leapflow.hardware.media import MediaDevice, _jpeg_size, enumerate_devices
from leapflow.hardware.providers.media_provider import (
    FRAME_CHANNEL,
    LEVEL_CHANNEL,
    MediaContextProvider,
)
from leapflow.hardware.registry import HardwareRegistry, HardwareSettings
from leapflow.hardware.risk import build_risk_classifier
from leapflow.hardware.tools import HardwareTools
from leapflow.hardware.transport import (
    SIDE_EFFECT_NONE,
    FrameReading,
    FrameTransport,
    Reading,
    TransportError,
    TransportStatus,
    WriteOutcome,
)
from leapflow.hardware.transports.media import MediaTransport
from leapflow.security.actions import ActionDescriptor, ActionKind
from leapflow.security.risk import RiskLevel

# A minimal but structurally valid JPEG: SOI, an SOF0 frame declaring 4x2, then EOI.
# Real bytes rather than a placeholder because the size parser reads the SOF marker,
# and a fake would let a broken parser pass.
_JPEG = (
    b"\xff\xd8"
    b"\xff\xc0\x00\x11\x08\x00\x02\x00\x04\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01"
    b"\xff\xd9"
)


class _FakeFrameSource:
    """A transport that satisfies both ``HardwareTransport`` and ``FrameTransport``."""

    kind = "fake_media"

    def __init__(self) -> None:
        self.opens = 0
        self.closes = 0
        self.grabs = 0

    async def open(self, context: HardwareContext) -> TransportStatus:
        self.opens += 1
        return TransportStatus(connected=True)

    async def close(self) -> TransportStatus:
        self.closes += 1
        return TransportStatus(connected=False)

    async def probe(self) -> TransportStatus:
        return TransportStatus(connected=True)

    async def halt(self) -> TransportStatus:
        return TransportStatus(connected=True, halt_supported=False)

    async def read(self, channel_id: str) -> Reading:
        return Reading(device_id="cam", channel_id=channel_id, value="frame")

    async def write(self, channel_id: str, value: Any) -> WriteOutcome:
        return WriteOutcome(ok=False, side_effect_state=SIDE_EFFECT_NONE, error="read-only")

    async def read_frame(
        self, channel_id: str, *, max_width: int = 0, quality: int = 0
    ) -> FrameReading:
        self.grabs += 1
        return FrameReading(
            device_id="cam", channel_id=channel_id, data=_JPEG,
            width=4, height=2, sequence=self.grabs,
        )


class _PlainTransport(_FakeFrameSource):
    """The same transport without ``read_frame``, to prove the capability check bites."""

    read_frame = None  # type: ignore[assignment]


def _camera_context(*, transport_kind: str = "mock", fps: float = 2.0) -> HardwareContext:
    """A camera declaration.

    The declared transport kind is a *registered* one because admission rule V4 rejects
    a declaration naming a transport it cannot build -- and the tests below then replace
    the built transport with a fake, so which registered kind it names is irrelevant.
    Registering a fake kind in the process-global table instead would change what every
    later test admits.
    """
    return HardwareContext(
        device_id="cam",
        display_name="Fake camera",
        device_class="camera",
        transport=TransportRef(kind=transport_kind),
        channels=(
            Channel(
                channel_id=FRAME_CHANNEL,
                direction=Direction.READ.value,
                quantity="image_frame",
                effect=HardwareEffect.READ.value,
                sample_rate_hz=fps,
                representation=Representation.FRAME.value,
                media_type="image/jpeg",
                privacy=PrivacyTier.ENVIRONMENT.value,
            ),
        ),
        provenance=ContextProvenance(source=ContextSource.DISCOVERED.value),
    )


def _registry(context: HardwareContext, transport: Any, **settings: Any) -> HardwareRegistry:
    """Build a loaded registry whose transport factory returns *transport*."""

    class _Provider:
        kind = "fake"

        def discover(self) -> tuple[HardwareContext, ...]:
            return (context,)

    registry = HardwareRegistry(
        HardwareSettings(enabled=True, **settings), providers=(_Provider(),)
    )
    registry.load()
    # Patched rather than registered in the global table: the table is process-global,
    # and a test that leaked a row into it would change what every later test admits.
    async def _transport(device_id: str) -> Any:
        return transport

    registry.transport = _transport  # type: ignore[method-assign]
    return registry


class _DenyingGate:
    async def evaluate(self, descriptor: ActionDescriptor) -> Any:
        class _Result:
            approved = False
            denial_message = "You did not approve viewing the camera."

        return _Result()


class _RaisingGate:
    async def evaluate(self, descriptor: ActionDescriptor) -> Any:
        raise RuntimeError("gate exploded")


class _AllowingGate:
    def __init__(self) -> None:
        self.seen: list[ActionDescriptor] = []

    async def evaluate(self, descriptor: ActionDescriptor) -> Any:
        self.seen.append(descriptor)

        class _Result:
            approved = True

        return _Result()


# ════════════════════════════════════════════════════════════════
# Declaration: what the media provider produces
# ════════════════════════════════════════════════════════════════


def test_enumerated_device_ids_survive_admission() -> None:
    """A non-ASCII device name must still produce an admissible id.

    ``str.isalnum`` is true for CJK, so a macOS machine reporting "MacBook Pro相机"
    produced an id that looked clean and was rejected by admission rule V2 on every
    startup, with the camera simply absent and no obvious reason.
    """
    device = MediaDevice(
        kind="camera", index=1, name="MacBook Pro相机", spec="1:none", input_format="avfoundation"
    )
    assert device.device_id == "camera_1_macbook_pro"
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789_")
    assert set(device.device_id) <= allowed

    # A name with no ASCII at all still yields a usable, unique id.
    only_cjk = MediaDevice(kind="camera", index=2, name="相机", spec="2:none", input_format="avfoundation")
    assert only_cjk.device_id == "camera_2"
    assert set(only_cjk.device_id) <= allowed


def test_discovery_never_infers_portaudio_identity(monkeypatch) -> None:
    import leapflow.hardware.providers.media_provider as provider
    devices = (MediaDevice("microphone", 4, "Input", ":4", "avfoundation"),
               MediaDevice("camera", 2, "Camera", "2:none", "avfoundation"))
    monkeypatch.setattr(provider, "enumerate_devices", lambda config: devices)
    monkeypatch.setattr(provider, "available_backends", lambda: ())
    ordinary = MediaContextProvider().discover()
    assert all("audio_device" not in context.transport.config for context in ordinary)
    mapping = {devices[0].device_id: {"audio_device": 0, "audio_output_device": 9},
               devices[1].device_id: {"audio_device": 1}}
    selected = MediaContextProvider({"audio_devices": mapping}).discover()
    assert selected[0].transport.config["index"] == 4
    assert selected[0].transport.config["audio_device"] == 0
    assert selected[0].transport.config["audio_output_device"] == 9
    assert "audio_device" not in selected[1].transport.config
    assert selected[0].channels[0].privacy == PrivacyTier.ENVIRONMENT.value
    assert not selected[0].channels[0].is_streaming


def test_linux_uvc_metadata_nodes_are_filtered_without_model_name_rules() -> None:
    from leapflow.hardware.media import _LinuxVideoCandidate, _select_linux_video_candidates

    candidates = (
        _LinuxVideoCandidate(0, 0, "RealSense", "D435IF Depth", "/dev/video0", "depth", "uvcvideo"),
        _LinuxVideoCandidate(1, 1, "RealSense", "D435IF Depth", "/dev/video1", "depth", "uvcvideo"),
        _LinuxVideoCandidate(2, 2, "RealSense", "D435IF Depth", "/dev/video2", "depth", "uvcvideo"),
        _LinuxVideoCandidate(3, 3, "RealSense", "D435IF Depth", "/dev/video3", "depth", "uvcvideo"),
        _LinuxVideoCandidate(4, 0, "RealSense", "D435IF RGB", "/dev/video4", "rgb", "uvcvideo"),
        _LinuxVideoCandidate(5, 1, "RealSense", "D435IF RGB", "/dev/video5", "rgb", "uvcvideo"),
        # An odd-index node without UVC predecessor evidence is a legitimate camera.
        _LinuxVideoCandidate(7, 1, "Board camera", "", "/dev/video7", "board", "tegra-video"),
    )

    devices = _select_linux_video_candidates(candidates)

    assert [device.spec for device in devices] == [
        "/dev/video0",
        "/dev/video2",
        "/dev/video4",
        "/dev/video7",
    ]
    assert devices[0].name == "D435IF Depth stream 0"
    assert devices[1].name == "D435IF Depth stream 2"
    assert devices[2].name == "D435IF RGB"
    assert devices[3].name == "Board camera"


def test_enumeration_opens_nothing_and_tolerates_a_bare_platform(monkeypatch) -> None:
    """Discovery must work with no capture binary and no devices present.

    The provider contract says discovery cannot connect to a device; here it cannot
    even find the tool that would. An empty tuple is the correct answer -- admission
    rejects a channel-less context, and reporting one would blame the user for an
    unsupported platform.
    """
    import sys as _sys

    monkeypatch.setattr("leapflow.hardware.media._ffmpeg_binary", lambda: "")
    monkeypatch.setattr(_sys, "platform", "darwin")
    assert enumerate_devices() == ()
    assert MediaContextProvider({}).discover() == ()


def test_screens_are_excluded_by_default_and_classified_as_personal(monkeypatch) -> None:
    """A display is a different disclosure from a webcam, and is off by default.

    A platform that presents the screen as just another video input would otherwise put
    "stream this person's screen" on the board beside the camera, one click away.
    """
    devices = (
        MediaDevice(kind="camera", index=0, name="Webcam", spec="0:none", input_format="avfoundation"),
        MediaDevice(kind="screen", index=1, name="Capture screen 0", spec="1:none", input_format="avfoundation"),
    )
    import sys as _sys

    monkeypatch.setattr("leapflow.hardware.media._enumerate_darwin", lambda: devices)
    monkeypatch.setitem(
        __import__("leapflow.hardware.media", fromlist=["_ENUMERATORS"])._ENUMERATORS,
        "darwin",
        lambda: devices,
    )
    monkeypatch.setattr(_sys, "platform", "darwin")
    monkeypatch.setattr("leapflow.hardware.media.available_backends", lambda: ("ffmpeg",))

    assert [d.kind for d in enumerate_devices()] == ["camera"]
    assert {d.kind for d in enumerate_devices({"include_screens": True})} == {"camera", "screen"}

    contexts = MediaContextProvider({"include_screens": True}).discover()
    tiers = {c.device_class: c.channels[0].privacy for c in contexts}
    assert tiers["camera"] == PrivacyTier.ENVIRONMENT.value
    assert tiers["screen"] == PrivacyTier.PERSONAL.value


def test_a_frame_channel_is_never_sampled_but_keeps_its_ceiling() -> None:
    """The rate on a media channel is a capture ceiling, not a sampling cadence.

    Read as a cadence it would build a loop appending every JPEG to the raw NDJSON
    segment and asking the downsampler for the mean of an image.
    """
    channel = _camera_context(fps=5.0).channels[0]
    assert channel.is_media is True
    assert channel.is_streaming is False
    assert channel.max_frame_rate_hz == 5.0

    registry = _registry(_camera_context(fps=5.0), _FakeFrameSource(), stream_enabled=True)
    assert registry.stream_sources() == ()

    # And a level channel on the same device *is* an ordinary scalar.
    level = Channel(
        channel_id=LEVEL_CHANNEL,
        quantity="audio_level",
        unit="dBFS",
        sample_rate_hz=1.0,
        envelope=Envelope(declared=True, min_value=-90.0, max_value=0.0),
        privacy=PrivacyTier.ENVIRONMENT.value,
    )
    assert level.is_media is False
    assert level.is_streaming is True


def test_a_writable_frame_channel_is_demoted_with_a_reason() -> None:
    """V9: frames are an observation, and a demotion must be reported, not silent."""
    context = HardwareContext(
        device_id="cam",
        transport=TransportRef(kind="mock"),
        halt_supported=True,
        channels=(
            Channel(
                channel_id=FRAME_CHANNEL,
                direction=Direction.READWRITE.value,
                effect=HardwareEffect.CONFIGURE.value,
                envelope=Envelope(declared=True, min_value=0.0, max_value=1.0),
                representation=Representation.FRAME.value,
                privacy=PrivacyTier.ENVIRONMENT.value,
            ),
        ),
        provenance=ContextProvenance(verified_by="tester"),
    )
    registry = _registry(context, _FakeFrameSource())
    admitted = registry.context("cam")
    assert admitted is not None
    assert admitted.channels[0].is_writable is False
    assert admitted.channels[0].privacy == PrivacyTier.ENVIRONMENT.value, (
        "a demotion revokes one capability; it must not reclassify the value and ungate it"
    )
    assert any(note.rule == "V9" for note in registry.report.notes)


# ════════════════════════════════════════════════════════════════
# The privacy gate
# ════════════════════════════════════════════════════════════════


def test_a_privacy_gated_read_is_not_safe_but_an_ordinary_one_is() -> None:
    """The declared tier decides, so a thermometer is still free to read."""
    registry = _registry(_camera_context(), _FakeFrameSource())
    classifier = build_risk_classifier(registry)

    camera = classifier.assess(
        ActionDescriptor.device(
            kind=ActionKind.DEVICE_READ.value, device_id="cam", channel_id=FRAME_CHANNEL
        )
    )
    assert camera.level is not RiskLevel.SAFE
    assert "privacy_disclosure" in camera.reasons
    assert camera.allow_permanent is False, (
        "a standing, unexpirable grant to observe somebody's room is not consent"
    )

    plain = classifier.assess(
        ActionDescriptor.device(
            kind=ActionKind.DEVICE_READ.value, device_id="cam", channel_id="nonexistent"
        )
    )
    assert plain.level is RiskLevel.SAFE, (
        "an unresolvable read must fail in the transport with a precise error, not at "
        "the gate with a prompt nobody can act on"
    )


@pytest.mark.parametrize(
    "gate,label",
    [(None, "no gate installed"), (_RaisingGate(), "a gate that raises"), (_DenyingGate(), "a denying gate")],
)
def test_a_privacy_gated_read_fails_closed_without_touching_the_device(gate, label) -> None:
    """Every uncertain case denies, and denies *before* the transport is reached.

    The ordering is the point on macOS: opening the device is what raises the system
    permission dialog, so a refused read must never get that far. ``opens == 0`` is the
    assertion that proves it.
    """
    source = _FakeFrameSource()
    registry = _registry(_camera_context(), source)
    tools = HardwareTools(registry, gate=gate, session_id="s1")

    result = asyncio.run(tools.hw_read(device_id="cam", channel_id=FRAME_CHANNEL))

    assert result["ok"] is False, label
    assert result["failure_code"] == "consent_required", label
    assert result["error"], "a refusal must say why, so the caller can act on it"
    assert source.opens == 0, f"{label}: the device was opened despite the refusal"
    assert source.grabs == 0, f"{label}: a frame was captured despite the refusal"


def test_an_approved_read_captures_once_and_leaks_no_bytes() -> None:
    """With consent the read proceeds, and the payload never reaches the tool result.

    Asserted through the tool path, so what is covered is what the *tool* guarantees for
    any transport: the gate was consulted with the declared tier, exactly one capture
    happened, and no image bytes appear in the result. The shape of a frame channel's
    reported value is a transport contract and is asserted directly below, against the
    real ``MediaTransport`` rather than the fake -- asserting it here would only have
    tested the fake's own return value.
    """
    source = _FakeFrameSource()
    gate = _AllowingGate()
    registry = _registry(_camera_context(), source)
    tools = HardwareTools(registry, gate=gate, session_id="s1")

    result = asyncio.run(tools.hw_read(device_id="cam", channel_id=FRAME_CHANNEL))

    assert result["ok"] is True
    assert _JPEG.hex() not in str(result), "raw frame bytes reached a tool result"
    assert _JPEG not in str(result).encode("utf-8", "ignore")

    # The descriptor the gate saw must carry the tier, so the prompt can explain itself.
    assert gate.seen and gate.seen[0].metadata.get("privacy") == PrivacyTier.ENVIRONMENT.value
    assert gate.seen[0].kind == ActionKind.DEVICE_READ.value


def test_reading_a_frame_channel_reports_metadata_instead_of_the_image() -> None:
    """``MediaTransport.read`` answers identity and size, never bytes.

    A ``Reading`` is appended to raw NDJSON segments and handed to models, so a few
    hundred kilobytes of JPEG in one is a cost with no benefit. Bytes are available only
    through ``read_frame``, which the preview path uses.

    Exercised against the real transport with a fake *grabber* injected, so the code
    under test is the transport's own read path and no device is opened.
    """
    transport = MediaTransport(
        {"kind": "camera", "index": 0, "spec": "0:none", "input_format": "avfoundation"}
    )

    class _Grabber:
        async def start(self) -> None:
            return None

        async def grab(self) -> tuple[bytes, int, int]:
            return _JPEG, 4, 2

        async def stop(self) -> None:
            return None

    async def _run() -> None:
        await transport.open(_camera_context())
        transport._grabber = _Grabber()  # noqa: SLF001 - injecting the capture backend

        reading = await transport.read(FRAME_CHANNEL)
        assert str(reading.value).startswith("frame:")
        assert "4x2" in str(reading.value)
        assert _JPEG not in str(reading.to_dict()).encode("utf-8", "ignore")

        # And the bytes are reachable, but only through the frame protocol.
        frame = await transport.read_frame(FRAME_CHANNEL)
        assert frame.data == _JPEG
        assert (frame.width, frame.height) == (4, 2)
        await transport.close()

    asyncio.run(_run())


# ════════════════════════════════════════════════════════════════
# The preview lease
# ════════════════════════════════════════════════════════════════


def test_the_declared_ceiling_caps_how_often_the_device_is_asked() -> None:
    """Several viewers, or one over-eager page, must cost what a single viewer costs."""
    source = _FakeFrameSource()
    registry = _registry(_camera_context(fps=2.0), source)

    async def _run() -> None:
        broker = registry.preview_broker
        for _ in range(5):
            frame = await broker.frame("cam", FRAME_CHANNEL)
            assert frame.data == _JPEG
        assert source.grabs == 1, "the 2 Hz ceiling did not collapse five rapid requests"
        assert broker.active()[0]["frames_served"] == 5
        await broker.close()

    asyncio.run(_run())


def test_a_preview_releases_the_device_when_nobody_is_watching() -> None:
    """A browser tab closing is not an event the daemon can observe.

    So the lease expires on silence, and dropping the transport is what actually powers
    the device down -- the registry caches it, so without that the camera stays claimed
    for the life of the process.
    """
    source = _FakeFrameSource()
    registry = _registry(_camera_context(), source, preview_idle_timeout_s=1.0)
    dropped: list[str] = []

    async def _drop(device_id: str) -> None:
        dropped.append(device_id)
        await source.close()

    registry.drop_transport = _drop  # type: ignore[method-assign]

    async def _run() -> None:
        broker = registry.preview_broker
        await broker.frame("cam", FRAME_CHANNEL)
        assert broker.active(), "the lease was not opened"
        await asyncio.sleep(3.5)
        assert broker.active() == (), "the idle lease was never swept"
        assert dropped == ["cam"], "the transport was not dropped, so the device stays claimed"
        assert source.closes >= 1

    asyncio.run(_run())


def test_explicit_preview_release_only_closes_the_last_viewer() -> None:
    """Closing one browser panel cannot turn off a camera another panel still owns."""
    source = _FakeFrameSource()
    registry = _registry(_camera_context(), source)
    dropped: list[str] = []

    async def _drop(device_id: str) -> None:
        dropped.append(device_id)
        await source.close()

    registry.drop_transport = _drop  # type: ignore[method-assign]

    async def _run() -> None:
        broker = registry.preview_broker
        await broker.frame("cam", FRAME_CHANNEL, viewer_id="board-a")
        await broker.frame("cam", FRAME_CHANNEL, viewer_id="board-b")
        first = await broker.release("cam", FRAME_CHANNEL, viewer_id="board-a")
        assert first == {"released": False, "active_viewers": 1}
        assert dropped == []
        final = await broker.release("cam", FRAME_CHANNEL, viewer_id="board-b")
        assert final == {"released": True, "active_viewers": 0}

    asyncio.run(_run())
    assert dropped == ["cam"]
    assert source.closes == 1


def test_a_preview_stream_releases_its_own_viewer_when_closed() -> None:
    """Closing a daemon stream is an immediate hardware release, not an idle timeout."""
    source = _FakeFrameSource()
    registry = _registry(_camera_context(), source)
    dropped: list[str] = []

    async def _drop(device_id: str) -> None:
        dropped.append(device_id)
        await source.close()

    registry.drop_transport = _drop  # type: ignore[method-assign]

    async def _run() -> None:
        stream = registry.preview_broker.stream("cam", FRAME_CHANNEL, viewer_id="board")
        frame = await anext(stream)
        assert frame.data == _JPEG
        await stream.aclose()

    asyncio.run(_run())
    assert dropped == ["cam"]


@pytest.mark.parametrize("other_viewer", [False, True])
def test_releasing_a_stream_prevents_it_reopening_a_retired_lease(other_viewer: bool) -> None:
    """The RPC release must stop future capture, even before the old socket notices EOF."""
    registry = _registry(_camera_context(fps=60.0), _FakeFrameSource())

    async def run() -> None:
        broker = registry.preview_broker
        stream = broker.stream("cam", FRAME_CHANNEL, viewer_id="board")
        await anext(stream)
        if other_viewer:
            await broker.frame("cam", FRAME_CHANNEL, viewer_id="other")
        released = await broker.release("cam", FRAME_CHANNEL, viewer_id="board")
        assert released["active_viewers"] == int(other_viewer)
        # A new viewer can reuse the id before the old stream reaches its finally block.
        reopened = broker.stream("cam", FRAME_CHANNEL, viewer_id="board")
        await anext(reopened)
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
        assert broker.active()[0]["viewers"] == 1 + int(other_viewer)
        await stream.aclose()
        await reopened.aclose()
        if other_viewer:
            assert broker.active()[0]["viewers"] == 1
            await broker.release("cam", FRAME_CHANNEL, viewer_id="other")
        assert not broker.active()
        await broker.close()

    asyncio.run(run())


def test_stream_waiting_on_the_channel_lock_cannot_reopen_after_release(monkeypatch) -> None:
    """A queued frame must recheck its stop event after acquiring the release lock."""
    registry = _registry(_camera_context(fps=60.0), _FakeFrameSource())

    async def run() -> None:
        broker = registry.preview_broker
        stream = broker.stream("cam", FRAME_CHANNEL, viewer_id="board")
        await anext(stream)
        entering = asyncio.Event()
        original = broker._frame  # noqa: SLF001 - synchronize the real lock boundary

        async def tracked(*args: Any, **kwargs: Any) -> FrameReading | None:
            entering.set()
            return await original(*args, **kwargs)

        monkeypatch.setattr(broker, "_frame", tracked)
        lock = broker._locks[("cam", FRAME_CHANNEL)]  # noqa: SLF001
        await lock.acquire()
        try:
            releasing = asyncio.create_task(broker.release("cam", FRAME_CHANNEL, viewer_id="board"))
            await asyncio.sleep(0)
            pending = asyncio.create_task(anext(stream))
            await asyncio.wait_for(entering.wait(), timeout=1.0)
        finally:
            lock.release()
        assert (await releasing)["released"] is True
        with pytest.raises(StopAsyncIteration):
            await pending
        assert not broker.active()
        await stream.aclose()
        await broker.close()

    asyncio.run(run())


def test_a_transport_without_read_frame_is_refused_with_a_reason() -> None:
    """The capability check admission cannot make, made at the only honest moment.

    Building a transport is what reveals whether it implements the frame protocol, and
    admission must not build one -- so this is caught on first preview, with a message
    naming the mismatch rather than an AttributeError.
    """
    registry = _registry(_camera_context(transport_kind="mock"), _PlainTransport())

    async def _run() -> None:
        with pytest.raises(TransportError) as excinfo:
            await registry.preview_broker.frame("cam", FRAME_CHANNEL)
        assert excinfo.value.failure_code == "transport_not_frame_capable"
        assert "cannot produce frames" in str(excinfo.value)

    asyncio.run(_run())


def test_a_non_media_channel_cannot_be_previewed() -> None:
    """Previewing a thermometer is a caller error, reported as one."""
    context = HardwareContext(
        device_id="cam",
        transport=TransportRef(kind="mock"),
        channels=(Channel(channel_id="temperature", quantity="temperature", unit="degC"),),
        provenance=ContextProvenance(verified_by="tester"),
    )
    registry = _registry(context, _FakeFrameSource())

    async def _run() -> None:
        with pytest.raises(TransportError) as excinfo:
            await registry.preview_broker.frame("cam", "temperature")
        assert excinfo.value.failure_code == "channel_not_previewable"

    asyncio.run(_run())


# ════════════════════════════════════════════════════════════════
# Daemon preview stream contract
# ════════════════════════════════════════════════════════════════


def test_daemon_preview_stream_reports_latest_metadata_and_release_status() -> None:
    """The persistent daemon stream carries bytes outside normal reading payloads."""
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService

    source = _FakeFrameSource()
    registry = _registry(_camera_context(), source)
    context = SimpleNamespace(
        _hardware_registry=registry,
        _approval_orchestrator=_AllowingGate(),
    )
    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100))
    service._ctx = context  # noqa: SLF001 - inject the daemon runtime boundary

    async def _run() -> None:
        stream = service.hardware_preview_stream("cam", FRAME_CHANNEL, viewer_id="board")
        chunk = await anext(stream)
        assert chunk.event_type == "frame"
        assert chunk.metadata is not None
        assert chunk.metadata["viewer_id"] == "board"
        assert chunk.metadata["data_b64"]
        assert "data" not in {key for key in chunk.metadata if key != "data_b64"}
        status = await service.hardware_preview_status()
        assert status["ok"] is True
        assert status["active"][0]["viewers"] == 1
        released = await service.hardware_preview_release("cam", FRAME_CHANNEL, "board")
        assert released["released"] is True
        await stream.aclose()

    asyncio.run(_run())


@pytest.mark.parametrize("other_viewer", [False, True])
@pytest.mark.parametrize("cancel_pending", [False, True])
def test_daemon_preview_stream_closes_broker_before_returning(
    other_viewer: bool, cancel_pending: bool
) -> None:
    """Closing the relay owns its nested generator, without waiting for GC or idle sweep."""
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService

    source = _FakeFrameSource()
    registry = _registry(_camera_context(), source)
    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100))
    service._ctx = SimpleNamespace(  # noqa: SLF001 - inject the real runtime boundary
        _hardware_registry=registry, _approval_orchestrator=_AllowingGate()
    )
    dropped: list[str] = []

    async def drop(device_id: str) -> None:
        dropped.append(device_id)
        await source.close()

    registry.drop_transport = drop  # type: ignore[method-assign]

    async def run() -> None:
        broker = registry.preview_broker
        if other_viewer:
            await broker.frame("cam", FRAME_CHANNEL, viewer_id="other")
        stream = service.hardware_preview_stream("cam", FRAME_CHANNEL, viewer_id="board")
        await anext(stream)
        if cancel_pending:
            pending = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        await stream.aclose()
        # Assert before giving deferred async-generator finalizers an event-loop turn.
        active = broker.active()
        assert len(active) == int(other_viewer)
        if other_viewer:
            assert active[0]["viewers"] == 1
            assert not dropped
            assert (await broker.frame("cam", FRAME_CHANNEL, viewer_id="other")).data == _JPEG
            await broker.release("cam", FRAME_CHANNEL, viewer_id="other")
        assert dropped == ["cam"]
        assert not broker.active()
        await broker.close()

    asyncio.run(run())


# ════════════════════════════════════════════════════════════════
# Transport contracts the conformance suite cannot cover
# ════════════════════════════════════════════════════════════════


def test_a_metadata_read_releases_the_capture_it_started(monkeypatch) -> None:
    """A read with no preview lease behind it must not leave the camera powered.

    This is the one path that bypassed the lease: ``transport.read`` on a frame channel
    started a capture only ``close``/``halt`` could stop, so a single ``hw_read`` left the
    indicator light on for the life of the daemon -- owned by nobody, swept by nothing.
    A capture a *preview* owns must survive the same read, which is the second half here.
    """
    from leapflow.hardware.providers.media_provider import FRAME_CHANNEL as _FRAME

    grabbers: list[_CountingGrabber] = []

    def _build(device: Any, **kwargs: Any) -> "_CountingGrabber":
        grabber = _CountingGrabber()
        grabbers.append(grabber)
        return grabber

    monkeypatch.setattr("leapflow.hardware.transports.media.build_grabber", _build)
    transport = MediaTransport(
        {"kind": "camera", "index": 0, "spec": "0:none", "input_format": "avfoundation"}
    )

    async def _run() -> None:
        await transport.open(_camera_context())

        reading = await transport.read(_FRAME)
        assert str(reading.value).startswith("frame:")
        assert transport._grabber is None, "an unleased read left the device claimed"  # noqa: SLF001
        assert grabbers[0].stopped == 1, "the capture it started was never stopped"

        # A preview owns this one, so the same read must leave it running.
        await transport.read_frame(_FRAME)
        assert transport._grabber is not None  # noqa: SLF001
        await transport.read(_FRAME)
        assert transport._grabber is not None, (  # noqa: SLF001
            "a metadata read stopped a capture the preview lease owns"
        )
        assert grabbers[1].stopped == 0

        await transport.close()
        assert grabbers[1].stopped == 1, "close must release the preview's capture"

    asyncio.run(_run())


class _CountingGrabber:
    """A capture backend that records start/stop, so ownership is observable."""

    backend = "fake"

    def __init__(self) -> None:
        self.started = 0
        self.stopped = 0

    async def start(self) -> None:
        self.started += 1

    async def grab(self) -> tuple[bytes, int, int]:
        return _JPEG, 4, 2

    async def stop(self) -> None:
        self.stopped += 1


class _StampedGrabber:
    """A latest-frame grabber whose capture stamp advances every *every* grabs."""

    backend = "fake"

    def __init__(self, every: int = 1_000_000) -> None:
        self.every = every
        self.grabs = 0
        self.captured_monotonic = 100.0
        self.captured_at = 1.0

    async def start(self) -> None:
        return None

    async def grab(self) -> tuple[bytes, int, int]:
        self.grabs += 1
        if self.grabs % self.every == 0:
            self.captured_monotonic += 0.1
        return _JPEG, 4, 2

    async def stop(self) -> None:
        return None


def _media_transport() -> MediaTransport:
    return MediaTransport(
        {"kind": "camera", "index": 0, "spec": "0:none", "input_format": "avfoundation"}
    )


def test_frame_sequence_counts_captures_not_reads(monkeypatch) -> None:
    """Two viewers reading the same grabber frame must see the same sequence.

    Counting reads made ``min_sequence`` meaningless: a second viewer's read of the
    frame the first already saw looked "newer" by number while carrying old pixels.
    """
    grabber = _StampedGrabber()
    monkeypatch.setattr("leapflow.hardware.transports.media.build_grabber", lambda *a, **k: grabber)
    transport = _media_transport()

    async def _run() -> None:
        await transport.open(_camera_context())
        first = await transport.read_frame(FRAME_CHANNEL)
        again = await transport.read_frame(FRAME_CHANNEL)
        assert first.sequence == again.sequence == 1
        grabber.captured_monotonic += 0.1
        newer = await transport.read_frame(FRAME_CHANNEL)
        assert newer.sequence == 2
        assert newer.monotonic_at == grabber.captured_monotonic
        status = await transport.probe()
        assert status.metadata["frame_capabilities"]["planes"] == ["color"]
        assert status.metadata["frame_sequence"] == 2
        pump = status.metadata["frame_hub"]
        assert pump["running"] is True and pump["sequence"] == 2
        assert pump["frame_age_ms"] is not None, "the health tracker judges a UVC pump too"
        await transport.close()
        assert (await transport.probe()).metadata["frame_hub"] == {}, "closed: nothing to judge"

    asyncio.run(_run())


def test_freshness_bounds_wait_for_a_newer_capture(monkeypatch) -> None:
    """``min_sequence`` / ``after_monotonic`` wait for the next capture, not the cached one."""
    grabber = _StampedGrabber(every=3)
    monkeypatch.setattr("leapflow.hardware.transports.media.build_grabber", lambda *a, **k: grabber)
    transport = _media_transport()

    async def _run() -> None:
        await transport.open(_camera_context())
        first = await transport.read_frame(FRAME_CHANNEL)
        fresh = await transport.read_frame(FRAME_CHANNEL, min_sequence=first.sequence + 1)
        assert fresh.sequence == first.sequence + 1
        after = await transport.read_frame(FRAME_CHANNEL, after_monotonic=fresh.monotonic_at)
        assert after.monotonic_at > fresh.monotonic_at
        await transport.close()

    asyncio.run(_run())


def test_an_unsatisfiable_freshness_bound_times_out_typed(monkeypatch) -> None:
    grabber = _StampedGrabber()
    monkeypatch.setattr("leapflow.hardware.transports.media.build_grabber", lambda *a, **k: grabber)
    monkeypatch.setattr("leapflow.hardware.transports.media._FRESH_TIMEOUT_S", 0.05)
    transport = MediaTransport(
        {"kind": "camera", "spec": "0:none", "input_format": "avfoundation", "fps": 100}
    )

    async def _run() -> None:
        await transport.open(_camera_context())
        with pytest.raises(TransportError) as excinfo:
            await transport.read_frame(FRAME_CHANNEL, min_sequence=5)
        assert excinfo.value.failure_code == "frame_timeout"
        await transport.close()

    asyncio.run(_run())


def test_usb_exclusion_drops_driver_owned_video_nodes(monkeypatch, tmp_path: Path) -> None:
    """A depth camera's UVC endpoints are not offered as generic cameras when excluded."""
    from leapflow.hardware import media as media_module

    usb = tmp_path / "devices" / "usb2" / "2-1.1"
    node = usb / "2-1.1:1.0" / "video4linux" / "video0"
    node.mkdir(parents=True)
    (usb / "idVendor").write_text("8086\n")
    (usb / "idProduct").write_text("0B3A\n")
    (node / "name").write_text("Intel RealSense\n")
    (node / "index").write_text("0\n")
    v4l = tmp_path / "class"
    v4l.mkdir()
    (v4l / "video0").symlink_to(node)
    dev = tmp_path / "dev"
    dev.mkdir()
    (dev / "video0").write_text("")

    found = media_module._linux_video_devices(v4l, dev)  # noqa: SLF001
    assert [device.usb_id for device in found] == ["8086:0b3a"]

    webcam = MediaDevice(
        kind="camera", index=2, name="Webcam", spec="/dev/video2", input_format="v4l2",
        usb_id="046d:0825",
    )
    monkeypatch.setitem(media_module._ENUMERATORS, "linux", lambda: (*found, webcam))
    monkeypatch.setattr("sys.platform", "linux")
    assert len(enumerate_devices()) == 2
    assert [d.name for d in enumerate_devices({"exclude_usb": "8086"})] == ["Webcam"]
    assert [d.name for d in enumerate_devices({"exclude_usb": ["8086:0b3a"]})] == ["Webcam"]
    assert len(enumerate_devices({"exclude_usb": "8086:0b5b, 1234"})) == 2


def test_a_frame_read_is_serialised_on_the_devices_io_lock() -> None:
    """A frame read must take the same lock a scalar read, a write and sampling take.

    ``MediaTransport`` holds an internal lock of its own, which is why the absence of this
    was invisible in tree -- but a third-party ``FrameTransport`` sharing a bus with a
    scalar channel had no such protection, and a shared bus is a single conversation.

    Asserted as "the lock was held *at the moment* ``read_frame`` ran". Merely counting
    acquisitions is not enough: ``_release`` already takes this lock to drop the transport,
    so a count-based assertion passes with the frame read still unguarded -- which is
    exactly what the first version of this test did.
    """
    depth = {"held": 0}

    class _DepthRecordingSource(_FakeFrameSource):
        """Records how deep the device's I/O lock was when the frame was demanded."""

        def __init__(self) -> None:
            super().__init__()
            self.depth_during_read = -1

        async def read_frame(
            self, channel_id: str, *, max_width: int = 0, quality: int = 0
        ) -> FrameReading:
            self.depth_during_read = depth["held"]
            return await super().read_frame(channel_id, max_width=max_width, quality=quality)

    source = _DepthRecordingSource()
    registry = _registry(_camera_context(), source)
    real_device_io = registry.device_io

    class _Tracking:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        async def __aenter__(self) -> Any:
            depth["held"] += 1
            return await self._inner.__aenter__()

        async def __aexit__(self, *exc: object) -> Any:
            depth["held"] -= 1
            return await self._inner.__aexit__(*exc)

    registry.device_io = lambda device_id: _Tracking(real_device_io(device_id))  # type: ignore[method-assign]

    async def _run() -> None:
        await registry.preview_broker.frame("cam", FRAME_CHANNEL, viewer_id="board")
        await registry.preview_broker.close()

    asyncio.run(_run())

    assert source.depth_during_read == 1, (
        "read_frame ran outside the device's I/O lock, so a shared bus is unprotected"
    )
    assert depth["held"] == 0, "the device's I/O lock was not released"


def test_the_device_view_reports_a_live_preview_without_building_a_broker() -> None:
    """``opened`` cannot say a camera is capturing; only the lease can.

    A media transport reports ``connected`` once its declaration is bound, deliberately
    before any capture, so the Connection stat looks identical whether the light is on or
    off. The view must therefore carry the lease -- and reading it must not *create* the
    broker, because a broker that exists starts a sweeper task.
    """
    from leapflow.hardware.observability import build_device_view

    source = _FakeFrameSource()
    registry = _registry(_camera_context(), source)

    # Nothing has previewed yet: no lease, and no broker brought into being by asking.
    assert registry.active_previews() == ()
    assert registry._preview_broker is None  # noqa: SLF001 - the point of the assertion
    idle = build_device_view(registry, "cam")
    assert idle["previews"][0]["active"] is False
    assert idle["previews"][0]["viewers"] == 0
    assert registry._preview_broker is None, (  # noqa: SLF001
        "an observability read built a broker, and with it a sweeper task"
    )

    async def _run() -> None:
        await registry.preview_broker.frame("cam", FRAME_CHANNEL, viewer_id="board")
        live = build_device_view(registry, "cam")
        preview = live["previews"][0]
        assert preview["active"] is True
        assert preview["viewers"] == 1
        assert preview["frames_served"] == 1
        await registry.preview_broker.close()

    asyncio.run(_run())


def test_a_preview_names_its_render_mode_by_declared_representation() -> None:
    """The render mode is the declared representation, not a device class.

    It used to be reported as ``camera``/``microphone``, which named classes the protocol
    deliberately never branches on: a level source that was not a microphone arrived at the
    browser labelled one, and the client keyed its picture-vs-meter choice on that label.
    A frame source that is not a camera -- a thermal array, a line-scan sensor -- has to
    render as a picture on the strength of its declaration alone.
    """
    from leapflow.hardware.context import Representation
    from leapflow.hardware.observability import build_device_view

    frame_view = build_device_view(_registry(_camera_context(), _FakeFrameSource()), "cam")
    preview = frame_view["previews"][0]
    assert preview["representation"] == Representation.FRAME.value
    assert "kind" not in preview, "the device-class field must be gone, not merely unused"
    # No *value* may be a bare device class. Checked on exact values rather than a substring
    # search: the label legitimately carries the device's display name ("Fake camera"), and
    # a substring test would forbid calling a camera a camera where a human reads it.
    assert not {"camera", "microphone"} & {v for v in preview.values() if isinstance(v, str)}, (
        "a device class leaked back into the render-mode contract"
    )

    # The same builder, a privacy-gated scalar: a meter, declared rather than guessed.
    level = HardwareContext(
        device_id="probe",
        display_name="Line probe",
        device_class="instrument",
        transport=TransportRef(kind="mock"),
        channels=(Channel(
            channel_id=LEVEL_CHANNEL,
            direction=Direction.READ.value,
            quantity="audio_level",
            unit="dBFS",
            effect=HardwareEffect.READ.value,
            envelope=Envelope(declared=True, min_value=-90.0, max_value=0.0),
            privacy=PrivacyTier.ENVIRONMENT.value,
            representation=Representation.SCALAR.value,
        ),),
        provenance=ContextProvenance(source=ContextSource.DISCOVERED.value),
    )
    scalar_view = build_device_view(_registry(level, _FakeFrameSource()), "probe")
    assert scalar_view["previews"][0]["representation"] == Representation.SCALAR.value


def test_the_media_transport_satisfies_the_frame_protocol_and_refuses_writes() -> None:
    """Read-only, and provably so: the call never reaches a device.

    ``SIDE_EFFECT_NONE`` rather than UNKNOWN matters -- an uncertain verdict would make
    recovery block replaying every later action over a call that never happened.
    """
    transport = MediaTransport({"kind": "camera", "index": 0, "spec": "0:none", "input_format": "avfoundation"})
    assert isinstance(transport, FrameTransport)

    outcome = asyncio.run(transport.write(FRAME_CHANNEL, 1))
    assert outcome.ok is False
    assert outcome.side_effect_state == SIDE_EFFECT_NONE
    assert outcome.failure_code == "media_channel_read_only"
    assert outcome.error


def test_operating_before_open_raises_rather_than_capturing() -> None:
    """A transport that captured before being opened would bypass the gate's ordering."""
    transport = MediaTransport({"kind": "camera", "spec": "0:none", "input_format": "avfoundation"})
    with pytest.raises(TransportError) as excinfo:
        asyncio.run(transport.read_frame(FRAME_CHANNEL))
    assert excinfo.value.failure_code == "transport_not_open"


def test_frame_dimensions_are_read_from_the_bytes_not_assumed() -> None:
    """The scaler rounds height to an even number, so the request is not the result.

    Reporting the requested width as the actual one would mislabel every frame.
    """
    assert _jpeg_size(_JPEG) == (4, 2)
    assert _jpeg_size(b"\xff\xd8\xff\xd9") is None, "a frame with no SOF marker has no size"


def test_frame_metadata_excludes_the_payload() -> None:
    """The only form that may reach a tool result, a log line, or a JSON-RPC reply."""
    frame = FrameReading(device_id="cam", channel_id=FRAME_CHANNEL, data=_JPEG, width=4, height=2)
    metadata = frame.to_metadata()
    assert metadata["size_bytes"] == len(_JPEG)
    assert "data" not in metadata
    assert _JPEG not in repr(metadata).encode("utf-8", "ignore")


# ── Capture device rate negotiation ─────────────────────────────────────────
#
# A capture device negotiates its rate when it is *opened*, so the rate is an input
# option. Passing only the output rate left avfoundation asking for its default 29.97,
# which real webcams reject -- they offer exactly 15 and 30 -- and the refusal surfaces as
# "Input/output error", a message that reads like a permission problem. Every preview on a
# real Mac failed, and the diagnosis went to System Settings for a bug in argv.


def test_the_device_rate_is_an_input_option() -> None:
    from leapflow.hardware.media import FfmpegFrameGrabber, MediaDevice

    device = MediaDevice(
        kind="camera", index=0, name="Cam", spec="0:none",
        input_format="avfoundation", device_class="camera",
    )
    command = FfmpegFrameGrabber(device, max_width=640, quality=70, fps=2.0)._command()

    assert "-framerate" in command, "without this the device picks 29.97 and refuses"
    assert command.index("-framerate") < command.index("-i"), (
        "an input option must precede -i, or it configures the output instead of the device"
    )
    # The preview ceiling is not a device mode. 2 fps is what the *broker* enforces; asking
    # a camera to open at 2 fps fails the same way the default did.
    assert command[command.index("-framerate") + 1] != "2"
    assert "-vf" in command and "fps=2" in command[command.index("-vf") + 1], (
        "preview cadence must be applied after opening the source device"
    )
    assert "-fflags" in command and "nobuffer" in command, (
        "latest-frame capture must ask ffmpeg to avoid an input backlog"
    )


def test_frame_sync_option_matches_the_installed_ffmpeg_release() -> None:
    """JetPack 6's distro FFmpeg 4.4 rejects ``-fps_mode``; capture must not die on argv."""
    from leapflow.hardware.media import FfmpegFrameGrabber, _sync_option_for_version

    assert _sync_option_for_version("ffmpeg version 4.4.2-1ubuntu0.1 Copyright") == "-vsync"
    assert _sync_option_for_version("ffmpeg version 5.0.3") == "-vsync"
    assert _sync_option_for_version("ffmpeg version 5.1 Copyright") == "-fps_mode"
    assert _sync_option_for_version("ffmpeg version n7.1.1") == "-fps_mode"
    assert _sync_option_for_version("ffmpeg version N-118000-gabcdef") == "-fps_mode"
    assert _sync_option_for_version("") == "-fps_mode"

    device = MediaDevice(
        kind="camera", index=0, name="Cam", spec="/dev/video4", input_format="v4l2"
    )
    grabber = FfmpegFrameGrabber(device, max_width=640, quality=70, fps=2.0)
    grabber._sync_option = "-vsync"  # noqa: SLF001 - the value start() probes on a 4.4 board
    command = grabber._command()  # noqa: SLF001 - argv is the contract under test

    assert "-fps_mode" not in command
    assert command[command.index("-vsync") + 1] == "passthrough"


def test_a_device_held_by_another_process_is_a_typed_busy_failure_naming_the_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EBUSY is contention, not a broken camera: the answer must say who holds it."""
    from leapflow.hardware import media as media_module
    from leapflow.hardware.media import FfmpegFrameGrabber, _device_holders

    owner = tmp_path / "57234"
    (owner / "fd").mkdir(parents=True)
    (owner / "fd" / "7").symlink_to("/dev/video4")
    (owner / "comm").write_text("realsense2_came\n", encoding="utf-8")
    bystander = tmp_path / "100"
    (bystander / "fd").mkdir(parents=True)
    (bystander / "fd" / "0").symlink_to("/dev/null")
    (bystander / "comm").write_text("bash\n", encoding="utf-8")
    (tmp_path / "self").mkdir()

    assert _device_holders("/dev/video4", proc_root=str(tmp_path)) == ["realsense2_came (pid 57234)"]
    assert _device_holders("0", proc_root=str(tmp_path)) == []  # avfoundation index, not a node

    monkeypatch.setattr(media_module, "_device_holders", lambda spec: ["realsense2_came (pid 57234)"])
    device = MediaDevice(kind="camera", index=0, name="Cam", spec="/dev/video4", input_format="v4l2")
    grabber = FfmpegFrameGrabber(device, max_width=640, quality=70, fps=2.0)

    busy = grabber._ended_error(": /dev/video4: Device or resource busy")  # noqa: SLF001
    # On the board, uvcvideo answers a second opener of some RealSense nodes with EIO.
    contended = grabber._ended_error(": /dev/video2: Input/output error")  # noqa: SLF001
    other = grabber._ended_error(": Invalid data found when processing input")  # noqa: SLF001

    assert busy.failure_code == "device_busy"
    assert "realsense2_came (pid 57234)" in str(busy)
    assert "ros2" in str(busy)
    assert contended.failure_code == "device_busy"
    assert other.failure_code == "capture_stream_ended"

    # Without a holder, EIO is an unplugged or failing camera, not contention.
    monkeypatch.setattr(media_module, "_device_holders", lambda spec: [])
    unplugged = grabber._ended_error(": /dev/video2: Input/output error")  # noqa: SLF001
    assert unplugged.failure_code == "capture_stream_ended"


def test_a_refused_rate_is_learned_from_the_devices_own_answer() -> None:
    """ffmpeg prints the modes it *does* have. That is a capability answer, not a failure."""
    from leapflow.hardware.media import _supported_rate

    refusal = (
        ": [avfoundation] Selected framerate (29.970030) is not supported by the device. | "
        "Supported modes: | 640x480@[15.000000 30.000000]fps | 1280x720@[15.000000 30.000000]fps"
    )

    assert _supported_rate(refusal, 30.0) == 30.0, "prefer the requested rate when offered"
    assert _supported_rate(refusal, 24.0) == 15.0, "otherwise the fastest mode at or below it"
    assert _supported_rate(refusal, 10.0) == 15.0, "nothing slow enough: take the slowest offered"


def test_rate_fallback_restarts_after_releasing_the_frame_condition() -> None:
    """The input-rate recovery path must never await stop() while holding its condition."""
    from leapflow.hardware.media import FfmpegFrameGrabber, MediaCaptureError

    device = MediaDevice(
        kind="camera", index=0, name="Cam", spec="0:none", input_format="avfoundation"
    )
    grabber = FfmpegFrameGrabber(device, max_width=640, quality=70, fps=2.0)
    grabber._input_rate = 24.0  # noqa: SLF001 - force a deterministic unsupported-rate recovery
    grabber._pump_error = MediaCaptureError(  # noqa: SLF001 - emulate ffmpeg's terminal message
        "Selected framerate (24.0) is not supported by the device. Supported modes: 640x480@[15.0 30.0]fps"
    )
    calls: list[str] = []

    async def _stop() -> None:
        calls.append("stop")

    async def _start() -> None:
        calls.append("start")
        grabber._pump_error = None  # noqa: SLF001 - the restarted source succeeds
        grabber._latest = (_JPEG, 4, 2)  # noqa: SLF001 - deterministic latest frame

    grabber.stop = _stop  # type: ignore[method-assign]
    grabber.start = _start  # type: ignore[method-assign]

    frame = asyncio.run(asyncio.wait_for(grabber.grab(), timeout=0.5))

    assert frame == (_JPEG, 4, 2)
    assert calls == ["stop", "start"]
    assert grabber._input_rate == 15.0  # noqa: SLF001 - learned from device modes


def test_only_a_rate_refusal_is_retried() -> None:
    """Every other failure must be reported. Retrying a permission denial at 15 fps is noise.

    This is the guard that keeps the fallback from becoming a generic retry loop that
    strobes the camera light while never saying what is wrong.
    """
    from leapflow.hardware.media import _supported_rate

    assert _supported_rate(": Operation not permitted", 30.0) is None
    assert _supported_rate(": Input/output error", 30.0) is None
    assert _supported_rate("", 30.0) is None
    # Right error, no modes listed: nothing to learn, so nothing to retry with.
    assert _supported_rate(": not supported by the device", 30.0) is None


# ── Bounded page profiles and consent families ──────────────────────────────


async def test_runtime_cache_only_media_never_opens_or_releases_capture() -> None:
    class Cached(_FakeFrameSource):
        frame_observe_supported = True

        async def read_frame(self, channel_id: str, *, cache_only: bool = False, **kwargs: Any) -> FrameReading:
            assert cache_only
            self.grabs += 1  # cached access, not acquisition
            await asyncio.sleep(0.01)
            return FrameReading("cam", channel_id, _JPEG, width=4, height=2, sequence=7, observed_at=123.0)

    source = Cached()
    registry = _registry(_camera_context(fps=30), source)
    registry.get_open_transport = lambda _: source
    broker = registry.preview_broker
    try:
        first, second = await asyncio.gather(broker.observed_frame("cam", FRAME_CHANNEL),
                                             broker.observed_frame("cam", FRAME_CHANNEL))
        assert first is second and source.grabs == 1
        assert not broker._leases and source.opens == 0 and source.closes == 0
        async with registry.device_io("cam"):
            with pytest.raises(TransportError, match="busy"):
                await registry.read_frame("cam", FRAME_CHANNEL, cache_only=True)
        stream = broker.observed_stream("cam", FRAME_CHANNEL, viewer_id="runtime")
        assert (await anext(stream)).frame_id == first.frame_id
        await stream.aclose()
        assert not broker._observer_profiles and not broker._observer_frames
        assert source.closes == 0 and not broker._leases
    finally:
        await broker.close()
    assert source.closes == 0


async def test_runtime_cache_stream_cancellation_shares_codec_and_checks_scope_on_unchanged_frames() -> None:
    class Cached(_FakeFrameSource):
        frame_observe_supported = True
        entered = asyncio.Event()
        ready = asyncio.Event()

        async def read_frame(self, channel_id: str, *, cache_only: bool = False, **kwargs: Any) -> FrameReading:
            assert cache_only
            self.grabs += 1
            self.entered.set()
            await self.ready.wait()
            return FrameReading("cam", channel_id, _JPEG, width=4, height=2, sequence=7, observed_at=123.0)

    source = Cached()
    registry = _registry(_camera_context(fps=30), source)
    registry.get_open_transport = lambda _: source
    broker = registry.preview_broker
    valid = True

    def check() -> None:
        if not valid:
            raise TransportError("Session expired", failure_code="scope_denied")

    first = broker.observed_stream("cam", FRAME_CHANNEL, viewer_id="first", scope_check=check)
    second = broker.observed_stream("cam", FRAME_CHANNEL, viewer_id="second", scope_check=check)
    try:
        waiter = asyncio.create_task(anext(first))
        await source.entered.wait()
        survivor = asyncio.create_task(anext(second))
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert len(broker._observer_pending) == 1  # cancelled viewer cannot cancel another viewer's work
        source.ready.set()
        assert (await survivor).sequence == 7 and source.grabs == 1
        valid = False
        with pytest.raises(TransportError) as caught:
            await asyncio.wait_for(anext(second), timeout=1)
        assert caught.value.failure_code == "scope_denied"
        assert not broker._observer_profiles and not broker._observer_frames
        assert source.opens == source.closes == 0 and not broker._leases
    finally:
        source.ready.set()
        await first.aclose()
        await second.aclose()
        await broker.close()


async def test_runtime_missing_cache_capability_never_falls_back_to_capture() -> None:
    source = _FakeFrameSource()
    registry = _registry(_camera_context(), source)
    registry.get_open_transport = lambda _: source
    with pytest.raises(TransportError) as caught:
        await registry.read_frame("cam", FRAME_CHANNEL, cache_only=True)
    assert caught.value.failure_code == "unsupported_capability"
    assert source.opens == source.grabs == source.closes == 0


async def test_exact_attachment_thumbnail_shares_bounded_codec_without_device_io() -> None:
    import base64
    import io
    from PIL import Image
    from leapflow.hardware.preview import PreviewBroker

    data = io.BytesIO()
    Image.new("RGB", (640, 480), "red").save(data, format="PNG")
    broker = PreviewBroker(None)
    try:
        args = ("generation:1", "image/png", base64.b64encode(data.getvalue()).decode(),
                {"frame_id": "v1", "acquired_at": 123.0, "depth_scale_m": .001,
                 "depth_min_m": 0, "depth_max_m": 3, "color_map": "blue-cyan-yellow-red"})
        first, second = await asyncio.gather(broker.observed_attachment(*args), broker.observed_attachment(*args))
        assert first is second and first.frame_id == "v1"
        assert first.metadata["depth_max_m"] == 3 and first.metadata["depth_scale_m"] == .001
        assert first.width == 320 and first.media_type == "image/jpeg"
        assert first.size_bytes <= 100 * 1024 and not broker._leases
        with Image.open(io.BytesIO(first.data)) as image:
            assert image.format == "JPEG" and image.getpixel((10, 10))[0] > 240
        assert not broker._observer_pending
    finally:
        await broker.close()


async def test_disposed_exact_thumbnail_cannot_repopulate_after_codec_drains(monkeypatch) -> None:
    import base64
    import threading
    import io
    from PIL import Image
    from leapflow.hardware.preview import PreviewBroker

    image = io.BytesIO()
    Image.new("RGB", (20, 10), "blue").save(image, format="JPEG")
    broker = PreviewBroker(None)
    entered, release = threading.Event(), threading.Event()
    resize = broker._resize_observed

    def blocked(frame, profile):
        entered.set()
        assert release.wait(2)
        return resize(frame, profile)

    monkeypatch.setattr(broker, "_resize_observed", blocked)
    task = asyncio.create_task(broker.observed_attachment("retired:1", "image/jpeg",
        base64.b64encode(image.getvalue()).decode(), {"frame_id": "exact"}))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        broker.discard_observed_attachments("retired")
        assert not task.done()  # disposal does not cancel the codec or task owner
        release.set()
        assert (await task).frame_id == "exact"
        await asyncio.sleep(0)
        assert not broker._observer_frames and not broker._observer_pending and not broker._leases
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await broker.close()


async def test_observer_attachment_admission_expiry_and_shutdown_are_bounded() -> None:
    import base64
    import time
    from leapflow.hardware.preview import PreviewBroker

    import io
    from PIL import Image

    image = io.BytesIO()
    Image.new("RGB", (20, 10), "white").save(image, format="JPEG")
    broker = PreviewBroker(None, observer_channels=1, observer_workers=1)
    args = ("one", "image/jpeg", base64.b64encode(image.getvalue()).decode(), {"frame_id": "v1"})
    try:
        first = await broker.observed_attachment(*args)
        broker._observer_pressure.level = 2
        assert await broker.observed_attachment(*args) is first
        with pytest.raises(TransportError) as caught:
            await broker.observed_attachment("absent", *args[1:])
        assert caught.value.failure_code == "observer_busy" and not broker._observer_pending
        broker._observer_pressure.level = 0
        with pytest.raises(TransportError) as caught:
            await broker.observed_attachment("two", *args[1:])
        assert caught.value.failure_code == "observer_busy"
        key = ("runtime_attachment", "one")
        held = broker._observer_frames[key]
        broker._observer_frames[key] = (time.monotonic() - 10, held[1], held[2])
        second = await broker.observed_attachment("two", *args[1:])
        assert second is not first and len(broker._observer_frames) == 1
        await broker.close()
        assert not broker._observer_frames and not broker._observer_pending and broker._sweeper is None
        with pytest.raises(TransportError) as caught:
            await broker.observed_attachment(*args)
        assert caught.value.failure_code == "observer_closed"
    finally:
        await broker.close()


async def test_observer_rejects_compressed_raster_before_decode_without_affecting_task_bytes() -> None:
    import base64
    import io
    from PIL import Image
    from leapflow.hardware.preview import PreviewBroker

    image = io.BytesIO()
    Image.new("RGB", (200, 100), "white").save(image, format="PNG")
    shared = base64.b64encode(image.getvalue()).decode()
    broker = PreviewBroker(None, observer_decoded_pixels=100)
    try:
        with pytest.raises(TransportError) as caught:
            await broker.observed_attachment("exact", "image/png", shared, {"frame_id": "original"})
        assert caught.value.failure_code == "observer_raster_too_large"
        assert shared == base64.b64encode(image.getvalue()).decode()
        assert not broker._observer_pending and not broker._observer_frames and not broker._leases
    finally:
        await broker.close()


class _FpsFrameSource(_FakeFrameSource):
    """A current FrameTransport that records the bounded page profile it actually gets."""

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[tuple[int, int, float]] = []

    async def read_frame(
        self, channel_id: str, *, max_width: int = 0, quality: int = 0, fps: float = 0.0
    ) -> FrameReading:
        self.requests.append((max_width, quality, fps))
        return await super().read_frame(channel_id, max_width=max_width, quality=quality)


def test_a_page_profile_is_clamped_before_it_reaches_the_encoder() -> None:
    """The page may choose a profile, never an unbounded device request."""
    source = _FpsFrameSource()
    registry = _registry(
        _camera_context(fps=30.0),
        source,
        preview_max_fps=12.0,
        preview_max_width=1280,
        preview_quality=85,
    )

    async def _run() -> None:
        await registry.preview_broker.frame(
            "cam", FRAME_CHANNEL, max_width=9999, quality=100, fps=1000.0
        )

    asyncio.run(_run())

    assert source.requests == [(1280, 85, 12.0)]


def test_legacy_frame_transport_remains_usable_without_the_optional_fps_keyword() -> None:
    """The frame side protocol predated page profiles; native cadence is valid fallback."""
    source = _FakeFrameSource()
    registry = _registry(_camera_context(fps=12.0), source, preview_max_fps=12.0)

    async def _run() -> None:
        reading = await registry.preview_broker.frame("cam", FRAME_CHANNEL, fps=8.0)
        assert reading.data == _JPEG

    asyncio.run(_run())
    assert source.grabs == 1


def test_local_environment_cameras_share_a_session_consent_family_but_not_a_microphone() -> None:
    """One room, one camera-preview decision -- without widening it to microphone audio."""
    from dataclasses import replace

    from leapflow.daemon.service import _consent_for_observation

    camera_a = replace(_camera_context(fps=12.0), location="local")
    camera_b = replace(camera_a, device_id="desk_cam", display_name="Desk camera")
    microphone = HardwareContext(
        device_id="mic",
        display_name="Microphone",
        device_class="microphone",
        location="local",
        transport=TransportRef(kind="mock"),
        channels=(Channel(
            channel_id=LEVEL_CHANNEL,
            direction=Direction.READ.value,
            quantity="audio_level",
            unit="dBFS",
            effect=HardwareEffect.READ.value,
            privacy=PrivacyTier.ENVIRONMENT.value,
            representation=Representation.SCALAR.value,
        ),),
        provenance=ContextProvenance(source=ContextSource.DISCOVERED.value),
    )

    class _Registry:
        def context(self, device_id: str) -> HardwareContext | None:
            return {"cam": camera_a, "desk_cam": camera_b, "mic": microphone}.get(device_id)

    class _Gate:
        def __init__(self) -> None:
            self.actions: list[ActionDescriptor] = []

        async def evaluate(self, action: ActionDescriptor) -> Any:
            self.actions.append(action)
            return type("Result", (), {"approved": True})()

    gate = _Gate()
    ctx = type("Context", (), {"_approval_orchestrator": gate})()

    async def _run() -> None:
        assert await _consent_for_observation(ctx, _Registry(), "cam", FRAME_CHANNEL) is None
        assert await _consent_for_observation(ctx, _Registry(), "desk_cam", FRAME_CHANNEL) is None
        assert await _consent_for_observation(ctx, _Registry(), "mic", LEVEL_CHANNEL) is None

    asyncio.run(_run())

    first, second, third = gate.actions
    assert first.resource == second.resource == "observation:local-environment:camera"
    assert third.resource == "observation:local-environment:microphone"
    assert first.summary != second.summary, "the prompt/audit must still name the actual camera"
    assert first.metadata["device_id"] == "cam"
    assert second.metadata["device_id"] == "desk_cam"


def test_observer_jpeg_decodes_only_the_aspect_correct_thumbnail(monkeypatch) -> None:
    import io
    from PIL import Image, JpegImagePlugin
    from leapflow.hardware.preview import PreviewBroker

    with Image.new("RGB", (1280, 720), "#95704b") as image, io.BytesIO() as output:
        image.save(output, format="JPEG")
        data = output.getvalue()
    frame = FrameReading("cam", FRAME_CHANNEL, data, width=1280, height=720,
                         sequence=7, metadata={"frame_id": "task-owned"})
    loaded = []
    original = JpegImagePlugin.JpegImageFile.load

    def load(image, *args, **kwargs):
        loaded.append(image.size)
        return original(image, *args, **kwargs)

    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "load", load)
    derived = PreviewBroker(None)._resize_observed(frame, (320, 60))
    assert loaded and all(width <= 320 and height <= 180 for width, height in loaded)
    assert (derived.width, derived.height) == (320, 180)
    assert derived.frame_id == frame.frame_id and derived.sequence == frame.sequence
    assert frame.data == data and (frame.width, frame.height) == (1280, 720)
    with Image.open(io.BytesIO(derived.data)) as rendered:
        assert rendered.size == (320, 180)


def test_changing_page_profile_does_not_reuse_a_frame_encoded_for_the_old_profile() -> None:
    """A quality selector that serves the old cached JPEG is a selector that lies."""
    source = _FpsFrameSource()
    registry = _registry(
        _camera_context(fps=12.0),
        source,
        preview_max_fps=12.0,
        preview_max_width=1280,
        preview_quality=85,
    )

    async def _run() -> None:
        broker = registry.preview_broker
        economy = await broker.frame("cam", FRAME_CHANNEL, max_width=640, quality=60, fps=4)
        detail = await broker.frame("cam", FRAME_CHANNEL, max_width=1280, quality=85, fps=12)
        assert economy.sequence != detail.sequence

    asyncio.run(_run())
    assert source.requests == [(640, 60, 4.0), (1280, 85, 12.0)]


def test_one_session_consent_covers_two_local_cameras_but_not_the_microphone() -> None:
    """The actual grant path, not merely descriptor construction.

    A preview used to ask once for its probe, again for its MJPEG stream, and once more
    for the desk camera because each device/channel formed a distinct grant key. A person
    sees all three as one decision -- camera observation of the local environment -- so
    the reusable *session* key is the declared consent family. The audit still names each
    real device (covered in the descriptor test above); this checks the orchestrator
    actually reuses it.

    The key is bound to the sitting that answered (the Board passes its own id): a second
    sitting is a second person at the machine and is asked, not covered.
    """
    from dataclasses import replace

    from leapflow.daemon.service import _consent_for_observation
    from leapflow.security.approval import ApprovalDecision
    from leapflow.security.orchestrator import ApprovalOrchestrator

    camera_a = replace(_camera_context(fps=12.0), location="local")
    camera_b = replace(camera_a, device_id="desk_cam", display_name="Desk camera")
    microphone = HardwareContext(
        device_id="mic",
        display_name="Microphone",
        device_class="microphone",
        location="local",
        transport=TransportRef(kind="mock"),
        channels=(Channel(
            channel_id=LEVEL_CHANNEL,
            direction=Direction.READ.value,
            quantity="audio_level",
            unit="dBFS",
            effect=HardwareEffect.READ.value,
            privacy=PrivacyTier.ENVIRONMENT.value,
            representation=Representation.SCALAR.value,
        ),),
        provenance=ContextProvenance(source=ContextSource.DISCOVERED.value),
    )

    class _Provider:
        kind = "fake"

        def discover(self) -> tuple[HardwareContext, ...]:
            return camera_a, camera_b, microphone

    registry = HardwareRegistry(HardwareSettings(enabled=True), providers=(_Provider(),))
    registry.load()

    class _Gate:
        def __init__(self) -> None:
            self.requests: list[Any] = []

        async def request_approval(self, request: Any) -> ApprovalDecision:
            self.requests.append(request)
            return ApprovalDecision.ALLOW_SESSION

    gate = _Gate()
    ctx = type("Context", (), {
        "_approval_orchestrator": ApprovalOrchestrator(
            gate, risk_classifier=build_risk_classifier(registry),
        ),
    })()

    async def _run() -> None:
        assert await _consent_for_observation(ctx, registry, "cam", FRAME_CHANNEL, session_id="board") is None
        assert await _consent_for_observation(ctx, registry, "desk_cam", FRAME_CHANNEL, session_id="board") is None
        assert await _consent_for_observation(ctx, registry, "mic", LEVEL_CHANNEL, session_id="board") is None
        assert await _consent_for_observation(ctx, registry, "cam", FRAME_CHANNEL, session_id="next-board") is None

    asyncio.run(_run())

    assert len(gate.requests) == 3
    assert gate.requests[0].action.resource == "observation:local-environment:camera"
    assert gate.requests[1].action.resource == "observation:local-environment:microphone"
    assert gate.requests[2].action.resource == "observation:local-environment:camera"
    assert gate.requests[2].action.session_id == "next-board"
