# Copyright (c) Alibaba, Inc. and its affiliates.
"""Node-local fusion through real stores, model owners and provider constructors."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import time
import wave
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from leapflow.domain.events import RecordScope
from leapflow.domain.media_stream import MediaFormat, MediaPacket, MediaStreamConfig
from leapflow.domain.model_stream import ModelCameraSource
from leapflow.llm.provider_registry import LLMProviderRegistry
from leapflow.llm.services.config import parse_services
from leapflow.llm.services.conversation import bind_conversation
from leapflow.llm.services.fusion import ModelCameraFusionFactory
from leapflow.llm.services.protocol import ServiceError
from leapflow.llm.services.runtime import ModelServiceRuntime
from leapflow.perception.media_stream import SessionMediaStore
from leapflow.platform.event_bus import EventBus
from test_conversation_service import omni_declaration, wait_until
from test_model_services import recorded_response
from test_realtime_session import NoiseGate

VIDEO = MediaFormat("video", "raw:rgb8:stride=6:bigendian=0", 2, 2)
SOURCES = tuple(ModelCameraSource(name, "rgb", VIDEO) for name in ("global", "wrist"))


class Capture:
    """Native camera I/O boundary; the production pump/store own all buffering."""

    def __init__(self, name):
        self.name = name
        self.queue = asyncio.Queue(maxsize=1)
        self.sequence = 0
        self.closed = False
        self.fail_close = False

    def push(self):
        self.sequence += 1
        color = b"\xff\x00\x00" if self.name == "global" else b"\x00\xff\x00"
        packet = MediaPacket(color * 4, self.sequence, f"{self.name}:{self.sequence}", VIDEO,
                             time.monotonic(), time.time(), identity_verified=True)
        if self.queue.full():
            self.queue.get_nowait()
        self.queue.put_nowait(packet)

    async def read(self):
        return await self.queue.get()

    async def aclose(self):
        if self.fail_close:
            raise OSError("native camera close failed")
        self.closed = True


def fixture(*, authorized=True, respond=None, **changes):
    stores, captures, approvals, requests = {}, {}, [], []
    config = MediaStreamConfig(max_bytes=4096, muted=True, operation_timeout_s=.5)

    def store(scope):
        result = SessionMediaStore(scope, EventBus(SimpleNamespace(), SimpleNamespace()), NoiseGate(), config)
        stores[scope] = result
        return result

    async def authorize(scope, sources):
        approvals.append((scope, sources))
        return authorized

    async def acquire(scope, source):
        assert len(stores[scope]._streams) == len(SOURCES), "All stream metadata must be admitted before capture"
        capture = Capture(source.source)
        captures[(scope, source.source)] = capture
        return capture

    async def response(request):
        requests.append(json.loads(request.content))
        if respond is not None:
            return await respond(request)
        return httpx.Response(200, json=recorded_response({"answer": "received"}))

    registry = LLMProviderRegistry()
    registry.discover_builtin()
    factory = ModelCameraFusionFactory(store_factory=store, authorize=authorize, acquire=acquire)
    owner = ModelServiceRuntime(registry, parse_services({"omni": omni_declaration(**changes)}),
        camera_factory=factory, client_factory=lambda spec: httpx.AsyncClient(transport=httpx.MockTransport(response)))
    return owner, factory, stores, captures, approvals, requests


async def publish_both(provider, captures):
    for source in SOURCES:
        captures[(provider.scope, source.source)].push()
    await asyncio.wait_for(wait_until(lambda: provider.cameras.store.received >= 2), 1)


@pytest.mark.asyncio
async def test_two_workspaces_fuse_audio_with_only_their_node_cameras_and_keep_capture_running():
    entered, release = asyncio.Event(), asyncio.Event()

    async def respond(request):
        entered.set()
        await release.wait()
        return httpx.Response(200, json=recorded_response({"answer": "received"}))

    owner, factory, stores, captures, approvals, requests = fixture(respond=respond)
    assert not stores and not captures and not factory._sessions, "Composition must never acquire cameras"
    a, b = await asyncio.gather(*(owner.acquire_conversation("omni", scope=RecordScope("p", workspace, sid),
        camera_sources=SOURCES) for workspace, sid in (("work-a", "a"), ("work-b", "b"))))
    try:
        await asyncio.gather(*(publish_both(provider, captures) for provider in (a, b)))
        pcm = b"\x01\x00" * 320
        output = io.BytesIO()
        with wave.open(output, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(16000)
            writer.writeframes(pcm)
        audio = [{"role": "user", "content": [{"type": "input_audio", "input_audio": {
            "data": base64.b64encode(output.getvalue()).decode(), "format": "wav"}}]}]
        running = asyncio.create_task(a.achat(audio))
        await asyncio.wait_for(entered.wait(), 1)
        prepared = a.status()["node_cameras"]
        assert prepared["evidence_boundary"] == "prepared_not_provider_consumed"
        assert prepared["prepared_requests"] == 1 and prepared["selected_images"] == 2
        assert {row["source_identity"] for row in prepared["latest_prepared"]} == {"global:1", "wrist:1"}
        assert all(row["source_pts"] is None and row["clock_uncertainty_s"] is None for row in prepared["latest_prepared"])
        assert b.status()["node_cameras"]["latest_prepared"] == []
        for _ in range(50):
            for source in SOURCES:
                captures[(a.scope, source.source)].push()
            await asyncio.sleep(.001)
        assert a.cameras.store.received > 2 and a.cameras.store.status()["bytes"] <= 4096
        assert len(audio) == 1, "Node images must not mutate the host request or history"
        parts = [part for message in requests[0]["messages"] for part in message["content"]]
        assert sum(part["type"] == "input_audio" for part in parts) == 1
        assert sum(part["type"] == "image_url" for part in parts) == 2
        release.set()
        await running
        assert a.status()["node_cameras"]["prepared_requests"] == 1
        assert all(row["provider_fps"] is None for row in a.status()["node_cameras"]["capture"])
        await a.aclose()
        assert a.status()["node_cameras"]["latest_prepared"] == []
        assert all(captures[(a.scope, source.source)].closed for source in SOURCES)
        assert not any(captures[(b.scope, source.source)].closed for source in SOURCES)
        await b.achat(audio)
        assert b.status()["node_cameras"]["scope"]["workspace_id"] == "work-b"
        assert len(approvals) == 2 and len(requests) == 2
        assert "data:image" not in str(a.status())
    finally:
        release.set()
        await owner.aclose()
    assert not owner._camera_conversations and not factory._sessions and not owner._handles


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["denied", "capacity", "remote", "missing_camera", "superseded", "duplicate"])
async def test_fusion_refuses_incomplete_or_unadmitted_requests_without_silent_image_loss(mode):
    changes = {"media": {"max_images": 1}} if mode == "capacity" else {}
    owner, factory, _, captures, approvals, requests = fixture(authorized=mode != "denied", **changes)
    scope = RecordScope("p", "w", "a")
    if mode == "remote":
        spec = owner._specs["omni"]
        owner.publish((replace(spec, processing_location="remote", allow_remote=True),))
    async def admit_remote():
        return True
    try:
        if mode in {"denied", "capacity", "remote"}:
            with pytest.raises(ServiceError):
                await owner.acquire_conversation("omni", scope=scope, camera_sources=SOURCES,
                                                 authorize_remote=admit_remote)
            assert not captures and not owner._handles and not factory._sessions
            assert len(approvals) == int(mode == "denied")
        else:
            provider = await owner.acquire_conversation("omni", scope=scope, camera_sources=SOURCES)
            if mode == "duplicate":
                with pytest.raises(ServiceError) as error:
                    await owner.acquire_conversation("omni", scope=scope, camera_sources=SOURCES)
                assert error.value.failure.code == "media_busy"
                assert not provider._closing and not any(capture.closed for capture in captures.values())
            elif mode == "missing_camera":
                captures[(scope, "global")].push()
                await asyncio.wait_for(wait_until(lambda: provider.cameras.store.received == 1), 1)
                with pytest.raises(ServiceError) as error:
                    await provider.achat([{"role": "user", "content": "look"}])
                assert error.value.failure.code == "media_source_unavailable"
            else:
                await publish_both(provider, captures)
                with bind_conversation(provider, current=lambda: False):
                    with pytest.raises(ServiceError):
                        await provider.achat([{"role": "user", "content": "obsolete"}])
        assert not requests
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["invalid_request", "provider_failure", "cancelled", "superseded"])
async def test_preparation_metadata_never_claims_delivery_or_consumption(mode):
    entered, release = asyncio.Event(), asyncio.Event()
    current = True

    async def respond(request):
        entered.set()
        await release.wait()
        return httpx.Response(503) if mode == "provider_failure" else httpx.Response(
            200, json=recorded_response({"answer": "received"}))

    owner, _, _, captures, _, requests = fixture(respond=respond)
    provider = await owner.acquire_conversation("omni", scope=RecordScope("p", "w", "s"), camera_sources=SOURCES)
    running = None
    try:
        await publish_both(provider, captures)
        with bind_conversation(provider, current=lambda: current):
            running = asyncio.create_task(provider.achat([{"role": "user", "content": "look"}],
                **({"max_tokens": 0} if mode == "invalid_request" else {})))
        if mode != "invalid_request":
            await asyncio.wait_for(entered.wait(), 1)
            if mode == "cancelled":
                running.cancel()
            if mode == "superseded":
                current = False
            release.set()
        with pytest.raises(asyncio.CancelledError if mode == "cancelled" else ServiceError):
            await running
        status = provider.status()["node_cameras"]
        assert status["prepared_requests"] == 1 and len(status["latest_prepared"]) == len(SOURCES)
        assert len(requests) == int(mode != "invalid_request")
        assert status["evidence_boundary"] == "prepared_not_provider_consumed"
        assert all(row["provider_fps"] is None for row in status["capture"])
        assert "data:image" not in json.dumps(status)
    finally:
        release.set()
        if running is not None:
            await asyncio.gather(running, return_exceptions=True)
        await owner.aclose()


@pytest.mark.asyncio
async def test_failed_camera_cleanup_reserves_exact_model_owner_and_never_stops_another_session():
    owner, factory, _, captures, _, _ = fixture()
    a, b = await asyncio.gather(*(owner.acquire_conversation("omni", scope=RecordScope("p", sid, sid),
        camera_sources=SOURCES) for sid in ("a", "b")))
    captures[(a.scope, "global")].fail_close = True
    with pytest.raises(ServiceError) as error:
        await a.aclose()
    assert error.value.failure.code == "media_cleanup_failed"
    assert ("omni", a.scope) in owner._camera_conversations and a.scope in factory._sessions
    assert a.handle in owner._handles and not captures[(b.scope, "global")].closed
    with pytest.raises(ServiceError):
        await owner.acquire_conversation("omni", scope=a.scope, camera_sources=SOURCES)
    with pytest.raises(ServiceError) as error:
        await owner.model_operation("stop", "omni")
    assert error.value.failure.code == "model_busy"
    await b.aclose()
    assert b.scope not in factory._sessions
    # Cleanup failure is not retryable/replaced automatically; the test reconciles
    # the fake native boundary without pretending that the reserved owner disposed.
    captures[(a.scope, "global")].fail_close = False
    for capture in captures.values():
        await capture.aclose()
    with pytest.raises(ServiceError):
        await owner.aclose()
    assert a.handle in owner._handles


@pytest.mark.asyncio
async def test_registry_composition_shares_framehubs_and_real_scoped_source_grants(tmp_path, monkeypatch):
    from leapflow.daemon.realtime import compose_model_camera_factory
    from leapflow.hardware.context import Channel, HardwareContext, TransportRef
    from leapflow.hardware.registry import HardwareRegistry, HardwareSettings
    from leapflow.hardware.transports.simulated import SimulatedTransport
    from leapflow.hardware.vision import FrameHub, ImagePlane
    from leapflow.hardware.vision.stream import FrameHubSource
    from leapflow.security.approval import ApprovalDecision
    from test_daemon_realtime import service_fixture
    from test_frame_hub import _SteppedProducer

    transports = {}
    class NativeCamera(SimulatedTransport):
        async def open(self, context):
            status = await super().open(context)
            self.producer = _SteppedProducer()
            self.hub = FrameHub(self.producer, name=context.device_id, poll_timeout_s=.01).start()
            self.device = context.device_id
            transports[self.device] = self
            return status
        async def open_media_source(self, channel_id, *, format, timeout_s, max_bytes):
            return FrameHubSource(self.hub, lambda frame: frame.native, plane_name=channel_id,
                source_epoch=self.device, timeout_s=timeout_s, max_bytes=max_bytes)
        async def close(self):
            self.hub.stop()
            await super().close()

    class Cameras:
        kind = "static"
        def discover(self):
            return tuple(HardwareContext(source.source, location="local", device_class="camera",
                transport=TransportRef("native-camera"), channels=(Channel("rgb", "read", "image", "rgb8",
                privacy="environment"),)) for source in SOURCES)

    service, compatibility, _, human, memory = await service_fixture(tmp_path, monkeypatch)
    hardware = HardwareRegistry(HardwareSettings(enabled=True), providers=[Cameras()],
                               transport_factories={"native-camera": lambda config: NativeCamera(config)})
    hardware.load()
    service.context._hardware_registry = hardware
    requests = []
    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=recorded_response({"answer": "two local cameras"}))
    registry = LLMProviderRegistry()
    registry.discover_builtin()
    owner = ModelServiceRuntime(registry, parse_services({"omni": omni_declaration()}),
        client_factory=lambda spec: httpx.AsyncClient(transport=httpx.MockTransport(respond)))
    owner.bind_camera_factory(compose_model_camera_factory(service.context))
    assert not transports
    scope_a, scope_b = RecordScope("p", "work-a", "same-id"), RecordScope("p", "work-b", "same-id")
    a = await owner.acquire_conversation("omni", scope=scope_a, camera_sources=SOURCES)
    try:
        assert len(human.requests) == 1, "The existing same-environment camera grant covers both views"
        human.decision = ApprovalDecision.DENY
        with pytest.raises(ServiceError):
            await owner.acquire_conversation("omni", scope=scope_b, camera_sources=SOURCES)
        assert len(human.requests) == 2, "A different workspace cannot inherit the first source grant"
        human.decision = ApprovalDecision.ALLOW_SESSION
        b = await owner.acquire_conversation("omni", scope=scope_b, camera_sources=SOURCES)
        for transport in transports.values():
            color = b"\xff\x00\x00" if transport.device == "global" else b"\x00\xff\x00"
            transport.producer.push(ImagePlane("rgb", "rgb8", 2, 2, 6, color * 4, frame_number=1,
                timestamp_ms=123.0, clock_domain="native-clock"))
        await asyncio.wait_for(wait_until(lambda: a.cameras.store.received == b.cameras.store.received == 2), 2)
        await a.achat([{"role": "user", "content": "look"}])
        parts = [part for message in requests[0]["messages"] for part in
                 (message["content"] if isinstance(message.get("content"), list) else [])]
        assert sum(part["type"] == "image_url" for part in parts) == 2
        prepared = a.status()["node_cameras"]["latest_prepared"]
        assert {row["clock_domain"] for row in prepared} == {"global:native-clock", "wrist:native-clock"}
        assert all(row["source_pts"] == 123.0 and row["source_timebase"] == .001 for row in prepared)
        assert all(row["clock_uncertainty_s"] is None for row in prepared)
        await a.aclose()
        assert all(transport.hub.running for transport in transports.values()), "Another session retains each shared hub"
        await b.aclose()
        assert not any(transport.hub.running for transport in transports.values())
        assert not hardware._holds and not owner._camera_conversations
    finally:
        await owner.aclose()
        await hardware.close_all()
        await compatibility.aclose()
        memory.close()
