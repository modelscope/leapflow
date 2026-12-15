# Copyright (c) Alibaba, Inc. and its affiliates.
"""Preview broker: shared, bounded, self-releasing access to a media channel.

A preview is the one path in this subsystem where a device stays claimed across
requests, so it is also the one that needs an explicit lifetime. Three properties
matter, and each exists because its absence is a real failure:

**Shared upstream.** Two people watching the same camera must not open it twice --
most devices cannot be, and the second viewer would simply fail. Frames are captured
once per channel and handed to whoever asks, so a second viewer costs nothing.

**Self-releasing.** A camera that stays on after everybody stopped looking is exactly
the outcome the privacy tier exists to prevent, and a browser tab closing is not an
event the daemon can observe. So the lease expires on *silence*: no frame requested
within the idle timeout releases the device. Nothing has to remember to clean up.

**Rate-limited by the declaration.** The channel's declared capture ceiling caps how
often the device is actually asked, independently of how often the board asks. A page
left open in a background tab, or five viewers polling at once, cannot turn a 2 fps
preview into a spin loop.

The broker holds no approval logic. Consent is decided by the caller -- the tool path
or the daemon RPC -- through the ordinary orchestrator, because a component that
gated itself could not be audited and would be bypassed by every other route to the
same device.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping

from leapflow.hardware.transport import FrameReading, FrameTransport, TransportError
from leapflow.hardware.vision.frames import accepts_keyword as _accepts_keyword

logger = logging.getLogger(__name__)

DEFAULT_IDLE_TIMEOUT_S = 5.0
"""Lost-client fallback before a previewed device is released."""

_LEGACY_VIEWER_ID = "legacy"

_SWEEP_INTERVAL_S = 2.0
"""How often idle leases are checked. Well under the shortest sensible timeout."""


@dataclass
class _Lease:
    """Live preview state for one channel."""

    device_id: str
    channel_id: str
    last_request_at: float = field(default_factory=time.monotonic)
    frames_served: int = 0
    # Cached so concurrent viewers within one capture interval share a frame rather
    # than each driving the device.
    last_frame: FrameReading | None = None
    last_capture_at: float = 0.0
    # The cached JPEG belongs to the encoder profile that produced it. Reusing a 640px
    # economy frame for a newly selected 1280px detail profile would make the selector a
    # lie for up to one capture interval, so profile is part of cache identity too.
    last_profile: tuple[float, int, int] | None = None
    viewers: dict[str, float] = field(default_factory=dict)
    stream_stops: dict[str, set[asyncio.Event]] = field(default_factory=dict)
    last_capture_age_ms: float = 0.0


@dataclass
class _ObserverPressure:
    """Cost/queue hysteresis confined to cached image derivation."""

    budget_s: float = .05
    confirm_samples: int = 4
    recovery_s: float = 30
    level: int = 0
    slow: int = 0
    headroom_since: float | None = None
    work_ms: float = 0

    @property
    def fidelity(self) -> str:
        return ("balanced", "economy", "last")[self.level]

    def idle(self, now: float) -> None:
        """Idle status reads do not erase measured codec pressure or its cost."""
        if self.headroom_since is None:
            self.headroom_since = now
        if self.level and now - self.headroom_since >= self.recovery_s:
            self.level -= 1
            self.slow = 0
            self.headroom_since = now

    def observe(self, now: float, elapsed: float, *, busy: bool = False) -> None:
        self.work_ms = elapsed * 1000
        if busy or elapsed > self.budget_s:
            self.headroom_since = None
            self.slow += 1
            if self.slow >= self.confirm_samples:
                self.level = min(2, self.level + 1)
                self.slow = 0
        else:
            self.slow = 0
            if elapsed < self.budget_s / 2:
                if self.headroom_since is None:
                    self.headroom_since = now
                if self.level and now - self.headroom_since >= self.recovery_s:
                    self.level -= 1
                    self.headroom_since = now
            else:
                self.headroom_since = None


class PreviewBroker:
    """Serves frames from media channels, releasing devices that nobody is watching."""

    def __init__(
        self,
        registry: Any,
        *,
        idle_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S,
        max_fps: float = 0.0,
        max_width: int = 0,
        quality: int = 0,
        observer_channels: int = 12,
        observer_workers: int = 2,
        observer_frame_bytes: int = 100 * 1024,
        observer_decoded_pixels: int = 2 * 1024 * 1024,
        observer_work_ms: float = 50,
        observer_confirm_samples: int = 4,
        observer_recovery_s: float = 30,
    ) -> None:
        self._registry = registry
        self._idle_timeout_s = max(1.0, float(idle_timeout_s))
        self._max_fps = max(0.0, float(max_fps))
        self._max_width = max(0, int(max_width))
        self._quality = max(0, int(quality))
        self._leases: dict[tuple[str, str], _Lease] = {}
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._sweeper: asyncio.Task[None] | None = None
        self._observer_channels = max(1, min(12, int(observer_channels)))
        self._observer_workers = max(1, min(2, int(observer_workers)))
        self._observer_frame_bytes = max(1024, min(100 * 1024, int(observer_frame_bytes)))
        self._observer_decoded_pixels = max(1, int(observer_decoded_pixels))
        self._closed = False
        self._observer_frames: dict[tuple[str, str], tuple[float, tuple[int, int], FrameReading]] = {}
        self._observer_pending: dict[tuple[str, str], asyncio.Task[FrameReading]] = {}
        self._observer_profiles: dict[tuple[str, str], dict[str, int]] = {}
        self._observer_pressure = _ObserverPressure(max(.001, observer_work_ms / 1000),
            max(1, observer_confirm_samples), max(1, observer_recovery_s))
        self._observer_started: dict[tuple[str, str], float] = {}

    async def frame(
        self,
        device_id: str,
        channel_id: str,
        *,
        max_width: int = 0,
        quality: int = 0,
        fps: float = 0.0,
        viewer_id: str = "",
    ) -> FrameReading:
        """Return a frame, capturing at most once per declared interval.

        Raises ``TransportError`` with a structured ``failure_code`` for every refusal,
        so the caller can report a reason rather than a blank panel: an unknown device,
        a channel that carries no frames, or a transport that cannot produce them.
        """
        reading = await self._frame(
            device_id, channel_id, max_width=max_width, quality=quality, fps=fps,
            viewer_id=viewer_id,
        )
        assert reading is not None, "a one-shot preview cannot be stopped as a stream"
        return reading

    async def _frame(
        self,
        device_id: str,
        channel_id: str,
        *,
        max_width: int,
        quality: int,
        fps: float,
        viewer_id: str,
        stop: asyncio.Event | None = None,
    ) -> FrameReading | None:
        """Check stream lifetime under the same lock that releases its viewer."""
        context = self._registry.context(device_id)
        if context is None:
            raise TransportError(f"unknown device {device_id!r}", failure_code="unknown_device")
        channel = context.channel(channel_id)
        if channel is None:
            raise TransportError(f"unknown channel {channel_id!r}", failure_code="unknown_channel")
        if not channel.is_media:
            raise TransportError(
                f"channel {device_id}.{channel_id} does not carry frames "
                f"(representation={channel.representation!r})",
                failure_code="channel_not_previewable",
            )

        key = (device_id, channel_id)
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            if stop is not None and stop.is_set():
                return None
            lease = self._leases.get(key)
            if lease is None:
                lease = self._open_lease(device_id, channel_id)
                logger.info("Preview opened: %s.%s", device_id, channel_id)
            if stop is not None:
                lease.stream_stops.setdefault(self._viewer(viewer_id), set()).add(stop)
            self._touch(lease, viewer_id)
            self._ensure_sweeper()

            # The declared ceiling and the runtime ceiling cap how often the device is
            # asked, regardless of how often the board does. Serving the cached frame is
            # what makes several viewers, or one over-eager page, cost the same as a
            # single one. The requested profile can *lower* cost but never raise it past
            # either ceiling.
            effective_fps = self._effective_fps(channel, fps)
            profile = (
                effective_fps,
                self._bounded_width(max_width),
                self._bounded_quality(quality),
            )
            interval = 1.0 / effective_fps if effective_fps > 0 else 0.0
            fresh_enough = (
                lease.last_frame is not None
                and lease.last_profile == profile
                and (time.monotonic() - lease.last_capture_at) < interval
            )
            if fresh_enough and lease.last_frame is not None:
                lease.frames_served += 1
                return lease.last_frame

            reading = await self._read_frame(device_id, channel_id, context, profile)
            lease.last_frame = reading
            lease.last_capture_at = time.monotonic()
            lease.last_capture_age_ms = max(0.0, (time.time() - reading.observed_at) * 1000.0)
            lease.last_profile = profile
            lease.frames_served += 1
            return reading

    async def _read_frame(
        self, device_id: str, channel_id: str, context: Any, profile: tuple[float, int, int]
    ) -> FrameReading:
        """Execute a bounded frame read while the caller holds the channel lease lock."""
        transport = await self._registry.transport(device_id)
        if not isinstance(transport, FrameTransport):
            # The capability check the admission rules cannot make: building a
            # transport is what reveals whether it implements the frame protocol,
            # and admission must not build one.
            raise TransportError(
                f"the transport for {device_id!r} ({context.transport.kind!r}) cannot "
                "produce frames, although the declaration says the channel carries them",
                failure_code="transport_not_frame_capable",
            )
        kwargs = {
            "max_width": profile[1],
            "quality": profile[2],
        }
        # ``fps`` was added as an optional FrameTransport capability after the original
        # side protocol shipped. Existing third-party transports remain frame-capable:
        # they simply receive the already rate-limited call and keep their own native
        # cadence. Introspection is deliberate here -- catching TypeError would also
        # hide a TypeError *inside* a driver and call it compatibility.
        if _accepts_keyword(transport.read_frame, "fps"):
            kwargs["fps"] = profile[0]
        # Serialised on the device's own I/O lock, exactly as a scalar read, a write and
        # the sampling loop are. ``MediaTransport`` happens to hold an internal lock of
        # its own, which is why the absence of this was invisible in tree -- but a
        # third-party ``FrameTransport`` sharing a bus with a scalar channel had no such
        # protection, and a shared bus is a single conversation: two coroutines
        # interleaving request and response frames yields a plausible reading carrying
        # the wrong channel's value.
        #
        # Lock order is the same one ``_release`` uses -- this per-channel lock first,
        # then ``device_io`` -- so the two cannot deadlock against each other. No path
        # takes them the other way round: every caller that holds ``device_io``
        # (hw_read, the sampling loop, request_hardware_reading) reaches a transport
        # directly and never asks the broker for anything.
        async with self._registry.device_io(device_id):
            return await transport.read_frame(channel_id, **kwargs)

    async def stream(
        self,
        device_id: str,
        channel_id: str,
        *,
        max_width: int = 0,
        quality: int = 0,
        fps: float = 0.0,
        viewer_id: str = "",
    ) -> AsyncIterator[FrameReading]:
        """Yield a latest-only frame stream over one daemon connection.

        The producer is the same broker used by one-shot reads, so multiple streams share
        the cached upstream and no stream queues old frames. A disconnect closes the async
        generator and releases just this viewer in ``finally``.
        """
        context = self._registry.context(device_id)
        channel = context.channel(channel_id) if context is not None else None
        effective_fps = self._effective_fps(channel, fps) if channel is not None else 0.0
        interval = 1.0 / effective_fps if effective_fps > 0 else 0.1
        stop = asyncio.Event()
        try:
            while not stop.is_set():
                frame = await self._frame(
                    device_id,
                    channel_id,
                    max_width=max_width,
                    quality=quality,
                    fps=fps,
                    viewer_id=viewer_id,
                    stop=stop,
                )
                if frame is None:
                    return
                yield frame
                try:
                    await asyncio.wait_for(stop.wait(), timeout=interval)
                except TimeoutError:
                    pass
        finally:
            # An explicit release may already have retired this viewer. Its old stream
            # must not remove a freshly reopened viewer that happens to reuse the id.
            if not stop.is_set():
                await self.release(device_id, channel_id, viewer_id=viewer_id, reason="stream_closed")

    async def observed_frame(self, device_id: str, channel_id: str, *, max_width: int = 640) -> FrameReading:
        """Shared cache-only derivation; never a preview lease or device claim.

        One pending job per channel, a global admission cap, one common profile,
        and an expiring byte-bounded latest slot. Task I/O takes precedence.
        """
        if self._closed:
            raise TransportError("Observer is closed", failure_code="observer_closed")
        now = time.monotonic()
        self._expire_observed(now)
        key = (device_id, channel_id)
        profiles = self._observer_profiles.get(key, {})
        width = min(profiles.values(), default=320 if max_width <= 320 else 640)
        if self._observer_pressure.level:
            width = min(320, width)
        width = self._bounded_width(width) or width
        profile = (width, self._bounded_quality(60))
        held = self._observer_frames.get(key)
        interval = 0.5 if width <= 320 else 0.2
        if self._observer_pressure.level == 2:
            if held is not None:
                return held[2]
            raise TransportError("Observer retains last image under pressure", failure_code="observer_busy")
        if held and held[1] == profile and now - held[0] < interval:
            return held[2]
        task = self._observer_pending.get(key)
        if task is None:
            if (len(self._observer_pending) >= self._observer_workers
                    or (key not in self._observer_frames and len(self._observer_frames.keys() | self._observer_pending.keys()) >= self._observer_channels)):
                self._observer_pressure.observe(now, 0, busy=True)
                raise TransportError("Observer capacity is busy", failure_code="observer_busy")
            self._observer_started[key] = now
            task = asyncio.create_task(self._derive_observed(key, profile))
            self._observer_pending[key] = task
            task.add_done_callback(lambda done: self._observed_done(key, done))
        return await asyncio.shield(task)

    async def observed_attachment(self, image_reference: str, mime: str, data: str,
                                  metadata: Mapping[str, Any]) -> FrameReading:
        """A shared thumbnail of exact already-presented bytes, with the same admission cap."""
        if self._closed:
            raise TransportError("Observer is closed", failure_code="observer_closed")
        self._expire_observed(time.monotonic())
        key, profile = ("runtime_attachment", image_reference), (320, self._bounded_quality(60))
        held = self._observer_frames.get(key)
        if held is not None and time.monotonic() - held[0] <= self._idle_timeout_s:
            return held[2]
        self._observer_frames.pop(key, None)
        if self._observer_pressure.level == 2:
            raise TransportError("Observer retains last image under pressure", failure_code="observer_busy")
        task = self._observer_pending.get(key)
        if task is None:
            if (len(self._observer_pending) >= self._observer_workers
                    or len(self._observer_frames.keys() | self._observer_pending.keys()) >= self._observer_channels):
                self._observer_pressure.observe(time.monotonic(), 0, busy=True)
                raise TransportError("Observer capacity is busy", failure_code="observer_busy")
            self._observer_started[key] = time.monotonic()
            task = asyncio.create_task(self._derive_attachment(key, profile, mime, data, metadata))
            self._observer_pending[key] = task
            task.add_done_callback(lambda done: self._observed_done(key, done))
        return await asyncio.shield(task)

    def discard_observed_attachments(self, generation: str) -> None:
        """Retire one disposed run's thumbnails without touching shared capture."""
        prefix = generation + ":"
        for key in self._observer_frames.keys() | self._observer_pending.keys():
            if key[0] != "runtime_attachment" or not key[1].startswith(prefix):
                continue
            self._observer_frames.pop(key, None)
            pending = self._observer_pending.get(key)
            if pending is not None:
                # A running codec can drain, but must not repopulate retired state.
                pending.add_done_callback(lambda _, retired=key: self._observer_frames.pop(retired, None))

    async def _derive_attachment(self, key: tuple[str, str], profile: tuple[int, int],
                                 mime: str, data: str, metadata: Mapping[str, Any]) -> FrameReading:
        import base64

        def derive() -> FrameReading:
            frame = FrameReading(str(metadata.get("device_id") or ""), str(metadata.get("channel_id") or ""),
                base64.b64decode(data, validate=True), media_type=mime,
                observed_at=float(metadata.get("acquired_at") or 0),
                metadata={"frame_id": metadata["frame_id"], "image_reference": key[1],
                          **{name: metadata[name] for name in ("depth_scale_m", "depth_min_m", "depth_max_m", "color_map")
                             if name in metadata}})
            return self._resize_observed(frame, profile)

        frame = await asyncio.to_thread(derive)
        if frame.size_bytes > self._observer_frame_bytes:
            raise TransportError("Exact thumbnail exceeds observer budget", failure_code="frame_too_large")
        self._observer_frames[key] = (time.monotonic(), profile, frame)
        self._ensure_sweeper()
        return frame

    async def _derive_observed(self, key: tuple[str, str], profile: tuple[int, int]) -> FrameReading:
        frame = await asyncio.wait_for(self._registry.read_frame(*key, cache_only=True,
            max_width=profile[0], quality=profile[1]), timeout=2.0)
        if frame.width > profile[0] or frame.size_bytes > self._observer_frame_bytes:
            frame = await asyncio.to_thread(self._resize_observed, frame, profile)
        if frame.media_type != "image/jpeg" or frame.size_bytes > self._observer_frame_bytes:
            raise TransportError("Cached image exceeds observer budget", failure_code="frame_too_large")
        self._observer_frames[key] = (time.monotonic(), profile, frame)
        self._ensure_sweeper()
        return frame

    def _resize_observed(self, frame: FrameReading, profile: tuple[int, int]) -> FrameReading:
        """Derive only the observer image, away from device I/O and capture settings."""
        import io
        from PIL import Image

        with Image.open(io.BytesIO(frame.data)) as image:
            # Encoded-byte bounds do not bound a compressed raster's decoded RSS.
            # This refusal degrades the observer only, never the task attachment.
            if image.width * image.height > self._observer_decoded_pixels:
                raise TransportError("Cached raster exceeds observer memory budget", failure_code="observer_raster_too_large")
            ratio = min(1.0, profile[0] / image.width, profile[0] / image.height)
            target = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
            # A square thumbnail hint may force full JPEG decoding for a wide
            # source. Give the decoder its aspect-correct observer raster first.
            image.draft("RGB", target)
            image.thumbnail(target)
            with image.convert("RGB") as rgb, io.BytesIO() as output:
                rgb.save(output, format="JPEG", quality=profile[1])
                return replace(frame, data=output.getvalue(), media_type="image/jpeg", width=image.width, height=image.height)

    def _expire_observed(self, now: float) -> None:
        for key, held in tuple(self._observer_frames.items()):
            if now - held[0] >= self._idle_timeout_s:
                self._observer_frames.pop(key, None)

    def observer_status(self) -> dict[str, Any]:
        """No device access or task metrics; idle queue headroom permits gradual recovery."""
        now = time.monotonic()
        self._expire_observed(now)
        if not self._observer_pending:
            self._observer_pressure.idle(now)
        return {"fidelity": self._observer_pressure.fidelity,
                "derivation_ms": round(self._observer_pressure.work_ms, 3),
                "pending_codecs": len(self._observer_pending),
                "cached_frames": len(self._observer_frames),
                "retained_bytes": sum(held[2].size_bytes for held in self._observer_frames.values()),
                "pressure_basis": "cached derivation time and observer queue only"}

    def _observed_done(self, key: tuple[str, str], task: asyncio.Task[FrameReading]) -> None:
        now = time.monotonic()
        started = self._observer_started.pop(key, now)
        self._observer_pressure.observe(now, max(0, now - started))
        if self._observer_pending.get(key) is task:
            self._observer_pending.pop(key, None)
        if not task.cancelled():
            task.exception()  # consume failures even when the last caller was cancelled

    async def observed_stream(self, device_id: str, channel_id: str, *, viewer_id: str,
                              max_width: int = 640, fps: float = 5.0,
                              scope_check: Callable[[], None] | None = None) -> AsyncIterator[FrameReading]:
        """Latest-only observer stream; last subscriber drops only monitor state."""
        context = self._registry.context(device_id)
        channel = context.channel(channel_id) if context is not None else None
        if channel is None or not channel.is_media:
            raise TransportError("No declared frame channel", failure_code="unknown_channel")
        key = (device_id, channel_id)
        if key not in self._observer_profiles and len(self._observer_profiles) >= self._observer_channels:
            raise TransportError("Observer channel capacity is busy", failure_code="observer_busy")
        profiles = self._observer_profiles.setdefault(key, {})
        if len(profiles) >= 32:
            raise TransportError("Observer viewer capacity is busy", failure_code="observer_busy")
        profiles[viewer_id] = 320 if max_width <= 320 else 640
        cadence = self._effective_fps(channel, min(5.0, max(0.1, float(fps))))
        interval = 1.0 / cadence if cadence > 0 else 0.5
        previous = ""
        try:
            while True:
                if scope_check is not None:
                    scope_check()
                try:
                    frame = await self.observed_frame(device_id, channel_id, max_width=max_width)
                    if frame.frame_id != previous:
                        previous = frame.frame_id
                        yield frame
                except TransportError as exc:
                    if exc.failure_code != "observer_busy":
                        raise
                await asyncio.sleep(max(interval, .5 if self._observer_pressure.level else .2))
        finally:
            profiles.pop(viewer_id, None)
            if not profiles:
                self._observer_profiles.pop(key, None)
                self._observer_frames.pop(key, None)
                # Pending codec work is bounded and may drain, never cancelled task work.
                task = self._observer_pending.get(key)
                if task is not None:
                    task.add_done_callback(lambda _: self._observer_frames.pop(key, None) if key not in self._observer_profiles else None)

    async def observe(self, device_id: str, channel_id: str, *, viewer_id: str = "") -> None:
        """Register a scalar preview owner without opening/reading its transport."""
        context = self._registry.context(device_id)
        if context is None or context.channel(channel_id) is None:
            raise TransportError(
                f"unknown channel {device_id}.{channel_id}", failure_code="unknown_channel"
            )
        key = (device_id, channel_id)
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            lease = self._leases.get(key)
            if lease is None:
                lease = self._open_lease(device_id, channel_id)
            self._touch(lease, viewer_id)
            self._ensure_sweeper()

    async def release(
        self, device_id: str, channel_id: str, *, viewer_id: str = "", reason: str = "explicit"
    ) -> dict[str, Any]:
        """Release one viewer immediately; only the last one closes physical hardware."""
        key = (device_id, channel_id)
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            lease = self._leases.get(key)
            if lease is None:
                return {"released": False, "active_viewers": 0}
            viewer = self._viewer(viewer_id)
            for stop in lease.stream_stops.pop(viewer, ()):
                stop.set()
            lease.viewers.pop(viewer, None)
            if lease.viewers:
                lease.last_request_at = max(lease.viewers.values())
                return {"released": False, "active_viewers": len(lease.viewers)}
            await self._release(key, reason=reason)
            return {"released": True, "active_viewers": 0}

    @staticmethod
    def _viewer(viewer_id: str) -> str:
        value = str(viewer_id or "").strip()
        return value[:128] if value else _LEGACY_VIEWER_ID

    @staticmethod
    def _holder(channel_id: str) -> str:
        return f"preview:{channel_id}"

    def _open_lease(self, device_id: str, channel_id: str) -> _Lease:
        """Create a lease and hold its device, so another party's release cannot close it."""
        lease = _Lease(device_id=device_id, channel_id=channel_id)
        self._leases[(device_id, channel_id)] = lease
        self._registry.hold(device_id, self._holder(channel_id))
        return lease

    def _touch(self, lease: _Lease, viewer_id: str) -> None:
        now = time.monotonic()
        lease.viewers[self._viewer(viewer_id)] = now
        lease.last_request_at = now

    def _effective_fps(self, channel: Any, requested: float) -> float:
        """Return a requested cadence bounded by declaration and runtime policy."""
        declared = max(0.0, float(getattr(channel, "max_frame_rate_hz", 0.0) or 0.0))
        choices = [limit for limit in (declared, self._max_fps) if limit > 0]
        hard_limit = min(choices) if choices else 0.0
        try:
            candidate = float(requested or hard_limit)
        except (TypeError, ValueError):
            candidate = hard_limit
        if not math.isfinite(candidate):
            candidate = hard_limit
        candidate = max(0.0, candidate)
        return min(candidate, hard_limit) if hard_limit > 0 else candidate

    def _bounded_width(self, requested: int) -> int:
        try:
            candidate = max(0, int(requested or self._max_width))
        except (TypeError, ValueError, OverflowError):
            candidate = self._max_width
        return min(candidate, self._max_width) if self._max_width > 0 else candidate

    def _bounded_quality(self, requested: int) -> int:
        try:
            candidate = max(1, min(100, int(requested or self._quality or 75)))
        except (TypeError, ValueError, OverflowError):
            candidate = self._quality or 75
        return min(candidate, self._quality) if self._quality > 0 else candidate

    def active(self) -> tuple[dict[str, Any], ...]:
        """Report live previews, so a board or `leap hw status` can show what is on."""
        now = time.monotonic()
        return tuple(
            {
                "device_id": lease.device_id,
                "channel_id": lease.channel_id,
                "frames_served": lease.frames_served,
                "viewers": len(lease.viewers),
                "frame_age_ms": round(lease.last_capture_age_ms, 1),
                "profile": lease.last_profile or (),
                "idle_s": round(now - lease.last_request_at, 1),
            }
            for lease in sorted(self._leases.values(), key=lambda item: item.device_id)
        )

    def _ensure_sweeper(self) -> None:
        if not self._closed and (self._sweeper is None or self._sweeper.done()):
            self._sweeper = asyncio.create_task(self._sweep(), name="hw-preview-sweeper")

    async def _sweep(self) -> None:
        """Release devices nobody has asked about. Runs only while leases exist."""
        try:
            while self._leases or self._observer_frames:
                await asyncio.sleep(_SWEEP_INTERVAL_S)
                cutoff = time.monotonic() - self._idle_timeout_s
                self._expire_observed(time.monotonic())
                for key, lease in list(self._leases.items()):
                    stale = [
                        viewer for viewer, seen_at in lease.viewers.items() if seen_at <= cutoff
                    ]
                    for viewer in stale:
                        for stop in lease.stream_stops.pop(viewer, ()):
                            stop.set()
                        lease.viewers.pop(viewer, None)
                    if not lease.viewers:
                        await self._release(key, reason="idle_timeout")
                    else:
                        lease.last_request_at = max(lease.viewers.values())
        except asyncio.CancelledError:
            return
        except Exception as exc:  # noqa: BLE001 - the sweeper must never die silently
            logger.warning("Preview sweeper failed: %s", exc, exc_info=True)

    async def _release(self, key: tuple[str, str], *, reason: str) -> None:
        lease = self._leases.pop(key, None)
        if lease is None:
            return
        for stops in lease.stream_stops.values():
            for stop in stops:
                stop.set()
        logger.info(
            "Preview released (%s): %s.%s (%d frame(s) served)",
            reason,
            lease.device_id,
            lease.channel_id,
            lease.frames_served,
        )
        # Dropping the transport is what actually powers the device down: the registry
        # caches it, so without this the camera stays claimed for the life of the
        # process even though nothing is watching. The registry closes it only when
        # this lease was the last holder -- another channel's preview or a remote frame
        # consumer keeps it open -- and does so under the device-I/O lock, so Stop
        # cannot tear down a level reader in the middle of its analysis-window read.
        await self._registry.release_hold(lease.device_id, self._holder(lease.channel_id))

    async def close(self) -> None:
        """Release every preview. Registered as a teardown effect; never raises."""
        self._closed = True
        sweeper, self._sweeper = self._sweeper, None
        if sweeper is not None:
            sweeper.cancel()
            await asyncio.gather(sweeper, return_exceptions=True)
        pending = list(self._observer_pending.values())
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._observer_frames.clear()
        self._observer_profiles.clear()
        for key in list(self._leases):
            try:
                await self._release(key, reason="broker_close")
            except Exception as exc:  # noqa: BLE001 - teardown must not propagate
                logger.debug("preview release failed for %s: %s", key, exc)


__all__ = ["DEFAULT_IDLE_TIMEOUT_S", "PreviewBroker"]
