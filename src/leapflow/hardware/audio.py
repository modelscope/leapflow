# Copyright (c) Alibaba, Inc. and its affiliates.
"""Optional node-local PCM capture/playback; device opening is explicit and lazy.

Native device I/O is entered only when the backend reports frames available
(``read_available`` / ``write_available``). Blocking PortAudio calls are avoided:
the CoreAudio blocking read loop spins on ``Pa_Sleep`` while its ring buffer is
empty without observing stream stop state, so aborting a pending blocking read
cannot wake it and shutdown would hang.
"""
from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from collections import deque
from typing import Any, Callable

from leapflow.domain.media_stream import AudioDuplexProcessor, MediaFormat, MediaPacket
from leapflow.hardware.transport import TransportError

logger = logging.getLogger(__name__)

_POLL_INTERVAL_S = 0.005
"""How often a pending device read or paced write re-checks frame availability."""


def _backend() -> Any:
    try:
        import sounddevice
    except ImportError as exc:
        raise TransportError("Optional sounddevice audio backend unavailable", failure_code="media_capability_unavailable") from exc
    return sounddevice


async def _open_stream(kind: str, retain: Callable[[Any], None], **kwargs: Any) -> Any:
    """Drain opening workers; failed disposal keeps the exact device with its owner."""
    backend = _backend()
    factory = getattr(backend, kind)
    def construct() -> tuple[Any, BaseException | None]:
        stream = factory(**kwargs)
        try:
            stream.start()
        except BaseException as error:
            return stream, error
        return stream, None

    cancelled: asyncio.CancelledError | None = None

    async def drain(task: asyncio.Task[Any]) -> Any:
        nonlocal cancelled
        while True:
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError as error:
                if task.cancelled():
                    raise
                cancelled = error

    task = asyncio.create_task(asyncio.to_thread(construct))
    try:
        stream, error = await drain(task)
        if cancelled is not None or error is not None:
            retain(stream)
            await drain(asyncio.create_task(asyncio.to_thread(stream.close)))
            retain(None)
            if cancelled is not None:
                raise cancelled
            raise error
        return stream
    except backend.PortAudioError as exc:
        raise TransportError("Declared audio device is unavailable", failure_code="media_capability_unavailable") from exc


async def _drain_disposal(task: asyncio.Task[None]) -> None:
    """Keep private shutdown alive through repeated caller cancellation."""
    cancelled: asyncio.CancelledError | None = None
    while True:
        try:
            await asyncio.shield(task)
            break
        except asyncio.CancelledError as error:
            if task.cancelled():
                raise
            cancelled = error
    if cancelled is not None:
        raise cancelled


async def _close_stream(stream: Any, retain: Callable[[Any], None]) -> None:
    """Abort pending device audio, then close the native handle and release ownership."""
    try:
        await asyncio.to_thread(stream.abort)
    finally:
        await asyncio.to_thread(stream.close)
        retain(None)


class DeviceAudioSource:
    """Ordered PCM16 blocks with explicit overflow and sample-range identities.

    Construction never opens a microphone. The attachment calls ``open`` only
    after source consent and scoped stream admission. Native device time is not
    inferred from host arrival; no AEC or certified speech-stop claim is made.
    """

    def __init__(self, device: int | str, *, sample_rate: int, channels: int,
                 chunk_s: float, source_epoch: str, max_buffer_bytes: int | None = None) -> None:
        self.format = MediaFormat("audio", "pcm_s16le", sample_rate=sample_rate, channels=channels)
        if not source_epoch or not math.isfinite(chunk_s) or chunk_s <= 0:
            raise ValueError("Declared source epoch and positive audio chunk duration required")
        self.device, self.source_epoch = device, source_epoch
        self.frames = round(sample_rate * chunk_s)
        if self.frames <= 0:
            raise ValueError("Audio chunk must contain samples")
        self._stream: Any = None
        self._reading = False
        self._sequence = 0
        self._samples = 0
        self._epoch = 0
        self._closed = False
        self._lifecycle = asyncio.Lock()
        self._buffer_limit = self.frames * channels * 2 if max_buffer_bytes is None else max_buffer_bytes
        if type(self._buffer_limit) is not int or self._buffer_limit < self.frames * channels * 2:
            raise ValueError("Capture buffer must accommodate a complete declared chunk")
        self._packets: deque[MediaPacket] = deque()
        self._buffer_bytes = 0
        self._buffer_lock = threading.Lock()
        self._stop_capture = threading.Event()
        self._reader: threading.Thread | None = None
        self._capture_error: TransportError | None = None

    @property
    def closed(self) -> bool:
        """A close request is not device disposal while native cleanup is pending."""
        return (self._closed and self._stream is None and self._reader is None
                and not self._lifecycle.locked())

    def capture_latency_s(self) -> float | None:
        """Report the open input stream's measured buffer latency when available."""
        if self._closed or self._stream is None:
            return None
        try:
            latency = float(self._stream.latency)
        except (AttributeError, TypeError, ValueError):
            return None
        return latency if math.isfinite(latency) and latency >= 0 else None

    async def open(self) -> DeviceAudioSource:
        async with self._lifecycle:
            if self._closed or self._stream is not None:
                raise ValueError("Audio source is already open or closed")
            try:
                stream = await _open_stream("RawInputStream", lambda value: setattr(self, "_stream", value), device=self.device,
                    samplerate=self.format.sample_rate, channels=self.format.channels,
                    dtype="int16", blocksize=self.frames)
            except BaseException:
                self._closed = True
                raise
            self._stream = stream
            if self._closed:
                await _drain_disposal(asyncio.create_task(_close_stream(
                    stream, lambda value: setattr(self, "_stream", value))))
                raise TransportError("Audio source closed during opening", failure_code="media_source_closed")
            self._reader = threading.Thread(target=self._capture, args=(stream,),
                                            name=f"audio-capture-{self.source_epoch}", daemon=True)
            try:
                self._reader.start()
            except RuntimeError:
                self._reader = None
                self._closed = True
                await _drain_disposal(asyncio.create_task(_close_stream(
                    stream, lambda value: setattr(self, "_stream", value))))
                raise
            return self

    def _capture(self, stream: Any) -> None:
        """Drain ready native samples independently of model/tool scheduling.

        The thread owns native reads only; the session's normal signal pump still
        owns admission. No blocking read is entered without ready frames, and the
        byte-bounded handoff reports loss rather than concealing an overrun.
        """
        backend = None
        try:
            backend = _backend()
            while not self._stop_capture.is_set():
                if stream.read_available < self.frames:
                    self._stop_capture.wait(_POLL_INTERVAL_S)
                    continue
                data, overflow = stream.read(self.frames)
                payload = bytes(data)
                if len(payload) != self.frames * self.format.channels * 2:
                    raise TransportError("Audio capture was incomplete", failure_code="media_source_lost")
                with self._buffer_lock:
                    overrun = self._buffer_bytes + len(payload) > self._buffer_limit
                    if overflow or overrun:
                        self._epoch += 1
                        self._samples = 0
                        self._packets.clear()
                        self._buffer_bytes = 0
                    start = self._samples
                    self._samples += self.frames
                    self._sequence += 1
                    self._packets.append(MediaPacket(payload, self._sequence,
                        f"{self.source_epoch}:{self._epoch}:{start}:{self._samples}", self.format,
                        time.monotonic(), time.time(), duration_s=self.frames / self.format.sample_rate,
                        identity_verified=True, discontinuity=("audio_device_overflow" if overflow else
                            "audio_capture_overflow" if overrun else "")))
                    self._buffer_bytes += len(payload)
        except Exception as exc:
            logger.exception("Native audio capture stopped")
            native_failure = (isinstance(exc, TransportError)
                              or backend is not None and isinstance(exc, backend.PortAudioError))
            with self._buffer_lock:
                self._capture_error = TransportError("Audio capture failed", failure_code=(
                    "media_source_lost" if native_failure else "internal_defect"))
                self._capture_error.__cause__ = exc

    async def read(self) -> MediaPacket:
        if self._closed or self._stream is None:
            raise TransportError("Audio source is not open", failure_code="media_source_closed")
        if self._reading:
            raise TransportError("Audio reads must be ordered", failure_code="media_source_busy")
        self._reading = True
        try:
            while not self._closed:
                with self._buffer_lock:
                    if self._capture_error is not None:
                        raise self._capture_error
                    if self._packets:
                        packet = self._packets.popleft()
                        self._buffer_bytes -= len(packet.payload)
                        return packet
                await asyncio.sleep(_POLL_INTERVAL_S)
            raise TransportError("Audio capture was closed", failure_code="media_source_lost")
        finally:
            self._reading = False

    async def aclose(self) -> None:
        self._closed = True
        self._stop_capture.set()
        async with self._lifecycle:
            if self._reader is not None:
                await _drain_disposal(asyncio.create_task(asyncio.to_thread(self._reader.join)))
                self._reader = None
            with self._buffer_lock:
                self._packets.clear()
                self._buffer_bytes = 0
            stream = self._stream
            if stream is not None:
                await _drain_disposal(asyncio.create_task(_close_stream(
                    stream, lambda value: setattr(self, "_stream", value))))


class DeviceAudioPlayback:
    """Session-owned PCM output; abort discards output rather than draining it."""

    def __init__(self, device: int | str) -> None:
        self.device = device
        self._stream: Any = None
        self._format: tuple[int, int] | None = None
        self._epoch = 0
        self._closed = False
        self._lock = asyncio.Lock()
        self._io = asyncio.Lock()
        self._running = asyncio.Event()
        self._running.set()
        self._stopping: asyncio.Task[None] | None = None
        self._processor: AudioDuplexProcessor | None = None
        self._capture_latency_s = 0.0

    def bind_processor(self, processor: AudioDuplexProcessor) -> None:
        if self._stream is not None or self._closed or self._processor is not None:
            raise ValueError("Bind audio DSP once before opening session playback")
        self._processor = processor

    def set_capture_latency_s(self, latency_s: float) -> None:
        """Include measured input buffer latency in the echo-reference delay hint."""
        if (type(latency_s) not in (int, float) or not math.isfinite(latency_s)
                or latency_s < 0):
            raise ValueError("Capture latency must be finite and nonnegative")
        self._capture_latency_s = float(latency_s)

    async def pause(self) -> None:
        """Suspend paced output without disposing the device or its audio."""
        self._running.clear()

    async def resume(self) -> None:
        """Continue paused output from the exact block offset."""
        self._running.set()

    async def play(self, payload: bytes, *, sample_rate: int, channels: int) -> None:
        MediaFormat("audio", "pcm_s16le", sample_rate=sample_rate, channels=channels)
        if not payload or len(payload) % (channels * 2):
            raise ValueError("Playback requires complete PCM16 samples")
        if self._processor is not None and (sample_rate not in (8000, 16000, 24000, 32000, 48000)
                                           or channels not in (1, 2)):
            raise TransportError("Host DSP playback requires a supported PCM16 rate/channel format",
                                 failure_code="media_capability_unavailable")
        async with self._lock:
            if self._closed:
                raise TransportError("Playback closed", failure_code="media_source_closed")
            # Each play call owns its pacing state; a stale pause never stalls it.
            self._running.set()
            epoch = self._epoch
            if self._stream is None or self._format != (sample_rate, channels):
                await self.stop()
                epoch = self._epoch
                stream = await _open_stream("RawOutputStream", lambda value: setattr(self, "_stream", value), device=self.device,
                    samplerate=sample_rate, channels=channels, dtype="int16")
                self._stream = stream
                if self._closed or epoch != self._epoch:
                    await self.stop()
                    return
                self._format = (sample_rate, channels)
            if epoch != self._epoch:
                return
            try:
                if self._processor is None:
                    await self._write(payload, channels=channels, epoch=epoch)
                else:
                    size = sample_rate // 100 * channels * 2
                    due = time.monotonic()
                    for offset in range(0, len(payload), size):
                        if self._closed or epoch != self._epoch:
                            return
                        if not self._running.is_set():
                            await self._running.wait()
                            if self._closed or epoch != self._epoch:
                                return
                            due = time.monotonic()
                        block = payload[offset:offset + size]
                        latency = float(self._stream.latency)
                        if not math.isfinite(latency) or latency < 0:
                            raise TransportError("Output latency is unavailable; re-admit host audio",
                                                 failure_code="media_capability_unavailable")
                        await self._processor.render(block.ljust(size, b"\0"),
                            sample_rate=sample_rate, channels=channels,
                            delay_ms=max(0, round((latency + self._capture_latency_s) * 1000)))
                        if self._closed or epoch != self._epoch:
                            return
                        await self._write(block, channels=channels, epoch=epoch)
                        due = max(due + len(block) / (sample_rate * channels * 2), time.monotonic())
                        await asyncio.sleep(max(0, due - time.monotonic()))
            except asyncio.CancelledError:
                await self.stop()
                raise
            except _backend().PortAudioError as exc:
                if self._closed or epoch != self._epoch:
                    return
                raise TransportError("Audio playback failed", failure_code="media_playback_lost") from exc

    async def _write(self, payload: bytes, *, channels: int, epoch: int) -> None:
        frame_bytes = channels * 2
        offset = 0
        async with self._io:
            while offset < len(payload):
                if self._closed or epoch != self._epoch or self._stream is None:
                    return
                if not self._running.is_set():
                    await self._running.wait()
                    continue
                stream = self._stream
                frames = min((len(payload) - offset) // frame_bytes, stream.write_available)
                if frames <= 0:
                    await asyncio.sleep(_POLL_INTERVAL_S)
                    continue
                end = offset + frames * frame_bytes
                stream.write(payload[offset:end])
                offset = end
                await asyncio.sleep(0)

    async def stop(self) -> None:
        self._epoch += 1
        self._format = None
        # Wake a paused writer so disposal can join the I/O lock.
        self._running.set()
        # Stop cannot take the playback lock: a paced write holds it. All callers
        # join one exact shutdown instead of racing native close calls.
        if self._stopping is None or self._stopping.done():
            stream = self._stream
            if stream is None:
                return
            self._stopping = asyncio.create_task(self._dispose_stream(stream))
        await _drain_disposal(self._stopping)

    async def _dispose_stream(self, stream: Any) -> None:
        # Polling writes leave on an epoch change; joining the I/O lock keeps
        # native abort/close from overlapping a write on the same handle.
        async with self._io:
            await _close_stream(stream, lambda value: setattr(self, "_stream", value))

    async def aclose(self) -> None:
        self._closed = True
        await self.stop()
