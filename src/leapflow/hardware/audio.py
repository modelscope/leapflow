# Copyright (c) Alibaba, Inc. and its affiliates.
"""Optional node-local PCM capture/playback; device opening is explicit and lazy."""
from __future__ import annotations

import asyncio
import math
import time
from typing import Any, Callable

from leapflow.domain.media_stream import AudioDuplexProcessor, MediaFormat, MediaPacket
from leapflow.hardware.transport import TransportError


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


async def _close_stream(stream: Any, worker: asyncio.Task[Any] | None,
                        retain: Callable[[Any], None]) -> None:
    """Release ownership only after abort, I/O drain and verified native close."""
    try:
        await asyncio.to_thread(stream.abort)
    finally:
        if worker is not None:
            await asyncio.gather(worker, return_exceptions=True)
        await asyncio.to_thread(stream.close)
        retain(None)


class DeviceAudioSource:
    """Ordered PCM16 blocks with explicit overflow and sample-range identities.

    Construction never opens a microphone. The attachment calls ``open`` only
    after source consent and scoped stream admission. Native device time is not
    inferred from host arrival; no AEC or certified speech-stop claim is made.
    """

    def __init__(self, device: int | str, *, sample_rate: int, channels: int,
                 chunk_s: float, source_epoch: str) -> None:
        self.format = MediaFormat("audio", "pcm_s16le", sample_rate=sample_rate, channels=channels)
        if not source_epoch or not math.isfinite(chunk_s) or chunk_s <= 0:
            raise ValueError("Declared source epoch and positive audio chunk duration required")
        self.device, self.source_epoch = device, source_epoch
        self.frames = round(sample_rate * chunk_s)
        if self.frames <= 0:
            raise ValueError("Audio chunk must contain samples")
        self._stream: Any = None
        self._worker: asyncio.Task[Any] | None = None
        self._sequence = 0
        self._samples = 0
        self._epoch = 0
        self._closed = False
        self._lifecycle = asyncio.Lock()

    @property
    def closed(self) -> bool:
        """A close request is not device disposal while native cleanup is pending."""
        return self._closed and self._stream is None and not self._lifecycle.locked()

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
                    stream, self._worker, lambda value: setattr(self, "_stream", value))))
                raise TransportError("Audio source closed during opening", failure_code="media_source_closed")
            return self

    async def read(self) -> MediaPacket:
        if self._closed or self._stream is None:
            raise TransportError("Audio source is not open", failure_code="media_source_closed")
        if self._worker is not None and not self._worker.done():
            raise TransportError("Audio reads must be ordered", failure_code="media_source_busy")
        self._worker = asyncio.create_task(asyncio.to_thread(self._stream.read, self.frames))
        try:
            data, overflow = await asyncio.shield(self._worker)
        except _backend().PortAudioError as exc:
            raise TransportError("Audio capture failed", failure_code="media_source_lost") from exc
        payload = bytes(data)
        if self._closed or len(payload) != self.frames * self.format.channels * 2:
            raise TransportError("Audio capture was closed or incomplete", failure_code="media_source_lost")
        if overflow:
            self._epoch += 1
            self._samples = 0
        start = self._samples
        self._samples += self.frames
        self._sequence += 1
        return MediaPacket(payload, self._sequence,
            f"{self.source_epoch}:{self._epoch}:{start}:{self._samples}", self.format,
            time.monotonic(), time.time(), duration_s=self.frames / self.format.sample_rate,
            identity_verified=True, discontinuity="audio_device_overflow" if overflow else "")

    async def aclose(self) -> None:
        self._closed = True
        async with self._lifecycle:
            stream = self._stream
            if stream is not None:
                await _drain_disposal(asyncio.create_task(_close_stream(
                    stream, self._worker, lambda value: setattr(self, "_stream", value))))


class DeviceAudioPlayback:
    """Session-owned PCM output; abort discards output rather than draining it."""

    def __init__(self, device: int | str) -> None:
        self.device = device
        self._stream: Any = None
        self._format: tuple[int, int] | None = None
        self._worker: asyncio.Task[Any] | None = None
        self._epoch = 0
        self._closed = False
        self._lock = asyncio.Lock()
        self._stopping: asyncio.Task[None] | None = None
        self._processor: AudioDuplexProcessor | None = None

    def bind_processor(self, processor: AudioDuplexProcessor) -> None:
        if self._stream is not None or self._closed or self._processor is not None:
            raise ValueError("Bind audio DSP once before opening session playback")
        self._processor = processor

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
                    await self._write(payload)
                else:
                    size = sample_rate // 100 * channels * 2
                    due = time.monotonic()
                    for offset in range(0, len(payload), size):
                        if self._closed or epoch != self._epoch:
                            return
                        block = payload[offset:offset + size]
                        latency = float(self._stream.latency)
                        if not math.isfinite(latency) or latency < 0:
                            raise TransportError("Output latency is unavailable; re-admit host audio",
                                                 failure_code="media_capability_unavailable")
                        await self._processor.render(block.ljust(size, b"\0"),
                            sample_rate=sample_rate, channels=channels,
                            delay_ms=max(0, round(latency * 1000)))
                        if self._closed or epoch != self._epoch:
                            return
                        await self._write(block)
                        due = max(due + len(block) / (sample_rate * channels * 2), time.monotonic())
                        await asyncio.sleep(max(0, due - time.monotonic()))
            except asyncio.CancelledError:
                await self.stop()
                raise
            except _backend().PortAudioError as exc:
                raise TransportError("Audio playback failed", failure_code="media_playback_lost") from exc

    async def _write(self, payload: bytes) -> None:
        self._worker = asyncio.create_task(asyncio.to_thread(self._stream.write, payload))
        await asyncio.shield(self._worker)

    async def stop(self) -> None:
        self._epoch += 1
        self._format = None
        # Stop cannot take the playback lock: a blocked write holds it. All
        # callers join one exact shutdown instead of racing native close calls.
        if self._stopping is None or self._stopping.done():
            stream = self._stream
            if stream is None:
                return
            self._stopping = asyncio.create_task(_close_stream(
                stream, self._worker, lambda value: setattr(self, "_stream", value)))
        await _drain_disposal(self._stopping)

    async def aclose(self) -> None:
        self._closed = True
        await self.stop()
