# Copyright (c) Alibaba, Inc. and its affiliates.
"""Optional session-owned WebRTC DSP; no device acquisition or ambient worker."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from leapflow.domain.media_stream import MediaFormat, MediaStreamConfig
from leapflow.hardware.transport import TransportError


async def _drain_worker(worker: asyncio.Future[Any]) -> Any:
    cancelled = None
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError as exc:
            cancelled = exc
    result = worker.result()
    if cancelled is not None:
        raise cancelled
    return result


class WebRTCAudioProcessor:
    """Serialize native capture/reverse processing on one bounded owned worker.

    LiveKit APM accepts exactly 10-ms PCM16 frames. VAD uses the processed
    mono PCM; incomplete capture samples remain bounded until the next frame
    or an explicit flush. SDK handle destruction occurs on the owned worker.
    This supplies DSP, not qualified acoustic echo cancellation or voice stop.
    """

    def __init__(self, config: MediaStreamConfig, format: MediaFormat) -> None:
        self.config, self.format = config, format
        self._executor: ThreadPoolExecutor | None = None
        self._lock = asyncio.Lock()
        self._capture_lock = asyncio.Lock()
        self._render_lock = asyncio.Lock()
        self._closed = False
        self._closing: asyncio.Task[None] | None = None
        self._apm: Any = None
        self._vad: Any = None
        self._rtc: Any = None
        self._tail = bytearray()
        self._render_tail = bytearray()
        self._resampler: Any = None
        self._render_format: tuple[int, int] | None = None
        self._reason = "disabled" if config.audio_processing == "off" else "not_prepared"
        self._captured = self._rendered = 0
        self._delay_ms = 0

    @classmethod
    async def create(cls, config: MediaStreamConfig, format: MediaFormat) -> WebRTCAudioProcessor:
        processor = cls(config, format)
        if config.audio_processing == "off":
            return processor
        if (format.modality != "audio" or format.codec != "pcm_s16le" or format.channels != 1
                or format.sample_rate not in (8000, 16000, 32000, 48000)
                or max(config.vad_start_s, config.vad_silence_s, config.vad_preroll_s) >= config.audio_turn_s
                or max(config.vad_start_s, config.vad_silence_s, config.vad_preroll_s) *
                format.sample_rate * 2 > min(config.max_audio_turn_bytes, config.max_bytes)):
            processor._reason = "Use mono PCM16 at 8/16/32/48 kHz with VAD windows inside the audio budget"
        else:
            processor._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="session-audio-dsp")
            try:
                await processor._call(processor._initialize)
                processor._reason = ""
                return processor
            except (ImportError, OSError, RuntimeError, TransportError):
                processor._reason = "Install leapflow[audio] and verify the host WebRTC native runtime"
                await processor.aclose()
                processor._closed = False
                processor._closing = None
            except BaseException:
                await processor.aclose()
                raise
        if config.audio_processing == "webrtc":
            raise TransportError(processor._reason, failure_code="media_capability_unavailable")
        return processor

    def _initialize(self) -> None:
        from livekit import rtc
        import webrtcvad

        if any(not callable(getattr(rtc, name, None)) for name in (
                "AudioFrame", "AudioProcessingModule", "AudioResampler")):
            raise RuntimeError("Installed LiveKit does not expose the required host DSP API")
        self._rtc = rtc
        self._vad = webrtcvad.Vad(self.config.vad_mode)
        self._apm = rtc.AudioProcessingModule(
            echo_cancellation=True, noise_suppression=True, high_pass_filter=True)

    async def _call(self, operation: Callable[[], Any]) -> Any:
        if self._closing is not None:
            raise TransportError("Audio DSP is closing", failure_code="media_source_closed")
        async with self._lock:
            if self._closed or self._closing is not None or self._executor is None:
                raise TransportError("Audio DSP is closed or unavailable", failure_code="media_source_closed")
            worker = asyncio.get_running_loop().run_in_executor(self._executor, operation)
            try:
                return await _drain_worker(worker)
            except (OSError, RuntimeError) as exc:
                raise TransportError("Host audio DSP failed; close and re-admit the session",
                                     failure_code="media_source_lost") from exc

    def _frame(self, payload: bytes, rate: int, channels: int) -> Any:
        return self._rtc.AudioFrame(bytearray(payload), sample_rate=rate,
                                   num_channels=channels, samples_per_channel=rate // 100)

    async def capture(self, payload: bytes, *, format: MediaFormat) -> tuple[tuple[bytes, bool], ...]:
        if format != self.format or not isinstance(payload, bytes) or not payload or len(payload) % 2:
            raise TransportError("DSP requires continuous declared PCM16", failure_code="media_invalid_attachment")
        if len(payload) > min(self.config.max_bytes, self.config.max_audio_turn_bytes):
            raise TransportError("Capture DSP input exceeds its session byte budget", failure_code="media_source_lost")

        def process() -> tuple[tuple[bytes, bool], ...]:
            self._tail.extend(payload)
            size = format.sample_rate // 100 * 2
            complete = len(self._tail) // size * size
            blocks = []
            for offset in range(0, complete, size):
                frame = self._frame(bytes(self._tail[offset:offset + size]), format.sample_rate, 1)
                self._apm.process_stream(frame)
                pcm = frame.data.tobytes()
                blocks.append((pcm, bool(self._vad.is_speech(pcm, format.sample_rate))))
                self._captured += 1
            del self._tail[:complete]
            return tuple(blocks)
        if self._capture_lock.locked():
            raise TransportError("Capture DSP must be ordered", failure_code="media_source_busy")
        async with self._capture_lock:
            return await self._call(process)

    async def render(self, payload: bytes, *, sample_rate: int, channels: int, delay_ms: int) -> None:
        if (type(sample_rate) is not int or sample_rate not in (8000, 16000, 24000, 32000, 48000)
                or type(channels) is not int or channels not in (1, 2)
                or type(delay_ms) is not int or delay_ms < 0
                or not isinstance(payload, bytes) or len(payload) != sample_rate // 100 * channels * 2):
            raise TransportError("Reverse DSP needs one paced 10-ms PCM16 frame and measured delay",
                                 failure_code="media_invalid_attachment")
        def process() -> None:
            self._apm.set_stream_delay_ms(delay_ms)
            frame = self._frame(payload, sample_rate, channels)
            if sample_rate == 24000:
                if self._render_format != (sample_rate, channels):
                    self._render_tail.clear()
                    try:
                        self._resampler = self._rtc.AudioResampler(sample_rate, self.format.sample_rate,
                                                                   num_channels=channels)
                    except Exception as exc:
                        if type(exc) is not Exception:
                            raise
                        raise RuntimeError("Native reverse resampler could not be prepared") from exc
                try:
                    resampled_frames = self._resampler.push(frame)
                except Exception as exc:
                    if type(exc) is not Exception:
                        raise
                    raise RuntimeError("Native reverse resampling failed") from exc
                for resampled in resampled_frames:
                    self._render_tail.extend(resampled.data.tobytes())
                size = self.format.sample_rate // 100 * channels * 2
                complete = len(self._render_tail) // size * size
                for offset in range(0, complete, size):
                    self._apm.process_reverse_stream(self._frame(
                        bytes(self._render_tail[offset:offset + size]), self.format.sample_rate, channels))
                    self._rendered += 1
                del self._render_tail[:complete]
            else:
                self._apm.process_reverse_stream(frame)
                self._rendered += 1
            self._render_format = (sample_rate, channels)
            self._delay_ms = delay_ms
        if self._render_lock.locked():
            raise TransportError("Reverse DSP must be paced and ordered", failure_code="media_source_busy")
        async with self._render_lock:
            await self._call(process)

    async def flush_capture(self) -> bytes:
        def flush() -> bytes:
            tail = bytes(self._tail)
            self._tail.clear()
            return tail
        return await self._call(flush)

    async def reset(self) -> None:
        if not self.status()["available"]:
            return
        def reset() -> None:
            self._tail.clear()
            self._render_tail.clear()
            self._resampler = self._render_format = None
            self._apm = self._vad = None
            self._initialize()
        await self._call(reset)

    def status(self) -> dict[str, object]:
        return {"backend": "webrtc", "available": not self._closed and self._closing is None and not self._reason,
                "reason": self._reason, "closed": self._closed,
                "capture_frames": self._captured, "render_frames": self._rendered,
                "remainder_bytes": len(self._tail), "render_remainder_bytes": len(self._render_tail),
                "render_delay_ms": self._delay_ms, "vad_mode": self.config.vad_mode,
                "aec_qualified": False, "barge_in_qualified": False}

    async def aclose(self) -> None:
        if self._closing is None:
            self._closing = asyncio.create_task(self._dispose())
        await _drain_worker(self._closing)

    async def _dispose(self) -> None:
        async with self._lock:
            executor = self._executor
            if executor is not None:
                def release() -> None:
                    self._tail.clear()
                    self._render_tail.clear()
                    self._resampler = self._render_format = None
                    self._apm = self._vad = self._rtc = None
                worker = asyncio.get_running_loop().run_in_executor(executor, release)
                try:
                    await _drain_worker(worker)
                finally:
                    await asyncio.to_thread(executor.shutdown, wait=True)
            self._executor = None
            self._closed = True
