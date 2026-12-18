# Copyright (c) Alibaba, Inc. and its affiliates.
"""Optional local ASR/TTS factories. Discovery does not load models or run executables."""
from __future__ import annotations

import asyncio
import io
import json
import shutil
import threading
import uuid
import wave
from pathlib import Path
from typing import Any

from leapflow.domain.events import RecordScope
from leapflow.domain.model_stream import ModelStreamEvent, ModelStreamInput, ModelStreamLimits
from leapflow.domain.model_service import ServiceSpec
from leapflow.llm.services.protocol import ServiceError


class _LocalStream:
    def __init__(self, limits: ModelStreamLimits) -> None:
        self.limits = limits
        self.epoch = 0
        self.closed = False
        self._events: asyncio.Queue[ModelStreamEvent | ServiceError] = asyncio.Queue(maxsize=8)

    def emit(self, event: ModelStreamEvent) -> None:
        if self.closed or event.epoch != self.epoch:
            return
        try:
            self._events.put_nowait(event)
        except asyncio.QueueFull as exc:
            raise ServiceError("Local audio output overflow; reset the stream", code="model_busy") from exc

    async def receive(self) -> ModelStreamEvent:
        if self.closed:
            raise ServiceError("Audio stream closed", code="model_capability_removed")
        event = await self._events.get()
        if isinstance(event, ServiceError):
            raise event
        return event

    def clear(self) -> None:
        while not self._events.empty():
            self._events.get_nowait()

    async def aclose(self) -> None:
        self.closed = True
        self.clear()


class VoskStream(_LocalStream):
    def __init__(self, model: Any, recognizer_type: Any, limits: ModelStreamLimits) -> None:
        super().__init__(limits)
        self._model, self._recognizer_type = model, recognizer_type
        self._recognizer: Any = None
        self._format: tuple[int, int, str] | None = None
        self._lock = threading.Lock()
        self._utterance = uuid.uuid4().hex
        self._revision = 0
        self._speaking = False

    def _transcribe(self, item: ModelStreamInput) -> tuple[str, bool]:
        with self._lock:
            if item.kind == "commit":
                return (json.loads(self._recognizer.FinalResult()).get("text", ""), True) if self._recognizer else ("", True)
            if item.kind == "gap":
                self._recognizer = None
                self._format = None
                return "", False
            ref = item.media
            if ref is None or ref.format.modality != "audio" or ref.format.codec != "pcm_s16le" or ref.format.channels != 1:
                raise ServiceError("Vosk requires admitted mono PCM16 audio", code="model_invalid_request")
            format = (ref.format.sample_rate, ref.format.channels, ref.format.codec)
            if self._format is not None and format != self._format:
                raise ServiceError("Audio format changed without a gap", code="model_invalid_request")
            if len(item.payload) % 2:
                raise ServiceError("PCM16 sample alignment required", code="model_invalid_request")
            if self._recognizer is None:
                self._recognizer = self._recognizer_type(self._model, ref.format.sample_rate)
                self._format = format
            final = bool(self._recognizer.AcceptWaveform(item.payload))
            result = json.loads(self._recognizer.Result() if final else self._recognizer.PartialResult())
            return result.get("text" if final else "partial", ""), final

    async def send(self, item: ModelStreamInput) -> None:
        text, final = await asyncio.to_thread(self._transcribe, item)
        if self.closed or item.epoch != self.epoch:
            return
        if item.kind == "gap":
            self._speaking = False
            self._utterance = uuid.uuid4().hex
            self._revision = 0
            self.emit(ModelStreamEvent("gap", self.epoch))
            return
        if text and not self._speaking:
            self._speaking = True
            self.emit(ModelStreamEvent("speech_started", self.epoch, self._utterance))
        if text:
            self._revision += 1
            self.emit(ModelStreamEvent("transcript", self.epoch, self._utterance,
                                       self._revision, text, committed=final))
        if final:
            self._speaking = False
            self._utterance = uuid.uuid4().hex
            self._revision = 0

    async def cancel(self, epoch: int) -> None:
        self.epoch = epoch
        self.clear()
        await asyncio.to_thread(self._transcribe, ModelStreamInput("gap", epoch))
        self._speaking = False
        self._utterance = uuid.uuid4().hex
        self._revision = 0


class VoskStreamFactory:
    provider_id = "vosk"
    tasks = ("asr",)

    async def create_stream(self, spec: ServiceSpec, *, scope: RecordScope,
                            credential: str, limits: ModelStreamLimits) -> VoskStream:
        if spec.processing_location != "local" or spec.task not in self.tasks:
            raise ServiceError("Vosk is a local ASR capability", code="model_provider_unsupported")
        path = Path(spec.model).expanduser()
        if not path.is_absolute() or not path.is_dir():
            raise ServiceError("Configure an existing absolute Vosk model directory; no model is downloaded",
                               code="model_capability_unavailable")
        try:
            from vosk import KaldiRecognizer, Model
        except ImportError as exc:
            raise ServiceError("Optional Vosk dependency unavailable", code="model_capability_unavailable") from exc
        try:
            model = await asyncio.to_thread(Model, str(path))
        except Exception as exc:  # Vosk reports invalid model resources using its SDK exception.
            raise ServiceError("Configured Vosk model could not be loaded", code="model_capability_unavailable") from exc
        return VoskStream(model, KaldiRecognizer, limits)


class EspeakStream(_LocalStream):
    def __init__(self, executable: str, voice: str, limits: ModelStreamLimits) -> None:
        super().__init__(limits)
        self._executable, self._voice = executable, voice
        self._process: asyncio.subprocess.Process | None = None
        self._job: asyncio.Task[None] | None = None

    async def _stop(self) -> None:
        process = self._process
        if process is not None and process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()
        self._process = None

    async def send(self, item: ModelStreamInput) -> None:
        """Acknowledge one bounded synthesis job, not its playback-paced drain."""
        if self.closed or item.epoch != self.epoch:
            raise ServiceError("Synthesis input is closed or obsolete", code="model_stale_input")
        if item.kind != "text":
            if item.kind == "gap":
                await self._cancel_job()
                self.clear()
            self.emit(ModelStreamEvent("completed", item.epoch))
            return
        if self._job is not None and not self._job.done():
            raise ServiceError("Synthesis job already active", code="model_busy")
        if len(item.text.encode()) > self.limits.max_input_bytes:
            raise ServiceError("Synthesis text exceeds the input budget", code="model_stream_budget")
        self._job = asyncio.create_task(self._run_job(item), name="local-synthesis")

    async def _run_job(self, item: ModelStreamInput) -> None:
        try:
            await self._synthesize(item)
        except (ServiceError, OSError, ValueError, EOFError, wave.Error, asyncio.TimeoutError) as exc:
            if not self.closed and item.epoch == self.epoch:
                self.clear()
                error = exc if isinstance(exc, ServiceError) else ServiceError(
                    "Local synthesis failed; inspect the configured executable", code="model_provider_failed")
                self._events.put_nowait(error)

    async def _put_event(self, event: ModelStreamEvent) -> None:
        if self.closed or event.epoch != self.epoch:
            return
        duration = len(event.payload) / (event.sample_rate * event.channels * 2) if event.payload else 0.0
        await asyncio.wait_for(self._events.put(event), self.limits.operation_timeout_s + duration)

    async def _synthesize(self, item: ModelStreamInput) -> None:
        process = await asyncio.wait_for(asyncio.create_subprocess_exec(
            self._executable, "--stdout", "-v", self._voice, "--stdin",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        ), self.limits.operation_timeout_s)
        self._process = process
        try:
            process.stdin.write(item.text.encode("utf-8"))
            await asyncio.wait_for(process.stdin.drain(), self.limits.operation_timeout_s)
            process.stdin.close()
            data = bytearray()
            while chunk := await asyncio.wait_for(
                process.stdout.read(min(65536, self.limits.max_output_bytes + 1 - len(data))),
                self.limits.operation_timeout_s,
            ):
                data.extend(chunk)
                if len(data) > self.limits.max_output_bytes:
                    raise ServiceError("Synthesis exceeds the output budget", code="model_stream_budget")
            await asyncio.wait_for(process.wait(), self.limits.operation_timeout_s)
            if process.returncode:
                raise ServiceError("Local synthesizer failed", code="model_provider_failed")
            with wave.open(io.BytesIO(bytes(data)), "rb") as audio:
                if audio.getsampwidth() != 2 or audio.getnchannels() != 1:
                    raise ServiceError("Synthesizer returned unsupported PCM", code="model_invalid_output")
                rate = audio.getframerate()
                pcm = audio.readframes(len(data) // 2)
            # A bounded chunk is emitted per event; no raw audio enters EventBus.
            width = max(2, int(rate * 0.02) * 2)
            for offset in range(0, len(pcm), width):
                await self._put_event(ModelStreamEvent("audio", item.epoch, payload=pcm[offset:offset + width],
                                                      sample_rate=rate, channels=1))
                if self.closed or item.epoch != self.epoch:
                    return
            await self._put_event(ModelStreamEvent("completed", item.epoch))
        finally:
            await self._stop()

    async def _cancel_job(self) -> None:
        job = self._job
        if job is not None:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
        self._job = None
        await self._stop()

    async def cancel(self, epoch: int) -> None:
        self.epoch = epoch
        await self._cancel_job()
        self.clear()

    async def aclose(self) -> None:
        await super().aclose()
        await self._cancel_job()


class EspeakStreamFactory:
    provider_id = "espeak-ng"
    tasks = ("tts",)

    async def create_stream(self, spec: ServiceSpec, *, scope: RecordScope,
                            credential: str, limits: ModelStreamLimits) -> EspeakStream:
        if spec.processing_location != "local" or spec.task not in self.tasks:
            raise ServiceError("eSpeak is a local TTS capability", code="model_provider_unsupported")
        executable = shutil.which("espeak-ng")
        if executable is None:
            raise ServiceError("Optional espeak-ng executable unavailable", code="model_capability_unavailable")
        if not spec.model or spec.model.startswith("-"):
            raise ServiceError("Configure an explicit synthesis voice", code="model_invalid_request")
        return EspeakStream(executable, spec.model, limits)


stream_factories = (VoskStreamFactory(), EspeakStreamFactory())
