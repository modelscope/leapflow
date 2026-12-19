# Copyright (c) Alibaba, Inc. and its affiliates.
"""Optional local Qwen ASR: one explicit Session/worker per service generation.

Discovery imports no SDK and performs no I/O. Only explicit acquisition loads an
existing local directory. Cancellation invalidates output, not native execution;
its worker slot and disposal ownership remain retained until actual completion.
"""
from __future__ import annotations

import asyncio
import functools
from collections.abc import Mapping
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from leapflow.domain.events import RecordScope
from leapflow.domain.model_service import ServiceSpec
from leapflow.domain.model_stream import ModelStreamEvent, ModelStreamInput, ModelStreamLimits
from leapflow.llm.services.local_audio import _LocalStream
from leapflow.llm.services.protocol import ServiceError


def _load_session(path: str) -> Any:
    try:
        from mlx_qwen3_asr import Session
    except ImportError as exc:
        raise ServiceError("Install the optional local ASR dependency before acquisition",
                           code="model_capability_unavailable") from exc
    # The pinned SDK downloads when config.json is missing, even for a local
    # directory. Refuse before entering that resolver; tokenizer files are local.
    directory = Path(path)
    if not directory.is_absolute() or not all((directory / name).is_file()
            for name in ("config.json", "vocab.json", "merges.txt")):
        raise ServiceError("The local ASR directory is incomplete; stage the model before acquisition",
                           code="model_capability_unavailable")
    try:
        return Session(model=path)
    except Exception as exc:  # The optional native SDK has no common load exception.
        raise ServiceError("The configured local ASR model could not be loaded",
                           code="model_capability_unavailable") from exc


def _decode(session: Any, pcm: bytes, sample_rate: int, max_tokens: int) -> Any:
    import numpy as np

    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    try:
        return session.transcribe((audio, sample_rate), context="", return_chunks=True,
                                  max_new_tokens=max_tokens, verbose=False)
    except Exception as exc:  # Keep native SDK failures inside the provider boundary.
        raise ServiceError("Local ASR inference failed; inspect the configured model",
                           code="model_provider_failed") from exc


class QwenASRGeneration:
    provider_id = "mlx-qwen3-asr"
    tasks = ("asr",)

    def __init__(self, spec: ServiceSpec) -> None:
        self.spec = spec
        self._executor: ThreadPoolExecutor | None = None
        self._loading: asyncio.Future[Any] | None = None
        self._native: asyncio.Future[Any] | None = None
        self._session: Any = None
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None

    def _submit(self, function: Any, *args: Any) -> asyncio.Future[Any]:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="leapflow-asr")
        future = asyncio.get_running_loop().run_in_executor(self._executor, functools.partial(function, *args))
        # A cancelled caller must not leave an unobserved worker exception.
        future.add_done_callback(lambda completed: completed.exception() if not completed.cancelled() else None)
        return future

    async def create_stream(self, spec: ServiceSpec, *, scope: RecordScope,
                            credential: str, limits: ModelStreamLimits) -> QwenASRStream:
        if self._closed or spec != self.spec:
            raise ServiceError("ASR generation is closed or superseded", code="model_capability_removed")
        if self._loading is None:
            self._loading = self._submit(_load_session, spec.model)
        self._session = await asyncio.shield(self._loading)
        if self._closed:
            raise ServiceError("ASR acquisition was revoked", code="model_capability_removed")
        return QwenASRStream(self, limits)

    def transcribe(self, pcm: bytes, sample_rate: int) -> asyncio.Future[Any]:
        if self._closed or self._session is None:
            raise ServiceError("ASR generation unavailable", code="model_capability_removed")
        if self._native is not None and not self._native.done():
            raise ServiceError("Local ASR worker is still draining; wait before another utterance",
                               code="model_busy", recoverable=True)
        self._native = self._submit(_decode, self._session, pcm, sample_rate, self.spec.limits.max_output_tokens)
        return self._native

    async def aclose(self) -> None:
        self._closed = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._dispose())
        await asyncio.shield(self._close_task)

    async def _dispose(self) -> None:
        for pending in (self._loading, self._native):
            if pending is not None:
                await asyncio.gather(asyncio.shield(pending), return_exceptions=True)
        if self._executor is not None:
            def release() -> None:
                self._session = None
                # A cancelled load may have returned a Session only held by its future.
                self._loading = self._native = None
            await asyncio.shield(self._submit(release))
            self._executor.shutdown(wait=False)
            self._executor = None


class QwenASRStream(_LocalStream):
    def __init__(self, generation: QwenASRGeneration, limits: ModelStreamLimits) -> None:
        super().__init__(limits)
        self._generation = generation
        self._pcm = bytearray()
        self._sample_rate = 0
        self._worker: asyncio.Future[Any] | None = None

    async def send(self, item: ModelStreamInput) -> None:
        if self.closed or item.epoch != self.epoch:
            raise ServiceError("ASR input is closed or obsolete", code="model_stale_input")
        if item.kind == "gap":
            self._pcm.clear()
            self._sample_rate = 0
            self.emit(ModelStreamEvent("gap", item.epoch))
            return
        if item.kind == "media":
            ref = item.media
            if (ref is None or ref.format.modality != "audio" or ref.format.codec != "pcm_s16le"
                    or ref.format.channels != 1 or ref.format.sample_rate <= 0 or len(item.payload) % 2):
                raise ServiceError("Local ASR requires admitted mono PCM16", code="model_invalid_request")
            if self._sample_rate and ref.format.sample_rate != self._sample_rate:
                raise ServiceError("Audio format changed without a gap", code="model_invalid_request")
            if len(self._pcm) + len(item.payload) > self.limits.max_input_bytes:
                raise ServiceError("ASR utterance exceeds its input budget", code="model_stream_budget")
            self._sample_rate = ref.format.sample_rate
            self._pcm.extend(item.payload)
            return
        if item.kind != "commit":
            raise ServiceError("ASR accepts audio and explicit commit only", code="model_invalid_request")
        if not self._pcm:
            self.emit(ModelStreamEvent("completed", item.epoch))
            return
        started = time.monotonic()
        attempt_id = uuid.uuid4().hex
        self._worker = self._generation.transcribe(bytes(self._pcm), self._sample_rate)
        self._pcm.clear()
        self._sample_rate = 0
        result = await asyncio.shield(self._worker)
        if self.closed or item.epoch != self.epoch:
            return
        text = getattr(result, "text", None)
        chunks = getattr(result, "chunks", None)
        # The pinned SDK uses eos/repetition/length. Only EOS proves complete
        # decoding; a mixed aggregate can conceal repetition termination.
        if (not isinstance(text, str) or getattr(result, "truncated", None) is not False
                or getattr(result, "finish_reason", None) != "eos"
                or not isinstance(chunks, list) or not all(isinstance(chunk, Mapping)
                    and type(chunk.get("generated_tokens")) is int
                    and chunk["generated_tokens"] >= 0 for chunk in chunks)):
            raise ServiceError("ASR returned malformed or incomplete text; repeat the utterance",
                               code="model_invalid_output")
        tokens = sum(chunk["generated_tokens"] for chunk in chunks)
        if tokens > self.limits.max_usage_tokens:
            raise ServiceError("ASR output exceeded its token budget", code="model_stream_budget")
        if len(text.encode()) > self.limits.max_output_bytes:
            raise ServiceError("ASR transcript exceeded its byte budget", code="model_stream_budget")
        self.emit(ModelStreamEvent("transcript", item.epoch, utterance_id=uuid.uuid4().hex,
            revision=1, text=text, committed=True, usage_tokens=tokens,
            attempt_id=attempt_id, language=getattr(result, "language", "")
                if isinstance(getattr(result, "language", None), str) else "",
            elapsed_ms=(time.monotonic() - started) * 1000))

    async def cancel(self, epoch: int) -> None:
        self.epoch = epoch
        self._pcm.clear()
        self._sample_rate = 0
        self.clear()

    async def aclose(self) -> None:
        await super().aclose()
        self._pcm.clear()
        if self._worker is not None:
            await asyncio.gather(asyncio.shield(self._worker), return_exceptions=True)


class QwenASRStreamFactory:
    provider_id = QwenASRGeneration.provider_id
    tasks = QwenASRGeneration.tasks

    def create_generation(self, spec: ServiceSpec) -> QwenASRGeneration:
        if spec.processing_location != "local" or spec.task not in self.tasks:
            raise ServiceError("Qwen ASR is a declared local input capability", code="model_provider_unsupported")
        path = Path(spec.model)
        if not path.is_absolute() or not path.is_dir():
            raise ServiceError("Configure an existing absolute ASR model directory; no download is performed",
                               code="model_capability_unavailable")
        return QwenASRGeneration(spec)

    async def create_stream(self, spec: ServiceSpec, *, scope: RecordScope,
                            credential: str, limits: ModelStreamLimits) -> QwenASRStream:
        raise ServiceError("This factory requires generation-owned acquisition", code="model_provider_unsupported")


stream_factories = (QwenASRStreamFactory(),)
