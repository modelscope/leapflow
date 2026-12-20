# Copyright (c) Alibaba, Inc. and its affiliates.
"""Neutral managed model-stream ports, separate from stateless chat invocation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, AsyncContextManager, Awaitable, Callable, Literal, Mapping, Protocol, runtime_checkable

from leapflow.domain.events import RecordScope
from leapflow.domain.media_stream import MediaFormat, MediaReference
from leapflow.domain.model_service import ModelStreamLimits, ServiceSpec


@dataclass(frozen=True)
class ModelStreamInput:
    kind: Literal["media", "text", "gap", "commit"]
    epoch: int
    text: str = ""
    media: MediaReference | None = None
    payload: bytes = b""


@dataclass(frozen=True)
class ModelStreamEvent:
    kind: Literal["transcript", "audio", "speech_started", "completed", "gap", "state"]
    epoch: int
    utterance_id: str = ""
    revision: int = 0
    text: str = ""
    committed: bool = False
    payload: bytes = b""
    sample_rate: int = 0
    channels: int = 0
    usage_tokens: int = 0
    attempt_id: str = ""
    language: str = ""
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class ModelCameraSource:
    """Explicit node-local camera selection, never a host raw-media reference."""

    source: str
    channel: str
    format: MediaFormat

    def __post_init__(self) -> None:
        if (any(not isinstance(value, str) or not value.strip() or len(value) > 256
                or any(ord(character) < 32 for character in value)
                for value in (self.source, self.channel))
                or not isinstance(self.format, MediaFormat) or self.format.modality != "video"):
            raise ValueError("Model camera sources require bounded identities and a declared video format")


@runtime_checkable
class ModelCameraSession(Protocol):
    """Owned node-local evidence; prepared messages never return to the host."""

    async def prepare(self, *, current: Callable[[], bool]) -> list[dict[str, Any]]: ...
    def status(self) -> dict[str, Any]: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class ModelCameraSessionFactory(Protocol):
    """Injected node composition admits all selected sources before capture."""

    async def open(self, *, scope: RecordScope, sources: tuple[ModelCameraSource, ...],
                   check_admission: Callable[[], None]) -> ModelCameraSession: ...
    async def close(self, scope: RecordScope) -> None: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class ModelMediaAdmission(Protocol):
    """Route source consent only during session setup, never per frame or tool."""

    def route(self, scope: RecordScope, *, send: Callable[[dict[str, Any]], Awaitable[None]],
              receive: Callable[[], Awaitable[dict[str, Any]]]) -> AsyncContextManager[None]: ...


@runtime_checkable
class ModelConversationTransport(Protocol):
    """Per-handle binary media transport; complete proposals still return to the engine."""

    async def chat(self, messages: list[dict[str, Any]], options: dict[str, Any]) -> Any: ...
    def status(self) -> dict[str, Any]: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class ManagedModelStream(Protocol):
    async def send(self, item: ModelStreamInput) -> None: ...
    async def receive(self) -> ModelStreamEvent: ...
    async def cancel(self, epoch: int) -> None: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class ModelStreamStatus(Protocol):
    """Optional scoped accounting without inspecting a provider implementation."""

    def status(self) -> dict[str, Any]: ...


@runtime_checkable
class ModelStreamFactory(Protocol):
    @property
    def provider_id(self) -> str: ...
    @property
    def tasks(self) -> tuple[str, ...]: ...
    async def create_stream(self, spec: ServiceSpec, *, scope: RecordScope,
                            credential: str, limits: ModelStreamLimits) -> ManagedModelStream: ...


@runtime_checkable
class ModelStreamGeneration(ModelStreamFactory, Protocol):
    """Optional loaded factory owned by one service generation, not by a client."""

    async def aclose(self) -> None: ...


@runtime_checkable
class ModelStreamGenerationFactory(Protocol):
    """Create an unloaded generation; SDK loading belongs to its owned worker."""

    def create_generation(self, spec: ServiceSpec) -> ModelStreamGeneration: ...


class StreamTaskContract:
    """Metadata validation for ASR/TTS; media bytes remain on the owned port."""

    revision = "1"
    classification = "read_only"
    sensitive_input = True

    def __init__(self, task: str) -> None:
        if task not in {"asr", "tts"}:
            raise ValueError("unsupported stream task")
        self.task = task
        self.description = "Transcribe admitted audio" if task == "asr" else "Synthesize admitted text"

    def schemas(self) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        return ({"type": "object", "properties": {"kind": {"type": "string"}, "epoch": {"type": "integer"}},
                 "required": ["kind", "epoch"]},
                {"type": "object", "properties": {"kind": {"type": "string"}, "epoch": {"type": "integer"}},
                 "required": ["kind", "epoch"]})

    def validate_input(self, request: Mapping[str, Any]) -> None:
        allowed = {"media", "gap", "commit"} if self.task == "asr" else {"text", "gap", "commit"}
        if request.get("kind") not in allowed or type(request.get("epoch")) is not int or request["epoch"] < 0:
            raise ValueError("invalid stream input kind or epoch")

    def validate_result(self, request: Mapping[str, Any], result: Mapping[str, Any]) -> None:
        allowed = {"transcript", "speech_started", "completed", "gap"} if self.task == "asr" else {"audio", "completed", "gap"}
        if result.get("kind") not in allowed or result.get("epoch") != request.get("epoch"):
            raise ValueError("invalid or obsolete stream result")

    def evidence_references(self, request: Mapping[str, Any]) -> Mapping[str, str]:
        return {}
