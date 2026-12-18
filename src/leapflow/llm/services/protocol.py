# Copyright (c) Alibaba, Inc. and its affiliates.
"""Immutable structured-inference values and lifecycle ports, independent of domains."""
from __future__ import annotations

import asyncio
import contextvars
import json
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Iterator, Mapping, Protocol, TypeVar, runtime_checkable

if TYPE_CHECKING:
    from leapflow.llm.services.contracts import RegisteredContract
    from leapflow.llm.services.telemetry import InferenceAttempt

from leapflow.domain.model_service import ServiceLimits, ServiceMedia, ServiceSpec  # noqa: F401
from leapflow.llm.base import LLMChatResponse


def canonical(value: Any) -> str:
    """Freeze JSON data without accepting NaN or implementation-specific objects."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class ServiceFailure:
    source: str
    code: str
    category: str
    recoverable: bool = False
    side_effect_state: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "code": self.code, "category": self.category,
                "recoverable": self.recoverable, "side_effect_state": self.side_effect_state}


class ServiceError(Exception):
    """Expected invocation refusal; exceptions must remain mutable for tracebacks."""

    def __init__(self, message: str, *, service_id: str = "", code: str = "model_unavailable",
                 category: str = "capability_unavailable", recoverable: bool = False,
                 refused_result: Mapping[str, Any] | None = None, reason: str = "",
                 side_effect_state: str = "none") -> None:
        super().__init__(message)
        self.failure = ServiceFailure(service_id, code, category, recoverable, side_effect_state)
        # What a contract refused and the model's own decoded answer, for a told-why repair.
        self.reason = reason
        self.refused_result = refused_result


@dataclass(frozen=True)
class StructuredResult:
    payload_json: str
    service_id: str
    generation: int
    api_model: str | None
    identity_mode: str
    elapsed_ms: float
    usage_json: str = "{}"
    call_id: str = ""
    attempts: tuple[InferenceAttempt, ...] = ()
    timing_json: str = "{}"

    def payload(self) -> dict[str, Any]:
        return json.loads(self.payload_json)


Validator = Callable[[Mapping[str, Any]], Any]
_Result = TypeVar("_Result")


@dataclass
class _ActiveDeadline:
    timer: asyncio.Timeout
    owner: asyncio.Task[Any] | None
    paused_s: float = 0.0
    pause_depth: int = 0


_active_deadlines: contextvars.ContextVar[tuple[_ActiveDeadline, ...]] = contextvars.ContextVar(
    "active_call_budget_deadlines", default=(),
)


@dataclass
class ApprovalWaitObservation:
    """Caller-local union of actual human waits, including inherited child tasks."""

    elapsed_s: float = 0.0
    depth: int = 0
    started: float = 0.0

    def elapsed(self) -> float:
        return self.elapsed_s + (time.monotonic() - self.started if self.depth else 0.0)


_approval_observation: contextvars.ContextVar[ApprovalWaitObservation | None] = contextvars.ContextVar(
    "approval_wait_observation", default=None,
)


@contextmanager
def observe_approval_wait() -> Iterator[ApprovalWaitObservation]:
    """Observe waits without adding a deadline, changing consent or retaining content."""
    observation = ApprovalWaitObservation()
    token = _approval_observation.set(observation)
    try:
        yield observation
    finally:
        _approval_observation.reset(token)


@contextmanager
def exclude_approval_wait() -> Iterator[None]:
    """Suspend only this call chain's work deadlines while the human decides.

    Cancellation still propagates. Other callers and non-human model/transport
    work keep their own deadlines. Nested waits cannot double-credit time.
    """
    owner = asyncio.current_task()
    frames = tuple(item for item in _active_deadlines.get()
                   if item.owner is owner and not item.timer.expired())
    started = time.monotonic()
    observation = _approval_observation.get()
    if observation is not None:
        if observation.depth == 0:
            observation.started = started
        observation.depth += 1
    deadlines = []
    for frame in frames:
        when = frame.timer.when()
        deadlines.append(when)
        if frame.pause_depth == 0 and when is not None:
            frame.timer.reschedule(None)
        frame.pause_depth += 1
    try:
        yield
    finally:
        finished = time.monotonic()
        elapsed = finished - started
        if observation is not None:
            observation.depth -= 1
            if observation.depth == 0:
                observation.elapsed_s += finished - observation.started
        for frame, when in zip(frames, deadlines):
            frame.pause_depth -= 1
            if frame.pause_depth == 0:
                frame.paused_s += elapsed
                if when is not None and not frame.timer.expired():
                    frame.timer.reschedule(when + elapsed)


class ActiveCallBudget:
    """One monotonic work budget across shaping, resolution, transport and validation.

    Direct consent occurs outside run(); nested child-tool consent suspends only
    the actual human wait through the orchestrator. Cancellation always propagates.
    """

    def __init__(self, seconds: float, *, parent: ActiveCallBudget | None = None) -> None:
        self.remaining = seconds
        self._parent = parent

    async def run(self, operation: Awaitable[_Result]) -> _Result:
        budgets = [self]
        while budgets[-1]._parent is not None:
            budgets.append(budgets[-1]._parent)
        started = time.monotonic()
        timer = asyncio.timeout(max(0.0, min(item.remaining for item in budgets)))
        frame = _ActiveDeadline(timer, asyncio.current_task())
        token = None
        try:
            async with timer:
                token = _active_deadlines.set((*_active_deadlines.get(), frame))
                return await operation
        finally:
            if token is not None:
                _active_deadlines.reset(token)
            elapsed = time.monotonic() - started - frame.paused_s
            for item in budgets:
                item.remaining -= max(0.0, elapsed)


@runtime_checkable
class ServiceCodec(Protocol):
    def encode(self, spec: ServiceSpec, request: Mapping[str, Any],
               schema: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]: ...
    def decode(self, spec: ServiceSpec, response: LLMChatResponse,
               schema: Mapping[str, Any]) -> Mapping[str, Any]: ...


@runtime_checkable
class ServiceHandle(Protocol):
    @property
    def spec(self) -> ServiceSpec: ...
    @property
    def generation(self) -> int: ...
    @property
    def contract(self) -> RegisteredContract: ...
    @property
    def codec_revision(self) -> int: ...
    def check_admission(self) -> None: ...
    def check_result_eligibility(self) -> None: ...
    async def invoke(self, request: Mapping[str, Any], schema: Mapping[str, Any],
                     *, validate: Validator | None = None) -> StructuredResult: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class ConversationalServiceHandle(ServiceHandle, Protocol):
    """Complete conversational output; tools remain proposals for the session engine."""

    async def chat(self, messages: list[dict[str, Any]], **options: Any) -> LLMChatResponse: ...


@runtime_checkable
class PrimaryOperation(Protocol):
    @property
    def handles(self) -> Mapping[str, ServiceHandle]: ...
    def handle(self, task: str) -> ServiceHandle: ...
    async def qualify_images(self, probe: Callable[..., Awaitable[Any]]) -> bool: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class PrimaryProbeHandle(ServiceHandle, Protocol):
    async def probe(self, messages: list[dict[str, Any]], options: dict[str, Any]) -> LLMChatResponse: ...


@runtime_checkable
class PrimaryModelClient(Protocol):
    async def acquire_primary_operation(self, tasks: tuple[str, ...], *, limits: Any,
                                        charge_request: Callable[[int], None]) -> PrimaryOperation: ...


@runtime_checkable
class StructuredModelClient(Protocol):
    async def acquire(self, service_id: str) -> ServiceHandle: ...
    def describe(self, service_id: str = "") -> dict[str, Any]: ...
    async def aclose(self) -> None: ...
