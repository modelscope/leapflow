# Copyright (c) Alibaba, Inc. and its affiliates.
"""Single execution boundary for durable, no-LLM action evidence."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, Protocol, runtime_checkable

from leapflow.domain.evolution_event import (
    ActionEvidenceUnavailable,
    EvolutionContext,
    EvolutionEvent,
)
from leapflow.engine.tools.tool_execution import ExecutionPolicy

logger = logging.getLogger(__name__)

ActionOperation = Callable[[], Awaitable[Any]]


@dataclass(frozen=True)
class ActionInvocation:
    """Complete execution identity passed to the shared action boundary."""

    action_type: str
    action_name: str
    arguments: Mapping[str, Any]
    execution_id: str
    execution_policy: ExecutionPolicy
    context: EvolutionContext
    goal: str = ""

    @property
    def requires_durable_start(self) -> bool:
        """Every mutation must be evidenced before its side effect can begin."""
        return self.execution_policy != "read_only"


@runtime_checkable
class ActionRecorderPort(Protocol):
    """Recorder contract kept independent from a concrete event transport."""

    async def started(
        self,
        *,
        context: EvolutionContext,
        action_type: str,
        action_name: str,
        arguments: Mapping[str, Any] | None,
        execution_policy: str,
        critical: bool,
        goal: str = "",
        occurred_at: float | None = None,
    ) -> EvolutionEvent: ...

    async def completed(
        self,
        *,
        context: EvolutionContext,
        started_event: EvolutionEvent,
        action_type: str,
        action_name: str,
        result: Any,
        duration_ms: float,
        occurred_at: float | None = None,
        critical: bool = False,
    ) -> EvolutionEvent: ...

    async def failed_exception(
        self,
        *,
        context: EvolutionContext,
        started_event: EvolutionEvent,
        action_type: str,
        action_name: str,
        error: BaseException,
        duration_ms: float,
        critical: bool = False,
    ) -> EvolutionEvent: ...


@runtime_checkable
class ActionExecutor(Protocol):
    """Execute one action through the system's single evidence boundary."""

    async def execute(self, invocation: ActionInvocation, operation: ActionOperation) -> Any: ...

    async def begin(self, invocation: ActionInvocation, *, occurred_at: float | None = None) -> EvolutionEvent | None: ...

    async def complete(self, invocation: ActionInvocation, started: EvolutionEvent | None,
                       result: Any, *, duration_ms: float, occurred_at: float | None = None) -> Any: ...


class RecordedActionExecutor:
    """Record action lifecycle facts without adding an LLM call to the hot path."""

    def __init__(self, recorder: ActionRecorderPort | None) -> None:
        self._recorder = recorder

    async def begin(self, invocation: ActionInvocation, *, occurred_at: float | None = None) -> EvolutionEvent | None:
        """Begin one action, including workflows spanning the existing unified loop."""
        recorder = self._recorder
        if recorder is None:
            return None
        try:
            return await recorder.started(
                context=invocation.context,
                action_type=invocation.action_type,
                action_name=invocation.action_name,
                arguments=invocation.arguments,
                execution_policy=invocation.execution_policy,
                critical=invocation.requires_durable_start,
                goal=invocation.goal,
                occurred_at=occurred_at,
            )
        except Exception as exc:
            if invocation.requires_durable_start:
                raise ActionEvidenceUnavailable(
                    "mutating action refused because its audit start could not be persisted"
                ) from exc
            logger.warning("action evidence start unavailable", exc_info=True)
            return None

    async def execute(self, invocation: ActionInvocation, operation: ActionOperation) -> Any:
        started_at = time.perf_counter()
        started = await self.begin(invocation)
        recorder = self._recorder
        try:
            result = await operation()
        except BaseException as exc:
            # Cancellation and generator closure are terminal action evidence too;
            # preserve the original exit after recording, never retry it here.
            if recorder is not None and started is not None:
                try:
                    await recorder.failed_exception(
                        context=invocation.context,
                        started_event=started,
                        action_type=invocation.action_type,
                        action_name=invocation.action_name,
                        error=exc,
                        duration_ms=(time.perf_counter() - started_at) * 1000.0,
                        critical=invocation.requires_durable_start,
                    )
                except Exception:
                    logger.error("action failure evidence could not be persisted", exc_info=True)
            raise

        return await self.complete(invocation, started, result,
                                   duration_ms=(time.perf_counter() - started_at) * 1000.0)

    async def complete(self, invocation: ActionInvocation, started: EvolutionEvent | None,
                       result: Any, *, duration_ms: float, occurred_at: float | None = None) -> Any:
        """End the same action; local telemetry errors never become provider failures."""
        recorder = self._recorder
        if recorder is None or started is None:
            return result
        try:
            await recorder.completed(
                context=invocation.context,
                started_event=started,
                action_type=invocation.action_type,
                action_name=invocation.action_name,
                result=result,
                duration_ms=duration_ms,
                occurred_at=occurred_at,
                critical=invocation.requires_durable_start,
            )
        except Exception:
            logger.error("action completion evidence could not be persisted", exc_info=True)
            if isinstance(result, dict):
                result = {**result, "audit_incomplete": True}
                if invocation.requires_durable_start:
                    result["side_effect_uncertain"] = True
        return result


__all__ = [
    "ActionExecutor",
    "ActionInvocation",
    "ActionOperation",
    "ActionRecorderPort",
    "RecordedActionExecutor",
]
