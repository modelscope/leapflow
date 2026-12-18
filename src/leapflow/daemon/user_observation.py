# Copyright (c) Alibaba, Inc. and its affiliates.
"""Turn-routed human observations, deliberately separate from approval decisions."""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from leapflow.daemon.approval_route import approval_route
from leapflow.daemon.protocol import StreamChunk
from leapflow.daemon.turn_admission import parked_for_human_decision
from leapflow.domain.skill_types import UserObservationRequest, UserObservationResponse

# Transport capability, not consent: an unattended caller keeps unknown outcomes.
outcome_response_enabled: ContextVar[bool] = ContextVar("outcome_response_enabled", default=False)


@dataclass
class _PendingObservation:
    request: UserObservationRequest
    owner_request_id: str
    queue: asyncio.Queue[StreamChunk]
    future: asyncio.Future[UserObservationResponse | None]


class DaemonUserOutcomeObserver:
    """A live human-response transport; no tool, model, grant, or outcome store."""

    def __init__(self) -> None:
        self._pending: dict[str, _PendingObservation] = {}

    async def observe_outcome(self, request: UserObservationRequest) -> UserObservationResponse | None:
        route = approval_route.get()
        if route is None or not outcome_response_enabled.get():
            return None
        queue, owner = route
        future = asyncio.get_running_loop().create_future()
        pending = _PendingObservation(request, owner, queue, future)
        self._pending[request.request_id] = pending
        try:
            await queue.put(StreamChunk(owner, "Task outcome observation needed", event_type="outcome_request",
                metadata={"observation": request.to_dict(), "request_id": owner,
                          "session_id": request.invocation.scope.session_id}))
            async with parked_for_human_decision():
                return await future
        finally:
            self._pending.pop(request.request_id, None)
            if not future.done():
                future.cancel()

    async def resolve(self, request_id: str, response: dict[str, Any]) -> dict[str, Any]:
        try:
            answer = UserObservationResponse.from_mapping(response)
        except (ValueError, TypeError, KeyError):
            return {"ok": False, "error": "Invalid human observation response"}
        pending = self._pending.get(answer.request_id)
        if (pending is None or pending.future.done() or pending.owner_request_id != request_id
                or not answer.answers(pending.request)):
            return {"ok": False, "error": "Observation request is not pending in this caller's turn"}
        pending.future.set_result(answer)
        return {"ok": True, "observation_id": answer.request_id}

    def cancel_for_request(self, request_id: str) -> None:
        """Owner termination releases waiters without inventing a human conclusion."""
        for pending in tuple(self._pending.values()):
            if pending.owner_request_id == request_id and not pending.future.done():
                pending.future.set_result(None)

    def cancel_for_queue(self, queue: asyncio.Queue[StreamChunk]) -> None:
        for pending in tuple(self._pending.values()):
            if pending.queue is queue and not pending.future.done():
                pending.future.set_result(None)


def cancel_observer_for_request(observer: Any, request_id: str) -> None:
    """Release owner-scoped waiters when the observer carries transport state."""
    cancel = getattr(observer, "cancel_for_request", None)
    if callable(cancel):
        cancel(request_id)


def cancel_observer_for_queue(observer: Any, queue: asyncio.Queue[StreamChunk]) -> None:
    """Release stream-scoped waiters when the observer carries transport state."""
    cancel = getattr(observer, "cancel_for_queue", None)
    if callable(cancel):
        cancel(queue)
