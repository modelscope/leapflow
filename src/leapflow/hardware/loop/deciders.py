# Copyright (c) Alibaba, Inc. and its affiliates.
"""The decider slot: several ways to choose among eligible candidates, one contract.

Every decider answers a :class:`Decision` for one cycle. The orientation it
reads carries the fresh observation (measured handles and offsets), the
eligible candidates, and the previous cycle's outcome when there was one, so a
decision service is re-consulted per cycle with measured evidence instead of
once with caller text. Advice stays advisory: a service can only name an
eligible candidate, never add authority, speed or control flow.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Protocol

from leapflow.hardware.loop.contract import ChildCall, Decision, LoopHalt, brief

DECISION_TOOL = "model_query_batch"


class Decider(Protocol):
    """Chooses among eligible candidates for one cycle."""

    name: str

    async def decide(self, orientation: Mapping[str, Any]) -> Decision: ...


# ``(orientation) -> (choices, detail)``: a declared objective over the eligible candidates.
Objective = Callable[[Mapping[str, Any]], tuple[dict[str, str], dict[str, Any]]]


class NativeDecider:
    """A declared objective evaluated over the eligible candidates: deterministic, no model."""

    def __init__(self, name: str, objective: Objective) -> None:
        self.name = name
        self._objective = objective

    async def decide(self, orientation: Mapping[str, Any]) -> Decision:
        choices, detail = self._objective(orientation)
        return Decision(self.name, choices, detail=detail)


class ServiceDecider:
    """A decision service consulted once per cycle through ``model_query_batch``.

    *requests* builds the service's inputs from the orientation (which carries
    the measured evidence and the previous outcome); *bind* turns the batch into
    eligible choices and the consultation call IDs they came from.
    """

    def __init__(self, call: ChildCall, *, service_id: str, live: Callable[[], bool],
                 requests: Callable[[Mapping[str, Any]], list[dict[str, Any]]],
                 bind: Callable[[Mapping[str, Any], Mapping[str, Any]], tuple[dict[str, str], dict[str, str]]]) -> None:
        self.name = "service"
        self._call = call
        self._service_id = service_id
        self._live = live
        self._requests = requests
        self._bind = bind

    async def decide(self, orientation: Mapping[str, Any]) -> Decision:
        if not self._live():
            raise LoopHalt("recipe_revoked", "The recipe plugin was disabled or removed; no further child call.")
        number = int(orientation.get("attempt", 1))
        batch = await self._call(DECISION_TOOL, {"service_id": self._service_id,
                                                   "requests": self._requests(orientation)}, f"decide-{number}")
        if batch.get("ok") is not True:
            raise LoopHalt(str(batch.get("failure_code") or "advice_unavailable"),
                           str(batch.get("error") or "decision service refused the request"),
                           failure_class=str(batch.get("failure_class") or ""), child=brief(batch))
        choices, consultations = self._bind(orientation, batch)
        return Decision(self.name, choices, consultations, {"service_id": self._service_id, "advisory": True})


class PolicyDecider:
    """A VLA policy: deciding and acting are the same servo run.

    The model's ``done`` is recorded as its claim; the goal is measured
    afterwards like any other. *remaining_s*, when the budget is bounded, caps
    the run so the loop never outlives its envelope.
    """

    def __init__(self, policy: str, task: str, duration_s: float | None = None) -> None:
        self.name = "policy"
        self._policy = policy
        self._task = task
        self._duration_s = duration_s

    async def decide(self, orientation: Mapping[str, Any]) -> Decision:
        remaining = orientation.get("remaining_s")
        detail: dict[str, Any] = {"task": self._task}
        if self._duration_s is not None:
            detail["duration_s"] = self._duration_s if remaining is None else min(self._duration_s, float(remaining))
        return Decision(self.name, {"policy": self._policy}, detail=detail)


__all__ = ["DECISION_TOOL", "Decider", "NativeDecider", "PolicyDecider", "ServiceDecider"]
