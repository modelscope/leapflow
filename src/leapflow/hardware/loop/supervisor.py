# Copyright (c) Alibaba, Inc. and its affiliates.
"""The supervised cycle: Observe, Orient, Decide, Act, feedback -- bounded by one envelope.

The supervisor owns no task knowledge. A recipe supplies a :class:`Cycle`
(how to observe its handles, decide, act once and measure its goal); the
supervisor runs the cycles under the envelope's budget, feeds each outcome back
into the next orientation, and stops on the first condition the task must not
retry past:

- an act refused before any effect (a stale plan, an unreachable target) may
  be re-decided from a fresh observation while the budget lasts;
- any effect at all (committed, partial, unknown) exits to the model unless
  the decider observes the world itself (``LoopSpec.repeatable``), in which
  case a completed cycle whose goal was not met may run again;
- a verdict that could not be made exits: nothing is re-decided on a guess.

Nothing is ever replayed: every cycle plans from what it just measured. Every
child call goes through the caller-bound ``ToolInvoker``, so validation, the
ledger, approval, permits and freshness checks are the tool's own.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol

from leapflow.hardware.loop.contract import (
    Attempt, ChildCall, Decision, LoopHalt, LoopSpec, Note, Progress, RunOutcome, brief,
)
from leapflow.hardware.verification import OperationVerdict, VerdictStatus

_UNAVAILABLE = frozenset({"capability_unavailable", "unknown_tool", "child_invocation_refused"})
# What the model should do next, by the verdict it was handed.
_NEXT_STEP = {
    VerdictStatus.FAILURE.value: (
        "Inspect the table, ground the object again (perceive.snapshot, perceive.lift) and plan a new "
        "envelope from the measured position; nothing of this run is replayed."
    ),
    VerdictStatus.INCONCLUSIVE.value: (
        "The goal could not be measured. Observe again (perceive.snapshot, perceive.lift) and confirm it "
        "with scene.confirm before deciding what to do next."
    ),
}


class Cycle(Protocol):
    """One task's OODA cycle, as the recipe that knows the task writes it."""

    async def observe(self) -> Mapping[str, Any]:
        """Fresh measurement of the handles the act will name."""
        ...

    async def decide(self, orientation: Mapping[str, Any]) -> Decision:
        """Orient on the observation and the previous outcome, then choose."""
        ...

    async def act(self, decision: Decision) -> RunOutcome:
        """Exactly one governed act inside the envelope."""
        ...

    async def confirm(self) -> tuple[OperationVerdict, Mapping[str, Any]]:
        """Measure the goal after the act."""
        ...


@dataclass(frozen=True)
class LoopResult:
    """What the loop hands back to the turn frame."""

    verdict: Mapping[str, Any]  # OperationVerdict.to_dict() plus the measurement behind it
    attempts: tuple[Attempt, ...]
    measured_task_outcome: str  # verified | unverified
    next_step: str
    side_effect_state: str

    @property
    def status(self) -> str:
        return str(self.verdict.get("status"))

    def to_dict(self) -> dict[str, Any]:
        return {"verdict": dict(self.verdict), "attempts": [attempt.to_dict() for attempt in self.attempts],
                "measured_task_outcome": self.measured_task_outcome, "next_step": self.next_step}


_EFFECTS = ("none", "committed", "partial", "unknown")
_EFFECT_RANK = {state: rank for rank, state in enumerate(_EFFECTS)}


def aggregate_effect(current: str, latest: str) -> str:
    """The loop's effect so far: the strongest any cycle had (an unknown stays unknown)."""
    return _EFFECTS[max(_EFFECT_RANK.get(current, 3), _EFFECT_RANK.get(latest, 3))]


class LoopSupervisor:
    """Runs a task's cycles under one :class:`LoopSpec`."""

    def __init__(self, spec: LoopSpec, *, call: ChildCall, live: Callable[[], bool],
                 progress: Progress | None = None, note: Note | None = None) -> None:
        self._spec = spec
        self._call = call
        self._live = live
        self._progress = progress
        self._note = note
        self.attempts: list[Attempt] = []
        self._events: list[dict[str, Any]] = []
        self._effect = "none"

    @property
    def spec(self) -> LoopSpec:
        return self._spec

    @property
    def effect(self) -> str:
        return self._effect

    async def run(self, cycle: Cycle) -> LoopResult:
        started = time.monotonic()
        orientation: dict[str, Any] = {}
        number = 1
        while True:
            elapsed = time.monotonic() - started
            self._emit("observed", attempt=number)
            observation = await cycle.observe()
            orientation = {**orientation, "attempt": number, "observation": observation,
                           "remaining_s": self._spec.budget.remaining_s(elapsed)}
            decision = await cycle.decide(orientation)
            self._emit("decided", attempt=number, decider=decision.decider, choices=dict(decision.choices))
            run = await cycle.act(decision)
            self._effect = aggregate_effect(self._effect, run.side_effect_state)
            if not run.ok:
                self.attempts.append(Attempt(number, observation, decision.to_dict(), (), run.run_ids, run.to_dict()))
                again = run.side_effect_state == "none" and self._spec.budget.allows(number + 1, time.monotonic() - started)
                if not again:
                    raise LoopHalt(run.failure_code, run.error, side_effect_state=run.side_effect_state,
                                   failure_class=run.failure_class, recoverable=self._effect == "none", child=run.child)
                self._ledger("decision", f"attempt {number} refused before any effect ({run.failure_code}); "
                                       f"re-deciding from a fresh observation")
                orientation = {**orientation, "previous": {"attempt": number, "failure_code": run.failure_code,
                                                           "error": run.error, "consultations": dict(decision.consultations)}}
                number += 1
                continue
            verdict, measurement = await cycle.confirm()
            refs = tuple({"call_id": call_id, "disposition": "adopted"} for call_id in decision.consultations.values())
            self.attempts.append(Attempt(number, observation, decision.to_dict(), refs, run.run_ids,
                                         {**verdict.to_dict(), "measurement": measurement}))
            self._emit("confirmed", attempt=number, status=verdict.status)
            again = (verdict.status == VerdictStatus.FAILURE.value and self._spec.repeatable
                     and self._spec.budget.allows(number + 1, time.monotonic() - started))
            if again:
                self._ledger("finding", f"attempt {number}: goal not met ({verdict.detail}); the decider observes "
                                      f"the world itself, so it runs again inside the same envelope")
                orientation = {**orientation, "previous": {"attempt": number, "verdict": verdict.to_dict()}}
                number += 1
                continue
            return self._result(verdict, measurement, decision, number)

    def _result(self, verdict: OperationVerdict, measurement: Mapping[str, Any], decision: Decision,
                number: int) -> LoopResult:
        record = {**verdict.to_dict(), "measurement": measurement}
        adopted = ", ".join(f"{name}={choice}" for name, choice in decision.choices.items()) or "nothing"
        self._ledger("decision", f"{self._spec.recipe}: adopted {adopted} over {number} attempt(s)")
        self._ledger("finding", f"{self._spec.recipe}: goal {verdict.status}; {verdict.detail}")
        next_step = _NEXT_STEP.get(verdict.status, "")
        if next_step:
            self._ledger("next_step", next_step)
        self._emit("completed", status=verdict.status, attempts=number)
        return LoopResult(record, tuple(self.attempts),
                          "verified" if verdict.is_success else "unverified", next_step, self._effect)

    async def call(self, name: str, arguments: Mapping[str, Any], call_id: str) -> Mapping[str, Any]:
        """A governed child call through the caller-bound invoker; revocation and
        unavailability are the loop's own refusals, raised before any effect."""
        if not self._live():
            raise LoopHalt("recipe_revoked", "The recipe plugin was disabled or removed; no further child call.")
        result = await self._call(name, arguments, call_id)
        result = result if isinstance(result, Mapping) else {}
        if result.get("ok") is not True and result.get("error_type") in _UNAVAILABLE:
            raise LoopHalt(str(result.get("failure_code") or "capability_unavailable"),
                           str(result.get("error") or f"{name} is unavailable"),
                           failure_class="invalid_request", recoverable=self._effect == "none", child=brief(result))
        return result

    def _emit(self, stage: str, **fields: Any) -> None:
        event = {"type": "recipe.progress", "recipe": self._spec.recipe, "stage": stage, **fields}
        self._events.append(event)
        if self._progress is not None:
            try:
                self._progress(dict(event))
            except Exception:  # noqa: BLE001 - progress rendering never changes the outcome
                pass

    def _ledger(self, kind: str, text: str) -> None:
        if self._note is not None:
            try:
                self._note(kind, text)
            except Exception:  # noqa: BLE001 - a ledger note never changes a physical result
                pass


__all__ = ["Cycle", "LoopResult", "LoopSupervisor", "aggregate_effect"]
