# Copyright (c) Alibaba, Inc. and its affiliates.
"""What a supervised hardware cycle may do, and what it must report.

A loop is a bounded OODA frame inside one approved envelope: each cycle
observes the handles it acts on, orients on the last measured outcome, decides
through a decider slot, acts once, and feeds the outcome back into the next
observation while the budget lasts. Nothing here executes anything: the
supervisor drives a recipe's cycle through the caller-bound ``ToolInvoker``
like any other tool, so every child keeps its validation, approval, permit
and freshness gates.

A decider never chooses authority. It names eligible candidates; the node's
plan, permit and freshness checks are the same whatever it chose.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping

# One governed child call: ``(tool, arguments, call_id)`` answered with the tool's result.
ChildCall = Callable[[str, Mapping[str, Any], str], Awaitable[Mapping[str, Any]]]
# A structured note into the turn's research ledger: ``(kind, text)``.
Note = Callable[[str, str], None]
# Progress rendering; it never changes the outcome.
Progress = Callable[[Mapping[str, Any]], None]


def brief(result: Mapping[str, Any]) -> dict[str, Any]:
    """A compact child reference; full payloads stay in the ledger and session evidence."""
    keys = ("run_id", "status", "elapsed_s", "side_effect_state", "failure_code", "execution_id",
            "execution_status", "plan_digest", "error_type", "approval")
    return {key: result[key] for key in keys if result.get(key) not in (None, "")}


class LoopError(ValueError):
    """A typed refusal raised before any child effect."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class LoopBudget:
    """Cycles and wall-clock time one envelope allows across all its attempts."""

    max_attempts: int
    max_duration_s: float = 0.0  # 0: the attempts alone bound the loop

    def allows(self, attempt: int, elapsed_s: float) -> bool:
        """Whether cycle *attempt* (1-based) may start after *elapsed_s*."""
        if attempt > self.max_attempts:
            return False
        return self.max_duration_s <= 0.0 or elapsed_s < self.max_duration_s

    def remaining_s(self, elapsed_s: float) -> float | None:
        """Time left for an act that can be bounded; ``None`` when unbounded."""
        return None if self.max_duration_s <= 0.0 else max(0.0, self.max_duration_s - elapsed_s)


def parse_budget(max_attempts: Any, max_duration_s: Any) -> LoopBudget:
    """The declared loop budget; a malformed declaration refuses before any effect."""
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise LoopError("invalid_budget", "hardware_loop_max_attempts must be an integer of at least 1")
    if (isinstance(max_duration_s, bool) or not isinstance(max_duration_s, (int, float))
            or not math.isfinite(max_duration_s) or max_duration_s < 0):
        raise LoopError("invalid_budget", "hardware_loop_max_duration_s must be a finite number of at least 0")
    return LoopBudget(max_attempts, float(max_duration_s))


@dataclass(frozen=True)
class LoopSpec:
    """The envelope one approval covers: a measurable goal, a region, a decider, a budget."""

    workcell: str
    recipe: str
    goal: Mapping[str, Any]  # {"object": handle, "at": {...}, "tolerance_mm": ...}; empty: telemetry only
    region: Mapping[str, Any]  # the declared workspace sub-box every cycle stays inside
    decider: str
    budget: LoopBudget
    # A decider that observes the world itself (a policy servoing on its own
    # cameras) may run again after a completed cycle whose goal was not met:
    # the rerun is its re-observation, not a replay of a plan.
    repeatable: bool = False


@dataclass(frozen=True)
class Decision:
    """A decider's answer: eligible choices bound, the consultations it adopted named."""

    decider: str
    choices: Mapping[str, str]
    consultations: Mapping[str, str] = field(default_factory=dict)  # decision -> consultation call id
    detail: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"decider": self.decider, "choices": dict(self.choices),
                "consultations": dict(self.consultations), **dict(self.detail)}


@dataclass(frozen=True)
class RunOutcome:
    """What one act answered: the runs it executed, or the refusal that stopped it."""

    ok: bool
    side_effect_state: str
    run_ids: tuple[str, ...] = ()
    failure_code: str = ""
    error: str = ""
    failure_class: str = ""
    child: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def refused(cls, code: str, error: str, *, side_effect_state: str, failure_class: str = "",
                child: Mapping[str, Any] | None = None, run_ids: tuple[str, ...] = ()) -> RunOutcome:
        return cls(False, side_effect_state, run_ids, code, error, failure_class, dict(child or {}))

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "side_effect_state": self.side_effect_state, "run_ids": list(self.run_ids),
                "failure_code": self.failure_code, "error": self.error, **(dict(self.child) if not self.ok else {})}


@dataclass(frozen=True)
class Attempt:
    """One cycle: what was observed, decided, run and measured."""

    number: int
    observation: Mapping[str, Any]
    decision: Mapping[str, Any]
    consultation_refs: tuple[Mapping[str, str], ...]
    run_ids: tuple[str, ...]
    verdict: Mapping[str, Any]  # the act's refusal when the cycle never reached a measurement

    def to_dict(self) -> dict[str, Any]:
        return {"attempt": self.number, "observation": dict(self.observation), "decision": dict(self.decision),
                "consultation_refs": [dict(ref) for ref in self.consultation_refs],
                "run_ids": list(self.run_ids), "verdict": dict(self.verdict)}


class LoopHalt(Exception):
    """The loop stops here: a refusal, an uncertain effect, or a revocation."""

    def __init__(self, code: str, message: str, *, side_effect_state: str = "none",
                 failure_class: str = "", recoverable: bool = False,
                 child: Mapping[str, Any] | None = None, next_step: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.side_effect_state = side_effect_state
        self.failure_class = failure_class
        self.recoverable = recoverable
        self.child = dict(child or {})
        self.next_step = next_step  # what the model should do instead, when nothing moved


__all__ = [
    "Attempt", "ChildCall", "Decision", "LoopBudget", "LoopError", "LoopHalt", "LoopSpec", "Note",
    "Progress", "RunOutcome", "brief", "parse_budget",
]
