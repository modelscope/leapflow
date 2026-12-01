# Copyright (c) Alibaba, Inc. and its affiliates.
"""The supervised cycle: OODA order, budget, effect-state gating, deciders and the measured goal."""
from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace
from typing import Any, Mapping

import pytest

from leapflow.hardware.loop import (
    Attempt,
    Decision,
    LoopBudget,
    LoopError,
    LoopHalt,
    LoopSpec,
    LoopSupervisor,
    NativeDecider,
    PolicyDecider,
    RunOutcome,
    ServiceDecider,
    aggregate_effect,
    confirm_goal,
    parse_budget,
)
from leapflow.hardware.loop.contract import brief
from leapflow.hardware.verification import OperationVerdict, VerdictStatus

CELL = "yahboom/piper_cell"
GOAL = {"object": "o1", "at": {"x": 300.0, "y": 120.0}}


def _spec(**overrides: Any) -> LoopSpec:
    fields: dict[str, Any] = {"workcell": CELL, "recipe": "relocation.v1", "goal": GOAL,
                              "region": {"x_mm": [100.0, 450.0], "y_mm": [-330.0, 330.0]},
                              "decider": "native", "budget": LoopBudget(1)}
    return LoopSpec(**{**fields, **overrides})


class _Cycle:
    """A scripted cycle: every method records its call and answers from a script."""

    def __init__(self, *, runs: list[RunOutcome] | None = None,
                 verdicts: list[OperationVerdict] | None = None) -> None:
        self.calls: list[str] = []
        self.orientations: list[dict[str, Any]] = []
        self.runs = list(runs if runs is not None else [RunOutcome(True, "committed", ("run-1",))])
        self.verdicts = list(verdicts if verdicts is not None else [
            OperationVerdict(VerdictStatus.SUCCESS.value, 0.9, 2.0, "o1 success")])
        self.decisions: list[dict[str, str]] = []

    async def observe(self) -> Mapping[str, Any]:
        self.calls.append("observe")
        return {"object": {"object_id": "o1", "center": [300.0, 120.0, 20.0]}}

    async def decide(self, orientation: Mapping[str, Any]) -> Decision:
        self.calls.append("decide")
        self.orientations.append(dict(orientation))
        return Decision("service", {"place": "a"}, {"place": f"c-{len(self.orientations)}"})

    async def act(self, decision: Decision) -> RunOutcome:
        self.calls.append("act")
        return self.runs.pop(0)

    async def confirm(self) -> tuple[OperationVerdict, Mapping[str, Any]]:
        self.calls.append("confirm")
        return self.verdicts.pop(0), {"deviation_mm": 2.0, "gripper_mm": 1.0}


async def _never(*_: Any, **__: Any) -> Mapping[str, Any]:
    raise AssertionError("the cycle made a child call")


def _run(cycle: _Cycle, spec: LoopSpec | None = None, **overrides: Any) -> SimpleNamespace:
    """Run *cycle*; the outcome is the ``LoopResult`` or the ``LoopHalt`` it ended with, with notes and events."""
    notes: list[tuple[str, str]] = []
    events: list[str] = []
    supervisor = LoopSupervisor(spec or _spec(**overrides), call=_never, live=lambda: True,
                                progress=lambda event: events.append(event["stage"]),
                                note=lambda kind, text: notes.append((kind, text)))
    try:
        outcome: Any = asyncio.run(supervisor.run(cycle))
    except LoopHalt as halt:
        outcome = halt
    return SimpleNamespace(outcome=outcome, notes=notes, events=events)


# ---------------------------------------------------------------- the cycle


def test_one_cycle_runs_observe_decide_act_confirm_in_order_and_reports_a_measured_verdict() -> None:
    result = _run(_Cycle())
    outcome = result.outcome

    assert outcome.status == "success" and outcome.measured_task_outcome == "verified"
    assert outcome.side_effect_state == "committed" and outcome.next_step == ""
    assert outcome.verdict == {"status": "success", "confidence": 0.9, "deviation": 2.0, "detail": "o1 success",
                               "measurement": {"deviation_mm": 2.0, "gripper_mm": 1.0}}
    (attempt,) = outcome.attempts
    assert attempt.to_dict() == {
        "attempt": 1, "observation": {"object": {"object_id": "o1", "center": [300.0, 120.0, 20.0]}},
        "decision": {"decider": "service", "choices": {"place": "a"}, "consultations": {"place": "c-1"}},
        "consultation_refs": [{"call_id": "c-1", "disposition": "adopted"}], "run_ids": ["run-1"],
        "verdict": outcome.verdict,
    }
    assert outcome.to_dict() == {"verdict": outcome.verdict, "attempts": [attempt.to_dict()],
                                 "measured_task_outcome": "verified", "next_step": ""}
    assert result.events == ["observed", "decided", "confirmed", "completed"]
    assert [kind for kind, _ in result.notes] == ["decision", "finding"]
    assert "adopted place=a over 1 attempt(s)" in result.notes[0][1] and "goal success; o1 success" in result.notes[1][1]


def test_a_cycle_whose_act_was_refused_before_any_effect_is_re_decided_from_a_fresh_observation() -> None:
    cycle = _Cycle(runs=[RunOutcome.refused("plan_stale", "moved 9 mm", side_effect_state="none"),
                         RunOutcome(True, "committed", ("run-2",))])

    result = _run(cycle, budget=LoopBudget(3))
    outcome = result.outcome

    assert cycle.calls == ["observe", "decide", "act", "observe", "decide", "act", "confirm"]
    assert [o["attempt"] for o in cycle.orientations] == [1, 2] and "previous" not in cycle.orientations[0]
    assert cycle.orientations[1]["previous"] == {"attempt": 1, "failure_code": "plan_stale", "error": "moved 9 mm",
                                                 "consultations": {"place": "c-1"}}
    assert cycle.orientations[1]["observation"] == cycle.orientations[0]["observation"], "fresh, not replayed"
    assert [a.number for a in outcome.attempts] == [1, 2] and outcome.status == "success"
    assert outcome.attempts[0].verdict == {"ok": False, "side_effect_state": "none", "run_ids": [],
                                          "failure_code": "plan_stale", "error": "moved 9 mm"}
    assert outcome.attempts[0].consultation_refs == ()
    assert outcome.attempts[1].consultation_refs[0]["call_id"] == "c-2"
    assert result.events == ["observed", "decided", "observed", "decided", "confirmed", "completed"]
    assert [kind for kind, _ in result.notes] == ["decision", "decision", "finding"]
    assert "re-deciding" in result.notes[0][1] and outcome.side_effect_state == "committed"


def test_the_budget_bounds_re_decisions_and_the_last_refusal_is_the_halt() -> None:
    cycle = _Cycle(runs=[RunOutcome.refused("plan_stale", "stale", side_effect_state="none")] * 3)

    result = _run(cycle, budget=LoopBudget(2))

    assert isinstance(result.outcome, LoopHalt)
    assert cycle.calls == ["observe", "decide", "act"] * 2
    assert result.outcome.code == "plan_stale" and result.outcome.recoverable is True
    assert result.outcome.side_effect_state == "none"
    assert result.events == ["observed", "decided", "observed", "decided"]
    assert [kind for kind, _ in result.notes] == ["decision"]


def test_an_effect_of_any_kind_blocks_a_re_decision() -> None:
    for state in ("committed", "partial", "unknown"):
        cycle = _Cycle(runs=[RunOutcome.refused("guard_failed", "stopped", side_effect_state=state)])

        result = _run(cycle, budget=LoopBudget(3))

        assert isinstance(result.outcome, LoopHalt)
        assert cycle.calls == ["observe", "decide", "act"], state
        assert result.outcome.recoverable is False and result.outcome.side_effect_state == state
        assert result.notes == []


def test_the_duration_bound_is_checked_before_the_next_cycle(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter(range(1, 100))
    monkeypatch.setattr("leapflow.hardware.loop.supervisor.time.monotonic", lambda: float(next(clock)))
    cycle = _Cycle(runs=[RunOutcome.refused("plan_stale", "stale", side_effect_state="none")] * 5)

    result = _run(cycle, budget=LoopBudget(5, 3.5))

    assert isinstance(result.outcome, LoopHalt) and cycle.calls == ["observe", "decide", "act"] * 2


def test_a_repeatable_decider_runs_again_after_a_measured_failure_until_the_budget_ends() -> None:
    unmet = OperationVerdict(VerdictStatus.FAILURE.value, 0.8, 40.0, "o1 failure (40.0 mm from the goal)")
    met = OperationVerdict(VerdictStatus.SUCCESS.value, 0.9, 1.0, "o1 success")
    runs = [RunOutcome(True, "committed", ("run-1",)), RunOutcome(True, "committed", ("run-2",))]
    cycle = _Cycle(runs=list(runs), verdicts=[unmet, met])

    result = _run(cycle, repeatable=True, decider="policy", budget=LoopBudget(2))
    outcome = result.outcome

    assert cycle.calls == ["observe", "decide", "act", "confirm"] * 2
    assert cycle.orientations[1]["previous"] == {"attempt": 1, "verdict": unmet.to_dict()}
    assert outcome.status == "success" and outcome.measured_task_outcome == "verified"
    assert outcome.side_effect_state == "committed", "two committed cycles are committed, not partial"
    assert [kind for kind, _ in result.notes] == ["finding", "decision", "finding"]

    # Not repeatable, or out of budget: the measured failure goes back to the model with its next step.
    for overrides in ({"repeatable": False}, {"repeatable": True}):
        cycle = _Cycle(runs=list(runs), verdicts=[unmet, met])
        result = _run(cycle, **overrides)
        assert cycle.calls == ["observe", "decide", "act", "confirm"]
        assert result.outcome.status == "failure" and result.outcome.measured_task_outcome == "unverified"
        assert "perceive.snapshot" in result.outcome.next_step
        assert [kind for kind, _ in result.notes] == ["decision", "finding", "next_step"]


def test_an_inconclusive_verdict_exits_even_for_a_repeatable_decider() -> None:
    cycle = _Cycle(verdicts=[OperationVerdict(VerdictStatus.INCONCLUSIVE.value, 0.0, detail="could not measure")])

    result = _run(cycle, repeatable=True, budget=LoopBudget(3))

    assert cycle.calls == ["observe", "decide", "act", "confirm"] and result.outcome.status == "inconclusive"
    assert result.outcome.measured_task_outcome == "unverified" and "scene.confirm" in result.outcome.next_step


# ---------------------------------------------------------------- child calls


def test_revocation_and_unavailable_children_stop_the_loop_before_any_effect() -> None:
    async def unavailable(name: str, arguments: Mapping[str, Any], call_id: str) -> Mapping[str, Any]:
        return {"ok": False, "error_type": "capability_unavailable", "failure_code": "capability_unavailable",
                "error": f"{name} is not available in this frame", "run_id": "x"}

    supervisor = LoopSupervisor(_spec(), call=unavailable, live=lambda: True)
    with pytest.raises(LoopHalt) as halted:
        asyncio.run(supervisor.call("hw_skill_run", {}, "run-1"))
    assert halted.value.code == "capability_unavailable" and halted.value.failure_class == "invalid_request"
    assert halted.value.recoverable is True and halted.value.child == {"run_id": "x", "failure_code": "capability_unavailable",
                                                                        "error_type": "capability_unavailable"}

    revoked = LoopSupervisor(_spec(), call=unavailable, live=lambda: False)
    with pytest.raises(LoopHalt) as halted:
        asyncio.run(revoked.call("hw_skill_run", {}, "run-1"))
    assert halted.value.code == "recipe_revoked"


def test_a_failed_child_that_is_not_unavailable_is_the_cycle_s_own_evidence() -> None:
    refused = {"ok": False, "status": "refused", "failure_code": "plan_stale", "side_effect_state": "none"}

    async def call(name: str, arguments: Mapping[str, Any], call_id: str) -> Mapping[str, Any]:
        return refused

    assert asyncio.run(LoopSupervisor(_spec(), call=call, live=lambda: True).call("hw_skill_run", {}, "run-1")) is refused


# ---------------------------------------------------------------- contract


def test_budget_parsing_and_effect_aggregation() -> None:
    assert parse_budget(3, 0) == LoopBudget(3, 0.0) and LoopBudget(2, 10.0).allows(2, 9.9)
    assert not LoopBudget(2, 10.0).allows(3, 0.0) and not LoopBudget(2, 10.0).allows(1, 10.0)
    assert LoopBudget(2, 10.0).remaining_s(4.0) == 6.0 and LoopBudget(2).remaining_s(4.0) is None
    for bad in (0, -1, True, 2.0, "3"):
        with pytest.raises(LoopError) as refused:
            parse_budget(bad, 0.0)  # type: ignore[arg-type]
        assert refused.value.code == "invalid_budget"
    for bad in (-1.0, math.nan, math.inf, True, "1"):
        with pytest.raises(LoopError):
            parse_budget(1, bad)  # type: ignore[arg-type]

    assert aggregate_effect("none", "committed") == "committed"
    assert aggregate_effect("committed", "none") == "committed"
    assert aggregate_effect("committed", "committed") == "committed"
    assert aggregate_effect("committed", "partial") == "partial"
    assert aggregate_effect("partial", "unknown") == "unknown"
    assert aggregate_effect("none", "none") == "none"
    assert aggregate_effect("none", "garbage") == "unknown"
    assert RunOutcome.refused("x", "y", side_effect_state="none", child={"run_id": "r"}).to_dict() == {
        "ok": False, "side_effect_state": "none", "run_ids": [], "failure_code": "x", "error": "y", "run_id": "r"}
    assert RunOutcome(True, "committed").to_dict() == {"ok": True, "side_effect_state": "committed", "run_ids": [],
                                                        "failure_code": "", "error": ""}
    assert brief({"run_id": "r", "status": None, "error": "", "plan_digest": "d", "extra": 1}) == {"run_id": "r", "plan_digest": "d"}
    assert Attempt(1, {}, {}, (), (), {}).to_dict()["consultation_refs"] == []


# ---------------------------------------------------------------- deciders


def test_native_decider_binds_the_objective_over_the_eligible_candidates() -> None:
    decider = NativeDecider("native", lambda o: ({"place": sorted(o["eligible"]["place"])[0]}, {"cost": 12.5}))

    decision = asyncio.run(decider.decide({"eligible": {"place": ("b", "a")}}))

    assert decision.decider == "native" and decision.choices == {"place": "a"} and decision.detail == {"cost": 12.5}
    assert decision.consultations == {} and decider.name == "native"


def _batch(selected: Mapping[str, str]) -> dict[str, Any]:
    return {"ok": True, "results": {name: {"ok": True, "result": {"selected_id": cid},
                                           "consultation": {"call_id": f"c-{name}"}} for name, cid in selected.items()}}


def test_the_service_decider_is_consulted_per_cycle_with_the_orientations_evidence() -> None:
    calls: list[tuple[str, Mapping[str, Any], str]] = []
    orientations: list[dict[str, Any]] = []

    async def call(name: str, arguments: Mapping[str, Any], call_id: str) -> Mapping[str, Any]:
        calls.append((name, arguments, call_id))
        return _batch({"place": "a"})

    def requests(orientation: Mapping[str, Any]) -> list[dict[str, Any]]:
        orientations.append(dict(orientation))
        return [{"id": "place", "input": {"state": dict(orientation["observation"])}}]

    decider = ServiceDecider(call, service_id="d3", live=lambda: True, requests=requests,
                             bind=lambda o, batch: ({"place": batch["results"]["place"]["result"]["selected_id"]},
                                                    {"place": "c-place"}))

    decision = asyncio.run(decider.decide({"attempt": 2, "observation": {"shift_mm": [1.0, 0.0]}}))

    assert decision == Decision("service", {"place": "a"}, {"place": "c-place"},
                                {"service_id": "d3", "advisory": True})
    ((name, arguments, call_id),) = calls
    assert name == "model_query_batch" and call_id == "decide-2"
    assert arguments == {"service_id": "d3", "requests": [{"id": "place", "input": {"state": {"shift_mm": [1.0, 0.0]}}}]}
    assert orientations[0]["attempt"] == 2

    refused = {"ok": False, "error_type": "service_refused", "failure_code": "privacy_denied", "error": "no consent"}

    async def refusing(name: str, arguments: Mapping[str, Any], call_id: str) -> Mapping[str, Any]:
        return refused

    with pytest.raises(LoopHalt) as halted:
        asyncio.run(ServiceDecider(refusing, service_id="d3", live=lambda: True, requests=lambda o: [],
                                   bind=lambda o, b: ({}, {})).decide({"attempt": 1}))
    assert halted.value.code == "privacy_denied" and halted.value.failure_class == ""
    assert halted.value.child == {"failure_code": "privacy_denied", "error_type": "service_refused"}
    with pytest.raises(LoopHalt) as halted:
        asyncio.run(ServiceDecider(call, service_id="d3", live=lambda: False, requests=lambda o: [],
                                   bind=lambda o, b: ({}, {})).decide({}))
    assert halted.value.code == "recipe_revoked" and len(calls) == 1


def test_the_policy_decider_bounds_its_run_by_the_time_left_in_the_envelope() -> None:
    assert asyncio.run(PolicyDecider("smolvla", "pick it").decide({})) == Decision(
        "policy", {"policy": "smolvla"}, detail={"task": "pick it"})
    assert asyncio.run(PolicyDecider("smolvla", "pick it", 30.0).decide({"remaining_s": 12.5})).detail == {
        "task": "pick it", "duration_s": 12.5}
    assert asyncio.run(PolicyDecider("smolvla", "pick it", 30.0).decide({"remaining_s": None})).detail["duration_s"] == 30.0


# ---------------------------------------------------------------- the goal


def _confirm_result(status: str, **result: Any) -> dict[str, Any]:
    return {"ok": True, "status": "succeeded", "side_effect_state": "none",
            "result": {"status": status, "confidence": 0.9, "presence": True, "deviation_mm": 2.0, **result}}


def _reader(*answers: Mapping[str, Any]) -> Any:
    script = list(answers)
    calls: list[tuple[str, Mapping[str, Any], str]] = []

    async def call(name: str, arguments: Mapping[str, Any], call_id: str) -> Mapping[str, Any]:
        calls.append((name, arguments, call_id))
        return script.pop(0)

    call.calls = calls  # type: ignore[attr-defined]
    return call


def test_a_goal_without_an_object_handle_is_skipped_without_any_call() -> None:
    call = _reader()

    verdict, measurement = asyncio.run(confirm_goal(call, workcell=CELL, goal={}))

    assert verdict.status == "skipped" and "telemetry only" in verdict.detail and measurement == {}
    assert call.calls == []


def test_the_goal_is_measured_by_scene_confirm_and_the_gripper_read_after_it() -> None:
    call = _reader(_confirm_result("success", planar_mm=2.0, height_mm=0.5, shift_mm=[2.0, 0.0],
                                   object={"object_id": "o1", "center": [301.0, 120.0, 20.0]}),
                   {"ok": True, "result": {"gripper_mm": 1.0, "tcp": {"x": 301.0, "y": 120.0, "z": 110.0}}})

    verdict, measurement = asyncio.run(confirm_goal(call, workcell=CELL, goal=GOAL, attempt=2,
                                                    gripper_empty=lambda width: width < 5.0 or width >= 60.0))

    assert verdict == OperationVerdict("success", 0.9, 2.0, "o1 success (2.0 mm from the goal)") and verdict.is_success
    assert measurement == {"status": "success", "confidence": 0.9, "presence": True, "deviation_mm": 2.0,
                           "planar_mm": 2.0, "height_mm": 0.5, "shift_mm": [2.0, 0.0],
                           "object": {"object_id": "o1", "center": [301.0, 120.0, 20.0]}, "gripper_mm": 1.0,
                           "tcp": {"x": 301.0, "y": 120.0, "z": 110.0}}
    assert call.calls == [("hw_skill_run", {"workcell": CELL, "skill": "scene.confirm", "args": {
        "object": "o1", "at": {"x": 300.0, "y": 120.0}}}, "confirm-2"),
        ("hw_skill_run", {"workcell": CELL, "skill": "arm.state", "args": {}}, "state-2")]


def test_the_object_at_the_goal_but_still_held_is_a_measured_failure() -> None:
    call = _reader(_confirm_result("success"), {"ok": True, "result": {"gripper_mm": 52.0}})

    verdict, _ = asyncio.run(confirm_goal(call, workcell=CELL, goal=GOAL, gripper_empty=lambda width: width < 5.0))

    assert verdict.status == "failure" and verdict.deviation == 2.0 and "still holds it (52 mm)" in verdict.detail
    # Without a declared meaning of "empty" the gripper width is reported, not judged.
    call = _reader(_confirm_result("success"), {"ok": True, "result": {"gripper_mm": 52.0}})
    verdict, measurement = asyncio.run(confirm_goal(call, workcell=CELL, goal=GOAL))
    assert verdict.status == "success" and measurement["gripper_mm"] == 52.0


@pytest.mark.parametrize("answer", [
    {"ok": False, "failure_code": "target_not_found", "error": "object o1 is not in this snapshot",
     "side_effect_state": "none"},
    {"ok": False, "failure_code": "observation_insufficient", "error": "the remeasure disagrees",
     "side_effect_state": "none"},
    _confirm_result(""),
])
def test_a_goal_that_could_not_be_measured_is_inconclusive_never_a_pass(answer: Mapping[str, Any]) -> None:
    call = _reader(answer)

    verdict, measurement = asyncio.run(confirm_goal(call, workcell=CELL, goal=GOAL))

    assert verdict.status == "inconclusive" and verdict.confidence == 0.0 and not verdict.is_success
    assert measurement == {"refused": brief(answer)}
    assert len(call.calls) == 1, "nothing is read after a refused measurement"


def test_a_failed_gripper_read_leaves_the_measured_object_verdict_standing() -> None:
    call = _reader(_confirm_result("failure", deviation_mm=30.0),
                   {"ok": False, "failure_code": "arm_unavailable", "side_effect_state": "none"})

    verdict, measurement = asyncio.run(confirm_goal(call, workcell=CELL, goal=GOAL, gripper_empty=lambda width: False))

    assert verdict.status == "failure" and "gripper_mm" not in measurement and "tcp" not in measurement
