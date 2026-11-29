# Copyright (c) Alibaba, Inc. and its affiliates.
"""The relocation execution recipe: choice binding, governed phases, halts and gating."""
from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace
from typing import Any, Mapping

import pytest

from leapflow.domain.tool_invoker import current_child_admission
from leapflow.engine.tools.tool_invoker import ScopedToolInvoker
from leapflow.hardware import relocation_recipe as recipe
from leapflow.hardware.recipe_plugin import CHILD_TOOLS, HardwareRecipePlugin, RelocationRunner


def _arguments(**overrides: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "workcell": "yahboom/piper_cell", "decision_mode": "supplied",
        "choices": {"display": "a", "place": "b", "return_height": "a"},
        "attitude": {"rx": 178.0, "ry": 1.0, "rz": 169.9, "evidence_ref": "arm_state:run-1"},
        "geometry": {"origin_x_mm": 339.8, "origin_y_mm": 61.0, "grasp_z_mm": 17.7,
                     "hover_z_mm": 110.0, "open_mm": 69.5},
        "candidates": {
            "display": [{"id": "a", "z_mm": 145.0, "dwell_s": 2.0}, {"id": "b", "z_mm": 132.0, "dwell_s": 1.0},
                        {"id": "c", "z_mm": 118.0, "dwell_s": 3.0}],
            "place": [{"id": "a", "x_mm": 204.0, "y_mm": 146.0}, {"id": "b", "x_mm": 304.0, "y_mm": 246.0},
                      {"id": "c", "x_mm": 204.0, "y_mm": 346.0}],
            "return_height": [{"id": "a", "z_mm": 145.0}, {"id": "b", "z_mm": 150.0}, {"id": "c", "z_mm": 100.0}],
        },
        "workspace": {"x_mm": [100.0, 450.0], "y_mm": [-330.0, 330.0], "z_mm": [0.0, 400.0]},
        "presence": {"held_min_mm": 49.0, "held_max_mm": 55.0},
    }
    arguments.update(overrides)
    return {key: value for key, value in arguments.items() if value is not None}


def _step(blocked: bool | None = None, width: float | None = None) -> dict[str, Any]:
    step: dict[str, Any] = {"ok": True}
    if blocked is not None:
        step.update(blocked=blocked, gripper_mm=width)
    return step


def _phase_result(index: int, **overrides: Any) -> dict[str, Any]:
    steps = [_step() for _ in range(recipe.PHASE_STEPS[index])]
    tcp = {"x": 300.0, "y": 200.0, "z": 145.0}
    if index == 0:
        steps[2] = _step(True, 52.0)
    elif index == 1:
        steps[2], steps[5] = _step(False, 69.0), _step(True, 52.0)
    else:
        steps[2], steps[-1] = _step(False, 69.0), _step(False, 1.0)
        tcp = {"x": 339.8, "y": 61.0, "z": 110.0}
    result = {"ok": True, "status": "succeeded", "run_id": f"run-{index + 1}", "side_effect_state": "committed",
              "result": {"steps": steps, "tcp": tcp}}
    result.update(overrides)
    return result


def _advice(selected: Mapping[str, str]) -> dict[str, Any]:
    return {"ok": True, "service_id": "d3", "advisory": True, "results": {
        name: {"ok": True, "result": {"selected_id": cid}, "consultation": {"call_id": f"c-{name}"}}
        for name, cid in selected.items()}}


class _Invoker:
    """Records child calls; answers phases from a script and decisions from ``advice``."""

    def __init__(self, phases: list[Any] | None = None, advice: Mapping[str, Any] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any], str]] = []
        self.phases = list(phases if phases is not None else [_phase_result(i) for i in range(3)])
        self.advice = advice

    async def invoke(self, name: str, arguments: Mapping[str, Any], *, call_id: str) -> Mapping[str, Any]:
        self.calls.append((name, copy.deepcopy(dict(arguments)), call_id))
        if name == "model_query_batch":
            return dict(self.advice or {})
        answer = self.phases.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, asyncio.Event):
            await answer.wait()
            return {}
        return answer

    def names(self) -> list[str]:
        return [name for name, _, _ in self.calls]


def _run(invoker: Any, arguments: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return asyncio.run(RelocationRunner(invoker, **kwargs).run(arguments))


# ---------------------------------------------------------------- pure recipe


def test_phases_keep_the_reviewed_5_7_5_sequences_with_attitude_on_the_first_move_only() -> None:
    request = recipe.parse_request(_arguments())
    phases = recipe.build_phases(request, {"display": "a", "place": "b", "return_height": "a"})

    assert [len(phase["steps"]) for phase in phases] == list(recipe.PHASE_STEPS)
    assert all(phase["speed_pct"] == recipe.MAX_SPEED_PCT for phase in phases)
    poses = [step["pose"] for phase in phases for step in phase["steps"] if step["op"] == "move_linear"]
    assert poses[0] == {"x": 339.8, "y": 61.0, "z": 17.7, "rx": 178.0, "ry": 1.0, "rz": 169.9}
    assert all(set(pose) == {"x", "y", "z"} for pose in poses[1:])
    first, second, third = (phase["steps"] for phase in phases)
    assert [step["op"] for step in first] == ["gripper", "move_linear", "gripper", "move_linear", "wait"]
    assert first[2] == {"op": "gripper", "width_mm": 0, "expect": "held"} and first[4]["seconds"] == 2.0
    assert second[0]["pose"] == {"x": 304.0, "y": 246.0, "z": 145.0}
    assert second[3]["pose"]["z"] == pytest.approx(17.7 + 45.0) and second[6]["expect"] == "held"
    assert third[3]["pose"] == {"x": 339.8, "y": 61.0, "z": 110.0} and third[4] == {"op": "gripper", "width_mm": 0}


def test_candidates_outside_the_declared_workspace_are_never_eligible() -> None:
    eligible = recipe.eligible_candidates(recipe.parse_request(_arguments()))

    assert eligible == {"display": ("a", "b", "c"), "place": ("a", "b"), "return_height": ("a", "b", "c")}
    blocked = _arguments()
    blocked["candidates"]["place"] = [{"id": "c", "x_mm": 204.0, "y_mm": 346.0}]
    with pytest.raises(recipe.RecipeError) as exc:
        recipe.eligible_candidates(recipe.parse_request(blocked))
    assert exc.value.code == "no_feasible_candidate"


def test_native_choice_is_deterministic_and_honours_the_declared_dwell_cost() -> None:
    request = recipe.parse_request(_arguments(decision_mode="native", choices=None))
    eligible = recipe.eligible_candidates(request)

    choices, cost = recipe.native_choices(request, eligible)
    assert choices == recipe.native_choices(request, eligible)[0]
    assert choices == {"display": "c", "place": "a", "return_height": "c"}
    assert cost == pytest.approx(recipe.travel_mm(recipe.build_phases(request, choices)), abs=1e-3)

    costly = recipe.parse_request(_arguments(decision_mode="native", choices=None,
                                             objective={"dwell_mm_per_s": 1000.0}))
    assert recipe.native_choices(costly, eligible)[0]["display"] == "b"


@pytest.mark.parametrize(("overrides", "code"), [
    ({"attitude": {"rx": 178.0, "ry": 1.0, "rz": 169.9}}, "invalid_request"),
    ({"attitude": {"rx": 900.0, "ry": 1.0, "rz": 169.9, "evidence_ref": "x"}}, "invalid_request"),
    ({"decision_mode": "service", "choices": None}, "invalid_request"),
    ({"decision_mode": "native"}, "invalid_request"),
    ({"choices": None}, "invalid_request"),
    ({"speed_pct": 40}, "invalid_request"),
    ({"geometry": {"origin_x_mm": 339.8, "origin_y_mm": 61.0, "grasp_z_mm": 17.7,
                   "hover_z_mm": 10.0, "open_mm": 69.5}}, "infeasible_geometry"),
    ({"geometry": {"origin_x_mm": 600.0, "origin_y_mm": 61.0, "grasp_z_mm": 17.7,
                   "hover_z_mm": 110.0, "open_mm": 69.5}}, "infeasible_geometry"),
    ({"presence": {"held_min_mm": 60.0, "held_max_mm": 55.0}}, "invalid_request"),
])
def test_invalid_requests_are_refused_before_any_child_call(overrides: dict[str, Any], code: str) -> None:
    invoker = _Invoker()

    result = _run(invoker, _arguments(**overrides))

    assert result["ok"] is False and result["status"] == "refused" and result["failure_code"] == code
    assert result["side_effect_state"] == "none" and result["halted_phase"] == 0
    assert invoker.calls == []


def test_duplicate_candidate_ids_are_refused() -> None:
    arguments = _arguments()
    arguments["candidates"]["display"].append({"id": "a", "z_mm": 140.0, "dwell_s": 1.0})
    with pytest.raises(recipe.RecipeError):
        recipe.parse_request(arguments)


def test_phase_checks_require_verified_terminal_presence_evidence() -> None:
    request = recipe.parse_request(_arguments())

    assert [recipe.check_phase(request, i, _phase_result(i)) for i in range(3)] == [None, None, None]
    assert recipe.check_phase(request, 0, _phase_result(0, status="failed", ok=False))
    assert recipe.check_phase(request, 0, _phase_result(0, timed_out=True))
    empty = _phase_result(0)
    empty["result"]["steps"] = empty["result"]["steps"][:4]
    assert "step count" in recipe.check_phase(request, 0, empty)
    dropped = _phase_result(1)
    dropped["result"]["steps"][5] = _step(True, 30.0)
    assert "grasp" in recipe.check_phase(request, 1, dropped)
    stuck = _phase_result(2)
    stuck["result"]["steps"][2] = _step(True, 52.0)
    assert "release" in recipe.check_phase(request, 2, stuck)
    drifted = _phase_result(2)
    drifted["result"]["tcp"] = {"x": 339.8, "y": 61.0, "z": 130.0}
    assert "hover" in recipe.check_phase(request, 2, drifted)


# ---------------------------------------------------------------- runner


def test_supplied_mode_runs_three_governed_phases_without_any_model_call() -> None:
    invoker = _Invoker()

    result = _run(invoker, _arguments())

    assert result["ok"] is True and result["status"] == "succeeded"
    assert invoker.names() == ["hw_skill_run"] * 3
    assert [call_id for _, _, call_id in invoker.calls] == ["phase-1", "phase-2", "phase-3"]
    for index, (_, arguments, _) in enumerate(invoker.calls):
        assert arguments["wait"] is True and arguments["workcell"] == "yahboom/piper_cell"
        assert arguments["skill"] == recipe.DEFAULT_SKILL and "consultation_refs" not in arguments
        assert len(arguments["args"]["steps"]) == recipe.PHASE_STEPS[index]
        assert f"phase {index + 1}/3" in arguments["intent"]
    assert result["evidence_refs"] == ["run-1", "run-2", "run-3"]
    assert result["decision"] == {"mode": "supplied", "choices": {"display": "a", "place": "b",
                                                                  "return_height": "a"}}
    assert [event["stage"] for event in result["progress"]] == [
        "decided", "phase_started", "phase_verified", "phase_started", "phase_verified",
        "phase_started", "phase_verified", "completed"]
    assert len(json.dumps(result)) < 4000, "the parent result stays compact"


def test_service_mode_consults_once_over_eligible_candidates_and_attributes_adopted_advice() -> None:
    invoker = _Invoker(advice=_advice({"display": "b", "place": "a", "return_height": "b"}))

    result = _run(invoker, _arguments(decision_mode="service", service_id="d3", choices=None,
                                      artifacts={"scene": "evidence:frame-1"}))

    assert result["ok"] is True
    assert invoker.names() == ["model_query_batch"] + ["hw_skill_run"] * 3
    name, batch, call_id = invoker.calls[0]
    assert call_id == "decide-1" and batch["service_id"] == "d3"
    assert [entry["id"] for entry in batch["requests"]] == list(recipe.DECISIONS)
    place = batch["requests"][1]
    assert [option["id"] for option in place["input"]["candidates"]] == ["a", "b"]
    assert place["artifacts"] == {"scene": "evidence:frame-1"}
    refs = [arguments.get("consultation_refs") for _, arguments, _ in invoker.calls[1:]]
    assert refs[0] == [{"call_id": "c-display", "disposition": "adopted"}]
    assert [ref["call_id"] for ref in refs[1]] == ["c-display", "c-place", "c-return_height"]
    assert refs[2] == [{"call_id": "c-return_height", "disposition": "adopted"}]
    assert result["decision"]["advisory"] is True
    assert invoker.calls[1][1]["args"]["steps"][3]["pose"]["z"] == 132.0


@pytest.mark.parametrize("advice", [
    _advice({"display": "b", "place": "c", "return_height": "b"}),
    _advice({"display": "b", "place": "a"}),
    {"ok": False, "error_type": "service_refused", "failure_code": "privacy_denied",
     "error": "endpoint consent missing"},
])
def test_rejected_or_refused_advice_fails_closed_before_any_motion(advice: dict[str, Any]) -> None:
    invoker = _Invoker(advice=advice)

    result = _run(invoker, _arguments(decision_mode="service", service_id="d3", choices=None))

    assert result["ok"] is False and result["side_effect_state"] == "none"
    assert invoker.names() == ["model_query_batch"], "no fallback mode and no phase"
    assert result["failure_code"] in {"advice_rejected", "privacy_denied"}


def test_unverified_middle_phase_halts_with_a_partial_checkpoint_and_no_later_motion() -> None:
    failed = _phase_result(1, ok=False, status="failed", failure_code="presence_lost",
                           side_effect_state="committed", error="object dropped")
    invoker = _Invoker([_phase_result(0), failed, _phase_result(2)])

    result = _run(invoker, _arguments())

    assert invoker.names() == ["hw_skill_run"] * 2
    assert result["ok"] is False and result["status"] == "halted"
    assert result["failure_code"] == "presence_lost" and result["side_effect_state"] == "partial"
    assert result["halted_phase"] == 2 and result["evidence_refs"] == ["run-1"]
    assert result["effect_uncertain"] is True and result["recoverable"] is False
    assert "not replayed" in result["next_step"]


def test_unknown_effect_on_the_first_phase_is_reported_as_unknown() -> None:
    lost = {"ok": False, "status": "unknown", "side_effect_state": "unknown", "failure_code": "status_lost"}
    invoker = _Invoker([lost])

    result = _run(invoker, _arguments())

    assert invoker.names() == ["hw_skill_run"]
    assert result["side_effect_state"] == "unknown" and result["counts_as_failure"] is True


def test_a_ledger_duplicate_is_a_halt_not_phase_success() -> None:
    duplicate = {"ok": True, "already_executed": True, "duplicate_suppressed": True,
                 "execution_status": "completed", "original_result": _phase_result(0)}
    invoker = _Invoker([duplicate])

    result = _run(invoker, _arguments())

    assert result["ok"] is False and result["failure_code"] == "duplicate_phase"
    assert result["phases"] == [] and invoker.names() == ["hw_skill_run"]


def test_an_unavailable_child_halts_recoverably_before_any_effect() -> None:
    refused = {"ok": False, "error_type": "capability_unavailable", "failure_code": "capability_unavailable",
               "side_effect_state": "none", "error": "hw_skill_run is not available in this frame"}
    invoker = _Invoker([refused])

    result = _run(invoker, _arguments())

    assert result["status"] == "refused" and result["recoverable"] is True
    assert result["side_effect_state"] == "none"


def test_cancellation_during_a_phase_propagates_after_earlier_phases() -> None:
    invoker = _Invoker([_phase_result(0), asyncio.CancelledError()])

    with pytest.raises(asyncio.CancelledError):
        _run(invoker, _arguments())
    assert invoker.names() == ["hw_skill_run"] * 2


def test_revoked_plugin_refuses_every_later_child_call() -> None:
    plugin = HardwareRecipePlugin()
    generation = plugin._generation
    invoker = _Invoker()

    class _RevokeAfterFirst(_Invoker):
        async def invoke(self, name: str, arguments: Mapping[str, Any], *, call_id: str) -> Mapping[str, Any]:
            result = await invoker.invoke(name, arguments, call_id=call_id)
            plugin.revoke()
            return result

    result = _run(_RevokeAfterFirst(), _arguments(), live=lambda: plugin._generation == generation)

    assert invoker.names() == ["hw_skill_run"]
    assert result["failure_code"] == "recipe_revoked" and result["side_effect_state"] == "partial"


def test_progress_callback_errors_never_change_the_outcome() -> None:
    seen: list[str] = []

    def progress(event: Mapping[str, Any]) -> None:
        seen.append(event["stage"])
        raise RuntimeError("renderer gone")

    assert _run(_Invoker(), _arguments(), progress=progress)["ok"] is True
    assert seen[-1] == "completed"


# ---------------------------------------------------------------- plugin


def test_relocate_without_a_caller_bound_invoker_moves_nothing() -> None:
    result = asyncio.run(HardwareRecipePlugin().relocate(**_arguments()))

    assert result["ok"] is False and result["failure_code"] == "child_invoker_unavailable"
    assert result["side_effect_state"] == "none"


def test_plugin_publishes_nothing_until_a_fleet_is_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LEAPFLOW_FLEET_NODES", raising=False)
    plugin = HardwareRecipePlugin()
    assert plugin.tools == []

    plugin.bind_runtime(hardware_registry=SimpleNamespace(settings=SimpleNamespace(fleet_nodes="")))
    assert plugin.tools == []

    nodes = json.dumps([{"node_id": "yahboom", "endpoint": "http://127.0.0.1:9", "token": "t"}])
    plugin.bind_runtime(hardware_registry=SimpleNamespace(settings=SimpleNamespace(fleet_nodes=nodes)))
    (tool,) = plugin.tools
    assert tool.name == recipe.TOOL_NAME
    assert tool.x_leapflow["child_tools"] == list(CHILD_TOOLS)
    assert tool.x_leapflow["execution_policy"] == "external_side_effect"
    assert tool.x_leapflow.get("disclosure") != "bootstrap"


def test_plugin_scope_disposal_revokes_future_child_calls() -> None:
    effects: list[Any] = []
    plugin = HardwareRecipePlugin()
    plugin.bind_runtime(effect_scope=SimpleNamespace(effect=effects.append))

    (revoke,) = effects
    before = plugin._generation
    revoke()
    assert plugin._generation == before + 1


def test_recipe_runs_end_to_end_through_the_scoped_invoker() -> None:
    nodes = json.dumps([{"node_id": "yahboom", "endpoint": "http://127.0.0.1:9", "token": "t"}])
    plugin = HardwareRecipePlugin()
    plugin.bind_runtime(hardware_registry=SimpleNamespace(settings=SimpleNamespace(fleet_nodes=nodes)))
    (tool,) = plugin.tools
    definition = {"type": "function", "function": {"name": tool.name, "x_leapflow": dict(tool.x_leapflow)}}
    catalog = [definition] + [{"type": "function", "function": {
        "name": name, "x_leapflow": {"execution_policy": "external_side_effect"}}} for name in CHILD_TOOLS]
    phases = [_phase_result(i) for i in range(3)]
    seen: list[tuple[str, str, frozenset[str]]] = []

    async def dispatch(tool_call: dict[str, Any], tool_call_id: str) -> Mapping[str, Any]:
        seen.append((tool_call["name"], tool_call_id, current_child_admission()))
        return phases.pop(0)

    invoker = ScopedToolInvoker.for_parent(definition, dispatch=dispatch, catalog=lambda: catalog,
                                           parent_call_id="call-1")
    assert invoker is not None
    result = _run(invoker, _arguments())

    assert result["ok"] is True
    assert seen == [("hw_skill_run", f"call-1/phase-{n}", frozenset({"hw_skill_run"})) for n in (1, 2, 3)]
    assert [child["call_id"] for child in invoker.children()] == ["call-1/phase-1", "call-1/phase-2",
                                                                  "call-1/phase-3"]
