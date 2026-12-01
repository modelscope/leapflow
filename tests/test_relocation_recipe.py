# Copyright (c) Alibaba, Inc. and its affiliates.
"""The relocation execution recipe: choice binding, packed governed runs, halts and gating."""
from __future__ import annotations

import asyncio
import copy
import json
import math
from types import SimpleNamespace
from typing import Any, Mapping

import pytest

from leapflow.domain.tool_invoker import current_child_admission, declared_timeout
from leapflow.engine.tools.tool_invoker import ScopedToolInvoker
from leapflow.hardware import relocation_recipe as recipe
from leapflow.hardware.loop import LoopBudget, parse_budget
from leapflow.hardware.recipe_plugin import CHILD_TOOLS, HardwareRecipePlugin, RelocationRunner
from leapflow.world_model.specialist_contract import AdvisoryTaskContract

WORKCELL = "yahboom/piper_cell"


def _arguments(**overrides: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "workcell": WORKCELL, "decision_mode": "supplied",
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


def _listing(**limits: Any) -> dict[str, Any]:
    # 13 splits the 16-step program into two runs; the single-run packing is tested at 16.
    published = {"max_steps": 13.0, "speed_pct_max": 30.0, "default_speed_pct": 20.0, **limits}
    return {"ok": True, "workcells": [{"workcell": WORKCELL, "limits": published, "skills": []}]}


_UNLISTED = {"ok": False, "error_type": "capability_unavailable", "failure_code": "capability_unavailable",
             "error": "hw_skill_list is not available in this frame"}


def _step(blocked: bool | None = None, width: float | None = None) -> dict[str, Any]:
    step: dict[str, Any] = {"ok": True}
    if blocked is not None:
        step.update(blocked=blocked, gripper_mm=width)
    return step


def _phase_steps(index: int) -> list[dict[str, Any]]:
    steps = [_step() for _ in range(recipe.PHASE_STEPS[index])]
    if index == 0:
        steps[3] = _step(True, 52.0)
    elif index == 1:
        steps[2], steps[3] = _step(False, 69.0), _step(True, 52.0)
    else:
        steps[2], steps[-1] = _step(False, 69.0), _step(False, 1.0)
    return steps


def _run_result(group: tuple[int, ...], run_id: str = "run-1", **overrides: Any) -> dict[str, Any]:
    """A verified ``hw_skill_run`` result for one packed run of logical phases."""
    tcp = {"x": 339.8, "y": 61.0, "z": 110.0} if 2 in group else {"x": 304.0, "y": 246.0, "z": 145.0}
    steps = [step for index in group for step in _phase_steps(index)]
    result = {"ok": True, "status": "succeeded", "run_id": run_id, "side_effect_state": "committed",
              "result": {"steps": steps, "tcp": tcp}}
    result.update(overrides)
    return result


def _packed() -> list[dict[str, Any]]:
    return [_run_result((0, 1), "run-1"), _run_result((2,), "run-2")]


def _preview(digest: str) -> dict[str, Any]:
    return {"ok": True, "dry_run": True, "workcell": WORKCELL, "side_effect_state": "none",
            "plan": {"digest": digest, "consent": "session", "summary": "run a motion sequence", "args": {}}}


def _advice(selected: Mapping[str, str]) -> dict[str, Any]:
    return {"ok": True, "service_id": "d3", "advisory": True, "results": {
        name: {"ok": True, "result": {"selected_id": cid}, "consultation": {"call_id": f"c-{name}"}}
        for name, cid in selected.items()}}


class _Invoker:
    """Records child calls; answers runs from a script, limits from ``listing`` and decisions from ``advice``."""

    def __init__(self, runs: list[Any] | None = None, advice: Mapping[str, Any] | None = None,
                 listing: Mapping[str, Any] | None = None,
                 reads: Mapping[str, Mapping[str, Any]] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any], str]] = []
        self.runs = list(runs if runs is not None else _packed())
        self.advice = advice
        self.listing = listing if listing is not None else _listing()
        self.reads = dict(reads or {})  # read skills answered by skill id, never consumed

    async def invoke(self, name: str, arguments: Mapping[str, Any], *, call_id: str) -> Mapping[str, Any]:
        self.calls.append((name, copy.deepcopy(dict(arguments)), call_id))
        if name == "model_query_batch":
            return dict(self.advice or {})
        if name == "hw_skill_list":
            return dict(self.listing)
        if name == "hw_skill_run" and str(arguments.get("skill")) in self.reads:
            return copy.deepcopy(self.reads[str(arguments["skill"])])
        answer = self.runs.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def names(self) -> list[str]:
        return [name for name, _, _ in self.calls]

    def run_calls(self) -> list[tuple[str, dict[str, Any], str]]:
        return [call for call in self.calls if call[0] == "hw_skill_run"]

    def skills(self) -> list[str]:
        return [str(arguments["skill"]) for _, arguments, _ in self.run_calls()]


def _run(invoker: Any, arguments: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return asyncio.run(RelocationRunner(invoker, **kwargs).run(arguments))


# ---------------------------------------------------------------- pure recipe


def _bound(**overrides: Any) -> recipe.RelocationRequest:
    request, _ = recipe.bind_speed(recipe.parse_request(_arguments(**overrides)), recipe.workcell_limits({}, WORKCELL))
    return request


def test_phases_keep_the_reviewed_6_5_5_sequences_with_attitude_on_the_first_move_only() -> None:
    phases = recipe.build_phases(_bound(), {"display": "a", "place": "b", "return_height": "a"})

    assert [len(phase["steps"]) for phase in phases] == list(recipe.PHASE_STEPS)
    assert all(phase["speed_pct"] == recipe.DEFAULT_SPEED_PCT for phase in phases)
    poses = [step["pose"] for phase in phases for step in phase["steps"] if step["op"] == "move_linear"]
    assert poses[0] == {"x": 339.8, "y": 61.0, "z": 110.0, "rx": 178.0, "ry": 1.0, "rz": 169.9}
    assert poses[1] == {"x": 339.8, "y": 61.0, "z": 17.7}, "the approach descends from the hover"
    assert all(set(pose) == {"x", "y", "z"} for pose in poses[1:])
    first, second, third = (phase["steps"] for phase in phases)
    assert [step["op"] for step in first] == ["gripper", "move_linear", "move_linear", "gripper", "move_linear", "wait"]
    assert first[3] == {"op": "gripper", "width_mm": 0, "expect": "held"} and first[5]["seconds"] == 2.0
    assert second[0]["pose"] == {"x": 304.0, "y": 246.0, "z": 145.0}
    assert second[3] == {"op": "gripper", "width_mm": 0, "expect": "held"}  # regrasped in place
    assert second[4]["pose"] == {"x": 304.0, "y": 246.0, "z": 145.0}
    assert third[3]["pose"] == {"x": 339.8, "y": 61.0, "z": 110.0} and third[4] == {"op": "gripper", "width_mm": 0}


def test_joint_transit_frees_only_the_two_cross_area_moves() -> None:
    choices = {"display": "a", "place": "b", "return_height": "a"}
    linear = recipe.build_phases(_bound(), choices)
    joint = recipe.build_phases(_bound(transit="joint"), choices)

    ops = [[step["op"] for step in phase["steps"]] for phase in joint]
    assert ops[0] == [step["op"] for step in linear[0]["steps"]]
    assert ops[1][0] == "move" and "move" not in ops[1][1:]
    assert ops[2][0] == "move" and "move" not in ops[2][1:]
    assert [s.get("pose") for p in joint for s in p["steps"]] == [s.get("pose") for p in linear for s in p["steps"]]
    assert recipe.travel_mm(joint) == pytest.approx(recipe.travel_mm(linear))


@pytest.mark.parametrize(("max_steps", "groups"), [
    (16, ((0, 1, 2),)), (13, ((0, 1), (2,))), (17, ((0, 1, 2),)), (18, ((0, 1, 2),)), (24, ((0, 1, 2),)),
    (12, ((0, 1), (2,))), (10, ((0,), (1, 2))), (7, ((0,), (1,), (2,))),
])
def test_phases_pack_greedily_into_the_fewest_runs(max_steps: int, groups: tuple[tuple[int, ...], ...]) -> None:
    assert recipe.pack_runs(max_steps) == groups
    runs = recipe.build_runs(recipe.build_phases(_bound(), {"display": "a", "place": "b", "return_height": "a"}),
                             groups)
    assert [len(run["steps"]) for run in runs] == [sum(recipe.PHASE_STEPS[i] for i in g) for g in groups]


def test_a_phase_longer_than_the_step_limit_is_refused() -> None:
    with pytest.raises(recipe.RecipeError) as exc:
        recipe.pack_runs(5)
    assert exc.value.code == "program_too_long"


@pytest.mark.parametrize(("listing", "expected"), [
    (_listing(), (13, 30, 20, True)),
    (_listing(max_steps=24.0, speed_pct_max=50.0, default_speed_pct=50.0), (24, 50, 50, True)),
    (_listing(default_speed_pct=40.0), (13, 30, 30, True)),
    ({"ok": True, "workcells": [{"workcell": WORKCELL, "limits": None}]}, (64, 25, 25, False)),
    ({"ok": True, "workcells": [{"workcell": "other/cell", "limits": {"max_steps": 8}}]}, (64, 25, 25, False)),
    (_listing(max_steps=True, speed_pct_max=float("nan")), (64, 25, 20, True)),
    (_UNLISTED, (64, 25, 25, False)),
])
def test_unpublished_limits_fall_back_to_the_node_defaults(listing: dict[str, Any],
                                                            expected: tuple[Any, ...]) -> None:
    limits = recipe.workcell_limits(listing, WORKCELL)
    assert (limits.max_steps, limits.speed_pct_max, limits.default_speed_pct, limits.published) == expected


def test_a_bare_workcell_name_is_the_one_node_that_offers_it() -> None:
    two_nodes = {"ok": True, "workcells": [
        {"workcell": WORKCELL, "limits": {"max_steps": 16.0}},
        {"workcell": "other/piper_cell", "limits": {"max_steps": 64.0}},
    ]}

    assert recipe.workcell_limits(two_nodes, "piper_cell").published is False, "an ambiguous name"
    assert recipe.workcell_limits(two_nodes, WORKCELL).max_steps == 16
    single = recipe.workcell_limits(_listing(), "piper_cell")
    assert single.published is True and single.max_steps == 13


def test_speed_binds_to_the_workcell_cap() -> None:
    limits = recipe.workcell_limits(_listing(), WORKCELL)
    parse = recipe.parse_request

    assert recipe.bind_speed(parse(_arguments()), limits)[0].speed_pct == 20
    assert recipe.bind_speed(parse(_arguments(speed_pct=25)), limits)[0].speed_pct == 25
    capped, was_capped = recipe.bind_speed(parse(_arguments(speed_pct=80)), limits)
    assert capped.speed_pct == 30 and was_capped is True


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
    ({"speed_pct": 101}, "invalid_request"),
    ({"transit": "warp"}, "invalid_request"),
    ({"geometry": {"origin_x_mm": 339.8, "origin_y_mm": 61.0, "grasp_z_mm": 17.7,
                   "hover_z_mm": 10.0, "open_mm": 69.5}}, "infeasible_geometry"),
    ({"geometry": {"origin_x_mm": 600.0, "origin_y_mm": 61.0, "grasp_z_mm": 17.7,
                   "hover_z_mm": 110.0, "open_mm": 69.5}}, "infeasible_geometry"),
    ({"presence": {"held_min_mm": 60.0, "held_max_mm": 55.0}}, "invalid_request"),
    ({"policy": "smolvla"}, "invalid_request"),
    ({"decision_mode": "policy", "policy": "smolvla", "choices": None}, "invalid_request"),
    ({"decision_mode": "policy", "policy": "smolvla", "task": "pick it", "fallback_decider": "native"},
     "invalid_request"),
])
def test_invalid_requests_are_refused_before_any_child_call(overrides: dict[str, Any], code: str) -> None:
    invoker = _Invoker()

    result = _run(invoker, _arguments(**overrides))

    assert result["ok"] is False and result["status"] == "refused" and result["failure_code"] == code
    assert result["side_effect_state"] == "none" and result["halted_phase"] == 0
    assert invoker.calls == []


def test_a_refused_origin_names_the_value_and_the_bound_it_failed() -> None:
    """"outside the workspace" alone left the caller to guess what was wrong; the
    refusal must say which pose, by how much, against which declared bound."""
    result = _run(_Invoker(), _arguments(geometry={
        "origin_x_mm": 460.3, "origin_y_mm": 61.0, "grasp_z_mm": 17.7, "hover_z_mm": 110.0, "open_mm": 69.5,
    }))
    assert result["failure_code"] == "infeasible_geometry"
    message = str(result["error"])
    assert "origin x 460.3 mm is outside the workspace x [100, 450]" in message
    assert "origin y" not in message and "grasp z" not in message


def test_duplicate_candidate_ids_are_refused() -> None:
    arguments = _arguments()
    arguments["candidates"]["display"].append({"id": "a", "z_mm": 140.0, "dwell_s": 1.0})
    with pytest.raises(recipe.RecipeError):
        recipe.parse_request(arguments)


def test_run_checks_slice_telemetry_and_locate_the_failing_logical_phase() -> None:
    request = recipe.parse_request(_arguments())
    check = recipe.check_run

    assert check(request, (0, 1), _run_result((0, 1))) is None
    assert check(request, (2,), _run_result((2,))) is None
    assert check(request, (0, 1, 2), _run_result((0, 1, 2))) is None
    assert check(request, (0, 1), _run_result((0, 1), status="failed", ok=False, result={}))[0] == 0
    assert check(request, (0, 1), _run_result((0, 1), timed_out=True, result={}))[0] == 0
    failed = _run_result((0, 1), status="failed", ok=False)
    failed["result"] = {"step": 7, "completed": 6}
    assert check(request, (0, 1), failed)[0] == 1, "step 7 of a 6+5 run belongs to phase 2"
    short = _run_result((0, 1))
    short["result"]["steps"] = short["result"]["steps"][:10]
    assert "step count" in check(request, (0, 1), short)[1]
    dropped = _run_result((0, 1))
    dropped["result"]["steps"][6 + 3] = _step(True, 30.0)
    assert check(request, (0, 1), dropped) == (1, "grasp presence evidence failed")
    stuck = _run_result((2,))
    stuck["result"]["steps"][2] = _step(True, 52.0)
    assert check(request, (2,), stuck)[0] == 2 and "release" in check(request, (2,), stuck)[1]
    drifted = _run_result((0, 1, 2))
    drifted["result"]["tcp"] = {"x": 339.8, "y": 61.0, "z": 130.0}
    assert check(request, (0, 1, 2), drifted) == (2, "terminal hover evidence failed")


# ---------------------------------------------------------------- runner


def test_supplied_mode_packs_two_governed_runs_without_any_model_call() -> None:
    invoker = _Invoker()

    result = _run(invoker, _arguments())

    assert result["ok"] is True and result["status"] == "succeeded"
    assert invoker.names() == ["hw_skill_list", "hw_skill_run", "hw_skill_run"]
    assert [call_id for _, _, call_id in invoker.calls] == ["limits-1", "run-1", "run-2"]
    assert invoker.calls[0][1] == {"node": "yahboom", "skill": recipe.DEFAULT_SKILL}
    for (_, arguments, _), steps, span in zip(invoker.run_calls(), (11, 5), ("1-2", "3")):
        assert arguments["wait"] is True and arguments["workcell"] == WORKCELL and "dry_run" not in arguments
        assert arguments["skill"] == recipe.DEFAULT_SKILL and "consultation_refs" not in arguments
        assert len(arguments["args"]["steps"]) == steps and arguments["args"]["speed_pct"] == 20
        assert f"phase {span}/3" in arguments["intent"]
    assert result["evidence_refs"] == ["run-1", "run-2"]
    assert [run["phases"] for run in result["runs"]] == [[1, 2], [3]]
    assert result["speed_pct"] == 20 and "speed_capped" not in result
    assert result["limits"] == {"max_steps": 13, "published": True}
    assert result["decision"] == {"mode": "supplied", "choices": {"display": "a", "place": "b",
                                                                  "return_height": "a"}}
    assert [event["stage"] for event in result["progress"]] == [
        "observed", "decided", "run_started", "run_verified", "run_started", "run_verified", "confirmed",
        "completed"]
    assert len(json.dumps(result)) < 4000, "the parent result stays compact"
    assert result["goal"] == {} and result["verdict"]["status"] == "skipped"
    assert result["measured_task_outcome"] == "unverified" and result["task_progress"]["key"].endswith(":skipped:1")
    (attempt,) = result["attempts"]
    assert attempt["attempt"] == 1 and attempt["observation"] == {} and attempt["run_ids"] == ["run-1", "run-2"]
    assert attempt["decision"]["choices"] == result["decision"]["choices"] and attempt["consultation_refs"] == []


def test_a_workcell_allowing_16_steps_runs_the_whole_task_once() -> None:
    invoker = _Invoker([_run_result((0, 1, 2))], listing=_listing(max_steps=16.0))

    result = _run(invoker, _arguments())

    assert result["ok"] is True and [run["phases"] for run in result["runs"]] == [[1, 2, 3]]
    ((_, arguments, call_id),) = invoker.run_calls()
    assert call_id == "run-1" and len(arguments["args"]["steps"]) == 16 and "phase 1-3/3" in arguments["intent"]
    assert [event["stage"] for event in result["progress"]] == [
        "observed", "decided", "run_started", "run_verified", "confirmed", "completed"]


def test_a_step_limit_below_one_phase_refuses_before_any_decision_or_motion() -> None:
    invoker = _Invoker(listing=_listing(max_steps=5.0))

    result = _run(invoker, _arguments(decision_mode="service", service_id="d3", choices=None))

    assert result["status"] == "refused" and result["failure_code"] == "program_too_long"
    assert invoker.names() == ["hw_skill_list"] and result["halted_phase"] == 0


def test_requested_speed_is_capped_by_the_workcell_and_reported() -> None:
    invoker = _Invoker()

    result = _run(invoker, _arguments(speed_pct=80))

    assert result["speed_pct"] == 30 and result["speed_capped"] is True
    assert {call[1]["args"]["speed_pct"] for call in invoker.run_calls()} == {30}


def test_a_bare_workcell_is_listed_without_a_node_filter() -> None:
    arguments = _arguments()
    arguments["workcell"] = "piper_cell"
    invoker = _Invoker(listing={"ok": True, "workcells": [
        {"workcell": WORKCELL, "limits": _listing()["workcells"][0]["limits"], "skills": []}]})

    result = _run(invoker, arguments)

    assert result["ok"] is True and result["limits"] == {"max_steps": 13, "published": True}
    assert invoker.calls[0][1] == {"skill": recipe.DEFAULT_SKILL}
    assert all(arguments["workcell"] == "piper_cell" for _, arguments, _ in invoker.run_calls())


def test_unreadable_limits_fall_back_to_the_reviewed_defaults() -> None:
    invoker = _Invoker(runs=[_run_result((0, 1, 2))], listing=_UNLISTED)

    result = _run(invoker, _arguments(speed_pct=60))

    assert result["ok"] is True and len(invoker.run_calls()) == 1, "one run, one approval"
    assert result["limits"] == {"max_steps": 64, "published": False}
    assert result["speed_pct"] == recipe.DEFAULT_SPEED_PCT and result["speed_capped"] is True


def test_dry_run_previews_every_run_and_never_executes() -> None:
    invoker = _Invoker([_preview("d-1"), _preview("d-2")])

    result = _run(invoker, _arguments(dry_run=True))

    assert result["ok"] is True and result["status"] == "previewed" and result["dry_run"] is True
    assert all(arguments.get("dry_run") is True for _, arguments, _ in invoker.run_calls())
    assert len(invoker.run_calls()) == 2 and result["side_effect_state"] == "none"
    assert [(run["phases"], run["plan_digest"], run["consent"]) for run in result["runs"]] == [
        ([1, 2], "d-1", "session"), ([3], "d-2", "session")]
    assert result["evidence_refs"] == [] and "Nothing moved" in result["next_step"]


def test_a_refused_preview_is_a_refusal_not_a_partial_effect() -> None:
    refused = {"ok": False, "failure_code": "unreachable", "error": "pose 3 is out of reach",
               "side_effect_state": "none"}
    invoker = _Invoker([_preview("d-1"), refused])

    result = _run(invoker, _arguments(dry_run=True))

    assert result["status"] == "refused" and result["side_effect_state"] == "none"
    assert result["failure_code"] == "unreachable" and result["halted_phase"] == 3


def test_service_mode_consults_once_over_eligible_candidates_and_attributes_adopted_advice() -> None:
    invoker = _Invoker(advice=_advice({"display": "b", "place": "a", "return_height": "b"}))

    result = _run(invoker, _arguments(decision_mode="service", service_id="d3", choices=None,
                                      artifacts={"scene": "evidence:frame-1"}))

    assert result["ok"] is True
    assert invoker.names() == ["hw_skill_list", "model_query_batch", "hw_skill_run", "hw_skill_run"]
    _, batch, call_id = invoker.calls[1]
    assert call_id == "decide-1" and batch["service_id"] == "d3"
    assert [entry["id"] for entry in batch["requests"]] == list(recipe.DECISIONS)
    assert batch["requests"][0]["input"]["state"]["speed_pct"] == 20, "advice sees the bound speed"
    place = batch["requests"][1]
    assert [option["id"] for option in place["input"]["candidates"]] == ["a", "b"]
    assert place["artifacts"] == {"scene": "evidence:frame-1"}
    refs = [arguments.get("consultation_refs") for _, arguments, _ in invoker.run_calls()]
    assert [ref["call_id"] for ref in refs[0]] == ["c-display", "c-place", "c-return_height"]
    assert refs[1] == [{"call_id": "c-return_height", "disposition": "adopted"}]
    assert result["decision"]["advisory"] is True
    assert invoker.run_calls()[0][1]["args"]["steps"][4]["pose"]["z"] == 132.0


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
    assert invoker.names() == ["hw_skill_list", "model_query_batch"], "no fallback mode and no run"
    assert result["failure_code"] in {"advice_rejected", "privacy_denied"}


def test_a_check_failure_inside_a_packed_run_names_its_own_logical_phase() -> None:
    dropped = _run_result((0, 1))
    dropped["result"]["steps"][6 + 3] = _step(True, 30.0)
    invoker = _Invoker([dropped, _run_result((2,), "run-2")])

    result = _run(invoker, _arguments())

    assert len(invoker.run_calls()) == 1
    assert result["status"] == "halted" and result["failure_code"] == "phase_unverified"
    assert result["halted_phase"] == 2 and result["side_effect_state"] == "committed"


def test_a_release_is_proven_by_the_width_reached_not_by_the_blocked_flag() -> None:
    # The real-machine case (run7): the jaws opened from a 51.4 mm hold, lost the box at
    # 56.4 mm and settled at 63.7 mm -- 0.58 mm short of the 64.3 mm they were asked for,
    # past the channel tolerance, so the gripper reported ``blocked``.
    short = _run_result((0, 1, 2))
    short["result"]["steps"][6 + 2] = {**_step(True, 63.7), "release_at_mm": 56.4}
    result = _run(_Invoker([short], listing=_listing(max_steps=16)), _arguments())
    assert result["status"] == "succeeded", result.get("error")

    # Short of the opening *and* short of the hold's release threshold: still holding.
    held = _run_result((0, 1, 2))
    held["result"]["steps"][6 + 2] = {**_step(True, 52.5), "release_at_mm": 56.4}
    result = _run(_Invoker([held], listing=_listing(max_steps=16)), _arguments())
    assert result["failure_code"] == "phase_unverified" and result["halted_phase"] == 2


def test_an_unverified_later_run_halts_with_a_partial_checkpoint_and_no_later_motion() -> None:
    failed = _run_result((2,), "run-2", ok=False, status="failed", failure_code="presence_lost",
                         side_effect_state="committed", error="object dropped")
    invoker = _Invoker([_run_result((0, 1)), failed])

    result = _run(invoker, _arguments())

    assert result["ok"] is False and result["status"] == "halted"
    assert result["failure_code"] == "presence_lost" and result["side_effect_state"] == "partial"
    assert result["halted_phase"] == 3 and result["evidence_refs"] == ["run-1"]
    assert result["effect_uncertain"] is True and result["recoverable"] is False
    assert "not replayed" in result["next_step"]


def test_unknown_effect_on_the_first_run_is_reported_as_unknown() -> None:
    lost = {"ok": False, "status": "unknown", "side_effect_state": "unknown", "failure_code": "status_lost"}
    invoker = _Invoker([lost])

    result = _run(invoker, _arguments())

    assert len(invoker.run_calls()) == 1
    assert result["side_effect_state"] == "unknown" and result["counts_as_failure"] is True


def test_a_ledger_duplicate_is_a_halt_not_run_success() -> None:
    duplicate = {"ok": True, "already_executed": True, "duplicate_suppressed": True,
                 "execution_status": "completed", "original_result": _run_result((0, 1))}
    invoker = _Invoker([duplicate])

    result = _run(invoker, _arguments())

    assert result["ok"] is False and result["failure_code"] == "duplicate_run"
    assert result["runs"] == [] and len(invoker.run_calls()) == 1


def test_an_unavailable_child_halts_recoverably_before_any_effect() -> None:
    refused = {"ok": False, "error_type": "capability_unavailable", "failure_code": "capability_unavailable",
               "side_effect_state": "none", "error": "hw_skill_run is not available in this frame"}
    invoker = _Invoker([refused])

    result = _run(invoker, _arguments())

    assert result["status"] == "refused" and result["recoverable"] is True
    assert result["side_effect_state"] == "none"


def test_cancellation_during_a_run_propagates_after_earlier_runs() -> None:
    invoker = _Invoker([_run_result((0, 1)), asyncio.CancelledError()])

    with pytest.raises(asyncio.CancelledError):
        _run(invoker, _arguments())
    assert len(invoker.run_calls()) == 2


def test_approvals_requested_counts_runs_a_human_was_asked_about() -> None:
    asked = _run_result((0, 1), approval={"prompted": True})
    covered = _run_result((2,), "run-2", approval={"prompted": False})

    result = _run(_Invoker([asked, covered]), _arguments())

    assert result["approvals_requested"] == 1
    assert [run["approval"] for run in result["runs"]] == [{"prompted": True}, {"prompted": False}]
    failed = _run_result((2,), "run-2", ok=False, status="failed", failure_code="phase_unverified")
    halted = _run(_Invoker([asked, failed]), _arguments())

    assert halted["ok"] is False and halted["approvals_requested"] == 1
    # The real-machine case: the run a person just approved is itself the one that halts.
    # It never reaches ``runs``, yet it was a prompt -- a count of 0 would under-report what
    # the person was asked to judge.
    asked_then_failed = _run_result((0, 1), "run-1", ok=False, status="halted", failure_code="guard_failed",
                                   approval={"prompted": True})
    halted_first = _run(_Invoker([asked_then_failed]), _arguments())

    assert halted_first["ok"] is False and halted_first["runs"] == []
    assert halted_first["approvals_requested"] == 1 and halted_first["child"]["approval"] == {"prompted": True}
    previewed = _run(_Invoker([_preview("d1"), _preview("d2")]), _arguments(dry_run=True))
    assert previewed["approvals_requested"] == 0


def test_revoked_plugin_refuses_every_later_child_call() -> None:
    plugin = HardwareRecipePlugin()
    generation = plugin._generation
    invoker = _Invoker()

    class _RevokeAfterFirstRun(_Invoker):
        async def invoke(self, name: str, arguments: Mapping[str, Any], *, call_id: str) -> Mapping[str, Any]:
            result = await invoker.invoke(name, arguments, call_id=call_id)
            if name == "hw_skill_run":
                plugin.revoke()
            return result

    result = _run(_RevokeAfterFirstRun(), _arguments(), live=lambda: plugin._generation == generation)

    assert invoker.names() == ["hw_skill_list", "hw_skill_run"]
    assert result["failure_code"] == "recipe_revoked" and result["side_effect_state"] == "partial"


def test_progress_callback_errors_never_change_the_outcome() -> None:
    seen: list[str] = []

    def progress(event: Mapping[str, Any]) -> None:
        seen.append(event["stage"])
        raise RuntimeError("renderer gone")

    assert _run(_Invoker(), _arguments(), progress=progress)["ok"] is True
    assert seen[-1] == "completed"


# ---------------------------------------------------------------- loop

_CHOICES = {"display": "a", "place": "b", "return_height": "a"}
_ORIGIN = [341.8, 61.0, 20.0]  # o1 measured 2 mm from the caller's declared origin
_GRASPS = ({"grasp_id": "g1", "object_id": "o1", "open_mm": 60.0, "score": 0.9,
           "grasp": {"x": _ORIGIN[0], "y": _ORIGIN[1], "z": _ORIGIN[2], "rx": 180.0, "ry": 0.0, "rz": -90.0},
           "pregrasp": {"x": _ORIGIN[0], "y": _ORIGIN[1], "z": 100.0, "rx": 180.0, "ry": 0.0, "rz": -90.0}},
          {"grasp_id": "g2", "object_id": "o1", "open_mm": 55.0, "score": 0.5,
           "grasp": {"x": _ORIGIN[0], "y": _ORIGIN[1], "z": _ORIGIN[2], "rx": 180.0, "ry": 0.0, "rz": 0.0}})


def _read(skill: str, **result: Any) -> dict[str, Any]:
    return {"ok": True, "status": "succeeded", "side_effect_state": "none", "result": dict(result)}


def _reads(*, status: str = "success", deviation: float = 2.0, presence: bool = True,
           grasps: bool = True) -> dict[str, dict[str, Any]]:
    """Read skills for a handle cycle: the object where it was remembered, grasps on it, an empty gripper."""
    confirm = _read("scene.confirm", status=status, confidence=0.9, presence=presence, deviation_mm=deviation,
                    planar_mm=deviation, height_mm=0.5, shift_mm=[2.0, 0.0], tolerance_mm=8.0,
                    object={"object_id": "o1", "center": list(_ORIGIN)})
    if not presence:
        confirm["result"].update(status="failure", planar_mm=None)
    return {
        "scene.confirm": confirm,
        "arm.state": _read("arm.state", gripper_mm=1.0, tcp={"x": _ORIGIN[0], "y": _ORIGIN[1], "z": 110.0}),
        **({"grasp.propose": _read("grasp.propose", object={"object_id": "o1", "center": list(_ORIGIN)},
                                    grasps=[dict(grasp) for grasp in _GRASPS])} if grasps else {}),
    }


def test_build_phases_with_a_handle_grasps_on_refs_and_returns_to_the_measured_origin() -> None:
    phases = recipe.build_phases(_bound(), {"display": "a", "place": "b", "return_height": "a"},
                                  {"grasp": "grasp:g1", "object": "o1", "x": 341.8, "y": 61.0, "open_mm": 60.0})

    grasp = phases[0]["steps"]
    assert [(step["op"], step.get("ref"), step.get("expect")) for step in grasp[:4]] == [
        ("gripper", "grasp:g1", None), ("move", "grasp:g1.pregrasp", None),
        ("move_linear", "grasp:g1.grasp", "reached"), ("gripper", "grasp:g1", "held")]
    assert "pose" not in grasp[1] and "width_mm" not in grasp[0], "the proposal's own opening and approach"
    assert [grasp[4]["pose"][axis] for axis in ("x", "y")] == [341.8, 61.0] and grasp[4]["expect"] == "held", \
        "display above the measured origin"
    assert phases[1]["steps"][2]["width_mm"] == 60.0, "release opens to the proposal's width"
    assert phases[1]["steps"][3] == {"op": "gripper", "grip": "close", "ref": "object:o1", "expect": "held"}, \
        "the regrasp names the object, so the final release puts it back where the jaws open"
    assert [phases[2]["steps"][0]["pose"][axis] for axis in ("x", "y")] == [341.8, 61.0], \
        "the object comes back to where it was measured"
    # The objective counts declared destinations only; a ref target is measured by the node at run time.
    points = [(341.8, 61.0, 145.0), (304.0, 246.0, 145.0), (304.0, 246.0, 17.7),
              (304.0, 246.0, 145.0), (341.8, 61.0, 145.0), (341.8, 61.0, 17.7),
              (341.8, 61.0, 110.0)]
    assert recipe.travel_mm(phases) == pytest.approx(sum(math.dist(a, b) for a, b in zip(points, points[1:])))
    assert recipe.goal_for(recipe.parse_request(_arguments(object="o1"))) == {"object": "o1"}
    assert recipe.goal_for(recipe.parse_request(_arguments(object="o1", goal_at={"x": 300, "y": 120}))) == {
        "object": "o1", "at": {"x": 300.0, "y": 120.0}}
    assert recipe.goal_for(_bound()) == {}


def test_a_wrist_camera_centres_the_hover_and_needs_an_object() -> None:
    with pytest.raises(recipe.RecipeError, match="wrist_camera"):
        recipe.parse_request(_arguments(wrist_camera="camera.wrist"))
    assert "center" not in recipe.build_phases(_bound(), _CHOICES, None)[0]["steps"][1]
    request = _bound(object="o1", wrist_camera="camera.wrist")
    handle = {"grasp": "grasp:g1", "object": "o1", "x": 341.8, "y": 61.0, "open_mm": 60.0}
    grasp, place, back = (phase["steps"] for phase in recipe.build_phases(request, _CHOICES, handle))
    assert grasp[1]["ref"] == "grasp:g1.pregrasp" and grasp[1]["center"] == "camera.wrist"
    assert all("center" not in step for step in [*grasp[:1], *grasp[2:], *place, *back])
    # The close ends its run: what follows is planned once the jaws report where they are.
    assert recipe.pack_runs(13, split=True) == ((0, 1), (2,)) == recipe.pack_runs(13)
    assert recipe.pack_runs(16, split=True) == ((0, 1), (2,)) and recipe.pack_runs(16) == ((0, 1, 2),)
    closed = {"ok": True, "result": {"steps": [{}, {}, {}, {"tcp": {"x": 345.6, "y": 61.0, "z": 20.0}}]}}
    assert recipe.executed_grasp(closed, (0, 1)) == (345.6, 61.0)
    assert recipe.executed_grasp(closed, (1,)) is None and recipe.executed_grasp(_run_result((0,)), (0,)) is None


def test_with_a_wrist_camera_the_return_leg_aims_at_where_the_jaws_closed() -> None:
    closed = _run_result((0, 1), "run-1")
    closed["result"]["steps"][3]["tcp"] = {"x": 345.6, "y": 61.0, "z": 20.0}
    parked = _run_result((2,), "run-2")
    parked["result"]["tcp"] = {"x": 345.6, "y": 61.0, "z": 110.0}  # the terminal hover follows the close
    invoker = _Invoker([closed, parked], reads=_reads())

    result = _run(invoker, _arguments(object="o1", wrist_camera="camera.wrist"))

    assert result["ok"] is True and result["status"] == "succeeded", result["error"]
    assert result["verdict"]["status"] == "success"
    first, second = [arguments["args"]["steps"] for _, arguments, _ in invoker.run_calls()
                     if arguments["skill"] == "motion.sequence"]
    assert first[1]["center"] == "camera.wrist" and len(first) == 11 and len(second) == 5
    assert [second[0]["pose"][axis] for axis in ("x", "y")] == [345.6, 61.0], "back above the closed jaws"
    assert [second[1]["pose"][axis] for axis in ("x", "y")] == [345.6, 61.0]
    assert result["goal"] == {"object": "o1", "at": {"x": 341.8, "y": 61.0}}, "the goal is where it was measured"


def test_an_object_handle_is_confirmed_grasped_on_refs_and_its_goal_measured() -> None:
    notes: list[tuple[str, str]] = []
    invoker = _Invoker(reads=_reads())

    result = _run(invoker, _arguments(object="o1"), note=lambda kind, text: notes.append((kind, text)))

    assert result["ok"] is True and result["status"] == "succeeded"
    assert invoker.skills() == ["scene.confirm", "grasp.propose", "motion.sequence", "motion.sequence",
                                "scene.confirm", "arm.state"]
    assert [call_id for _, _, call_id in invoker.calls] == [
        "limits-1", "observe-1-confirm", "observe-1-propose", "run-1", "run-2", "confirm-1", "state-1"]
    observe, propose = invoker.calls[1][1], invoker.calls[2][1]
    assert observe["args"] == {"object": "o1"} and propose["args"] == {"object": "o1"}
    assert invoker.calls[5][1]["args"] == {"object": "o1", "at": {"x": 341.8, "y": 61.0}}
    steps = [step for _, arguments, _ in invoker.run_calls() if arguments["skill"] == "motion.sequence"
             for step in arguments["args"]["steps"]]
    assert steps[0] == {"op": "gripper", "grip": "open", "ref": "grasp:g1"} and steps[2]["ref"] == "grasp:g1.grasp"
    assert {"op": "gripper", "grip": "close", "ref": "object:o1", "expect": "held"} in steps, \
        "the regrasp names the object so the handle follows it to where it is returned"
    assert result["decision"]["choices"]["grasp"] == "g1", "the decider did not name one: the best score"
    assert result["goal"] == {"object": "o1", "at": {"x": 341.8, "y": 61.0}}
    assert result["verdict"]["status"] == "success" and result["verdict"]["measurement"]["gripper_mm"] == 1.0
    assert result["measured_task_outcome"] == "verified" and result["task_progress"]["key"].endswith(":success:1")
    (attempt,) = result["attempts"]
    assert attempt["observation"]["object"] == {"object_id": "o1", "center": _ORIGIN, "shift_mm": [2.0, 0.0]}
    assert [grasp["grasp_id"] for grasp in attempt["observation"]["grasps"]] == ["g1", "g2"]
    assert attempt["run_ids"] == ["run-1", "run-2"] and attempt["verdict"]["status"] == "success"
    assert [kind for kind, _ in notes] == ["decision", "finding"]
    assert len(json.dumps(result)) < 6000, "the parent result stays compact"


class _Views(_Invoker):
    """Answers ``scene.confirm`` from a per-call script (the goal camera, then the wrist, ...)."""

    def __init__(self, views: list[dict[str, Any]], runs: list[Any] | None = None) -> None:
        super().__init__(runs=runs, reads=_reads())
        self.views = list(views)

    async def invoke(self, name: str, arguments: Mapping[str, Any], *, call_id: str) -> Mapping[str, Any]:
        if name == "hw_skill_run" and str(arguments.get("skill")) == "scene.confirm" and self.views:
            self.calls.append((name, copy.deepcopy(dict(arguments)), call_id))
            return self.views.pop(0)
        return await super().invoke(name, arguments, call_id=call_id)


def _view(camera: str, deviation: float = 2.0, status: str = "success", sized: bool = False) -> dict[str, Any]:
    obj = {"object_id": "o1", "center": list(_ORIGIN), "camera": camera}
    if sized:
        obj.update(size={"length": 97.0, "width": 58.0, "height": 22.0}, yaw_deg=-43.0)
    return _read("scene.confirm", status=status, confidence=0.9, presence=True, deviation_mm=deviation,
                 planar_mm=deviation, height_mm=0.5, shift_mm=[deviation, 0.0], tolerance_mm=8.0, object=obj)


_STEP_BACK = {"speed_pct": 20.0, "steps": [{"op": "move_linear", "pose": {"x": 304.0, "y": 246.0, "z": 145.0},
                                                        "expect": "reached"}]}
_AFTER_RUNS = ["scene.confirm", "arm.state", "motion.sequence", "scene.confirm", "arm.state"]


def test_a_goal_measured_by_another_camera_steps_the_arm_back_and_is_measured_again() -> None:
    # The arm hovers over the returned object: the camera that defined the goal is
    # shadowed, the wrist answers 8.6 mm off, and alone that would fail the goal.
    wrist = _view("camera.wrist", deviation=8.6, status="failure")
    invoker = _Views([_view("camera"), wrist, _view("camera")], runs=[*_packed(), _run_result((), "run-3")])
    notes: list[tuple[str, str]] = []

    result = _run(invoker, _arguments(object="o1"), note=lambda kind, text: notes.append((kind, text)))

    assert result["status"] == "succeeded" and result["measured_task_outcome"] == "verified"
    assert result["verdict"]["status"] == "success"
    assert result["verdict"]["measurement"]["object"]["camera"] == "camera", "the goal camera's word stands"
    assert result["verdict"]["measurement"]["shadowed_view"] == {"camera": "camera.wrist", "status": "failure",
                                                                      "planar_mm": 8.6}, \
        "the shadowed reading stays beside the verdict that replaced it"
    assert invoker.skills()[4:] == _AFTER_RUNS
    assert [call_id for _, _, call_id in invoker.calls][5:] == [
        "confirm-1", "state-1", "run-3", "confirm-1-stepped-back", "state-1-stepped-back"]
    step_back = invoker.run_calls()[6][1]
    assert step_back["args"] == _STEP_BACK and "step back" in step_back["intent"].lower()
    assert result["runs"][-1] == {"run": 3, "phases": [], "purpose": "step_back", "run_id": "run-3",
                                  "status": "succeeded", "side_effect_state": "committed"}
    assert result["step_back"] == {"pose": {"x": 304.0, "y": 246.0, "z": 145.0}, "status": "succeeded",
                                   "run_id": "run-3", "side_effect_state": "committed"}
    assert result["evidence_refs"] == ["run-1", "run-2", "run-3"]
    stages = [stage["stage"] for stage in result["progress"]]
    assert stages.count("run_started") == 3 and "stepped_back" in stages and "run_verified" in stages
    assert any(kind == "finding" and "camera.wrist" in text for kind, text in notes)


def test_a_goal_that_could_not_be_measured_is_measured_again_after_stepping_back() -> None:
    blind = {"ok": False, "status": "failed", "failure_code": "observation_insufficient",
             "error": "o1 cannot be measured reliably (occlusion, missing depth, or measurement disagreement)"}
    invoker = _Views([_view("camera"), blind, _view("camera")], runs=[*_packed(), _run_result((), "run-3")])

    result = _run(invoker, _arguments(object="o1"))

    assert result["status"] == "succeeded" and result["verdict"]["status"] == "success"
    assert result["verdict"]["measurement"]["object"]["camera"] == "camera"
    assert result["verdict"]["measurement"]["shadowed_view"] == {"camera": "no camera", "status": "inconclusive",
                                                                  "planar_mm": None}
    assert invoker.skills()[4:] == ["scene.confirm", "motion.sequence", "scene.confirm", "arm.state"], \
        "a measurement that could not be made reads no gripper"
    assert result["step_back"]["status"] == "succeeded"


def test_a_refused_step_back_leaves_the_first_measurement_in_place() -> None:
    wrist = _view("camera.wrist", deviation=8.6, status="failure")
    refused = {"ok": False, "status": "refused", "failure_code": "unreachable", "side_effect_state": "none",
               "error": "step 1: unreachable"}
    invoker = _Views([_view("camera"), wrist], runs=[*_packed(), refused])

    result = _run(invoker, _arguments(object="o1"))

    assert result["ok"] is True and result["status"] == "goal_not_met"
    assert result["verdict"]["measurement"]["planar_mm"] == 8.6, "the wrist word stands: nothing better was had"
    assert result["step_back"] == {"pose": {"x": 304.0, "y": 246.0, "z": 145.0}, "status": "refused",
                                   "failure_code": "unreachable", "error": "step 1: unreachable",
                                   "side_effect_state": "none"}
    assert len(result["runs"]) == 2 and "stepped_back" not in [stage["stage"] for stage in result["progress"]]


def test_no_step_back_without_a_place_or_when_the_goal_camera_measured_the_goal() -> None:
    assert recipe.step_back(recipe.parse_request(_policy_arguments()), {}) is None
    assert recipe.step_back(_bound(transit="joint", speed_pct=25), {"display": "a", "place": "a", "return_height": "c"}) == {
        "speed_pct": 25.0, "steps": [{"op": "move", "pose": {"x": 204.0, "y": 146.0, "z": 100.0}, "expect": "reached"}]}
    invoker = _Views([_view("camera"), _view("camera")], runs=_packed())
    result = _run(invoker, _arguments(object="o1"))
    assert result["status"] == "succeeded" and "step_back" not in result and len(result["runs"]) == 2


def test_a_goal_not_met_under_the_arm_is_measured_again_after_stepping_back() -> None:
    # run14: the goal camera read the returned box with the gripper over it, saw 83 x 47
    # of a 97 x 58 mm box, and called the goal 11 mm off; a lift with the arm away
    # read it within 0.5 mm of its start. A goal met under the arm stands; one not
    # met is measured again with the arm out of the way before it is called missed.
    under = _view("camera", deviation=11.2, status="failure", sized=True)
    invoker = _Views([_view("camera", sized=True), under, _view("camera", sized=True)],
                     runs=[*_packed(), _run_result((), "run-3")])

    result = _run(invoker, _arguments(object="o1"))

    assert result["status"] == "succeeded" and result["verdict"]["status"] == "success"
    assert result["verdict"]["measurement"]["shadowed_view"] == {"camera": "camera", "status": "failure",
                                                                      "planar_mm": 11.2}
    assert result["step_back"]["status"] == "succeeded" and len(result["runs"]) == 3
    # The arm clear of the goal: a miss is the object's, and the reading stands.
    clear = _Views([_view("camera", sized=True), under], runs=_packed())
    clear.reads["arm.state"]["result"]["tcp"] = {"x": _ORIGIN[0] + 120.0, "y": _ORIGIN[1], "z": 110.0}
    result = _run(clear, _arguments(object="o1"))
    assert result["status"] == "goal_not_met" and "step_back" not in result and len(result["runs"]) == 2
    assert "shadowed_view" not in result["verdict"]["measurement"]


def test_a_stale_plan_with_no_effect_is_re_decided_from_a_fresh_observation_and_a_new_consultation() -> None:
    stale = {"ok": False, "status": "refused", "failure_code": "plan_stale", "side_effect_state": "none",
             "error": "object o1 moved 9 mm since planning"}
    advice = _advice({"display": "b", "place": "a", "return_height": "b", "grasp": "g2"})
    notes: list[tuple[str, str]] = []
    invoker = _Invoker([stale, *_packed()], advice=advice, reads=_reads())

    result = _run(invoker, _arguments(decision_mode="service", service_id="d3", choices=None, object="o1"),
                  budget=LoopBudget(3), note=lambda kind, text: notes.append((kind, text)))

    assert result["ok"] is True and result["status"] == "succeeded", "the second cycle landed"
    assert invoker.skills() == ["scene.confirm", "grasp.propose", "motion.sequence",
                                "scene.confirm", "grasp.propose", "motion.sequence", "motion.sequence",
                                "scene.confirm", "arm.state"]
    assert [call[2] for call in invoker.calls if call[0] != "hw_skill_run"] == ["limits-1", "decide-1", "decide-2"]
    assert [call_id for _, _, call_id in invoker.run_calls()] == [
        "observe-1-confirm", "observe-1-propose", "run-1", "observe-2-confirm", "observe-2-propose",
        "run-2-1", "run-2-2", "confirm-2", "state-2"]
    first, second = (call[1]["requests"] for call in invoker.calls if call[0] == "model_query_batch")
    assert [entry["id"] for entry in first] == [*recipe.DECISIONS, "grasp"]
    assert first[0]["input"]["state"]["object"]["center"] == _ORIGIN
    # What the node really returns nests poses inside each grasp; the advisory
    # contract refuses a state deeper than four levels, so the consultation must
    # carry it bounded, with the measurements still typed.
    assert first[3]["input"]["state"]["grasps"][0]["grasp"] == json.dumps(_GRASPS[0]["grasp"], sort_keys=True)
    for request in (*first, *second):
        AdvisoryTaskContract("decision").validate_input(request["input"])
    assert "previous_attempt" not in first[0]["input"]["state"]
    assert second[3]["input"]["state"]["previous_attempt"] == {
        "attempt": 1, "failure_code": "plan_stale", "error": "object o1 moved 9 mm since planning",
        "consultations": {"display": "c-display", "place": "c-place", "return_height": "c-return_height",
                          "grasp": "c-grasp"}}
    assert [option["id"] for option in second[3]["input"]["candidates"]] == ["g1", "g2"]
    steps = invoker.run_calls()[5][1]["args"]["steps"]
    assert steps[0]["ref"] == "grasp:g2"
    # The re-consulted advice is what the re-decided run adopts; the first attempt's IDs are history.
    assert [ref["disposition"] for ref in invoker.run_calls()[5][1]["consultation_refs"]] == ["adopted"] * 3
    # The refused first attempt still recorded the advice it acted on; the re-decided run adopts the re-consultation.
    assert [ref["call_id"] for ref in invoker.run_calls()[2][1]["consultation_refs"]] == ["c-display", "c-place", "c-return_height"]
    assert len(result["attempts"]) == 2 and result["attempts"][0]["verdict"]["failure_code"] == "plan_stale"
    assert result["attempts"][0]["consultation_refs"] == [] and result["attempts"][1]["run_ids"] == ["run-1", "run-2"]
    assert result["decision"]["consultations"]["grasp"] == "c-grasp"
    assert [kind for kind, _ in notes] == ["decision", "decision", "finding"]


def test_a_single_eligible_grasp_is_bound_without_asking_the_service() -> None:
    # The real planner proposed one grasp for the box, and D3-Nano refused the
    # one-option choice question (native_http): nothing to choose is not a decision.
    reads = _reads()
    reads["grasp.propose"]["result"]["grasps"] = reads["grasp.propose"]["result"]["grasps"][:1]
    invoker = _Invoker(_packed(), advice=_advice({"display": "b", "place": "a", "return_height": "b"}), reads=reads)

    result = _run(invoker, _arguments(decision_mode="service", service_id="d3", choices=None, object="o1"))

    assert result["ok"] is True and result["status"] == "succeeded"
    (batch,) = [call[1] for call in invoker.calls if call[0] == "model_query_batch"]
    assert [entry["id"] for entry in batch["requests"]] == list(recipe.DECISIONS), "a one-option question is not asked"
    assert result["decision"]["choices"] == {"display": "b", "place": "a", "return_height": "b", "grasp": "g1"}
    assert result["decision"]["settled"] == {"grasp": "g1"}
    assert result["decision"]["consultations"] == {
        "display": "c-display", "place": "c-place", "return_height": "c-return_height"}
    refs = [step["ref"] for _, arguments, _ in invoker.run_calls() if arguments["skill"] == "motion.sequence"
            for step in arguments["args"]["steps"] if step.get("ref")]
    assert refs[:2] == ["grasp:g1", "grasp:g1.pregrasp"]


def test_a_refused_run_with_an_effect_is_never_re_decided() -> None:
    dropped = _run_result((0, 1))
    dropped["result"]["steps"][6 + 3] = _step(True, 30.0)
    invoker = _Invoker([dropped], reads=_reads())

    result = _run(invoker, _arguments(object="o1"), budget=LoopBudget(3))

    assert result["ok"] is False and result["status"] == "halted" and result["side_effect_state"] == "committed"
    assert result["failure_code"] == "phase_unverified" and result["recoverable"] is False
    assert invoker.skills() == ["scene.confirm", "grasp.propose", "motion.sequence"], "one cycle only"
    assert len(result["attempts"]) == 1 and result["attempts"][0]["verdict"]["side_effect_state"] == "committed"


@pytest.mark.parametrize("reads", [
    _reads(presence=False),
    _reads(status="failure", deviation=30.0),
    _reads(grasps=False),
])
def test_an_object_that_moved_or_cannot_be_grasped_exits_to_the_model_before_any_motion(reads: dict[str, Any]) -> None:
    invoker = _Invoker(reads=reads)

    result = _run(invoker, _arguments(object="o1"), budget=LoopBudget(3))

    assert result["ok"] is False and result["status"] == "refused" and result["side_effect_state"] == "none"
    assert result["failure_code"] in {"target_moved", "no_feasible_grasp"} and result["recoverable"] is True
    assert "perceive.lift" in result["next_step"] and "motion.sequence" not in invoker.skills()
    assert "attempts" not in result


def test_an_object_measured_outside_the_workspace_exits_to_the_model() -> None:
    reads = _reads()
    reads["scene.confirm"]["result"]["object"] = {"object_id": "o1", "center": [480.0, 61.0, 20.0]}
    invoker = _Invoker(reads=reads)

    result = _run(invoker, _arguments(object="o1"))

    assert result["failure_code"] == "infeasible_geometry" and result["side_effect_state"] == "none"
    assert invoker.skills() == ["scene.confirm", "grasp.propose"]


def test_a_cell_without_the_observing_skills_keeps_the_declared_geometry() -> None:
    unoffered = {"ok": False, "error_type": "capability_unavailable", "failure_code": "capability_unavailable",
                 "side_effect_state": "none", "error": "scene.confirm is not available in this frame"}
    notes: list[str] = []
    invoker = _Invoker(reads={"scene.confirm": unoffered})

    result = _run(invoker, _arguments(object="o1"), note=lambda _, text: notes.append(text))

    assert result["ok"] is True and invoker.skills() == ["scene.confirm", "motion.sequence", "motion.sequence"]
    assert invoker.run_calls()[1][1]["args"]["steps"][0] == {"op": "gripper", "width_mm": 69.5}
    assert result["goal"] == {} and result["verdict"]["status"] == "skipped"
    assert notes and "does not offer scene.confirm" in notes[0]


def test_without_a_handle_the_budget_stays_at_one_attempt() -> None:
    stale = {"ok": False, "failure_code": "plan_stale", "side_effect_state": "none", "error": "stale"}
    invoker = _Invoker([stale])

    result = _run(invoker, _arguments(), budget=LoopBudget(3))

    assert result["failure_code"] == "plan_stale" and invoker.skills() == ["motion.sequence"]


def _policy_arguments(**overrides: Any) -> dict[str, Any]:
    arguments = _arguments(decision_mode="policy", policy="smolvla", task="pick the block and put it back",
                           object="o1", goal_at={"x": 300.0, "y": 120.0}, choices=None, attitude=None,
                           geometry=None, candidates=None, presence=None)
    arguments.update(overrides)
    return {key: value for key, value in arguments.items() if value is not None}


def _policy_run(run_id: str = "run-1") -> dict[str, Any]:
    return {"ok": True, "status": "succeeded", "run_id": run_id, "side_effect_state": "committed",
            "result": {"ended": "done", "progress": 1.0}}


def test_policy_mode_runs_the_policy_once_and_measures_the_goal() -> None:
    invoker = _Invoker([_policy_run("run-9")], reads=_reads(grasps=False))

    result = _run(invoker, _policy_arguments())

    assert result["ok"] is True and result["status"] == "succeeded"
    assert invoker.skills() == ["policy.run", "scene.confirm", "arm.state"]
    ((_, arguments, call_id),) = invoker.run_calls()[:1]
    assert call_id == "run-1" and arguments["skill"] == "policy.run" and arguments["wait"] is True
    assert arguments["args"] == {"policy": "smolvla", "task": "pick the block and put it back"}
    assert arguments["timeout_s"] == recipe.DEFAULT_PHASE_TIMEOUT_S and "dry_run" not in arguments
    assert result["decision"] == {"mode": "policy", "policy": "smolvla", "task": "pick the block and put it back"}
    assert result["goal"] == {"object": "o1", "at": {"x": 300.0, "y": 120.0}}
    assert result["verdict"]["status"] == "success" and result["measured_task_outcome"] == "verified"
    assert result["attempts"][0]["decision"]["decider"] == "policy" and result["runs"][0]["phases"] == []
    assert result["evidence_refs"] == ["run-9"] and result["limits"]["max_steps"] == 13


def test_policy_mode_reruns_after_an_unmet_goal_only_while_the_budget_lasts() -> None:
    unmet = _reads(status="failure", deviation=40.0, grasps=False)
    invoker = _Invoker([_policy_run("run-1"), _policy_run("run-2")], reads=unmet)

    result = _run(invoker, _policy_arguments(), budget=parse_budget(2, 0.0))

    assert result["ok"] is True and result["status"] == "goal_not_met"
    assert [call_id for _, _, call_id in invoker.calls] == [
        "limits-1", "run-1", "confirm-1", "state-1", "run-2-1", "confirm-2", "state-2"]
    assert len(result["attempts"]) == 2 and result["measured_task_outcome"] == "unverified"
    assert "perceive.snapshot" in result["next_step"] and result["side_effect_state"] == "committed"
    # The default budget is one attempt: the same unmet goal goes straight back to the model.
    single = _run(_Invoker([_policy_run()], reads=unmet), _policy_arguments())
    assert single["status"] == "goal_not_met" and len(single["attempts"]) == 1


def test_a_failed_policy_run_with_an_effect_is_not_rerun() -> None:
    halted = {"ok": False, "status": "halted", "run_id": "run-1", "failure_code": "shield_violation",
              "side_effect_state": "partial", "error": "the shield refused a joint target"}
    invoker = _Invoker([halted, _policy_run("run-2")], reads=_reads(grasps=False))

    result = _run(invoker, _policy_arguments(), budget=parse_budget(3, 0.0))

    assert result["ok"] is False and result["status"] == "halted" and result["failure_code"] == "shield_violation"
    assert result["side_effect_state"] == "partial" and invoker.skills() == ["policy.run"]
    assert result["approvals_requested"] == 0 and result["attempts"][0]["verdict"]["run_id"] == "run-1"


def test_policy_mode_previews_through_the_same_governed_run() -> None:
    invoker = _Invoker([_preview("d-p")], reads=_reads(grasps=False))

    result = _run(invoker, _policy_arguments(dry_run=True))

    assert result["status"] == "previewed" and result["side_effect_state"] == "none"
    ((_, arguments, _),) = invoker.run_calls()
    assert arguments["dry_run"] is True and arguments["skill"] == "policy.run"
    assert result["runs"] == [{"run": 1, "phases": [], "plan_digest": "d-p", "consent": "session",
                               "summary": "run a motion sequence"}]
    assert invoker.skills() == ["policy.run"] and "task_progress" not in result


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
    assert tool.x_leapflow["child_tools"] == list(CHILD_TOOLS) == ["hw_skill_run", "model_query_batch",
                                                                    "hw_skill_list"]
    assert tool.x_leapflow["execution_policy"] == "external_side_effect"
    declared = tool.x_leapflow["timeout_s"]
    assert declared == recipe.TOOL_TIMEOUT_S >= len(recipe.PHASE_STEPS) * recipe.MAX_PHASE_TIMEOUT_S
    assert declared_timeout({"function": {"x_leapflow": tool.x_leapflow}}) == declared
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
    runs = _packed()
    seen: list[tuple[str, str, frozenset[str]]] = []

    async def dispatch(tool_call: dict[str, Any], tool_call_id: str) -> Mapping[str, Any]:
        seen.append((tool_call["name"], tool_call_id, current_child_admission()))
        return _listing() if tool_call["name"] == "hw_skill_list" else runs.pop(0)

    invoker = ScopedToolInvoker.for_parent(definition, dispatch=dispatch, catalog=lambda: catalog,
                                           parent_call_id="call-1")
    assert invoker is not None
    result = _run(invoker, _arguments())

    assert result["ok"] is True
    assert seen == [("hw_skill_list", "call-1/limits-1", frozenset({"hw_skill_list"}))] + [
        ("hw_skill_run", f"call-1/run-{n}", frozenset({"hw_skill_run"})) for n in (1, 2)]
    assert [child["call_id"] for child in invoker.children()] == ["call-1/limits-1", "call-1/run-1",
                                                                  "call-1/run-2"]
