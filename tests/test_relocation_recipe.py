# Copyright (c) Alibaba, Inc. and its affiliates.
"""The relocation execution recipe: choice binding, packed governed runs, halts and gating."""
from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace
from typing import Any, Mapping

import pytest

from leapflow.domain.tool_invoker import current_child_admission, declared_timeout
from leapflow.engine.tools.tool_invoker import ScopedToolInvoker
from leapflow.hardware import relocation_recipe as recipe
from leapflow.hardware.recipe_plugin import CHILD_TOOLS, HardwareRecipePlugin, RelocationRunner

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
    published = {"max_steps": 16.0, "speed_pct_max": 30.0, "default_speed_pct": 20.0, **limits}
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
        steps[2], steps[5] = _step(False, 69.0), _step(True, 52.0)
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
                 listing: Mapping[str, Any] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any], str]] = []
        self.runs = list(runs if runs is not None else _packed())
        self.advice = advice
        self.listing = listing if listing is not None else _listing()

    async def invoke(self, name: str, arguments: Mapping[str, Any], *, call_id: str) -> Mapping[str, Any]:
        self.calls.append((name, copy.deepcopy(dict(arguments)), call_id))
        if name == "model_query_batch":
            return dict(self.advice or {})
        if name == "hw_skill_list":
            return dict(self.listing)
        answer = self.runs.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def names(self) -> list[str]:
        return [name for name, _, _ in self.calls]

    def run_calls(self) -> list[tuple[str, dict[str, Any], str]]:
        return [call for call in self.calls if call[0] == "hw_skill_run"]


def _run(invoker: Any, arguments: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return asyncio.run(RelocationRunner(invoker, **kwargs).run(arguments))


# ---------------------------------------------------------------- pure recipe


def _bound(**overrides: Any) -> recipe.RelocationRequest:
    request, _ = recipe.bind_speed(recipe.parse_request(_arguments(**overrides)), recipe.workcell_limits({}, WORKCELL))
    return request


def test_phases_keep_the_reviewed_6_7_5_sequences_with_attitude_on_the_first_move_only() -> None:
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
    assert second[3]["pose"]["z"] == pytest.approx(17.7 + 45.0) and second[6]["expect"] == "held"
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
    (16, ((0, 1), (2,))), (13, ((0, 1), (2,))), (17, ((0, 1), (2,))), (18, ((0, 1, 2),)), (24, ((0, 1, 2),)),
    (12, ((0,), (1, 2))), (7, ((0,), (1,), (2,))),
])
def test_phases_pack_greedily_into_the_fewest_runs(max_steps: int, groups: tuple[tuple[int, ...], ...]) -> None:
    assert recipe.pack_runs(max_steps) == groups
    runs = recipe.build_runs(recipe.build_phases(_bound(), {"display": "a", "place": "b", "return_height": "a"}),
                             groups)
    assert [len(run["steps"]) for run in runs] == [sum(recipe.PHASE_STEPS[i] for i in g) for g in groups]


def test_a_phase_longer_than_the_step_limit_is_refused() -> None:
    with pytest.raises(recipe.RecipeError) as exc:
        recipe.pack_runs(6)
    assert exc.value.code == "program_too_long"


@pytest.mark.parametrize(("listing", "expected"), [
    (_listing(), (16, 30, 20, True)),
    (_listing(max_steps=24.0, speed_pct_max=50.0, default_speed_pct=50.0), (24, 50, 50, True)),
    (_listing(default_speed_pct=40.0), (16, 30, 30, True)),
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
    assert single.published is True and single.max_steps == 16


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
    assert check(request, (0, 1), failed)[0] == 1, "step 7 of a 6+7 run belongs to phase 2"
    short = _run_result((0, 1))
    short["result"]["steps"] = short["result"]["steps"][:12]
    assert "step count" in check(request, (0, 1), short)[1]
    dropped = _run_result((0, 1))
    dropped["result"]["steps"][6 + 5] = _step(True, 30.0)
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
    for (_, arguments, _), steps, span in zip(invoker.run_calls(), (13, 5), ("1-2", "3")):
        assert arguments["wait"] is True and arguments["workcell"] == WORKCELL and "dry_run" not in arguments
        assert arguments["skill"] == recipe.DEFAULT_SKILL and "consultation_refs" not in arguments
        assert len(arguments["args"]["steps"]) == steps and arguments["args"]["speed_pct"] == 20
        assert f"phase {span}/3" in arguments["intent"]
    assert result["evidence_refs"] == ["run-1", "run-2"]
    assert [run["phases"] for run in result["runs"]] == [[1, 2], [3]]
    assert result["speed_pct"] == 20 and "speed_capped" not in result
    assert result["limits"] == {"max_steps": 16, "published": True}
    assert result["decision"] == {"mode": "supplied", "choices": {"display": "a", "place": "b",
                                                                  "return_height": "a"}}
    assert [event["stage"] for event in result["progress"]] == [
        "decided", "run_started", "run_verified", "run_started", "run_verified", "completed"]
    assert len(json.dumps(result)) < 4000, "the parent result stays compact"


def test_a_workcell_allowing_24_steps_runs_the_whole_task_once() -> None:
    invoker = _Invoker([_run_result((0, 1, 2))], listing=_listing(max_steps=24.0))

    result = _run(invoker, _arguments())

    assert result["ok"] is True and [run["phases"] for run in result["runs"]] == [[1, 2, 3]]
    ((_, arguments, call_id),) = invoker.run_calls()
    assert call_id == "run-1" and len(arguments["args"]["steps"]) == 18 and "phase 1-3/3" in arguments["intent"]


def test_a_step_limit_below_one_phase_refuses_before_any_decision_or_motion() -> None:
    invoker = _Invoker(listing=_listing(max_steps=6.0))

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

    assert result["ok"] is True and result["limits"] == {"max_steps": 16, "published": True}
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
    dropped["result"]["steps"][6 + 5] = _step(True, 30.0)
    invoker = _Invoker([dropped, _run_result((2,), "run-2")])

    result = _run(invoker, _arguments())

    assert len(invoker.run_calls()) == 1
    assert result["status"] == "halted" and result["failure_code"] == "phase_unverified"
    assert result["halted_phase"] == 2 and result["side_effect_state"] == "committed"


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
