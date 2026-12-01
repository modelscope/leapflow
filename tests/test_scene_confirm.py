"""``scene.confirm``: a measured goal check, never a remembered one.

The arm, camera and locator are simulated; the runtime, scene memory and the
skill are the production ones. The skill measures a remembered object again on a
fresh frame and answers with a verdict in the host's ``VerdictStatus``
vocabulary: ``success`` inside the tolerance, ``failure`` when the object is
measured elsewhere or absent, ``inconclusive`` when the view cannot decide.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from leapflow.hardware.skills.builtin.scene import _shift
from leapflow.hardware.skills.geometry import angle_delta_deg
from leapflow.hardware.skills.protocol import (
    FAILURE_TARGET_NOT_FOUND,
    SIDE_EFFECT_NONE,
    STATUS_SUCCEEDED,
    LocatedObject,
    SkillOutcome,
)
from leapflow.hardware.skills.runtime import SkillRuntime
from leapflow.hardware.skills.tuning import DEFAULT_FRESHNESS
from tests._harness.skill_stubs import PERCEPTION_WORKCELL_YAML, WORKCELL_ID, SimBox
from tests.test_scene_sequence import CUP, _camera, _cell, _read, _sim


async def _locate(runtime: SkillRuntime) -> None:
    located = await _read(runtime, "perceive.locate", {"queries": ["cup"]})
    assert [obj["object_id"] for obj in located.result["objects"]] == ["o1"]


async def _confirm(runtime: SkillRuntime, **args: object) -> SkillOutcome:
    return await _read(runtime, "scene.confirm", args)


# ── Verdict mapping ──────────────────────────────────────────────────────────


async def test_an_object_measured_where_it_was_remembered_confirms_the_goal(
    tmp_path: Path,
) -> None:
    runtime = _cell(tmp_path, CUP)
    await _locate(runtime)
    outcome = await _confirm(runtime, object="o1")
    assert outcome.status == STATUS_SUCCEEDED
    assert outcome.result["status"] == "success"
    assert outcome.result["presence"] is True
    # The locator's footprint and the remeasure's differ by about 2 mm per axis.
    assert outcome.result["planar_mm"] == pytest.approx(0.0, abs=4.0)
    assert outcome.result["planar_mm"] < outcome.result["tolerance_mm"]["planar_mm"]
    assert outcome.result["height_mm"] == pytest.approx(0.0, abs=1.5)
    assert outcome.result["expected"][:2] == pytest.approx([300.0, 20.0], abs=1.0)
    assert outcome.result["object"]["object_id"] == "o1"
    assert 0.0 < outcome.result["confidence"] <= 1.0
    assert _sim(runtime).batches == []  # a goal check never moves


async def test_the_tolerance_is_the_workcell_freshness_declaration_unless_given(
    tmp_path: Path,
) -> None:
    runtime = _cell(tmp_path, CUP)
    await _locate(runtime)
    outcome = await _confirm(runtime, object="o1")
    assert outcome.result["tolerance_mm"] == pytest.approx(
        {"planar_mm": DEFAULT_FRESHNESS["drift_planar_mm"], "height_mm": DEFAULT_FRESHNESS["drift_height_mm"]}
    )
    assert "clipped" not in outcome.result["object"]  # still inside its silhouette: nothing continues past it
    given = await _confirm(runtime, object="o1", tolerance_mm=5.0)
    assert given.result["tolerance_mm"] == pytest.approx({"planar_mm": 5.0, "height_mm": 5.0})


async def test_an_object_measured_elsewhere_fails_the_goal_with_its_deviation(
    tmp_path: Path,
) -> None:
    runtime = _cell(tmp_path, CUP)
    await _locate(runtime)
    _camera(runtime).boxes[0] = SimBox("cup", center=(330.0, 20.0), length=60.0, width=30.0, height=50.0)
    outcome = await _confirm(runtime, object="o1")
    assert outcome.ok and outcome.status == STATUS_SUCCEEDED
    assert outcome.result["status"] == "failure"
    assert outcome.result["presence"] is True
    assert outcome.result["planar_mm"] == pytest.approx(30.0, abs=2.0)
    assert outcome.result["shift_mm"][0] == pytest.approx(30.0, abs=2.0)
    assert outcome.result["deviation_mm"] == pytest.approx(30.0, abs=2.0)
    assert outcome.result["object"]["center"][0] == pytest.approx(315.0, abs=2.5)
    # The remeasure looks where the cup was remembered, so it sees only the part
    # that stayed: a centre that moved half way and an extent that shrank.
    lost = outcome.result["footprint_mm"]["remembered"][0] - outcome.result["footprint_mm"]["measured"][0]
    assert lost == pytest.approx(30.0, abs=2.0)
    assert outcome.result["object"]["clipped"] is True  # its depth stands past the silhouette
    assert "failure" in outcome.message


async def test_a_declared_tolerance_wider_than_the_deviation_confirms_the_goal(
    tmp_path: Path,
) -> None:
    runtime = _cell(tmp_path, CUP)
    await _locate(runtime)
    _camera(runtime).boxes[0] = SimBox("cup", center=(330.0, 20.0), length=60.0, width=30.0, height=50.0)
    outcome = await _confirm(runtime, object="o1", tolerance_mm=50.0)
    assert outcome.result["status"] == "success"
    assert outcome.result["planar_mm"] == pytest.approx(30.0, abs=2.0)


async def test_an_object_that_moved_less_than_its_extent_is_still_read_by_the_move_it_made(
    tmp_path: Path,
) -> None:
    # 12 mm along the short axis: the measured centre moves 6 mm, under the 8 mm
    # tolerance; the extent the cup lost says it moved 12.
    runtime = _cell(tmp_path, CUP)
    await _locate(runtime)
    _camera(runtime).boxes[0] = SimBox("cup", center=(300.0, 32.0), length=60.0, width=30.0, height=50.0)
    outcome = await _confirm(runtime, object="o1")
    assert outcome.result["status"] == "failure"
    assert outcome.result["shift_mm"][1] == pytest.approx(12.0, abs=2.0)
    assert outcome.result["planar_mm"] == pytest.approx(12.0, abs=2.0)


async def test_a_moved_object_is_read_along_its_own_axes_wherever_its_yaw_points(tmp_path: Path) -> None:
    # 12 mm across a cup turned 60 degrees: 6 mm of it along x, the rest along y,
    # and the extent it lost lies across its width, not along the arm's axes.
    runtime = _cell(tmp_path, SimBox("cup", center=(300.0, 20.0), length=60.0, width=30.0, height=50.0,
                                     yaw_deg=60.0))
    await _locate(runtime)
    across = (-math.sin(math.radians(60.0)), math.cos(math.radians(60.0)))
    _camera(runtime).boxes[0] = SimBox("cup", center=(300.0 + 12.0 * across[0], 20.0 + 12.0 * across[1]),
                                       length=60.0, width=30.0, height=50.0, yaw_deg=60.0)
    outcome = await _confirm(runtime, object="o1")
    assert outcome.result["status"] == "failure"
    assert outcome.result["planar_mm"] == pytest.approx(12.0, abs=3.0)
    assert outcome.result["shift_mm"] == pytest.approx([12.0 * across[0], 12.0 * across[1]], abs=3.0)


def _object(
    length: float, width: float, center: tuple[float, float], yaw: float, *, clipped: bool = False,
) -> LocatedObject:
    return LocatedObject("o1", "box", 1.0, (center[0], center[1], 11.0), length, width, 22.0, yaw, 1.0,
                         clipped=clipped)


def test_a_lost_extent_is_read_as_a_move_only_where_the_depth_says_the_object_continues() -> None:
    # run11: the gum box stood still; the fixed camera remembered it 94 x 58.5 and
    # measured 90 x 50 (depth-edge smear on a low dark box). run13: it came back
    # 3.6 mm from where it started and read 7.6 mm shorter and 5.4 mm narrower; a
    # correction on the extents alone called that 9.4 mm and failed a met goal.
    # The extents of a still box read 95.7 to 101.8 mm from frame to frame; only
    # depth standing past the remembered silhouette (clipped) says the part was cut.
    remembered = _object(94.0, 58.5, (418.6, 60.7), -70.0)
    seen = _object(90.0, 50.0, (418.9, 61.6), -70.0)
    assert _shift(remembered, seen, remembered.center) == pytest.approx((0.3, 0.9), abs=1e-9)
    back = _object(95.8, 58.5, (404.9, 117.5), -51.9)
    assert _shift(_object(103.4, 63.9, (403.9, 114.0), -51.9), back, (403.9, 114.0, 17.0)) == pytest.approx((1.0, 3.5), abs=1e-9)
    # With the evidence, the lost extent is the other half of the move.
    cut = _object(90.0, 50.0, (418.9, 61.6), -70.0, clipped=True)
    shift = _shift(remembered, cut, remembered.center)
    across = (-math.sin(math.radians(-70.0)), math.cos(math.radians(-70.0)))
    assert sum(a * b for a, b in zip(shift, across)) == pytest.approx(0.9, abs=0.5), "the width's loss is not read"
    assert math.hypot(*shift) < 8.0, "the goal the box meets must not fail on a move it never made"


def test_a_cut_object_reports_the_move_along_the_axis_it_moved_on() -> None:
    # Half way out of its remembered silhouette along the width: the centre moved
    # 6, the width lost 12, and the move is 12 -- across a box turned -70 degrees.
    remembered = _object(60.0, 30.0, (418.6, 60.7), -70.0)
    yaw = math.radians(-70.0)
    across = (-math.sin(yaw), math.cos(yaw))
    seen = _object(60.0, 18.0, (418.6 + 6.0 * across[0], 60.7 + 6.0 * across[1]), -70.0, clipped=True)
    shift = _shift(remembered, seen, remembered.center)
    assert shift == pytest.approx((12.0 * across[0], 12.0 * across[1]), abs=1e-9)
    # The part left in the silhouette may measure square, its long axis across:
    # the extents are read on the axis they belong to, not by the name they carry.
    turned = _object(18.0, 60.0, seen.center, -70.0 + 90.0, clipped=True)
    assert abs(angle_delta_deg(turned.yaw_deg, remembered.yaw_deg)) > 45.0
    assert _shift(remembered, turned, remembered.center) == pytest.approx(shift, abs=1e-9)


async def test_the_expected_position_comes_from_the_caller_where_given(
    tmp_path: Path,
) -> None:
    runtime = _cell(tmp_path, CUP)
    await _locate(runtime)
    # The goal says the cup belongs 40 mm along x; the table says otherwise: too
    # little of it is where the goal expects, so it is absent from that position.
    outcome = await _confirm(runtime, object="o1", at={"x": 260.0, "y": 20.0})
    assert outcome.result["expected"][:2] == pytest.approx([260.0, 20.0])
    assert outcome.result["status"] == "failure"
    assert outcome.result["presence"] is False
    assert "moved or disappeared" in outcome.result["detail"]


# ── Presence and inconclusive views ──────────────────────────────────────────


async def test_an_object_absent_from_the_expected_position_fails_the_goal(
    tmp_path: Path,
) -> None:
    runtime = _cell(tmp_path, CUP)
    await _locate(runtime)
    _camera(runtime).boxes.clear()
    outcome = await _confirm(runtime, object="o1")
    assert outcome.ok and outcome.result["status"] == "failure"
    assert outcome.result["presence"] is False
    assert outcome.result["deviation_mm"] is None
    assert outcome.result["observation"]["verdict"] in {"insufficient", "partial"}
    assert _sim(runtime).batches == []


async def test_a_view_that_cannot_decide_is_inconclusive(tmp_path: Path) -> None:
    # With the conservative observation policy on, a remeasurement that disagrees
    # with the remembered position by more than the association tolerance is no
    # answer either way: the object is still there, but not where it was measured.
    workcell = {**PERCEPTION_WORKCELL_YAML, "observation": {"enabled": True}}
    runtime = _cell(tmp_path, CUP, workcell=workcell)
    await _locate(runtime)
    _camera(runtime).boxes[0] = SimBox("cup", center=(330.0, 20.0), length=60.0, width=30.0, height=50.0)
    outcome = await _confirm(runtime, object="o1")
    assert outcome.ok and outcome.result["status"] == "inconclusive"
    assert outcome.result["presence"] is None
    assert outcome.result["deviation_mm"] is None
    assert outcome.result["detail"]


# ── Handles and memory ───────────────────────────────────────────────────────


async def test_an_object_that_was_never_measured_is_refused(tmp_path: Path) -> None:
    runtime = _cell(tmp_path, CUP)
    outcome = await runtime.plan(WORKCELL_ID, "scene.confirm", {"object": "o1"})
    assert isinstance(outcome, SkillOutcome) and not outcome.ok
    assert outcome.failure_code == FAILURE_TARGET_NOT_FOUND
    assert outcome.side_effect_state == SIDE_EFFECT_NONE


async def test_the_check_does_not_rewrite_scene_memory(tmp_path: Path) -> None:
    runtime = _cell(tmp_path, CUP)
    await _locate(runtime)
    before = runtime._scenes[WORKCELL_ID]._objects["o1"][0].center  # type: ignore[attr-defined]
    _camera(runtime).boxes[0] = SimBox("cup", center=(330.0, 20.0), length=60.0, width=30.0, height=50.0)
    await _confirm(runtime, object="o1")
    after = runtime._scenes[WORKCELL_ID]._objects["o1"][0].center  # type: ignore[attr-defined]
    assert after == before


async def test_the_result_is_a_verdict_with_its_measurement(tmp_path: Path) -> None:
    runtime = _cell(tmp_path, CUP)
    await _locate(runtime)
    outcome = await _confirm(runtime, object="o1")
    assert set(outcome.result) >= {
        "object_id", "expected", "tolerance_mm", "status", "confidence", "presence",
        "deviation_mm", "planar_mm", "height_mm", "shift_mm", "footprint_mm", "object", "observation",
    }
    assert outcome.side_effect_state == SIDE_EFFECT_NONE
