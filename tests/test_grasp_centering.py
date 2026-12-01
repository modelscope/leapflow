# Copyright (c) Alibaba, Inc. and its affiliates.
"""Eye-in-hand centring before a close: the reading, the runner's response loop, plan gating.

The measurement is read off a synthetic frame laid out like the wrist camera sees a
pick: black jaw bodies ending at one row, a dark object between them against a grey
table, depth behind the object and not behind the jaws. The runner's loop is driven
with scripted readings, so what it sizes its shifts by is tested on its own.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from leapflow.hardware.rgbd import CameraIntrinsics, RgbdFrame
from leapflow.hardware.skills.builtin import sequence
from leapflow.hardware.skills.grasp_centering import (
    STATUS_CLAMPED,
    STATUS_JAWS_NOT_FOUND,
    STATUS_MEASURED,
    STATUS_NO_SILHOUETTE,
    Centering,
    measure_centering,
    shift_limit,
)
from leapflow.hardware.skills.geometry import Pose, Transform
from leapflow.hardware.skills.protocol import (
    FAILURE_CALIBRATION_STALE,
    ArmState,
    GraspCandidate,
    LocatedObject,
    SkillError,
    SkillPlan,
)

# The synthetic camera: a pinhole whose TCP sits 94 mm in front of it, where the jaws'
# faces project 121 px either side of the TCP for a 69 mm opening.
INTRINSICS = CameraIntrinsics(width=640, height=480, fx=330.0, fy=330.0, ppx=320.0, ppy=240.0)
OPEN_MM = 69.1
TCP = Pose(9.68, 52.70, 94.0, 180.0, 0.0, 0.0)  # projects at (354, 425); jaws along base x
TIPS_ROW = 347  # the jaw bodies end here; the object lies in the rows above
LEFT_FACE, RIGHT_FACE = 223, 466  # inner ends of the jaw runs (150..222, 467..540)
OBJECT_MM = 188.0  # how far the object is from the camera, twice the TCP's range


def _frame(object_columns: tuple[int, int] | None = (300, 380)) -> RgbdFrame:
    """Grey table, black jaws below the tips, a dark object between them above the tips."""
    image = np.full((480, 640, 3), 128, dtype=np.uint8)
    image[TIPS_ROW:, 150:223] = 20
    image[TIPS_ROW:, 467:541] = 20
    depth = np.zeros((480, 640), dtype=np.uint16)
    if object_columns is not None:
        low, high = object_columns
        image[250:TIPS_ROW, low:high + 1] = 56  # darker than the table, lighter than the jaws
        depth[250:TIPS_ROW, low:high + 1] = int(OBJECT_MM)  # units are millimetres here
    return RgbdFrame(device_id="wrist", width=640, height=480, color=image.tobytes(),
                     depth=depth.tobytes(), depth_scale_m=0.001, intrinsics=INTRINSICS,
                     observed_at=0.0, monotonic_at=0.0)


def _beside_frame() -> RgbdFrame:
    """The same scene with depth only on the table beside the object (a dark top)."""
    image = np.full((480, 640, 3), 128, dtype=np.uint8)
    image[TIPS_ROW:, 150:223] = 20
    image[TIPS_ROW:, 467:541] = 20
    image[250:TIPS_ROW, 300:381] = 56
    depth = np.zeros((480, 640), dtype=np.uint16)
    depth[250:TIPS_ROW, 288:300] = int(OBJECT_MM)
    depth[250:TIPS_ROW, 381:393] = int(OBJECT_MM)
    return RgbdFrame(device_id="wrist", width=640, height=480, color=image.tobytes(),
                     depth=depth.tobytes(), depth_scale_m=0.001, intrinsics=INTRINSICS,
                     observed_at=0.0, monotonic_at=0.0)


def _measure(frame: RgbdFrame, expected: float = 48.0, **kwargs: Any) -> Centering:
    return measure_centering(frame, Transform(), TCP, open_mm=OPEN_MM, expected_width_mm=expected, **kwargs)


# ── The reading ───────────────────────────────────────────────────────────────


def test_the_object_is_measured_against_the_jaws_midpoint_at_its_own_depth() -> None:
    reading = _measure(_frame())
    assert reading.status == STATUS_MEASURED, reading.detail
    assert reading.tips_row == TIPS_ROW and reading.rows == 15
    # The object sits 4.5 px left of the midpoint: 20 px from the principal point at
    # its scale against 24.5 px at the jaws' -- the depth halves the object's scale.
    assert reading.offset_px == pytest.approx(-4.5, abs=0.6)
    assert reading.depth_mm == pytest.approx(OBJECT_MM)
    assert reading.scale_px_per_mm == pytest.approx((RIGHT_FACE - LEFT_FACE) / OPEN_MM * 94.0 / OBJECT_MM, rel=0.02)
    assert reading.raw_mm == pytest.approx(4.4, abs=0.3)
    assert reading.offset_mm == pytest.approx(reading.raw_mm, abs=0.01)
    assert reading.width_mm == pytest.approx(45.5, abs=1.0)
    assert reading.tcp_offset_mm == pytest.approx((354 - 344.5) / ((RIGHT_FACE - LEFT_FACE) / OPEN_MM), abs=0.3)


def test_an_object_past_the_jaws_clearance_shifts_only_as_far_as_there_is_room() -> None:
    reading = _measure(_frame((320, 400)))  # 20 px to the right: ~15 mm at the object's depth
    assert reading.status == STATUS_CLAMPED, reading.detail
    assert reading.raw_mm > reading.offset_mm > 0
    assert reading.offset_mm == pytest.approx(shift_limit(OPEN_MM, reading.width_mm, 12.0), abs=0.01)


def test_a_wrong_width_or_a_missing_silhouette_corrects_nothing() -> None:
    assert _measure(_frame(), expected=120.0).status == "width_mismatch"  # the range is 0.5-1.6x
    assert _measure(_frame(), expected=12.0).status == "width_mismatch"
    empty = _measure(_frame(None))
    assert empty.status == STATUS_NO_SILHOUETTE and not empty.measured and empty.offset_mm == 0.0
    bare = _frame()
    bare = replace(bare, color=np.full((480, 640, 3), 128, dtype=np.uint8).tobytes())
    assert _measure(bare).status == STATUS_JAWS_NOT_FOUND


def test_the_shift_limit_keeps_both_jaws_clear_of_the_object() -> None:
    assert shift_limit(OPEN_MM, 45.5, 12.0) == pytest.approx(10.3, abs=0.01)  # 34.55 - 22.75 - 1.5
    assert shift_limit(OPEN_MM, 70.0, 12.0) < 0  # no room: nothing may move
    assert shift_limit(OPEN_MM, None, 12.0) == 0.0


def test_a_shadow_bridging_a_jaw_base_is_not_followed_off_the_face() -> None:
    # Shadows across the right jaw's base, reading its inner end further in each
    # row for four rows, then the face where it was: the walk must take the face
    # up again, not end at the bridge as if the jaw had.
    image = np.full((480, 640, 3), 128, dtype=np.uint8)
    image[TIPS_ROW:, 150:223] = 20
    image[TIPS_ROW:, 467:541] = 20
    image[250:TIPS_ROW, 300:381] = 56
    for v, inner in zip(range(421, 417, -1), (461, 456, 451, 446)):
        image[v, inner:541] = 20
    frame = RgbdFrame(device_id="wrist", width=640, height=480, color=image.tobytes(),
                      depth=bytes(480 * 640 * 2), depth_scale_m=0.001, intrinsics=INTRINSICS,
                      observed_at=0.0, monotonic_at=0.0)
    reading = _measure(frame, expected=40.0)  # any width: the depth is unread, so the width is at the jaws' scale
    assert reading.measured, reading.detail
    assert reading.tips_row == TIPS_ROW and reading.rows == 15
    assert reading.offset_px == pytest.approx(-4.5, abs=0.6)


def test_the_object_s_range_is_read_off_the_table_beside_it_and_must_lie_beyond_the_tips() -> None:
    # Depth only on the table beside the object -- a dark top returning nothing --
    # scales the object just as the object's own depth would.
    image = np.full((480, 640, 3), 128, dtype=np.uint8)
    image[TIPS_ROW:, 150:223] = 20
    image[TIPS_ROW:, 467:541] = 20
    image[250:TIPS_ROW, 300:381] = 56
    depth = np.zeros((480, 640), dtype=np.uint16)
    depth[250:TIPS_ROW, 288:300] = int(OBJECT_MM)
    depth[250:TIPS_ROW, 381:393] = int(OBJECT_MM)
    frame = RgbdFrame(device_id="wrist", width=640, height=480, color=image.tobytes(),
                      depth=depth.tobytes(), depth_scale_m=0.001, intrinsics=INTRINSICS,
                      observed_at=0.0, monotonic_at=0.0)
    reading = _measure(frame)
    assert reading.status == STATUS_MEASURED, reading.detail
    assert reading.depth_mm == pytest.approx(OBJECT_MM) and reading.width_mm == pytest.approx(45.5, abs=1.0)
    # A range no farther than the tips is not the object's: without the height its
    # base sits at, the jaws' scale is taken and the width says so.
    near = replace(frame, depth=np.where(depth > 0, 94, depth).astype(np.uint16).tobytes())
    refused = _measure(near)
    assert refused.status == "width_mismatch" and "depth unread" in refused.detail
    # With it, the mount's own geometry sizes the object.
    grounded = measure_centering(near, Transform(), TCP, open_mm=OPEN_MM, expected_width_mm=48.0, object_z_mm=188.0)
    assert grounded.status == STATUS_MEASURED, grounded.detail
    assert grounded.depth_mm == pytest.approx(188.0) and grounded.width_mm == pytest.approx(45.5, abs=1.0)
    assert "by the object's height" in grounded.detail


def test_the_object_s_scale_is_the_focal_length_over_its_top_and_a_response_must_agree() -> None:
    # The table beside the object is its base; the silhouette is its top, a height
    # nearer. With the height, the scale is the focal length over the top.
    tall = _measure(_beside_frame(), object_height_mm=20.0)
    assert tall.status == STATUS_MEASURED, tall.detail
    assert tall.depth_mm == pytest.approx(OBJECT_MM)
    assert tall.scale_px_per_mm == pytest.approx(330.0 / (OBJECT_MM - 20.0), rel=0.01)
    assert tall.width_mm == pytest.approx(80.0 / (330.0 / 168.0), abs=1.0)
    assert "over its top at 168 mm" in tall.detail
    # A response within 30% of the depth's scale is taken for it; one further out
    # is the image's jitter and is left alone, said in the record.
    close = _measure(_frame(), scale_px_per_mm=1.9)
    assert close.scale_px_per_mm == pytest.approx(1.9) and "by the response to the shift" in close.detail
    wild = _measure(_frame(), scale_px_per_mm=3.0)
    assert wild.measured and "disagreed, not used" in wild.detail
    assert wild.scale_px_per_mm == pytest.approx(330.0 / OBJECT_MM, rel=0.01)


# ── The runner's loop ─────────────────────────────────────────────────────────


class _Motion:
    """Records every move; the arm lands exactly where it is told."""

    def __init__(self, tcp: Pose) -> None:
        self.tcp = tcp
        self.targets: list[Pose] = []

    async def move_tcp(self, target: Pose, **_: Any) -> Any:
        self.targets.append(target)
        self.tcp = target
        return SimpleNamespace(state=ArmState(flange=target, tcp=target, joints={}, gripper_mm=OPEN_MM))

    async def state(self) -> ArmState:
        return ArmState(flange=self.tcp, tcp=self.tcp, joints={}, gripper_mm=OPEN_MM)


def _run(readings: list[Centering], monkeypatch: pytest.MonkeyPatch,
        calls: list[dict[str, Any]] | None = None) -> tuple[sequence._Run, _Motion]:
    motion = _Motion(TCP)
    captures: list[Any] = []
    scene = SimpleNamespace(held=None, captured=captures, release=lambda where=None: None)
    scene.hold = scene.captured.append

    async def capture(role: str) -> Any:
        return SimpleNamespace(frame=SimpleNamespace(sequence=len(captures) + 1), camera_to_base=Transform(), camera=role)

    scene.capture = capture  # type: ignore[method-assign]
    ctx = SimpleNamespace(
        motion=motion, scene=scene,
        workcell=SimpleNamespace(freshness={"hold_tolerance_mm": 1.0},
                                 gripper_spec={"min_hold_width_mm": 3.0, "max_width_mm": 70.0}),
    )
    served = iter(readings)

    def measure(*_: Any, **kwargs: Any) -> Centering:
        if calls is not None:
            calls.append(kwargs)
        return next(served)

    monkeypatch.setattr(sequence, "measure_centering", measure)
    plan = SkillPlan(skill_id="motion.sequence", args={}, summary="", targets=(), limits={},
                     basis={"grasps": {"g1": GraspCandidate(TCP, 48.0, OPEN_MM, 80.0, 0.9, "top_down",
                                                           grasp_id="g1", object_id="o1").to_dict()}})
    obj = LocatedObject(object_id="o1", label="box", score=0.9, center=(9.68, 52.7, 30.0), length=100.0,
                        width=48.0, height=22.0, yaw_deg=0.0, observed_at=0.0)
    run = sequence._Run(ctx, plan, {"o1": obj}, ArmState(flange=TCP, tcp=TCP, joints={}, gripper_mm=OPEN_MM))  # type: ignore[arg-type]
    return run, motion


def _lost() -> Centering:
    return Centering(0.0, 9.0, 18.0, 46.0, None, None, None, None, TIPS_ROW, 0, STATUS_NO_SILHOUETTE, "lost")


def _reading(offset_px: float, raw_mm: float, status: str = STATUS_MEASURED) -> Centering:
    return Centering(raw_mm if status == STATUS_MEASURED else 0.0, raw_mm, offset_px, 46.0, 2.0, 188.0, 1.4,
                     None, TIPS_ROW, 15, status, "synthetic")


async def test_later_readings_are_measured_at_the_response_the_first_shift_produced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The first reading's own scale is whatever the depth said; the object's image moved
    # 14 px for the first 8 mm, and that scale -- not the depth's -- measures the rest.
    calls: list[dict[str, Any]] = []
    run, motion = _run([_reading(20.0, 8.0), _reading(6.0, 2.8), _reading(0.5, 0.2)], monkeypatch, calls)
    record = await run._center({"center": "camera.wrist", "object": "o1"})
    assert record["status"] == "centered" and record["camera"] == "camera.wrist"
    assert record["shifts"] == [8.0, 2.8]  # the raw offsets, clamped by the jaws' clearance
    # The answer keeps the first reading as its baseline: 19.5 px over 10.8 mm.
    assert record["response_px_per_mm"] == pytest.approx((20.0 - 0.5) / (8.0 + 2.8), abs=0.001)
    # Each answer scales the reading after it.
    assert [c["scale_px_per_mm"] for c in calls] == [None, None, pytest.approx(1.75)]
    assert len(record["readings"]) == 3 and len(motion.targets) == 2
    # The shift rides the hover's jaws: tool X, straight, from where the step arrived.
    assert [t.y for t in motion.targets] == [TCP.y, TCP.y] and [t.rz for t in motion.targets] == [TCP.rz] * 2
    assert run._shift == pytest.approx((sum(record["shifts"]), 0.0, 0.0), abs=0.01)
    assert run._target == motion.targets[-1]


async def test_the_last_reading_after_the_last_shift_is_taken_and_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    # Never within the deadband: three shifts, then one more reading whose offset is
    # the record's -- not a shift's target nobody looked at.
    run, motion = _run([_reading(20.0, 5.0)] * 4, monkeypatch)
    record = await run._center({"center": "camera.wrist", "object": "o1"})
    assert record["status"] == "unconverged" and record["detail"] == "synthetic"
    assert record["shifts"] == [5.0, 5.0, 5.0] and len(record["readings"]) == 4 and len(motion.targets) == 3


async def test_a_reading_within_the_deadband_moves_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    run, motion = _run([_reading(0.5, 0.3)], monkeypatch, calls)
    record = await run._center({"center": "camera.wrist", "object": "o1"})
    assert record["status"] == "centered" and motion.targets == [] and run._shift == (0.0, 0.0, 0.0)
    # The reading knows the object's width and the height its base sits at.
    assert calls[0]["expected_width_mm"] == 48.0 and calls[0]["object_z_mm"] == 30.0 - 11.0
    assert calls[0]["open_mm"] == OPEN_MM


@pytest.mark.parametrize("status", [STATUS_JAWS_NOT_FOUND, STATUS_NO_SILHOUETTE, "width_mismatch", "off_camera"])
async def test_an_ungrounded_reading_moves_nothing_and_says_what_it_saw(
    monkeypatch: pytest.MonkeyPatch, status: str,
) -> None:
    reading = Centering(0.0, 9.0, 18.0, 46.0, None, None, None, None, TIPS_ROW, 0, status, "nothing to go on")
    run, motion = _run([reading], monkeypatch)
    record = await run._center({"center": "camera.wrist", "object": "o1"})
    assert record["status"] == status and record["detail"] == "nothing to go on"
    assert motion.targets == [] and run._shift == (0.0, 0.0, 0.0) and run._target == TCP


async def test_an_answer_of_the_wrong_sign_is_no_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    # The object's image moved the wrong way for the shift: the estimate is kept, not
    # a negative response that would send the next shift the wrong way.
    run, motion = _run([_reading(20.0, 8.0), _reading(21.0, 6.0), _lost()], monkeypatch)
    record = await run._center({"center": "camera.wrist", "object": "o1"})
    assert "response_px_per_mm" not in record and record["status"] == STATUS_NO_SILHOUETTE
    assert record["shifts"] == [8.0, 6.0]


async def test_a_shift_without_room_or_an_unreadable_jaw_width_ends_the_centring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tight = Centering(0.05, 9.0, 18.0, 66.0, 2.0, 188.0, 1.4, None, TIPS_ROW, 15, STATUS_CLAMPED, "no room")
    run, motion = _run([tight], monkeypatch)
    record = await run._center({"center": "camera.wrist", "object": "o1"})
    # 0.05 mm of clearance is not a shift the image could ever answer.
    assert record["status"] == "no_room" and motion.targets == []
    run.jaw = None
    unread = await run._center({"center": "camera.wrist", "object": "o1"})
    assert unread["status"] == "unread_jaws" and motion.targets == []


async def test_a_centring_cut_short_by_a_failed_capture_keeps_what_it_read_and_moved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The step never completes, so its entry is never logged: the record the run
    # reports is the one the centring was keeping as it went (f13brun2, 2026-12-01).
    run, _ = _run([_reading(20.0, 8.0)], monkeypatch)
    captures = 0

    async def capture(role: str) -> Any:
        nonlocal captures
        captures += 1
        if captures > 1:
            raise SkillError(FAILURE_CALIBRATION_STALE, "the wrist moved during camera capture")
        return SimpleNamespace(frame=SimpleNamespace(sequence=captures), camera_to_base=Transform(), camera=role)

    run._ctx.scene.capture = capture  # type: ignore[method-assign]
    with pytest.raises(SkillError) as error:
        await run._center({"center": "camera.wrist", "object": "o1"})
    assert error.value.failure_code == FAILURE_CALIBRATION_STALE
    kept = run._centring
    assert kept is not None and len(kept["readings"]) == 1 and kept["shifts"] == [8.0]
    assert kept["readings"][0]["frame"] == 1  # the frame it was read from, for the record


async def test_the_hold_records_where_the_jaws_closed_not_where_the_object_was_measured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, motion = _run([], monkeypatch)
    run._shift = (5.0, 0.0, 0.0)
    at = TCP.translated(5.0)
    motion.tcp = at
    run.state = ArmState(flange=at, tcp=at, joints={}, gripper_mm=OPEN_MM)

    async def gripper(width: float, **_: Any) -> Any:
        return SimpleNamespace(width_mm=47.0, target_mm=0.0, blocked=True)

    run._ctx.motion.gripper = gripper  # type: ignore[attr-defined]
    await run._gripper({"width_mm": 0.0, "object": "o1", "grasp": "g1"})
    held = run._ctx.scene.captured[0]  # type: ignore[attr-defined]
    assert held.obj.center[:2] == pytest.approx((at.x, at.y)) and held.obj.center[2] == 30.0
    assert held.grasp.grasp == at and held.width_mm == 47.0


async def test_a_carrying_step_rides_the_shift_and_others_do_not(monkeypatch: pytest.MonkeyPatch) -> None:
    run, _ = _run([], monkeypatch)
    run._shift = (5.0, -2.0, 0.0)
    target = Pose(300.0, 20.0, 40.0, 180.0, 0.0, 0.0)
    assert run._shifted({"carry": True}, target) == target.translated(5.0, -2.0)
    assert run._shifted({}, target) == target
