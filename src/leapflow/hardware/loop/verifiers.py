# Copyright (c) Alibaba, Inc. and its affiliates.
"""Measuring a goal after an act: the object where the goal says, the gripper empty.

The verdict is Orient's output and the next cycle's input. It is measured, not
read back from the act: ``scene.confirm`` measures the object again on a fresh
frame and ``arm.state`` reads the gripper. A check that could not be made is
``inconclusive``, never a pass; with no object handle the goal is not
measurable at all and the verdict says ``skipped`` (gripper telemetry only).
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

from leapflow.hardware.loop.contract import ChildCall, brief
from leapflow.hardware.verification import OperationVerdict, VerdictStatus

RUN_TOOL = "hw_skill_run"
CONFIRM_SKILL = "scene.confirm"
STATE_SKILL = "arm.state"
_MEASURED = frozenset({VerdictStatus.SUCCESS.value, VerdictStatus.FAILURE.value, VerdictStatus.INCONCLUSIVE.value})

# Whether a gripper width (mm) means "holding nothing".
GripperEmpty = Callable[[float], bool]


async def _read(call: ChildCall, workcell: str, skill: str, args: Mapping[str, Any], call_id: str) -> Mapping[str, Any]:
    """One read skill through the governed run tool."""
    return await call(RUN_TOOL, {"workcell": workcell, "skill": skill, "args": dict(args)}, call_id)


def _inconclusive(detail: str, refused: Mapping[str, Any]) -> tuple[OperationVerdict, dict[str, Any]]:
    return OperationVerdict(VerdictStatus.INCONCLUSIVE.value, 0.0, detail=detail), {"refused": brief(refused)}


async def confirm_goal(
    call: ChildCall, *, workcell: str, goal: Mapping[str, Any], attempt: int = 1,
    gripper_empty: GripperEmpty | None = None, suffix: str = "",
) -> tuple[OperationVerdict, dict[str, Any]]:
    """``(verdict, measurement)`` for *goal*: ``{"object": handle, "at": {...}, "tolerance_mm": ...}``.

    The measurement carries what the node answered (the remeasured object, the
    tolerance applied, the gripper width) so the next turn's Orient starts from
    the measured numbers instead of re-reading the raw result. *suffix* keeps
    the call ids of a second measurement of the same attempt distinct.
    """
    handle = goal.get("object")
    if not handle:
        return OperationVerdict(
            VerdictStatus.SKIPPED.value, 0.0,
            detail="no object handle to measure the goal by; the runs are verified by gripper telemetry only",
        ), {}
    args: dict[str, Any] = {"object": handle}
    if isinstance(goal.get("at"), Mapping) and goal["at"]:
        args["at"] = dict(goal["at"])
    if goal.get("tolerance_mm") is not None:
        args["tolerance_mm"] = goal["tolerance_mm"]
    confirmation = await _read(call, workcell, CONFIRM_SKILL, args, f"confirm-{attempt}{suffix}")
    if confirmation.get("ok") is not True:
        return _inconclusive(
            f"scene.confirm could not measure {handle}: {confirmation.get('error') or confirmation.get('message') or 'refused'}",
            confirmation,
        )
    measured = confirmation.get("result") if isinstance(confirmation.get("result"), Mapping) else {}
    status = str(measured.get("status") or "")
    measurement = {key: measured.get(key) for key in ("status", "confidence", "presence", "deviation_mm", "planar_mm",
                                                        "height_mm", "shift_mm", "expected", "tolerance_mm", "object")
                   if key in measured}
    confidence = float(measured.get("confidence") or 0.0)
    deviation = measured.get("deviation_mm") if isinstance(measured.get("deviation_mm"), (int, float)) else None
    if status not in _MEASURED:
        return _inconclusive(f"scene.confirm answered without a verdict for {handle}", confirmation)
    state = await _read(call, workcell, STATE_SKILL, {}, f"state-{attempt}{suffix}")
    arm = state.get("result") if state.get("ok") is True and isinstance(state.get("result"), Mapping) else {}
    if arm:
        measurement["gripper_mm"] = arm.get("gripper_mm")
        measurement["tcp"] = arm.get("tcp")
    gripper = arm.get("gripper_mm")
    if (status == VerdictStatus.SUCCESS.value and gripper_empty is not None
            and isinstance(gripper, (int, float)) and not gripper_empty(float(gripper))):
        return OperationVerdict(
            VerdictStatus.FAILURE.value, confidence, deviation if isinstance(deviation, float) else None,
            detail=f"{handle} measured at the goal but the gripper still holds it ({float(gripper):g} mm)",
        ), measurement
    where = "" if deviation is None else f" ({float(deviation):.1f} mm from the goal)"
    return OperationVerdict(status, confidence, deviation, detail=f"{handle} {status}{where}"), measurement


__all__ = ["CONFIRM_SKILL", "GripperEmpty", "STATE_SKILL", "confirm_goal"]
