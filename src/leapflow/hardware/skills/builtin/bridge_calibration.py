# Copyright (c) Alibaba, Inc. and its affiliates.
"""Discoverable stationary-board bridge; physical actions stay outside this skill."""
from __future__ import annotations

import math
from typing import Any, Mapping

from leapflow.hardware.skills.ports import BridgeCalibrationPort, FrameView, SkillContext, WorkcellView
from leapflow.hardware.skills.protocol import (
    CONSENT_EACH_RUN, EFFECT_ACTUATE, FAILURE_SKILL_UNAVAILABLE, REQUIRE_CANDIDATE,
    SkillError, SkillOutcome, SkillPlan, SkillSpec,
)


class BridgeCalibration:
    spec = SkillSpec(
        skill_id="calib.bridge", version="1.0.0",
        card="Acquire both declared cameras against a stationary ChArUco sheet with qualified raw-feedback bracketing. "
             "Persist private indexed evidence, fit a conditional base-to-fixed-camera shadow transform using an exact "
             "validated wrist dependency, and evaluate preallocated source-disjoint withheld windows. "
             "Each leased run requires consent. No motion, enable/reset, frame export, activation or absolute accuracy certificate.",
        args_schema={"type": "object", "required": ["fixed_region", "wrist_region"], "properties": {
            name: {"type": "array", "minItems": 4, "maxItems": 4, "description":
                         f"Lossless [x, y, width, height] pixel ROI of the {name.split('_')[0]} camera that must contain the whole sheet",
                   "items": {"type": "integer", "minimum": 0, "maximum": 16384}}
            for name in ("fixed_region", "wrist_region")}},
        effect=EFFECT_ACTUATE, leased=True, motion_allowed=False,
        consent=CONSENT_EACH_RUN, requires=("role:arm",),
    )

    def provides_in(self, workcell: WorkcellView, frames: FrameView) -> tuple[str, ...]:
        """A candidate of the declared fixed camera, once a bridge is declared at all."""
        declared = getattr(workcell, "calibration_bridge", None)
        fixed = declared.get("fixed_role") if isinstance(declared, Mapping) else None
        return (f"{REQUIRE_CANDIDATE}{fixed}",) if isinstance(fixed, str) and fixed else ()

    def _port(self, ctx: SkillContext) -> BridgeCalibrationPort:
        port = ctx.bridge
        if not isinstance(port, BridgeCalibrationPort):
            raise SkillError(FAILURE_SKILL_UNAVAILABLE, "owner has no paired bridge calibration port")
        return port

    async def plan(self, ctx: SkillContext, args: Mapping[str, Any]) -> SkillPlan:
        basis = await self._port(ctx).basis(args)
        return SkillPlan(skill_id=self.spec.skill_id, args=args,
                         summary="Stationary paired bridge acquisition and withheld shadow evaluation; no motion or activation",
                         basis={"bridge": dict(basis)}, limits={"max_duration_s": 120.0})

    async def execute(self, ctx: SkillContext, plan: SkillPlan) -> SkillOutcome:
        report = await self._port(ctx).execute(plan)
        return SkillOutcome.succeeded(report, message=_message(report))


def _message(report: Mapping[str, Any]) -> str:
    cap_m, cap_rad = report["budget"]["max_error_m_rad"]
    limits = f"declared {cap_m * 1000:.1f} mm / {math.degrees(cap_rad):.1f} deg"
    verdict = report["verdict"]
    if verdict == "numerical_pass":
        bound_m, bound_rad = report["achieved_bound_m_rad"]
        return (f"Bridge candidate passed its scoped evaluation: held-out bound {bound_m * 1000:.1f} mm / "
                f"{math.degrees(bound_rad):.2f} deg within the {limits}; shadow only, "
                f"calib.promote it and then calib.attest it against the verified wrist camera")
    excluded = report["excluded_observations"]
    reasons = sorted({reason for entry in excluded for reason in entry["reasons"]})
    if verdict == "insufficient_evidence":
        return (f"Bridge produced no candidate: {len(excluded)} of {len(report['captures'])} pairs excluded "
                f"({', '.join(reasons) or 'too few usable pairs'}); see detections per capture")
    margins = report["quality_margins_m_rad"]
    worst = (f"{min(row[0] for row in margins) * 1000:+.1f} mm / "
             f"{math.degrees(min(row[1] for row in margins)):+.2f} deg")
    return (f"Bridge candidate retained but rejected: worst held-out margin {worst} against the {limits}"
            + (f"; {len(excluded)} pairs excluded ({', '.join(reasons)})" if excluded else "")
            + "; shadow only, nothing was promoted")


def skills() -> tuple[BridgeCalibration, ...]:
    return (BridgeCalibration(),)
