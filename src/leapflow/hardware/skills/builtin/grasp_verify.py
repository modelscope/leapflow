# Copyright (c) Alibaba, Inc. and its affiliates.
"""Read-only wrist verification and governed installation of physical evidence."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from typing import Any, Mapping

from leapflow.hardware.skills.ports import SkillContext
from leapflow.hardware.skills.protocol import (
    CONSENT_EACH_RUN,
    EFFECT_ACTUATE,
    EFFECT_READ,
    FAILURE_GUARD_FAILED,
    FAILURE_PLAN_STALE,
    FAILURE_SKILL_UNAVAILABLE,
    SIDE_EFFECT_NONE,
    SkillError,
    SkillOutcome,
    SkillPlan,
    SkillSpec,
)

_REQUIRES = (
    "role:arm",
    "role:camera.wrist",
    "calib:camera.wrist",
    "role:gripper",
    "calib:tcp",
    "calib:workspace",
)
_QUALIFIED_REPORT = {
    "type": "boolean",
    "default": False,
    "description": "Require qualified measurements instead of an unverified advisory report.",
}


class GraspVerify:
    # Literal producer-owned meanings; neither arbitrary task predicates nor
    # model-selected object identities can borrow this measurement authority.
    conditions = ("Gripper is empty", "Object is held with qualified lift evidence")
    spec = SkillSpec(
        skill_id="grasp.verify",
        version="1.1.0",
        card="Read stationary wrist RGB-D, qualified pad geometry, jaw stroke and force evidence. "
        "Stages pre_grasp, hold and empty never command motion. A standalone hold cannot "
        "prove a lift without a continuous on-support baseline in the same run. Missing or stale "
        "qualification returns unverified metadata by default; require_qualified refuses it.",
        effect=EFFECT_READ,
        motion_allowed=False,
        requires=(),
        args_schema={
            "type": "object",
            "x-native-conditions": list(conditions),
            "properties": {
                "stage": {"type": "string", "enum": ["pre_grasp", "hold", "empty"]},
                "samples": {"type": "integer", "minimum": 3, "maximum": 10, "default": 3},
                "grasp": {"type": "object", "additionalProperties": True},
                "require_qualified": _QUALIFIED_REPORT,
            },
            "required": ["stage"],
        },
    )

    async def plan(self, ctx: SkillContext, args: Mapping[str, Any]) -> SkillOutcome:
        result = await ctx.grasp_verification.verify(
            args["stage"],
            samples=args.get("samples", 3),
            grasp=args.get("grasp"),
            require_qualified=args.get("require_qualified", False),
        )
        if result.get("metadata_only"):
            return SkillOutcome.succeeded(
                result, side_effect_state=SIDE_EFFECT_NONE,
                message="Grasp verification unavailable; advisory metadata only, no measured outcome",
            )
        if not result["passed"]:
            outcome = SkillOutcome.failed(
                FAILURE_GUARD_FAILED, "grasp evidence did not pass", result=result
            )
        else:
            outcome = SkillOutcome.succeeded(result, side_effect_state=SIDE_EFFECT_NONE)
        identity = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
        state = result["state"]
        conclusions = (
            ("satisfied", "violated") if state == "empty" else
            ("violated", "satisfied") if state == "held_verified" else
            ("unknown", "unknown")
        )
        measurements = [{
            "condition": condition, "subject": ctx.workcell.role("gripper"),
            "status": conclusion, "evidence_refs": [f"native:{identity}"],
            "observed_at": result["observed_at"], "valid_for_s": result["valid_for_s"],
            "validity_timebase": result["validity_timebase"],
            "reason": "Qualified native grasp state: " + state +
                      "; contact alone establishes neither a lift nor placement",
        } for condition, conclusion in zip(self.conditions, conclusions)]
        return replace(outcome, evidence={"grasp_verify": result, "measured_conditions": measurements})

    async def execute(self, ctx: SkillContext, plan: SkillPlan) -> SkillOutcome:
        return await self.plan(ctx, plan.args)


class InstallGraspEvidence:
    spec = SkillSpec(
        skill_id="calib.grasp_evidence",
        version="1.0.0",
        effect=EFFECT_ACTUATE,
        consent=CONSENT_EACH_RUN,
        motion_allowed=False,
        requires=_REQUIRES,
        provides=("record:grasp.qualification",),
        card="Validate and persist independently measured geometry and stationary N-unit "
        "force qualification bound to current calibrations. No arm or gripper motion. "
        "Supply exactly one of qualification or reuse_from (an exact stored version). "
        "Identical valid evidence is a no-op; changed-version reuse requires historical "
        "content and installation scope equality. Incomplete or mismatched certificates are refused.",
        args_schema={
            "type": "object",
            "properties": {
                "qualification": {"type": "object", "additionalProperties": True},
                "reuse_from": {"type": "number", "minimum": 0},
            },
            "anyOf": [{"required": ["qualification"]}, {"required": ["reuse_from"]}],
        },
    )

    async def plan(self, ctx: SkillContext, args: Mapping[str, Any]) -> SkillPlan:
        try:
            admitted = await ctx.grasp_verification.installation(args)
        except (KeyError, TypeError, ValueError) as error:
            raise SkillError(FAILURE_SKILL_UNAVAILABLE, str(error)) from error
        return SkillPlan(
            self.spec.skill_id,
            args,
            "Install independent grasp measurement qualification; no motion",
            basis=admitted,
        )

    async def execute(self, ctx: SkillContext, plan: SkillPlan) -> SkillOutcome:
        try:
            admitted = await ctx.grasp_verification.installation(plan.args)
        except (KeyError, TypeError, ValueError) as error:
            raise SkillError(
                FAILURE_PLAN_STALE, f"qualification no longer matches the approved plan: {error}"
            ) from error
        if any(admitted[key] != plan.basis.get(key) for key in admitted):
            raise SkillError(FAILURE_PLAN_STALE, "qualified geometry changed before installation")
        if admitted.get("no_op") is not None:
            return SkillOutcome.succeeded(
                {
                    "no_op": True,
                    "recorded_at": admitted["no_op"],
                    "qualification_digest": admitted["qualification_digest"],
                },
                side_effect_state=SIDE_EFFECT_NONE,
                message="Identical valid qualification already installed; no record changed",
            )
        recorded_at = ctx.record_calibration(
            "grasp.qualification",
            parameters=admitted["parameters"],
            notes=f"reused stored qualification {admitted['source']['recorded_at']}"
            if admitted.get("source")
            else "",
        )
        return SkillOutcome.succeeded(
            {"recorded_at": recorded_at, "qualification_digest": admitted["qualification_digest"]}
        )


class GraspEvidence:
    """Stored evidence diagnostics remain usable when fresh verification is blocked."""

    spec = SkillSpec(
        skill_id="grasp.evidence",
        version="1.0.0",
        effect=EFFECT_READ,
        motion_allowed=False,
        card="Inspect stored grasp certificates, force evidence, dependencies and task/profile scope. "
        "stored_versions lists bounded exact reuse identities, not admission or physical success. "
        "No calibration prerequisites, sensor capture, motion or installation. Metadata success "
        "does not establish execution readiness. include_package discloses bounded redacted JSON; "
        "reuse_from on calib.grasp_evidence previews a stored version under ordinary approval.",
        args_schema={
            "type": "object",
            "properties": {
                "include_package": {"type": "boolean", "default": False},
                "max_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 1048576,
                    "default": 65536,
                },
                "history_limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
            },
        },
    )

    async def plan(self, ctx: SkillContext, args: Mapping[str, Any]) -> SkillOutcome:
        try:
            report = await ctx.grasp_verification.evidence(
                include_package=args.get("include_package", False),
                max_bytes=args.get("max_bytes", 65536),
                history_limit=args.get("history_limit", 20),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise SkillError(
                FAILURE_GUARD_FAILED, f"stored evidence inspection refused: {error}"
            ) from error
        return SkillOutcome.succeeded(report, side_effect_state=SIDE_EFFECT_NONE)

    async def execute(self, ctx: SkillContext, plan: SkillPlan) -> SkillOutcome:
        return await self.plan(ctx, plan.args)


class GraspInspect:
    spec = SkillSpec(
        skill_id="grasp.inspect",
        version="1.1.0",
        effect=EFFECT_READ,
        motion_allowed=False,
        card="Report stored grasp evidence and, when qualified, fresh wrist depth measurements. "
        "Missing or stale qualification/calibration returns unverified metadata by default; "
        "require_qualified refuses it. No motion or certificate installation.",
        args_schema={"type": "object", "properties": {"require_qualified": _QUALIFIED_REPORT}},
    )

    async def plan(self, ctx: SkillContext, args: Mapping[str, Any]) -> SkillOutcome:
        try:
            result = await ctx.grasp_verification.inspect(
                require_qualified=args.get("require_qualified", False)
            )
        except (KeyError, TypeError, ValueError) as error:
            raise SkillError(FAILURE_GUARD_FAILED, f"grasp inspection refused: {error}") from error
        return SkillOutcome.succeeded(result, side_effect_state=SIDE_EFFECT_NONE)

    async def execute(self, ctx: SkillContext, plan: SkillPlan) -> SkillOutcome:
        return await self.plan(ctx, plan.args)


def skills() -> tuple[GraspVerify, InstallGraspEvidence, GraspInspect, GraspEvidence]:
    return GraspVerify(), InstallGraspEvidence(), GraspInspect(), GraspEvidence()
