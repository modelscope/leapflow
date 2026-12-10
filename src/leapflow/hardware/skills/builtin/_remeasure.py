# Copyright (c) Alibaba, Inc. and its affiliates.
"""Explicit passive source selection through the existing owner-local scene port."""
from __future__ import annotations

from typing import Any, Mapping

from leapflow.hardware.skills.ports import SkillContext
from leapflow.hardware.skills.protocol import (
    EFFECT_READ, REQUIRE_CALIBRATION, REQUIRE_ROLE, SIDE_EFFECT_NONE,
    SkillOutcome, SkillPlan, SkillSpec,
)


class Remeasure:
    """Named-source geometry, without grounding, motion, or silent fallback."""

    spec = SkillSpec(
        skill_id="perceive.remeasure", version="1.0.0", effect=EFFECT_READ,
        requires=(f"{REQUIRE_ROLE}{{camera}}", f"{REQUIRE_CALIBRATION}{{camera}}",
                  f"{REQUIRE_CALIBRATION}workspace"),
        card="Remeasure one live object with the named camera, without motion or label grounding. "
             "Choose the source from observation evidence or explicit user direction; camera "
             "names are not precision guarantees. Retains identity, replaces geometry and invalidates "
             "old grasp handles. Reports raw accuracy; no fallback to another camera.",
        args_schema={"type": "object", "properties": {
            "object": {"type": "string", "minLength": 1, "maxLength": 16},
            "camera": {"type": "string", "pattern": "^camera(\\.[a-z0-9_]+)*$"},
        }, "required": ["object", "camera"]},
    )

    async def plan(self, ctx: SkillContext, args: Mapping[str, Any]) -> SkillPlan:
        ctx.scene.object(args["object"])
        return SkillPlan(self.spec.skill_id, args, f"Remeasure {args['object']} with {args['camera']}")

    async def execute(self, ctx: SkillContext, plan: SkillPlan) -> SkillOutcome:
        obj = ctx.scene.object(plan.args["object"])
        fresh = await ctx.scene.relocate(obj, camera=plan.args["camera"])
        return SkillOutcome.succeeded(
            {"object": fresh.to_dict(), "observation": dict(ctx.scene.observation(fresh)),
             "grasp_handles_invalidated": True, "next": "grasp.propose with the updated object id"},
            side_effect_state=SIDE_EFFECT_NONE, message=f"Remeasured {fresh.object_id} with {fresh.camera}")
