# Copyright (c) Alibaba, Inc. and its affiliates.
"""The runtime's catalog view: frame snapshots, readiness listings, and refusals.

``SkillRuntime`` delegates here everything that turns one calibration snapshot
into what a host reads: each skill marked available or why not (with the
shortest no-guess way to ready it), every frame's typed diagnosis, and the
refusal a plan carries when its requirements do not hold. Keeping it apart
lets the runtime stay the single owner of run and dispatch ordering.
"""

from __future__ import annotations

import itertools
import logging
import math
from typing import Any, Iterable, Mapping, Sequence

from leapflow.hardware.skills.frames import (
    FrameGraph,
    MAX_PREREQUISITE_BINDINGS,
    PREREQUISITE_BINDING_REVISION,
    admissible_requirement_bindings,
    argument_candidates,
    bind_requirements,
    normalize_requirement_arguments,
    project_requirement_bindings,
    required_records,
    requirement_arguments,
    unmet_requirements,
)
from leapflow.hardware.skills.ports import NodeSkill
from leapflow.hardware.skills.protocol import SkillError, SkillSpec
from leapflow.hardware.skills.readiness import WorkcellReadiness
from leapflow.hardware.skills.workcell import WorkcellSpec

logger = logging.getLogger(__name__)


def snapshot_frames(registry: Any, spec: WorkcellSpec, skills: Iterable[NodeSkill]) -> FrameGraph:
    """One snapshot of *spec*'s frames, the records skills require or provide, and candidates."""
    catalog = tuple(skills)
    store = getattr(registry, "calibration_store", None)
    tokens = [token for skill in catalog for token in (*skill.spec.requires, *skill.spec.provides)]
    records = dict.fromkeys(record for record in required_records(tokens) if "{" not in record)
    for skill in catalog:
        templates = tuple(f"record:{name}" for name in required_records((*skill.spec.requires, *skill.spec.provides)))
        names = requirement_arguments(templates)
        choices = [argument_candidates(skill.spec.args_schema, name, spec) for name in names]
        if not names or math.prod(len(values) for values in choices) > MAX_PREREQUISITE_BINDINGS:
            continue
        for combo in itertools.product(*choices):
            try:
                binding = normalize_requirement_arguments(templates, skill.spec.args_schema, dict(zip(names, combo)))
            except SkillError:
                continue
            records.update(dict.fromkeys(required_records(bind_requirements(templates, binding))))
    return FrameGraph.snapshot(spec, store, tuple(records), candidates=_candidates(registry, spec))


def _candidates(registry: Any, spec: WorkcellSpec) -> Mapping[str, Sequence[Any]]:
    try:
        from leapflow.hardware.calibration.frame_lifecycle import admissible_candidates
    except ImportError as exc:  # the calibration stack is optional on a node
        logger.debug("frame candidates unavailable: %s", exc)
        return {}
    return admissible_candidates(registry, spec)


def cell_listing(
    skills: Mapping[str, NodeSkill],
    offered: Sequence[str],
    spec: WorkcellSpec,
    frames: FrameGraph,
    reach: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """*spec* as a host lists it: its skills' availability and its frames' diagnoses."""
    readiness = WorkcellReadiness([skills[skill_id] for skill_id in offered], spec, frames)
    listed = []
    for skill_id in offered:
        skill_spec = skills[skill_id].spec
        reasons, tuples = admissible_requirement_bindings(
            skill_spec.requires, skill_spec.args_schema, spec, frames, readiness.hint
        )
        entry: dict[str, Any] = {
            **skill_spec.to_dict(), "available": not reasons,
            "reason": "; ".join(reasons), "bindings": project_requirement_bindings(tuples or ()),
        }
        names = requirement_arguments(skill_spec.requires)
        if names:
            entry["prerequisite_bindings"] = {
                "revision": PREREQUISITE_BINDING_REVISION, "arguments": list(names),
                "status": "assessed" if tuples is not None else "unassessed",
                "bindings": list(tuples or ()), "reason": "; ".join(reasons),
            }
        if reasons:
            explained = readiness.explain(skill_spec)
            entry["readiness"] = explained.to_dict()
            if explained.next_steps:
                entry["next"] = explained.compact()
        listed.append(entry)
    declared = spec.to_dict()
    return {
        **declared,
        "declarations": {key: declared[key] for key in (
            "frames", "workspace_procedure", "tool_cone_deg", "home", "freshness",
            "calibration", "models", "grasp", "grasp_verify", "perception",
            "observation", "policy", "policies", "vision", "share_frames",
        )},
        "calibration": dict(frames.versions),
        "calibration_stale": dict(frames.stale),
        "calibration_status": {name: d.to_dict() for name, d in frames.diagnoses.items()},
        "skills": listed,
        "reach": dict(reach or {}),
    }


def plan_refusal(
    offered: Iterable[NodeSkill],
    spec: WorkcellSpec,
    frames: FrameGraph,
    skill_spec: SkillSpec,
    arguments: Mapping[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """Why *skill_spec* cannot plan under *arguments*, and its readiness when it cannot.

    Only *offered* skills -- those the workcell admits -- are proposed as remedies.
    """
    readiness = WorkcellReadiness(offered, spec, frames)
    bound = dict(arguments)
    if bound.get("camera") == "auto":
        # Auto is acquisition policy, not an exemption from exact frame gates.
        choices = [role for role in sorted(spec.roles) if role.split(".")[0] == "camera"]
        camera_requires = tuple(token for token in skill_spec.requires if "{camera}" in token)
        usable = [role for role in choices if not unmet_requirements(
            bind_requirements(camera_requires, {**bound, "camera": role}), spec, frames)]
        if usable:
            bound["camera"] = usable[0]
    requires = bind_requirements(skill_spec.requires, bound)
    reasons = unmet_requirements(requires, spec, frames, readiness.hint)
    if not reasons:
        return [], {}
    return reasons, {"readiness": readiness.explain(skill_spec, arguments).to_dict()}


__all__ = ["cell_listing", "plan_refusal", "snapshot_frames"]
