# Copyright (c) Alibaba, Inc. and its affiliates.
"""Shape node-skill replies into the tool results S2 reasons over.

Kept apart from ``skill_tools.py`` (the governed run path) because this is the
product surface the LLM reads -- failure codes, next steps, compact views --
and it changes with prompting experience rather than with the wire protocol.

Every failed or refused result carries ``failure_code``, ``side_effect_state``
and an actionable ``next_step``. When the effect is not NONE the result is
flagged ``effect_uncertain`` and the next step forbids replaying the plan.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from typing import Any, Mapping

from leapflow.hardware.skills.protocol import (
    EFFECT_READ,
    FAILURE_ARM_NOT_READY,
    FAILURE_CALIBRATION_MISSING,
    FAILURE_CALIBRATION_STALE,
    FAILURE_CHECK_FAILED,
    FAILURE_DEVICE_BUSY,
    FAILURE_ESTOPPED,
    FAILURE_GUARD_FAILED,
    FAILURE_GRASP_INFEASIBLE,
    FAILURE_INTERNAL_DEFECT,
    FAILURE_INVALID_ARGS,
    FAILURE_LEASE_LOST,
    FAILURE_MODEL_UNAVAILABLE,
    FAILURE_OUT_OF_WORKSPACE,
    FAILURE_OBSERVATION_INSUFFICIENT,
    FAILURE_PLAN_STALE,
    FAILURE_PLAN_UNKNOWN,
    FAILURE_SHIELD_VIOLATION,
    FAILURE_SKILL_UNAVAILABLE,
    FAILURE_STOPPED,
    FAILURE_TARGET_NOT_FOUND,
    FAILURE_TIMEOUT,
    FAILURE_UNKNOWN_SKILL,
    FAILURE_UNKNOWN_WORKCELL,
    FAILURE_UNREACHABLE,
    SIDE_EFFECT_NONE,
    SIDE_EFFECT_UNKNOWN,
    STATUS_FAILED,
    STATUS_SUCCEEDED,
)

logger = logging.getLogger(__name__)

# Host-side failure codes (the node's own codes live in ``skills.protocol``).
FAILURE_NODE_UNREACHABLE = "node_unreachable"
FAILURE_SKILL_UNSUPPORTED = "skill_unsupported"
FAILURE_UNKNOWN_NODE = "unknown_node"
FAILURE_NO_SKILL_NODES = "no_skill_nodes"
FAILURE_AMBIGUOUS_WORKCELL = "ambiguous_workcell"
FAILURE_PLAN_UNVERIFIED = "plan_unverified"
FAILURE_WRITES_DISABLED = "writes_disabled"
FAILURE_PERMIT_ISSUER_UNAVAILABLE = "permit_issuer_unavailable"
FAILURE_APPROVAL_DENIED = "approval_denied"
FAILURE_EXECUTE_UNCONFIRMED = "execute_unconfirmed"
FAILURE_STATUS_UNAVAILABLE = "status_unavailable"
FAILURE_INVALID_REQUEST = "invalid_request"
"""An ``hw_skill_run`` parameter itself is wrong -- not the skill's ``args``."""

_RECHECK = "Check hw_skill_status and the arm state before anything else"
_NO_REPLAY = "The arm may have moved: never repeat this plan; a retry is a new plan."

_NEXT_STEPS: dict[str, str] = {
    FAILURE_CALIBRATION_MISSING: (
        "A frame this skill needs does not hold; this is not a whole-task readiness verdict. "
        "Compare available task-equivalent skills, each with its own frame requirements. "
        "If this skill is needed, hw_skill_list names, for each unavailable "
        "skill, the shortest way to restore it (next; motion=false steps move nothing) -- "
        "often vouching for or installing an existing measurement rather than recalibrating. "
        "Offer a complete step for preview/approval; collect needs_args before previewing it. "
        "Distinguish missing measurement, legacy evidence, replaced dependencies, unknown "
        "accuracy, drift, and task-scope mismatch; then plan again."
    ),
    FAILURE_TARGET_NOT_FOUND: (
        "The id is no longer current, or fresh depth shows the object moved/disappeared. "
        "Read result.observation and the error to distinguish them. Observe again and replan "
        "with current ids, or ask the user to point the object out; never replace an expired "
        "reference with guessed literal coordinates."
    ),
    FAILURE_MODEL_UNAVAILABLE: (
        "The selected skill's model did not answer; other perception routes may still be usable. "
        "Compare live declared alternatives in hw_skill_list that preserve the task's outcomes. "
        "If this model is needed, ask the user to check its server, then plan again. "
        "Never replace missing observations with invented geometry."
    ),
    FAILURE_UNREACHABLE: (
        "Rewrite every step in result.problems, not just result.step. "
        "result.limit names the exceeded bound; result.reach names reachable distance/rotation, "
        "farthest pose and limiting joint (z_max_mm for a top-down lift). Tell the user what "
        "binds and use the reported reach when choosing another target. arm.state and "
        "hw_skill_list publish posture-specific height bands in reach; the workspace box "
        "alone does not guarantee reach. Use the bands to choose hover heights, then check "
        "the actual posture/path with a new plan. When batch_planning is advertised, submit "
        "complete task-equivalent grasp:gN / rz path alternatives as candidates in one "
        "hw_skill_run call (respect its max_candidates), so the node ranks all feasible paths."
    ),
    FAILURE_GRASP_INFEASIBLE: (
        "No grasp fits the measured object geometry and gripper opening; this is not an "
        "arm-reach failure. Compare result.fit measured_width_mm, max_width_mm and "
        "min_slack_mm. Re-measure with a suitable camera (camera.wrist when available), "
        "then propose again with the new object id; never override measured dimensions "
        "or gripper limits to force a grasp."
    ),
    FAILURE_OBSERVATION_INSUFFICIENT: (
        "Measurement is insufficient, not proof the object is gone or unreachable. Read result.observation "
        "for unsupported dimensions, camera conflicts, or unknown accuracy. A fresh passive "
        "auto-camera locate or a governed perceive.survey can gather evidence. If observation "
        "remains insufficient, request perceive.snapshot with all cameras where frame sharing "
        "is allowed, or ask the user to clear the view; never invent geometry or widen limits."
    ),
    FAILURE_PLAN_STALE: "Plan again with hw_skill_run; the new plan needs a new approval.",
    FAILURE_GUARD_FAILED: (
        "A step's expectation did not hold (result.step names it; result.guard what was "
        "expected). Read the arm and locate again, then write a new program from where the "
        "arm is now; never repeat the same plan."
    ),
    FAILURE_SHIELD_VIOLATION: f"The run stopped partway. {_RECHECK}.",
    FAILURE_LEASE_LOST: (
        "The run was cut off and the arm halted. Wait for the user to confirm the workcell "
        "is safe before running anything."
    ),
    FAILURE_DEVICE_BUSY: (
        "For an active run, wait (hw_skill_status) or stop it (hw_skill_stop). "
        "For an unsettled physical effect, halt with hw_estop and confirm stop_verified=true "
        "before resuming; stopping a run alone does not prove settlement. "
        "Unsettled model transactions require owner reconciliation, not a halt."
    ),
    FAILURE_SKILL_UNAVAILABLE: (
        "A requirement of the selected skill is unmet (the error names it), not a whole-task "
        "readiness verdict. Compare live declared, task-equivalent alternatives in hw_skill_list; "
        "each still needs its own prerequisites, native planning and ordinary approval. "
        "Do not substitute an alternative for denied consent or required measured verification. "
        "If this skill is needed and result.readiness.next_steps is present, offer its first "
        "actionable step for preview and ordinary approval (motion=false moves nothing). "
        "For actionable=false, collect needs_args first; never execute an incomplete step. "
        "Missing grasp evidence can be inspected with grasp.evidence without recalibration; "
        "inspection metadata does not prove a grasp or lift."
    ),
    FAILURE_INVALID_ARGS: (
        "Nothing ran. The skill refused its args: the error names each argument it refused "
        "and what it accepts. Fix those inside args against the skill's args_schema "
        "(hw_skill_list with skill=<id>) and call again; hw_skill_run's own parameters "
        "(workcell, skill, dry_run, intent, wait, timeout_s) go beside args, never inside it."
    ),
    FAILURE_INVALID_REQUEST: (
        "Nothing ran. The error names the hw_skill_run parameter at fault (not the skill's "
        "args): fix that parameter beside args -- workcell and skill are required -- and "
        "call again."
    ),
    FAILURE_CHECK_FAILED: (
        "A calibration or bring-up check measured out of tolerance (see result.problems). "
        "Tell the user what it found, have them fix it, then run the same calib.* skill again."
    ),
    FAILURE_UNKNOWN_SKILL: "Choose a workcell and a skill listed by hw_skill_list.",
    FAILURE_ARM_NOT_READY: "The arm is not enabled or not ready; ask the user to enable it.",
    FAILURE_STOPPED: f"The run was stopped. {_RECHECK}.",
    FAILURE_APPROVAL_DENIED: "The user declined this run; do not retry it without asking.",
    FAILURE_WRITES_DISABLED: (
        "The node is observe-only. Writes need the node operator to change its write mode."
    ),
    FAILURE_PERMIT_ISSUER_UNAVAILABLE: (
        "Run `leap hw permit-key` on the host and install the printed public key on the "
        "node (`--permit-issuer-key`), then try again."
    ),
    FAILURE_NODE_UNREACHABLE: "Check the node with hw_fleet_status, then try again.",
    FAILURE_SKILL_UNSUPPORTED: "This node runs no skill runtime; upgrade or configure it.",
    FAILURE_AMBIGUOUS_WORKCELL: "Qualify the workcell as <node>/<workcell> (hw_skill_list).",
    FAILURE_PLAN_UNVERIFIED: (
        "The node's plan failed host verification and was not shown for approval. Report "
        "this to the user; the node may be running a mismatched version."
    ),
    FAILURE_EXECUTE_UNCONFIRMED: (
        "The node did not confirm the start, so the arm may be moving. Call hw_skill_status; "
        "use hw_skill_stop or hw_estop if anything is unexpected. Do not run it again."
    ),
    FAILURE_STATUS_UNAVAILABLE: (
        "The run's state could not be read. Call hw_skill_status again; if the node stays "
        "silent its lease lapses and it halts the arm."
    ),
    FAILURE_INTERNAL_DEFECT: (
        "The node's skill code failed (see error). Report it to the user; do not retry."
    ),
}
_ALIASES: dict[str, str] = {
    FAILURE_CALIBRATION_STALE: FAILURE_CALIBRATION_MISSING,
    FAILURE_OUT_OF_WORKSPACE: FAILURE_UNREACHABLE,
    FAILURE_PLAN_UNKNOWN: FAILURE_PLAN_STALE,
    FAILURE_TIMEOUT: FAILURE_SHIELD_VIOLATION,
    FAILURE_ESTOPPED: FAILURE_LEASE_LOST,
    FAILURE_UNKNOWN_WORKCELL: FAILURE_UNKNOWN_SKILL,
    FAILURE_UNKNOWN_NODE: FAILURE_UNKNOWN_SKILL,
    FAILURE_NO_SKILL_NODES: FAILURE_NODE_UNREACHABLE,
}
# Codes whose own next step already says what to do about the movement.
_SELF_EXPLAINING = frozenset({FAILURE_GUARD_FAILED, FAILURE_EXECUTE_UNCONFIRMED})
# Codes declared to the engine as ``failure_class: "invalid_request"``: the
# call's shape was refused before anything ran, so the model repairs it rather
# than reading a feasibility verdict or a failure.
_INVALID_REQUEST_CODES = frozenset({FAILURE_INVALID_ARGS, FAILURE_INVALID_REQUEST})
# Steps for codes whose usual step assumes the arm moved, when it did not: a
# shield that refused the first chunk, or a stop before the first command, is a
# request to change, not a run to inspect.
_BEFORE_MOTION_STEPS: dict[str, str] = {
    FAILURE_SHIELD_VIOLATION: (
        "The safety shield refused the run before anything moved; the error names the limit "
        "and by how much it was exceeded. Change what caused it (e.g. bring the arm nearer "
        "the pose the policy starts from with a motion skill, or narrow the request), then "
        "plan again."
    ),
    FAILURE_TIMEOUT: "The run timed out before anything moved. Plan again; nothing to undo.",
    FAILURE_STOPPED: "The run was stopped before anything moved. Plan again when ready.",
}


class SkillRefusal(Exception):
    """A typed host-side refusal, turned into a tool result at the tool boundary."""

    def __init__(
        self, failure_code: str, message: str, *, side_effect_state: str = SIDE_EFFECT_NONE
    ) -> None:
        super().__init__(message)
        self.failure_code = failure_code
        self.message = message
        self.side_effect_state = side_effect_state


def unreachable(node_id: str, exc: BaseException) -> SkillRefusal:
    """A node that did not answer before anything moved."""
    return SkillRefusal(FAILURE_NODE_UNREACHABLE, f"node {node_id!r}: {exc}")


def next_step(failure_code: str | None, side_effect_state: str) -> str:
    """The S2-facing next step for a failed or refused skill run."""
    raw = str(failure_code or "")
    if side_effect_state == SIDE_EFFECT_NONE and raw in _BEFORE_MOTION_STEPS:
        return _BEFORE_MOTION_STEPS[raw]
    code = _ALIASES.get(raw, raw)
    step = _NEXT_STEPS.get(code, "")
    if side_effect_state != SIDE_EFFECT_NONE and code not in _SELF_EXPLAINING:
        return f"{step} {_NO_REPLAY}" if step else f"{_RECHECK}. {_NO_REPLAY}"
    return step or "Nothing moved. Adjust the request and try again."


# ── Reply access ────────────────────────────────────────────────────────────


def as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def runs_of(reply: Any) -> list[Mapping[str, Any]]:
    """The run dicts of a ``skill.status`` / ``skill.stop`` reply."""
    return [run for run in as_mapping(reply).get("runs") or () if isinstance(run, Mapping)]


# ── Views ───────────────────────────────────────────────────────────────────


def unavailable_entry(node_id: str, refusal: SkillRefusal) -> dict[str, Any]:
    return {"node_id": node_id, "failure_code": refusal.failure_code, "error": refusal.message}


def workcell_view(
    node_id: str, cell: Mapping[str, Any], *, skill: str = ""
) -> dict[str, Any]:
    """A compact, node-qualified workcell card; frame internals stay on the node.

    Disclosure is progressive: the catalog names each skill's arguments in one
    line (``args``) so every skill, its availability and its reason stay visible
    however many skills a node offers, and naming one *skill* returns only that
    skill with its full ``args_schema``.
    """
    skills = []
    for entry in cell.get("skills") or ():
        if not isinstance(entry, Mapping) or (skill and entry.get("skill_id") != skill):
            continue
        card = {key: entry.get(key) for key in ("skill_id", "version", "effect", "card", "consent", "evidence_media")}
        if skill:
            card["args_schema"] = entry.get("args_schema")
            for key in ("requires", "provides", "provides_when", "leased",
                        "motion_allowed", "region", "bounded_planning", "prerequisite_bindings"):
                if key in entry:
                    card[key] = entry[key]
        else:
            card["args"] = args_signature(as_mapping(entry.get("args_schema")))
        if entry.get("batch_planning"):
            card["batch_planning"] = entry["batch_planning"]
        card["available"] = bool(entry.get("available"))
        if not card["available"]:
            card["reason"] = entry.get("reason")
            if entry.get("next"):
                # The shortest declared way to make it available, one run per line.
                card["next"] = entry.get("next")
            if skill and entry.get("readiness"):
                card["readiness"] = entry.get("readiness")  # every blocker and its options
        if entry.get("bindings"):
            # The argument values this workcell can serve, e.g. which camera is ready.
            card["bindings"] = entry.get("bindings")
        skills.append(card)
    view = {
        "workcell": f"{node_id}/{cell.get('workcell') or ''}",
        "roles": cell.get("roles"),
        "limits": cell.get("limits"),
        "gripper_spec": cell.get("gripper_spec"),
        "reach": cell.get("reach") or {},
        "calibration": cell.get("calibration"),
        "calibration_stale": cell.get("calibration_stale") or {},
        "calibration_status": frame_status_view(as_mapping(cell.get("calibration_status"))),
        "availability_scope": (
            "Per skill and its declared prerequisites, not whole-task readiness. Compare "
            "task-equivalent alternatives; available skills still need argument-specific native "
            "admission and ordinary consent. Availability does not prove measured task success."
        ),
        "skills": skills,
    }
    if skill and "declarations" in cell:
        view["declarations"] = cell["declarations"]
    if cell.get("advisories"):
        # Declared tuning that works but will hinder the caller (e.g. ids expiring mid-task).
        view["advisories"] = list(cell["advisories"])
    return view


def frame_status_view(statuses: Mapping[str, Any]) -> dict[str, Any]:
    """Each frame's status; a frame that does not hold also says why and how accurate."""
    view: dict[str, Any] = {}
    for name, diagnosis in statuses.items():
        diagnosis = as_mapping(diagnosis)
        entry = {"status": diagnosis.get("status")}
        if diagnosis.get("status") != "valid":
            for key in ("reason", "achieved", "required"):
                if diagnosis.get(key):
                    entry[key] = diagnosis[key]
            if diagnosis.get("candidates"):
                entry["candidates"] = len(diagnosis["candidates"])
        view[str(name)] = entry
    return view


def args_signature(schema: Mapping[str, Any]) -> dict[str, str]:
    """Each argument of *schema* as its type, marked required or with its default.

    Enough to call a simple skill correctly; bounds, item shapes and nested
    programs are in the full ``args_schema``.
    """
    required = set(schema.get("required") or ())
    signature: dict[str, str] = {}
    for name, prop in as_mapping(schema.get("properties")).items():
        prop = as_mapping(prop)
        kind = prop.get("type")
        text = "|".join(map(str, kind)) if isinstance(kind, list) else str(kind or "any")
        items = as_mapping(prop.get("items")).get("type")
        if kind == "array" and isinstance(items, str):
            text += f" of {items}"
        if isinstance(prop.get("enum"), list):
            text += " in " + "|".join(map(str, prop["enum"]))
        if name in required:
            text += ", required"
        elif "default" in prop:
            text += f", default {prop['default']!r}"
        signature[str(name)] = text
    return signature


def plan_view(plan: Mapping[str, Any], consent: str) -> dict[str, Any]:
    """What the approver is shown, and what the digest covers."""
    # Preserve args and basis as well as targets: offline approvals must bind
    # the complete cached node plan, not an abbreviated display of it.
    return {**dict(plan), "consent": consent}


def plan_mismatch(plan: Mapping[str, Any], workcell: str, skill: str) -> str:
    """Why a self-consistent plan is still not the one requested, or ``""``."""
    if plan.get("workcell") != workcell or plan.get("skill_id") != skill:
        return f"the node planned {plan.get('skill_id')!r} on {plan.get('workcell')!r}"
    limits = as_mapping(plan.get("limits"))
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in limits.values()):
        return "the plan limits are not numeric"
    return ""


def run_view(node_id: str, run: Mapping[str, Any]) -> dict[str, Any]:
    """One run as S2 sees it: still moving, or its outcome."""
    view: dict[str, Any] = {
        "ok": True,
        "workcell": f"{node_id}/{run.get('workcell') or ''}",
        "run_id": run.get("run_id"),
        "skill_id": run.get("skill_id"),
        "version": run.get("version"),
        "plan_digest": run.get("plan_digest"),
        "started_at": run.get("started_at"),
        "finished_at": run.get("finished_at"),
        "summary": run.get("summary"),
        "status": run.get("status"),
        "elapsed_s": run.get("elapsed_s"),
    }
    if isinstance(run.get("runtime"), Mapping):
        view["runtime"] = dict(run["runtime"])
    if run.get("stop_reason"):
        view["stop_reason"] = run["stop_reason"]
    outcome = as_mapping(run.get("outcome"))
    if outcome:
        view.update(outcome_fields(outcome))
    else:
        view["side_effect_state"] = SIDE_EFFECT_UNKNOWN  # still moving
    return view


def stopped_run_note(node_id: str, runs: list[Mapping[str, Any]], *, run_id: str) -> str:
    """What a cancelled wait left on the node, in the node's own words.

    A stopped run carries the halt each actuator reported. No run in the answer
    means the stop itself was not confirmed and only the node's deadman ends it.
    """
    if not runs:
        return (
            f"The stop of run {run_id[:8]} on {node_id} was not confirmed: its lease lapses "
            "within seconds and the node halts it. Check hw_skill_status before anything else."
        )
    notes: list[str] = []
    for run in runs:
        view = run_view(node_id, run)
        stops = as_mapping(run.get("stops")) or as_mapping(as_mapping(view.get("evidence")).get("stops"))
        halted = "; ".join(
            f"{device}: {as_mapping(stop).get('detail') or as_mapping(stop).get('stop_effect')}"
            for device, stop in stops.items()
        )
        notes.append(
            f"{view['workcell']} {view.get('skill_id')} run {str(view.get('run_id') or run_id)[:8]} "
            f"{view.get('status')}" + (f" ({halted})" if halted else "")
            + f". {view.get('next_step') or _RECHECK}".rstrip(".") + "."
        )
    return " ".join(notes)


# ── Results ─────────────────────────────────────────────────────────────────


def outcome_fields(outcome: Mapping[str, Any]) -> dict[str, Any]:
    """The tool-result fields of a node ``SkillOutcome`` dict."""
    status = str(outcome.get("status") or STATUS_FAILED)
    side_effect = str(outcome.get("side_effect_state") or SIDE_EFFECT_UNKNOWN)
    fields: dict[str, Any] = {
        "ok": status == STATUS_SUCCEEDED,
        "status": status,
        "failure_code": outcome.get("failure_code"),
        "side_effect_state": side_effect,
        "message": outcome.get("message") or "",
        "result": outcome.get("result") or {},
    }
    if outcome.get("evidence"):
        fields["evidence"] = outcome["evidence"]
        verification = _verification_feedback(as_mapping(outcome["evidence"]))
        if verification is not None:
            fields["operation_verification"] = verification
    if outcome.get("effect") == EFFECT_READ:
        # A READ skill's answer: the engine lets the rest of a tool batch run
        # after a failed observation, which a refused actuation must not do.
        fields["observation"] = True
    if status != STATUS_SUCCEEDED:
        # ``error`` and ``failure_class`` are the engine's neutral failure
        # contract: the message is the diagnosis, and a node-side defect is
        # declared as one so no recovery loop retries a bug.
        fields["error"] = fields["message"]
        if outcome.get("failure_code") == FAILURE_INTERNAL_DEFECT:
            fields["failure_class"] = FAILURE_INTERNAL_DEFECT
        elif outcome.get("failure_code") in _INVALID_REQUEST_CODES and side_effect == SIDE_EFFECT_NONE:
            fields["failure_class"] = "invalid_request"
        fields["next_step"] = next_step(outcome.get("failure_code"), side_effect)
        if side_effect != SIDE_EFFECT_NONE:
            fields["effect_uncertain"] = True
    return fields


def _verification_feedback(evidence: Mapping[str, Any]) -> dict[str, Any] | None:
    """Bounded node-verifier observations, not an LLM label or full-task verdict.

    Digests bind the complete retained node notes; replay carries metadata only.
    The eight-record window is a serialization bound, not a physical acceptance limit.
    """
    try:
        rows = []
        standalone = as_mapping(evidence.get("grasp_verify"))
        if standalone:
            rows.append(standalone)
        cycle = as_mapping(evidence.get("grasp_cycle"))
        stages = cycle.get("stages", cycle.get("completed_stages", []))
        if isinstance(stages, list):
            rows.extend(as_mapping(stage["verification"]) for stage in stages
                        if isinstance(stage, Mapping) and isinstance(stage.get("verification"), Mapping))
        records = []
        for row in rows[-8:]:
            identity = as_mapping(row.get("source_identity"))
            measured = as_mapping(row.get("evidence"))
            record: dict[str, Any] = {"passed": row.get("passed") if type(row.get("passed")) is bool else None}
            for key in ("stage", "state", "qualification_digest"):
                if isinstance(row.get(key), str) and len(row[key]) <= 256:
                    record[key] = row[key]
            record["source_identity"] = {key: identity[key] for key in (
                "session_id", "scene_id", "calibration_digest")
                if isinstance(identity.get(key), str) and len(identity[key]) <= 256}
            stamp = identity.get("observed_mono")
            if type(stamp) in (int, float) and math.isfinite(stamp):
                record["source_identity"]["observed_mono"] = stamp
            for key in ("object_on_support", "synchronized", "independent_jaws", "visible",
                        "uncertainty_mm", "object_rise_mm", "tool_rise_mm", "relative_error_mm"):
                value = measured.get(key)
                if type(value) is bool or type(value) in (int, float) and math.isfinite(value):
                    record[key] = value
            frames = identity.get("frame_ids")
            if isinstance(frames, (list, tuple)):
                record["frame_count"] = len(frames)
            observations = row.get("observations")
            if isinstance(observations, list):
                record["observation_count"] = len(observations)
            body = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
            record["evidence_digest"] = hashlib.sha256(body.encode()).hexdigest()
            records.append(record)
        if records:
            return {"source": "node_grasp_verifier", "records": records,
                    "omitted_records": max(0, len(rows) - 8), "measured_task_outcome": "unverified"}
    except Exception:  # noqa: BLE001 - feedback must never change a physical result
        logger.warning("Node verification feedback could not be retained", exc_info=True)
    return None


def outcome_result(workcell: str, skill: str, outcome: Mapping[str, Any]) -> dict[str, Any]:
    return {"workcell": workcell, "skill": skill, **outcome_fields(outcome)}


def program_identity(workcell: str, skill: str, planned: Mapping[str, Any], request: Any) -> str:
    """The program one ``hw_skill_run`` call asked for, whatever became of it.

    The program is what the agent asked the skill to do -- the workcell, skill,
    version and arguments -- not the node's plan digest: that also covers the
    resolved targets and the basis (where the arm is now), so the same program
    run twice from a different pose digests differently while being the same
    piece of work. A READ skill answers without a plan; its program is the
    request itself. """
    plan = as_mapping(planned.get("plan"))
    payload: dict[str, Any] = (
        {name: plan.get(name) for name in ("workcell", "skill_id", "version", "args")}
        if plan else {"args": request.args, "candidates": request.candidates, "selection": request.selection}
    )
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
    return f"{workcell}:{skill}:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:32]}"


def declare_task_progress(result: dict[str, Any], program: str) -> dict[str, Any]:
    """Mark a run that succeeded as one piece of task progress for the harness.

    The engine's stall detection and context governance count a ``task_progress``
    key they have not seen as new work. Keyed by the program, a rerun of the same
    program is a repeat rather than progress; a dry run, a failure, or a run the
    host stopped declares nothing, since none completed its work. """
    if not isinstance(result, dict) or result.get("ok") is not True or result.get("dry_run") or result.get("timed_out"):
        return result
    result["task_progress"] = {"key": program}
    return result


def refusal_result(
    failure_code: str,
    message: str,
    *,
    side_effect_state: str = SIDE_EFFECT_NONE,
    **extra: Any,
) -> dict[str, Any]:
    """A host-side refusal or uncertainty, shaped like a failed outcome."""
    result = {
        "ok": False,
        **extra,
        "status": STATUS_FAILED,
        "failure_code": failure_code,
        "side_effect_state": side_effect_state,
        "error": message,
        "next_step": next_step(failure_code, side_effect_state),
    }
    if side_effect_state != SIDE_EFFECT_NONE:
        result["effect_uncertain"] = True
    elif failure_code in _INVALID_REQUEST_CODES:
        result.setdefault("failure_class", "invalid_request")
    return result


# The engine's tool-result image channel (``engine.tools.tool_attachments``):
# images ride beside a result as content parts, never inside its text.
ATTACHMENTS_FIELD = "_attachments"


def share_frame(result: dict[str, Any], *, consent: bool) -> str:
    """Move a READ outcome's ``result.image`` into the image channel.

    Returns the label of the frame shared (``""`` when none was). A host that did
    not consent drops an image the node should not have sent, so base64 never
    lands in the model's text either way.
    """
    payload = result.get("result")
    if not isinstance(payload, Mapping):
        return ""
    payload = dict(payload)
    payload.pop("video", None)  # Primary chat has no video capability verdict.
    image = payload.pop("image", None)
    result["result"] = payload
    if not consent or not isinstance(image, Mapping):
        return ""
    label = str(image.get("label") or "") or (
        f"frame {payload.get('frame')}, {payload.get('width')}x{payload.get('height')}"
    )
    observation = {key: payload[key] for key in ("device_id", "channel_id", "observed_at", "capture_id",
                   "camera", "valid_for_s", "acquisition_epoch", "sequence") if key in payload}
    observation["frame_id"] = str(payload.get("frame") or "")
    workcell = str(result.get("workcell") or "")
    # A camera role in a skill snapshot is not a declared HCP channel.
    observation["source"] = f"{workcell}/{payload.get('camera')}" if workcell and payload.get("camera") else ""
    retained = result.get("evidence")
    if isinstance(retained, Mapping) and retained.get("status") == "retained":
        observation["observation_id"] = retained.get("observation_id")
    result[ATTACHMENTS_FIELD] = [
        {"mime": str(image.get("mime") or ""), "data": str(image.get("data") or ""), "label": label,
         "observation": observation}
    ]
    return label


def audit_outcome(outcome: Mapping[str, Any]) -> str:
    return (
        f"{outcome.get('status')} failure={outcome.get('failure_code')} "
        f"side_effect={outcome.get('side_effect_state')}"
    )


__all__ = [
    "ATTACHMENTS_FIELD",
    "FAILURE_AMBIGUOUS_WORKCELL",
    "FAILURE_APPROVAL_DENIED",
    "FAILURE_EXECUTE_UNCONFIRMED",
    "FAILURE_INVALID_REQUEST",
    "FAILURE_NODE_UNREACHABLE",
    "FAILURE_NO_SKILL_NODES",
    "FAILURE_PERMIT_ISSUER_UNAVAILABLE",
    "FAILURE_PLAN_UNVERIFIED",
    "FAILURE_SKILL_UNSUPPORTED",
    "FAILURE_STATUS_UNAVAILABLE",
    "FAILURE_UNKNOWN_NODE",
    "FAILURE_WRITES_DISABLED",
    "SkillRefusal",
    "args_signature",
    "as_mapping",
    "audit_outcome",
    "frame_status_view",
    "next_step",
    "outcome_fields",
    "outcome_result",
    "plan_mismatch",
    "plan_view",
    "refusal_result",
    "run_view",
    "runs_of",
    "share_frame",
    "unavailable_entry",
    "unreachable",
    "workcell_view",
]
