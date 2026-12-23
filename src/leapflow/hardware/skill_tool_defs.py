# Copyright (c) Alibaba, Inc. and its affiliates.
"""Tool definitions for the node-skill tools ``SkillService`` serves (see ``skill_tools.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from leapflow.domain.tool_invoker import TIMEOUT_KEY
from leapflow.hardware.skills.episodes import MAX_INTENT_CHARS, MAX_LABEL_NOTE_CHARS
from leapflow.plugins.protocol import ToolMetadata

if TYPE_CHECKING:
    from leapflow.hardware.skill_tools import SkillService

DEFAULT_RUN_TIMEOUT_S = 120.0
MAX_RUN_TIMEOUT_S = 600.0
# The run's own ``timeout_s`` stops it and returns a typed outcome; the engine's
# deadline is only a backstop and must sit beyond the longest governed wait.
RUN_TOOL_TIMEOUT_S = MAX_RUN_TIMEOUT_S + 30.0

_WRITE_METADATA: dict[str, Any] = {
    "category": "hardware",
    "risk_level": "external",
    "requires_approval": True,
    "effect_scope": "external",
    "idempotency_scope": "session",
    "schema_cost": "low",
}
_READ_METADATA: dict[str, Any] = {
    "category": "hardware",
    "risk_level": "read_only",
    "requires_approval": False,
    "schema_cost": "low",
}
_RUN_ID = {"type": "string", "description": "Run id from hw_skill_run (omit for all runs)"}
# Envelope fields first and ``args`` last: everything above ``args`` is read by
# the host, ``args`` alone is the skill's payload (see ``skill_arguments``).
_RUN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "workcell": {"type": "string", "description": "<node>/<workcell>"},
        "skill": {"type": "string", "description": "Skill id from hw_skill_list"},
        "dry_run": {"type": "boolean", "description": "Plan only; nothing moves"},
        "task_subtask_id": {"type": "string", "maxLength": 256,
            "description": "Host association to the active frozen task leaf; also use on passive stage checks. Never a node motion argument."},
        "intent": {
            "type": "string",
            "maxLength": MAX_INTENT_CHARS,
            "description": (
                "The sub-goal this run serves, in one sentence (e.g. 'put the red "
                "cup on the tray'); recorded with the run's episode as its language "
                "label. Changes nothing the run does."
            ),
        },
        "wait": {"type": "boolean", "description": "Wait for the outcome (default true)"},
        "timeout_s": {
            "type": "number",
            "description": (
                f"Longest wait before stopping the run (default "
                f"{DEFAULT_RUN_TIMEOUT_S:g}, max {MAX_RUN_TIMEOUT_S:g})"
            ),
        },
        "export_evidence": {
            "type": "boolean",
            "description": (
                "Opt-in for a fresh passive read skill that declares evidence_media: "
                "perceive.snapshot (image) or perceive.clip (video). Retains the shared media "
                "in this private session cache (TTL at most 300s, capped by native validity; "
                "quota 64 MiB) and returns opaque artifact IDs for model_query. A snapshot is "
                "also shown to you under frame-sharing consent; clip bytes are never shown to "
                "you, only their metadata. Attach a clip only to a service whose model_describe "
                "media.max_videos is above zero. Both frame-sharing switches required."
            ),
        },
        "candidates": {
            "type": "array", "minItems": 1, "maxItems": 8,
            "items": {"type": "object", "required": ["id", "args"],
                      "additionalProperties": False,
                      "properties": {"id": {"type": "string", "minLength": 1, "maxLength": 64},
                                     "args": {"type": "object"}}},
            "description": "Task-equivalent complete independent programs, evaluated together; only one selected plan executes. Requires advertised batch_planning; cannot combine with args or approved_plan.",
        },
        "selection": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "require_verified": {"type": "boolean", "default": True},
                "order": {"type": "array", "minItems": 1, "maxItems": 5,
                          "items": {"oneOf": [{"type": "string"},
                              {"type": "object", "required": ["metric"], "additionalProperties": False,
                               "properties": {"metric": {"type": "string"},
                                              "direction": {"type": "string", "enum": ["min", "max"]}}}]}},
            },
            "description": "Lexicographic advertised metrics, default joint_margin max, joint_travel min, tcp_distance_mm min. Verified candidates rank first.",
        },
        "consultation_refs": {
            "type": "array", "maxItems": 8,
            "items": {"type": "object", "additionalProperties": False,
                      "required": ["call_id", "disposition"],
                      "properties": {
                          "call_id": {"type": "string", "minLength": 1, "maxLength": 64},
                          "disposition": {"type": "string", "enum": ["adopted", "overridden", "unused"]},
                      }},
            "description": (
                "Optional explicit attribution to consultation.call_id from this session/task. "
                "Declare adopted, overridden, or unused advice for this plan. Metadata only: "
                "does not execute advice, grant permission, or establish measured task success."
            ),
        },
        "approved_plan": {
            "type": "object",
            "description": (
                "Pass the full returned plan unchanged with the preview's workcell and skill, "
                "and plan.args unchanged as args. Omit dry_run to submit it to normal approval "
                "and live admission. Expired or consumed plans refuse without replanning; "
                "incompatible with candidates."
            ),
        },
        "args": {
            "type": "object",
            "description": (
                "Only the skill's own arguments, exactly as its args_schema declares them "
                "(hw_skill_list with skill=<id>). The parameters above are hw_skill_run's "
                "and go beside args, never inside it."
            ),
        },
    },
    "required": ["workcell", "skill"],
}


def build_skill_tools(service: "SkillService") -> list[ToolMetadata]:
    """The node-skill tools bound to *service*."""
    return [
        ToolMetadata(
            name="hw_skill_list",
            description=(
                "List robot workcells on the hardware nodes and the skills each offers: skill "
                "cards, one-line argument signatures, availability (with the unmet reason), "
                "calibration, and limits. Start here before hw_skill_run; workcell ids are "
                "qualified as <node>/<workcell>. Pass skill=<id> for that skill's full "
                "args_schema before calling it with structured arguments."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "node": {"type": "string", "description": "Limit to one node"},
                    "skill": {
                        "type": "string",
                        "description": "Limit to one skill id and include its full args_schema",
                    },
                },
            },
            handler=service.hw_skill_list,
            x_leapflow={
                **_READ_METADATA,
                "catalog_entry_lookup": {"kind": "workcell skill ID", "id_parameter": "skill"},
            },
            provides_capabilities=("hw.skill_list",),
        ),
        ToolMetadata(
            name="hw_skill_run",
            description=(
                "Run a node skill on a workcell (a perception query, a motion program, a "
                "policy). The node plans the run; an actuating plan is shown to the user for "
                "approval, then the node executes it while the host keeps its lease alive. Use "
                "dry_run for preview only; it neither requests approval nor moves. When the user "
                "asks to proceed and the preview still applies, follow its next_step rather than "
                "replanning or declining on inference alone. If the complete preview is absent "
                "from a later turn, use session_detail on its exact hw_skill_run evidence reference "
                "in this session. If unavailable, incomplete, expired, or no longer applicable, "
                "get a new preview; never reconstruct a plan. If it still cannot fit "
                "(context_fields_omitted), report that limit rather than retrying the same preview. "
                "Prefer specific, current operator observations to stale "
                "snapshots, inferences, or advisories for the same directly observable fact. "
                "Preserve observations and disclose disagreements and assumptions in the existing "
                "review; reuse applicable consent and recheck only unresolved facts the plan needs. "
                "Visual confirmation cannot prove grip force or payload retention, replace required "
                "live telemetry, or waive protective limits or interlocks. "
                "If blocked, report the concrete reason, whether a write was sent, and the next step. "
                "If a failed run's side_effect_state is not 'none', verify what happened before "
                "planning any further motion; never resend the write. "
                "When reach/posture is uncertain or after unreachable, use advertised batch_planning: "
                "submit complete task-equivalent grasp:gN / rz alternatives as candidates (at most 8, "
                "or the node's lower max_candidates) in one call. The node validates and ranks them "
                "without another model call, executing only the approved selected plan."
            ),
            parameters_schema=dict(_RUN_SCHEMA),
            handler=service.hw_skill_run,
            x_leapflow={
                **_WRITE_METADATA,
                "mutates_state": True,
                "execution_policy": "external_side_effect",
                "payload_parameter": "args",
                TIMEOUT_KEY: RUN_TOOL_TIMEOUT_S,
            },
            mutates_state=True,
            execution_policy="external_side_effect",
            provides_capabilities=("hw.skill_run",),
        ),
        ToolMetadata(
            name="hw_skill_status",
            description=(
                "Report skill runs: still running, or their outcome with failure_code, "
                "side_effect_state, and evidence. Has no physical effect."
            ),
            parameters_schema={"type": "object", "properties": {"run_id": dict(_RUN_ID)}},
            handler=service.hw_skill_status,
            x_leapflow=dict(_READ_METADATA),
            provides_capabilities=("hw.skill_status",),
        ),
        ToolMetadata(
            name="hw_skill_stop",
            description=(
                "Stop a skill run (or every run) and halt what it moved. Never requires "
                "approval; use it whenever a run behaves unexpectedly."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "run_id": dict(_RUN_ID),
                    "reason": {"type": "string", "description": "Why, for the audit log"},
                },
            },
            handler=service.hw_skill_stop,
            x_leapflow={**_WRITE_METADATA, "requires_approval": False, "idempotency_scope": "turn"},
            provides_capabilities=("hw.skill_stop",),
        ),
        ToolMetadata(
            name="hw_skill_label",
            description=(
                "Label a finished run with whether its goal was actually reached, after you "
                "checked (e.g. located the object where it should be). The label is what the "
                "run's recorded episode is trained on; a run's own 'succeeded' only means it "
                "completed its plan. Has no physical effect."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "run_id": {"type": "string", "description": "Run id from hw_skill_run"},
                    "success": {"type": "boolean", "description": "Whether the goal was met"},
                    "note": {
                        "type": "string",
                        "maxLength": MAX_LABEL_NOTE_CHARS,
                        "description": "What you observed, briefly",
                    },
                },
                "required": ["run_id", "success"],
            },
            handler=service.hw_skill_label,
            x_leapflow={**_READ_METADATA, "idempotency_scope": "turn"},
            provides_capabilities=("hw.skill_label",),
        ),
    ]


__all__ = ["DEFAULT_RUN_TIMEOUT_S", "MAX_RUN_TIMEOUT_S", "RUN_TOOL_TIMEOUT_S", "build_skill_tools"]
