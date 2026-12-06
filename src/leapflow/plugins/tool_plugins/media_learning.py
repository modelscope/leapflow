# Copyright (c) Alibaba, Inc. and its affiliates.
"""Finite source learning, discoverable independently of live teaching or models."""
from __future__ import annotations

from typing import Any

from leapflow.learning.media_source import MediaImportLimits
from leapflow.plugins.protocol import ToolMetadata
from leapflow.tools.media_learning import MediaLearningTool


class MediaLearningPlugin:
    def __init__(self) -> None:
        self._behavior = MediaLearningTool()
        self._scope: Any = None

    @property
    def plugin_id(self) -> str:
        return "media_learning"

    @property
    def category(self) -> str:
        return "learning"

    @property
    def dependencies(self) -> list[str]:
        return ["settings", "model_services", "primary_models", "model_approval_gate", "event_bus", "trajectory_store", "artifact_store",
                "doc_store", "skill_index", "effect_scope", "media_source_resolvers"]

    def bind_runtime(self, **deps: Any) -> None:
        self._behavior.bind_runtime(**{key: value for key, value in deps.items() if key != "effect_scope"})
        scope = deps.get("effect_scope")
        if scope is not None and scope is not self._scope:
            self._scope = scope
            scope.async_effect(self._behavior.aclose)

    @property
    def tools(self) -> list[ToolMetadata]:
        settings = self._behavior.dependencies.get("settings")
        limits = MediaImportLimits.from_settings(settings)
        descriptor = {"type": "object", "additionalProperties": False, "required": ["locator"], "properties": {
            "locator": {"type": "string", "maxLength": 8192}, "start_s": {"type": "number", "minimum": 0},
            "end_s": {"type": "number", "minimum": 0}, "video_index": {"type": "integer", "minimum": 0}}}
        retained = {"type": "object", "additionalProperties": False, "required": ["trajectory_id"],
                    "properties": {"trajectory_id": {"type": "string", "pattern": "^media-[0-9a-f]{64}$"},
                                   "start_s": {"type": "number", "minimum": 0}, "end_s": {"type": "number", "minimum": 0}}}
        return [ToolMetadata(name="learn_from_media", handler=self._behavior.learn_from_media,
            description="For an explicit request to learn a video/procedure, import bounded local files or HTTP(S) video sources. "
                        "Understand task meaning and assess reusable value before workcell correspondence and conditional drafting. "
                        "Can finish with no skill, clarification, retained evidence, or a portable draft. Existing skill_name selects "
                        "evidence contribution without automatic rewrite. Not for summary-only requests. Never starts live teaching "
                        "or executes the learned procedure. Follow-ups can use a returned caller-owned trajectory_id. "
                        "Source intervals use original video seconds; permission to retrieve "
                        "is separate from retention, model evidence egress, and camera access.",
            parameters_schema={"type": "object", "additionalProperties": False, "required": ["sources"], "properties": {
                "sources": {"type": "array", "minItems": 1, "maxItems": limits.max_sources,
                            "items": {"oneOf": [{"type": "string", "maxLength": 8192}, descriptor, retained]}},
                "goal": {"type": "string", "maxLength": 4096}, "skill_name": {"type": "string", "maxLength": 4096},
                "workcell": {"type": "string", "maxLength": 4096, "description": "Explicit node/workcell binding; otherwise compare without selecting a node"},
                "accept_partial": {"type": "boolean", "default": True,
                                    "description": "Publish the portable draft with its unresolved gaps listed when alignment is incomplete (default true); grants no execution permission"}}},
            mutates_state=True, execution_policy="mutating_idempotent",
            provides_capabilities=("learning.media",),
            requires_platform_capabilities=("file.ops",),
            x_leapflow={"category": "learning", "risk_level": "medium", "disclosure": "bootstrap",
                "schema_cost": "low", "requires_approval": False, "idempotent": True,
                "summary": "Assess and learn supported reusable lessons from video without recording or motion",
                "child_tools": ["hw_skill_list", "tool_search"],
                "timeout_s": limits.acquisition_timeout_s + limits.analysis_timeout_s + limits.probe_timeout_s * limits.max_sources}),
            ToolMetadata(name="skill_reference", handler=self._behavior.skill_reference,
                description="Read up to four historical logical references for the active frozen task/subtask. "
                    "Returns caller-owned artifact handles, never current scene proof or egress permission.",
                parameters_schema={"type": "object", "additionalProperties": False,
                    "required": ["task_digest", "subtask_id", "reference_ids"], "properties": {
                        "task_digest": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                        "subtask_id": {"type": "string", "maxLength": 256},
                        "reference_ids": {"type": "array", "minItems": 1, "maxItems": 4,
                            "items": {"type": "string", "maxLength": 256}},
                        "max_bytes": {"type": "integer", "minimum": 1, "maximum": limits.max_frame_bytes * 4}}},
                mutates_state=False, execution_policy="read_only", provides_capabilities=("learning.task_reference",),
                x_leapflow={"category": "learning", "risk_level": "read_only", "disclosure": "progressive",
                    "summary": "Read bounded caller-owned historical task references"})]


plugin = MediaLearningPlugin()
