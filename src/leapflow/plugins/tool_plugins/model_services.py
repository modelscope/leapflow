# Copyright (c) Alibaba, Inc. and its affiliates.
"""Optional specialist tool publication through the ordinary plugin lifecycle."""
from __future__ import annotations

from typing import Any

from leapflow.plugins.protocol import ToolMetadata
from leapflow.tools.model_tools import BATCH_REQUESTS_SCHEMA, ModelTools


class ModelServicesPlugin:
    def __init__(self) -> None:
        self._behavior = ModelTools()
        self._scope: Any = None
        self._evidence_deps: dict[str, Any] = {}

    @property
    def plugin_id(self) -> str:
        return "model_collaboration"

    @property
    def category(self) -> str:
        return "model"

    @property
    def dependencies(self) -> list[str]:
        return ["model_services", "settings", "model_approval_gate", "effect_scope",
                "artifact_store", "trajectory_store", "event_bus", "doc_store"]

    def bind_runtime(self, **deps: Any) -> None:
        if "model_services" in deps:
            self._behavior.client = deps["model_services"]
        if "settings" in deps:
            self._behavior.settings = deps["settings"]
        if "model_approval_gate" in deps:
            self._behavior.gate = deps["model_approval_gate"]
        self._evidence_deps.update({key: value for key, value in deps.items()
            if key in {"settings", "artifact_store", "trajectory_store", "event_bus", "doc_store"}})
        evidence = self._evidence_deps
        if all(evidence.get(key) is not None for key in ("settings", "artifact_store", "trajectory_store", "event_bus")):
            from leapflow.learning.media_evidence import OwnedMediaEvidence
            from leapflow.learning.media_source import MediaImportLimits

            self._behavior.task_evidence_reader = OwnedMediaEvidence(evidence["artifact_store"], evidence["trajectory_store"],
                evidence["event_bus"], evidence["settings"], max_manifest_bytes=MediaImportLimits.from_settings(evidence["settings"]).max_manifest_bytes,
                revisions=evidence["doc_store"].revisions if evidence.get("doc_store") is not None else None)
        else:
            self._behavior.task_evidence_reader = None
        scope = deps.get("effect_scope")
        if scope is not None and scope is not self._scope:
            self._scope = scope
            scope.async_effect(self._behavior.aclose)

    @property
    def tools(self) -> list[ToolMetadata]:
        client = self._behavior.client
        if client is None or not client.describe()["services"]:
            return []
        metadata = {"category": "model", "risk_level": "read_only", "schema_cost": "low",
                    "requires_approval": False, "execution_policy": "read_only"}
        return [
            ToolMetadata(
                name="model_describe",
                description="Describe configured specialist services, per-kind image/video capacity and selected "
                            "input/result schemas. Cached; no network probe.",
                parameters_schema={"type": "object", "properties": {"service_id": {"type": "string"}}},
                handler=self._behavior.describe, x_leapflow={**metadata, "summary": "describe specialist services"},
                provides_capabilities=("model.describe",),
            ),
            ToolMetadata(
                name="model_query",
                description=("Read-only typed specialist query. Use model_describe for schemas and per-kind "
                             "image/video capacity. Artifacts map viewpoint labels (scene, wrist, scene_clip) "
                             "to caller-owned session cache IDs from hw_skill_run export_evidence, never "
                             "paths/URLs/base64. Check media before attaching: max_videos 0 means the service "
                             "cannot take clips, so attach a snapshot image and keep temporal facts as text; "
                             "a refused clip never reaches the model. Measurements (poses, gripper, "
                             "depth_range_mm, progress) go in decision.state; raw depth is not a decision "
                             "modality. Concrete, mutually exclusive eligible alternatives support meaningful "
                             "comparison; clips support temporal questions. Candidate scores/margins are "
                             "uncalibrated advice, not measured outcomes. "
                             "Call directly; runtime requests any necessary service consent. Do not ask for duplicate consent in dialogue. "
                             "Decisions are advisory, predictions hypothetical, evaluations teacher assessments. "
                             "During a learned-skill invocation, evaluation may bind postcondition {condition, subject}; "
                             "rubric must equal that one declared condition. evidence IDs must match attached live "
                             "view labels. Fresh admitted views yield model-assessed checks only, never measured "
                             "success or maturity promotion. Historical clips and final chat claims cannot verify a task. "
                             "Physical actions require hw_skill_* / policy.run; generated calls never execute."),
                parameters_schema={"type": "object", "properties": {
                    "service_id": {"type": "string"}, "input": {"type": "object"},
                    "artifacts": {"type": "object", "additionalProperties": {"type": "string"}},
                }, "required": ["service_id", "input"], "additionalProperties": False},
                handler=self._behavior.query, x_leapflow={**metadata, "summary": "query an advisory specialist"},
                provides_capabilities=("model.query",),
            ),
            ToolMetadata(
                name="model_query_batch",
                description=("Query 1–8 independently labeled specialist inputs in order using one pinned "
                             "service connection. Use this for independent choices on a single-inflight service "
                             "instead of concurrent model_query calls. Each item has ordinary consent, evidence "
                             "checks and its own consultation ID; results are keyed by request ID. Stops at "
                             "first refusal; never retries the batch or executes generated actions. "
                             "Inputs cannot depend on earlier results. Advice and scores carry no physical authority."),
                parameters_schema={"type": "object", "properties": {
                    "service_id": {"type": "string"}, "requests": BATCH_REQUESTS_SCHEMA,
                }, "required": ["service_id", "requests"], "additionalProperties": False},
                handler=self._behavior.query_batch,
                x_leapflow={**metadata, "summary": "query independent specialist advice serially"},
                provides_capabilities=("model.query_batch",),
            ),
        ]


plugin = ModelServicesPlugin()
