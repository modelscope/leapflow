# Copyright (c) Alibaba, Inc. and its affiliates.
"""Late-bound media-learning composition, snapshotted for each owning tool call."""
from __future__ import annotations

import asyncio
from typing import Any

from leapflow.learning.media_source import MediaResolverRegistry, MediaSourceError

def _reference_frame(reference: dict[str, Any]) -> dict[str, str] | None:
    """Preserve the explicit detail-frame adapter and byte retirement contract."""
    from leapflow.learning.task_execution import reference_frame

    frame = reference_frame(reference)
    reference.pop("_frame", None)
    return frame


class MediaLearningTool:
    def __init__(self) -> None:
        self.dependencies: dict[str, Any] = {}
        self._operations: set[Any] = set()
        self._claims: set[str] = set()
        self._reference_tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

    def bind_runtime(self, **dependencies: Any) -> None:
        self.dependencies.update(dependencies)
        self._closed = False

    async def aclose(self) -> None:
        self._closed = True
        references = tuple(task for task in self._reference_tasks if task is not asyncio.current_task())
        for task in references:
            task.cancel()
        await asyncio.gather(*(operation.aclose() for operation in tuple(self._operations)),
                             *references, return_exceptions=True)

    async def skill_reference(self, task_digest: str, subtask_id: str,
                              reference_ids: list[str], max_bytes: int = 0) -> dict[str, Any]:
        from leapflow.domain.events import RecordScope
        from leapflow.domain.task import TaskSpec
        from leapflow.layout import workspace_id_for_path
        from leapflow.learning.media_evidence import OwnedMediaEvidence
        from leapflow.learning.media_source import MediaImportLimits
        from leapflow.learning.task_artifact import TaskEvidenceReader
        from leapflow.learning.task_execution import ReferenceSelection, acquire_references
        from leapflow.tools.execution_context import current_tool_context

        context = current_tool_context()
        invocation = context.skill_invocation if context else None
        deps = dict(self.dependencies)
        if (self._closed or invocation is None or not invocation.task_contract_json
                or invocation.task_digest != task_digest):
            return MediaSourceError("evidence_unavailable", "References require the active frozen task digest").to_result()
        if any(deps.get(key) is None for key in ("settings", "artifact_store", "trajectory_store", "event_bus")):
            return MediaSourceError("evidence_unavailable", "Owned historical evidence reader is unavailable").to_result()
        scope = RecordScope(deps["settings"].profile, workspace_id_for_path(context.workspace_root), context.session_id)
        if invocation.scope != scope or invocation.task_id != context.task_id:
            return MediaSourceError("evidence_unavailable", "References require this caller's current invocation scope").to_result()
        limits = MediaImportLimits.from_settings(deps["settings"])
        reader = deps.get("task_evidence_reader") or OwnedMediaEvidence(deps["artifact_store"],
            deps["trajectory_store"], deps["event_bus"], deps["settings"],
            max_manifest_bytes=limits.max_manifest_bytes,
            revisions=deps["doc_store"].revisions if deps.get("doc_store") is not None else None)
        if not isinstance(reader, TaskEvidenceReader):
            return MediaSourceError("evidence_unavailable", "Invalid task evidence reader").to_result()
        owner = asyncio.current_task()
        if owner is not None:
            self._reference_tasks.add(owner)
        try:
            references = await acquire_references(reader, TaskSpec.parse(invocation.task_contract_json), invocation,
                ReferenceSelection(subtask_id, tuple((subtask_id, ref) for ref in reference_ids)),
                limits=limits, max_bytes=max_bytes)
            result: dict[str, Any] = {"ok": True, "references": list(references), "side_effect_state": "none",
                "historical": True, "next_step": "Compare these historical references with a fresh observation of the "
                "current scene; they never verify a current checkpoint. Artifact handles feed governed model "
                "consultation, whose model egress requires separate consent."}
            shown = []
            if getattr(deps["settings"], "hardware_share_frames", False):
                # The operator's camera-frame consent covers showing stored demonstration frames too.
                shown = [frame for frame in map(_reference_frame, references) if frame is not None]
            for reference in references:
                reference.pop("_frame", None)  # stored evidence never travels as tool text
                reference.pop("monotonic_deadline", None)  # host lifetime is internal presentation metadata
            if shown:
                result["_attachments"] = shown
            return result
        except MediaSourceError as exc:
            return exc.to_result()
        except TimeoutError:
            return MediaSourceError("evidence_unavailable", "Historical reference access timed out; retry in this caller scope").to_result()
        except (ValueError, OSError, KeyError, TypeError, StopIteration) as exc:
            return MediaSourceError("evidence_unavailable", str(exc)).to_result()
        finally:
            if owner is not None:
                self._reference_tasks.discard(owner)

    async def learn_from_media(self, sources: list[Any], goal: str = "", skill_name: str = "",
                               workcell: str = "") -> dict[str, Any]:
        from leapflow.cache.manager import CacheManager
        from leapflow.learning.alignment_catalog import CallerAlignmentCatalog
        from leapflow.learning.doc_generator import EvidenceSkillDocGenerator
        from leapflow.learning.flow_alignment import GovernedFlowAligner
        from leapflow.learning.learnability import DefaultLearnabilityAssessor
        from leapflow.learning.media_analysis import GovernedDemonstrationAnalyzer
        from leapflow.learning.media_evidence import OwnedMediaEvidence
        from leapflow.learning.media_import import FiniteMediaImporter
        from leapflow.learning.media_source import HttpMediaResolver, LocalMediaResolver, MediaImportLimits
        from leapflow.perception.video.media import FFmpegMediaDecoder
        from leapflow.tools.model_tools import ModelTools

        required = ("settings", "model_services", "event_bus", "trajectory_store", "artifact_store", "doc_store", "skill_index")
        deps = dict(self.dependencies)
        if self._closed or any(deps.get(key) is None for key in required):
            failure = MediaSourceError("learning_unavailable", "Media-learning dependencies are unavailable; finish runtime initialization and retry")
            return failure.to_result()
        settings = deps["settings"]
        adapters = deps.get("media_source_resolvers")
        if adapters is not None and not isinstance(adapters, MediaResolverRegistry):
            return MediaSourceError("learning_unavailable", "The configured media source adapter registry is invalid").to_result()
        resolvers = {"local": LocalMediaResolver(), "http": HttpMediaResolver(settings)}
        if adapters is not None:
            resolvers = adapters.snapshot(resolvers)
        limits = MediaImportLimits.from_settings(settings)
        cache = CacheManager(settings.profile_layout.cache, profile_id=settings.profile)
        evidence = OwnedMediaEvidence(deps["artifact_store"], deps["trajectory_store"], deps["event_bus"], settings,
                                      max_manifest_bytes=limits.max_manifest_bytes)
        decoder = FFmpegMediaDecoder()
        consultation = ModelTools()
        consultation.settings, consultation.client = settings, deps["model_services"]
        consultation.gate = deps.get("model_approval_gate")
        analyzer = GovernedDemonstrationAnalyzer(evidence, decoder, consultation, cache, DefaultLearnabilityAssessor(), limits)
        operation = FiniteMediaImporter(settings=settings, resolvers=resolvers,
            decoder=decoder, evidence=evidence, analyzer=analyzer, aligner=GovernedFlowAligner(evidence, consultation, cache, limits),
            catalog_factory=lambda: CallerAlignmentCatalog(limits), models=deps["model_services"], cache=cache,
            documents=deps["doc_store"], generator=EvidenceSkillDocGenerator(), index=deps["skill_index"], claims=self._claims,
            primary_models=deps.get("primary_models"))
        self._operations.add(operation)
        try:
            return await operation.learn_from_media(sources, goal, skill_name, workcell)
        finally:
            self._operations.discard(operation)
            await consultation.aclose()
