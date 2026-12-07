# Copyright (c) Alibaba, Inc. and its affiliates.
"""Governed visual understanding/assessment composed from owned historical media.

No provider-specific upload, live recording state, workcell selection, or document
fallback lives here. Selected supported lessons must still pass flow alignment
before the import operation can publish a procedural draft.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, AsyncIterator, Protocol, runtime_checkable

from leapflow.cache.manager import CacheManager
from leapflow.domain.demonstration import DemonstrationUnderstanding, HistoricalRefinement, SourceInterval, evidence_json, parse_evidence
from leapflow.domain.events import DEMONSTRATION_ASSESSED, DEMONSTRATION_UNDERSTOOD, RecordScope
from leapflow.learning.learnability import LearnabilityAssessor, LearnabilityInput, LearnabilityReport
from leapflow.learning.media_contract import (
    COMPOSITION_REVISION, COMPOSITION_TASK, UNDERSTANDING_REVISION, UNDERSTANDING_TASK,
    ComparedSkillEvidence, CompositionRequest, CompositionSource, DemonstrationComposition,
    DemonstrationCompositionContract, DemonstrationUnderstandingContract, HistoricalMediaView,
    UnderstandingRequest, inspected_coverage,
)
from leapflow.learning.media_evidence import MediaCheckpoint, MediaEvidenceRepository, _settle_io
from leapflow.learning.media_source import MediaImportLimits, MediaSourceError
from leapflow.llm.services.protocol import ActiveCallBudget, PrimaryOperation, ServiceHandle, canonical
from leapflow.perception.video.media import MediaDecoder


@runtime_checkable
class OwnedModelConsultation(Protocol):
    async def qualify_primary(self, operation: PrimaryOperation, budget: MediaAnalysisBudget) -> bool: ...
    async def query_owned(self, handle: ServiceHandle, input: dict[str, Any], artifacts: dict[str, str],
                          *, budget: ActiveCallBudget) -> dict[str, Any]: ...


class MediaAnalysisBudget:
    """One operation budget shared by understanding, matching and refinements."""
    def __init__(self, limits: MediaImportLimits) -> None:
        self.work = ActiveCallBudget(limits.analysis_timeout_s)
        self.remaining_calls = limits.max_model_calls
        self.remaining_reads = limits.max_catalog_reads
        self.remaining_frames = limits.max_frames
        self.remaining_media_bytes = limits.max_bytes
        self.remaining_wire_bytes = limits.max_bytes
        self.limits = limits
        self._share_frames(limits.max_sources)

    def _share_frames(self, sources: int) -> None:
        sources = max(1, sources)
        self.refinement_reserve = min(4, max(0, self.limits.max_frames - sources))
        self.coarse_frames = max(1, (self.limits.max_frames - self.refinement_reserve) // sources)

    def allocate_coarse(self, records: tuple[MediaCheckpoint, ...], handle: ServiceHandle) -> None:
        if handle.spec.media.max_videos or not handle.spec.media.max_images:
            return
        # Share the frame budget among the sources actually analysed; one demonstration
        # must not be starved because the configuration merely permits more sources.
        self._share_frames(len(records))
        quota = min(self.coarse_frames, handle.spec.media.max_images)
        needed = sum(max(0, quota - sum(item.label.startswith("frame_") for item in record.manifest.artifacts))
                     for record in records if not record.manifest.understanding_json)
        if needed > self.remaining_frames - self.refinement_reserve:
            raise MediaSourceError("analysis_budget", "Selected sources cannot share the coarse frame budget; narrow the source collection")

    def charge_request(self, size: int) -> None:
        if size > self.remaining_wire_bytes:
            raise MediaSourceError("analysis_budget", "Shared encoded model-request byte budget exhausted")
        self.remaining_wire_bytes -= size

    def admit_media(self, kind: str, size: int) -> None:
        if kind not in ("image", "video") or type(size) is not int or size <= 0:
            raise MediaSourceError("invalid_evidence", "Materialized media requires an actual positive byte count and declared modality")
        if size > self.remaining_media_bytes or kind == "image" and self.remaining_frames <= 0:
            raise MediaSourceError("analysis_budget", "Shared materialized media/frame budget exhausted")
        self.remaining_media_bytes -= size
        if kind == "image":
            self.remaining_frames -= 1

    def admit_model(self, handle: ServiceHandle) -> None:
        attempts = handle.spec.limits.attempts
        if attempts > self.remaining_calls or self.work.remaining <= 0:
            raise MediaSourceError("analysis_budget", "Shared learning analysis budget exhausted; unresolved evidence remains unknown")
        self.remaining_calls -= attempts


@asynccontextmanager
async def temporary_media(cache: CacheManager, content: bytes, *, scope: RecordScope,
                          limits: MediaImportLimits, suffix: str, metadata: dict[str, Any],
                          budget: ActiveCallBudget | None = None) -> AsyncIterator[Any]:
    """Finite private provider/decoder input; cleanup includes cancelled late writes."""
    now = time.monotonic()
    fields = dict(workspace_id=scope.workspace_id, session_id=scope.session_id,
                  category="media_learning", source="demonstration", suffix=suffix,
                  expires_at=time.time() + limits.temporary_ttl_s, monotonic_deadline=now + limits.temporary_ttl_s,
                  max_session_bytes=limits.max_bytes + limits.max_frames * limits.max_frame_bytes + 4 * limits.max_clip_bytes,
                  metadata=metadata)
    task = asyncio.create_task(asyncio.to_thread(cache.persist_session_content, content, **fields))
    entry = None
    try:
        try:
            entry = await budget.run(asyncio.shield(task)) if budget else await asyncio.shield(task)
        except (asyncio.CancelledError, TimeoutError):
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
            entry = task.result()
            raise
        yield entry
    finally:
        if entry is not None:
            await _settle_io(cache.discard_session_content, entry)


class GovernedDemonstrationAnalyzer:
    def __init__(self, evidence: MediaEvidenceRepository, decoder: MediaDecoder,
                 consultation: OwnedModelConsultation, cache: CacheManager,
                 assessor: LearnabilityAssessor, limits: MediaImportLimits) -> None:
        self.evidence, self.decoder, self.consultation = evidence, decoder, consultation
        self.cache, self.assessor, self.limits = cache, assessor, limits

    def revision(self, handle: ServiceHandle) -> str:
        """Content-relevant model/prompt identity, never editable confidence/trust."""
        return hashlib.sha256(canonical([UNDERSTANDING_TASK, UNDERSTANDING_REVISION, asdict(handle.spec),
                                         handle.contract.revision, handle.codec_revision,
                                         "coarse-reserved-pts.v3", self.limits.max_frames,
                                         self.limits.max_sources]).encode()).hexdigest()

    async def assess(self, record: MediaCheckpoint, *, handle: ServiceHandle, budget: MediaAnalysisBudget,
                     compared_skills: tuple[ComparedSkillEvidence, ...] = (),
                     prior_understanding: tuple[DemonstrationUnderstanding, ...] = ()) -> tuple[MediaCheckpoint, LearnabilityReport]:
        if (handle.spec.task != UNDERSTANDING_TASK or handle.contract.classification != "read_only"
                or record.manifest.analysis_revision != self.revision(handle)):
            raise MediaSourceError("model_changed", "Use the admitted visual-understanding model/prompt revision; retry as new analysis")
        if tuple(item.reference for item in compared_skills) != record.manifest.compared_skill_refs:
            raise MediaSourceError("evidence_changed", "Compared skill revisions differ from the retained analysis identity")
        current = record
        try:
            if not current.manifest.understanding_json:
                current = await self._materialize(current, handle=handle, budget=budget)
                current = await self._understand(current, handle=handle, budget=budget, compared_skills=compared_skills,
                                                 prior_understanding=prior_understanding)
            understanding = parse_evidence(DemonstrationUnderstanding, current.manifest.understanding_json)
            inputs = LearnabilityInput(trajectory=None, external_media=True, goal=current.manifest.goal,
                understanding=understanding, admission=current.manifest.admission,
                source_digest=current.manifest.source_digest, source_interval=current.manifest.source_interval,
                evidence_refs=tuple(item.artifact.artifact_id for item in current.manifest.artifacts if item.kind != "source"),
                evidence_intervals=tuple((item.artifact.artifact_id, item.source_interval)
                                         for item in current.manifest.artifacts if item.kind != "source"),
                compared_skill_refs=current.manifest.compared_skill_refs, target_skill_ref=current.manifest.target_skill_ref)
            report = await budget.work.run(self.assessor.assess(inputs))
            if not current.manifest.assessment_json:
                assessment = {"decision": report.decision.value, "score": report.score,
                              "reason": report.reason, "details": report.details}
                await self.evidence.admit(DEMONSTRATION_ASSESSED,
                    {"source_digest": current.manifest.source_digest, "understanding_digest": understanding.content_digest(),
                     "decision": report.decision.value, "assessment_digest": hashlib.sha256(canonical(assessment).encode()).hexdigest()},
                    scope=current.manifest.scope, dedup_key=current.trajectory_id + ":assessment")
                current = await self.evidence.checkpoint(current,
                    replace(current.manifest, assessment_json=canonical(assessment)), stage="assessed")
            return current, report
        except asyncio.CancelledError:
            await self.evidence.interrupt(current)
            raise

    async def compose(self, records: tuple[MediaCheckpoint, ...], *, handle: ServiceHandle,
                      budget: MediaAnalysisBudget) -> tuple[MediaCheckpoint, str, DemonstrationComposition]:
        """Persist joint selection in an existing owned manifest, before topology work.

        Original visual accounts remain immutable. This consult sends bounded
        structured meaning, not raw video; its endpoint/egress still needs consent.
        """
        if handle.spec.task != COMPOSITION_TASK or handle.contract.classification != "read_only":
            raise MediaSourceError("model_unavailable", "Qualify the primary model's read-only composition contract")
        if not 2 <= len(records) <= self.limits.max_sources or len({item.trajectory_id for item in records}) != len(records):
            raise MediaSourceError("invalid_source", "Joint assessment needs a bounded collection of distinct owned sources")
        sources = []
        scope = records[0].manifest.scope
        goal = records[0].manifest.goal
        for record in sorted(records, key=lambda item: item.trajectory_id):
            current = await budget.work.run(self.evidence.load(record.trajectory_id, scope=scope))
            if (current.manifest_ref != record.manifest_ref or not current.manifest.understanding_json
                    or not current.manifest.assessment_json or current.manifest.goal != goal):
                raise MediaSourceError("evidence_changed", "Reload all owned source assessments with the same goal before composition")
            understanding = parse_evidence(DemonstrationUnderstanding, current.manifest.understanding_json)
            report = json.loads(current.manifest.assessment_json)
            sources.append(CompositionSource(current.trajectory_id, understanding,
                report.get("decision") == "learn" and report.get("details", {}).get("generation_eligible") is True,
                current.manifest.target_skill_ref))
        revision = hashlib.sha256(canonical([COMPOSITION_REVISION, asdict(handle.spec),
            handle.contract.revision, handle.codec_revision]).encode()).hexdigest()
        request = CompositionRequest(revision, records[0].manifest.goal, tuple(sources)).with_instruction()
        data = asdict(request)
        contract = DemonstrationCompositionContract()
        contract.validate_input(data)
        if len(canonical(data).encode()) > self.limits.max_manifest_bytes:
            raise MediaSourceError("analysis_budget", "Joint source meaning exceeds the configured bounded request")
        key = hashlib.sha256(canonical([asdict(scope), data]).encode()).hexdigest()
        anchor = next(record for record in records if record.trajectory_id == sources[0].trajectory_id)
        collections = json.loads(anchor.manifest.collections_json or "{}")
        handle.check_admission()
        if key in collections:
            entry = collections[key]
            if entry["request"] != json.loads(canonical(data)):
                raise MediaSourceError("evidence_changed", "Cached composition changed its exact source basis")
            contract.validate_result(data, entry["assessment"])
            handle.check_result_eligibility()
            return anchor, key, parse_evidence(DemonstrationComposition, entry["assessment"])
        budget.admit_model(handle)
        answer = await self.consultation.query_owned(handle, data, {}, budget=budget.work)
        if not answer.get("ok"):
            raise MediaSourceError(str(answer.get("failure_code") or "model_unassessed"),
                str(answer.get("error") or "Joint source assessment is unassessed"),
                category=str(answer.get("failure_class") or "capability_unavailable"))
        handle.check_result_eligibility()
        for record in records:
            current = await budget.work.run(self.evidence.load(record.trajectory_id, scope=scope))
            if current.manifest_ref != record.manifest_ref:
                raise MediaSourceError("evidence_changed", "Source evidence changed during joint consultation")
        contract.validate_result(data, answer["result"])
        result = parse_evidence(DemonstrationComposition, answer["result"])
        receipt = await self.evidence.admit(DEMONSTRATION_ASSESSED,
            {"collection_digest": key, "source_trajectory_ids": [source.trajectory_id for source in sources],
             "decision": result.decision, "assessment_digest": hashlib.sha256(canonical(asdict(result)).encode()).hexdigest()},
            scope=scope, dedup_key="collection:" + key)
        collections[key] = {"request": data, "assessment": asdict(result), "admission": asdict(receipt),
            "provenance": {"service_id": handle.spec.service_id, "revision": revision,
                "consultation": answer.get("consultation", {}), "provenance": answer.get("provenance", {})}}
        anchor = await self.evidence.checkpoint(anchor, replace(anchor.manifest,
            collections_json=canonical(collections)), stage="collection_assessed")
        return anchor, key, result

    async def _materialize(self, record: MediaCheckpoint, *, handle: ServiceHandle,
                           budget: MediaAnalysisBudget) -> MediaCheckpoint:
        interval = record.manifest.source_interval
        try:
            content = await budget.work.run(self.evidence.read(record, "source", max_bytes=self.limits.max_bytes))
            handle.check_admission()
            async with temporary_media(self.cache, content, scope=record.manifest.scope, limits=self.limits,
                    suffix=".mp4", metadata={"kind": "source", "historical": True}, budget=budget.work) as source:
                for label, selected in self._view_plan(interval, handle, record.manifest.metadata.frame_rate, budget):
                    if any(item.label == label for item in record.manifest.artifacts):
                        continue
                    handle.check_admission()
                    if handle.spec.media.max_videos:
                        view = await self.decoder.clip(Path(source.path), interval=selected,
                                                       limits=self.limits, budget=budget.work)
                        retained_interval, origin, kind = view.source_interval, view.source_time_origin_s, "video"
                    else:
                        view = (await self.decoder.sample(Path(source.path), (selected.start_s,), interval=interval,
                                                          limits=self.limits, budget=budget.work))[0]
                        retained_interval = SourceInterval(view.source_time_s, view.source_time_s)
                        origin, kind = view.source_time_s, "image"
                    handle.check_admission()
                    if kind == "image" and any(item.kind == "image" and item.source_interval == retained_interval
                                                for item in record.manifest.artifacts):
                        continue
                    if kind == "image" and budget.remaining_frames <= budget.refinement_reserve:
                        raise MediaSourceError("analysis_budget", "Coarse sampling cannot consume reserved refinement frames")
                    budget.admit_media(kind, len(view.content))
                    record = await budget.work.run(self.evidence.retain_derived(record, label=label, content=view.content,
                        interval=retained_interval, origin_s=origin, kind=kind, mime=view.mime,
                        transformations=view.transformations))
            return record
        except asyncio.CancelledError:
            # Earlier derived views may already be durable; interrupt the latest
            # checkpoint rather than the stale pointer held by the outer caller.
            await self.evidence.interrupt(record)
            raise

    async def refine(self, record: MediaCheckpoint, refinement: HistoricalRefinement, *, handle: ServiceHandle,
                     budget: MediaAnalysisBudget, image_slots: int, video_slots: int) -> tuple[MediaCheckpoint, tuple[str, ...]]:
        """Materialize only a requested decisive interval; preserve the macro account."""
        understanding = parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
        transition = next((item for item in understanding.transitions if item.transition_id == refinement.transition_id), None)
        selected = {ref for lesson in understanding.selected_lessons() for ref in lesson.transition_ids}
        if (transition is None or refinement.transition_id not in selected
                or not understanding.source_interval.contains(refinement.interval)
                or not transition.interval.contains(refinement.interval) or not refinement.question.strip()):
            raise MediaSourceError("invalid_evidence", "Refinement is outside the selected historical transition")
        interval = refinement.interval
        if image_slots > 0:
            count = min(2, image_slots, budget.remaining_frames)
            if not count:
                raise MediaSourceError("analysis_budget", "No shared historical frame capacity remains")
            rate = record.manifest.metadata.frame_rate
            last = max(interval.start_s, math.nextafter(interval.end_s - (1 / rate if rate else 0), -math.inf))
            times = (interval.start_s, last) if count == 2 and last > interval.start_s else (interval.start_s,)
            plans = tuple(("image", SourceInterval(stamp, stamp)) for stamp in times)
        elif video_slots > 0 and interval.end_s > interval.start_s and interval.end_s - interval.start_s <= self.limits.max_clip_s:
            plans = (("video", interval),)
        else:
            raise MediaSourceError("analysis_budget", "Configured alignment modality has no capacity for decisive refinement")
        labels = tuple("refinement_" + hashlib.sha256(canonical([refinement.question, kind, asdict(selected)]).encode()).hexdigest()[:24]
                       for kind, selected in plans)
        if all(any(item.label == label for item in record.manifest.artifacts) for label in labels):
            return record, labels
        current = record
        retained_labels: list[str] = []
        try:
            content = await budget.work.run(self.evidence.read(current, "source", max_bytes=self.limits.max_bytes))
            async with temporary_media(self.cache, content, scope=current.manifest.scope, limits=self.limits,
                    suffix=".mp4", metadata={"kind": "source", "historical": True}, budget=budget.work) as source:
                for label, (kind, selected) in zip(labels, plans):
                    if any(item.label == label for item in current.manifest.artifacts):
                        retained_labels.append(label)
                        continue
                    handle.check_admission()
                    if kind == "image":
                        view = (await self.decoder.sample(Path(source.path), (selected.start_s,), interval=interval,
                                                          limits=self.limits, budget=budget.work))[0]
                        retained, origin = SourceInterval(view.source_time_s, view.source_time_s), view.source_time_s
                    else:
                        view = await self.decoder.clip(Path(source.path), interval=selected, limits=self.limits, budget=budget.work)
                        retained, origin = view.source_interval, view.source_time_origin_s
                    handle.check_admission()
                    if not interval.contains(retained):
                        raise MediaSourceError("invalid_evidence", "Decoded refinement lies outside the requested decisive interval")
                    if kind == "image" and any(item.kind == "image" and item.source_interval == retained
                                               for item in current.manifest.artifacts):
                        continue
                    budget.admit_media(kind, len(view.content))
                    current = await budget.work.run(self.evidence.retain_derived(current, label=label, content=view.content,
                        interval=retained, origin_s=origin, kind=kind, mime=view.mime,
                        transformations=view.transformations))
                    retained_labels.append(label)
            if not retained_labels:
                raise MediaSourceError("invalid_evidence", "Refinement supplied no distinct source frames; the correspondence remains unresolved")
            return current, tuple(retained_labels)
        except asyncio.CancelledError:
            await self.evidence.interrupt(current)
            raise

    def _view_plan(self, interval: SourceInterval, handle: ServiceHandle, frame_rate: float | None,
                   budget: MediaAnalysisBudget) -> tuple[tuple[str, SourceInterval], ...]:
        duration = interval.end_s - interval.start_s
        if handle.spec.media.max_videos:
            count = min(math.ceil(duration / self.limits.max_clip_s), handle.spec.media.max_videos)
            length = min(duration / count, self.limits.max_clip_s)
            starts = [interval.start_s + (duration - length) * index / max(1, count - 1) for index in range(count)]
            return tuple((f"clip_{index}", SourceInterval(start, start + length)) for index, start in enumerate(starts))
        if handle.spec.media.max_images:
            count = min(budget.coarse_frames, handle.spec.media.max_images)
            # Include the latest decodable frame when frame timing is known; the
            # decoder records the actual PTS, never labels a sample as full coverage.
            last = max(interval.start_s, math.nextafter(
                interval.end_s - (1 / frame_rate if frame_rate else duration / count), -math.inf))
            times = tuple(interval.start_s + (last - interval.start_s) * index / max(1, count - 1) for index in range(count))
            return tuple((f"frame_{index}", SourceInterval(time, time)) for index, time in enumerate(times))
        raise MediaSourceError("model_unavailable", "Qualify the primary model's image capability before visual understanding")

    async def _understand(self, record: MediaCheckpoint, *, handle: ServiceHandle, budget: MediaAnalysisBudget,
                          compared_skills: tuple[ComparedSkillEvidence, ...],
                          prior_understanding: tuple[DemonstrationUnderstanding, ...] = ()) -> MediaCheckpoint:
        from contextlib import AsyncExitStack

        selected = tuple(sorted(
            (item for item in record.manifest.artifacts if item.kind in ("image", "video")),
            key=lambda item: (item.source_interval.start_s, item.source_interval.end_s, item.label)))
        views = tuple(HistoricalMediaView(item.label, item.artifact.artifact_id, item.kind,
            item.source_interval, item.source_time_origin_s) for item in selected)
        inspected, omitted = inspected_coverage(views, record.manifest.source_interval)
        request = UnderstandingRequest(record.manifest.source_digest, record.manifest.source_interval,
            record.manifest.analysis_revision, record.manifest.goal, views, inspected, omitted, compared_skills,
            prior_understanding=prior_understanding).with_instruction()
        data = json.loads(evidence_json(request))
        DemonstrationUnderstandingContract().validate_input(data)
        async with AsyncExitStack() as stack:
            artifacts = {}
            for item in selected:
                content = await budget.work.run(self.evidence.read(record, item.label,
                    max_bytes=self.limits.max_clip_bytes if item.kind == "video" else self.limits.max_frame_bytes))
                entry = await stack.enter_async_context(temporary_media(self.cache, content, scope=record.manifest.scope,
                    limits=self.limits, suffix=".mp4" if item.kind == "video" else ".jpg",
                    metadata={"kind": item.kind, "mime": item.artifact.media_type,
                              "duration_s": item.source_interval.end_s - item.source_interval.start_s,
                              "record": {"value": {"historical": True, "source_digest": record.manifest.source_digest,
                                         "source_interval": asdict(item.source_interval), "source_time_origin_s": item.source_time_origin_s}}},
                    budget=budget.work))
                artifacts[item.label] = entry.entry_id
            budget.admit_model(handle)
            answer = await self.consultation.query_owned(handle, data, artifacts, budget=budget.work)
        if not answer.get("ok"):
            raise MediaSourceError(str(answer.get("failure_code") or "model_unassessed"),
                                   str(answer.get("error") or "Visual understanding is unassessed"),
                                   category=str(answer.get("failure_class") or "capability_unavailable"))
        handle.check_admission()
        DemonstrationUnderstandingContract().validate_result(data, answer["result"])
        understanding = parse_evidence(DemonstrationUnderstanding, answer["result"])
        await self.evidence.admit(DEMONSTRATION_UNDERSTOOD,
            {"source_digest": record.manifest.source_digest, "understanding_digest": understanding.content_digest(),
             "analysis_revision": record.manifest.analysis_revision, "inspected_intervals": [asdict(item) for item in inspected]},
            scope=record.manifest.scope, dedup_key=record.trajectory_id + ":understanding")
        provenance = {**json.loads(record.manifest.model_provenance_json or "{}"),
            "service_id": handle.spec.service_id, "analysis_revision": record.manifest.analysis_revision,
            "model": handle.spec.model, "generation": handle.generation,
            "contract_revision": handle.contract.revision, "codec_revision": handle.codec_revision,
            "consultation": answer.get("consultation", {}), "provenance": answer.get("provenance", {})}
        if prior_understanding:
            provenance["prior_understanding_digest"] = prior_understanding[0].content_digest()
        return await self.evidence.checkpoint(record, replace(record.manifest,
            understanding_json=evidence_json(understanding), model_provenance_json=canonical(provenance)), stage="understood")
