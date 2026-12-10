# Copyright (c) Alibaba, Inc. and its affiliates.
"""Governed visual understanding/assessment composed from owned historical media.

No provider-specific upload, live recording state, workcell selection, or document
fallback lives here. Historical learning does not depend on current workcell readiness.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, AsyncIterator, Protocol, runtime_checkable

from leapflow.cache.manager import CacheManager
from leapflow.domain.demonstration import DemonstrationRole, DemonstrationUnderstanding, HistoricalRefinement, SourceInterval, evidence_json, parse_evidence
from leapflow.domain.events import DEMONSTRATION_ASSESSED, DEMONSTRATION_UNDERSTOOD, RecordScope
from leapflow.learning.learnability import LearnabilityAssessor, LearnabilityInput, LearnabilityReport
from leapflow.learning.media_contract import (
    COMPOSITION_REVISION, COMPOSITION_TASK, UNDERSTANDING_REVISION, UNDERSTANDING_TASK,
    ComparedSkillEvidence, CompositionRequest, CompositionSource, DemonstrationComposition,
    DemonstrationCompositionContract, DemonstrationUnderstandingContract, HistoricalMediaView,
    ReinspectionContext, UnderstandingRequest, inspected_coverage,
)
from leapflow.learning.media_evidence import MediaCheckpoint, MediaEvidenceRepository, _settle_io
from leapflow.learning.media_source import MediaImportLimits, MediaSourceError
from leapflow.llm.services.protocol import ActiveCallBudget, PrimaryOperation, ServiceError, ServiceHandle, canonical
from leapflow.perception.video.media import DETAIL_WINDOW_PREFIX, MediaDecoder, SampledFrame, anchor_frame_detail, fit_frame_bytes

# Target spacing of the dense re-inspection of a transition the coarse overview could not observe.
DENSE_SPACING_S = 0.5
logger = logging.getLogger(__name__)


def advisory_analysis_failure(exc: Exception) -> bool:
    """Only optional read-only analysis may degrade; consent and integrity never do."""
    if isinstance(exc, (MediaSourceError, ServiceError)):
        code = exc.failure.failure_code if isinstance(exc, MediaSourceError) else exc.failure.code
        return (exc.failure.category not in {"security", "privacy", "authorization", "internal_defect"}
                and code not in {
                    "permission_denied", "model_changed", "evidence_changed", "artifact_changed", "import_in_progress"})
    return isinstance(exc, (TimeoutError, OSError, ValueError))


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
        self.refinement_quota: int | None = None
        self.limits = limits
        self._share_frames(limits.max_sources)

    def _share_frames(self, sources: int) -> None:
        sources = max(1, sources)
        self.refinement_reserve = min(4, max(0, self.limits.max_frames - sources))
        # The coarse overview takes at most half of the unreserved frames per source:
        # the rest stays for the dense re-inspection of what the overview could not observe.
        self.coarse_frames = max(1, (self.limits.max_frames - self.refinement_reserve) // sources // 2)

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
        pending = sum(not record.manifest.understanding_json for record in records)
        # Reserve every pending source's overview and fair refinement allocation
        # before the first source can consume another source's evidence budget.
        self.refinement_quota = max(0, (self.remaining_frames - self.refinement_reserve - needed) // max(1, pending))

    def charge_request(self, size: int) -> None:
        if size > self.remaining_wire_bytes:
            raise MediaSourceError("analysis_budget", "Shared encoded model-request byte budget exhausted")
        self.remaining_wire_bytes -= size

    def admit_media(self, kind: str, size: int, *, new_frame: bool = True) -> None:
        if kind not in ("image", "video") or type(size) is not int or size <= 0:
            raise MediaSourceError("invalid_evidence", "Materialized media requires an actual positive byte count and declared modality")
        if size > self.remaining_media_bytes or kind == "image" and new_frame and self.remaining_frames <= 0:
            raise MediaSourceError("analysis_budget", "Shared materialized media/frame budget exhausted")
        self.remaining_media_bytes -= size
        if kind == "image" and new_frame:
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
                                         "temporal-display-pts.v27", getattr(self.decoder, "preparation_revision", "declared-decoder"), self.limits.max_frames,
                                         self.limits.max_sources, DENSE_SPACING_S]).encode()).hexdigest()

    async def assess(self, record: MediaCheckpoint, *, handle: ServiceHandle, budget: MediaAnalysisBudget,
                     compared_skills: tuple[ComparedSkillEvidence, ...] = (),
                     prior_understanding: tuple[DemonstrationUnderstanding, ...] = (),
                     overview: tuple[DemonstrationUnderstanding, ...] = ()) -> tuple[MediaCheckpoint, LearnabilityReport]:
        if (handle.spec.task != UNDERSTANDING_TASK or handle.contract.classification != "read_only"
                or record.manifest.analysis_revision != self.revision(handle)):
            raise MediaSourceError("model_changed", "Use the admitted visual-understanding model/prompt revision; retry as new analysis")
        if tuple(item.reference for item in compared_skills) != record.manifest.compared_skill_refs:
            raise MediaSourceError("evidence_changed", "Compared skill revisions differ from the retained analysis identity")
        current = record
        goal_clarification = False
        try:
            if not current.manifest.understanding_json:
                if not prior_understanding and not overview:
                    provenance = json.loads(current.manifest.model_provenance_json or "{}")
                    lineage = provenance.get("novelty_basis") or provenance.get("clarification_basis")
                    if lineage:
                        donor = await self.evidence.load(lineage["trajectory_id"], scope=current.manifest.scope)
                        baseline = parse_evidence(DemonstrationUnderstanding, donor.manifest.understanding_json)
                        if baseline.content_digest() != lineage["understanding_digest"]:
                            raise MediaSourceError("evidence_changed", "Retained analysis changed its historical basis")
                        prior_understanding = (baseline,)
                        goal_clarification = not bool(provenance.get("novelty_basis"))
                # Novelty comparison reuses the exact inspected views retained by its caller.
                if not prior_understanding and not overview:
                    current, _ = await self._materialize(current, handle=handle, budget=budget)
                understanding, provenance = await self._understand(current, handle=handle, budget=budget,
                    compared_skills=compared_skills, prior_understanding=prior_understanding, overview=overview,
                    goal_clarification=goal_clarification)
                reinspection: tuple[SourceInterval, ...] = ()
                # Only the recording can show what happened between two coarse frames, so
                # mechanics the overview could not observe are re-inspected before anyone is asked.
                dense = None
                if not prior_understanding and not overview:
                    try:
                        dense = await self._resolve_mechanics(current, understanding, handle=handle,
                            budget=budget, compared_skills=compared_skills)
                    except (MediaSourceError, ServiceError, TimeoutError, OSError, ValueError) as exc:
                        if not advisory_analysis_failure(exc):
                            raise
                        # Failed bounded refinement cannot erase a validated overview.
                        # Its incompleteness is retained, never promoted to full meaning.
                        logger.warning("Temporal reinspection retained an incomplete overview", exc_info=True)
                        current = await self.evidence.load(current.trajectory_id, scope=current.manifest.scope)
                    if dense is None and handle.spec.media.max_images and _mechanics_gaps(understanding):
                        current = await self.evidence.checkpoint(current, replace(current.manifest,
                            limitations=tuple(dict.fromkeys((*current.manifest.limitations,
                                "Temporal reinspection incomplete within the shared budget; overview evidence retained")))), stage="materialized")
                if dense is not None:
                    current, understanding, provenance, reinspection = dense
                current = await self._commit_understanding(current, understanding, provenance, reinspection=reinspection)
            understanding = parse_evidence(DemonstrationUnderstanding, current.manifest.understanding_json)
            inputs = LearnabilityInput(trajectory=None, external_media=True, goal=current.manifest.goal,
                understanding=understanding, admission=current.manifest.admission,
                source_digest=current.manifest.source_digest, source_interval=current.manifest.source_interval,
                evidence_refs=tuple(item.artifact.artifact_id for item in current.manifest.artifacts if item.kind != "source"),
                evidence_intervals=tuple((item.artifact.artifact_id, item.source_interval)
                                         for item in current.manifest.artifacts if item.kind != "source"),
                compared_skill_refs=current.manifest.compared_skill_refs, target_skill_ref=current.manifest.target_skill_ref,
                relearn=bool(current.manifest.target_skill_ref))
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

    async def _resolve_mechanics(self, record: MediaCheckpoint, overview: DemonstrationUnderstanding, *,
                                 handle: ServiceHandle, budget: MediaAnalysisBudget,
                                 compared_skills: tuple[ComparedSkillEvidence, ...]
                                 ) -> tuple[MediaCheckpoint, DemonstrationUnderstanding, dict[str, Any], tuple[SourceInterval, ...]] | None:
        """One temporal reinspection before commitment, including already-procedural overviews."""
        if handle.spec.media.max_videos or not handle.spec.media.max_images:
            return None
        coarse = {item.label: item.source_interval.start_s for item in record.manifest.artifacts
                  if item.kind == "image" and item.label.startswith("frame_")}
        if not coarse:
            return None
        # The overview includes the last decodable PTS. Container duration may
        # extend beyond it; that unsampled tail is not a frame we can re-inspect.
        last = max(coarse.values())
        gaps = tuple(SourceInterval(gap.start_s, min(gap.end_s, last))
                     for gap in _mechanics_gaps(overview) if gap.start_s < last)
        regions = tuple(region for role in overview.roles for region in role.image_regions)
        max_images = handle.spec.media.max_images
        binding = handle.spec.declaration().get("primary_binding")
        schema = DemonstrationUnderstandingContract().schemas()[1]
        if binding:
            from leapflow.llm.model_capabilities import estimate_text_tokens
            from leapflow.llm.services.codec import JsonCodec, estimate_wire_tokens
            from leapflow.llm.services.runtime import MIN_OUTPUT_TOKENS

            # Include PRIMARY's existing complete-answer minimum and transport text.
            # Planning uses the same text/image costs as admission; no budget rises.
            output = min(handle.spec.limits.max_output_tokens,
                         max(MIN_OUTPUT_TOKENS, estimate_text_tokens(canonical(schema))))
            while max_images > 1:
                times, context = _dense_plan(gaps, coarse, max_images, budget)
                planned = tuple(HistoricalMediaView(
                    "detail_" + label + "_" + "0" * 12 if window and label in context else label,
                    next(iter(record.manifest.artifacts)).artifact.artifact_id,
                    "image", SourceInterval(stamp, stamp), stamp, window)
                    for label, stamp in (*((label, coarse[label]) for label in context),
                                         *((f"dense_{round(stamp * 1000)}", stamp) for stamp in times))
                    for window in (_detail_window(record, overview.roles),))
                coverage, omitted = inspected_coverage(planned, record.manifest.source_interval)
                request = UnderstandingRequest(record.manifest.source_digest, record.manifest.source_interval,
                    record.manifest.analysis_revision, record.manifest.goal, planned, coverage, omitted,
                    compared_skills, overview=(ReinspectionContext.from_understanding(overview, record.manifest.goal),)
                    ).with_instruction()
                body = {**asdict(request), "artifact_order": [view.label for view in planned],
                        "context": {"session_id": record.manifest.scope.session_id, "run_id": record.trajectory_id}}
                # Shape locally with placeholder pixels: only text and declared
                # image costs matter here. Nothing is retained or transmitted.
                body["_media"] = [{"media_type": "image/jpeg", "data": "AA=="} for _ in planned]
                messages, options = JsonCodec().encode(handle.spec, body, schema)
                options["max_tokens"] = output
                cost, _ = estimate_wire_tokens(messages, options, binding["tokens_per_image"])
                if cost + output <= binding["context_length"]:
                    break
                max_images -= 1
            else:
                return None  # No request can retain overview anchors and a new interior.
        times, context = _dense_plan(gaps, coarse, max_images, budget)
        if not times or handle.spec.limits.attempts > budget.remaining_calls:
            return None
        plan: dict[str, SourceInterval] = {}
        for stamp in times:
            plan.setdefault(f"dense_{round(stamp * 1000)}", SourceInterval(stamp, stamp))
        current, labels = await self._materialize(record, handle=handle, budget=budget, plan=tuple(plan.items()),
                                                  detail_roles=overview.roles)
        if regions:
            current, labels = await self._detail_context(current, tuple(dict.fromkeys((*context, *labels))), overview.roles,
                                                         handle=handle, budget=budget)
            context = ()
            current = await self.evidence.checkpoint(current, replace(current.manifest,
                model_provenance_json=canonical({**json.loads(current.manifest.model_provenance_json or "{}"),
                    "detail_selection": [asdict(region) for region in regions]})), stage="materialized")
        if not any(item.label in plan for item in current.manifest.artifacts):
            return None  # Every requested instant is already an overview frame.
        understanding, provenance = await self._understand(current, handle=handle, budget=budget,
            compared_skills=compared_skills, only=(*context, *labels), overview=(overview,))
        # An image attached to a request is not necessarily compared by its answer.
        # Keep omitted interior states as a recoverable semantic gap, not full fidelity.
        described = {(ref, stamp) for item in understanding.transitions
                     for claims, stamp in ((item.before, item.interval.start_s), (item.after, item.interval.end_s))
                     for claim in claims for ref in claim.evidence_refs}
        missing = [item for item in current.manifest.artifacts if item.label in (*context, *labels)
                   and item.kind == "image" and (item.artifact.artifact_id, item.source_time_origin_s) not in described]
        if missing and understanding.selected_lessons():
            limitation = "Temporal state comparison incomplete: attached instants lack before/after claims at " + ", ".join(
                f"{item.source_interval.start_s:.3f} s" for item in sorted(missing, key=lambda item: item.source_interval.start_s))
            current = await self.evidence.checkpoint(current, replace(current.manifest,
                limitations=tuple(dict.fromkeys((*current.manifest.limitations, limitation)))), stage="materialized")
        return current, understanding, {**provenance, "reinspected_intervals": [asdict(item) for item in gaps]}, gaps

    async def _commit_understanding(self, record: MediaCheckpoint, understanding: DemonstrationUnderstanding,
                                    provenance: dict[str, Any], *, reinspection: tuple[SourceInterval, ...]) -> MediaCheckpoint:
        await self.evidence.admit(DEMONSTRATION_UNDERSTOOD,
            {"source_digest": record.manifest.source_digest, "understanding_digest": understanding.content_digest(),
             "analysis_revision": record.manifest.analysis_revision,
             "inspected_intervals": [asdict(item) for item in understanding.inspected_intervals],
             "reinspected_intervals": [asdict(item) for item in reinspection]},
            scope=record.manifest.scope, dedup_key=record.trajectory_id + ":understanding")
        return await self.evidence.checkpoint(record, replace(record.manifest,
            understanding_json=evidence_json(understanding), model_provenance_json=canonical(provenance)), stage="understood")

    def _frame_byte_share(self, handle: ServiceHandle) -> int:
        """Share the admitted request bytes without changing image geometry or budgets."""
        if not handle.spec.media.max_images:
            return self.limits.max_frame_bytes
        schema_bytes = len(canonical(DemonstrationUnderstandingContract().schemas()[1]).encode())
        media_bytes = handle.spec.limits.max_request_bytes - self.limits.max_manifest_bytes - schema_bytes
        share = min(self.limits.max_frame_bytes, media_bytes // handle.spec.media.max_images // 4 * 3)
        if share <= 0:
            raise MediaSourceError("analysis_budget", "The admitted request has no image-byte share after structured context")
        return share

    async def _detail_context(self, record: MediaCheckpoint, labels: tuple[str, ...], roles: tuple[DemonstrationRole, ...], *,
                              handle: ServiceHandle, budget: MediaAnalysisBudget) -> tuple[MediaCheckpoint, tuple[str, ...]]:
        """Prepare retained anchors like interiors; no new source instant or decoder call."""
        prepared = []
        try:
            for label in labels:
                original = next(item for item in record.manifest.artifacts if item.label == label)
                window = _detail_window(record, roles)
                if not window or any(fact.startswith(DETAIL_WINDOW_PREFIX) for fact in original.transformations):
                    prepared.append(label)
                    continue
                identity = "detail_" + label + "_" + hashlib.sha256(canonical([
                    original.artifact.digest, asdict(original.source_interval), window]).encode()).hexdigest()[:12]
                if not any(item.label == identity for item in record.manifest.artifacts):
                    content = await budget.work.run(self.evidence.read(record, label, max_bytes=self.limits.max_frame_bytes))
                    view = SampledFrame(original.source_interval.start_s, original.artifact.digest, content,
                                        original.artifact.media_type, original.transformations)
                    view = await budget.work.run(asyncio.to_thread(anchor_frame_detail, view, window,
                                                                   max_pixels=self.limits.max_pixels))
                    view = await budget.work.run(asyncio.to_thread(fit_frame_bytes, view, self._frame_byte_share(handle)))
                    handle.check_admission()
                    budget.admit_media("image", len(view.content), new_frame=False)
                    record = await budget.work.run(self.evidence.retain_derived(record, label=identity, content=view.content,
                        interval=original.source_interval, origin_s=original.source_time_origin_s, kind="image", mime=view.mime,
                        transformations=view.transformations))
                prepared.append(identity)
            return record, tuple(prepared)
        except asyncio.CancelledError:
            await self.evidence.interrupt(record)
            raise

    async def _materialize(self, record: MediaCheckpoint, *, handle: ServiceHandle,
                           budget: MediaAnalysisBudget,
                           plan: tuple[tuple[str, SourceInterval], ...] | None = None,
                           detail_roles: tuple[DemonstrationRole, ...] = ()) -> tuple[MediaCheckpoint, tuple[str, ...]]:
        interval = record.manifest.source_interval
        if plan is None:
            plan = self._view_plan(interval, handle, record.manifest.metadata.frame_rate, budget)
        available: list[str] = []
        # Reserve the bounded structured context and result schema, then share
        # the remaining request among every admitted image slot. Base64 expands
        # JPEG bytes by 4/3; geometry and JPEG byte capacity remain independent.
        frame_bytes = self._frame_byte_share(handle)
        try:
            content = await budget.work.run(self.evidence.read(record, "source", max_bytes=self.limits.max_bytes))
            handle.check_admission()
            async with temporary_media(self.cache, content, scope=record.manifest.scope, limits=self.limits,
                    suffix=".mp4", metadata={"kind": "source", "historical": True}, budget=budget.work) as source:
                pending = tuple(selected.start_s for label, selected in plan
                    if not any(item.label == label for item in record.manifest.artifacts))
                async def sampled_views() -> AsyncIterator[Any]:
                    # Checkpoint the first decoded view before batching the rest:
                    # cancellation retains real progress, not just the source.
                    for times in (pending[:1], pending[1:]):
                        if times:
                            views = await self.decoder.sample(Path(source.path), times, interval=interval,
                                                              limits=self.limits, budget=budget.work)
                            if len(views) != len(times):
                                raise MediaSourceError("invalid_evidence", "Decoder omitted requested source instants")
                            for view in views:
                                yield view

                samples = sampled_views()
                for label, selected in plan:
                    if any(item.label == label for item in record.manifest.artifacts):
                        available.append(label)
                        continue
                    handle.check_admission()
                    if handle.spec.media.max_videos:
                        view = await self.decoder.clip(Path(source.path), interval=selected,
                                                       limits=self.limits, budget=budget.work)
                        retained_interval, origin, kind = view.source_interval, view.source_time_origin_s, "video"
                    else:
                        view = await anext(samples)
                        window = _detail_window(record, detail_roles)
                        if window:
                            view = await budget.work.run(asyncio.to_thread(anchor_frame_detail, view, window,
                                                                           max_pixels=self.limits.max_pixels))
                        view = await budget.work.run(asyncio.to_thread(fit_frame_bytes, view, frame_bytes))
                        retained_interval = SourceInterval(view.source_time_s, view.source_time_s)
                        origin, kind = view.source_time_s, "image"
                    handle.check_admission()
                    if kind == "image":
                        # The decoder reports the actual PTS; the same instant is one view whatever was requested.
                        same = next((item for item in record.manifest.artifacts
                                     if item.kind == "image" and item.source_interval == retained_interval), None)
                        if same is not None:
                            available.append(same.label)
                            continue
                        if budget.remaining_frames <= budget.refinement_reserve:
                            raise MediaSourceError("analysis_budget", "Sampling cannot consume reserved refinement frames")
                    budget.admit_media(kind, len(view.content))
                    record = await budget.work.run(self.evidence.retain_derived(record, label=label, content=view.content,
                        interval=retained_interval, origin_s=origin, kind=kind, mime=view.mime,
                        transformations=view.transformations))
                    available.append(label)
            return record, tuple(available)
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
                          prior_understanding: tuple[DemonstrationUnderstanding, ...] = (),
                          only: tuple[str, ...] | None = None,
                          overview: tuple[DemonstrationUnderstanding, ...] = (),
                          goal_clarification: bool = False) -> tuple[DemonstrationUnderstanding, dict[str, Any]]:
        """Validate one model account over the selected views; persistence is the caller's."""
        from contextlib import AsyncExitStack

        selected = tuple(sorted(
            (item for item in record.manifest.artifacts
             if item.kind in ("image", "video") and (only is None or item.label in only)),
            key=lambda item: (item.source_interval.start_s, item.source_interval.end_s, item.label)))
        views = tuple(HistoricalMediaView(item.label, item.artifact.artifact_id, item.kind,
            item.source_interval, item.source_time_origin_s,
            next((tuple(json.loads(fact.removeprefix(DETAIL_WINDOW_PREFIX))) for fact in item.transformations
                  if fact.startswith(DETAIL_WINDOW_PREFIX)), ())) for item in selected)
        inspected, omitted = inspected_coverage(views, record.manifest.source_interval)
        request = UnderstandingRequest(record.manifest.source_digest, record.manifest.source_interval,
            record.manifest.analysis_revision, record.manifest.goal, views, inspected, omitted, compared_skills,
            prior_understanding=prior_understanding,
            overview=tuple(ReinspectionContext.from_understanding(item, record.manifest.goal) for item in overview),
            goal_clarification=goal_clarification).with_instruction()
        data = json.loads(evidence_json(request))
        DemonstrationUnderstandingContract().validate_input(data)
        try:
            async with AsyncExitStack() as stack:
                artifacts = {}
                for item in selected:
                    content = await budget.work.run(self.evidence.read(record, item.label,
                        max_bytes=self.limits.max_clip_bytes if item.kind == "video" else self.limits.max_frame_bytes))
                    if prior_understanding:
                        # Verify retained bytes, but do not reinspect images for semantic annotations.
                        continue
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
        except asyncio.CancelledError:
            await self.evidence.interrupt(record)
            raise
        if not answer.get("ok"):
            raise MediaSourceError(str(answer.get("failure_code") or "model_unassessed"),
                                   str(answer.get("error") or "Visual understanding is unassessed"),
                                   category=str(answer.get("failure_class") or "capability_unavailable"))
        handle.check_admission()
        DemonstrationUnderstandingContract().validate_result(data, answer["result"])
        understanding = parse_evidence(DemonstrationUnderstanding, answer["result"])
        provenance = {**json.loads(record.manifest.model_provenance_json or "{}"),
            "service_id": handle.spec.service_id, "analysis_revision": record.manifest.analysis_revision,
            "model": handle.spec.model, "generation": handle.generation,
            "contract_revision": handle.contract.revision, "codec_revision": handle.codec_revision,
            "consultation": answer.get("consultation", {}), "provenance": answer.get("provenance", {}),
            "inspected_views": [asdict(view) for view in views],
            "media_reinspected": not bool(prior_understanding)}
        if prior_understanding:
            provenance["prior_understanding_digest"] = prior_understanding[0].content_digest()
        return understanding, provenance


def _detail_window(record: MediaCheckpoint, roles: tuple[DemonstrationRole, ...]) -> tuple[float, ...]:
    """Keep one source-coordinate extent across the comparison, never track a target."""
    refs = {item.artifact.artifact_id for item in record.manifest.artifacts if item.kind == "image"
            and not any(fact.startswith(DETAIL_WINDOW_PREFIX) for fact in item.transformations)}
    # Exact localizations retain their citations; their union is display context,
    # not an interpolated position. Recentring each instant can hide translation,
    # crop the actor connection, and change the complete-scene anchor's scale.
    windows = [region.window for role in roles for region in role.image_regions
               if region.evidence_refs[0] in refs]
    return ((min(window[0] for window in windows), min(window[1] for window in windows),
             max(window[2] for window in windows), max(window[3] for window in windows)) if windows else ())


def _mechanics_gaps(understanding: DemonstrationUnderstanding) -> tuple[SourceInterval, ...]:
    """Transitions whose action or effect the inspected views did not show; overlapping ones merge."""
    bounds = understanding.source_interval
    lessons = {item.lesson_id: item for item in understanding.lessons}
    incomplete_windows: list[SourceInterval] = []
    for intent in understanding.task_intent:
        incomplete = {clause.clause_id for clause in intent.clauses
                      if clause.kind == "task" and clause.support != "supported"}
        for node in intent.subtasks:
            selected = [lessons[ref] for ref in node.lesson_ids if ref in lessons]
            if selected and (set(node.goal_clause_ids) & incomplete or not any(item.procedure for item in selected)):
                incomplete_windows.append(SourceInterval(min(item.interval.start_s for item in selected),
                                                         max(item.interval.end_s for item in selected)))
    # Keep unresolved stage boundaries even when a provisional whole-task lesson
    # overlaps another stage. Its interval must not swallow the adjacent stage.
    boundaries = sorted({stamp for window in incomplete_windows
                         for stamp in (window.start_s, window.end_s)})
    windows = [SourceInterval(left, right) for left, right in zip(boundaries, boundaries[1:])
               if any(window.start_s <= left and right <= window.end_s for window in incomplete_windows)]
    candidates = [*windows, *(item.interval for item in understanding.transitions
                            if not any(window.start_s < item.interval.end_s
                                       and item.interval.start_s < window.end_s for window in windows))]
    gaps: list[SourceInterval] = []
    for interval in sorted(candidates, key=lambda item: (item.start_s, item.end_s)):
        # A long observed action may hide repetitions or orientation changes. Its
        # interior remains a candidate even when the overview already has steps.
        gap = SourceInterval(max(bounds.start_s, interval.start_s), min(bounds.end_s, interval.end_s))
        if gap.end_s <= gap.start_s:
            continue
        if gaps and gap.start_s < gaps[-1].end_s:
            gaps[-1] = SourceInterval(gaps[-1].start_s, max(gaps[-1].end_s, gap.end_s))
        else:
            gaps.append(gap)
    # Missing stages have no transition to label them. Retain uncovered temporal
    # intervals as candidates rather than treating an omitted stage as no event.
    cursor = bounds.start_s
    uncovered = []
    for gap in gaps:
        if gap.start_s > cursor:
            uncovered.append(SourceInterval(cursor, gap.start_s))
        cursor = max(cursor, gap.end_s)
    if cursor < bounds.end_s:
        uncovered.append(SourceInterval(cursor, bounds.end_s))
    # Unrepresented time and unknown mechanics take precedence, followed by long
    # underspecified actions. This uses evidence structure, not confidence gates.
    incomplete_refs: set[str] = set()
    incomplete_transitions: set[str] = set()
    for intent in understanding.task_intent:
        incomplete_clauses = {clause.clause_id for clause in intent.clauses
                              if clause.kind == "task" and clause.support != "supported"}
        incomplete_refs.update(ref for clause in intent.clauses if clause.clause_id in incomplete_clauses
                               for ref in clause.claim.evidence_refs)
        for node in intent.subtasks:
            if set(node.goal_clause_ids) & incomplete_clauses or not any(
                    lessons[ref].procedure for ref in node.lesson_ids if ref in lessons):
                incomplete_transitions.update(ref for identity in node.lesson_ids if identity in lessons
                                              for ref in lessons[identity].transition_ids)
    def priority(gap: SourceInterval) -> tuple[bool, bool, bool, float]:
        transitions = [item for item in understanding.transitions if gap.contains(item.interval)]
        incomplete = any(window.contains(gap) for window in incomplete_windows) or any(
            item.transition_id in incomplete_transitions or set(item.evidence_refs) & incomplete_refs
            for item in transitions)
        uncertain = any(item.uncertainties or item.action.basis != "observed" for item in transitions)
        steps = sum(len(lesson.procedure) for lesson in understanding.lessons if gap.contains(lesson.interval))
        return incomplete, gap in uncovered, uncertain, (gap.end_s - gap.start_s) / max(1, steps)
    return tuple(sorted((*gaps, *uncovered), key=priority, reverse=True))


def _dense_plan(gaps: tuple[SourceInterval, ...], coarse: dict[str, float], max_images: int,
                budget: MediaAnalysisBudget) -> tuple[tuple[float, ...], tuple[str, ...]]:
    """Interior sample times for each gap, plus the coarse labels shown beside them.

    Retain the complete overview when it fits beside an interior. Otherwise keep
    prioritized stage states and source endpoints. New interiors reduce the largest
    actual temporal partitions, with declared gap priority breaking equal spans.
    """
    if not gaps or not coarse or max_images < 2:
        return (), ()
    ordered = sorted((time, label) for label, time in coarse.items())
    # Share the request between overview states and new interiors. Dropping
    # most overview states can erase a restoration between comparable interiors.
    # Both sides of this comparison remain bounded by the same image ceiling.
    priority_states = sum(gaps[0].start_s <= stamp <= gaps[0].end_s for stamp, _ in ordered)
    stage_share = priority_states + 2 if priority_states + 2 < max_images else 0
    anchor_count = (len(ordered) if len(ordered) < max_images else
                    min(len(ordered), max(2, max_images // 2, stage_share), max_images - 1))
    brackets = {label: stamp for stamp, label in (ordered[0], ordered[-1])[:anchor_count]}
    for gap in gaps:
        # Retain states within the declared priority stage before thinning other
        # time. Source endpoints remain visible even when the stage fills its share.
        inside = [item for item in ordered if gap.start_s <= item[0] <= gap.end_s and item[1] not in brackets]
        keep = min(len(inside), anchor_count - len(brackets))
        for index in range(keep):
            stamp, label = inside[round(index * (len(inside) - 1) / max(1, keep - 1))]
            brackets[label] = stamp
    for index in range(anchor_count):
        if len(brackets) < anchor_count:
            stamp, label = ordered[round(index * (len(ordered) - 1) / max(1, anchor_count - 1))]
            brackets[label] = stamp
    others = [(time, label) for time, label in ordered if label not in brackets]
    capacity = min(budget.remaining_frames - budget.refinement_reserve, max_images - len(brackets),
                   budget.refinement_quota if budget.refinement_quota is not None else budget.remaining_frames)
    if capacity <= 0:
        return (), tuple(brackets)
    wanted = [max(1, math.ceil((gap.end_s - gap.start_s) / DENSE_SPACING_S) - 1) for gap in gaps]
    total = min(capacity, sum(wanted))
    counts = [0] * len(gaps)
    times: list[float] = []
    for _ in range(total):
        candidates = []
        for index, gap in enumerate(gaps):
            if counts[index] >= wanted[index]:
                continue
            points = sorted({gap.start_s, gap.end_s, *(stamp for stamp in (*coarse.values(), *times)
                if gap.start_s < stamp < gap.end_s)})
            spans = [(right - left, (left + right) / 2) for left, right in zip(points, points[1:]) if left < right]
            longest = max(length for length, _ in spans)
            center = (gap.start_s + gap.end_s) / 2
            stamp = min((stamp for length, stamp in spans if math.isclose(length, longest)),
                        key=lambda stamp: (abs(stamp - center), -stamp))
            candidates.append((longest, index, stamp))
        longest = max(length for length, _, _ in candidates)
        _, index, stamp = min((item for item in candidates if math.isclose(item[0], longest)), key=lambda item: item[1])
        counts[index] += 1
        times.append(stamp)
    keep = min(len(others), max_images - len(brackets) - total)
    thinned = {others[round(step * (len(others) - 1) / max(1, keep - 1))][1] for step in range(keep)}
    return tuple(times), (*brackets, *sorted(thinned))
