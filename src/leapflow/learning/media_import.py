# Copyright (c) Alibaba, Inc. and its affiliates.
"""One finite media-learning operation; control planes only adapt its input/output.

Acquisition, private admission, visual meaning, value, correspondence and conditional
drafting share caller ownership and budgets. No live recorder or physical execution
is started. Existing documents receive evidence proposals, never automatic rewrites.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
from contextlib import AsyncExitStack
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

from leapflow.cache.manager import CacheManager
from leapflow.domain.demonstration import DemonstrationUnderstanding, FlowAlignment, SourceInterval, parse_evidence
from leapflow.domain.events import RecordScope
from leapflow.layout import workspace_id_for_path
from leapflow.learning.alignment_catalog import AlignmentCatalog
from leapflow.learning.doc_generator import SkillDocGenerator
from leapflow.learning.document import SkillDocument, SkillDocParser, leapflow_metadata
from leapflow.learning.flow_alignment import ALIGNMENT_TASK, AlignmentTopology, DemonstrationAlignmentContract, FlowAligner
from leapflow.learning.learnability import LearnabilityDecision
from leapflow.learning.media_analysis import GovernedDemonstrationAnalyzer, MediaAnalysisBudget, advisory_analysis_failure, temporary_media
from leapflow.learning.media_contract import COMPOSITION_TASK, UNDERSTANDING_TASK, ComparedSkillEvidence
from leapflow.learning.media_draft import MediaDocumentStore, MediaDraftPublisher, assessment_preview
from leapflow.learning.media_evidence import MediaCheckpoint, MediaEvidenceRepository, _settle_task, invalidate_alignment
from leapflow.learning.media_source import (
    AcquiredMedia, AcquisitionFact, MediaImportLimits, MediaSource, MediaSourceError,
    MediaSourceResolver, _caller, redacted_locator,
)
from leapflow.learning.similarity import rank_skill_documents
from leapflow.llm.services.protocol import ActiveCallBudget, PrimaryModelClient, ServiceError, ServiceHandle, StructuredModelClient, canonical
from leapflow.perception.video.media import MediaDecoder, MediaMetadata
from leapflow.tools.execution_context import current_tool_context


logger = logging.getLogger(__name__)


@runtime_checkable
class MediaLearningOperation(Protocol):
    async def learn_from_media(self, sources: list[Any], goal: str = "", skill_name: str = "",
                               workcell: str = "") -> dict[str, Any]: ...
    async def aclose(self) -> None: ...


class FiniteMediaImporter:
    def __init__(self, *, settings: Any, resolvers: Mapping[str, MediaSourceResolver], decoder: MediaDecoder,
                 evidence: MediaEvidenceRepository, analyzer: GovernedDemonstrationAnalyzer,
                 aligner: FlowAligner, catalog_factory: Callable[[], AlignmentCatalog],
                 models: StructuredModelClient, cache: CacheManager, documents: MediaDocumentStore,
                 generator: SkillDocGenerator, index: Any, claims: set[str] | None = None,
                 primary_models: PrimaryModelClient | None = None) -> None:
        self.settings, self.resolvers, self.decoder = settings, resolvers, decoder
        self.evidence, self.analyzer, self.aligner = evidence, analyzer, aligner
        self.catalog_factory, self.models, self.cache = catalog_factory, models, cache
        self.primary_models = primary_models or (models if isinstance(models, PrimaryModelClient) else None)
        self.documents, self.index = documents, index
        self._publisher = MediaDraftPublisher(evidence=evidence, documents=documents, generator=generator,
                                             index=index, stage=self._stage, check_consent=self._check_consent)
        self.limits = MediaImportLimits.from_settings(settings)
        self._claims = claims if claims is not None else set()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

    async def aclose(self) -> None:
        self._closed = True
        tasks = tuple(task for task in self._tasks if task is not asyncio.current_task())
        for task in tasks:
            task.cancel()
        if tasks:
            async def settle_imports() -> None:
                await asyncio.gather(*tasks, return_exceptions=True)
            await _settle_task(asyncio.create_task(settle_imports()))

    async def _stage(self, stage: str) -> None:
        # One line per stage: the daemon log then shows where an import's time went.
        logger.info("Media import stage: %s", stage)
        context = current_tool_context()
        notify = getattr(context, "report_progress", None)
        if notify is not None:
            await notify(stage)

    async def _pin_primary(self, stack: AsyncExitStack, budget: MediaAnalysisBudget) -> tuple[dict[str, ServiceHandle], str]:
        if self.primary_models is None:
            return {}, "Configure the primary multimodal LLM before visual learning"
        try:
            operation = await self.primary_models.acquire_primary_operation(
                (UNDERSTANDING_TASK, COMPOSITION_TASK, ALIGNMENT_TASK), limits=self.limits,
                charge_request=budget.charge_request)
            stack.push_async_callback(operation.aclose)
            self._primary_operation = operation
            return {task: operation.handle(task) for task in (UNDERSTANDING_TASK, COMPOSITION_TASK, ALIGNMENT_TASK)}, ""
        except ServiceError as exc:
            if not advisory_analysis_failure(exc):
                raise
            return {}, str(exc)

    async def _check_consent(self) -> None:
        check = getattr(self.analyzer.consultation, "check_learning_consent", None)
        if check is not None:
            await check()

    @staticmethod
    def _owned_sources(metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Read declared provenance of both the current and legacy metadata shapes."""
        sources = metadata.get("media_sources") or [{"source_digest": metadata.get("media_source_digest"),
            "source_interval": metadata.get("media_source_interval"),
            "analysis_revision": metadata.get("media_analysis_revision")}]
        if not isinstance(sources, (list, tuple)) or any(not isinstance(item, dict) for item in sources):
            return []
        return [item for item in sources if isinstance(item.get("source_digest"), str) and item["source_digest"]]

    async def _comparisons(self, *, source_basis: str, scope: RecordScope, goal: str, revision: str,
                           skill_name: str, understanding: DemonstrationUnderstanding | None = None,
                           source_digests: frozenset[str] = frozenset()
                           ) -> tuple[tuple[ComparedSkillEvidence, ...], str]:
        # A deleted document is coverage the user withdrew; it cannot absorb a new lesson.
        archived = self.index.archived_names()
        documents = [doc for doc in await asyncio.to_thread(self.documents.load_all) if doc.name not in archived]
        # Explicit identity is authoritative; titles and goals are not replacement criteria.
        candidates = [doc for doc in documents if skill_name and skill_name in {
            doc.name, str(leapflow_metadata(doc.metadata).get("skill_id", ""))}]
        if len(candidates) > 1:
            raise MediaSourceError("target_ambiguous", "Select one exact skill identity for correction")
        selected = candidates[0] if candidates else None
        if understanding and not skill_name:
            refs = {ref for lesson in understanding.selected_lessons() for ref in lesson.existing_skill_refs}
            semantic = [doc for doc in documents if any(ref.startswith(
                f"skill:{leapflow_metadata(doc.metadata).get('skill_id') or doc.name}:") for ref in refs)]
            if len(semantic) == 1:
                selected = semantic[0]
        def own_import(doc: SkillDocument) -> bool:
            owned = leapflow_metadata(doc.metadata)
            sources = self._owned_sources(owned)
            if not sources:
                return False
            return (owned.get("media_owner_digest") == hashlib.sha256(canonical(asdict(scope)).encode()).hexdigest()
                    and (owned.get("media_goal_digest") == hashlib.sha256(goal.encode()).hexdigest()
                         if "media_goal_digest" in owned else owned.get("media_goal") == goal)
                    and all(item.get("analysis_revision") == revision for item in sources)
                    and self._source_basis(sources) == source_basis)
        owned_names = {doc.name for doc in documents if own_import(doc)
                       and await self._publisher.owns_publication(doc, scope=scope)}
        target = selected if selected is not None and selected.name not in owned_names else None
        # Before visual understanding, only an explicit goal can guide recall.
        # Afterwards include actual task/lesson meaning, not source names or actors.
        query = goal
        if understanding:
            query = " ".join((goal, understanding.summary, *(claim.text for claim in understanding.task_candidates),
                *(text for lesson in understanding.lessons for text in (
                    lesson.description, *lesson.procedure, *lesson.preconditions, *lesson.postconditions))))
        ordered = ([target] if target else []) + rank_skill_documents(query,
            [doc for doc in documents if doc is not target and doc.name not in owned_names])
        compared = []
        for doc in ordered:
            if len(compared) >= self.limits.max_compared_skills:
                break
            text = canonical({"name": doc.name, "goal": doc.goal, "description": doc.description,
                "instructions": doc.instructions, "preconditions": doc.preconditions, "postconditions": doc.postconditions})
            if len(text) > self.limits.max_manifest_bytes // self.limits.max_compared_skills:
                if doc is target:
                    raise MediaSourceError("comparison_budget", "The selected skill exceeds the bounded comparison; narrow its evidence scope")
                continue
            content = await asyncio.to_thread(self.documents.read_content, doc.name)
            snapshot = SkillDocParser().parse(content)
            if snapshot != doc:
                raise MediaSourceError("artifact_changed", "A compared skill changed during disclosure; retry its current revision")
            owned = leapflow_metadata(snapshot.metadata)
            digest_doc = hashlib.sha256(content.encode()).hexdigest()
            ref = f"skill:{owned.get('skill_id') or doc.name}:{owned.get('revision', 1)}:{digest_doc}"
            same_source = bool(source_digests) and {
                item["source_digest"] for item in self._owned_sources(owned)} == set(source_digests)
            if same_source:
                text = ("This revision was learned from this exact admitted recording (same source digest); it cannot "
                        "describe a different procedure for this footage. Judge coverage, reinforcement or contradiction, "
                        "not novelty by title. " + text)
            compared.append(ComparedSkillEvidence(ref, text, same_source))
        return tuple(compared), compared[0].reference if target else ""

    @staticmethod
    def _source_basis(sources: list[dict[str, Any]]) -> str:
        return canonical(sorted({canonical({"source_digest": item.get("source_digest"),
            "source_interval": item.get("source_interval")}) for item in sources}))

    async def _resolve(self, source: MediaSource, *, scope: RecordScope, acquisition: ActiveCallBudget,
                       remaining_bytes: int, remaining_duration: float) -> tuple[AcquiredMedia, MediaMetadata]:
        if remaining_bytes <= 0 or remaining_duration <= 0:
            raise MediaSourceError("source_budget", "Combined sources exhausted the finite import budget")
        source_limits = replace(self.limits, max_bytes=remaining_bytes)
        await self._stage("Resolving and admitting source")
        if source.kind == "retained":
            previous = await self.evidence.load(source.locator, scope=scope)
            content = await acquisition.run(self.evidence.read(previous, "source", max_bytes=remaining_bytes))
            media = AcquiredMedia(scope, "retained", previous.manifest.source_digest, previous.manifest.metadata.mime,
                                  content, previous.manifest.acquisition, source.interval or previous.manifest.source_interval)
        else:
            resolver = self.resolvers.get(source.kind)
            if resolver is None:
                raise MediaSourceError("unsupported_source", "No governed adapter is configured for this source")
            # The outer envelope charges total acquisition once; adapters receive
            # their own stage budget so nested work cannot double-charge it.
            try:
                media = await acquisition.run(resolver.resolve(source, scope=scope, limits=source_limits,
                    budget=ActiveCallBudget(acquisition.remaining)))
            except TimeoutError:
                raise MediaSourceError("source_timeout", "Source acquisition exceeded its active-work deadline", category="retrieval") from None
        self._validate_acquired(media, source=source, scope=scope, remaining_bytes=remaining_bytes)
        if source.kind == "retained":
            # The owned CAS read rechecks the exact bytes. Probe/decode validation already
            # belongs to this immutable source; a new goal is not a new video.
            metadata = previous.manifest.metadata
            interval = metadata.interval(media.interval, replace(self.limits, max_duration_s=remaining_duration))
            return replace(media, interval=interval), metadata
        async with temporary_media(self.cache, media.content, scope=scope, limits=self.limits,
                suffix=".mp4", metadata={"kind": "source", "historical": True}, budget=acquisition) as temporary:
            metadata = await self.decoder.probe(Path(temporary.path), limits=self.limits, budget=acquisition)
            interval = metadata.interval(media.interval, replace(self.limits, max_duration_s=remaining_duration))
            await self._stage("Validating the demonstration video")
            await self.decoder.validate(Path(temporary.path), limits=self.limits, budget=acquisition)
        return replace(media, interval=interval), metadata

    def _validate_acquired(self, media: AcquiredMedia, *, source: MediaSource,
                           scope: RecordScope, remaining_bytes: int) -> None:
        """Reject malformed adapter data before decoding, signal admission, or retention."""
        if (not isinstance(media, AcquiredMedia) or not isinstance(media.content, bytes)
                or media.scope != scope or not media.content or len(media.content) > remaining_bytes):
            raise MediaSourceError("source_budget", "Source adapter exceeded the caller's ownership/byte envelope")
        if (type(media.acquisition_bytes) is not int or media.acquisition_bytes < 0
                or media.acquisition_bytes and not len(media.content) <= media.acquisition_bytes <= remaining_bytes):
            raise MediaSourceError("source_budget", "Source adapter reported invalid or excessive acquisition bytes")
        if (media.source_kind != source.kind or hashlib.sha256(media.content).hexdigest() != media.content_digest
                or (media.interval is not None and not isinstance(media.interval, SourceInterval))
                or (source.interval is not None and media.interval != source.interval)
                or not isinstance(media.content_type, str) or len(media.content_type) > 256
                or any(ord(char) < 32 for char in media.content_type)):
            raise MediaSourceError("invalid_media", "Source adapter changed the selected source interval or integrity")
        if (not isinstance(media.acquisition, tuple) or not media.acquisition
                or len(media.acquisition) > int(getattr(self.settings, "web_max_redirects", 3)) * 2 + 2
                or any(not isinstance(fact, AcquisitionFact) for fact in media.acquisition)):
            raise MediaSourceError("invalid_media", "Source adapter must return bounded acquisition provenance")
        for fact in media.acquisition:
            if (any(not isinstance(value, str) or len(value) > maximum
                    or any(ord(char) < 32 for char in value)
                    for value, maximum in ((fact.locator, 8192), (fact.origin, 8192), (fact.category, 64)))
                    or not fact.locator or not fact.category
                    or type(fact.acquired_at) not in (int, float)
                    or not math.isfinite(fact.acquired_at) or fact.acquired_at <= 0):
                raise MediaSourceError("invalid_media", "Source adapter acquisition facts are malformed")
            try:
                if (fact.locator != redacted_locator(fact.locator)
                        or (fact.origin and fact.origin != redacted_locator(fact.origin).rstrip("/"))):
                    raise MediaSourceError("invalid_media", "Source adapter provenance must exclude URL credentials and query parameters")
            except (TypeError, ValueError):
                raise MediaSourceError("invalid_media", "Source adapter provenance is malformed") from None

    async def _admit(self, media: AcquiredMedia, metadata: MediaMetadata, *, source_basis: str, goal: str,
                     skill_name: str, handle: ServiceHandle | None, records: list[MediaCheckpoint],
                     claims: set[str]) -> tuple[MediaCheckpoint, tuple[ComparedSkillEvidence, ...]]:
        scope, interval = media.scope, media.interval
        revision = self.analyzer.revision(handle) if handle else "visual-understanding-unassessed"
        compared, target = await self._comparisons(source_basis=source_basis, scope=scope, goal=goal, revision=revision,
                                                  skill_name=skill_name, source_digests=frozenset({media.content_digest}))
        claim = hashlib.sha256(canonical([asdict(scope), media.content_digest, asdict(interval), goal, revision,
                                         target, [item.reference for item in compared]]).encode()).hexdigest()
        if claim in self._claims and claim not in claims:
            raise MediaSourceError("import_in_progress", "This exact owned demonstration is already being learned; await its result")
        self._claims.add(claim)
        claims.add(claim)
        record = await self.evidence.retain(media, metadata, goal=goal, analysis_revision=revision,
                                          target_skill_ref=target, compared_skill_refs=tuple(item.reference for item in compared))
        if all(item.trajectory_id != record.trajectory_id for item in records):
            records.append(record)
        return record, compared

    async def _acquire_sources(self, parsed: tuple[MediaSource, ...], *, scope: RecordScope,
                               acquisition: ActiveCallBudget, handle: ServiceHandle | None,
                               records: list[MediaCheckpoint], claims: set[str], goal: str,
                               skill_name: str) -> list[tuple[MediaCheckpoint, tuple[ComparedSkillEvidence, ...]]]:
        resolved: list[tuple[AcquiredMedia, MediaMetadata]] = []
        size, duration = 0, 0.0
        failure = None
        try:
            for source in parsed:
                media, metadata = await self._resolve(source, scope=scope, acquisition=acquisition,
                    remaining_bytes=self.limits.max_bytes - size, remaining_duration=self.limits.max_duration_s - duration)
                resolved.append((media, metadata))
                size += media.acquisition_bytes or len(media.content)
                duration += media.interval.end_s - media.interval.start_s
        except (MediaSourceError, ServiceError, TimeoutError, OSError) as exc:
            failure = exc
        # Completed acquisition is checkpointed even when a later source fails.
        # The complete source set, not a URL or one overlapping member, identifies
        # a repeated publication excluded from novelty comparisons.
        basis = self._source_basis([{"source_digest": media.content_digest, "source_interval": asdict(media.interval)}
                                    for media, _ in resolved])
        acquired = []
        for source, (media, metadata) in zip(parsed, resolved):
            previous = await self.evidence.load(source.locator, scope=scope) if source.kind == "retained" else None
            if (previous is not None and handle is None and previous.manifest.goal == goal
                    and previous.manifest.source_interval == media.interval):
                # Unavailable current models do not erase the caller-selected historical
                # checkpoint or silently create a replacement analysis of the same input.
                record, compared = previous, ()
                manifest = previous.manifest
                claim = hashlib.sha256(canonical([asdict(scope), manifest.source_digest, asdict(manifest.source_interval),
                    manifest.goal, manifest.analysis_revision, manifest.target_skill_ref, list(manifest.compared_skill_refs)]).encode()).hexdigest()
                if claim in self._claims and claim not in claims:
                    raise MediaSourceError("import_in_progress", "This owned demonstration is already being learned; await its result")
                self._claims.add(claim)
                claims.add(claim)
                if all(item.trajectory_id != record.trajectory_id for item in records):
                    records.append(record)
            else:
                record, compared = await self._admit(media, metadata, source_basis=basis, goal=goal, skill_name=skill_name,
                                                     handle=handle, records=records, claims=claims)
                provenance = json.loads(record.manifest.model_provenance_json or "{}")
                if (previous is not None
                        and previous.manifest.source_interval == record.manifest.source_interval
                        and previous.manifest.analysis_revision == record.manifest.analysis_revision
                        and previous.manifest.understanding_json and not record.manifest.understanding_json
                        and not (provenance.get("clarification_basis") or provenance.get("novelty_basis"))):
                    inspected = json.loads(previous.manifest.model_provenance_json or "{}").get("inspected_views", ())
                    labels = {view["label"] for view in inspected}
                    if labels:
                        baseline = parse_evidence(DemonstrationUnderstanding, previous.manifest.understanding_json)
                        lineage = {"trajectory_id": previous.trajectory_id,
                            "understanding_digest": baseline.content_digest()}
                        basis_kind = "clarification_basis" if previous.manifest.goal != goal else "novelty_basis"
                        if basis_kind == "novelty_basis":
                            lineage.update(manifest_digest=previous.manifest_ref.artifact_id,
                                compared_skill_refs=list(previous.manifest.compared_skill_refs))
                        provenance = {**provenance, basis_kind: lineage, "inspected_views": inspected}
                        record = await self.evidence.checkpoint(record, replace(record.manifest,
                            artifacts=tuple(item for item in previous.manifest.artifacts
                                            if item.kind == "source" or item.label in labels),
                            model_provenance_json=canonical(provenance),
                            limitations=previous.manifest.limitations), stage="materialized")
                        records[next(index for index, item in enumerate(records)
                                     if item.trajectory_id == record.trajectory_id)] = record
            if all(item.trajectory_id != record.trajectory_id for item, _ in acquired):
                acquired.append((record, compared))
        if failure:
            raise failure
        return acquired

    async def _recompare(self, records: list[MediaCheckpoint], index: int, *, source_basis: str, skill_name: str,
                         handle: ServiceHandle, budget: MediaAnalysisBudget, claims: set[str]) -> MediaCheckpoint:
        """Refine novelty only when visual task meaning retrieves different revisions.

        Both assessments remain immutable. The new identity reuses retained macro
        views and pins the original historical account; it cannot rewrite a skill.
        """
        record = records[index]
        understanding = parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
        if not understanding.lessons:
            return record
        compared, target = await self._comparisons(source_basis=source_basis, scope=record.manifest.scope,
            goal=record.manifest.goal, revision=record.manifest.analysis_revision, skill_name=skill_name,
            understanding=understanding, source_digests=frozenset({record.manifest.source_digest}))
        candidates = {item.reference for item in compared}
        decided = all(lesson.novelty != "unassessed" for lesson in understanding.selected_lessons())
        if (candidates == set(record.manifest.compared_skill_refs) and target == record.manifest.target_skill_ref
                and (decided or not candidates)):
            return record
        await self._stage("Comparing visually supported lessons to relevant existing skill revisions")
        consultation = self.analyzer.consultation
        if getattr(consultation, "learning_scope", None) is not None:
            consultation.learning_scope = {**consultation.learning_scope,
                "compared_skills": sorted(set(consultation.learning_scope.get("compared_skills", ())) |
                    {item.reference for item in compared})}
        manifest = record.manifest
        content = await budget.work.run(self.evidence.read(record, "source", max_bytes=self.limits.max_bytes))
        media = AcquiredMedia(manifest.scope, "retained", manifest.source_digest, manifest.metadata.mime,
                              content, manifest.acquisition, manifest.source_interval)
        claim = hashlib.sha256(canonical([asdict(media.scope), media.content_digest, asdict(media.interval),
            manifest.goal, manifest.analysis_revision, target, [item.reference for item in compared]]).encode()).hexdigest()
        if claim in self._claims and claim not in claims:
            raise MediaSourceError("import_in_progress", "This exact owned assessment is already being learned; await its result")
        self._claims.add(claim)
        claims.add(claim)
        current = await self.evidence.retain(media, manifest.metadata, goal=manifest.goal,
            analysis_revision=manifest.analysis_revision, target_skill_ref=target,
            compared_skill_refs=tuple(item.reference for item in compared))
        # Failure/cancellation must expose the new retained retry identity, not
        # the older assessment whose immutable comparison basis differs.
        records[index] = current
        if not current.manifest.understanding_json:
            inspected = json.loads(manifest.model_provenance_json or "{}").get("inspected_views", ())
            labels = {view["label"] for view in inspected}
            macro = tuple(item for item in manifest.artifacts if item.kind == "source" or
                (item.label in labels if labels else item.source_interval in understanding.inspected_intervals))
            provenance = json.loads(current.manifest.model_provenance_json or "{}")
            basis = {"trajectory_id": record.trajectory_id, "manifest_digest": record.manifest_ref.artifact_id,
                     "understanding_digest": understanding.content_digest(),
                     "compared_skill_refs": list(manifest.compared_skill_refs)}
            if provenance.get("novelty_basis", basis) != basis:
                raise MediaSourceError("evidence_changed", "Novelty refinement changed its retained historical basis")
            provenance["novelty_basis"] = basis
            provenance["inspected_views"] = list(inspected)
            current = await self.evidence.checkpoint(current, replace(current.manifest, artifacts=macro,
                model_provenance_json=canonical(provenance)), stage="materialized")
            records[index] = current
        try:
            current, _ = await self.analyzer.assess(current, handle=handle, budget=budget, compared_skills=compared,
                                                   prior_understanding=(understanding,))
        except (MediaSourceError, ServiceError, TimeoutError, OSError, ValueError) as exc:
            if not advisory_analysis_failure(exc):
                raise
            logger.warning("Novelty comparison remains unassessed; historical basis retained", exc_info=True)
            current = await self.evidence.load(current.trajectory_id, scope=manifest.scope)
            current = await self.evidence.checkpoint(current, replace(current.manifest,
                limitations=tuple(dict.fromkeys((*current.manifest.limitations,
                    "Novelty comparison unavailable; retry the retained evidence before publishing a duplicate")))), stage="comparison_unassessed")
        records[index] = current
        return current

    async def _match(self, record: MediaCheckpoint, *, workcell: str, handle: ServiceHandle,
                     budget: MediaAnalysisBudget, lesson_ids: tuple[str, ...] = ()) -> MediaCheckpoint:
        try:
            return await self._match_current(record, workcell=workcell, handle=handle, budget=budget, lesson_ids=lesson_ids)
        except (MediaSourceError, ServiceError, TimeoutError, OSError, ValueError) as exc:
            current = await self.evidence.load(record.trajectory_id, scope=record.manifest.scope)
            # Consent denial is not optional advice failure and may never be retried by another route.
            if not advisory_analysis_failure(exc):
                raise
            logger.warning("Optional correspondence remains unassessed", exc_info=True)
            return await invalidate_alignment(self.evidence, current,
                reason="Optional correspondence is unassessed; canonical learning remains available", stage="alignment_unassessed")

    async def _match_current(self, record: MediaCheckpoint, *, workcell: str, handle: ServiceHandle,
                             budget: MediaAnalysisBudget, lesson_ids: tuple[str, ...]) -> MediaCheckpoint:
        await self._stage("Inspecting relevant capabilities and matching selected flows")
        understanding = parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
        catalog = self.catalog_factory()
        selected_lessons = tuple(lesson for lesson in understanding.selected_lessons() if not lesson_ids or lesson.lesson_id in lesson_ids)
        query = replace(understanding, summary="; ".join(lesson.description for lesson in selected_lessons)) if lesson_ids else understanding
        topology = await catalog.snapshot(query, workcell=workcell, budget=budget)
        labels: tuple[str, ...] = ()
        questions: tuple[str, ...] = ()
        if record.manifest.alignment_json:
            previous = parse_evidence(FlowAlignment, record.manifest.alignment_json)
            context = DemonstrationAlignmentContract.parse_request(json.loads(record.manifest.alignment_context_json))
            if context.lesson_ids == lesson_ids:
                labels = tuple(item.label.removeprefix("historical_") for item in context.views
                               if item.label.startswith("historical_refinement_"))
                questions = context.refinement_questions
            eligible = {item.reference for item in topology.capabilities}
            previous_refs = {ref for match in previous.matches for ref in (*match.capability_chain, *match.required_observations)}
            if previous_refs <= eligible:
                topology = await catalog.expand(topology, tuple(sorted(previous_refs)), budget=budget)
        record = await self.aligner.align(record, topology=topology, handle=handle, budget=budget, lesson_ids=lesson_ids,
                                          refinement_labels=labels, refinement_questions=questions)
        alignment = parse_evidence(FlowAlignment, record.manifest.alignment_json)
        refs = tuple(sorted({ref for match in alignment.matches
                             for ref in (*match.capability_chain, *match.required_observations)}))
        selected = await catalog.expand(topology, refs, budget=budget)
        if selected != topology:
            record = await self.aligner.align(record, topology=selected, handle=handle, budget=budget, lesson_ids=lesson_ids,
                                              refinement_labels=labels, refinement_questions=questions)
        return await self._refine_matching(record, catalog=catalog, topology=selected, handle=handle,
                                           budget=budget, lesson_ids=lesson_ids, labels=labels, questions=questions)

    async def _refine_matching(self, record: MediaCheckpoint, *, catalog: AlignmentCatalog, topology: AlignmentTopology,
                               handle: ServiceHandle, budget: MediaAnalysisBudget, lesson_ids: tuple[str, ...],
                               labels: tuple[str, ...], questions: tuple[str, ...]) -> MediaCheckpoint:
        """Resolve model-selected decisive questions within the same finite operation."""
        live = ()
        attempted: set[str] = set()
        while True:
            alignment = parse_evidence(FlowAlignment, record.manifest.alignment_json)
            pending = tuple(item for item in (*alignment.historical_requests, *alignment.observation_requests)
                            if canonical(asdict(item)) not in attempted)
            if not pending:
                return record
            if budget.remaining_calls < handle.spec.limits.attempts or budget.work.remaining <= 0:
                reason = "Shared analysis budget exhausted; requested refinements remain unresolved"
                return await self.evidence.checkpoint(record, replace(record.manifest,
                    limitations=tuple(dict.fromkeys((*record.manifest.limitations, reason)))), stage="aligned")
            await self._stage("Refining decisive historical evidence and permitted live observations")
            context = DemonstrationAlignmentContract.parse_request(json.loads(record.manifest.alignment_context_json))
            image_slots = handle.spec.media.max_images - sum(item.kind == "image" and item.label in context.reinspected_labels
                for item in context.views) - len(live)
            video_slots = handle.spec.media.max_videos - sum(item.kind == "video" and item.label in context.reinspected_labels
                for item in context.views)
            baseline = record
            try:
                # One question per pass: the result decides whether another read
                # would still be useful, rather than blindly exhausting requests.
                item = pending[0]
                attempted.add(canonical(asdict(item)))
                if item in alignment.historical_requests:
                    record, refined = await self.analyzer.refine(record, item, handle=handle, budget=budget,
                                                                 image_slots=image_slots, video_slots=video_slots)
                    labels = tuple(dict.fromkeys((*labels, *refined)))
                else:
                    if image_slots <= 0:
                        raise MediaSourceError("analysis_budget", "Configured alignment has no remaining live-image capacity")
                    live = (*live, await catalog.observe(topology, item, budget=budget))
                questions = tuple(dict.fromkeys((*questions, item.question)))
                record = await self.aligner.align(record, topology=topology, handle=handle, budget=budget,
                    lesson_ids=lesson_ids, live_views=live, refinement_labels=labels, refinement_questions=questions)
            except (MediaSourceError, ServiceError, TimeoutError, OSError) as exc:
                if not advisory_analysis_failure(exc):
                    raise
                logger.warning("Optional correspondence refinement unavailable", exc_info=True)
                # No provider/tool fallback on refusal. A failed optional read
                # does not erase supported portable meaning or a saved artifact.
                record = await self.evidence.load(record.trajectory_id, scope=record.manifest.scope)
                reason = f"Refinement unavailable; retain the unresolved correspondence: {exc}"
                manifest = record.manifest
                previous = parse_evidence(FlowAlignment, baseline.manifest.alignment_json)
                if not previous.live_evidence_refs and previous.structural_digest == topology.content_digest():
                    # A failed optional refinement does not invalidate the current
                    # historical-only baseline, whose decisive gap remains unresolved.
                    manifest = replace(manifest, alignment_json=baseline.manifest.alignment_json,
                        alignment_context_json=baseline.manifest.alignment_context_json)
                return await self.evidence.checkpoint(record, replace(manifest,
                    limitations=tuple(dict.fromkeys((*manifest.limitations, reason)))), stage="aligned")

    async def _process(self, acquired: list[Any], records: list[MediaCheckpoint], *, handle: ServiceHandle | None,
                       handles: Mapping[str, ServiceHandle], budget: MediaAnalysisBudget, workcell: str,
                       skill_name: str, claims: set[str]) -> list[dict[str, Any]]:
        basis = self._source_basis([{"source_digest": record.manifest.source_digest,
                                    "source_interval": asdict(record.manifest.source_interval)} for record, _ in acquired])
        if handle is not None:
            budget.allocate_coarse(tuple(record for record, _ in acquired), handle)
        for index, (record, compared) in enumerate(acquired):
            if handle is not None:
                await self._stage("Understanding task meaning and assessing learning value")
                try:
                    record, _ = await self.analyzer.assess(record, handle=handle, budget=budget,
                        compared_skills=compared)
                except (MediaSourceError, ServiceError, TimeoutError, OSError, ValueError) as exc:
                    if not advisory_analysis_failure(exc):
                        raise
                    logger.warning("Visual understanding unavailable; admitted evidence retained", exc_info=True)
                    record = await self.evidence.load(record.trajectory_id, scope=record.manifest.scope)
                    record = await self.evidence.checkpoint(record, replace(record.manifest,
                        limitations=tuple(dict.fromkeys((*record.manifest.limitations,
                            "Visual understanding unavailable; retry the retained source: " + str(exc))))), stage="understanding_unassessed")
                records[index] = record
                if not record.manifest.understanding_json:
                    continue
                record = await self._recompare(records, index, source_basis=basis, skill_name=skill_name,
                                               handle=handle, budget=budget, claims=claims)
                records[index] = record
        if handle is None:
            for index, record in enumerate(records):
                if record.manifest.alignment_json:
                    records[index] = await invalidate_alignment(self.evidence, record,
                        reason="Primary multimodal admission is unavailable; retain historical meaning without current correspondence",
                        stage="alignment_unassessed")
            collection = await self._publisher.retained_collection(records, skill_name=skill_name)
            if collection is not None:
                return [collection]
            results = []
            for index, record in enumerate(records):
                record, result = await self._publisher.finish(record, skill_name=skill_name,
                    single_source=len(records) == 1)
                records[index] = record
                results.append(result)
            return results
        joint = None
        if len(records) > 1 and all(record.manifest.assessment_json and not record.manifest.target_skill_ref for record in records):
            composition_handle = handles.get(COMPOSITION_TASK)
            if composition_handle:
                await self._stage("Assessing joint contribution and selecting source lessons")
                try:
                    anchor, key, joint = await self.analyzer.compose(tuple(records), handle=composition_handle, budget=budget)
                except (MediaSourceError, ServiceError, TimeoutError, OSError, ValueError) as exc:
                    if not advisory_analysis_failure(exc):
                        raise
                    logger.warning("Joint selection remains unassessed; individual source meaning retained", exc_info=True)
                    return [{"status": "evidence_retained_unassessed", "sources": [assessment_preview(record) for record in records],
                        "next_step": "Retry the retained source collection to resolve joint ordering and contribution; no duplicate drafts were published"}]
                records[next(index for index, record in enumerate(records) if record.trajectory_id == anchor.trajectory_id)] = anchor
            else:
                return [{"status": "evidence_retained_unassessed", "sources": [assessment_preview(record) for record in records],
                         "next_step": "Qualify the primary model's composition contract to assess these sources jointly"}]
        selected = {}
        if joint is not None:
            for ref in joint.selected_lessons:
                selected.setdefault(ref.trajectory_id, []).append(ref.lesson_id)
        else:
            for record in records:
                report = json.loads(record.manifest.assessment_json or "{}")
                details = report.get("details", {})
                if report.get("decision") == LearnabilityDecision.LEARN.value and (details.get("generation_eligible") or details.get("procedural_contribution")):
                    selected[record.trajectory_id] = []
        if selected and workcell:
            try:
                alignment_handle = handles.get(ALIGNMENT_TASK)
                if alignment_handle is not None:
                    alignment_handle.check_admission()
            except (MediaSourceError, ServiceError, TimeoutError, OSError) as exc:
                if not advisory_analysis_failure(exc):
                    raise
                logger.warning("Optional alignment admission unavailable", exc_info=True)
                alignment_handle = None
                for index, record in enumerate(records):
                    if record.trajectory_id in selected:
                        records[index] = await invalidate_alignment(self.evidence, record,
                            reason="Alignment service admission is unavailable; revalidate correspondence before use",
                            stage="alignment_unassessed")
            for index, record in enumerate(records):
                if record.trajectory_id in selected:
                    if alignment_handle is None:
                        records[index] = await invalidate_alignment(self.evidence, record,
                            reason="Primary alignment admission is unavailable; correspondence is unassessed",
                            stage="alignment_unassessed")
                    else:
                        records[index] = await self._match(record, workcell=workcell, handle=alignment_handle, budget=budget,
                                                           lesson_ids=tuple(selected[record.trajectory_id]))
        if joint is not None:
            anchor = next(record for record in records if record.trajectory_id == anchor.trajectory_id)
            return [await self._publisher.finish_collection(records, anchor, key, joint, skill_name=skill_name)]
        results = []
        for index, record in enumerate(records):
            record, result = await self._publisher.finish(record, skill_name=skill_name, single_source=len(records) == 1)
            records[index] = record
            results.append(result)
        return results

    async def learn_from_media(self, sources: list[Any], goal: str = "", skill_name: str = "",
                               workcell: str = "") -> dict[str, Any]:
        records: list[MediaCheckpoint] = []
        claims: set[str] = set()
        task = asyncio.current_task()
        if task is not None:
            self._tasks.add(task)
        try:
            if self._closed:
                raise MediaSourceError("learning_unavailable", "Media learning was withdrawn; retry after it is enabled")
            if not isinstance(sources, (list, tuple)) or not 0 < len(sources) <= self.limits.max_sources:
                raise MediaSourceError("invalid_source", "Supply a bounded nonempty collection of local paths or HTTP(S) sources")
            if any(not isinstance(value, str) or len(value) > 4096 for value in (goal, skill_name, workcell)):
                raise MediaSourceError("invalid_request", "Goal, skill and workcell must be bounded text")
            if skill_name and not goal:
                targets = [doc for doc in await asyncio.to_thread(self.documents.load_all) if skill_name in {
                    doc.name, str(leapflow_metadata(doc.metadata).get("skill_id", ""))}]
                if len(targets) == 1:
                    metadata = leapflow_metadata(targets[0].metadata)
                    # A generated title/goal is not a new caller instruction on repeat.
                    if metadata.get("media_goal_digest") != hashlib.sha256(b"").hexdigest():
                        goal = targets[0].goal
            parsed = tuple(dict.fromkeys(MediaSource.parse(item) for item in sources))
            context = current_tool_context()
            scope = RecordScope(self.settings.profile, workspace_id_for_path(context.workspace_root) if context else "",
                                context.session_id if context else "")
            _caller(scope)
            budget = MediaAnalysisBudget(self.limits)
            acquisition = ActiveCallBudget(self.limits.acquisition_timeout_s)
            async with AsyncExitStack() as stack:
                handles, model_problem = await self._pin_primary(stack, budget)
                handle = handles.get(UNDERSTANDING_TASK)
                acquired = await self._acquire_sources(parsed, scope=scope, acquisition=acquisition, handle=handle,
                                                       records=records, claims=claims, goal=goal, skill_name=skill_name)
                if handle is not None:
                    consultation = self.analyzer.consultation
                    if hasattr(consultation, "learning_scope"):
                        consultation.learning_scope = {**asdict(scope), "purpose": "finite_demonstration_learning",
                            "configuration_revision": handle.spec.declaration()["configuration_revision"], "sources": sorted([
                                {"digest": item.manifest.source_digest, "interval": asdict(item.manifest.source_interval)}
                                for item, _ in acquired], key=canonical),
                            "workcell": workcell,
                            "compared_skills": sorted({item.reference for _, compared in acquired for item in compared}),
                            "bounds": {**asdict(self.limits), "max_frames_per_request": min(16, handle.spec.media.max_images),
                                "max_output_tokens": min(self.limits.max_output_tokens, handle.spec.limits.max_output_tokens)}}
                    await self._check_consent()
                    try:
                        qualified = await consultation.qualify_primary(self._primary_operation, budget)
                    except ServiceError as exc:
                        if not advisory_analysis_failure(exc):
                            raise
                        qualified = False
                        model_problem = str(exc)
                    if not qualified:
                        handle, handles = None, {}
                        model_problem = model_problem or "Primary image capability is unassessed or unsupported; qualify llm.supports_vision"
                results = await self._process(acquired, records, handle=handle, handles=handles, budget=budget,
                                              workcell=workcell, skill_name=skill_name, claims=claims)
                if model_problem:
                    for result in results:
                        result["next_step"] = model_problem
                if handle is not None:
                    handle.check_result_eligibility()
                await self._check_consent()
                completed = all(result.get("status") in {"draft_saved", "correction_accepted", "reinforcement_noop", "no_skill"} for result in results)
                return {"ok": True, "results": results, "operation_complete": completed,
                    "semantic_completeness": "complete" if completed and all(result.get("semantic_completeness") == "complete" or
                        result.get("status") in {"reinforcement_noop", "no_skill"} for result in results) else "partial",
                    "execution_readiness": "unassessed", "historical": True, "hardware_actuated": False}
        except asyncio.CancelledError:
            async def interrupt_owned() -> None:
                for record in records:
                    current = await self.evidence.load(record.trajectory_id, scope=record.manifest.scope)
                    await self.evidence.interrupt(current)
            await _settle_task(asyncio.create_task(interrupt_owned()))
            raise
        except (MediaSourceError, ServiceError, TimeoutError, OSError) as exc:
            codes = {TimeoutError: "analysis_budget", FileExistsError: "skill_conflict"}
            error = exc if isinstance(exc, MediaSourceError) else MediaSourceError(
                exc.failure.code if isinstance(exc, ServiceError) else codes.get(type(exc), "storage_unavailable"),
                str(exc) if isinstance(exc, ServiceError) else "Learning could not finish; inspect retained evidence and retry",
                category=exc.failure.category if isinstance(exc, ServiceError) else "capability_unavailable")
            latest = [await self.evidence.load(item.trajectory_id, scope=item.manifest.scope) for item in records]
            return {**error.to_result(), "results": [assessment_preview(item) for item in latest]}
        finally:
            self._claims.difference_update(claims)
            if task is not None:
                self._tasks.discard(task)
