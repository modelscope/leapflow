# Copyright (c) Alibaba, Inc. and its affiliates.
"""Owned historical evidence in existing artifacts and trajectory checkpoints.

A digest grants no access. Every read starts from an exact caller-owned retained
manifest: evidence a skill published follows that skill into the profile's later
sessions; anything unpublished stays owned by the session that retained it.
The trajectory header is the sole mutable publication pointer; each
manifest is immutable. No recorder, global signal delivery, or worker is used.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, replace
from typing import Any, Protocol, runtime_checkable

from leapflow.domain.demonstration import (
    DemonstrationUnderstanding, EvidenceLimits, SourceInterval, evidence_json,
    parse_evidence, validate_understanding,
)
from leapflow.domain.events import DEMONSTRATION_ASSESSED, DEMONSTRATION_IMPORTED, RecordAdmission, RecordScope, RecordSignalPort
from leapflow.domain.trajectory import Episode, SemanticAction, Trajectory
from leapflow.evolution.artifact_store import ArtifactRef, ContentAddressedArtifactStore
from leapflow.learning.media_source import AcquiredMedia, AcquisitionFact, MediaImportLimits, MediaSourceError, _approve, _caller
from leapflow.learning.task_artifact import TaskRevisionReader
from leapflow.perception.video.media import MediaMetadata
from leapflow.security.actions import ActionDescriptor, ActionEffect, ActionKind
from leapflow.monitor.signal_noise import SignalNoiseConfig, SignalNoiseGate
from leapflow.storage.trajectory_store import TrajectoryStore


@dataclass(frozen=True)
class RetainedMediaEvidence:
    label: str
    artifact: ArtifactRef
    source_interval: SourceInterval
    source_time_origin_s: float
    kind: str
    transformations: tuple[str, ...] = ()


@dataclass(frozen=True)
class MediaAnalysisManifest:
    trajectory_id: str
    scope: RecordScope
    source_digest: str
    source_interval: SourceInterval
    analysis_revision: str
    goal: str
    target_skill_ref: str
    compared_skill_refs: tuple[str, ...]
    acquisition: tuple[AcquisitionFact, ...]
    admission: RecordAdmission
    metadata: MediaMetadata
    artifacts: tuple[RetainedMediaEvidence, ...]
    retention_consented: bool = True
    understanding_json: str = ""
    assessment_json: str = ""
    alignment_json: str = ""
    result_json: str = ""
    limitations: tuple[str, ...] = ()
    model_provenance_json: str = ""
    alignment_context_json: str = ""
    collections_json: str = ""
    task_bindings_json: str = ""


@dataclass(frozen=True)
class MediaCheckpoint:
    trajectory_id: str
    run_id: str
    stage: str
    manifest: MediaAnalysisManifest
    manifest_ref: ArtifactRef

    def header(self) -> dict[str, Any]:
        return {"scope": asdict(self.manifest.scope), "run_id": self.run_id,
                "stage": self.stage, "manifest": self.manifest_ref.to_dict(), "retained": True}


@runtime_checkable
class MediaEvidenceRepository(Protocol):
    async def retain(self, media: AcquiredMedia, metadata: MediaMetadata, *, goal: str,
                     analysis_revision: str, target_skill_ref: str = "",
                     compared_skill_refs: tuple[str, ...] = ()) -> MediaCheckpoint: ...
    async def load(self, trajectory_id: str, *, scope: RecordScope) -> MediaCheckpoint: ...
    async def read(self, checkpoint: MediaCheckpoint, label: str, *, max_bytes: int) -> bytes: ...
    async def checkpoint(self, previous: MediaCheckpoint, manifest: MediaAnalysisManifest,
                         *, stage: str) -> MediaCheckpoint: ...
    async def retain_derived(self, previous: MediaCheckpoint, *, label: str, content: bytes,
                             interval: SourceInterval, origin_s: float, kind: str, mime: str,
                             transformations: tuple[str, ...] = ()) -> MediaCheckpoint: ...
    async def admit(self, event_type: str, value: dict[str, Any], *, scope: RecordScope,
                    dedup_key: str) -> RecordAdmission: ...
    async def interrupt(self, record: MediaCheckpoint) -> None: ...


async def invalidate_alignment(repository: MediaEvidenceRepository, record: MediaCheckpoint, *,
                               reason: str = "", stage: str = "alignment_pending") -> MediaCheckpoint:
    """Retain the prior immutable basis without presenting it as a current match."""
    if not record.manifest.alignment_json and not reason:
        return record
    provenance = json.loads(record.manifest.model_provenance_json or "{}")
    if record.manifest.alignment_json:
        provenance["previous_alignment_manifest"] = record.manifest_ref.to_dict()
    limitations = tuple(dict.fromkeys((*record.manifest.limitations, reason))) if reason else record.manifest.limitations
    return await repository.checkpoint(record, replace(record.manifest, alignment_json="", alignment_context_json="",
        model_provenance_json=json.dumps(provenance, sort_keys=True), limitations=limitations), stage=stage)


async def _settle_io(function: Any, *args: Any, **kwargs: Any) -> Any:
    """Cancellation cannot leave a disk mutation running after its owner returns."""
    return await _settle_task(asyncio.create_task(asyncio.to_thread(function, *args, **kwargs)))


async def _settle_task(task: asyncio.Task[Any]) -> Any:
    """Settle owned cleanup before propagating any repeated caller cancellation."""
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
        task.result()
        raise


def _same_owner(retained: dict[str, Any], scope: RecordScope, published: bool) -> bool:
    # A skill outlives the session and workspace that imported its video, so a frozen task's
    # evidence is owned by the profile; unpublished evidence stays session-owned.
    keys = ("profile_id",) if published else ("profile_id", "workspace_id", "session_id")
    return all(retained.get(key) == getattr(scope, key) for key in keys)


class OwnedMediaEvidence:
    def __init__(self, artifacts: ContentAddressedArtifactStore, trajectories: TrajectoryStore,
                 signals: RecordSignalPort, settings: Any, *, max_manifest_bytes: int = 524288,
                 revisions: TaskRevisionReader | None = None) -> None:
        self.artifacts = artifacts
        self.trajectories = trajectories
        self.signals = signals
        self.settings = settings
        self.max_manifest_bytes = max_manifest_bytes
        self.revisions = revisions
        self.limits = MediaImportLimits.from_settings(settings)

    def _scope(self, scope: RecordScope) -> None:
        _caller(scope)
        if scope.profile_id != self.settings.profile:
            raise MediaSourceError("missing_ownership", "Evidence belongs to another profile", category="privacy")

    @staticmethod
    def identity(media: AcquiredMedia, interval: SourceInterval, goal: str, revision: str,
                 target: str, compared: tuple[str, ...]) -> str:
        basis = [asdict(media.scope), media.content_digest, asdict(interval), goal, revision,
                 target, sorted(compared)]
        return "media-" + hashlib.sha256(json.dumps(basis, sort_keys=True, allow_nan=False).encode()).hexdigest()

    async def consent(self, scope: RecordScope, *, size: int) -> None:
        """Record retention in the active route; requested retention is policy-allowed and audited."""
        self._scope(scope)
        context = _caller(scope)
        await _approve(context, ActionDescriptor(
            kind=ActionKind.FILE_WRITE.value, effect=ActionEffect.WRITE.value,
            summary="Retain private demonstration evidence and its learning assessment",
            detail="Keep bounded media and analysis durably in this profile for explicit retry/review. "
                   "Evidence is private and unsyncable. Retention does not authorize model egress or hardware access.",
            resource=f"demonstration-evidence:{scope.profile_id}/{scope.workspace_id}/{scope.session_id}",
            session_id=scope.session_id, turn_id=context.task_id,
            metadata={"platform": "demonstration_evidence", "sensitivity_category": "cache_sensitive",
                      "bytes": size, "syncable": False, "historical": True, "retention_only": True},
        ))

    async def admit(self, event_type: str, value: dict[str, Any], *, scope: RecordScope,
                    dedup_key: str) -> RecordAdmission:
        self._scope(scope)
        payload = {"event_class": "record", "source": "historical_demonstration", "value": value,
                   "scope": asdict(scope), "sensitive": True, "syncable": False, "historical": True}
        receipt = await self.signals.admit_record(event_type, payload, scope=scope, dedup_key=dedup_key,
            noise_gate=SignalNoiseGate(SignalNoiseConfig.from_settings(self.settings)))
        if not isinstance(receipt, RecordAdmission) or not receipt.admitted:
            raise MediaSourceError("evidence_signal_refused", "Historical evidence was not admitted; no analysis is permitted",
                                   category="privacy")
        if (receipt.scope != scope or receipt.event_type != event_type
                or json.loads(receipt.payload_json).get("value") != value):
            raise MediaSourceError("evidence_signal_refused", "Admission changed or removed evidence provenance", category="privacy")
        return receipt

    async def retain(self, media: AcquiredMedia, metadata: MediaMetadata, *, goal: str,
                     analysis_revision: str, target_skill_ref: str = "",
                     compared_skill_refs: tuple[str, ...] = ()) -> MediaCheckpoint:
        self._scope(media.scope)
        if not media.content or hashlib.sha256(media.content).hexdigest() != media.content_digest:
            raise MediaSourceError("invalid_media", "Acquisition integrity is unavailable")
        interval = media.interval or SourceInterval(0, metadata.duration_s)
        if not SourceInterval(0, metadata.duration_s).contains(interval) or interval.start_s == interval.end_s:
            raise MediaSourceError("invalid_interval", "Selected interval is outside decoded source coverage")
        identity = self.identity(media, interval, goal, analysis_revision, target_skill_ref, compared_skill_refs)
        # Admission dedup never substitutes for durable, owner-qualified content identity.
        existing = await asyncio.to_thread(self.trajectories.load_trajectory, identity)
        if existing is not None:
            result = await self.load(identity, scope=media.scope)
            await self.consent(media.scope, size=len(media.content))
            return result
        receipt = await self.admit(DEMONSTRATION_IMPORTED,
            {"source_digest": media.content_digest, "source_kind": media.source_kind,
             "source_interval": asdict(interval), "modality": "video", "duration_s": metadata.duration_s,
             "size_bytes": len(media.content), "acquisition": [asdict(item) for item in media.acquisition]},
            scope=media.scope, dedup_key=identity)
        await self.consent(media.scope, size=len(media.content))
        run_id = uuid.uuid4().hex

        def persist() -> None:
            # Once retention is consented, settle source, manifest and ownership
            # together so cancellation cannot strand bytes without a retry identity.
            ref = self.artifacts.put_bytes(media.content, media_type=metadata.mime, privacy_class="private")
            manifest = MediaAnalysisManifest(identity, media.scope, media.content_digest, interval, analysis_revision,
                goal, target_skill_ref, compared_skill_refs, media.acquisition, receipt, metadata,
                (RetainedMediaEvidence("source", ref, SourceInterval(0, metadata.duration_s), 0, "source"),))
            record = MediaCheckpoint(identity, run_id, "admitted", manifest, self._put_manifest(manifest))
            traj = Trajectory(trajectory_id=identity, user_id=media.scope.profile_id, start_time=time.time(),
                              metadata={"demonstration_import": record.header()})
            self.trajectories.reserve_media_trajectory(traj)

        try:
            await _settle_io(persist)
            return await self.load(identity, scope=media.scope)
        except asyncio.CancelledError:
            async def interrupt_owned() -> None:
                record = await self.load(identity, scope=media.scope)
                if record.run_id == run_id and record.stage == "admitted":
                    await self.interrupt(record)
            await _settle_task(asyncio.create_task(interrupt_owned()))
            raise

    def _put_manifest(self, manifest: MediaAnalysisManifest) -> ArtifactRef:
        from leapflow.domain.task import TaskSpec

        for entry in json.loads(manifest.task_bindings_json or "{}").values():
            task = TaskSpec.parse(entry["task"])
            self.artifacts.put_bytes(task.canonical_bytes(), media_type="application/json", privacy_class="private")
        encoded = evidence_json(manifest).encode()
        if len(encoded) > self.max_manifest_bytes:
            raise MediaSourceError("evidence_budget_exceeded", "Analysis manifest exceeds its configured byte budget")
        return self.artifacts.put_bytes(encoded, media_type="application/json", privacy_class="private")

    async def _write_manifest(self, manifest: MediaAnalysisManifest) -> ArtifactRef:
        return await _settle_io(self._put_manifest, manifest)

    async def load(self, trajectory_id: str, *, scope: RecordScope, published: bool = False) -> MediaCheckpoint:
        self._scope(scope)
        trajectory = await asyncio.to_thread(self.trajectories.load_trajectory, trajectory_id)
        header = trajectory.metadata.get("demonstration_import", {}) if trajectory else {}
        if (not header or not isinstance(header.get("scope"), dict)
                or not _same_owner(header["scope"], scope, published) or not header.get("retained")):
            raise MediaSourceError("evidence_unavailable", "No retained evidence is available in this caller's scope", category="privacy")
        try:
            ref = _artifact_ref(header["manifest"])
            content = await asyncio.to_thread(self.artifacts.get_bytes, ref, max_bytes=self.max_manifest_bytes)
            manifest = parse_evidence(MediaAnalysisManifest, content.decode(), limits=EvidenceLimits(
                max_bytes=self.max_manifest_bytes, max_text_chars=self.max_manifest_bytes))
            if (not all(_same_owner(asdict(owned), scope, published) for owned in (manifest.scope, manifest.admission.scope))
                    or manifest.trajectory_id != trajectory_id or not manifest.retention_consented
                    or not manifest.admission.admitted):
                raise ValueError("Manifest ownership/retention mismatch")
        except (ValueError, OSError, RuntimeError) as exc:
            raise MediaSourceError("evidence_unavailable", "Retained manifest is missing, invalid, or inaccessible") from exc
        return MediaCheckpoint(trajectory_id, header["run_id"], header["stage"], manifest, ref)

    async def read(self, checkpoint: MediaCheckpoint, label: str, *, max_bytes: int,
                  caller: RecordScope | None = None) -> bytes:
        # ``caller`` reads a published checkpoint from a later session of the same profile.
        owner = caller or checkpoint.manifest.scope
        self._scope(owner)
        current = await self.load(checkpoint.trajectory_id, scope=owner, published=caller is not None)
        if current.manifest_ref != checkpoint.manifest_ref:
            raise MediaSourceError("evidence_changed", "Evidence checkpoint changed; reload before dereferencing")
        selected = [item for item in current.manifest.artifacts if item.label == label]
        if len(selected) != 1:
            raise MediaSourceError("evidence_unavailable", "Requested evidence is not in the retained manifest")
        try:
            return await asyncio.to_thread(self.artifacts.get_bytes, selected[0].artifact, max_bytes=max_bytes)
        except (ValueError, OSError, RuntimeError) as exc:
            raise MediaSourceError("evidence_unavailable", "Retained media is missing or fails integrity/budget checks") from exc

    async def checkpoint(self, previous: MediaCheckpoint, manifest: MediaAnalysisManifest,
                         *, stage: str) -> MediaCheckpoint:
        self._scope(previous.manifest.scope)
        fixed = ("trajectory_id", "scope", "source_digest", "source_interval", "analysis_revision",
                 "goal", "target_skill_ref", "compared_skill_refs", "admission", "metadata", "acquisition", "retention_consented")
        if any(getattr(previous.manifest, key) != getattr(manifest, key) for key in fixed):
            raise MediaSourceError("evidence_changed", "Checkpoint cannot replace admitted source/analysis identity")
        for key in ("understanding_json", "assessment_json"):
            if getattr(previous.manifest, key) and getattr(previous.manifest, key) != getattr(manifest, key):
                raise MediaSourceError("evidence_changed", "Historical understanding/assessment requires a new analysis identity")
        try:
            old_provenance = json.loads(previous.manifest.model_provenance_json or "{}")
            provenance = json.loads(manifest.model_provenance_json or "{}")
            if not isinstance(old_provenance, dict) or not isinstance(provenance, dict):
                raise ValueError("Model provenance must be a bounded object")
            if any(key in old_provenance and old_provenance[key] != provenance.get(key)
                   for key in ("novelty_basis", "prior_understanding_digest", "clarification_basis")):
                raise ValueError("Novelty refinement cannot replace its retained historical lineage")
        except (TypeError, ValueError) as exc:
            raise MediaSourceError("evidence_changed", "Model provenance/novelty lineage is invalid or changed") from exc
        if len({item.label for item in manifest.artifacts}) != len(manifest.artifacts):
            raise MediaSourceError("evidence_changed", "Evidence labels must be unique")
        if not set(previous.manifest.artifacts) <= set(manifest.artifacts):
            raise MediaSourceError("evidence_changed", "Checkpoint cannot silently remove or replace retained evidence")
        if manifest.understanding_json:
            understanding = parse_evidence(DemonstrationUnderstanding, manifest.understanding_json)
            validate_understanding(understanding, source_digest=manifest.source_digest, source_interval=manifest.source_interval,
                evidence_refs=tuple(item.artifact.artifact_id for item in manifest.artifacts if item.kind != "source"),
                compared_skill_refs=manifest.compared_skill_refs,
                evidence_intervals=tuple((item.artifact.artifact_id, item.source_interval)
                                         for item in manifest.artifacts if item.kind != "source"))
        if manifest.alignment_json:
            from leapflow.domain.demonstration import FlowAlignment
            from leapflow.learning.flow_alignment import DemonstrationAlignmentContract, validate_alignment

            request = DemonstrationAlignmentContract.parse_request(json.loads(manifest.alignment_context_json))
            if request.understanding != parse_evidence(DemonstrationUnderstanding, manifest.understanding_json):
                raise MediaSourceError("evidence_changed", "Alignment context changed historical understanding")
            validate_alignment(request, parse_evidence(FlowAlignment, manifest.alignment_json))
        await self._validate_task_bindings(previous.manifest, manifest)
        self._validate_contribution(previous.manifest, manifest)
        if manifest.collections_json or previous.manifest.collections_json:
            self._validate_collections(previous.manifest, manifest)
        episodes = _semantic_episodes(manifest) if manifest.understanding_json else ()
        ref = await self._write_manifest(manifest)
        result = replace(previous, stage=stage, manifest=manifest, manifest_ref=ref)
        try:
            committed = await _settle_io(self.trajectories.checkpoint_media_trajectory, previous.trajectory_id,
                                         expected=previous.header(), checkpoint=result.header(), episodes=episodes)
        except asyncio.CancelledError:
            await self.interrupt(result)
            raise
        if not committed:
            raise MediaSourceError("evidence_changed", "A concurrent import changed this checkpoint; reload or retry")
        return result

    async def _validate_task_bindings(self, previous: MediaAnalysisManifest, manifest: MediaAnalysisManifest) -> None:
        from leapflow.domain.task import TaskSpec

        try:
            old = json.loads(previous.task_bindings_json or "{}")
            bindings = json.loads(manifest.task_bindings_json or "{}")
            if not isinstance(bindings, dict) or any(bindings.get(key) != value for key, value in old.items()):
                raise ValueError("Publication bindings are immutable")
            for digest, entry in bindings.items():
                task = TaskSpec.parse(entry["task"])
                if digest != task.content_digest() or set(entry["references"]) != {ref.ref_id for ref in task.references}:
                    raise ValueError("Publication identity/references differ")
                for ref in task.references:
                    binding = entry["references"][ref.ref_id]
                    owned = manifest if binding["trajectory_id"] == manifest.trajectory_id else (
                        await self.load(binding["trajectory_id"], scope=manifest.scope)).manifest
                    source = next(item for item in task.sources if item.alias == ref.source_alias)
                    views = [item for item in owned.artifacts if item.label == binding["label"]]
                    if (owned.source_digest != source.sha256 or len(views) != 1
                            or views[0].artifact.digest != ref.sha256 or views[0].source_interval != ref.interval
                            or binding["sha256"] != ref.sha256 or binding["interval"] != asdict(ref.interval)):
                        raise ValueError("Reference differs from admitted owned bytes")
        except (ValueError, TypeError, KeyError, StopIteration) as exc:
            raise MediaSourceError("evidence_changed", "Task publication bindings are invalid or changed") from exc

    async def read_task_references(self, task: Any, *, scope: RecordScope,
                                   trajectory_refs: tuple[str, ...], subtask_id: str,
                                   reference_ids: tuple[str, ...], max_bytes: int) -> tuple[dict[str, Any], ...]:
        """Resolve only caller-owned frozen logical handles; this grants no egress."""
        from leapflow.cache.manager import CacheManager

        self._scope(scope)
        task.canonical_bytes()
        node = next((item for item in task.subtasks if item.subtask_id == subtask_id), None)
        if (node is None or not reference_ids or len(set(reference_ids)) != len(reference_ids)
                or len(reference_ids) > 4 or not 0 < max_bytes <= self.limits.max_frame_bytes * 4):
            raise MediaSourceError("invalid_request", "Choose a valid subtask and at most four bounded references")
        allowed = set(node.evidence_refs)
        for transition in task.reference_trajectory.transitions:
            if transition.transition.transition_id in node.transition_ids:
                allowed.update(transition.transition.evidence_refs)
        if not set(reference_ids) <= allowed:
            raise MediaSourceError("evidence_unavailable", "References are not associated with the requested subtask")
        publications = (task,)
        if isinstance(self.revisions, TaskRevisionReader):
            publications += await asyncio.to_thread(self.revisions.task_reference_lineage, task, scope=scope)
        receipt = None
        for identity in trajectory_refs[:self.limits.max_sources]:
            checkpoint = await self.load(identity, scope=scope, published=True)
            bindings = json.loads(checkpoint.manifest.task_bindings_json or "{}")
            for publication in publications:
                if publication.sources != task.sources or publication.references != task.references:
                    continue
                candidate = bindings.get(publication.content_digest())
                if candidate and candidate["task"].encode() == publication.canonical_bytes():
                    receipt = candidate
                    break
            if receipt:
                break
        if receipt is None:
            raise MediaSourceError("evidence_unavailable", "No exact task publication in this caller's scope; re-admit the source")
        cache = CacheManager(self.settings.profile_layout.cache, profile_id=self.settings.profile)
        entries = []
        result = []
        remaining = max_bytes

        async def materialize() -> None:
            nonlocal remaining
            for identity in reference_ids:
                ref = next(item for item in task.references if item.ref_id == identity)
                binding = receipt["references"][identity]
                owned = await self.load(binding["trajectory_id"], scope=scope, published=True)
                view = next(item for item in owned.manifest.artifacts if item.label == binding["label"])
                if view.artifact.digest != ref.sha256 or view.source_interval != ref.interval:
                    raise MediaSourceError("evidence_changed", "Historical reference binding no longer matches")
                content = await self.read(owned, binding["label"], max_bytes=remaining, caller=scope)
                remaining -= len(content)
                metadata = {"task_digest": task.content_digest(), "ref_id": identity,
                    "trajectory_id": owned.trajectory_id, "label": binding["label"]}

                def persist() -> Any:
                    entry = cache.persist_session_content(content,
                        workspace_id=scope.workspace_id, session_id=scope.session_id, category="media_learning",
                        source="demonstration", suffix=".jpg" if ref.kind == "image" else ".mp4",
                        expires_at=time.time() + self.limits.temporary_ttl_s,
                        monotonic_deadline=time.monotonic() + self.limits.temporary_ttl_s,
                        max_session_bytes=self.limits.max_bytes,
                        metadata={"task_reference": metadata, "record": {"value": {"historical": True,
                            "kind": ref.kind, "task_digest": task.content_digest(), "source_pts": asdict(ref.interval)}}})
                    # Capture ownership in the worker before a cancelled await can lose its result.
                    entries.append(entry)
                    return entry

                entry = await _settle_io(persist)
                result.append({"ref_id": identity, "historical": True, "task_digest": task.content_digest(),
                    "source_alias": ref.source_alias, "source_pts": asdict(ref.interval), "sha256": ref.sha256,
                    "transformations": list(ref.transformations), "mime": view.artifact.media_type,
                    "artifact_id": entry.entry_id, "egress_authorized": False,
                    "size_bytes": len(content), "monotonic_deadline": entry.metadata["_monotonic_deadline"],
                    # Image bytes for the calling tool's view channel; the tool never returns them as text.
                    "_frame": content if ref.kind == "image" else None})

        def discard() -> None:
            import logging

            for entry in reversed(entries):
                try:
                    cache.discard_session_content(entry)
                except (OSError, ValueError):
                    logging.getLogger(__name__).warning("Historical reference cleanup failed; TTL still applies", exc_info=True)

        completed = False
        try:
            await materialize()
            references = tuple(result)
            completed = True
            return references
        finally:
            if not completed:
                await _settle_io(discard)

    async def verify_task_reference(self, task: Any, entry: Any, *, scope: RecordScope) -> None:
        """Revalidate admitted source ownership/retention at consultation time, not just cache TTL."""
        self._scope(scope)
        binding = entry.metadata.get("task_reference")
        if (not isinstance(binding, dict) or binding.get("task_digest") != task.content_digest()
                or entry.profile_id != scope.profile_id or entry.workspace_id != scope.workspace_id
                or entry.session_id != scope.session_id):
            raise MediaSourceError("evidence_unavailable", "Historical cache handle differs from this frozen task/caller")
        ref = next((item for item in task.references if item.ref_id == binding.get("ref_id")), None)
        if ref is None:
            raise MediaSourceError("evidence_unavailable", "Historical cache handle is not a frozen logical reference")
        owned = await self.load(binding.get("trajectory_id", ""), scope=scope, published=True)
        view = next((item for item in owned.manifest.artifacts if item.label == binding.get("label")), None)
        source = next(item for item in task.sources if item.alias == ref.source_alias)
        if (view is None or owned.manifest.source_digest != source.sha256 or view.artifact.digest != ref.sha256
                or view.source_interval != ref.interval or (view.transformations and view.transformations != ref.transformations)
                or entry.content_hash != ref.sha256):
            raise MediaSourceError("evidence_changed", "Historical source or derivative binding changed")

    @staticmethod
    def _validate_contribution(previous: MediaAnalysisManifest, manifest: MediaAnalysisManifest) -> None:
        """The review-queue handoff cannot replace its owned evidence or frozen proposal."""
        from leapflow.llm.services.protocol import canonical

        try:
            old = json.loads(previous.result_json or "{}").get("contribution")
            pending = json.loads(manifest.result_json or "{}").get("contribution")
            if old and old != pending:
                raise ValueError("Contribution receipt cannot be removed or changed")
            if not pending:
                return
            understanding = parse_evidence(DemonstrationUnderstanding, manifest.understanding_json)
            changes = pending["proposed_changes"]
            expected = {"scope": asdict(manifest.scope), "trajectory_id": manifest.trajectory_id,
                "source_digest": manifest.source_digest, "source_interval": asdict(manifest.source_interval),
                "understanding_digest": understanding.content_digest(), "analysis_revision": manifest.analysis_revision,
                "lesson_ids": list(understanding.selected_lesson_ids), "target_skill_ref": manifest.target_skill_ref}
            identity = hashlib.sha256(canonical([asdict(manifest.scope), manifest.trajectory_id,
                                                manifest.target_skill_ref, "media-contribution-1"]).encode()).hexdigest()
            reinforcement = changes.get("contribution_kind") == "reinforcement"
            if reinforcement:
                lessons = understanding.selected_lessons()
                if (not lessons or changes.get("proposed_document") != "" or "proposed_task" in changes
                        or any(not lesson.evidence_sufficient or lesson.novelty not in {"covered", "reinforces"}
                               or manifest.target_skill_ref not in lesson.existing_skill_refs for lesson in lessons)):
                    raise ValueError("Reinforcement must be verified semantic no-change without a proposed mutation")
            if (pending["suggestion_id"] != identity
                    or pending["status"] != ("approved" if reinforcement else "pending")
                    or pending["suggestion_type"] != "media_contribution"
                    or pending["source_trajectory_id"] != manifest.trajectory_id
                    or changes["media_evidence"] != expected
                    or changes["base_document_digest"] != manifest.target_skill_ref.rsplit(":", 1)[-1]
                    or json.loads(manifest.assessment_json)["details"]["result_branch"] != "evidence_for_existing_skill"):
                raise ValueError("Contribution changed its selected skill/evidence identity")
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise MediaSourceError("evidence_changed", "Contribution receipt is invalid or changed; reload owned evidence") from exc

    @staticmethod
    def _validate_collections(previous: MediaAnalysisManifest, manifest: MediaAnalysisManifest) -> None:
        from leapflow.learning.media_contract import DemonstrationCompositionContract
        from leapflow.llm.services.protocol import canonical

        try:
            collections = json.loads(manifest.collections_json or "{}")
            old = json.loads(previous.collections_json or "{}")
            if not isinstance(collections, dict) or not old.keys() <= collections.keys():
                raise ValueError("Collection receipts cannot be removed")
            contract = DemonstrationCompositionContract()
            for key, entry in collections.items():
                if not isinstance(entry, dict) or not {"request", "assessment", "provenance"} <= entry.keys():
                    raise ValueError("Collection receipt is incomplete")
                if key != hashlib.sha256(canonical([asdict(manifest.scope), entry["request"]]).encode()).hexdigest():
                    raise ValueError("Collection receipt changed its owned identity")
                contract.validate_input(entry["request"])
                contract.validate_result(entry["request"], entry["assessment"])
                if any(field in old.get(key, {}) and old[key][field] != entry.get(field)
                       for field in ("request", "assessment", "provenance", "admission", "publication")):
                    raise ValueError("Collection assessment/publication requires a new identity")
                if entry.get("admission"):
                    receipt = parse_evidence(RecordAdmission, entry["admission"])
                    value = json.loads(receipt.payload_json).get("value", {})
                    if (not receipt.admitted or receipt.scope != manifest.scope or receipt.event_type != DEMONSTRATION_ASSESSED
                            or value.get("collection_digest") != key or value.get("decision") != entry["assessment"]["decision"]
                            or value.get("assessment_digest") != hashlib.sha256(canonical(entry["assessment"]).encode()).hexdigest()):
                        raise ValueError("Joint assessment lacks its exact owned admission receipt")
                old_skill = old.get(key, {}).get("result", {}).get("skill")
                if old_skill and old_skill != entry.get("result", {}).get("skill"):
                    raise ValueError("Binding refresh cannot replace the published skill identity")
                sources = contract.parse_request(entry["request"]).sources
                own = [source for source in sources if source.trajectory_id == manifest.trajectory_id]
                if len(own) != 1 or own[0].understanding != parse_evidence(DemonstrationUnderstanding, manifest.understanding_json):
                    raise ValueError("Collection receipt changed its owning source understanding")
        except (ValueError, TypeError, KeyError) as exc:
            raise MediaSourceError("evidence_changed", "Collection receipt is invalid or changed; reload owned evidence") from exc

    async def retain_derived(self, previous: MediaCheckpoint, *, label: str, content: bytes,
                             interval: SourceInterval, origin_s: float, kind: str, mime: str,
                             transformations: tuple[str, ...] = ()) -> MediaCheckpoint:
        """Retain only bounded decoded historical views under the source consent."""
        self._scope(previous.manifest.scope)
        if (not content or not label or not previous.manifest.source_interval.contains(interval)
                or origin_s != interval.start_s or kind not in ("image", "video")
                or (kind == "image" and interval.start_s != interval.end_s)):
            raise MediaSourceError("invalid_media", "Derived evidence lacks valid source-time mapping")
        views = tuple(item for item in previous.manifest.artifacts if item.kind == kind)
        byte_cap = self.limits.max_frame_bytes if kind == "image" else self.limits.max_clip_bytes
        count_cap = self.limits.max_frames if kind == "image" else 4
        # A display derivative of a retained instant is not another decoded frame.
        # All derivative bytes still share the unchanged retained byte envelope.
        count = len({item.source_interval for item in views} | {interval}) if kind == "image" else len(views) + 1
        if (len(content) > byte_cap or count > count_cap
                or sum(item.artifact.size_bytes for item in views) + len(content) > byte_cap * count_cap
                or (kind == "video" and interval.end_s - interval.start_s > self.limits.max_clip_s)
                or any(item.label == label for item in previous.manifest.artifacts)):
            raise MediaSourceError("evidence_budget_exceeded", "Derived evidence exceeds retained view/byte limits or reuses a label")
        ref = await _settle_io(self.artifacts.put_bytes, content, media_type=mime, privacy_class="private")
        item = RetainedMediaEvidence(label, ref, interval, origin_s, kind, transformations)
        return await self.checkpoint(previous, replace(previous.manifest,
            artifacts=(*previous.manifest.artifacts, item)), stage="materialized")

    async def interrupt(self, record: MediaCheckpoint) -> None:
        """Keep completed evidence, but never call an interrupted operation complete."""
        self._scope(record.manifest.scope)
        await _settle_io(self.trajectories.checkpoint_media_trajectory, record.trajectory_id,
                        expected=record.header(), checkpoint=replace(record, stage="interrupted").header())


def _semantic_episodes(manifest: MediaAnalysisManifest) -> tuple[Episode, ...]:
    """Truthful zero-raw-step episodes, projected only from validated understanding."""
    understanding = parse_evidence(DemonstrationUnderstanding, manifest.understanding_json)
    result = []
    for lesson in understanding.selected_lessons():
        actions = [SemanticAction(action_name=transition.action.text, description=transition.effect.text,
            raw_action_range=(0, 0), confidence=understanding.evidence_confidence,
            parameters={"_source": "historical_demonstration", "source_digest": manifest.source_digest,
                "source_interval": asdict(transition.interval), "transition_id": transition.transition_id,
                "frame_refs": list(transition.evidence_refs), "roles": list(transition.roles),
                "before": [asdict(item) for item in transition.before],
                "after": [asdict(item) for item in transition.after],
                "action_basis": transition.action.basis, "effect_basis": transition.effect.basis,
                "ordering_after": list(transition.ordering_after), "uncertainties": list(transition.uncertainties),
                "preconditions": list(lesson.preconditions), "postconditions": list(lesson.postconditions),
                "understanding_digest": understanding.content_digest()})
            for transition in understanding.transitions if transition.transition_id in lesson.transition_ids]
        identity = hashlib.sha256((manifest.trajectory_id + understanding.content_digest() + lesson.lesson_id).encode()).hexdigest()
        result.append(Episode(episode_id="media-lesson-" + identity, trajectory_id=manifest.trajectory_id,
            start_idx=0, end_idx=0, inferred_goal=lesson.description, semantic_actions=actions,
            confidence=understanding.evidence_confidence))
    return tuple(result)


def _artifact_ref(value: dict[str, Any]) -> ArtifactRef:
    keys = ("digest", "size_bytes", "media_type", "privacy_class", "relative_path")
    if not isinstance(value, dict) or not set(keys) <= set(value):
        raise ValueError("Invalid artifact reference")
    if type(value["size_bytes"]) is not int or value["size_bytes"] < 1:
        raise ValueError("Invalid artifact size")
    if any(not isinstance(value[key], str) for key in keys if key != "size_bytes"):
        raise ValueError("Invalid artifact fields")
    return ArtifactRef(**{key: value[key] for key in keys})
