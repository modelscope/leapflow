# Copyright (c) Alibaba, Inc. and its affiliates.
"""Explicitly accepted document evolution, using the existing suggestion journal.

Old/new bytes live in the immutable profile artifact store. The suggestion's
acceptance receipt is written before publication; startup reconciles only accepted
receipts. Directory locks serialize profile writers without another queue/store.
"""
from __future__ import annotations

import hashlib
import logging
import time
import uuid
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any, Mapping

from leapflow.learning.document import (
    SkillDocParser, SkillDocRenderer, SkillDocument, canonical_metadata, declared_tool_dependencies, leapflow_metadata,
)
from leapflow.storage.skill_library import SkillUpdateSuggestion, StoredSkill
from leapflow.learning.task_artifact import project_task, validate_pair
from leapflow.domain.task import TASK_FILENAME, TaskSpec, TaskSubtask
from leapflow.domain.events import RecordScope

if TYPE_CHECKING:
    from leapflow.evolution.artifact_store import ContentAddressedArtifactStore
    from leapflow.storage.skill_docs import SkillDocStore
    from leapflow.storage.skill_library import SkillLibraryStore

logger = logging.getLogger(__name__)


def document_projection(doc: SkillDocument) -> StoredSkill:
    """Project canonical prose for existing similarity/suggestion surfaces, not execution."""
    metadata = leapflow_metadata(doc.metadata)
    return StoredSkill(
        skill_id=str(metadata["skill_id"]), title=doc.name, steps=list(doc.instructions),
        parameters=[asdict(parameter) for parameter in doc.parameters],
        pre_conditions=list(doc.preconditions), post_conditions=list(doc.postconditions),
        source_trajectory_id=doc.source_trajectory_id, source_episode_id=doc.source_episode_id,
        confidence=float(metadata.get("confidence", 0.0)), version=int(metadata.get("revision", 1)),
    )


class DocumentRevisionService:
    """Archive, publish, reconcile, and roll back only explicitly accepted prose."""

    def __init__(self, documents: SkillDocStore, library: SkillLibraryStore,
                 artifacts: ContentAddressedArtifactStore, *, max_document_bytes: int = 1024 * 1024) -> None:
        self.documents = documents
        self.library = library
        self.artifacts = artifacts
        self.max_document_bytes = max_document_bytes
        self._owner = hashlib.sha256(str(documents.skills_dir.resolve()).encode()).hexdigest()

    def find(self, skill_id: str) -> SkillDocument | None:
        return next((doc for doc in self.documents.load_all()
                     if leapflow_metadata(doc.metadata).get("skill_id") == skill_id), None)

    def history(self, skill_id: str) -> list[dict[str, Any]]:
        """Expose receipt metadata, never private archive locators or raw evidence."""
        result: list[dict[str, Any]] = []
        for suggestion in self.library.document_revisions(skill_id):
            receipt = suggestion.proposed_changes["document_revision"]
            if receipt.get("owner") != self._owner:
                continue
            result.append({"suggestion_id": suggestion.suggestion_id, "status": suggestion.status,
                           "before_revision": receipt["before_revision"], "after_revision": receipt["after_revision"],
                           "before_digest": receipt["before_digest"], "after_digest": receipt["after_digest"],
                           "before_task_digest": receipt.get("before_task_digest"),
                           "after_task_digest": receipt.get("after_task_digest"),
                           "accepted_at": receipt["accepted_at"], "kind": suggestion.suggestion_type})
        return result

    def next_revision(self, doc: SkillDocument) -> int:
        metadata = leapflow_metadata(doc.metadata)
        revisions = [int(metadata.get("revision", 1))]
        for receipt in self.history(str(metadata["skill_id"])):
            revisions.extend((receipt["before_revision"], receipt["after_revision"]))
        return max(revisions) + 1

    def enrich_trajectory(self, trajectory: list[dict[str, Any]], job: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Retrieve exact caller-owned outcomes; never infer verification from tool status."""
        from leapflow.domain.events import RecordScope
        from leapflow.domain.evolution_event import content_hash

        scope = RecordScope(*(str(job.get(key) or "") for key in ("profile_id", "workspace_id", "session_id")))
        result = []
        for step in trajectory:
            row = {key: value for key, value in step.items()
                   if key not in ("skill_outcome", "outcome_digest", "document_context")}
            ref = step.get("skill_outcome_ref") or {}
            if isinstance(ref, Mapping) and ref and step.get("scope") == asdict(scope):
                try:
                    outcome = self.library.load_runtime_outcome(str(ref.get("invocation_id") or ""), scope=scope)
                except ValueError:
                    outcome = None  # A foreign reference is not teacher context.
                if outcome is not None and all(ref.get(key) == getattr(outcome.invocation, key)
                    for key in ("skill_id", "revision", "document_digest")):
                    data = outcome.to_dict()
                    row["outcome_digest"] = content_hash(data)
                    # Private parameters are not needed by the hindsight evaluator.
                    data["invocation"].pop("parameters_json", None)
                    row["skill_outcome"] = data
                    document = self.find(outcome.invocation.skill_id)
                    if document is not None:
                        content = self.documents.read_content(document.name)
                        if hashlib.sha256(content.encode()).hexdigest() == outcome.invocation.document_digest:
                            exact = SkillDocParser().parse(content)
                            row["document_context"] = {"instructions": exact.instructions,
                                "preconditions": exact.preconditions, "postconditions": exact.postconditions}
            result.append(row)
        return result

    def propose_runtime_refinements(self, payload: Mapping[str, Any], trajectory: list[dict[str, Any]],
                                    job: Mapping[str, Any]) -> list[str]:
        """Project the existing teacher's hypotheses into the existing review journal."""
        from leapflow.domain.evolution_event import content_hash
        from leapflow.security.redact import redact_sensitive_text

        # Re-resolve host receipts at projection time; model-visible context is not authority.
        owned = self.enrich_trajectory(trajectory, job)
        by_id = {row["skill_outcome"]["invocation"]["invocation_id"]: row for row in owned if row.get("skill_outcome")}
        proposals = payload.get("skill_refinements", [])
        if not isinstance(proposals, list) or len(proposals) > 32:
            return []
        ids = []
        for proposal in proposals:
            if not isinstance(proposal, dict):
                continue
            invocation_id = proposal.get("invocation_id")
            row = by_id.get(invocation_id) if isinstance(invocation_id, str) else None
            if row is None:
                continue
            data = row["skill_outcome"]
            invocation = data["invocation"]
            condition = proposal.get("condition")
            refs, transitions = proposal.get("evidence_refs"), proposal.get("transition_refs", [])
            observations = [item for item in data["postconditions"] if item["condition"] == condition]
            allowed_refs = {ref for item in observations for ref in item["evidence_refs"]}
            allowed_transitions = {ref for item in observations for ref in item["transition_refs"]}
            instruction = proposal.get("instruction")
            explanation = proposal.get("explanation")
            layer = proposal.get("layer")
            if (not isinstance(condition, str) or condition not in invocation["postconditions"]
                    or not isinstance(refs, list) or not refs or len(refs) > 64
                    or any(not isinstance(ref, str) for ref in refs) or not set(refs) <= allowed_refs
                    or not isinstance(transitions, list) or len(transitions) > 64
                    or any(not isinstance(ref, str) for ref in transitions)
                    or not set(transitions) <= allowed_transitions
                    or layer not in ("demonstration_understanding", "flow_correspondence", "procedure", "postcondition")
                    or proposal.get("change_kind") != "portable_procedure"
                    or not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 4000
                    or not isinstance(explanation, str) or not explanation.strip() or len(explanation) > 4000):
                continue
            instruction = redact_sensitive_text(instruction.strip(), force=True)
            explanation = redact_sensitive_text(explanation.strip(), force=True)
            # Evidence locators and live bindings remain private journal fields, not portable prose.
            private_refs = set(invocation["evidence_refs"]) | allowed_refs | allowed_transitions
            if any(ref and ref in instruction for ref in private_refs):
                continue
            evidence = {"invocation_id": invocation["invocation_id"], "scope": invocation["scope"],
                "revision": invocation["revision"], "outcome_digest": row["outcome_digest"],
                "condition": condition, "evidence_refs": refs, "transition_refs": transitions,
                "source_evidence_refs": invocation["evidence_refs"]}
            changes = {"base_document_digest": invocation["document_digest"], "runtime_evidence": evidence,
                       "diagnosis_layer": layer, "explanation": explanation, "instruction": instruction,
                       "teacher_job_id": str(job.get("job_id") or "")}
            identity = "runtime-refinement:" + content_hash([invocation["invocation_id"], layer, condition,
                                                            instruction, sorted(refs), sorted(transitions)])
            if self.library.load_suggestion(identity) is not None:
                ids.append(identity)
                continue
            doc = self.find(invocation["skill_id"])
            if doc is not None:
                with self.documents.revision_lock(doc.name):
                    content, companion = self.documents.read_pair_unlocked(doc.name)
                    if hashlib.sha256(content.encode()).hexdigest() == invocation["document_digest"]:
                        base = SkillDocParser().parse(content)
                        if any(instruction in value for value in base.instructions):
                            continue  # Already covered; no content revision or reward.
                        revision = self.next_revision(base)
                        task = validate_pair(base, companion)
                        if task is not None:
                            # Runtime hypotheses are reviewed additions, not recovered historical actions.
                            node = TaskSubtask("review-" + content_hash(instruction)[:16], task.task_id, (),
                                "observation", instruction)
                            task = replace(task, revision=revision, subtasks=(*task.subtasks, node))
                            base = project_task(base, task)
                            changes["proposed_task"] = task.canonical_bytes().decode()
                        else:
                            base.metadata = canonical_metadata(base.metadata, revision=revision)
                            base.instructions = [*base.instructions, instruction]
                        changes["proposed_document"] = SkillDocRenderer().render(base)
            suggestion = SkillUpdateSuggestion(suggestion_id=identity, existing_skill_id=invocation["skill_id"],
                existing_skill_title=invocation["name"], suggestion_type="runtime_refinement", proposed_changes=changes,
                source_episode_id=str(job.get("episode_id") or ""))
            self.library.save_suggestion(suggestion)
            ids.append(identity)
        return ids

    def _validate_runtime_receipt(self, suggestion: SkillUpdateSuggestion) -> None:
        """Journal references must still resolve to the exact authoritative terminal outcome."""
        from leapflow.domain.events import RecordScope
        from leapflow.domain.evolution_event import content_hash

        changes = suggestion.proposed_changes
        evidence = changes.get("runtime_evidence")
        try:
            if not isinstance(evidence, Mapping) or not isinstance(evidence.get("scope"), Mapping):
                raise ValueError("Missing runtime evidence scope")
            scope = RecordScope(**evidence["scope"])
            outcome = self.library.load_runtime_outcome(str(evidence.get("invocation_id") or ""), scope=scope)
            if (outcome is None or content_hash(outcome.to_dict()) != evidence.get("outcome_digest")
                    or outcome.invocation.skill_id != suggestion.existing_skill_id
                    or outcome.invocation.revision != evidence.get("revision")
                    or outcome.invocation.document_digest != changes.get("base_document_digest")
                    or evidence.get("condition") not in outcome.invocation.postconditions
                    or evidence.get("source_evidence_refs") != list(outcome.invocation.evidence_refs)):
                raise ValueError("Runtime evidence identity mismatch")
            observations = [item for item in outcome.postconditions if item.condition == evidence["condition"]]
            allowed = {ref for item in observations for ref in item.evidence_refs}
            transitions = {ref for item in observations for ref in item.transition_refs}
            for key, eligible in (("evidence_refs", allowed), ("transition_refs", transitions)):
                refs = evidence.get(key)
                if (not isinstance(refs, list) or len(refs) > 64
                        or any(not isinstance(ref, str) for ref in refs) or not set(refs) <= eligible
                        or key == "evidence_refs" and not refs):
                    raise ValueError("Runtime evidence reference mismatch")
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError("Runtime refinement lacks its exact owned outcome receipt") from exc

    def accept_runtime_refinement(self, suggestion: SkillUpdateSuggestion) -> StoredSkill:
        """Use only the persisted proposal, never caller-supplied replacement prose."""
        saved = self.library.load_suggestion(suggestion.suggestion_id)
        if saved is None or saved.suggestion_type != "runtime_refinement":
            raise ValueError("Runtime refinement is not in the review queue")
        if saved.status in ("accepted", "approved"):
            return self.resume(saved.suggestion_id)
        if saved.status != "pending":
            raise ValueError("Only pending suggestions can be accepted")
        self._validate_runtime_receipt(saved)
        content = saved.proposed_changes.get("proposed_document")
        if not isinstance(content, str) or not content:
            raise ValueError("The invoked revision is no longer current; review the hypothesis against the changed document")
        return self.accept(saved, SkillDocParser().parse(content))

    def accept(self, suggestion: SkillUpdateSuggestion, doc: SkillDocument) -> StoredSkill:
        """Called only after an explicit acceptance, with a frozen proposed document."""
        with self.documents.revision_lock(doc.name):
            saved = self.library.load_suggestion(suggestion.suggestion_id)
            if saved is None:
                raise ValueError("Suggestion is not in the review queue")
            if saved.status in ("accepted", "approved"):
                return self._resume_locked(saved)
            if saved.status != "pending":
                raise ValueError("Rejected suggestions cannot be applied")
            if saved.suggestion_type in {"runtime_refinement", "media_contribution"}:
                if saved.suggestion_type == "runtime_refinement":
                    self._validate_runtime_receipt(saved)
                frozen = saved.proposed_changes.get("proposed_document")
                if not isinstance(frozen, str) or not frozen:
                    raise ValueError("Refinement requires its frozen proposed document")
                if SkillDocRenderer().render(doc) != SkillDocRenderer().render(SkillDocParser().parse(frozen)):
                    raise ValueError("Accepted prose differs from the frozen reviewed proposal")
            # Finish an earlier interrupted acceptance before accepting another base.
            for pending in self.library.document_revisions(saved.existing_skill_id):
                if pending.status == "accepted":
                    self._resume_locked(pending)
            before, before_task = self.documents.read_pair_unlocked(doc.name)
            previous = SkillDocParser().parse(before)
            old = leapflow_metadata(previous.metadata)
            new = leapflow_metadata(doc.metadata)
            if old.get("skill_id") != saved.existing_skill_id or new.get("skill_id") != saved.existing_skill_id:
                raise ValueError("Suggestion does not own this skill identity")
            before_digest = hashlib.sha256(before.encode()).hexdigest()
            expected = saved.proposed_changes.get("base_document_digest")
            if expected and expected != before_digest:
                raise ValueError("Skill changed since this suggestion; review against the current revision")
            if (doc.allowed_tools != previous.allowed_tools
                    or declared_tool_dependencies(doc.metadata) != declared_tool_dependencies(previous.metadata)
                    or new.get("dependencies_assessed") != old.get("dependencies_assessed")):
                raise ValueError("A prose refinement cannot expand or change tool policy")
            if saved.suggestion_type != "document_rollback" and int(new.get("revision", 1)) <= int(old.get("revision", 1)):
                raise ValueError("Accepted content changes require a new document revision")
            after = SkillDocRenderer().render(doc)
            if saved.suggestion_type == "document_rollback":
                # Preserve the archived identity exactly, including its old revision.
                after = self._owned_bytes(saved.proposed_changes["rollback_receipt"],
                                          saved.proposed_changes["rollback_digest"]).decode("utf-8")
                doc = SkillDocParser().parse(after)
            after_task = None
            declaration = leapflow_metadata(doc.metadata).get("task_contract")
            if declaration is not None:
                if saved.suggestion_type == "document_rollback":
                    source = self.library.load_suggestion(saved.proposed_changes["rollback_receipt"])
                    archived = source.proposed_changes["document_revision"]
                    side = "before" if saved.proposed_changes["rollback_digest"] == archived["before_digest"] else "after"
                    task_digest = archived.get(side + "_task_digest")
                    after_task = self._owned_bytes(source.suggestion_id, task_digest) if task_digest else None
                else:
                    raw_task = saved.proposed_changes.get("proposed_task")
                    if not isinstance(raw_task, str):
                        raise ValueError("Task-aware revisions require an explicitly reviewed matching proposed_task")
                    after_task = raw_task.encode("utf-8")
            elif before_task is not None and saved.suggestion_type != "document_rollback":
                raise ValueError("Task-aware revisions cannot silently remove the structured contract")
            validate_pair(doc, after_task)
            if len(before.encode()) > self.max_document_bytes or len(after.encode()) > self.max_document_bytes:
                raise ValueError("Document revision exceeds its archive budget")
            before_ref = self.artifacts.put_text(before, media_type="text/markdown", privacy_class="private")
            after_ref = self.artifacts.put_text(after, media_type="text/markdown", privacy_class="private")
            receipt = {"owner": self._owner, "name": doc.name, "skill_id": saved.existing_skill_id,
                       "before_digest": before_ref.digest, "after_digest": after_ref.digest,
                       "before_revision": int(old.get("revision", 1)),
                       "after_revision": int(leapflow_metadata(doc.metadata).get("revision", 1)),
                       "accepted_at": time.time(),
                       "before_task_digest": self.artifacts.put_bytes(before_task, media_type="application/json", privacy_class="private").digest if before_task else None,
                       "after_task_digest": self.artifacts.put_bytes(after_task, media_type="application/json", privacy_class="private").digest if after_task else None}
            self.library.accept_document_revision(saved.suggestion_id,
                {**saved.proposed_changes, "document_revision": receipt})
            return self._resume_locked(self.library.load_suggestion(saved.suggestion_id))

    def resume(self, suggestion_id: str) -> StoredSkill:
        saved = self.library.load_suggestion(suggestion_id)
        if saved is None or not saved.proposed_changes.get("document_revision"):
            raise ValueError("No accepted document revision exists for this suggestion")
        receipt = saved.proposed_changes["document_revision"]
        if receipt.get("owner") != self._owner:
            raise ValueError("Revision receipt does not belong to this profile document store")
        with self.documents.revision_lock(receipt["name"]):
            return self._resume_locked(saved)

    def _resume_locked(self, suggestion: SkillUpdateSuggestion) -> StoredSkill:
        receipt = suggestion.proposed_changes.get("document_revision")
        if not receipt or receipt.get("owner") != self._owner or receipt.get("skill_id") != suggestion.existing_skill_id:
            raise ValueError("Revision receipt does not belong to this profile document store")
        after = self._owned_bytes(suggestion.suggestion_id, receipt["after_digest"]).decode("utf-8")
        doc = SkillDocParser().parse(after)
        metadata = leapflow_metadata(doc.metadata)
        if doc.name != receipt["name"] or metadata.get("skill_id") != suggestion.existing_skill_id:
            raise ValueError("Archived document identity differs from its acceptance receipt")
        companion = self._owned_bytes(suggestion.suggestion_id, receipt["after_task_digest"]) if receipt.get("after_task_digest") else None
        validate_pair(doc, companion)
        projection = document_projection(doc)
        if suggestion.status == "approved":
            # An idempotent retry reports the current revision, never replays an old one.
            current = SkillDocParser().parse(self.documents.read_pair_unlocked(doc.name)[0]) if self.documents.exists(doc.name) else None
            if current is None or leapflow_metadata(current.metadata).get("skill_id") != suggestion.existing_skill_id:
                raise ValueError("Current skill identity differs from the accepted revision")
            return document_projection(current)
        if suggestion.status != "accepted":
            raise ValueError("Revision lacks explicit acceptance")
        current_digest = hashlib.sha256(self.documents.read_content(doc.name).encode()).hexdigest()
        if current_digest not in (receipt["before_digest"], receipt["after_digest"]):
            raise ValueError("Interrupted acceptance conflicts with changed prose; review before retrying")
        # A crash may leave before-Markdown with after-JSON. Only an owned accepted
        # receipt permits completing that pair; unrelated tampered bytes are refused.
        if receipt.get("before_task_digest") or receipt.get("after_task_digest"):
            import os

            path = self.documents._folder(doc.name) / TASK_FILENAME
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
                with os.fdopen(fd, "rb") as handle:
                    actual_task = hashlib.sha256(handle.read(self.max_document_bytes + 1)).hexdigest()
            except FileNotFoundError:
                actual_task = None
            if actual_task not in (None, receipt.get("before_task_digest"), receipt.get("after_task_digest")):
                raise ValueError("Interrupted acceptance conflicts with changed task companion")
        self.documents._publish_pair(doc.name, after, companion)
        self.library.save_skill(projection)
        self.library.resolve_suggestion(suggestion.suggestion_id, "approved")
        return projection

    def _owned_bytes(self, suggestion_id: str, digest: str) -> bytes:
        """A digest alone never authorizes an archived document dereference."""
        suggestion = self.library.load_suggestion(suggestion_id)
        receipt = suggestion.proposed_changes.get("document_revision") if suggestion else None
        if (not receipt or receipt.get("owner") != self._owner
                or suggestion.status not in ("accepted", "approved")
                or receipt.get("skill_id") != suggestion.existing_skill_id
                or digest not in (receipt["before_digest"], receipt["after_digest"],
                                  receipt.get("before_task_digest"), receipt.get("after_task_digest"))):
            raise ValueError("Archived revision is not owned by this receipt")
        return self.artifacts.get_bytes(digest, max_bytes=self.max_document_bytes)

    def task_reference_lineage(self, task: TaskSpec, *, scope: RecordScope) -> tuple[TaskSpec, ...]:
        """Accepted owned receipts may retain unchanged historical bindings, never new media."""
        result: list[TaskSpec] = []
        current = task
        for _ in range(32):
            parent = None
            for suggestion in self.library.document_revisions(task.skill_id):
                receipt = suggestion.proposed_changes.get("document_revision", {})
                evidence = suggestion.proposed_changes.get("runtime_evidence", {})
                # Published lineage is owned by the profile; the executing session differs from the
                # session whose outcome proposed the refinement.
                if (suggestion.status not in {"accepted", "approved"} or receipt.get("owner") != self._owner
                        or (evidence.get("scope") or {}).get("profile_id") != scope.profile_id
                        or receipt.get("after_task_digest") != current.content_digest()
                        or not receipt.get("before_task_digest")):
                    continue
                before = TaskSpec.parse(self._owned_bytes(suggestion.suggestion_id, receipt["before_task_digest"]))
                after = TaskSpec.parse(self._owned_bytes(suggestion.suggestion_id, receipt["after_task_digest"]))
                if after != current or before.sources != after.sources or before.references != after.references:
                    continue
                parent = before
                break
            if parent is None or parent.content_digest() in {item.content_digest() for item in result}:
                break
            result.append(parent)
            current = parent
        return tuple(result)

    def reconcile(self) -> list[dict[str, str]]:
        """Resume accepted writes on startup; unaccepted suggestions never publish."""
        results: list[dict[str, str]] = []
        for suggestion in self.library.document_revisions():
            if suggestion.status != "accepted":
                continue
            try:
                self.resume(suggestion.suggestion_id)
            except (OSError, ValueError) as exc:
                logger.warning("skill_revision.reconciliation_failed id=%s", suggestion.suggestion_id, exc_info=True)
                results.append({"suggestion_id": suggestion.suggestion_id, "error": str(exc)})
        return results

    def rollback(self, name: str, revision: int) -> StoredSkill:
        """Explicit curation request restores owned archived bytes, not raw media."""
        current = self.documents.load(name)
        if current is None:
            raise ValueError("Skill document not found")
        skill_id = str(leapflow_metadata(current.metadata)["skill_id"])
        for item in reversed(self.history(skill_id)):
            for side in ("after", "before"):
                if item[f"{side}_revision"] == revision:
                    digest = item[f"{side}_digest"]
                    content = self._owned_bytes(item["suggestion_id"], digest).decode("utf-8")
                    target = SkillDocParser().parse(content)
                    if target.allowed_tools != current.allowed_tools:
                        raise ValueError("Rollback changes tool policy; review that policy separately")
                    suggestion = SkillUpdateSuggestion(
                        suggestion_id=uuid.uuid4().hex, existing_skill_id=skill_id,
                        existing_skill_title=name, suggestion_type="document_rollback",
                        proposed_changes={"rollback_receipt": item["suggestion_id"], "rollback_digest": digest,
                            "base_document_digest": hashlib.sha256(self.documents.read_content(name).encode()).hexdigest()},
                    )
                    self.library.save_suggestion(suggestion)
                    return self.accept(suggestion, target)
        raise ValueError("Requested revision has no owned archive; no document was changed")
