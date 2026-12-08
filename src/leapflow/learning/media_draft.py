# Copyright (c) Alibaba, Inc. and its affiliates.
"""Portable candidate projection from selected semantic lessons and validated matches.

The private manifest owns workcell bindings, frames and calibration. The canonical
skill contains role selectors, supported procedure, conditions and unresolved needs.
Neither projection nor confidence supplies execution permission or verified trust.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Protocol, runtime_checkable

from leapflow.domain.demonstration import (
    DemonstrationTransition, DemonstrationUnderstanding, FlowAlignment, FlowMatch, parse_evidence,
)
from leapflow.domain.events import RecordScope
from leapflow.domain.skill_types import DistillationCandidate
from leapflow.domain.task import TaskSpec
from leapflow.learning.doc_generator import DocGenContext, SkillDocGenerator
from leapflow.learning.document import SkillDocument, SkillDocParser, SkillDocRenderer, canonical_metadata, leapflow_metadata
from leapflow.learning.flow_alignment import AlignmentCapability, AlignmentRequest, DemonstrationAlignmentContract
from leapflow.learning.media_evidence import MediaCheckpoint, MediaEvidenceRepository, _settle_io
from leapflow.learning.media_contract import CompositionSource, DemonstrationComposition, DemonstrationCompositionContract
from leapflow.learning.media_source import MediaSourceError
from leapflow.llm.services.protocol import canonical
from leapflow.learning.task_artifact import (
    task_from_media, compose_tasks, reference_bindings, merge_bindings, supplemental_task, project_task, validate_pair,
)


@runtime_checkable
class MediaDocumentStore(Protocol):
    def load(self, name: str) -> SkillDocument | None: ...
    def load_all(self) -> list[SkillDocument]: ...
    def read_content(self, name: str) -> str: ...
    def read_pair(self, name: str) -> tuple[str, bytes | None]: ...
    def save(self, doc: SkillDocument, *, overwrite: bool = True, task_content: bytes | None = None) -> Path: ...


def _portable_text(record: MediaCheckpoint, request: AlignmentRequest | None,
                   alignment: FlowAlignment | None) -> Callable[[str], str]:
    """Remove declared private identities, retaining logical roles and requirements."""
    private_ids = {record.trajectory_id, record.run_id, record.manifest_ref.artifact_id,
                   *(item.artifact.artifact_id for item in record.manifest.artifacts)}
    if request:
        private_ids.update(request.topology.compared_workcells)
        private_ids.update(item.reference for item in request.topology.capabilities if item.workcell)
        private_ids.update(item.evidence_ref for item in (*request.views, *request.live_views))
        for cell in json.loads(request.topology.structure_json).values():
            for bindings in (cell.get("roles") or {}, (cell.get("declarations") or {}).get("models") or {}):
                if isinstance(bindings, Mapping):
                    private_ids.update(value for value in bindings.values()
                                       if isinstance(value, str) and value not in bindings)
        for view in request.live_views:
            private_ids.add(view.observation_id)
            context = json.loads(view.context_json)
            if isinstance(context, Mapping):
                private_ids.update(value for key in ("frame", "capture_id", "observation_id")
                                   if isinstance(value := context.get(key), str))
    if alignment:
        private_ids.update(target for match in alignment.matches for _, target in match.role_correspondences)
    identities = sorted((value for value in private_ids if isinstance(value, str) and value), key=len, reverse=True)

    def portable(text: str) -> str:
        for identity in identities:
            text = text.replace(identity, "[fresh runtime binding]")
        from leapflow.security.redact import redact_sensitive_text

        return redact_sensitive_text(text, force=True)

    return portable


def _capability_label(capability: AlignmentCapability, portable: Callable[[str], str]) -> str:
    """Keep same-tool node skills distinct without repeating their full guidance."""
    declaration = json.loads(capability.declaration_json)
    suffix = f" / {capability.skill_id}@{declaration.get('version', 'unknown')}" if capability.skill_id else ""
    return portable(capability.tool_id + suffix)


def _capability_guidance(matches: tuple[FlowMatch, ...], capabilities: Mapping[str, AlignmentCapability],
                         portable: Callable[[str], str]) -> list[str]:
    """Preserve each declared card once; transition obligations use compact labels."""
    refs = dict.fromkeys(ref for match in matches for ref in (*match.capability_chain, *match.required_observations))
    return list(dict.fromkeys(
        f"Declared capability guidance for {_capability_label(capabilities[ref], portable)}: "
        + portable(json.loads(capabilities[ref].declaration_json).get("card") or "Undisclosed capability")
        + ". Resolve the current full argument schema and governance before use; this historical declaration is not authority."
        for ref in refs))


def _transition_projection(transition: DemonstrationTransition, match: FlowMatch | None,
                           capabilities: Mapping[str, AlignmentCapability], portable: Callable[[str], str],
                           ) -> tuple[list[str], list[str]]:
    """Preserve evidence-linked obligations in existing prose fields, not an executor."""
    label = "transition " + portable(transition.transition_id)
    steps = [f"Historical {claim.basis} resulting relation for {label}: {portable(claim.text)}. "
             "This describes demonstration evidence, not a verified current outcome." for claim in transition.after]
    conditions = [f"{claim.basis.capitalize()} starting relation for {label}: {portable(claim.text)}"
                  for claim in transition.before]
    steps.extend(f"Unresolved observation for {label}: {portable(value)}" for value in transition.uncertainties)
    if transition.ordering_after:
        steps.append(f"Preserve demonstrated ordering for {label}: after "
                     + portable(", ".join(transition.ordering_after)))
    if match is None:
        return steps, conditions
    conditions.extend(f"Before {label}, establish the aligned starting condition from fresh current evidence: "
                      + portable(value) for value in match.expected_conditions)

    def capability_label(ref: str) -> str:
        return _capability_label(capabilities[ref], portable)

    if match.capability_chain:
        steps.append(f"Advisory chain for {label} ({match.basis}, {match.status}): "
                     + " → ".join(capability_label(ref) for ref in match.capability_chain)
                     + ". Re-resolve eligible capabilities and their current full argument schemas; ground arguments "
                     "and observations freshly. Historical correspondence grants no approval or motion permission.")
    steps.extend(f"Required runtime observation for {label}: {capability_label(ref)}. Obtain fresh task-bound "
                 "evidence; if unavailable, stop and retain an unknown outcome."
                 for ref in match.required_observations)
    for ref in dict.fromkeys((*match.capability_chain, *match.required_observations)):
        declaration = json.loads(capabilities[ref].declaration_json)
        if declaration.get("requires"):
            conditions.append(f"Before using {capability_label(ref)} for {label}, revalidate the declared prerequisites "
                              "against current bindings: " + portable(json.dumps(declaration["requires"], ensure_ascii=False)))
        restrictions = {key: declaration[key] for key in (
            "effect", "leased", "motion_allowed", "consent", "region", "provides", "provides_when",
        ) if declaration.get(key) is not None}
        steps.append(f"Declared contract for {label}, {capability_label(ref)}: "
                     + portable(json.dumps(restrictions, ensure_ascii=False, sort_keys=True))
                     + ". Recheck current applicability and governance. Provisions are declared prerequisite facts, "
                     "not proof of a physical effect or task success.")
    steps.extend(f"Verification obligation for {label}: {portable(value)}. Historical states and tool success "
                 "cannot satisfy this current-state check." for value in match.verification_conditions)
    steps.extend(f"Required adaptation for {label}: {portable(value)}" for value in match.adaptations)
    steps.extend(f"Unresolved runtime requirement for {label}; obtain evidence before execution: {portable(value)}"
                 for value in match.unresolved_requirements)
    return steps, conditions


def _optional_alignment(record: MediaCheckpoint) -> tuple[AlignmentRequest | None, FlowAlignment | None]:
    """Invalid optional advice cannot prevent canonical historical learning."""
    if not record.manifest.alignment_json:
        return None, None
    try:
        data = json.loads(record.manifest.alignment_context_json)
        result = json.loads(record.manifest.alignment_json)
        DemonstrationAlignmentContract().validate_result(data, result)
        return DemonstrationAlignmentContract.parse_request(data), parse_evidence(FlowAlignment, result)
    except ValueError:
        return None, None


def draft_candidate(record: MediaCheckpoint, *, name: str = "", lesson_ids: tuple[str, ...] = (), alias: str = "source-1"
                    ) -> tuple[DistillationCandidate, DocGenContext]:
    manifest = record.manifest
    assessed = json.loads(manifest.assessment_json)["details"] if manifest.assessment_json else {}
    if not (assessed.get("generation_eligible") or assessed.get("procedural_contribution")):
        raise MediaSourceError("draft_ineligible", "Assessment does not support a reusable procedural draft")
    understanding = parse_evidence(DemonstrationUnderstanding, manifest.understanding_json)
    request, alignment = _optional_alignment(record)
    supported = understanding.selected_lessons()
    if lesson_ids and not set(lesson_ids) <= {lesson.lesson_id for lesson in supported}:
        raise MediaSourceError("draft_ineligible", "Draft selection exceeds the aligned supported lessons")
    selected = tuple(lesson for lesson in supported if not lesson_ids or lesson.lesson_id in lesson_ids)
    if not selected or len(set(lesson_ids)) != len(lesson_ids):
        raise MediaSourceError("draft_ineligible", "Draft selection must contain distinct supported lessons")
    capabilities = {item.reference: item for item in request.topology.capabilities} if request else {}
    portable = _portable_text(record, request, alignment)
    steps = [portable(step) for lesson in selected for step in lesson.procedure]
    conditions = [portable(value) for lesson in selected for value in lesson.preconditions]
    outcomes = [portable(value) for lesson in selected for value in lesson.postconditions]
    # Correspondence is catalog advice, never an executable allowed_tools grant.
    dependencies = ()
    complete = False
    # Without a given name, the user's own goal names the skill; a lesson description is too long to call.
    title = name or portable(manifest.goal) or portable(selected[0].description)
    roles = "; ".join(portable(f"{role.role_id}: {role.description}") for role in understanding.roles)
    candidate = DistillationCandidate(title=title, trigger_phrases=[], steps=steps,
        parameters=[{"name": "role_bindings", "type": "dict", "required": "true",
                     "description": "Current user-selected role/object/target selectors, resolved freshly: " + roles}],
        pre_conditions=list(dict.fromkeys(conditions)), post_conditions=list(dict.fromkeys(outcomes)),
        source_trajectory_id=record.trajectory_id, confidence=understanding.evidence_confidence)
    task = task_from_media(record, request, alignment, lesson_ids=tuple(item.lesson_id for item in selected),
        portable=portable, skill_id=hashlib.sha256(record.trajectory_id.encode()).hexdigest(), alias=alias)
    context = DocGenContext(requires_tools=dependencies, available_tools=tuple(sorted({item.tool_id for item in capabilities.values()})),
                            dependencies_assessed=complete, external_media=True, task=task)
    return candidate, context


def composed_candidate(records: tuple[MediaCheckpoint, ...], composition: DemonstrationComposition,
                       *, name: str = "") -> tuple[DistillationCandidate, DocGenContext]:
    """Project only model-selected source lessons, without merging their clocks/roles."""
    if composition.decision != "learn" or not composition.selected_lessons:
        raise MediaSourceError("draft_ineligible", "Joint assessment does not support a procedural draft")
    by_id = {record.trajectory_id: record for record in records}
    if (not records or len(by_id) != len(records) or len(set(composition.selected_lessons)) != len(composition.selected_lessons)
            or any(ref.trajectory_id not in by_id for ref in composition.selected_lessons)):
        raise MediaSourceError("draft_ineligible", "Joint draft references must resolve to distinct owned source lessons")
    candidates, contexts = [], []
    for index, ref in enumerate(composition.selected_lessons, 1):
        candidate, context = draft_candidate(by_id[ref.trajectory_id], lesson_ids=(ref.lesson_id,), alias=f"source-{index}")
        candidates.append(candidate)
        contexts.append(context)
    steps, preconditions, postconditions, roles = [], [], [], []
    for index, candidate in enumerate(candidates, 1):
        label = f"Selected lesson {index}"
        steps.append(f"{label}: {candidate.title}. Resolve this lesson's role_bindings separately; "
                     "shared names do not establish shared objects or targets.")
        steps.extend(candidate.steps)
        preconditions.extend(label + ": " + value for value in candidate.pre_conditions)
        postconditions.extend(label + ": " + value for value in candidate.post_conditions)
        roles.append(label + ": " + candidate.parameters[0]["description"])
    redactors = []
    for record in records:
        request, alignment = _optional_alignment(record)
        redactors.append(_portable_text(record, request, alignment))
    for value in composition.unknowns:
        for portable in redactors:
            value = portable(value)
        steps.append("Unresolved joint requirement: " + value)
    candidate = DistillationCandidate(title=name or candidates[0].title, trigger_phrases=[], steps=steps,
        parameters=[{"name": "role_bindings", "type": "dict", "required": "true", "description": "; ".join(roles)}],
        pre_conditions=list(dict.fromkeys(preconditions)), post_conditions=list(dict.fromkeys(postconditions)),
        source_trajectory_id=records[0].trajectory_id,
        confidence=min(item.confidence for item in candidates))
    context = DocGenContext(requires_tools=tuple(sorted({tool for item in contexts for tool in item.requires_tools})),
        available_tools=tuple(sorted({tool for item in contexts for tool in item.available_tools})),
        dependencies_assessed=all(item.dependencies_assessed for item in contexts), external_media=True,
        task=compose_tasks(tuple(item.task for item in contexts if item.task), skill_id="pending-composition"))
    return candidate, context


def contribution_document(base: SkillDocument, record: MediaCheckpoint) -> SkillDocument:
    """Propose supported supplemental knowledge, never LCS-merge demonstrations.

    An existing procedure keeps its order, parameters and tool policy. Independent
    source roles stay separate. Reinforcement changes no prose or document version;
    its owned provenance remains in the review journal rather than a shared bundle.
    """
    manifest = record.manifest
    report = json.loads(manifest.assessment_json or "{}")
    if (report.get("decision") != "learn" or not manifest.target_skill_ref
            or report.get("details", {}).get("result_branch") != "evidence_for_existing_skill"):
        raise MediaSourceError("contribution_ineligible", "Only assessed contributions to the selected skill can be proposed")
    understanding = parse_evidence(DemonstrationUnderstanding, manifest.understanding_json)
    lessons = tuple(lesson for lesson in understanding.selected_lessons() if lesson.novelty == "new")
    if not lessons:
        return replace(base)
    request, alignment = _optional_alignment(record)
    portable = _portable_text(record, request, alignment)
    capabilities = {item.reference: item for item in request.topology.capabilities} if request else {}
    by_transition = {match.transition_id: match for match in alignment.matches} if alignment else {}

    steps, conditions, outcomes = list(base.instructions), list(base.preconditions), list(base.postconditions)
    known = set(steps)

    def add(line: str) -> None:
        # Re-proposing the same source must not append the same caveat again.
        if line not in known:
            steps.append(line)
            known.add(line)

    selected_transitions = {ref for lesson in lessons for ref in lesson.transition_ids}
    matches = tuple(match for match in by_transition.values() if match.transition_id in selected_transitions)
    for value in _capability_guidance(matches, capabilities, portable):
        add(value)
    roles = "; ".join(portable(f"{role.role_id}: {role.description}") for role in understanding.roles)
    for index, lesson in enumerate(lessons, 1):
        label = f"Supplemental lesson {index}: {portable(lesson.description)}"
        add(label + ". Apply only within its stated goal and conditions. Resolve its roles freshly and separately "
            "from the existing procedure; shared names do not establish shared objects. " + roles)
        if lesson.kind in ("procedure", "recovery"):
            for value in lesson.procedure:
                add(portable(value))
        conditions.extend(label + ": " + portable(value) for value in lesson.preconditions)
        outcomes.extend("When applying " + label + ": " + portable(value) for value in lesson.postconditions)
        for value in lesson.uncertainties:
            add("Unresolved evidence: " + portable(value))
        for transition in understanding.transitions:
            if transition.transition_id not in lesson.transition_ids:
                continue
            projected_steps, projected_conditions = _transition_projection(
                transition, by_transition.get(transition.transition_id), capabilities, portable)
            for value in projected_steps:
                add("When applying " + label + ": " + value)
            conditions.extend("When applying " + label + ": " + value for value in projected_conditions)
    unknowns = (*understanding.unknowns, *(alignment.remaining_questions if alignment else ()))
    for value in dict.fromkeys(unknowns):
        add("Unresolved supplemental scope: " + portable(value))
    return replace(base, instructions=steps, preconditions=list(dict.fromkeys(conditions)),
                   postconditions=list(dict.fromkeys(outcomes)))


def assessment_preview(record: MediaCheckpoint) -> dict[str, Any]:
    """Compact inspected coverage and correspondence, never a model reasoning transcript."""
    manifest = record.manifest
    result: dict[str, Any] = {"trajectory_id": record.trajectory_id, "stage": record.stage,
        "source_interval": {"start_s": manifest.source_interval.start_s, "end_s": manifest.source_interval.end_s},
        "limitations": list(manifest.limitations)}
    if manifest.assessment_json:
        result["assessment"] = json.loads(manifest.assessment_json)
    if manifest.understanding_json:
        understanding = parse_evidence(DemonstrationUnderstanding, manifest.understanding_json)
        result.update(summary=understanding.summary, lessons=[{"id": item.lesson_id, "description": item.description,
            "interval": {"start_s": item.interval.start_s, "end_s": item.interval.end_s}, "kind": item.kind}
            for item in understanding.selected_lessons()], unknowns=list(understanding.unknowns),
            next_questions=list(understanding.next_questions))
    if not manifest.alignment_json and (record.stage in ("alignment_pending", "alignment_unassessed")
            or json.loads(manifest.model_provenance_json or "{}").get("previous_alignment_manifest")):
        previous = json.loads(manifest.result_json or "{}")
        result.update(status="alignment_unassessed", readiness="alignment_unassessed",
            next_step="Revalidate correspondence with an eligible alignment service; the portable document is unchanged")
        if previous.get("skill"):
            result["retained_skill"] = previous["skill"]
    if manifest.alignment_json:
        alignment = parse_evidence(FlowAlignment, manifest.alignment_json)
        understanding = parse_evidence(DemonstrationUnderstanding, manifest.understanding_json)
        transitions = {item.transition_id: item for item in understanding.transitions}
        result["alignment"] = {"selected_workcell": alignment.selected_workcell,
            "compared_workcells": list(alignment.compared_workcells), "advisory_only": True,
            "matches": [{"transition": match.transition_id,
                "demonstrated_change": transitions[match.transition_id].effect.text,
                "status": match.status, "chain": list(match.capability_chain),
                "roles": [list(pair) for pair in match.role_correspondences],
                "observations": list(match.required_observations), "adaptations": list(match.adaptations),
                "expected": list(match.expected_conditions), "verification": list(match.verification_conditions),
                "unresolved": list(match.unresolved_requirements)}
                for match in alignment.matches], "remaining_questions": list(alignment.remaining_questions)}
    return result


class MediaDraftPublisher:
    """Own conditional publication and review receipts, separate from media analysis."""

    def __init__(self, *, evidence: MediaEvidenceRepository, documents: MediaDocumentStore,
                 generator: SkillDocGenerator, index: Any, stage: Callable[[str], Awaitable[None]],
                 check_consent: Callable[[], Awaitable[None]] | None = None) -> None:
        self.evidence, self.documents = evidence, documents
        self.generator, self.index, self._stage = generator, index, stage
        self._consent = check_consent

    async def _check_consent(self) -> None:
        if self._consent is not None:
            await self._consent()

    async def owns_publication(self, doc: SkillDocument, *, scope: RecordScope) -> bool:
        """Only an exact durable publication receipt can establish an unchanged repeat."""
        provenance = leapflow_metadata(doc.metadata).get("provenance", {})
        identities = {doc.source_trajectory_id, provenance.get("trajectory_id", "")}
        identities.update(item.get("trajectory_id", "") for item in provenance.get("sources", ()))
        for identity in sorted(identities - {""}):
            try:
                record = await self.evidence.load(identity, scope=scope)
            except MediaSourceError as exc:
                if exc.failure.failure_code != "evidence_unavailable":
                    raise
                continue
            result = json.loads(record.manifest.result_json or "{}")
            receipts = [result.get("skill"), result.get("publication", {}).get("skill")]
            collection = json.loads(record.manifest.collections_json or "{}").get(provenance.get("collection_id"), {})
            receipts.extend((collection.get("result", {}).get("skill"), collection.get("publication", {}).get("skill")))
            for skill in receipts:
                if skill and skill["name"] == doc.name and await self._retained_valid(skill):
                    return True
        return False

    async def _propose_contribution(self, record: MediaCheckpoint, *, skill_name: str) -> tuple[MediaCheckpoint, dict[str, Any]]:
        """Checkpoint an owned, exact-base proposal before publishing to the review queue."""
        from leapflow.storage.skill_library import SkillUpdateSuggestion

        preview = assessment_preview(record)
        preview["status"] = "evidence_for_existing_skill"
        revisions = getattr(self.documents, "revisions", None)
        if revisions is None:
            preview["next_step"] = "Evidence is retained; initialize the existing document revision/review store to propose this contribution"
            return record, preview
        previous = json.loads(record.manifest.result_json or "{}")
        pending = previous.get("contribution")
        if pending is not None:
            saved = await asyncio.to_thread(revisions.library.load_suggestion, pending["suggestion_id"])
            # A retained operation resumes its exact receipt, including a terminal denial.
            if saved is None:
                pending = None
        if pending is None:
            documents = await asyncio.to_thread(self.documents.load_all)
            current = next((doc for doc in documents if record.manifest.target_skill_ref.startswith(
                f"skill:{leapflow_metadata(doc.metadata).get('skill_id') or doc.name}:")), None)
            if current is None:
                preview.update(status="artifact_changed_or_unavailable", next_step="The selected document is unavailable; select its current revision for review")
                return record, preview
            content, companion = await asyncio.to_thread(self.documents.read_pair, current.name)
            current = SkillDocParser().parse(content)
            metadata = leapflow_metadata(current.metadata)
            digest = hashlib.sha256(content.encode()).hexdigest()
            reference = f"skill:{metadata.get('skill_id') or current.name}:{metadata.get('revision', 1)}:{digest}"
            if reference != record.manifest.target_skill_ref:
                preview.update(status="artifact_changed_or_unavailable", next_step="The selected document changed; reassess this evidence against its current revision")
                return record, preview
            understanding = parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
            lessons = understanding.selected_lessons()
            unchanged = bool(lessons) and all(lesson.evidence_sufficient and lesson.novelty in {"covered", "reinforces"}
                and reference in lesson.existing_skill_refs for lesson in lessons)
            base_task = validate_pair(current, companion)
            relearned = any(lesson.kind in {"procedure", "recovery"} for lesson in lessons)
            if not unchanged and not any(lesson.novelty in {"new", "contradicts"} and lesson.evidence_sufficient for lesson in lessons):
                preview.update(status="evidence_retained_unassessed",
                    next_step="Semantic comparison is inconclusive; retained evidence is not reinforcement or an approved correction.")
                return record, preview
            revision = int(metadata.get("revision", 1)) if unchanged else await asyncio.to_thread(revisions.next_revision, current)
            proposed_task, task_bindings = None, record.manifest.task_bindings_json
            try:
                if unchanged:
                    proposal, changed = current, False
                elif relearned:
                    # Supported correction of this exact intent replaces its procedure.
                    proposal, proposed_task, task_bindings = await self._relearned_revision(
                        current, base_task, record, revision=revision)
                    changed = SkillDocRenderer().render(proposal) != SkillDocRenderer().render(current)
                    proposed_task = proposed_task if changed else None
                else:
                    proposal = contribution_document(current, record)
                    changed = SkillDocRenderer().render(proposal) != SkillDocRenderer().render(current)
                    if changed and base_task is not None:
                        proposal, proposed_task, task_bindings = await self._task_contribution(
                            current, base_task, record, revision=revision)
                    elif changed:
                        proposal.metadata = canonical_metadata(proposal.metadata, revision=revision, maturity="draft")
            except (MediaSourceError, ValueError) as exc:
                preview["next_step"] = "Structured contribution is unassessed: " + str(exc) + "; re-admit missing sources in this caller scope"
                return record, preview
            identity = hashlib.sha256(canonical([asdict(record.manifest.scope), record.trajectory_id, reference, "media-contribution-1"]).encode()).hexdigest()
            item = SkillUpdateSuggestion(suggestion_id=identity, existing_skill_id=str(metadata.get("skill_id") or current.name),
                existing_skill_title=current.name, suggestion_type="media_contribution", source_trajectory_id=record.trajectory_id,
                status="approved" if unchanged else "pending",
                proposed_changes={"base_document_digest": digest, "proposed_document": SkillDocRenderer().render(proposal) if changed else "",
                    **({"proposed_task": proposed_task} if proposed_task is not None else {}),
                    "contribution_kind": ("relearned_revision" if relearned and changed
                                          else "supplemental_lesson" if changed else "reinforcement"), "media_evidence": {
                        "scope": asdict(record.manifest.scope), "trajectory_id": record.trajectory_id,
                        "source_digest": record.manifest.source_digest, "source_interval": asdict(record.manifest.source_interval),
                        "understanding_digest": understanding.content_digest(), "analysis_revision": record.manifest.analysis_revision,
                        "lesson_ids": list(understanding.selected_lesson_ids), "target_skill_ref": reference}})
            pending = asdict(item)
            record = await self.evidence.checkpoint(record,
                replace(record.manifest, result_json=canonical({"contribution": pending}),
                    task_bindings_json=task_bindings), stage="contribution_pending")
        item = SkillUpdateSuggestion(**pending)
        saved = await asyncio.to_thread(revisions.library.load_suggestion, item.suggestion_id)
        if saved is None:
            await self._check_consent()
            await _settle_io(revisions.library.save_suggestion, item)
            saved = await asyncio.to_thread(revisions.library.load_suggestion, item.suggestion_id)
        if (saved.source_trajectory_id != record.trajectory_id
                or {key: value for key, value in saved.proposed_changes.items() if key != "document_revision"} != item.proposed_changes):
            raise MediaSourceError("evidence_changed", "Review queue entry differs from its owned contribution receipt")
        if saved.proposed_changes["contribution_kind"] == "reinforcement" and saved.status in {"approved", "accepted"}:
            # No revision or provenance stamping, no review and no physical trust reward.
            preview.update(status="reinforcement_noop", contribution=pending,
                suggestion={"id": saved.suggestion_id, "status": "approved", "kind": "reinforcement"},
                next_step="Equivalent evidence recorded; the skill and its trust are unchanged.")
            return record, preview
        preview.update(contribution=pending, suggestion={"id": saved.suggestion_id, "status": saved.status,
            "kind": saved.proposed_changes["contribution_kind"]})
        return record, await self._review_contribution(record, saved, preview)

    async def _review_contribution(self, record: MediaCheckpoint, saved: Any, preview: dict[str, Any]) -> dict[str, Any]:
        """Resume the exact frozen revision through the existing centralized decision surface."""
        from leapflow.security.actions import ActionDescriptor, ActionEffect, ActionKind
        from leapflow.tools.execution_context import current_tool_context
        from leapflow.tools.model_tools import authorize

        from leapflow.security.grants import RevocableApprovalGrantStore
        from leapflow.llm.services.protocol import ServiceError

        revisions = getattr(self.documents, "revisions")
        await self._check_consent()
        if saved.status in {"accepted", "approved"}:
            await _settle_io(revisions.resume, saved.suggestion_id)
        elif saved.status == "pending":
            context = current_tool_context()
            if context is None or context.orchestrator is None:
                preview["next_step"] = "Resume this retained operation in an interactive session to review its frozen change."
                return preview
            binding = {**asdict(record.manifest.scope), "suggestion": saved.suggestion_id,
                "diff_digest": hashlib.sha256(canonical(saved.proposed_changes).encode()).hexdigest()}
            grants = getattr(context.orchestrator, "grants", None)
            revocation = await asyncio.to_thread(grants.revision, binding) if isinstance(grants, RevocableApprovalGrantStore) else None
            try:
                await authorize(ActionDescriptor(kind=ActionKind.RUNTIME_CONFIGURE.value, effect=ActionEffect.WRITE.value,
                    resource="skill:" + saved.existing_skill_id, summary="Review correction to /" + saved.existing_skill_title,
                    detail=canonical(saved.proposed_changes), metadata={"approval_binding": binding,
                        "frozen_change_review": True, "task_review": ["Accept this frozen procedure correction; it does not approve physical execution."]}))
                await self._check_consent()
                if revocation is not None and await asyncio.to_thread(grants.revision, binding) != revocation:
                    raise ServiceError("Change consent was revoked; the frozen change remains unapplied", code="permission_denied", category="security")
            except ServiceError as exc:
                if exc.failure.category != "security":
                    raise
                await _settle_io(revisions.library.resolve_suggestion, saved.suggestion_id, "rejected", scope=record.manifest.scope)
                raise
            await _settle_io(revisions.accept, saved, SkillDocParser().parse(saved.proposed_changes["proposed_document"]))
        else:
            preview.update(status="change_rejected", next_step="The change was rejected; evidence remains retained.")
            return preview
        await _settle_io(self.index.invalidate)
        doc = await asyncio.to_thread(self.documents.load, saved.existing_skill_title)
        content, companion = await asyncio.to_thread(self.documents.read_pair, doc.name)
        task = validate_pair(doc, companion)
        owned = leapflow_metadata(doc.metadata)
        preview.update(status="correction_accepted", suggestion={"id": saved.suggestion_id, "status": "approved"},
            semantic_completeness=self._completeness(task),
            ordered_stages=self._stages(task),
            skill={"name": doc.name, "skill_id": owned["skill_id"], "revision": owned["revision"],
                "document_digest": hashlib.sha256(content.encode()).hexdigest(),
                "task_digest": task.content_digest() if task else ""},
            next_step="Procedure corrected. Physical execution still requires current grounding and its own plan approval.")
        return preview

    async def _relearned_revision(self, current: SkillDocument, base_task: TaskSpec | None, record: MediaCheckpoint,
                            *, revision: int) -> tuple[SkillDocument, str, str]:
        """The same goal taught again: the new demonstration is the skill's next revision, not an addendum."""
        understanding = parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
        request, alignment = _optional_alignment(record)
        skill_id = base_task.skill_id if base_task else leapflow_metadata(current.metadata)["skill_id"]
        task = task_from_media(record, request, alignment, lesson_ids=tuple(understanding.selected_lesson_ids),
            portable=_portable_text(record, request, alignment), skill_id=skill_id)
        # A procedural correction does not redefine the reviewed skill's intent.
        # Changed goal attribution remains unassessed unless it maps to that intent.
        if current.goal and task.task_goal != current.goal:
            raise MediaSourceError("intent_unassessed", "The correction does not establish the reviewed skill intent")
        task = replace(task, revision=revision,
            task_type=base_task.task_type if base_task else task.task_type,
            goal_source=base_task.goal_source if base_task else task.goal_source)
        candidate, context = draft_candidate(record)
        doc = await self.generator.generate(candidate, replace(context, task=task))
        if doc is None:
            raise MediaSourceError("draft_ineligible", "No supported procedure was produced; evidence remains retained")
        doc = replace(doc, name=current.name, allowed_tools=current.allowed_tools)
        owned = leapflow_metadata(current.metadata)
        doc.metadata = canonical_metadata(doc.metadata, skill_id=skill_id, confidence=owned.get("confidence", 0),
            requires_tools=owned.get("requires_tools", []), dependencies_assessed=owned.get("dependencies_assessed", False),
            provenance={**owned.get("provenance", {}), "trajectory_id": record.trajectory_id})
        return doc, task.canonical_bytes().decode(), merge_bindings(record.manifest.task_bindings_json, reference_bindings(task, (record,)))

    async def _task_contribution(self, current: SkillDocument, base_task: TaskSpec, record: MediaCheckpoint,
                                 *, revision: int) -> tuple[SkillDocument, str, str]:
        understanding = parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
        lesson_ids = tuple(item.lesson_id for item in understanding.selected_lessons() if item.novelty == "new")
        request, alignment = _optional_alignment(record)
        alias = "supplement-" + hashlib.sha256(record.trajectory_id.encode()).hexdigest()[:16]
        evidence = task_from_media(record, request, alignment, lesson_ids=lesson_ids,
            portable=_portable_text(record, request, alignment), skill_id=base_task.skill_id, alias=alias)
        task = supplemental_task(base_task, evidence, revision=revision)
        provenance = leapflow_metadata(current.metadata).get("provenance", {})
        identities = {current.source_trajectory_id, provenance.get("trajectory_id", "")}
        identities.update(item["trajectory_id"] for item in provenance.get("sources", ()))
        # Accepted additions retain their sources in the existing review journal.
        revisions = getattr(self.documents, "revisions", None)
        if revisions is not None:
            identities.update(item.source_trajectory_id for item in revisions.library.document_revisions(base_task.skill_id)
                if item.status in {"accepted", "approved"} and item.suggestion_type == "media_contribution")
        records = [record]
        for identity in sorted(identities - {"", record.trajectory_id}):
            records.append(await self.evidence.load(identity, scope=record.manifest.scope))
        bindings = merge_bindings(record.manifest.task_bindings_json, reference_bindings(task, tuple(records)))
        doc = project_task(current, task)
        doc.metadata = canonical_metadata(doc.metadata, maturity="draft", provenance={**provenance,
            "sources": [{"trajectory_id": item.trajectory_id} for item in records]})
        return doc, task.canonical_bytes().decode(), bindings

    async def finish(self, record: MediaCheckpoint, *, skill_name: str,
                     single_source: bool) -> tuple[MediaCheckpoint, dict[str, Any]]:
        preview = assessment_preview(record)
        previous = json.loads(record.manifest.result_json or "{}")
        report = json.loads(record.manifest.assessment_json or "{}")
        branch = report.get("details", {}).get("result_branch", "unassessed")
        if branch == "evidence_for_existing_skill":
            record, preview = await self._propose_contribution(record, skill_name=skill_name)
        elif previous.get("publication"):
            publication = previous["publication"]
            preview = await self._publish(SkillDocParser().parse(publication["document"]), publication["skill"], preview, publication.get("task"))
        elif previous.get("skill"):
            valid = await self._retained_valid(previous["skill"])
            preview.update(status="draft_saved" if valid else "artifact_changed_or_unavailable", skill=previous["skill"],
                semantic_completeness=previous.get("semantic_completeness", "partial") if valid else "partial",
                ordered_stages=previous.get("ordered_stages", []) if valid else [],
                readiness=preview.get("readiness", "requires_fresh_supervised_grounding") if valid else "review_required")
        elif branch != "draft_ready":
            preview["status"] = branch if branch != "unassessed" else "evidence_retained_unassessed"
        elif not single_source:
            preview.update(status="evidence_retained", next_step="Select source lessons for a joint draft.")
        else:
            await self._stage("Saving canonical learned stages")
            try:
                candidate, context = draft_candidate(record, name=skill_name)
            except ValueError as exc:
                preview.update(status="evidence_retained_unassessed", readiness="unassessed", contract_error=str(exc),
                    next_step="Canonical task projection failed; evidence is retained. No skill was published.")
                record = await self.evidence.checkpoint(record, replace(record.manifest, result_json=canonical(preview)), stage="completed")
                return record, preview
            doc = await self.generator.generate(candidate, context)
            if doc is None or context.task is None:
                raise MediaSourceError("draft_ineligible", "No canonical procedure was produced; evidence remains retained")
            understanding = parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
            doc.metadata = canonical_metadata(doc.metadata, maturity="draft",
                media_owner_digest=hashlib.sha256(canonical(asdict(record.manifest.scope)).encode()).hexdigest(),
                media_source_digest=record.manifest.source_digest,
                media_goal_digest=hashlib.sha256(record.manifest.goal.encode()).hexdigest(),
                media_source_interval=asdict(record.manifest.source_interval), media_analysis_revision=record.manifest.analysis_revision,
                provenance={"trajectory_id": record.trajectory_id, "understanding_revision": understanding.revision,
                            "transition_ids": [item.transition_id for item in understanding.transitions]})
            task_text = context.task.canonical_bytes().decode()
            skill = {"name": doc.name, "skill_id": context.task.skill_id, "revision": context.task.revision,
                "document_digest": hashlib.sha256(SkillDocRenderer().render(doc).encode()).hexdigest(),
                "task_digest": context.task.content_digest()}
            pending = {"publication": {"document": SkillDocRenderer().render(doc), "skill": skill, "task": task_text}}
            record = await self.evidence.checkpoint(record, replace(record.manifest, result_json=canonical(pending),
                task_bindings_json=merge_bindings(record.manifest.task_bindings_json, reference_bindings(context.task, (record,)))), stage="publication_pending")
            preview = await self._publish(doc, skill, preview, task_text)
        record = await self.evidence.checkpoint(record, replace(record.manifest, result_json=canonical(preview)), stage="completed")
        return record, {key: value for key, value in preview.items() if key not in ("contribution", "publication")}

    async def _retained_valid(self, skill: dict[str, Any]) -> bool:
        try:
            content, companion = await asyncio.to_thread(self.documents.read_pair, skill["name"])
            task = validate_pair(SkillDocParser().parse(content), companion)
            return (task is not None and task.skill_id == skill["skill_id"] and task.revision == skill["revision"]
                    and task.content_digest() == skill["task_digest"]
                    and hashlib.sha256(content.encode()).hexdigest() == skill["document_digest"])
        except (OSError, ValueError, TypeError):
            return False

    async def _publish(self, doc: SkillDocument, skill: dict[str, Any], preview: dict[str, Any],
                       task_text: str | None = None) -> dict[str, Any]:
        if hashlib.sha256(SkillDocRenderer().render(doc).encode()).hexdigest() != skill["document_digest"]:
            raise MediaSourceError("evidence_changed", "Pending document no longer matches its exact publication identity")
        if task_text is None or validate_pair(doc, task_text.encode()) is None:
            raise MediaSourceError("draft_ineligible", "A learned skill requires its matching canonical task")
        await self._check_consent()
        await _settle_io(self.documents.save, doc, overwrite=False, task_content=task_text.encode())
        await _settle_io(self.index.invalidate)
        note_publication = getattr(self.index, "note_publication", None)
        if note_publication is not None:
            # An explicit re-learn supersedes an archive of the earlier content.
            await _settle_io(note_publication, str(skill["name"]))
        task = validate_pair(doc, task_text.encode())
        preview.update(status="draft_saved", skill=skill,
            readiness=preview.get("readiness", "requires_fresh_supervised_grounding"),
            semantic_completeness=self._completeness(task),
            ordered_stages=self._stages(task),
            next_step=f"Learned /{doc.name}. Execution requires current grounding and a concrete approved plan.")
        return preview

    @staticmethod
    def _completeness(task: TaskSpec | None) -> str:
        # An absent execution goal cannot grade the historical procedure. Its
        # confirmation requirement and questions remain intact for execution.
        goal_complete = task and (
            task.goal_source.input_kind != "task" and not task.goal_validation.clauses
            or task.goal_validation.status == "supported" and not task.goal_validation.questions)
        return "complete" if goal_complete and all(
            node.procedure for node in task.subtasks if node.kind in {"procedure", "recovery"}) and not any(
            limitation.startswith(("Temporal reinspection incomplete", "Temporal state comparison incomplete"))
            for source in task.sources for limitation in source.limitations
        ) and not any(
            item.requirement_id in {"gap-shared-stages", "gap-unassigned-transitions"} for item in task.requirements
        ) and not any(item.transition.action.basis == "unknown" and any(
            item.transition.transition_id in node.transition_ids for node in task.subtasks
            if node.kind in {"procedure", "recovery"}) for item in task.reference_trajectory.transitions
        ) and all(node.procedure or node.evidence_refs for node in task.subtasks if node.kind != "group") else "partial"

    @staticmethod
    def _stages(task: TaskSpec | None) -> list[dict[str, Any]]:
        return [{"id": node.subtask_id, "intent": node.intent, "steps": list(node.procedure)}
                for node in task.subtasks] if task else []

    async def _collection_checkpoint(self, anchor: MediaCheckpoint, key: str, entry: dict[str, Any],
                                     *, stage: str) -> MediaCheckpoint:
        collections = json.loads(anchor.manifest.collections_json)
        collections[key] = entry
        return await self.evidence.checkpoint(anchor, replace(anchor.manifest, collections_json=canonical(collections)), stage=stage)

    async def retained_collection(self, records: list[MediaCheckpoint], *, skill_name: str) -> dict[str, Any] | None:
        """Inspect an exact historical publication without current model admission.

        Its source-qualified assessment remains historical; no new selection,
        correspondence, or publication is inferred from an unavailable model.
        """
        if len(records) < 2 or not all(item.manifest.understanding_json and item.manifest.assessment_json for item in records):
            return None
        sources = []
        scope, goal = records[0].manifest.scope, records[0].manifest.goal
        for record in sorted(records, key=lambda item: item.trajectory_id):
            if record.manifest.scope != scope or record.manifest.goal != goal:
                return None
            report = json.loads(record.manifest.assessment_json)
            sources.append(asdict(CompositionSource(record.trajectory_id,
                parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json),
                report.get("decision") == "learn" and report.get("details", {}).get("generation_eligible") is True,
                record.manifest.target_skill_ref)))
        candidates = []
        for anchor in records:
            for key, entry in json.loads(anchor.manifest.collections_json or "{}").items():
                data = entry["request"]
                if data["goal"] != goal or canonical(data["sources"]) != canonical(sources):
                    continue
                previous = entry.get("result", {})
                skill = previous.get("skill") or entry.get("publication", {}).get("skill")
                if not skill or skill_name and skill_name != skill["name"]:
                    continue
                if key != hashlib.sha256(canonical([asdict(scope), data]).encode()).hexdigest():
                    raise MediaSourceError("evidence_changed", "Retained collection changed its exact owned source identity")
                contract = DemonstrationCompositionContract()
                contract.validate_input(data)
                contract.validate_result(data, entry["assessment"])
                candidates.append((anchor, key, parse_evidence(DemonstrationComposition, entry["assessment"])))
        if len(candidates) != 1:
            return None
        anchor, key, composition = candidates[0]
        return await self.finish_collection(records, anchor, key, composition,
            skill_name=skill_name)

    async def finish_collection(self, records: list[MediaCheckpoint], anchor: MediaCheckpoint, key: str,
                                composition: DemonstrationComposition, *, skill_name: str) -> dict[str, Any]:
        entry = json.loads(anchor.manifest.collections_json)[key]
        preview = {"trajectory_id": anchor.trajectory_id, "collection_id": key,
            "sources": [assessment_preview(record) for record in records], "assessment": asdict(composition),
            "unknowns": list(composition.unknowns), "next_questions": list(composition.next_questions)}
        if any(source.get("readiness") == "alignment_unassessed" for source in preview["sources"]):
            preview["readiness"] = "alignment_unassessed"
        previous = entry.get("result", {})
        if previous.get("skill"):
            valid = await self._retained_valid(previous["skill"])
            preview.update(status="draft_saved" if valid else "artifact_changed_or_unavailable", skill=previous["skill"],
                semantic_completeness=previous.get("semantic_completeness", "partial") if valid else "partial",
                ordered_stages=previous.get("ordered_stages", []) if valid else [],
                readiness=preview.get("readiness", "requires_fresh_supervised_grounding") if valid else "review_required")
        elif entry.get("publication"):
            publication = entry["publication"]
            preview = await self._publish(SkillDocParser().parse(publication["document"]), publication["skill"], preview, publication.get("task"))
        elif composition.decision != "learn":
            preview["status"] = {"skip": "no_skill", "ask": "clarification_needed", "unassessed": "evidence_retained_unassessed"}[composition.decision]
        else:
            await self._stage("Drafting and saving supported joint portable procedure")
            try:
                candidate, context = composed_candidate(tuple(records), composition, name=skill_name)
            except ValueError as exc:
                preview.update(status="evidence_retained_unassessed", readiness="review_required",
                    contract_error=str(exc), next_step="Review the joint intent, source correspondence and retained "
                    "evidence; select a bounded task without dropping intended clauses. No draft was published.")
                entry["result"] = preview
                anchor = await self._collection_checkpoint(anchor, key, entry, stage="collection_completed")
                records[next(index for index, record in enumerate(records)
                             if record.trajectory_id == anchor.trajectory_id)] = anchor
                return preview
            context = replace(context, task=replace(context.task, skill_id=key,
                task_id="task-" + hashlib.sha256(key.encode()).hexdigest(),
                subtasks=tuple(replace(node, parent_id="task-" + hashlib.sha256(key.encode()).hexdigest())
                    if node.parent_id == context.task.task_id else node for node in context.task.subtasks),
                requirements=tuple(replace(item, blocking_scope="task-" + hashlib.sha256(key.encode()).hexdigest())
                    if item.blocking_scope == context.task.task_id else item for item in context.task.requirements)))
            doc = await self.generator.generate(candidate, context)
            if doc is None:
                raise MediaSourceError("draft_ineligible", "Joint evidence does not support a procedural draft")
            doc.metadata = canonical_metadata(doc.metadata, skill_id=key, maturity="draft",
                media_goal_digest=hashlib.sha256(anchor.manifest.goal.encode()).hexdigest(),
                media_owner_digest=hashlib.sha256(canonical(asdict(anchor.manifest.scope)).encode()).hexdigest(),
                media_sources=[{"source_digest": record.manifest.source_digest, "source_interval": asdict(record.manifest.source_interval),
                                "analysis_revision": record.manifest.analysis_revision} for record in records],
                provenance={"collection_id": key, "sources": [asdict(ref) for ref in composition.selected_lessons]})
            text = SkillDocRenderer().render(doc)
            skill = {"name": doc.name, "skill_id": key, "revision": 1, "document_digest": hashlib.sha256(text.encode()).hexdigest()}
            task_text = context.task.canonical_bytes().decode()
            skill["task_digest"] = context.task.content_digest()
            entry["publication"] = {"document": text, "skill": skill, "task": task_text}
            anchor = await self.evidence.checkpoint(anchor, replace(anchor.manifest,
                task_bindings_json=merge_bindings(anchor.manifest.task_bindings_json,
                    reference_bindings(context.task, tuple(records)))), stage="collection_publication_pending")
            anchor = await self._collection_checkpoint(anchor, key, entry, stage="collection_publication_pending")
            preview = await self._publish(doc, skill, preview, task_text)
        entry["result"] = preview
        anchor = await self._collection_checkpoint(anchor, key, entry, stage="collection_completed")
        records[next(index for index, record in enumerate(records) if record.trajectory_id == anchor.trajectory_id)] = anchor
        return preview


def render_media_result(result: dict[str, Any], *, nested: bool = False) -> str:
    """Render the same finite operation outcome without an extra grading/model call."""
    def seconds(value: Any) -> str:
        return f"{value:.3f}" if isinstance(value, (int, float)) else "?"

    lines = []
    if not result.get("ok"):
        lines.append(str(result.get("error") or "Media learning could not finish."))
        if result.get("hint"):
            lines.append(str(result["hint"]))
        if result.get("choices"):
            lines.append("Available source choices: " + "; ".join(result["choices"]))
    for item in result.get("results", ()):
        status = str(item.get("status", item.get("stage", "unassessed"))).replace("_", " ").capitalize()
        lines.append(f"**{status}**")
        if item.get("summary"):
            lines.append("**Observed summary**\n\n" + str(item["summary"]))
        assessment = item.get("assessment") or {}
        details = assessment.get("details") or {}
        if assessment.get("reason"):
            lines.append("**Assessment**\n\n" + str(assessment["reason"]))
        if item.get("lessons"):
            lines.append("**Observed stages**")
        for lesson in item.get("lessons", ()):
            interval = lesson.get("interval") or {}
            lines.append(f"- {seconds(interval.get('start_s'))}–{seconds(interval.get('end_s'))} s: "
                         f"{lesson.get('description', '')}")
        for index, stage in enumerate(item.get("ordered_stages", ()), 1):
            lines.append(f"{index}. {stage['intent']}")
            lines.extend("   " + step for step in stage.get("steps", ()))
        if item.get("semantic_completeness"):
            lines.append("Understanding: " + item["semantic_completeness"])
        warnings = tuple(dict.fromkeys((*item.get("limitations", ()), *item.get("unknowns", ()),
            *assessment.get("details", {}).get("unknowns", ()))))
        if warnings:
            lines.append("**Limitations**\n\n" + "\n".join("- " + str(value) for value in warnings[:8]))
            if len(warnings) > 8:
                lines.append(f"{len(warnings) - 8} additional limitations are retained with the evidence.")
        if item.get("status") != "reinforcement_noop" and item.get("next_questions"):
            lines.append("**Open questions (draft retained)**" if item.get("skill") else "**Please clarify**")
            for index, value in enumerate(item["next_questions"], 1):
                parts = str(value).strip().splitlines()
                if parts:
                    question = f"{index}. {parts[0]}"
                    if len(parts) > 1:
                        question += "\n\n" + "\n".join("    " + part.strip() for part in parts[1:])
                    lines.append(question)
        skill = item.get("skill") or {}
        if skill.get("name"):
            lines.append(f"Skill: /{skill['name']} (revision {skill.get('revision', '?')}); task.json and SKILL.md.")
        suggestion = item.get("suggestion") or {}
        if suggestion.get("id"):
            lines.append(f"Change: {suggestion['id']} ({suggestion.get('status', 'pending')}).")
        if item.get("contract_error"):
            from leapflow.security.redact import redact_sensitive_text

            lines.append("Task contract needs review: " + redact_sensitive_text(str(item["contract_error"]), force=True))
        if item.get("next_step"):
            lines.append(str(item["next_step"]))
        elif details.get("next_step"):
            lines.append(str(details["next_step"]))
        if item.get("trajectory_id"):
            lines.append(f"Evidence: {item['trajectory_id']}")
        selected_sources = {ref["trajectory_id"] for ref in assessment.get("selected_lessons", ())}
        ignored_sources = {ref["trajectory_id"] for ref in assessment.get("ignored_lessons", ())} - selected_sources
        for index, source in enumerate(item.get("sources", ()), 1):
            label = "selected lesson evidence" if source.get("trajectory_id") in selected_sources else "ignored lesson evidence" if source.get("trajectory_id") in ignored_sources else "retained evidence"
            lines.append(f"Source {index}: {label}")
            lines.append(render_media_result({"ok": True, "results": [source]}, nested=True))
    if not nested:
        lines.append("Learning does not actuate hardware or approve execution.")
    return "\n\n".join(lines)
