# Copyright (c) Alibaba, Inc. and its affiliates.
"""Invocation-local semantic guidance and bounded historical presentation.

Pure projections accept frozen contracts and normalized returned observations.
Acquisition uses the existing scoped reader; no engine, scheduler, physical
control, model call, or durable presentation state belongs here.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import math
import time
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Mapping, Sequence

from leapflow.domain.events import RecordScope
from leapflow.domain.skill_types import SkillInvocation
from leapflow.domain.task import TaskSpec, TaskSubtask, task_dependencies
from leapflow.learning.media_source import MediaImportLimits, MediaSourceError
from leapflow.learning.task_artifact import TaskEvidenceReader

TASK_CONTEXT = "_task_execution_context"
TASK_VIEW = "_task_execution_view"
TASK_LIVE = "_task_execution_live"
TASK_BASELINE = "_task_execution_baseline"
TASK_OMITTED = "Task execution context omitted by the context budget; obligations remain unverified."
REFERENCE_CAPABILITY = "learning.task_reference"
REFERENCE_LIMIT = 4  # Existing task-reference contract, not an acquisition expansion.
REFERENCE_EDGE = 1024  # Existing historical presentation resolution.
TASK_DIAGNOSTICS = "_task_evidence_diagnostics"


class EvidenceReason(StrEnum):
    SHOWN = "shown"
    NOT_ACQUIRED = "not_acquired"
    READER_UNAVAILABLE = "reader_unavailable"
    AUTHORIZATION_RESTRICTED = "authorization_restricted"
    SHARING_RESTRICTED = "sharing_restricted"
    READER_FAILURE = "reader_failure"
    RENDERER_UNAVAILABLE = "renderer_unavailable"
    RENDER_FAILED = "render_failed"
    FRAME_UNAVAILABLE = "frame_unavailable"
    RENDER_BUDGET = "render_budget_exceeded"
    MODEL_ABSENT = "model_absent"
    MODEL_NONVISION = "model_nonvision"
    MODEL_UNQUALIFIED = "model_unqualified"
    EXPIRED = "materialization_expired"
    IMAGE_CAP = "image_cap_insufficient"
    IMAGE_CAP_OCCUPIED = "image_cap_occupied"
    CONTEXT_RETIRED = "context_budget_retired"


# Only declared reader failure codes cross the redacted presentation boundary.
_REFERENCE_FAILURE_CODES = frozenset({
    "missing_ownership", "invalid_request", "invalid_media", "invalid_interval",
    "evidence_unavailable", "evidence_changed", "evidence_signal_refused",
    "evidence_budget_exceeded", "acquisition_timeout", "reader_failure",
})


def historical_failure(selection: ReferenceSelection, reason: EvidenceReason, *,
                       code: str = "evidence_unavailable", attempted: bool = False) -> HistoricalPacket:
    """Build a safe typed envelope; raw reader exceptions never enter presentation."""
    code = code if code in _REFERENCE_FAILURE_CODES else "reader_failure"
    error = MediaSourceError(code, "Historical context unavailable; consult the redacted presentation reason")
    return HistoricalPacket(selection, failure_json=_json(error.to_result()),
                            acquisition="failed" if attempted else "not_attempted", reason=reason)

SEMANTIC_GUIDANCE = (
    "Plan the next meaningful task effect with the existing eligible tools/native planner. "
    "Compare alternatives ordinally: required whole-task outcomes and order (including future obligations), "
    "next semantic transition, declared preferences only, then economy among outcome-equivalent plans. "
    "A short prefix need not already finish the task. Historical capability advice is audit-only in the "
    "paired SKILL.md/task.json, not current execution readiness. An unavailable skill or optional evidence "
    "does not establish whole-task infeasibility: compare live declared, outcome-preserving alternatives "
    "before proposing repair. Each selected primitive still needs its own prerequisites and native admission; "
    "an alternative must not bypass consent, mandatory metric proof or uncertain effects. "
    "Map roles/relations to current affordances; do not imitate pixels, human joints, incidental timing "
    "or historical coordinates. "
    "Unknown contact, identity, measurements and outcomes stay unknown. Scores are advisory, not "
    "probabilities or numerical losses. Preserve intermediate obligations even when initial/final scenes match. "
    "A return target uses this invocation's actual initial evidence/bindings, never a later or historical scene. "
    "Committed movements, similar images and rankings do not prove checkpoints or earn trust; "
    "metric proof remains native-only. Keep existing dependency, approval and uncertain-effect recovery owners. "
    "Carry the selected existing task_subtask_id into actual programs."
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def video_task(invocation: SkillInvocation) -> TaskSpec | None:
    """Recognize published media handles plus frozen source/reference structure.

    The reader still validates exact publication/accepted lineage before bytes
    are used. A source label or a learned-document name is never provenance.
    """
    if not invocation.task_contract_json or not any(
            ref.startswith("trajectory:media-") for ref in invocation.evidence_refs):
        return None
    task = TaskSpec.parse(invocation.task_contract_json)
    return task if task.sources and task.references else None


def trajectory_ids(invocation: SkillInvocation) -> tuple[str, ...]:
    return tuple(ref.removeprefix("trajectory:") for ref in invocation.evidence_refs
                 if ref.startswith("trajectory:"))


def reference_authority(catalog: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """Use declared capability tags from this caller's catalog, not schema disclosure."""
    return tuple(sorted(str(function.get("name")) for entry in catalog
        if REFERENCE_CAPABILITY in (function := entry.get("function", entry)).get(
            "x_leapflow", {}).get("provides_capabilities", ()) and function.get("name")))


def ordered_stages(task: TaskSpec) -> tuple[TaskSubtask, ...]:
    remaining = list(task.subtasks)
    result: list[TaskSubtask] = []
    while remaining:
        ready = [node for node in remaining if set(task_dependencies(task, node.subtask_id))
                 <= {item.subtask_id for item in result}]
        if not ready:
            break  # Valid contracts are acyclic; do not manufacture a temporal order.
        result.extend(ready)
        remaining = [node for node in remaining if node not in ready]
    return tuple(node for node in result if node.kind != "group")


def stage_references(task: TaskSpec, stage: TaskSubtask) -> tuple[str, ...]:
    """Dependency order first; source PTS is comparable only within one alias."""
    transitions = [item for item in task.reference_trajectory.transitions
                   if item.transition.transition_id in stage.transition_ids]
    ordered = []
    while transitions:
        ids = {item.transition.transition_id for item in transitions}
        ready = [item for item in transitions if not set(item.transition.ordering_after) & ids]
        if not ready:
            break
        ordered.extend(ready)
        transitions = [item for item in transitions if item not in ready]
    by_id = {ref.ref_id: ref for ref in task.references}
    result = []
    for refs in [*(item.transition.evidence_refs for item in ordered), stage.evidence_refs]:
        aliases = tuple(dict.fromkeys(by_id[ref].source_alias for ref in refs))
        result.extend(ref for alias in aliases for ref in sorted(
            (ref for ref in refs if by_id[ref].source_alias == alias),
            key=lambda ref: by_id[ref].interval.start_s))
    return tuple(dict.fromkeys(result))


@dataclass(frozen=True)
class ReferenceSelection:
    focus: str
    references: tuple[tuple[str, str], ...] = ()  # owning stage, reference id
    gaps: tuple[str, ...] = ()


def select_references(task: TaskSpec, *, explicit: str = "", suggested: str = "") -> ReferenceSelection:
    stages = ordered_stages(task)
    focus = next((node for node in stages if node.subtask_id == (explicit or suggested)), None)
    if focus is None:
        focus = next(iter(stages), None)
    if focus is None:
        return ReferenceSelection("", gaps=("No attributed stage is available",))
    owned = {node.subtask_id: stage_references(task, node) for node in stages}
    selected: list[tuple[str, str]] = []

    def add(stage: str, ref: str) -> None:
        if len(selected) < REFERENCE_LIMIT and ref not in {item[1] for item in selected}:
            selected.append((stage, ref))

    local = owned[focus.subtask_id]
    if local:
        add(focus.subtask_id, local[0])
        add(focus.subtask_id, local[-1])
    gaps = []
    # Required outcomes use explicit clause evidence, never semantic/name matching.
    for node in stages:
        clauses = [clause for clause in task.goal_validation.clauses
                   if clause.kind == "task" and clause.clause_id in node.goal_clause_ids]
        anchors = tuple(ref for clause in clauses for ref in clause.claim.evidence_refs
                        if ref in owned[node.subtask_id])
        if anchors:
            add(node.subtask_id, anchors[-1])
        elif clauses:
            gaps.append(f"Stage {node.subtask_id}: exact required-outcome reference attribution unavailable")
    if len(selected) < REFERENCE_LIMIT:
        index = stages.index(focus)
        for node in stages[max(0, index - 1):index + 2]:
            if owned[node.subtask_id]:
                add(node.subtask_id, owned[node.subtask_id][-1])
    return ReferenceSelection(focus.subtask_id, tuple(selected), tuple(gaps))


@dataclass(frozen=True)
class HistoricalPacket:
    selection: ReferenceSelection
    references_json: str = "[]"
    sheet_url: str = ""
    deadline: float = 0.0  # host monotonic; never renewed by prompt preparation
    failure_json: str = ""
    limitation: str = ""
    acquisition: str = "not_attempted"
    reason: str = ""


@dataclass(frozen=True)
class ExecutionView:
    invocation: SkillInvocation
    task: TaskSpec
    explicit: str = ""
    suggested: str = ""
    facts_json: str = "{}"
    authorization: tuple[str, ...] = ()
    packet: HistoricalPacket | None = None

    @property
    def selection(self) -> ReferenceSelection:
        return select_references(self.task, explicit=self.explicit, suggested=self.suggested)

    def compact(self, *, max_chars: int, presentation: Mapping[str, Any] | None = None) -> str:
        """Fit atomically; never silently drop an obligation to preserve narrative."""
        task = self.task
        essential = {
            "invocation_id": self.invocation.invocation_id, "task_digest": self.invocation.task_digest,
            "document_digest": self.invocation.document_digest, "goal": task.task_goal,
            "goal_source": asdict(task.goal_source), "goal_validation": asdict(task.goal_validation),
            "conditions": [asdict(item) for item in task.conditions],
            "requirements": [asdict(item) for item in task.requirements],
            "roles": [asdict(item) for item in task.roles], "inputs": [asdict(item) for item in task.inputs],
            "bindings": json.loads(self.invocation.parameters_json),
            "stages": [{"id": node.subtask_id, "parent_id": node.parent_id,
                "depends_on": node.depends_on, "intent": node.intent, "kind": node.kind,
                "goal_clause_ids": node.goal_clause_ids, "checkpoint_ids": node.checkpoint_ids,
                "required_inputs": node.required_inputs} for node in task.subtasks],
            "explicit_stage": self.explicit, "ledger_suggestion": self.suggested,
            "advisory_phase": "unverified", "facts": json.loads(self.facts_json),
            "presentation": dict(presentation or {}), "guidance": SEMANTIC_GUIDANCE,
        }
        selection = self.selection
        related = {selection.focus}
        stages = ordered_stages(task)
        focus_index = next((i for i, node in enumerate(stages) if node.subtask_id == selection.focus), 0)
        related.update(node.subtask_id for node in stages[max(0, focus_index - 1):focus_index + 2])
        historical = {
            "historical_transitions": [asdict(item) for item in task.reference_trajectory.transitions
                if any(item.transition.transition_id in node.transition_ids for node in stages
                       if node.subtask_id in related)],
            "reference_gaps": selection.gaps,
            "historical_failure": json.loads(self.packet.failure_json) if self.packet and self.packet.failure_json else None,
        }
        detail = {
            "procedure": [{"id": node.subtask_id, "reviewed_steps": node.procedure,
                "reference_ids": stage_references(task, node)} for node in stages if node.subtask_id in related],
            # Historical readiness verdicts stay in the immutable audit artifact,
            # not in a regenerated execution packet masquerading as live state.
            "historical_references": json.loads(self.packet.references_json) if self.packet else [],
            "historical_limitation": self.packet.limitation if self.packet else "Publication evidence not yet prepared",
        }
        content = _json({**essential, **historical, **detail})
        if len(content) <= max_chars:
            return content
        content = _json({**essential, **historical, "detail_omitted": "Optional narrative/reference metadata omitted"})
        if len(content) <= max_chars:
            return content
        compact = _json({**essential, "detail_omitted": "Reviewed procedure/history exceeded context envelope; "
                         "inspect the exact paired SKILL.md/task.json or request explicit references"})
        if len(compact) <= max_chars:
            return compact
        return _json({"task_digest": self.invocation.task_digest, "context_omitted": TASK_OMITTED,
                      "essential_chars": len(compact)})


async def acquire_references(reader: TaskEvidenceReader, task: TaskSpec, invocation: SkillInvocation,
                             selection: ReferenceSelection, *, limits: MediaImportLimits,
                             max_bytes: int = 0) -> tuple[dict[str, Any], ...]:
    """Shared explicit/automatic acquisition with one combined byte/deadline cap."""
    references = selection.references
    envelope = max_bytes or limits.max_frame_bytes * REFERENCE_LIMIT
    if (not references or len(references) > REFERENCE_LIMIT or len({ref for _, ref in references}) != len(references)
            or not 0 < envelope <= limits.max_frame_bytes * REFERENCE_LIMIT):
        raise MediaSourceError("invalid_request", "Choose at most four unique bounded stage references")
    groups: dict[str, list[str]] = {}
    for stage, ref in references:
        groups.setdefault(stage, []).append(ref)
    result = []
    async with asyncio.timeout(limits.acquisition_timeout_s):
        for stage, refs in groups.items():
            if envelope <= 0:
                raise MediaSourceError("evidence_unavailable", "Combined historical byte envelope exhausted")
            rows = await reader.read_task_references(task, scope=invocation.scope,
                trajectory_refs=trajectory_ids(invocation), subtask_id=stage,
                reference_ids=tuple(refs), max_bytes=envelope)
            if tuple(row.get("ref_id") for row in rows) != tuple(refs):
                raise MediaSourceError("evidence_changed", "Reader returned a different reference selection")
            for row in rows:
                frame = row.get("_frame")
                size = row.get("size_bytes", len(frame) if isinstance(frame, bytes) else 0)
                if (type(size) is not int or size < 0 or size > envelope
                        or isinstance(frame, bytes) and (len(frame) > size or len(frame) > limits.max_frame_bytes)):
                    raise MediaSourceError("evidence_unavailable", "Combined historical byte envelope exceeded")
                envelope -= size
                result.append(dict(row))
    return tuple(result)


def reference_frame(reference: Mapping[str, Any]) -> dict[str, str] | None:
    """Explicit reads keep separate detail frames using the original rendering envelope."""
    content = reference.get("_frame")
    if not content:
        return None
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(io.BytesIO(content)) as image:
            image = image.convert("RGB")
            image.thumbnail((REFERENCE_EDGE, REFERENCE_EDGE))
            encoded = io.BytesIO()
            image.save(encoded, format="JPEG", quality=85)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    start = reference["source_pts"]["start_s"]
    return {"mime": "image/jpeg", "data": base64.b64encode(encoded.getvalue()).decode("ascii"),
            "label": f"historical reference {reference['ref_id']} ({reference['source_alias']}, {start:.3f} s)"}


def render_packet(selection: ReferenceSelection, references: tuple[dict[str, Any], ...], *,
                  limits: MediaImportLimits) -> HistoricalPacket:
    """One labeled derivative, never a live pixel/metrology source."""
    clean = [{key: value for key, value in row.items() if key not in {"_frame", "monotonic_deadline"}}
             for row in references]
    deadline = min((row.get("monotonic_deadline", 0.0) for row in references), default=0.0)
    sheet = ""
    reason = EvidenceReason.FRAME_UNAVAILABLE
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return HistoricalPacket(selection, _json(clean), deadline=deadline, limitation="Image renderer unavailable",
                                acquisition="succeeded", reason=EvidenceReason.RENDERER_UNAVAILABLE)
    try:
        panels = []
        for row in references:
            if not row.get("_frame"):
                continue
            with Image.open(io.BytesIO(row["_frame"])) as image:
                panel = image.convert("RGB")
                panel.thumbnail((REFERENCE_EDGE // 2, REFERENCE_EDGE // 2 - 48))
                tile = Image.new("RGB", (REFERENCE_EDGE // 2, REFERENCE_EDGE // 2), "white")
                tile.paste(panel, (0, 48))
                label = f"HISTORICAL {row['ref_id']}\n{row['source_alias']} PTS {row['source_pts']['start_s']:.3f}s"
                ImageDraw.Draw(tile).text((4, 4), label, fill="black")
                panels.append(tile)
        if panels:
            image = Image.new("RGB", (REFERENCE_EDGE if len(panels) > 1 else REFERENCE_EDGE // 2,
                REFERENCE_EDGE if len(panels) > 2 else REFERENCE_EDGE // 2), "white")
            for i, panel in enumerate(panels):
                image.paste(panel, ((i % 2) * REFERENCE_EDGE // 2, (i // 2) * REFERENCE_EDGE // 2))
            encoded = io.BytesIO()
            image.save(encoded, format="JPEG", quality=85)
            if len(encoded.getvalue()) <= limits.max_frame_bytes:
                sheet = "data:image/jpeg;base64," + base64.b64encode(encoded.getvalue()).decode("ascii")
                reason = EvidenceReason.SHOWN
            else:
                reason = EvidenceReason.RENDER_BUDGET
    except (OSError, ValueError, Image.DecompressionBombError):
        reason = EvidenceReason.RENDER_FAILED
    return HistoricalPacket(selection, _json(clean), sheet, deadline,
        limitation="Contact-sheet reduction can hide detail; historical panels are not pixel targets. "
                   "Explicit detail-reference reads remain available.", acquisition="succeeded", reason=reason)


async def prepare_history(view: ExecutionView, reader: TaskEvidenceReader | None, *,
                          limits: MediaImportLimits, authorized: bool,
                          restriction: EvidenceReason = EvidenceReason.AUTHORIZATION_RESTRICTED) -> HistoricalPacket:
    selection = view.selection
    if not authorized:
        return historical_failure(selection, restriction)
    if not isinstance(reader, TaskEvidenceReader):
        return historical_failure(selection, EvidenceReason.READER_UNAVAILABLE)
    try:
        rows = await acquire_references(reader, view.task, view.invocation, selection, limits=limits)
        return render_packet(selection, rows, limits=limits)
    except MediaSourceError as exc:
        return historical_failure(selection, EvidenceReason.READER_FAILURE,
                                  code=exc.failure.failure_code, attempted=True)
    except TimeoutError:
        return historical_failure(selection, EvidenceReason.READER_FAILURE,
                                  code="acquisition_timeout", attempted=True)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return historical_failure(selection, EvidenceReason.READER_FAILURE, code="reader_failure", attempted=True)


@dataclass(frozen=True)
class LiveImage:
    invocation_id: str
    scope: RecordScope
    tool_call_id: str
    url: str
    metadata_json: str
    deadline: float


def returned_live_image(invocation: SkillInvocation, *, scope: RecordScope, call_id: str,
                        result: Mapping[str, Any], images: Sequence[Mapping[str, str]],
                        started_mono: float) -> LiveImage | None:
    """Only an exact same-call single snapshot/mosaic can be paired automatically."""
    snapshot = result.get("result")
    if (scope != invocation.scope or len(images) != 1 or result.get("attachments_refused") or result.get("ok") is False
            or result.get("side_effect_state") != "none" or not result.get("observation")
            or not isinstance(snapshot, Mapping) or snapshot.get("historical")
            or not snapshot.get("frame") or not snapshot.get("capture_id")
            or snapshot.get("validity_timebase") != "node_remaining_duration"):
        return None
    remaining, observed = snapshot.get("valid_for_s"), snapshot.get("observed_at")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in (remaining, observed)):
        return None
    deadline = started_mono + max(0, remaining)
    if deadline <= time.monotonic():
        return None
    evidence = result.get("evidence") or {}
    if not isinstance(evidence, Mapping):
        return None
    if evidence.get("status") == "retained":
        if (evidence.get("frame") != snapshot["frame"] or evidence.get("capture_id") != snapshot["capture_id"]
                or evidence.get("observed_at") != observed):
            return None
        try:
            digest = hashlib.sha256(base64.b64decode(images[0]["data"], validate=True)).hexdigest()
        except (ValueError, KeyError):
            return None
        if evidence.get("content_hash") != digest:
            return None
        expires = evidence.get("expires_at")
        if type(expires) not in (int, float) or not math.isfinite(expires):
            return None
        deadline = min(deadline, time.monotonic() + max(0, expires - time.time()))
        if deadline <= time.monotonic():
            return None
    metadata = {key: snapshot[key] for key in ("frame", "capture_id", "camera", "observed_at",
        "valid_for_s", "validity_timebase", "width", "height", "tiles", "frames", "sync") if key in snapshot}
    metadata["producing_call_id"] = call_id
    if evidence.get("status") == "retained":
        metadata["evidence_reference"] = dict(evidence)
    return LiveImage(invocation.invocation_id, scope, call_id,
        f"data:{images[0]['mime']};base64,{images[0]['data']}", _json(metadata), deadline)


def retire_task_context(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exclude only generated task packets from forced summary/archive input."""
    if not any(message.get(TASK_CONTEXT) for message in messages):
        return messages
    return [message for message in messages if not message.get(TASK_CONTEXT)] + [
        {"role": "user", "content": TASK_OMITTED, "_volatile_context": True, "_task_context_omitted": True}]


def _image_url(part: Any) -> str:
    if isinstance(part, dict) and part.get("type") == "image_url":
        return str((part.get("image_url") or {}).get("url") or "")
    return ""


def visible_tool_images(messages: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    from leapflow.llm.image_tokens import IMAGE_PART_TYPES

    return tuple(_image_url(part) or "unmapped-image" for message in messages if message.get("_tool_attachment")
        and isinstance(message.get("content"), list) for part in message["content"]
        if isinstance(part, dict) and part.get("type") in IMAGE_PART_TYPES)


def _bounded_images(messages: list[dict[str, Any]], keep: int) -> list[dict[str, Any]]:
    """Enforce the current total cap request-locally, preserving newest ordinary images."""
    from leapflow.llm.image_tokens import IMAGE_PART_TYPES

    prepared = list(messages)
    remaining = max(0, keep)
    for index in range(len(prepared) - 1, -1, -1):
        message = prepared[index]
        if not message.get("_tool_attachment") or not isinstance(message.get("content"), list):
            continue
        content = message["content"]
        count = sum(isinstance(part, dict) and part.get("type") in IMAGE_PART_TYPES for part in content)
        retire = max(0, count - remaining)
        remaining = max(0, remaining - count)
        if not retire:
            continue
        parts = []
        for part in content:
            if retire and isinstance(part, dict) and part.get("type") in IMAGE_PART_TYPES:
                retire -= 1
            else:
                parts.append(part)
        prepared[index] = {**message, "content": [*parts, {"type": "text",
            "text": "Older tool images omitted by the current image cap; original captures are not renewed."}]}
    return prepared


def prepare_view(messages: list[dict[str, Any]], view: ExecutionView, *, live: LiveImage | None,
                 baseline: str = "", keep: int, sees_images: bool, authorized: bool,
                 max_chars: int, vision_reason: EvidenceReason = EvidenceReason.MODEL_UNQUALIFIED,
                 restriction: EvidenceReason = EvidenceReason.AUTHORIZATION_RESTRICTED) -> list[dict[str, Any]]:
    """Synchronous request-only adapter; generic requested images always keep priority."""
    prepared = _bounded_images([message for message in messages if not message.get(TASK_CONTEXT)
                               and not message.get("_task_context_omitted")], keep)
    existing = visible_tool_images(prepared)
    now = time.monotonic()
    applicable = bool(live and live.invocation_id == view.invocation.invocation_id
                      and live.scope == view.invocation.scope and live.deadline > now)
    live_visible = bool(applicable and live.url in existing)
    packet = view.packet
    parts = []
    # Re-present the exact live view first, only in spare slots; requested images keep priority.
    if applicable and not live_visible and authorized and sees_images and len(existing) < keep:
        parts.append({"type": "image_url", "image_url": {"url": live.url}})
        live_visible = True
    history = bool(packet and packet.sheet_url and packet.deadline > now and authorized
                   and sees_images and keep >= 2 and len(existing) + len(parts) < keep)
    if history and packet.sheet_url not in existing:
        parts.insert(0, {"type": "image_url", "image_url": {"url": packet.sheet_url}})
    reason = EvidenceReason.SHOWN
    if not authorized:
        reason = restriction
    elif not packet:
        reason = EvidenceReason.NOT_ACQUIRED
    elif not packet.sheet_url:
        reason = packet.reason or EvidenceReason.FRAME_UNAVAILABLE
    elif not sees_images:
        reason = vision_reason
    elif packet.deadline <= now:
        reason = EvidenceReason.EXPIRED
    elif keep < 2:
        reason = EvidenceReason.IMAGE_CAP
    elif not history:
        reason = EvidenceReason.IMAGE_CAP_OCCUPIED
    selection = packet.selection if packet else view.selection
    diagnostics = {
        "invocation_id": view.invocation.invocation_id, "task_digest": view.invocation.task_digest,
        "selected_reference_ids": [ref for _, ref in selection.references],
        "selection_count": len(selection.references),
        "acquisition": packet.acquisition if packet else "not_attempted",
        "acquired_count": len(json.loads(packet.references_json)) if packet else 0,
        "failure_code": json.loads(packet.failure_json).get("failure_code", "") if packet and packet.failure_json else "",
        "historical_reason": str(reason), "image_cap": max(0, keep), "priority_images": len(existing),
    }
    status = {"historical_sheet": "shown" if history else "omitted",
        "diagnostics": diagnostics,
        "live_image": "shown" if live_visible else "stale/unpaired/missing/omitted",
        "live_identity": json.loads(live.metadata_json) if applicable else None,
        "initial_baseline": json.loads(baseline) if baseline else None,
        "historical_references": json.loads(packet.references_json) if packet else [],
        "historical_limitation": packet.limitation if packet else "not acquired"}
    text = view.compact(max_chars=max_chars, presentation=status)
    omitted = "context_omitted" in json.loads(text)
    if omitted:
        parts = []  # No unlabeled image survives an atomic essential-context omission.
        diagnostics = {**diagnostics, "historical_reason": str(EvidenceReason.CONTEXT_RETIRED)}
    content: Any = [{"type": "text", "text": text}, *parts] if parts else text
    prepared.append({"role": "user", "content": content, "_volatile_context": True,
                     TASK_CONTEXT: not omitted, "_tool_attachment": True, TASK_DIAGNOSTICS: diagnostics,
                     **({"_task_context_omitted": True} if omitted else {})})
    return prepared


def presentation_status(messages: Sequence[Mapping[str, Any]], view: ExecutionView,
                        live: LiveImage | None, *, acquisition: Mapping[str, Any] | None = None) -> dict[str, Any]:
    urls = visible_tool_images(messages)
    context_visible = any(message.get(TASK_CONTEXT) for message in messages)
    historical_visible = bool(view.packet and view.packet.sheet_url and view.packet.sheet_url in urls)
    diagnostics = next((dict(message[TASK_DIAGNOSTICS]) for message in reversed(messages)
                        if TASK_DIAGNOSTICS in message), dict(acquisition or {}))
    if historical_visible:
        diagnostics["historical_reason"] = str(EvidenceReason.SHOWN)
    elif not context_visible or diagnostics.get("historical_reason") == EvidenceReason.SHOWN:
        diagnostics["historical_reason"] = str(EvidenceReason.CONTEXT_RETIRED)
    return {**diagnostics, "invocation_id": view.invocation.invocation_id, "task_digest": view.invocation.task_digest,
            "context_visible": context_visible, "historical_sheet_visible": historical_visible,
            "live_image_visible": bool(live and live.invocation_id == view.invocation.invocation_id
                and live.scope == view.invocation.scope and live.url in urls), "tool_images": len(urls)}
