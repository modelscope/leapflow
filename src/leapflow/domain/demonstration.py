# Copyright (c) Alibaba, Inc. and its affiliates.
"""Immutable, bounded historical understanding and advisory correspondence.

These contracts describe evidence, never executable plans or physical authority.
Historical intervals are source-relative seconds, not runtime observation clocks.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import MISSING, asdict, dataclass, fields, is_dataclass, replace
from types import UnionType
from typing import Any, Literal, Mapping, Union, get_args, get_origin, get_type_hints


@dataclass(frozen=True)
class EvidenceLimits:
    """Serialization ceilings, supplied by the operation's configured budget."""

    max_bytes: int = 131072
    max_items: int = 128
    # A persisted aggregate (e.g. a task with one reference per sampled frame) holds
    # nested records; each costs several nodes, so its bound is not one array's.
    max_nodes: int = 512
    # Words a model may leave between two quoted goal clauses (", and", "; then").
    max_clause_connector_words: int = 3
    max_text_chars: int = 4096


@dataclass(frozen=True)
class SourceInterval:
    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        if (isinstance(self.start_s, bool) or isinstance(self.end_s, bool)
                or not math.isfinite(self.start_s) or not math.isfinite(self.end_s)
                or self.start_s < 0 or self.end_s < self.start_s):
            raise ValueError("Invalid source-relative interval")
        # JSON round-trips must preserve content identity for numerically equal times.
        object.__setattr__(self, "start_s", float(self.start_s))
        object.__setattr__(self, "end_s", float(self.end_s))

    def contains(self, other: SourceInterval) -> bool:
        return self.start_s <= other.start_s <= other.end_s <= self.end_s


@dataclass(frozen=True)
class EvidenceClaim:
    """An observed statement or an explicitly uncertain model hypothesis."""

    text: str
    basis: Literal["observed", "inferred", "unknown"]
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.basis not in ("observed", "inferred", "unknown"):
            raise ValueError("Invalid claim basis")
        if self.basis != "unknown" and not self.evidence_refs:
            raise ValueError("An observed or inferred claim requires inspected evidence")


@dataclass(frozen=True)
class EvidenceRegion:
    """A source-image-relative detail hypothesis, never a metric or live target."""

    evidence_refs: tuple[str, ...]
    window: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        left, top, right, bottom = self.window
        if (len(self.evidence_refs) != 1 or not self.evidence_refs[0]
                or any(isinstance(value, bool) or not math.isfinite(value) for value in self.window)
                or not 0 <= left < right <= 1 or not 0 <= top < bottom <= 1):
            raise ValueError("A detail region requires one inspected image and a nonempty unit left/top/right/bottom window")


@dataclass(frozen=True)
class DemonstrationRole:
    role_id: str
    description: str
    image_regions: tuple[EvidenceRegion, ...] = ()


@dataclass(frozen=True)
class DemonstrationTransition:
    transition_id: str
    interval: SourceInterval
    roles: tuple[str, ...]
    before: tuple[EvidenceClaim, ...]
    after: tuple[EvidenceClaim, ...]
    action: EvidenceClaim
    effect: EvidenceClaim
    intent: tuple[EvidenceClaim, ...] = ()
    ordering_after: tuple[str, ...] = ()
    uncertainties: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class DemonstrationLesson:
    """A supported reusable contribution, possibly a constraint or recovery."""

    lesson_id: str
    description: str
    interval: SourceInterval
    transition_ids: tuple[str, ...]
    procedure: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    kind: Literal["procedure", "recovery", "constraint", "observation"] = "procedure"
    preconditions: tuple[str, ...] = ()
    postconditions: tuple[str, ...] = ()
    uncertainties: tuple[str, ...] = ()
    evidence_sufficient: bool = False
    goal_relevance: Literal["relevant", "irrelevant", "uncertain", "unspecified"] = "unspecified"
    novelty: Literal["new", "reinforces", "covered", "contradicts", "unassessed"] = "unassessed"
    existing_skill_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class GoalClause:
    clause_id: str
    text: str
    support: Literal["supported", "partial", "contradicted", "unassessed"]
    claim: EvidenceClaim
    # Framing (learning instructions, politeness, context) is attributed but decomposes into nothing.
    kind: Literal["task", "framing"] = "task"
    # Source spans are projected from the clause texts; a model never counts offsets.
    source_start: int = 0
    source_end: int = 0


@dataclass(frozen=True)
class IntentCondition:
    condition_id: str
    text: str
    role_id: str
    scope: Literal["initial", "checkpoint", "terminal"]
    mandatory: bool = True
    metric_required: bool = False


@dataclass(frozen=True)
class IntentSubtask:
    subtask_id: str
    parent_id: str
    depends_on: tuple[str, ...]
    kind: Literal["group", "procedure", "observation", "recovery"]
    intent: str
    lesson_ids: tuple[str, ...] = ()
    checkpoint_ids: tuple[str, ...] = ()
    required_inputs: tuple[str, ...] = ()
    goal_clause_ids: tuple[str, ...] = ()
    # Explicit historical attribution, independent of a reusable lesson's scope.
    transition_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskIntent:
    """PRIMARY's advisory interpretation; authoritative identity is assigned by host."""

    input_kind: Literal["task", "learning_only", "unspecified"]
    task_type: str
    task_goal: str
    clauses: tuple[GoalClause, ...] = ()
    questions: tuple[str, ...] = ()
    subtasks: tuple[IntentSubtask, ...] = ()
    conditions: tuple[IntentCondition, ...] = ()
    required_runtime_inputs: tuple[str, ...] = ()


def _fold_with_offsets(text: str) -> tuple[str, list[int]]:
    """Lowercase letters/digits only, with each folded character's source offset."""
    folded, offsets = [], []
    for index, char in enumerate(text):
        if char.isalnum():
            folded.append(char.lower())
            offsets.append(index)
    return "".join(folded), offsets


def project_goal_clauses(clauses: tuple[GoalClause, ...], goal: str,
                         *, limits: EvidenceLimits = EvidenceLimits()) -> tuple[GoalClause, ...]:
    """Project each clause onto the goal, ignoring case, punctuation and spacing.

    A clause is the goal's own words: the returned text is the exact source slice and
    the spans are located here, never counted by a model. Clauses follow each other over
    at most a few connector words, so they still attribute the complete goal. A lead-in
    no clause attributes ("Learn the demonstrated task: ...") is kept as framing rather
    than demanded of the model.
    """
    folded_goal, offsets = _fold_with_offsets(goal)
    projected, cursor = [], 0
    for clause in clauses:
        folded_clause = _fold_with_offsets(clause.text)[0]
        index = folded_goal.find(folded_clause, cursor) if folded_clause else -1
        if index < 0:
            raise ValueError(
                f"Goal clause {clause.clause_id!r} does not quote the goal in order. "
                "Copy clauses[].text verbatim from request.goal after the previous clause; "
                "do not paraphrase from task_goal/video. Attribute clarification wording too.")
        if index > cursor:
            gap = goal[offsets[cursor - 1] + 1:offsets[index]] if cursor else goal[:offsets[index]]
            if cursor and len(gap.split()) > limits.max_clause_connector_words:
                raise ValueError(f"Goal clause {clause.clause_id!r} is not a verbatim segment of the goal after the previous clause")
            if not cursor:
                projected.append(GoalClause("lead-in", goal[offsets[0]:offsets[index - 1] + 1], kind="framing",
                    support="unassessed", claim=EvidenceClaim("Goal lead-in no clause attributes", "unknown"),
                    source_start=offsets[0], source_end=offsets[index - 1] + 1))
        start, end = offsets[index], offsets[index + len(folded_clause) - 1] + 1
        cursor = index + len(folded_clause)
        projected.append(replace(clause, text=goal[start:end], source_start=start, source_end=end))
    remaining = goal[offsets[cursor]:] if cursor < len(offsets) else ""
    if folded_goal[cursor:]:
        raise ValueError(f"Goal clauses must cover the complete goal; {len(remaining.strip())} characters follow the last clause")
    return tuple(projected)


def normalized_intent(intent: TaskIntent, goal: str) -> TaskIntent:
    """A task intent over a goal speaks the goal's own words with projected clause spans."""
    if not goal or intent.input_kind != "task":
        return intent
    return replace(intent, task_goal=goal, clauses=project_goal_clauses(intent.clauses, goal))


def validate_intent(intent: TaskIntent, goal: str, evidence_refs: tuple[str, ...]) -> None:
    if intent.input_kind == "task" and not intent.task_goal.strip():
        raise ValueError("Task intent requires a goal; learning-only or unspecified intent may omit it")
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", intent.task_type):
        raise ValueError("Task intent requires lowercase kebab-case classification (unassessed is valid)")
    intent = normalized_intent(intent, goal)
    _validate_intent_hierarchy(intent.subtasks)
    ids = [clause.clause_id for clause in intent.clauses]
    if len(ids) != len(set(ids)) or any(not item for item in ids):
        raise ValueError("Goal clause identifiers must be distinct")
    for clause in intent.clauses:
        if not set(clause.claim.evidence_refs) <= set(evidence_refs):
            raise ValueError("Goal clause references uninspected evidence")
        if not clause.text or not 0 <= clause.source_start <= clause.source_end <= len(goal):
            raise ValueError("Invalid goal clause source span")
    if any(clause.support == "contradicted" for clause in intent.clauses) and not intent.questions:
        raise ValueError("Conflicting goal evidence requires clarification")
    covered = set()
    for node in intent.subtasks:
        if not set(node.goal_clause_ids) <= set(ids) or node.kind == "group" and node.goal_clause_ids:
            raise ValueError("Goal clauses must reference descriptive leaves, not groups or unknown clauses")
        covered.update(node.goal_clause_ids)
    if intent.input_kind == "task" and goal and {clause.clause_id for clause in intent.clauses
                                                         if clause.kind == "task"} != covered:
        raise ValueError("Every intended goal clause requires an explicit subtask, including unresolved clauses")
    # A milestone no stage verifies can never be checked; the repair names the ids to map.
    unclaimed = sorted(item.condition_id for item in intent.conditions if item.scope == "checkpoint"
                       and not any(item.condition_id in node.checkpoint_ids for node in intent.subtasks))
    if unclaimed and any(node.kind != "group" for node in intent.subtasks):
        raise ValueError("Checkpoint conditions claimed by no stage checkpoint_ids: " + ", ".join(unclaimed))


def _validate_intent_hierarchy(subtasks: tuple[IntentSubtask, ...]) -> None:
    """Validate descriptive stage structure before it leaves the model repair boundary."""
    nodes = {node.subtask_id: node for node in subtasks}
    if len(nodes) != len(subtasks) or any(not identity for identity in nodes):
        raise ValueError("Subtask identifiers must be distinct and nonempty")
    for node in subtasks:
        if (node.parent_id and node.parent_id not in nodes or node.parent_id == node.subtask_id
                or not set(node.depends_on) <= nodes.keys() or node.subtask_id in node.depends_on):
            raise ValueError(f"Subtask {node.subtask_id} has an unresolved parent or dependency")
        parent = nodes.get(node.parent_id)
        if parent is not None and parent.kind != "group":
            raise ValueError(f"Subtask {node.subtask_id}: parent_id must name a group, not {parent.subtask_id}; "
                             "use parent_id='' for root stages and depends_on for preceding stages")
        if node.kind == "group" and (node.checkpoint_ids or not any(
                child.parent_id == node.subtask_id for child in subtasks)):
            raise ValueError(f"Subtask group {node.subtask_id} must have children and no checkpoints")
    for edges in ({node.subtask_id: {node.parent_id} - {""} for node in subtasks},
                  {node.subtask_id: set(node.depends_on) for node in subtasks}):
        while edges:
            ready = {identity for identity, prior in edges.items() if not prior}
            if not ready:
                raise ValueError("Cyclic task intent hierarchy or dependencies")
            edges = {identity: prior - ready for identity, prior in edges.items() if identity not in ready}


@dataclass(frozen=True)
class DemonstrationUnderstanding:
    source_digest: str
    source_interval: SourceInterval
    revision: str
    summary: str
    inspected_intervals: tuple[SourceInterval, ...]
    omitted_intervals: tuple[SourceInterval, ...]
    roles: tuple[DemonstrationRole, ...]
    transitions: tuple[DemonstrationTransition, ...]
    lessons: tuple[DemonstrationLesson, ...]
    decision: Literal["learn", "ask", "skip", "unassessed"]
    reason: str
    selected_lesson_ids: tuple[str, ...] = ()
    task_candidates: tuple[EvidenceClaim, ...] = ()
    actor_observations: tuple[EvidenceClaim, ...] = ()
    alternative_explanations: tuple[str, ...] = ()
    unknowns: tuple[str, ...] = ()
    next_questions: tuple[str, ...] = ()
    ignored_intervals: tuple[SourceInterval, ...] = ()
    negative_scope_complete: bool = False
    value: float = 0.0
    evidence_confidence: float = 0.0
    novelty_evidence_refs: tuple[str, ...] = ()
    task_intent: tuple[TaskIntent, ...] = ()

    def content_digest(self) -> str:
        return hashlib.sha256(evidence_json(self).encode()).hexdigest()

    def selected_lessons(self) -> tuple[DemonstrationLesson, ...]:
        selected = set(self.selected_lesson_ids)
        return tuple(lesson for lesson in self.lessons if lesson.lesson_id in selected)


@dataclass(frozen=True)
class FlowMatch:
    """One demonstrated transition mapped to declared capabilities, or a gap."""

    transition_id: str
    status: Literal["matched", "adaptation_required", "blocked", "unresolved"]
    role_correspondences: tuple[tuple[str, str], ...] = ()
    capability_chain: tuple[str, ...] = ()
    required_observations: tuple[str, ...] = ()
    expected_conditions: tuple[str, ...] = ()
    verification_conditions: tuple[str, ...] = ()
    adaptations: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    unresolved_requirements: tuple[str, ...] = ()
    basis: Literal["model_hypothesis"] = "model_hypothesis"
    prerequisite_bindings: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class HistoricalRefinement:
    """A decisive source interval to inspect, never a replacement historical claim."""

    transition_id: str
    question: str
    interval: SourceInterval


@dataclass(frozen=True)
class ObservationRefinement:
    """A proposed declared passive observation; code and ordinary gates decide access."""

    transition_id: str
    question: str
    capability_ref: str
    arguments_json: str = "{}"


@dataclass(frozen=True)
class FlowAlignment:
    demonstration_revision: str
    structural_digest: str
    selected_workcell: str
    compared_workcells: tuple[str, ...]
    matches: tuple[FlowMatch, ...]
    # The matched transition ids; derived from matches, never echoed separately by a model.
    coverage: tuple[str, ...] = ()
    remaining_questions: tuple[str, ...] = ()
    model_revision: str = ""
    policy_revision: str = ""
    live_evidence_refs: tuple[str, ...] = ()
    historical_requests: tuple[HistoricalRefinement, ...] = ()
    observation_requests: tuple[ObservationRefinement, ...] = ()


def evidence_schema(expected: Any, *, limits: EvidenceLimits = EvidenceLimits()) -> dict[str, Any]:
    """Generate the model's strict JSON schema from the same immutable contract."""
    origin = get_origin(expected)
    args = get_args(expected)
    if origin is Literal:
        return {"type": "string", "enum": list(args)}
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return {"type": "array", "items": evidence_schema(args[0], limits=limits), "maxItems": limits.max_items}
        if not args or any(item != args[0] for item in args):
            raise ValueError("Portable evidence schemas require homogeneous tuple items")
        return {"type": "array", "items": evidence_schema(args[0], limits=limits),
                "minItems": len(args), "maxItems": len(args)}
    if is_dataclass(expected):
        hints = get_type_hints(expected)
        return {"type": "object", "additionalProperties": False,
                "properties": {item.name: evidence_schema(hints[item.name], limits=limits) for item in fields(expected)},
                "required": [item.name for item in fields(expected)
                             if item.default is MISSING and item.default_factory is MISSING]}
    return {str: {"type": "string", "maxLength": limits.max_text_chars},
            bool: {"type": "boolean"}, float: {"type": "number"}, int: {"type": "integer"}}[expected]


def evidence_json(value: Any) -> str:
    """Deterministic serialization for an existing manifest or digest address."""
    return json.dumps(asdict(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def decode_evidence(expected: Any, value: Any, *, limits: EvidenceLimits) -> Any:
    """Strict dataclass JSON decoding; never coerce arbitrary model values.

    This is serialization validation, not semantic validation or a predicate DSL.
    Unknown fields and oversized collections fail rather than silently disappearing.
    """
    origin = get_origin(expected)
    args = get_args(expected)
    if origin in (UnionType, Union):
        if value is None and type(None) in args:
            return None
        for kind in args:
            if kind is type(None):
                continue
            try:
                return decode_evidence(kind, value, limits=limits)
            except ValueError:
                continue
        raise ValueError("Invalid optional evidence value")
    if origin is Literal:
        if isinstance(value, str):
            # Spelling variants of a declared value (case, hyphens, spaces) name the same value.
            folded = value.strip().lower().replace("-", "_").replace(" ", "_")
            matches = [arg for arg in args if str(arg).lower() == folded]
            if len(matches) == 1:
                return matches[0]
        raise ValueError(f"Expected one of {args}; got {str(value)[:48]!r}")
    if origin is tuple:
        if not isinstance(value, (list, tuple)) or len(value) > limits.max_items:
            raise ValueError("Invalid or oversized evidence collection")
        if len(args) == 2 and args[1] is Ellipsis:
            decoded = []
            for index, item in enumerate(value):
                try:
                    decoded.append(decode_evidence(args[0], item, limits=limits))
                except ValueError as exc:
                    # A repair pass is told which item failed, never only the private text.
                    raise ValueError(f"[{index}]: {exc}") from exc
            return tuple(decoded)
        if len(value) != len(args):
            raise ValueError("Invalid evidence tuple length")
        return tuple(decode_evidence(kind, item, limits=limits) for kind, item in zip(args, value))
    if is_dataclass(expected):
        if not isinstance(value, Mapping):
            raise ValueError("Expected an evidence object")
        declarations = {item.name for item in fields(expected)}
        if set(value).difference(declarations):
            raise ValueError("Unknown evidence fields")
        hints = get_type_hints(expected)
        decoded = {}
        for key, item in value.items():
            try:
                decoded[key] = decode_evidence(hints[key], item, limits=limits)
            except ValueError as exc:
                # Name the failing field: a repair pass is told where, never the private text.
                raise ValueError(f"{key}: {exc}") from exc
        try:
            return expected(**decoded)
        except TypeError as exc:
            absent = sorted(field.name for field in fields(expected)
                            if field.default is MISSING and field.default_factory is MISSING
                            and field.name not in decoded)
            names = f": {', '.join(absent)}" if absent else ""
            raise ValueError(f"Missing required evidence fields{names}") from exc
    if expected is str:
        if not isinstance(value, str) or len(value) > limits.max_text_chars:
            raise ValueError("Invalid or oversized evidence text")
        return value
    if expected is bool:
        if type(value) is not bool:
            raise ValueError("Expected an evidence boolean")
        return value
    if expected is int:
        if type(value) is not int:
            raise ValueError("Expected an evidence integer")
        return value
    if expected is float:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Expected a finite evidence number")
        return float(value)
    raise ValueError(f"Unsupported evidence field type: {expected}")


def parse_evidence(expected: Any, value: str | Mapping[str, Any], *,
                   limits: EvidenceLimits = EvidenceLimits()) -> Any:
    """Read bounded JSON, allowing only an enclosing Markdown JSON fence."""
    if isinstance(value, str):
        if len(value.encode()) > limits.max_bytes:
            raise ValueError("Evidence exceeds byte budget")
        text = value.strip()
        if text.startswith("```json\n") and text.endswith("```"):
            text = text[len("```json\n"):-3].strip()
        def unique_pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, item in items:
                if key in result:
                    raise ValueError("Duplicate evidence JSON key")
                result[key] = item
            return result

        try:
            value = json.loads(text, object_pairs_hook=unique_pairs)
        except RecursionError as exc:
            raise ValueError("Evidence exceeds JSON nesting limits") from exc
    if not isinstance(value, Mapping):
        raise ValueError("Expected an evidence object")
    try:
        encoded_size = len(json.dumps(value, allow_nan=False).encode())
    except (RecursionError, TypeError) as exc:
        raise ValueError("Invalid evidence JSON") from exc
    if encoded_size > limits.max_bytes:
        raise ValueError("Evidence exceeds byte budget")
    return decode_evidence(expected, value, limits=limits)


def validate_understanding(
    understanding: DemonstrationUnderstanding, *, source_digest: str,
    source_interval: SourceInterval, evidence_refs: tuple[str, ...],
    compared_skill_refs: tuple[str, ...] = (),
    evidence_intervals: tuple[tuple[str, SourceInterval], ...] = (),
) -> None:
    """Check source identity, coverage, evidence access, and internal references.

    Structural validity does not prove that the model understood the footage.
    The caller supplies only consented, actually inspected references.
    """
    if (understanding.source_digest != source_digest
            or understanding.source_interval != source_interval or not understanding.revision):
        raise ValueError("Understanding does not match the admitted source revision")
    if not 0 <= understanding.value <= 1 or not 0 <= understanding.evidence_confidence <= 1:
        raise ValueError("Invalid advisory score")
    allowed_refs = set(evidence_refs)

    def require_refs(refs: tuple[str, ...], where: str) -> None:
        # Name the culprit: the repair pass and the operator can act on a reference, never on
        # a verdict over a whole understanding.
        unknown = sorted(set(refs) - allowed_refs)
        if unknown:
            raise ValueError(f"{where} cites evidence references that were not inspected: "
                             + ", ".join(unknown[:8]))

    def unique_ids(items: tuple[Any, ...], field: str) -> set[str]:
        identifiers = [getattr(item, field) for item in items]
        if any(not identifier for identifier in identifiers) or len(set(identifiers)) != len(identifiers):
            raise ValueError("Missing or duplicate demonstration identifiers")
        return set(identifiers)

    role_ids = unique_ids(understanding.roles, "role_id")
    for role in understanding.roles:
        for region in role.image_regions:
            require_refs(region.evidence_refs, "Role image region")
    transition_ids = unique_ids(understanding.transitions, "transition_id")
    lesson_ids = unique_ids(understanding.lessons, "lesson_id")
    if not set(understanding.selected_lesson_ids).issubset(lesson_ids):
        raise ValueError("Unknown selected lesson")
    intervals = (*understanding.inspected_intervals, *understanding.omitted_intervals,
                 *understanding.ignored_intervals)
    if any(not source_interval.contains(interval) for interval in intervals):
        raise ValueError("Coverage lies outside the selected source interval")
    if any(not any(inspected.contains(ignored) for inspected in understanding.inspected_intervals)
           for ignored in understanding.ignored_intervals):
        raise ValueError("Ignored interval was not actually inspected")
    for inspected in understanding.inspected_intervals:
        for omitted in understanding.omitted_intervals:
            if max(inspected.start_s, omitted.start_s) < min(inspected.end_s, omitted.end_s):
                raise ValueError("Inspected and omitted coverage overlap")
    claims = [*understanding.task_candidates, *understanding.actor_observations]
    for transition in understanding.transitions:
        _validate_transition_coverage(transition, source_interval, understanding.inspected_intervals, evidence_intervals)
        if not set(transition.roles).issubset(role_ids):
            raise ValueError("Unknown transition role")
        if (not set(transition.ordering_after).issubset(transition_ids)
                or transition.transition_id in transition.ordering_after):
            raise ValueError("Invalid transition ordering reference")
        claims.extend((*transition.before, *transition.after, transition.action,
                       transition.effect, *transition.intent))
        require_refs(transition.evidence_refs, f"transition {transition.transition_id}")
    # A cycle cannot establish a reusable ordering constraint.
    predecessors = {item.transition_id: set(item.ordering_after) for item in understanding.transitions}
    while predecessors:
        ready = {identifier for identifier, prior in predecessors.items() if not prior}
        if not ready:
            raise ValueError("Cyclic demonstration ordering")
        predecessors = {identifier: prior - ready for identifier, prior in predecessors.items() if identifier not in ready}
    for lesson in understanding.lessons:
        if not source_interval.contains(lesson.interval) or not set(lesson.transition_ids).issubset(transition_ids):
            raise ValueError("Invalid lesson interval or transition reference")
        if any(not lesson.interval.contains(item.interval) for item in understanding.transitions
               if item.transition_id in lesson.transition_ids):
            raise ValueError("Lesson excludes its supporting transition")
        if not set(lesson.existing_skill_refs).issubset(compared_skill_refs):
            raise ValueError("Unknown compared skill revision")
        if lesson.novelty != "unassessed" and lesson.novelty != "new" and not lesson.existing_skill_refs:
            raise ValueError("Novelty judgment lacks a compared skill revision")
        if lesson.evidence_sufficient and (not lesson.evidence_refs or not lesson.transition_ids):
            raise ValueError("Supported lesson lacks evidence")
        require_refs(lesson.evidence_refs, f"lesson {lesson.lesson_id}")
    for claim in claims:
        require_refs(claim.evidence_refs, f"claim {claim.text[:48]!r}")
    # Novelty is judged against the compared skill revisions: citing one is that evidence, not an uninspected source.
    require_refs(tuple(ref for ref in understanding.novelty_evidence_refs if ref not in compared_skill_refs),
                 "novelty_evidence_refs")
    if len(understanding.task_intent) > 1:
        raise ValueError("Understanding may carry one task intent")
    for intent in understanding.task_intent:
        for clause in intent.clauses:
            require_refs(clause.claim.evidence_refs, f"task clause {clause.clause_id}")
        # Shared lessons are valid; explicit transition attribution can separate their stages.
        lessons_by_id = {lesson.lesson_id: lesson for lesson in understanding.lessons}
        transitions_by_id = {item.transition_id: item for item in understanding.transitions}
        for node in intent.subtasks:
            if not set(node.lesson_ids) <= lesson_ids:
                raise ValueError("Subtask references an unknown historical lesson")
            supported = {ref for name in node.lesson_ids for ref in lessons_by_id[name].transition_ids}
            if len(set(node.transition_ids)) != len(node.transition_ids) or not set(node.transition_ids) <= supported:
                raise ValueError(f"Subtask {node.subtask_id} must cite distinct transitions from its historical lessons")
            spans = [transitions_by_id[ref].interval.start_s for ref in node.transition_ids]
            if spans != sorted(spans):
                raise ValueError(f"Subtask {node.subtask_id} transition attribution reverses source order")
    if understanding.negative_scope_complete:
        coverage = sorted(understanding.inspected_intervals, key=lambda interval: interval.start_s)
        covered_until = source_interval.start_s
        for interval in coverage:
            if interval.start_s > covered_until:
                raise ValueError("Negative judgment has a gap in inspected coverage")
            covered_until = max(covered_until, interval.end_s)
        if covered_until < source_interval.end_s or understanding.omitted_intervals:
            raise ValueError("Negative judgment exceeds actual inspected coverage")


def _validate_transition_coverage(transition: DemonstrationTransition, source: SourceInterval,
                                  inspected: tuple[SourceInterval, ...],
                                  evidence_intervals: tuple[tuple[str, SourceInterval], ...]) -> None:
    if not source.contains(transition.interval):
        raise ValueError("Transition lies outside inspected source coverage")
    if any(interval.contains(transition.interval) for interval in inspected):
        return
    # Two sampled states can support a relation change, not the unseen intervening
    # action. Keep that bridge explicitly uncertain and retain the omitted interval.
    endpoints = (transition.interval.start_s, transition.interval.end_s)
    if (not all(any(item.start_s <= time <= item.end_s for item in inspected) for time in endpoints)
            or transition.action.basis == "observed" or not transition.uncertainties
            or not transition.evidence_refs or not evidence_intervals):
        raise ValueError("Transition lies outside inspected source coverage")
    # Distinct inspected times can share identical bytes. Endpoint coverage below,
    # not content-hash cardinality, establishes both temporal observations.
    selected = [interval for ref, interval in evidence_intervals if ref in transition.evidence_refs]
    # Give the repair pass an exact supplied citation, not a rounded timestamp.
    missing = [time for time in endpoints if not any(item.start_s <= time <= item.end_s for item in selected)]
    if missing:
        time = missing[0]
        refs = [ref for ref, interval in evidence_intervals if interval.start_s <= time <= interval.end_s]
        remedy = (f"add {refs[0]} to evidence_refs" if refs else
                  "use an exact supplied view time and its evidence_ref; no supplied view covers this time")
        raise ValueError(f"Sparse transition {transition.transition_id}: endpoint {time!r} s: {remedy}. "
                         "Check both endpoints of every sparse transition; preserve gap uncertainty.")
