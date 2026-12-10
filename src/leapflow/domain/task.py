# Copyright (c) Alibaba, Inc. and its affiliates.
"""Portable descriptive task contract. No scheduler, physics or permission semantics."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Literal

from leapflow.domain.demonstration import (
    DemonstrationTransition, EvidenceClaim, EvidenceLimits, GoalClause,
    IntentCondition, SourceInterval, _validate_transition_coverage, evidence_json, parse_evidence,
    project_goal_clauses,
)

TASK_SCHEMA = "leapflow.task.v1"
TASK_FILENAME = "task.json"


@dataclass(frozen=True)
class GoalSource:
    origin: Literal["cli", "user", "video_inferred"]
    source_ref: str
    input_kind: Literal["task", "learning_only", "unspecified"]
    confirmation_required: bool = True


@dataclass(frozen=True)
class GoalValidation:
    status: Literal["supported", "partial", "contradicted", "unassessed"]
    clauses: tuple[GoalClause, ...] = ()
    questions: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskRole:
    role_id: str
    description: str
    source_alias: str
    selector_input: str


@dataclass(frozen=True)
class TaskInput:
    name: str
    type: Literal["selector", "requirement", "precision", "binding"]
    description: str
    required: bool = True


@dataclass(frozen=True)
class TaskSubtask:
    subtask_id: str
    parent_id: str
    depends_on: tuple[str, ...]
    kind: Literal["group", "procedure", "observation", "recovery"]
    intent: str
    procedure: tuple[str, ...] = ()
    transition_ids: tuple[str, ...] = ()
    checkpoint_ids: tuple[str, ...] = ()
    required_inputs: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    goal_clause_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskRequirement:
    requirement_id: str
    text: str
    category: Literal["constraint", "historical_gap", "runtime_unknown"]
    blocking_scope: str
    claim: EvidenceClaim


@dataclass(frozen=True)
class TaskSource:
    alias: str
    sha256: str
    interval: SourceInterval
    inspected: tuple[SourceInterval, ...]
    omitted: tuple[SourceInterval, ...]
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskReference:
    ref_id: str
    source_alias: str
    sha256: str
    kind: Literal["image", "video"]
    interval: SourceInterval
    transformations: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReferenceTransition:
    source_alias: str
    transition: DemonstrationTransition


@dataclass(frozen=True)
class ReferenceTrajectory:
    kind: Literal["historical_semantic"] = "historical_semantic"
    time_basis: Literal["source_pts_seconds"] = "source_pts_seconds"
    transitions: tuple[ReferenceTransition, ...] = ()


@dataclass(frozen=True)
class CapabilityAdvice:
    transition_id: str
    status: Literal["matched", "adaptation_required", "blocked", "unresolved"]
    chain: tuple[str, ...] = ()
    declarations: tuple[str, ...] = ()
    prerequisites: tuple[str, ...] = ()
    gaps: tuple[str, ...] = ()
    observations: tuple[str, ...] = ()
    verification: tuple[str, ...] = ()


@dataclass(frozen=True)
class CapabilitySnapshot:
    references: tuple[CapabilityAdvice, ...] = ()
    advisory: Literal["advisory_only"] = "advisory_only"


@dataclass(frozen=True)
class TaskSpec:
    schema_version: str
    task_id: str
    skill_id: str
    revision: int
    task_type: str
    task_goal: str
    goal_source: GoalSource
    goal_validation: GoalValidation
    subtasks: tuple[TaskSubtask, ...]
    roles: tuple[TaskRole, ...] = ()
    inputs: tuple[TaskInput, ...] = ()
    conditions: tuple[IntentCondition, ...] = ()
    requirements: tuple[TaskRequirement, ...] = ()
    sources: tuple[TaskSource, ...] = ()
    references: tuple[TaskReference, ...] = ()
    reference_trajectory: ReferenceTrajectory = ReferenceTrajectory()
    capability_snapshot: CapabilitySnapshot = CapabilitySnapshot()

    def canonical_bytes(self, *, limits: EvidenceLimits = EvidenceLimits()) -> bytes:
        validate_task(self, limits=limits)
        return (evidence_json(self) + "\n").encode("utf-8")

    def content_digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    @classmethod
    def parse(cls, content: bytes | str, *, limits: EvidenceLimits = EvidenceLimits()) -> TaskSpec:
        task = parse_evidence(cls, content.decode("utf-8") if isinstance(content, bytes) else content, limits=limits)
        validate_task(task, limits=limits)
        return task


def _identifiers(items: tuple[Any, ...], field: str) -> set[str]:
    ids = [getattr(item, field) for item in items]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"Task has missing or duplicate {field}")
    return set(ids)


def _acyclic(edges: dict[str, set[str]]) -> None:
    while edges:
        ready = {key for key, dependencies in edges.items() if not dependencies}
        if not ready:
            raise ValueError("Cyclic task ancestry or dependency")
        edges = {key: dependencies - ready for key, dependencies in edges.items() if key not in ready}


def validate_task(task: TaskSpec, *, limits: EvidenceLimits = EvidenceLimits()) -> None:
    """Validate structure and evidence integrity, never physical feasibility."""
    if (task.schema_version != TASK_SCHEMA or not task.task_id or not task.skill_id
            or type(task.revision) is not int or task.revision < 1 or not task.task_goal
            or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", task.task_type)):
        raise ValueError("Unsupported task schema or invalid task identity/intent")
    # Round-trip strict decoding also bounds every string/collection, including constructed values.
    if parse_evidence(TaskSpec, evidence_json(task), limits=limits) != task:
        raise ValueError("Task requires immutable typed collections")
    if _node_count(task) - 1 > limits.max_nodes:
        raise ValueError("Task aggregate node budget exceeded; retain evidence and simplify through review")
    nodes = _identifiers(task.subtasks, "subtask_id")
    if task.task_id in nodes or not nodes:
        raise ValueError("Task requires distinct local subtasks")
    conditions = _identifiers(task.conditions, "condition_id")
    roles = _identifiers(task.roles, "role_id")
    inputs = _identifiers(task.inputs, "name")
    _identifiers(task.requirements, "requirement_id")
    _identifiers(task.goal_validation.clauses, "clause_id")
    statuses = {item.support for item in task.goal_validation.clauses if item.kind == "task"}
    expected = ("contradicted" if "contradicted" in statuses else "supported" if statuses == {"supported"}
                else "partial" if statuses - {"unassessed"} else "unassessed")
    if task.goal_validation.status != expected:
        raise ValueError("Goal validation status differs from clause evidence")
    if expected == "contradicted" and not task.goal_validation.questions:
        raise ValueError("Conflicting goal requires clarification")
    # A task goal is attributed only by its own exact words: re-projecting the stored
    # clauses must reproduce them, which pins texts, spans and coverage together.
    if task.goal_source.input_kind == "task" and task.goal_validation.clauses:
        if project_goal_clauses(task.goal_validation.clauses, task.task_goal, limits=limits) != task.goal_validation.clauses:
            raise ValueError("Task goal differs from the complete ordered clause projection")
    for clause in task.goal_validation.clauses:
        if not clause.text or clause.source_start < 0 or clause.source_end <= clause.source_start:
            raise ValueError("Invalid goal clause span")
        if clause.support == "supported" and clause.claim.basis == "unknown":
            raise ValueError("Unknown evidence cannot support a goal clause")
    sources = {item.alias: item for item in task.sources}
    refs = {item.ref_id: item for item in task.references}
    _identifiers(task.sources, "alias")
    _identifiers(task.references, "ref_id")
    transitions = {item.transition.transition_id: item for item in task.reference_trajectory.transitions}
    if len(transitions) != len(task.reference_trajectory.transitions):
        raise ValueError("Duplicate task transition")
    for source in task.sources:
        if not re.fullmatch(r"[0-9a-f]{64}", source.sha256):
            raise ValueError("Invalid source digest")
        if any(not source.interval.contains(item) for item in (*source.inspected, *source.omitted)):
            raise ValueError("Task source coverage exceeds source interval")
        if any(max(inspected.start_s, omitted.start_s) < min(inspected.end_s, omitted.end_s)
               for inspected in source.inspected for omitted in source.omitted):
            raise ValueError("Task inspected and omitted coverage overlap")
    for ref in task.references:
        if ref.source_alias not in sources or not re.fullmatch(r"[0-9a-f]{64}", ref.sha256):
            raise ValueError("Unresolved task media source/digest")
        source = sources[ref.source_alias]
        if not any(interval.contains(ref.interval) for interval in source.inspected):
            raise ValueError("Reference was not inspected")
        if ref.kind == "image" and ref.interval.start_s != ref.interval.end_s:
            raise ValueError("Image cannot establish continuous coverage")
    for role in task.roles:
        if role.source_alias not in sources or role.selector_input not in inputs:
            raise ValueError("Unresolved task role selector/source")
    if len({condition.text for condition in task.conditions}) != len(task.conditions):
        raise ValueError("Task conditions require distinct observable meanings")
    for condition in task.conditions:
        if not condition.text or condition.role_id and condition.role_id not in roles:
            raise ValueError("Missing task condition or unknown subject role")
    _validate_hierarchy(task, nodes, conditions, inputs, transitions, refs)
    clause_ids = {item.clause_id for item in task.goal_validation.clauses if item.kind == "task"}
    covered = {ref for node in task.subtasks for ref in node.goal_clause_ids}
    if covered and covered != clause_ids:
        raise ValueError("Task decomposition must preserve every intended clause")
    _validate_history(task, sources, refs, roles, transitions)
    for requirement in task.requirements:
        if requirement.blocking_scope not in nodes | {task.task_id, "none"}:
            raise ValueError("Invalid requirement blocking scope")
    _validate_claims(task, set(refs))


def _validate_hierarchy(task: TaskSpec, nodes: set[str], conditions: set[str], inputs: set[str],
                        transitions: dict[str, ReferenceTransition], refs: dict[str, TaskReference]) -> None:
    clause_ids = {item.clause_id for item in task.goal_validation.clauses}
    for node in task.subtasks:
        if (not node.intent or not set(node.goal_clause_ids) <= clause_ids
                or node.kind == "group" and node.goal_clause_ids):
            raise ValueError("Invalid subtask intent or goal clause correspondence")
        if (node.parent_id not in nodes | {task.task_id} or node.subtask_id == node.parent_id
                or not set(node.depends_on) <= nodes or node.subtask_id in node.depends_on
                or not set(node.checkpoint_ids) <= conditions or not set(node.required_inputs) <= inputs
                or not set(node.transition_ids) <= transitions.keys() or not set(node.evidence_refs) <= refs.keys()):
            raise ValueError("Unresolved task subtask reference")
        if any(next(item for item in task.conditions if item.condition_id == ref).scope != "checkpoint"
               for ref in node.checkpoint_ids):
            raise ValueError("Stage references must name checkpoints")
        if node.kind == "group" and (node.procedure or node.checkpoint_ids):
            raise ValueError("Task groups are decomposition, not actions")
        parent = next((item for item in task.subtasks if item.subtask_id == node.parent_id), None)
        if parent is not None and parent.kind != "group":
            raise ValueError("Only task groups may parent subtasks")
        if node.kind == "group" and not any(item.parent_id == node.subtask_id for item in task.subtasks):
            raise ValueError("Empty task group")
    _acyclic({item.subtask_id: {item.parent_id} - {task.task_id} for item in task.subtasks})
    _acyclic({item.subtask_id: set(item.depends_on) for item in task.subtasks})
    _acyclic({item.subtask_id: set(task_dependencies(task, item.subtask_id))
              for item in task.subtasks if item.kind != "group"})


def _validate_history(task: TaskSpec, sources: dict[str, TaskSource], refs: dict[str, TaskReference],
                      roles: set[str], transitions: dict[str, ReferenceTransition]) -> None:
    for item in task.reference_trajectory.transitions:
        transition = item.transition
        if (item.source_alias not in sources or not sources[item.source_alias].interval.contains(transition.interval)
                or not set(transition.roles) <= roles or not set(transition.ordering_after) <= transitions.keys()):
            raise ValueError("Invalid task historical transition")
        claims = (*transition.before, *transition.after, transition.action, transition.effect, *transition.intent)
        evidence = set(transition.evidence_refs) | {ref for claim in claims for ref in claim.evidence_refs}
        if (not evidence or not evidence <= refs.keys()
                or any(refs[ref].source_alias != item.source_alias for ref in evidence)
                or any(transitions[ref].source_alias != item.source_alias for ref in transition.ordering_after)
                or any(next(role for role in task.roles if role.role_id == identity).source_alias != item.source_alias
                       for identity in transition.roles)):
            raise ValueError("Historical transition mixes source clocks or lacks inspected evidence")
        source = sources[item.source_alias]
        _validate_transition_coverage(transition, source.interval, source.inspected,
            tuple((ref_id, ref.interval) for ref_id, ref in refs.items() if ref.source_alias == item.source_alias))
    _acyclic({key: set(item.transition.ordering_after) for key, item in transitions.items()})
    for advice in task.capability_snapshot.references:
        if advice.transition_id not in transitions:
            raise ValueError("Unknown capability transition")


def _node_count(value: Any) -> int:
    if is_dataclass(value):
        return 1 + sum(_node_count(getattr(value, field.name)) for field in fields(value))
    if isinstance(value, tuple):
        return sum(_node_count(item) for item in value)
    return 0


def task_dependencies(task: TaskSpec, subtask_id: str) -> tuple[str, ...]:
    """Expand decomposition to leaf prerequisites; never schedule these descriptions."""
    nodes = {item.subtask_id: item for item in task.subtasks}

    def leaves(identity: str) -> set[str]:
        if nodes[identity].kind != "group":
            return {identity}
        return {leaf for item in task.subtasks if item.parent_id == identity for leaf in leaves(item.subtask_id)}

    node = nodes[subtask_id]
    dependencies = set(node.depends_on)
    while node.parent_id in nodes:
        node = nodes[node.parent_id]
        dependencies.update(node.depends_on)
    return tuple(sorted({leaf for dependency in dependencies for leaf in leaves(dependency)}))


def _validate_claims(value: Any, refs: set[str]) -> None:
    if isinstance(value, EvidenceClaim) and not set(value.evidence_refs) <= refs:
        raise ValueError("Task claim lacks inspected supporting evidence")
    if is_dataclass(value):
        for field in fields(value):
            _validate_claims(getattr(value, field.name), refs)
    elif isinstance(value, tuple):
        for item in value:
            _validate_claims(item, refs)
