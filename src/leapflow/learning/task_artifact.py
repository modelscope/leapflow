# Copyright (c) Alibaba, Inc. and its affiliates.
"""Canonical task projections and narrow evidence access using existing owned stores."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import fields, is_dataclass, replace
from typing import Any, Callable, Literal, Protocol, get_origin, get_type_hints, runtime_checkable

from leapflow.domain.demonstration import (
    DemonstrationUnderstanding, EvidenceClaim, GoalClause, IntentCondition,
    IntentSubtask, SourceInterval, parse_evidence,
)
from leapflow.domain.events import RecordScope
from leapflow.domain.task import (
    TASK_FILENAME, TASK_SCHEMA, CapabilityAdvice, CapabilitySnapshot, GoalSource,
    GoalValidation, ReferenceTrajectory, ReferenceTransition, TaskInput, TaskReference,
    TaskRequirement, TaskRole, TaskSource, TaskSpec, TaskSubtask,
)
from leapflow.learning.document import (
    ParameterDoc, SkillDocument, canonical_metadata, leapflow_metadata,
)
from leapflow.llm.services.protocol import canonical


PROJECTION_REVISION = 4
"""Current publisher projection; every earlier revision stays readable in ``validate_pair``."""


@runtime_checkable
class TaskRevisionReader(Protocol):
    def task_reference_lineage(self, task: TaskSpec, *, scope: RecordScope) -> tuple[TaskSpec, ...]: ...


@runtime_checkable
class TaskEvidenceReader(Protocol):
    async def read_task_references(self, task: TaskSpec, *, scope: RecordScope,
                                   trajectory_refs: tuple[str, ...], subtask_id: str,
                                   reference_ids: tuple[str, ...], max_bytes: int) -> tuple[dict[str, Any], ...]: ...
    async def verify_task_reference(self, task: TaskSpec, entry: Any, *, scope: RecordScope) -> None: ...


def _reference_ids(values: tuple[str, ...], references: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(identity for value in values for identity in references[value]))


def _map_strings(value: Any, transform: Callable[[str], str], references: dict[str, tuple[str, ...]]) -> Any:
    if isinstance(value, str):
        return transform(value)
    if is_dataclass(value):
        hints = get_type_hints(type(value))
        return replace(value, **{field.name: _reference_ids(getattr(value, field.name), references)
            if field.name == "evidence_refs" else _map_strings(getattr(value, field.name), transform, references)
            for field in fields(value) if get_origin(hints[field.name]) is not Literal})
    if isinstance(value, tuple):
        return tuple(_map_strings(item, transform, references) for item in value)
    return value


def task_from_media(record: Any, request: Any, alignment: Any, *, lesson_ids: tuple[str, ...],
                    portable: Callable[[str], str], skill_id: str, alias: str = "source-1") -> TaskSpec:
    """Project inspected evidence, never use the skill title as the goal."""
    understanding = parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
    selected = tuple(item for item in understanding.lessons if item.lesson_id in lesson_ids)
    selected_transitions = {ref for lesson in selected for ref in lesson.transition_ids}
    # Keep prerequisite transitions as historical context; all evidence remains source qualified.
    retained = {(item.artifact.artifact_id, item.source_interval, item.kind): item for item in record.manifest.artifacts}
    from leapflow.learning.media_contract import HistoricalMediaView

    inspected = json.loads(record.manifest.model_provenance_json or "{}").get("inspected_views")
    views = (tuple(parse_evidence(HistoricalMediaView, value) for value in inspected) if inspected is not None
             else tuple(HistoricalMediaView(item.label, item.artifact.artifact_id, item.kind,
                 item.source_interval, item.source_time_origin_s) for item in record.manifest.artifacts
                 if item.kind in {"image", "video"} and item.source_interval in understanding.inspected_intervals))
    # Identical bytes can occur at distinct PTS. Preserve every inspected occurrence.
    ref_map = {view.evidence_ref: tuple(f"{alias}-ref-{index}" for index, item in enumerate(views, 1)
        if item.evidence_ref == view.evidence_ref) for view in views}
    role_map = {role.role_id: f"{alias}-{role.role_id}" for role in understanding.roles}
    transition_map = {item.transition_id: f"{alias}-{item.transition_id}" for item in understanding.transitions}
    identifiers = {**role_map, **transition_map}

    def transform(text: str) -> str:
        return identifiers.get(text, portable(text))

    references = []
    for index, view in enumerate(views, 1):
        artifact = retained.get((view.evidence_ref, view.interval, view.kind))
        if artifact is None:
            raise ValueError("Inspected task reference lacks retained exact media")
        references.append(TaskReference(f"{alias}-ref-{index}", alias, artifact.artifact.digest,
            view.kind, view.interval, artifact.transformations or ("Derivative transformation metadata unavailable; not an original recording",)))
    intent = understanding.task_intent[0] if understanding.task_intent else None
    # Old understandings remain inspectable but cannot acquire assumed intent or readiness.
    original = record.manifest.goal
    goal = intent.task_goal if intent else original or (understanding.task_candidates[0].text
        if understanding.task_candidates else understanding.summary)
    kind = intent.input_kind if intent else "unspecified"
    origin = "cli" if original else "video_inferred"
    if kind == "learning_only" or kind == "unspecified" and not goal.strip():
        # A missing inferred purpose is not permission to label the whole task
        # with its first lesson. Keep the historical account, with intent unconfirmed.
        goal = understanding.task_candidates[0].text if understanding.task_candidates else understanding.summary
    clauses = tuple(_map_strings(item, transform, ref_map) for item in intent.clauses) if intent and kind == "task" else ()
    statuses = {item.support for item in clauses}
    status = "contradicted" if "contradicted" in statuses else "supported" if statuses == {"supported"} else "partial" if statuses - {"unassessed"} else "unassessed"
    task_id = "task-" + hashlib.sha256(skill_id.encode()).hexdigest()
    # A markdown parameter is one identifier word with a single-line description; the
    # model's prose names stay readable as descriptions, never as identifiers that cannot round-trip.
    # Learned inputs are resolved by the executor from fresh observation (or pinned by the caller);
    # none is an invocation parameter the caller must supply before anything may start.
    inputs = tuple(TaskInput(f"role_{index}", "selector", " ".join(portable(role.description).split()), False)
                   for index, role in enumerate(understanding.roles, 1))
    extra = tuple(dict.fromkeys(intent.required_runtime_inputs if intent else ()))
    input_names: dict[str, str] = {}
    for name in extra:
        if name in {item.name for item in inputs}:
            input_names[name] = name
            continue
        base, suffix = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "input", 1
        while (base if suffix == 1 else f"{base}-{suffix}") in {*input_names.values(), *(item.name for item in inputs)}:
            suffix += 1
        input_names[name] = base if suffix == 1 else f"{base}-{suffix}"
    inputs += tuple(TaskInput(input_names[name], "requirement", " ".join(portable(name).split())
                              or "Resolve from user requirements and current declared capabilities", False)
                    for name in extra if input_names[name] not in {item.name for item in inputs})
    known_inputs = {item.name for item in inputs}
    roles = tuple(TaskRole(role_map[role.role_id], portable(role.description), alias, inputs[index].name)
                  for index, role in enumerate(understanding.roles))
    conditions = tuple(replace(item, role_id=role_map.get(item.role_id, item.role_id), text=portable(item.text))
                       for item in intent.conditions) if intent else tuple(
        IntentCondition(f"{scope}-{index}", portable(text), "", scope)
        for scope, values in (("initial", tuple(dict.fromkeys(value for lesson in selected for value in lesson.preconditions))),
                              ("terminal", tuple(dict.fromkeys(value for lesson in selected for value in lesson.postconditions))))
        for index, text in enumerate(values, 1))
    leaves = intent.subtasks if intent and intent.subtasks else tuple(IntentSubtask(
        f"lesson-{index}", "", (), "observation" if lesson.kind == "constraint" else lesson.kind,
        portable(lesson.description), (lesson.lesson_id,))
        for index, lesson in enumerate(selected, 1))
    lesson_map = {item.lesson_id: item for item in selected}
    transitions_by_id = {item.transition_id: item for item in understanding.transitions}
    # Only a task intent carries its goal clauses; a learning-only decomposition keeps its steps,
    # never dangling references to clauses the task does not attribute.
    carried_clauses = {clause.clause_id for clause in clauses}
    # A stage is verified by in-run checkpoints only; an initial or terminal condition the model also
    # attaches to a stage stays task-level (it is proved before the first effect or at the outcome).
    stage_checkpoints = {item.condition_id for item in conditions if item.scope == "checkpoint"}
    subtasks = []
    assigned_lessons: set[str] = set()
    for node in leaves:
        # Unselected lessons remain visible as unresolved descriptive stages, not invented procedures.
        lessons = [lesson_map[ref] for ref in node.lesson_ids if ref in lesson_map]
        refs = tuple(dict.fromkeys(ref for lesson in lessons for ref in lesson.transition_ids))
        procedures = tuple(portable(step) for lesson in lessons if lesson.lesson_id not in assigned_lessons
                           and node.kind in {"procedure", "recovery"} for step in lesson.procedure)
        evidence = tuple(ref for lesson in lessons for ref in lesson.evidence_refs)
        if node.transition_ids:
            # The model owns stage attribution; never slice a whole lesson by prose similarity.
            refs = tuple(ref for ref in node.transition_ids if ref in refs)
            actions = tuple(transitions_by_id[ref] for ref in refs)
            procedures = tuple(portable(item.action.text) + f" [historical {item.action.basis}; "
                f"{item.interval.start_s:.3f} s–{item.interval.end_s:.3f} s]" for item in actions
                if node.kind in {"procedure", "recovery"})
            evidence = tuple(ref for item in actions for ref in item.evidence_refs)
        if node.kind in {"procedure", "recovery"}:
            assigned_lessons.update(lesson.lesson_id for lesson in lessons)
        subtasks.append(TaskSubtask(node.subtask_id, node.parent_id or task_id, node.depends_on,
            node.kind, portable(node.intent), procedures, tuple(transition_map[ref] for ref in refs),
            tuple(ref for ref in node.checkpoint_ids if ref in stage_checkpoints), tuple(input_names.get(ref, ref) for ref in node.required_inputs if input_names.get(ref, ref) in known_inputs),
            _reference_ids(evidence, ref_map),
            tuple(ref for ref in node.goal_clause_ids if ref in carried_clauses)))
    if not subtasks:
        subtasks.append(TaskSubtask("observe", task_id, (), "observation", portable(goal)))
    requirements = [TaskRequirement(f"constraint-{index}", portable(lesson.description), "constraint", "none",
                    EvidenceClaim(portable(lesson.description), "inferred", _reference_ids(lesson.evidence_refs, ref_map)))
                    for index, lesson in enumerate(selected, 1) if lesson.kind == "constraint"]
    # Historical uncertainty is informative, not a root-scoped execution veto.
    # Current workcell adaptations remain exclusively in capability advice.
    assessment = json.loads(getattr(record.manifest, "assessment_json", "") or "{}")
    unknowns = tuple(dict.fromkeys((*understanding.unknowns,
                                   *assessment.get("details", {}).get("unknowns", ()),
                                   *(value for lesson in selected for value in lesson.uncertainties),
                                   *(value for transition in understanding.transitions
                                     if transition.transition_id in selected_transitions for value in transition.uncertainties))))
    requirements.extend(TaskRequirement(f"gap-{index}", portable(text), "historical_gap", "none",
                                        EvidenceClaim(portable(text), "unknown")) for index, text in enumerate(unknowns, 1))
    # One lesson reused by several stages carries no per-stage procedure or timing; say so instead of
    # rendering the same whole-timeline procedure under every stage as if each were complete.
    owners: dict[str, set[str]] = {}
    for node in subtasks:
        for ref in node.transition_ids if node.kind in {"procedure", "recovery"} else ():
            owners.setdefault(ref, set()).add(node.subtask_id)
    shared = sorted({name for names in owners.values() if len(names) > 1 for name in names})
    if shared:
        text = "Stages " + ", ".join(shared) + " share one demonstrated lesson; their procedures and timing are not separated"
        requirements.append(TaskRequirement("gap-shared-stages", portable(text), "historical_gap", "none",
                                            EvidenceClaim(portable(text), "unknown")))
    unattributed = {transition_map[ref] for lesson in selected if lesson.kind in {"procedure", "recovery"}
                    for ref in lesson.transition_ids} - owners.keys()
    if unattributed:
        text = "Selected historical actions lack procedural stage attribution: " + ", ".join(sorted(unattributed))
        requirements.append(TaskRequirement("gap-unassigned-transitions", portable(text), "historical_gap", "none",
                                            EvidenceClaim(portable(text), "unknown")))
    if not intent or kind != "task":
        requirements.append(TaskRequirement("confirm-intent", "Confirm physical task intent before execution",
            "runtime_unknown", task_id, EvidenceClaim("Physical task intent is unconfirmed", "unknown")))
    advice = _capability_advice(request, alignment, selected_transitions, transition_map, portable)
    task = TaskSpec(TASK_SCHEMA, task_id, skill_id, 1, intent.task_type if intent else "unassessed", portable(goal),
        GoalSource(origin, "intent-1", kind, kind != "task"),
        GoalValidation(status, clauses, tuple(portable(value) for value in intent.questions) if intent else ()),
        tuple(subtasks), roles, inputs, conditions, tuple(requirements),
        (TaskSource(alias, record.manifest.source_digest, understanding.source_interval,
            tuple(dict.fromkeys((*understanding.inspected_intervals, *(view.interval for view in views)))),
                        understanding.omitted_intervals, tuple(portable(value) for value in record.manifest.limitations)),),
        tuple(references), ReferenceTrajectory(transitions=tuple(ReferenceTransition(alias, _map_strings(item, transform, ref_map))
            for item in understanding.transitions)), CapabilitySnapshot(advice))
    task.canonical_bytes()
    return task


# The fields of a capability declaration that a published task quotes; the full argument schema and
# dispatch policy stay in the live catalog, which execution must re-resolve anyway.
_DECLARED_CONTRACT_KEYS = ("requires", "effect", "leased", "motion_allowed", "provides", "provides_when")


def _declared_contract(declaration_json: str, portable: Callable[[str], str]) -> str:
    """Persist only the contract the projection consumes, within the task's text bound."""
    declared = json.loads(declaration_json)
    return canonical({key: portable(declared[key]) if isinstance(declared[key], str) else declared[key]
                      for key in _DECLARED_CONTRACT_KEYS if declared.get(key) is not None})


def _capability_advice(request: Any, alignment: Any, selected_transitions: set[str],
                       transition_map: dict[str, str], portable: Callable[[str], str]) -> tuple[CapabilityAdvice, ...]:
    if request is None or alignment is None:
        return ()
    capabilities = {item.reference: item for item in request.topology.capabilities}
    return tuple(CapabilityAdvice(transition_map[match.transition_id], match.status,
        tuple(portable(capabilities[ref].tool_id + (" / " + capabilities[ref].skill_id + "@" +
              str(json.loads(capabilities[ref].declaration_json).get("version", "unknown"))
              if capabilities[ref].skill_id else "")) for ref in match.capability_chain),
        tuple(_declared_contract(capabilities[ref].declaration_json, portable)
              for ref in dict.fromkeys((*match.capability_chain, *match.required_observations))),
        tuple(portable(value) for value in match.expected_conditions),
        tuple(portable(value) for value in (*match.adaptations, *match.unresolved_requirements)),
        tuple(portable(capabilities[ref].tool_id) for ref in match.required_observations),
        tuple(portable(value) for value in match.verification_conditions))
        for match in alignment.matches if match.transition_id in selected_transitions)


def supplemental_task(base: TaskSpec, evidence: TaskSpec, *, revision: int) -> TaskSpec:
    """Add historical knowledge without changing the root intent or required execution stages."""
    prefix = evidence.sources[0].alias + "-"
    notes = tuple(TaskSubtask(prefix + "note-" + str(index), base.task_id, (), "observation",
        "Supplemental historical lesson (not an executable replacement): " + node.intent,
        transition_ids=node.transition_ids, evidence_refs=node.evidence_refs)
        for index, node in enumerate(evidence.subtasks, 1) if node.kind != "group")
    requirements = tuple(replace(item, requirement_id=prefix + item.requirement_id, blocking_scope="none")
        for item in evidence.requirements if item.requirement_id != "confirm-intent")
    inputs = tuple(replace(item, name=prefix + item.name, required=False) for item in evidence.inputs)
    roles = tuple(replace(role, selector_input=prefix + role.selector_input) for role in evidence.roles)
    result = replace(base, revision=revision, subtasks=(*base.subtasks, *notes),
        roles=(*base.roles, *roles), inputs=(*base.inputs, *inputs),
        requirements=(*base.requirements, *requirements), sources=(*base.sources, *evidence.sources),
        references=(*base.references, *evidence.references),
        reference_trajectory=ReferenceTrajectory(transitions=(*base.reference_trajectory.transitions,
            *evidence.reference_trajectory.transitions)),
        capability_snapshot=CapabilitySnapshot((*base.capability_snapshot.references, *evidence.capability_snapshot.references)))
    result.canonical_bytes()
    return result


def compose_tasks(tasks: tuple[TaskSpec, ...], *, skill_id: str) -> TaskSpec:
    """Combine independently qualified source clocks/roles without inferred identity."""
    if not tasks:
        raise ValueError("No task sources")
    first = tasks[0]
    task_id = "task-" + hashlib.sha256(skill_id.encode()).hexdigest()
    nodes, inputs, conditions, requirements = [], [], [], []
    for index, task in enumerate(tasks, 1):
        task.canonical_bytes()
        prefix = f"source-{index}-"
        mapping = {node.subtask_id: prefix + node.subtask_id for node in task.subtasks}
        mapping.update({item.name: prefix + item.name for item in task.inputs})
        mapping.update({item.condition_id: prefix + item.condition_id for item in task.conditions})
        mapping.update({item.requirement_id: prefix + item.requirement_id for item in task.requirements})
        mapping[task.task_id] = task_id
        nodes.extend(replace(node, subtask_id=mapping[node.subtask_id], parent_id=mapping[node.parent_id],
            depends_on=tuple(mapping[ref] for ref in node.depends_on),
            checkpoint_ids=tuple(mapping[ref] for ref in node.checkpoint_ids),
            required_inputs=tuple(mapping[ref] for ref in node.required_inputs)) for node in task.subtasks)
        inputs.extend(replace(item, name=mapping[item.name]) for item in task.inputs)
        conditions.extend(replace(item, condition_id=mapping[item.condition_id], text=f"Source {index}: " + item.text)
                          for item in task.conditions)
        requirements.extend(replace(item, requirement_id=mapping[item.requirement_id],
            blocking_scope=mapping.get(item.blocking_scope, item.blocking_scope)) for item in task.requirements)
    # Selection of independent lessons does not establish a cross-source physical sequence.
    if any((item.task_goal, item.task_type, item.goal_source.input_kind) != (
            first.task_goal, first.task_type, first.goal_source.input_kind) for item in tasks):
        raise ValueError("Composed task goals differ; clarify the intended root task")
    validation = _compose_goal_validation(tasks)
    if len(tasks) > 1:
        requirements.append(TaskRequirement("composition-review", "Review the joint task order, role identity and "
            "clause-to-stage correspondence before physical execution", "runtime_unknown", task_id,
            EvidenceClaim("Independent source clocks do not establish one executable sequence", "unknown")))
    roles = tuple(replace(role, selector_input=f"source-{index}-" + role.selector_input)
                  for index, task in enumerate(tasks, 1) for role in task.roles)
    result = replace(first, task_id=task_id, skill_id=skill_id, goal_validation=validation,
        subtasks=tuple(nodes), roles=roles, inputs=tuple(inputs), conditions=tuple(conditions), requirements=tuple(requirements),
        sources=tuple(source for task in tasks for source in task.sources),
        references=tuple(ref for task in tasks for ref in task.references),
        reference_trajectory=ReferenceTrajectory(transitions=tuple(item for task in tasks for item in task.reference_trajectory.transitions)),
        capability_snapshot=CapabilitySnapshot(tuple(item for task in tasks for item in task.capability_snapshot.references)))
    result.canonical_bytes()
    return result


def _compose_goal_validation(tasks: tuple[TaskSpec, ...]) -> GoalValidation:
    """Retain every source-qualified clause claim; never let the first source grade the rest."""
    first = tasks[0].goal_validation

    def signature(clause: GoalClause) -> tuple[str, str, int, int]:
        return clause.clause_id, clause.text, clause.source_start, clause.source_end

    if any(tuple(map(signature, task.goal_validation.clauses)) != tuple(map(signature, first.clauses)) for task in tasks):
        raise ValueError("Composed goal clauses differ; clarify intent instead of narrowing it")
    if len(tasks) == 1:
        return first
    clauses = []
    for index, clause in enumerate(first.clauses):
        values = [task.goal_validation.clauses[index] for task in tasks]
        statuses = {value.support for value in values}
        status = ("contradicted" if "contradicted" in statuses else "supported" if statuses == {"supported"}
                  else "partial" if statuses - {"unassessed"} else "unassessed")
        refs = tuple(dict.fromkeys(ref for value in values for ref in value.claim.evidence_refs))
        basis = "unknown" if not refs else "inferred" if any(value.claim.basis != "observed" for value in values) else "observed"
        text = "; ".join("/".join(source.alias for source in task.sources) + ": " + value.claim.text
                         for task, value in zip(tasks, values))
        clauses.append(replace(clause, support=status, claim=EvidenceClaim(text, basis, refs)))
    statuses = {clause.support for clause in clauses}
    status = ("contradicted" if "contradicted" in statuses else "supported" if statuses == {"supported"}
              else "partial" if statuses - {"unassessed"} else "unassessed")
    return GoalValidation(status, tuple(clauses), tuple(dict.fromkeys(question for task in tasks
        for question in task.goal_validation.questions)))


def project_task(doc: SkillDocument, task: TaskSpec, *,
                  projection_revision: Literal[2, 3, 4] = PROJECTION_REVISION) -> SkillDocument:
    """Project the validated contract; older revisions read historical reviewed pairs.

    Revision 4 adds each stage's historical endpoint states, so the states the demonstration
    actually showed at a stage boundary reach execution without reading ``task.json``.
    """
    if type(projection_revision) is not int or projection_revision not in (2, 3, 4):
        raise ValueError("Unsupported task projection revision")
    content = task.canonical_bytes()
    metadata = canonical_metadata(doc.metadata, task_schema=TASK_SCHEMA, task_type=task.task_type,
        task_goal=task.task_goal, skill_id=task.skill_id, revision=task.revision,
        task_projection_revision=projection_revision,
        task_contract={"path": TASK_FILENAME, "sha256": hashlib.sha256(content).hexdigest()})
    guidance = ["Resolve current capabilities and scene bindings before execution; historical learning grants no motion permission. "
                "Source evidence windows are not measured action or hold durations; preserve supported ordering and holds."]
    windows = {item.transition.transition_id: item.transition.interval for item in task.reference_trajectory.transitions}
    transitions = {item.transition.transition_id: item.transition for item in task.reference_trajectory.transitions}
    shared = {ref for node in task.subtasks for ref in node.transition_ids
              if sum(ref in other.transition_ids for other in task.subtasks) > 1}
    return replace(doc, description=task.task_goal, goal=task.task_goal, metadata=metadata,
        capability_guidance=list(dict.fromkeys(guidance)),
        instructions=[f"[{node.subtask_id}] {node.intent}\nAfter: {', '.join(node.depends_on) or 'none'}; kind: {node.kind}."
                      + (f" Parent: {node.parent_id}." if node.parent_id != task.task_id else "")
                      + ("\nShared historical evidence; this stage's boundary and duration remain unresolved."
                         if set(node.transition_ids) & shared else _stage_timing(node, windows))
                      + ("\n" + "\n".join(node.procedure) if node.procedure else
                         "\nProcedure unresolved; do not invent historical mechanics."
                         if projection_revision == 2 or node.kind in {"procedure", "recovery"} else "")
                      + ("\n" + "\n".join(states) if (states := _stage_states(node, transitions))
                         and projection_revision >= 4 else "")
                      for node in task.subtasks],
        parameters=[ParameterDoc(item.name, item.type, item.required, description=item.description) for item in task.inputs],
        preconditions=[item.text for item in task.conditions if item.scope == "initial"],
        postconditions=[item.text for item in task.conditions if item.scope == "terminal"]
                       or ["Task postconditions are unknown; obtain the smallest useful observation or user confirmation"],
        constraints=[item.text for item in task.requirements if item.category == "constraint"],
        unresolved_requirements=[item.text for item in task.requirements if item.category not in {"constraint", "historical_gap"}]
            + ([f"Historical uncertainty ({task.goal_validation.status} goal evidence): see {TASK_FILENAME} for the "
                "source-qualified requirements and stage observations."]
               if any(item.category == "historical_gap" for item in task.requirements) else []),
        checkpoints=[f"{item.condition_id}: {item.text}; subject={item.role_id or 'task'}; mandatory={item.mandatory}; metric={item.metric_required}"
                     for item in task.conditions if item.scope == "checkpoint"],
        references=[f"Canonical procedure and source-qualified evidence: {TASK_FILENAME}"])


def _stage_states(node: TaskSubtask, transitions: dict[str, Any]) -> list[str]:
    """The states the demonstration showed when a stage's transitions started and ended.

    A boundary the source never declared renders no line; the live scene, not this text, is
    what execution must reach. Sampled frames of a held state repeat one claim, which a
    stage states once at the boundary where it was first shown.
    """
    lines: list[str] = []
    seen: set[str] = set()
    ordered = [transitions[ref] for ref in node.transition_ids if ref in transitions]
    for index, item in enumerate(ordered):
        boundaries = (("at stage start", item.before),) if index == 0 else ()
        boundaries += ((f"after {item.transition_id}" if index < len(ordered) - 1 else "at stage end",
                        item.after),)
        for label, claims in boundaries:
            for claim in claims:
                if claim.text in seen:
                    continue
                seen.add(claim.text)
                refs = ", ".join(claim.evidence_refs)
                lines.append(f"Historical state {label} ({claim.basis}{'; ' + refs if refs else ''}): {claim.text}")
    return lines


def _stage_timing(node: TaskSubtask, windows: dict[str, SourceInterval]) -> str:
    """The source timeline a stage occupied; empty when its transitions are not on the trajectory."""
    spans = [windows[ref] for ref in node.transition_ids if ref in windows]
    if not spans:
        return ""
    start, end = min(item.start_s for item in spans), max(item.end_s for item in spans)
    return f"\nSource evidence window: {start:.3f} s–{end:.3f} s."


def _legacy_task_projection(doc: SkillDocument, task: TaskSpec) -> SkillDocument:
    """Validate the original published projection without rewriting reviewed bytes.

    This is a reader for the historical format, never the default publisher. Its
    duration wording is not a measured control setpoint; task.json owns semantics.
    """
    projected = project_task(doc, task)
    windows = {item.transition.transition_id: item.transition.interval for item in task.reference_trajectory.transitions}

    def timing(node: TaskSubtask) -> str:
        spans = [windows[ref] for ref in node.transition_ids if ref in windows]
        if not spans:
            return ""
        start, end = min(item.start_s for item in spans), max(item.end_s for item in spans)
        return (f"\nDemonstrated: {start:.1f} s–{end:.1f} s ({end - start:.1f} s) in the demonstration; "
                "keep this stage's duration, any hold or presentation included.")

    return replace(projected,
        capability_guidance=["Resolve current capabilities and scene bindings before execution; historical learning grants no motion permission."],
        instructions=[f"[{node.subtask_id}] {node.intent}\nParent: {node.parent_id}; after: {', '.join(node.depends_on) or 'none'}; kind: {node.kind}."
                      + timing(node)
                      + ("\n" + "\n".join(node.procedure) if node.procedure else "\nProcedure unresolved; do not invent historical mechanics.")
                      for node in task.subtasks],
        unresolved_requirements=[item.text for item in task.requirements if item.category != "constraint"])


def validate_pair(doc: SkillDocument, companion: bytes | None) -> TaskSpec | None:
    owned = leapflow_metadata(doc.metadata)
    if "task_contract" not in owned:
        if companion is not None:
            raise ValueError("Undeclared task companion")
        return None
    declaration = owned["task_contract"]
    if (not isinstance(declaration, dict) or set(declaration) != {"path", "sha256"}
            or declaration.get("path") != TASK_FILENAME or companion is None
            or hashlib.sha256(companion).hexdigest() != declaration.get("sha256")):
        raise ValueError("Declared task companion is missing or fails digest validation; restore the accepted pair")
    task = TaskSpec.parse(companion)
    if companion != task.canonical_bytes():
        raise ValueError("Task companion must use canonical bytes; regenerate the reviewed pair")
    if task.skill_id != owned.get("skill_id") or task.revision != owned.get("revision"):
        raise ValueError("Task companion identity/revision mismatch")
    revision = owned.get("task_projection_revision")
    if revision is not None and (type(revision) is not int or revision not in (1, 2, 3, 4)):
        raise ValueError("Unsupported task projection revision; retain the exact pair for a supported reader")
    projected = project_task(doc, task)
    if any(owned.get(key) != projected.metadata["leapflow"][key] for key in ("task_schema", "task_type", "task_goal")):
        raise ValueError("Markdown task metadata differs from companion")
    # Unversioned pairs were published by both known renderers. Match one entire
    # projection, never a field-wise mixture, and never mutate on read.
    candidates = ([projected] if revision == 4 else [project_task(doc, task, projection_revision=3)] if revision == 3
                  else [project_task(doc, task, projection_revision=2)] if revision == 2
                  else [_legacy_task_projection(doc, task)] if revision == 1
                  else [projected, project_task(doc, task, projection_revision=3),
                        project_task(doc, task, projection_revision=2), _legacy_task_projection(doc, task)])
    projection_fields = ("goal", "description", "instructions", "parameters", "preconditions", "postconditions",
                         "constraints", "unresolved_requirements", "checkpoints", "references", "capability_guidance")
    if not any(all(getattr(doc, field) == getattr(candidate, field) for field in projection_fields)
               for candidate in candidates):
        raise ValueError("Markdown differs from validated task projection; restore or review the exact pair")
    return task


def reference_bindings(task: TaskSpec, records: tuple[Any, ...]) -> str:
    """Private bindings in an existing owned manifest, keyed by exact task digest."""
    bindings = {}
    for ref in task.references:
        source = next(item for item in task.sources if item.alias == ref.source_alias)
        candidates = [(record, artifact) for record in records for artifact in record.manifest.artifacts
                      if record.manifest.source_digest == source.sha256
                      and artifact.artifact.digest == ref.sha256 and artifact.source_interval == ref.interval]
        if not candidates:
            raise ValueError("Task reference lacks owned private binding")
        record, artifact = candidates[0]
        bindings[ref.ref_id] = {"trajectory_id": record.trajectory_id, "label": artifact.label,
            "sha256": ref.sha256, "interval": {"start_s": ref.interval.start_s, "end_s": ref.interval.end_s}}
    return json.dumps({task.content_digest(): {"task": task.canonical_bytes().decode(), "references": bindings}},
                      sort_keys=True, separators=(",", ":"))


def merge_bindings(previous: str, addition: str) -> str:
    old, new = json.loads(previous or "{}"), json.loads(addition)
    if any(key in old and old[key] != value for key, value in new.items()):
        raise ValueError("Task publication binding cannot change")
    return json.dumps({**old, **new}, sort_keys=True, separators=(",", ":"))
