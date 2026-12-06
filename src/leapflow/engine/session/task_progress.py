# Copyright (c) Alibaba, Inc. and its affiliates.
"""Immutable stage projections from the existing host execution ledger, not a loop/store."""
from __future__ import annotations

import json
import time
from typing import Any, Mapping

from leapflow.domain.skill_types import PostconditionEvidence, SkillInvocation, TaskCheckpoint, task_condition_subject
from leapflow.domain.task import TaskSpec, task_dependencies

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from leapflow.engine.tools.tool_execution import ToolExecutionRecord


def _effect(record: ToolExecutionRecord) -> bool:
    from leapflow.engine.tools.tool_execution import result_is_observation, result_reports_no_effect

    return record.policy != "read_only" and not result_reports_no_effect(record.result) and not result_is_observation(record.result)


def _subject(task: TaskSpec, invocation: SkillInvocation, role_id: str) -> str:
    return task_condition_subject(task, invocation, role_id)


def _valid(observation: PostconditionEvidence, record: ToolExecutionRecord,
           invocation: SkillInvocation, task: TaskSpec, condition: Any, boundary: float,
           lower: float) -> bool:
    from leapflow.engine.tools.tool_execution import result_is_observation

    return (observation.invocation_id == invocation.invocation_id and observation.scope == invocation.scope
        and observation.condition == condition.text and observation.subject == _subject(task, invocation, condition.role_id)
        and bool(observation.subject) and bool(observation.evidence_refs)
        and not set(observation.evidence_refs).intersection(invocation.evidence_refs)
        and observation.basis in ({"native_measured"} if condition.metric_required else {"native_measured", "user_observed"})
        and max(lower, invocation.started_at, record.created_at) <= observation.observed_at <= record.completed_at <= boundary
        and boundary < observation.expires_at
        and (record.policy == "read_only" or result_is_observation(record.result)))


def checkpoints(invocation: SkillInvocation, records: tuple[ToolExecutionRecord, ...], *,
                now: float | None = None) -> tuple[TaskCheckpoint, ...]:
    """A milestone is valid at its stage boundary, never proof of a later current state."""
    if not invocation.task_contract_json:
        return ()
    task = TaskSpec.parse(invocation.task_contract_json)
    related = sorted((row for row in records if row.skill_invocation == invocation), key=lambda row: row.created_at)
    finished = time.time() if now is None else now
    receipts = []
    for node in task.subtasks:
        stage = [row for row in related if row.task_subtask_id == node.subtask_id]
        if not stage or node.kind == "group":
            continue
        effects = [row for row in stage if _effect(row)]
        if (node.kind in {"procedure", "recovery"} and not effects or any(
                row.status != "completed" or not isinstance(row.result, dict)
                or row.result.get("ok") is False or row.result.get("effect_uncertain")
                or row.result.get("side_effect_uncertain") or row.result.get("side_effect_state") != "committed" for row in effects)):
            continue
        last_effect = max((row.completed_at for row in effects), default=invocation.started_at)
        next_effect = min((row.created_at for row in related if _effect(row)
                           and row.created_at > last_effect and row.task_subtask_id != node.subtask_id), default=finished)
        boundary = min(finished, next_effect)
        if any(_effect(row) and row not in effects and row.created_at < last_effect
               and (row.completed_at or finished) > min((effect.created_at for effect in effects), default=last_effect)
               for row in related):
            continue  # Overlapping physical stages have no authoritative sequential boundary.
        for condition in task.conditions:
            if condition.condition_id not in node.checkpoint_ids:
                continue
            candidates = [(row, observation) for row in stage if row.status == "completed"
                for observation in row.postcondition_evidence
                if _valid(observation, row, invocation, task, condition, min(row.completed_at, boundary), last_effect)
                and row.completed_at <= boundary]
            if not candidates:
                continue
            subjects = {observation.subject for _, observation in candidates}
            statuses = {observation.status for _, observation in candidates}
            row, observation = candidates[-1]
            if len(subjects) != 1 or len(statuses) != 1:
                continue
            receipts.append(TaskCheckpoint(invocation.invocation_id, invocation.task_digest, node.subtask_id,
                condition.condition_id, observation, row.completed_at,
                tuple(effect.execution_id for effect in effects) + (row.execution_id,),
                tuple(str(effect.result["run_id"]) for effect in effects if effect.result.get("run_id"))))
    return tuple(receipts)


def guard_effect(invocation: SkillInvocation | None, records: tuple[ToolExecutionRecord, ...],
                 subtask_id: str, plan: Mapping[str, Any], *, now: float | None = None) -> dict[str, Any] | None:
    """Check the next physical program after authoritative planning, before approval/start."""
    if invocation is None or not invocation.task_contract_json:
        return None
    task = TaskSpec.parse(invocation.task_contract_json)
    node = next((item for item in task.subtasks if item.subtask_id == subtask_id), None)
    reasons = []
    if not plan.get("digest") or not plan.get("skill_id"):
        reasons.append("Obtain an authoritative validated node plan before task adaptation")
    if node is None or node.kind not in {"procedure", "recovery"}:
        reasons.append("Select an eligible physical leaf using task_subtask_id")
    if task.goal_source.confirmation_required or task.goal_validation.status == "contradicted":
        reasons.append("Physical intent requires explicit structured review/confirmation before execution")
    clause_ids = {clause.clause_id for clause in task.goal_validation.clauses}
    if clause_ids != {ref for leaf in task.subtasks for ref in leaf.goal_clause_ids}:
        reasons.append("Review complete clause-to-subtask correspondence before physical execution")
    params = json.loads(invocation.parameters_json)
    required = {item.name for item in task.inputs if item.required} | (set(node.required_inputs) if node else set())
    missing = sorted(name for name in required if params.get(name) in (None, "", {}, []))
    if missing:
        reasons.append("Resolve invocation inputs: " + ", ".join(missing))
    receipts = checkpoints(invocation, records, now=now)
    if node:
        for dependency in task_dependencies(task, node.subtask_id):
            parent = next(item for item in task.subtasks if item.subtask_id == dependency)
            mandatory = {ref for ref in parent.checkpoint_ids if next(
                item for item in task.conditions if item.condition_id == ref).mandatory}
            proved = {item.condition_id for item in receipts if item.subtask_id == dependency
                      and item.observation.status == "satisfied"}
            if not mandatory or not mandatory <= proved:
                reasons.append("Verify prerequisite subtask: " + dependency)
        if not node.checkpoint_ids:
            reasons.append("This physical stage lacks declared verification checkpoints; review its task contract")
    finished = time.time() if now is None else now
    related = tuple(row for row in records if row.skill_invocation == invocation)
    if any(_effect(row) and (row.status == "running" or not isinstance(row.result, dict)
           or row.result.get("effect_uncertain") or row.result.get("side_effect_uncertain")
           or row.result.get("side_effect_state") in {"partial", "unknown"}) for row in related):
        reasons.append("Resolve in-flight/uncertain effects through the existing recovery coordinator before advancing")
    last_effect = max((row.completed_at or row.created_at for row in related if _effect(row)), default=invocation.started_at)
    for condition in task.conditions:
        if condition.scope != "initial" or not condition.mandatory or last_effect > invocation.started_at:
            continue
        observed = [observation for row in related for observation in row.postcondition_evidence
                    if _valid(observation, row, invocation, task, condition, finished, last_effect)]
        if not observed or {item.status for item in observed} != {"satisfied"}:
            reasons.append("Obtain fresh initial-condition proof: " + condition.text)
    scopes = {task.task_id, subtask_id}
    ancestor = node
    while ancestor is not None and ancestor.parent_id != task.task_id:
        scopes.add(ancestor.parent_id)
        ancestor = next(item for item in task.subtasks if item.subtask_id == ancestor.parent_id)
    for requirement in task.requirements:
        if requirement.category == "runtime_unknown" and requirement.blocking_scope in scopes:
            reasons.append("Resolve task-critical requirement by structured review: " + requirement.text)
    if reasons:
        return {"ok": False, "failure_code": "task_not_ready", "failure_class": "precondition",
            "side_effect_state": "none", "error": "; ".join(dict.fromkeys(reasons)),
            "task_digest": invocation.task_digest, "task_subtask_id": subtask_id, "retryable": False}
    return None
