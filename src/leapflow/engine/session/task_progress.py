# Copyright (c) Alibaba, Inc. and its affiliates.
"""Immutable stage projections from the existing host execution ledger, not a loop/store."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Mapping

from leapflow.domain.skill_types import (
    PostconditionEvidence, SkillInvocation, TaskCheckpoint, observation_names_task_subject,
)
from leapflow.domain.task import TaskSpec, task_dependencies

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from leapflow.engine.tools.tool_execution import ToolExecutionRecord


def _effect(record: ToolExecutionRecord) -> bool:
    from leapflow.engine.tools.tool_execution import result_is_observation, result_reports_no_effect

    uncertain = isinstance(record.result, dict) and (record.result.get("effect_uncertain") or record.result.get("side_effect_uncertain"))
    return record.policy != "read_only" and bool(
        uncertain or not result_reports_no_effect(record.result) and not result_is_observation(record.result))


def _valid(observation: PostconditionEvidence, record: ToolExecutionRecord,
           invocation: SkillInvocation, task: TaskSpec, condition: Any, boundary: float,
           lower: float) -> bool:
    from leapflow.engine.tools.tool_execution import result_is_observation

    return (observation.invocation_id == invocation.invocation_id and observation.scope == invocation.scope
        and observation.condition == condition.text
        and observation_names_task_subject(task, invocation, condition.role_id, observation.subject)
        and bool(observation.evidence_refs)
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
    """Check the next physical program after authoritative planning, before approval/start.

    Returns a refusal, ``None`` when nothing is open, or ``{"ok": True, "review": [...]}``:
    task statements only a human can settle (unconfirmed intent, descriptive conditions no
    skill measures). Those are disclosed at the plan approval, which is the structured
    review; they never become a dead end that no product path can answer.
    """
    if invocation is None or not invocation.task_contract_json:
        return None
    task = TaskSpec.parse(invocation.task_contract_json)
    related = tuple(row for row in records if row.skill_invocation == invocation)
    # The stage is the task's own state, not a spelling test: a caller that names none is bound to
    # the stage whose turn it is, and the guard reports that id so the run is attributed to it.
    resolved = subtask_id or open_stage(task, related)
    node = next((item for item in task.subtasks if item.subtask_id == resolved), None)
    reasons = []
    review: list[str] = []
    if not plan.get("digest") or not plan.get("skill_id"):
        reasons.append("Obtain an authoritative validated node plan before task adaptation")
    if node is None or node.kind not in {"procedure", "recovery"}:
        eligible = [item.subtask_id for item in task.subtasks if item.kind in {"procedure", "recovery"}]
        reasons.append("Select an eligible physical leaf using task_subtask_id: " + ", ".join(eligible))
    conditions = {item.condition_id: item for item in task.conditions}
    if task.goal_source.confirmation_required or task.goal_validation.status == "contradicted":
        review.append("Physical intent is not confirmed by evidence: " + task.task_goal)
    clause_ids = {clause.clause_id for clause in task.goal_validation.clauses}
    if clause_ids != {ref for leaf in task.subtasks for ref in leaf.goal_clause_ids}:
        review.append("Clause-to-stage correspondence is unreviewed; confirm the stated stages match the goal")
    params = json.loads(invocation.parameters_json)
    supplied = {name for name, value in params.items() if value not in (None, "", {}, [])}
    missing = sorted(item.name for item in task.inputs if item.required and item.name not in supplied)
    if missing:
        reasons.append("Resolve invocation inputs: " + ", ".join(missing))
    if node:
        runtime = sorted(name for name in node.required_inputs if name not in supplied | set(missing))
        if runtime:
            review.append(f"Stage {node.subtask_id} resolves its runtime inputs from fresh observation before motion: "
                          + ", ".join(runtime))
    receipts = checkpoints(invocation, records, now=now)
    if node:
        for dependency in task_dependencies(task, node.subtask_id):
            parent = next(item for item in task.subtasks if item.subtask_id == dependency)
            mandatory = {ref for ref in parent.checkpoint_ids if conditions[ref].mandatory}
            proved = {item.condition_id for item in receipts if item.subtask_id == dependency
                      and item.observation.status == "satisfied"}
            violated = {item.condition_id for item in receipts if item.subtask_id == dependency
                        and item.observation.status == "violated"}
            unproved = mandatory - proved
            if violated or any(conditions[ref].metric_required for ref in unproved):
                reasons.append("Verify prerequisite subtask: " + dependency)
            elif unproved or not mandatory:
                review.append(f"Stage {dependency} has no measured verification"
                             + (": " + "; ".join(conditions[ref].text for ref in sorted(unproved)) if unproved else ""))
        if not node.checkpoint_ids:
            review.append(f"Stage {node.subtask_id} declares no verification checkpoint; its outcome stays unverified")
    finished = time.time() if now is None else now
    if any(_effect(row) and (row.status == "running" or not isinstance(row.result, dict)
           or row.result.get("effect_uncertain") or row.result.get("side_effect_uncertain")
           or row.result.get("side_effect_state") != "committed") for row in related):
        reasons.append("Resolve in-flight/uncertain effects through the existing recovery coordinator before advancing")
    last_effect = max((row.completed_at or row.created_at for row in related if _effect(row)), default=invocation.started_at)
    for condition in task.conditions:
        if condition.scope != "initial" or not condition.mandatory or last_effect > invocation.started_at:
            continue
        observed = [observation for row in related for observation in row.postcondition_evidence
                    if _valid(observation, row, invocation, task, condition, finished, last_effect)]
        if observed and {item.status for item in observed} == {"satisfied"}:
            continue
        if condition.metric_required or any(item.status == "violated" for item in observed):
            reasons.append("Obtain fresh initial-condition proof: " + condition.text)
        else:
            review.append("Initial condition is unverified: " + condition.text)
    scopes = {task.task_id, resolved}
    ancestor = node
    while ancestor is not None and ancestor.parent_id != task.task_id:
        scopes.add(ancestor.parent_id)
        ancestor = next(item for item in task.subtasks if item.subtask_id == ancestor.parent_id)
    for requirement in task.requirements:
        if requirement.category == "runtime_unknown" and requirement.blocking_scope in scopes:
            review.append("Task-critical requirement, resolved by your approval: " + requirement.text)
    attribution = {} if resolved == subtask_id else {"task_subtask_id": resolved}
    if reasons:
        return {"ok": False, "failure_code": "task_not_ready", "failure_class": "precondition",
            "side_effect_state": "none", "error": "; ".join(dict.fromkeys(reasons)),
            "task_digest": invocation.task_digest, "retryable": False, **attribution}
    if review or attribution:
        return {"ok": True, "review": list(dict.fromkeys(review)), **attribution}
    return None


@dataclass(frozen=True)
class TaskProgress:
    """Advisory projection, distinct from canonical verification and loop termination."""

    unattempted_effects: tuple[str, ...] = ()
    committed_stages: tuple[str, ...] = ()
    verified_stages: tuple[str, ...] = ()
    unresolved_observations: tuple[str, ...] = ()
    unsettled_effects: bool = False
    failed_effects: tuple[str, ...] = ()
    unresolved_conditions: tuple[str, ...] = ()

    @property
    def unresolved_work(self) -> int:
        return (len(self.unattempted_effects) + len(self.failed_effects)
                + len(self.unresolved_observations) + len(self.unresolved_conditions) + int(self.unsettled_effects))


def project_progress(invocation: SkillInvocation | None, records: tuple[ToolExecutionRecord, ...], *,
                     now: float | None = None) -> TaskProgress:
    """Read only frozen declarations and exact invocation records; never infer from prose."""
    if invocation is None or not invocation.task_contract_json:
        return TaskProgress()
    task = TaskSpec.parse(invocation.task_contract_json)
    related = tuple(row for row in records if row.skill_invocation == invocation)
    effects = tuple(row for row in related if _effect(row))
    unsettled_stages = {row.task_subtask_id for row in effects if row.status == "running"
        or not isinstance(row.result, dict) or row.result.get("effect_uncertain")
        or row.result.get("side_effect_uncertain") or row.result.get("side_effect_state") != "committed"}
    committed = {row.task_subtask_id for row in effects if row.status == "completed"
        and isinstance(row.result, dict) and row.result.get("ok") is not False
        and not row.result.get("effect_uncertain") and not row.result.get("side_effect_uncertain")
        and row.result.get("side_effect_state") == "committed"}
    receipts = checkpoints(invocation, related, now=now)
    satisfied = {(item.subtask_id, item.condition_id) for item in receipts if item.observation.status == "satisfied"}
    mandatory = {item.condition_id for item in task.conditions if item.mandatory}
    failed = {row.task_subtask_id for row in related if isinstance(row.result, dict)
              and row.result.get("ok") is False and row.result.get("failure_code")
              and row.result.get("side_effect_state") == "none" and row.status != "running"}
    unattempted, blocked, verified, observations = [], [], [], []
    for node in task.subtasks:
        if node.kind == "group":
            continue
        required = {(node.subtask_id, ref) for ref in node.checkpoint_ids if ref in mandatory}
        if node.kind in {"procedure", "recovery"} and node.subtask_id not in committed:
            attempted = any(row.task_subtask_id == node.subtask_id for row in effects)
            if node.subtask_id not in unsettled_stages:
                (blocked if attempted or node.subtask_id in failed else unattempted).append(node.subtask_id)
        elif required and required <= satisfied:
            verified.append(node.subtask_id)
        elif required or node.kind == "observation":
            observations.append(node.subtask_id)
    finished = time.time() if now is None else now
    last_effect = max((row.completed_at or row.created_at for row in effects), default=invocation.started_at)
    unresolved_conditions = []
    for condition in task.conditions:
        if condition.scope != "terminal" or not condition.mandatory:
            continue
        observed = [observation for row in related if row.status == "completed"
            and isinstance(row.result, dict) and row.result.get("ok") is not False
            for observation in row.postcondition_evidence
            if _valid(observation, row, invocation, task, condition, finished, last_effect)]
        if not observed or {item.status for item in observed} != {"satisfied"} or len({item.subject for item in observed}) != 1:
            unresolved_conditions.append(condition.condition_id)
    return TaskProgress(tuple(unattempted), tuple(sorted(committed)), tuple(verified),
                        tuple(observations), bool(unsettled_stages), tuple(blocked), tuple(unresolved_conditions))


def open_stage(task: TaskSpec, related: tuple[ToolExecutionRecord, ...]) -> str:
    """The physical leaf whose turn it is: the first uncommitted one whose prerequisites are committed."""
    physical = [item for item in task.subtasks if item.kind in {"procedure", "recovery"}]
    committed = {row.task_subtask_id for row in related if _effect(row) and row.status == "completed"
                 and isinstance(row.result, dict) and row.result.get("ok") is not False
                 and not row.result.get("effect_uncertain") and not row.result.get("side_effect_uncertain")
                 and row.result.get("side_effect_state") == "committed"}
    return next((item.subtask_id for item in physical if item.subtask_id not in committed
                 and set(task_dependencies(task, item.subtask_id)) <= committed), "")
