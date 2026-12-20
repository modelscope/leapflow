# Copyright (c) Alibaba, Inc. and its affiliates.
"""Assemble exact-revision task evidence; never grade a final chat sentence.

The terminal assembler consumes the existing execution ledger and explicit human
responses. Observation producers own native-check meaning and subjects; model
assessments stay advisory. Missing, stale, foreign, or historical evidence is unknown.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Iterable, Literal, Protocol, runtime_checkable

from leapflow.domain.skill_types import (
    PostconditionEvidence, SkillInvocation, SkillOutcomeEvidence, TaskBlocker, TaskRunAssociation,
    UserObservationRequest, UserObservationResponse, observation_names_task_subject,
)

if TYPE_CHECKING:
    from leapflow.engine.tools.tool_execution import ToolExecutionRecord


@runtime_checkable
class UserOutcomeObserver(Protocol):
    """Only a human input surface may supply these task-local answers."""

    async def observe_outcome(self, request: UserObservationRequest) -> UserObservationResponse | None: ...


async def collect_user_observations(
    outcome: SkillOutcomeEvidence, observer: UserOutcomeObserver, *, ttl_s: float,
) -> tuple[PostconditionEvidence, ...]:
    """Ask only unresolved conditions; never interpret approval or model prose."""
    import uuid

    observations: list[PostconditionEvidence] = []
    from leapflow.domain.task import TaskSpec

    task = TaskSpec.parse(outcome.invocation.task_contract_json) if outcome.invocation.task_contract_json else None
    if outcome.side_effect_state in {"partial", "unknown"}:
        return ()  # Existing recovery owns uncertain effects; human outcomes cannot settle them.
    for condition in outcome.postconditions:
        if condition.condition in outcome.observation_ineligible_conditions:
            continue
        if task and any(item.text == condition.condition and item.metric_required for item in task.conditions):
            continue
        if condition.status != "unknown" and condition.basis in ("native_measured", "user_observed"):
            continue
        question = UserObservationRequest(uuid.uuid4().hex, outcome.invocation,
            condition.condition, condition.subject)
        response = await observer.observe_outcome(question)
        if response is None:
            break
        if not isinstance(response, UserObservationResponse) or not response.answers(question):
            logging.getLogger(__name__).warning("skill_outcome.foreign_user_response")
            continue
        now = time.time()
        observations.append(PostconditionEvidence(
            outcome.invocation.invocation_id, outcome.invocation.scope, condition.condition,
            response.subject.strip(), response.status, "user_observed",
            (f"user-observation:{question.request_id}",), now, now + max(0.1, ttl_s),
            condition.transition_refs, "Explicit task-local human observation; not execution approval",
        ))
    return tuple(observations)


def _result_run_ids(result: Any) -> tuple[str, ...]:
    """Keep returned and cancellation-retained run identities without inferring outcomes."""
    if not isinstance(result, dict):
        return ()
    retained = result.get("run_ids", ())
    values = (result.get("run_id"), *(retained if isinstance(retained, (list, tuple)) else ()))
    return tuple(dict.fromkeys(value for value in values if isinstance(value, str) and value))


def _execution_completion(invocation: SkillInvocation, records: tuple[ToolExecutionRecord, ...],
                          side_effect: str) -> tuple[TaskBlocker | None, tuple[str, ...]]:
    """Eligibility follows declared stage associations and typed no-effect failures only."""
    from leapflow.domain.task import TaskSpec, task_dependencies
    from leapflow.engine.session.task_progress import project_progress

    if not invocation.task_contract_json or side_effect in {"partial", "unknown"}:
        return None, ()
    task = TaskSpec.parse(invocation.task_contract_json)
    leaves = tuple(node for node in task.subtasks if node.kind != "group")
    physical = {node.subtask_id for node in leaves if node.kind in {"procedure", "recovery"}}
    progress = project_progress(invocation, records)
    failures = tuple(row.execution_id for row in records if row.task_subtask_id in physical
        and isinstance(row.result, dict) and row.result.get("ok") is False and row.result.get("failure_code")
        and row.result.get("side_effect_state") == "none" and row.status != "running")
    blocker = (TaskBlocker("required_effects_not_started", tuple(sorted(physical)), failures)
        if physical and failures and side_effect == "none" and not progress.unsettled_effects
        and not any(row.status == "running" for row in records) else None)
    ineligible = []
    for condition in task.conditions:
        if condition.text not in invocation.postconditions:
            continue
        associated = [node for node in leaves if condition.condition_id in node.checkpoint_ids]
        # A declared terminal scope on a wholly effectful task cannot be observed
        # after a proven failure to begin. Mixed/unattributed tasks remain ambiguous.
        if not associated and condition.scope == "terminal" and blocker and len(physical) == len(leaves):
            ineligible.append(condition.text)
            continue
        prerequisites = {node.subtask_id for node in associated}
        pending = list(prerequisites)
        while pending:
            for dependency in task_dependencies(task, pending.pop()):
                if dependency not in prerequisites:
                    prerequisites.add(dependency)
                    pending.append(dependency)
        # Missing associations or absent execution evidence retain legitimate human observation.
        if (blocker or side_effect == "committed") and prerequisites & physical - set(progress.committed_stages):
            ineligible.append(condition.text)
    return blocker, tuple(ineligible)


def assemble_skill_outcome(
    invocation: SkillInvocation,
    records: tuple[ToolExecutionRecord, ...],
    terminal_status: Literal["completed", "refused", "cancelled", "failed"],
    *, now: float | None = None, user_observations: tuple[PostconditionEvidence, ...] = (),
) -> SkillOutcomeEvidence:
    """Validate caller/time/subject coverage without inventing task semantics."""
    from leapflow.engine.tools.tool_execution import result_is_observation

    finished = time.time() if now is None else now
    selected: dict[str, PostconditionEvidence] = {}
    effects: list[str] = []
    references: list[str] = []
    related = tuple(record for record in records if record.skill_invocation == invocation)
    # A check before a later mutation is not a terminal-state observation. Without
    # declared effect/subject coverage, invalidate conservatively across the task.
    last_effect_at = max((record.completed_at or record.created_at for record in related
        if record.policy != "read_only" and not result_is_observation(record.result)
        and not (isinstance(record.result, dict) and record.result.get("side_effect_state") == "none")), default=0.0)
    for record in related:
        references.append(record.execution_id)
        result = record.result if isinstance(record.result, dict) else {}
        state = result.get("side_effect_state")
        if result.get("effect_uncertain") or result.get("side_effect_uncertain"):
            state = "unknown"
        if state not in ("none", "committed", "partial", "unknown"):
            state = "none" if record.policy == "read_only" else "unknown"
        effects.append(state)
        if record.status not in ("completed", "failed_final", "failed_retryable"):
            continue
        # A negative measured check may be a failed tool result. Preserve the
        # observation, not its transport success; refusals and cancelled work
        # cannot provide a completed check. Failed effectful calls stay excluded.
        if (record.status != "completed" or result.get("ok") is False) and not result_is_observation(result):
            continue
        for observation in record.postcondition_evidence:
            if (observation.invocation_id != invocation.invocation_id or observation.scope != invocation.scope
                    or observation.condition not in invocation.postconditions or not observation.subject
                    or not observation.evidence_refs
                    or set(observation.evidence_refs).intersection(invocation.evidence_refs)
                    or observation.observed_at < max(invocation.started_at, last_effect_at,
                        record.created_at if observation.basis == "native_measured" else invocation.started_at)
                    or observation.observed_at > min(finished, record.completed_at)
                    or observation.expires_at <= finished):
                continue
            if observation.basis == "native_measured" and not (record.policy == "read_only" or result_is_observation(result)):
                continue
            if observation.basis == "unverified":
                continue
            old = selected.get(observation.condition)
            if old is not None and (old.subject != observation.subject or old.status != observation.status):
                # Contradiction is review evidence, not a majority vote or a latest
                # sentence winning. A fresh task-local reassessment can resolve it.
                selected[observation.condition] = replace(observation, status="unknown", basis="unverified",
                    reason="Conflicting condition or subject observations require clarification")
            elif old is None or old.basis == "model_assessed" and observation.basis != "model_assessed":
                selected[observation.condition] = observation
    for observation in user_observations:
        if (observation.basis != "user_observed" or observation.invocation_id != invocation.invocation_id
                or observation.scope != invocation.scope or observation.condition not in invocation.postconditions
                or not observation.evidence_refs or not observation.subject and observation.status != "unknown"
                or set(observation.evidence_refs).intersection(invocation.evidence_refs)
                or not max(invocation.started_at, last_effect_at) <= observation.observed_at <= finished
                or observation.expires_at <= finished):
            continue
        old = selected.get(observation.condition)
        if old is not None and old.status != "unknown" and old.basis == "native_measured":
            continue  # An already established measured condition did not need a human prompt.
        if old is not None and old.subject and observation.subject != old.subject:
            continue
        selected[observation.condition] = observation
        references.extend(observation.evidence_refs)
    conditions = tuple(selected.get(condition) or PostconditionEvidence(
        invocation_id=invocation.invocation_id, scope=invocation.scope, condition=condition, subject="",
        reason="No fresh, caller-owned observation establishes this condition",
    ) for condition in invocation.postconditions)
    side_effect: Literal["none", "committed", "partial", "unknown"] = (
        "unknown" if "unknown" in effects else "partial" if "partial" in effects
        else "committed" if "committed" in effects else "none"
    )
    from leapflow.engine.session.task_progress import checkpoints
    from leapflow.domain.task import TaskSpec

    eligible_subtasks: set[str] = set()
    if invocation.task_contract_json:
        task = TaskSpec.parse(invocation.task_contract_json)
        eligible_subtasks = {item.subtask_id for item in task.subtasks if item.kind != "group"}
        declarations = {item.text: item for item in task.conditions if item.scope == "terminal"}
        conditions = tuple(replace(item, status="unknown", basis="unverified", reason="Task subject/metric proof is missing")
            if item.status != "unknown" and item.condition in declarations and (
                not observation_names_task_subject(task, invocation, declarations[item.condition].role_id, item.subject) or
                declarations[item.condition].metric_required and item.basis != "native_measured") else item
            for item in conditions)
    blocker, ineligible = _execution_completion(invocation, related, side_effect)
    return SkillOutcomeEvidence(invocation, terminal_status, conditions,
        tuple(dict.fromkeys(references)), side_effect, finished, checkpoints(invocation, related, now=finished),
        tuple(TaskRunAssociation(invocation.invocation_id, invocation.task_digest, row.task_subtask_id,
            row.execution_id, run_id) for row in related if invocation.task_digest
            and row.task_subtask_id in eligible_subtasks for run_id in _result_run_ids(row.result)),
        task_blocker=blocker, observation_ineligible_conditions=ineligible)


def project_document_maturity(
    records: Iterable[str], document_digest: str, *, policy: Any = None,
    structural_defect: bool = False,
) -> dict[str, Any]:
    """Replay durable outcomes without granting plugin trust or approval exemptions."""
    from leapflow.learning.plugin_trust import PluginTrustLedger

    ledger = policy or PluginTrustLedger()
    verified = failures = unknown = 0
    for raw in records:
        # Digest matching needs the full evidence decode; skip records that cannot
        # belong to this document before paying that cost on a discovery hot path.
        if document_digest not in raw:
            continue
        try:
            outcome = SkillOutcomeEvidence.from_mapping(json.loads(raw))
        except (ValueError, TypeError, KeyError, AttributeError):
            logging.getLogger(__name__).warning("skill_outcome.invalid_persisted_evidence")
            continue
        if outcome.invocation.document_digest != document_digest:
            continue
        if outcome.verified_success:
            verified += 1
            ledger.record_success(document_digest)
        elif outcome.task_status == "violated" and any(
            item.status == "violated" and item.basis in ("native_measured", "user_observed")
            for item in (*outcome.postconditions, *(receipt.observation for receipt in outcome.checkpoints))
        ):
            failures += 1
            ledger.record_failure(document_digest)
        else:
            unknown += 1
            ledger.record_unverified(document_digest)
    if structural_defect:
        ledger.record_failure(document_digest, hard=True)
    state = ledger.to_state()
    return {"tier": ledger.level(document_digest).name, "frozen": ledger.is_frozen(document_digest),
            "verified_successes": verified, "verified_failures": failures, "unverified_outcomes": unknown,
            "success_streak": state["consecutive_ok"].get(document_digest, 0),
            "failure_streak": state["consecutive_fail"].get(document_digest, 0),
            "document_digest": document_digest, "approval_exemption": False}


def document_evidence_status(library: Any, skill_id: str, digest: str) -> dict[str, Any]:
    """One exact-content maturity projection for discovery, curation, and activation."""
    if library is not None:
        try:
            return library.document_maturity(skill_id, digest)
        except Exception:
            logging.getLogger(__name__).warning("skill_outcome.maturity_unavailable", exc_info=True)
    return {"tier": "UNASSESSED", "frozen": False, "document_digest": digest,
            "approval_exemption": False, "reason": "Durable outcome history is unavailable"}


def outcome_notice(outcome: SkillOutcomeEvidence) -> str:
    """Small honest verification summary for the same streaming/nonstreaming final."""
    identity = f"/{outcome.invocation.name} revision {outcome.invocation.revision}"
    if outcome.side_effect_state in {"partial", "unknown"}:
        return (f"Skill outcome ({identity}): unverified; side effects are {outcome.side_effect_state}; "
                f"task conditions are {outcome.task_status}, not verified task success. "
                "Do not repeat actions blindly. Use the existing user-mediated or checkpoint recovery "
                "path to establish current state before resuming. Task outcome confirmation cannot "
                "settle these effects; no maturity promotion applies.")
    if outcome.task_blocker is not None:
        return (f"Skill outcome ({identity}): incomplete/blocked before required task effects began; "
                "no required task effect or execution outcome is established. Resolve the reported blocker, "
                "obtain fresh evidence, and explicitly invoke again. Conditions remain unverified.")
    if outcome.verified_success:
        return f"Skill outcome ({identity}): postconditions verified. Downstream approvals still apply."
    if outcome.task_status == "violated":
        violated = "; ".join(item.condition for item in (*outcome.postconditions,
            *(receipt.observation for receipt in outcome.checkpoints)) if item.status == "violated")
        return f"Skill outcome ({identity}): violated postcondition — {violated}. Review observations before retrying."
    if outcome.task_status == "satisfied":
        basis = "model-assessed" if any(item.basis == "model_assessed" for item in outcome.postconditions) else "observed conditions"
        return (f"Skill outcome ({identity}): {basis}, but invocation {outcome.terminal_status} "
                f"with side effects {outcome.side_effect_state}; not verified task success, no maturity promotion.")
    unknown = "; ".join(item.condition for item in outcome.postconditions if item.status == "unknown")
    if unknown:
        return (f"Skill outcome ({identity}): unverified. "
                f"Obtain an observation or explicit user confirmation for: {unknown}.")
    if not outcome.postconditions:
        return f"Skill outcome ({identity}): unverified. Task postconditions are undeclared; review the intended outcome before retrying."
    return (f"Skill outcome ({identity}): unverified. Every declared postcondition was observed, but a stage "
            "verification checkpoint is missing or unproven, so this is not verified task success and no maturity "
            "promotion applies.")
