# Copyright (c) Alibaba, Inc. and its affiliates.
"""Exact-revision outcome evidence, separate from tool status and structural feedback."""
from dataclasses import asdict, replace
import json
import time
import pytest

from leapflow.domain.events import RecordScope
from leapflow.domain.skill_types import PostconditionEvidence, SkillInvocation, SkillOutcomeEvidence
from leapflow.engine.tools.tool_execution import ToolExecutionLedger, ToolExecutionRecord
from leapflow.learning.plugin_trust import PluginTrustLedger
from leapflow.learning.skill_outcome import assemble_skill_outcome, outcome_notice
from leapflow.storage.conversation_store import DuckDBConversationStore
from leapflow.storage.skill_library import SkillExecution, SkillLibraryStore

pytestmark = pytest.mark.component


def test_task_milestones_survive_later_effects_but_terminal_proof_must_be_fresh():
    from tests.test_task_contract import example_task
    from leapflow.engine.session.task_progress import checkpoints, guard_effect

    task = example_task()
    active = invocation(skill_id=task.skill_id, revision=task.revision,
        postconditions=("Returned and released",), task_contract_json=task.canonical_bytes().decode(),
        task_digest=task.content_digest())
    records = []
    for index, stage in enumerate(("pick", "display", "return")):
        at = 101 + index * 4
        effect = record(active, execution_id=stage + "-effect", task_subtask_id=stage,
            policy="mutating_once", created_at=at, completed_at=at + 1,
            result={"ok": True, "side_effect_state": "committed", "run_id": stage + "-run"})
        check = observation(active, condition=stage + " achieved", subject=task.task_id,
            observed_at=at + 2, expires_at=at + 3.5)
        check_record = record(active, (check,), execution_id=stage + "-check", task_subtask_id=stage,
            created_at=at + 1.5, completed_at=at + 3)
        records.extend((effect, check_record))
        assert guard_effect(active, tuple(records), stage, {"digest": "planned", "skill_id": "capability"}, now=at + 3) is None
    terminal = observation(active, subject=task.task_id, observed_at=114, expires_at=120)
    final = record(active, (terminal,), created_at=113, completed_at=115)
    outcome = assemble_skill_outcome(active, (*records, final), "completed", now=116)
    assert len(outcome.checkpoints) == 3 and outcome.checkpoints_verified and outcome.verified_success
    assert {item.subtask_id for item in outcome.task_runs} == {"pick", "display", "return"}
    assert SkillOutcomeEvidence.from_mapping(outcome.to_dict()) == outcome
    assert all(item.observation.expires_at < outcome.completed_at for item in outcome.checkpoints)
    earlier = replace(final, created_at=103, completed_at=104,
                      postcondition_evidence=(replace(terminal, observed_at=103.5),))
    stale = assemble_skill_outcome(active, (*records, earlier), "completed", now=116)
    assert stale.checkpoints_verified and not stale.verified_success
    uncertain = replace(records[-2], result={"ok": False, "side_effect_state": "unknown"})
    missing = assemble_skill_outcome(active, (*records[:-2], uncertain, records[-1], final), "completed", now=116)
    assert not missing.checkpoints_verified and not missing.verified_success
    assert guard_effect(active, (uncertain,), "return", {"digest": "planned", "skill_id": "capability"}, now=116)
    assert checkpoints(active, (replace(records[1], postcondition_evidence=(replace(records[1].postcondition_evidence[0], basis="model_assessed"),)),), now=116) == ()


def test_unconfirmed_or_descriptive_task_items_are_disclosed_at_approval_not_dead_ends():
    from tests.test_task_contract import example_task
    from leapflow.domain.task import GoalSource, TaskInput
    from leapflow.engine.session.task_progress import guard_effect

    confirmed = example_task()
    learned = replace(confirmed, goal_source=GoalSource("cli", "intent-1", "learning_only", True),
        subtasks=tuple(replace(node, checkpoint_ids=(), required_inputs=("object-pose-estimate",)) for node in confirmed.subtasks),
        inputs=(TaskInput("object-pose-estimate", "requirement", "Pose from fresh observation", False),))
    active = invocation(skill_id=learned.skill_id, revision=learned.revision,
        task_contract_json=learned.canonical_bytes().decode(), task_digest=learned.content_digest(),
        parameters_json=json.dumps({"instruction": "Execute the learned task"}))
    plan = {"digest": "planned", "skill_id": "capability"}
    confirmed_active = invocation(skill_id=confirmed.skill_id, revision=confirmed.revision,
        task_contract_json=confirmed.canonical_bytes().decode(), task_digest=confirmed.content_digest(),
        parameters_json=json.dumps({"instruction": "Run the task"}))
    # No skill measures a learned condition: the open items are one approval disclosure, not a refusal.
    opened = guard_effect(active, (), "pick", plan, now=103)
    assert opened["ok"] is True and any("Physical intent is not confirmed" in item for item in opened["review"])
    assert any("object-pose-estimate" in item for item in opened["review"])
    assert any("declares no verification checkpoint" in item for item in opened["review"])
    # A stage whose dependency was measured violated, a missing required invocation input,
    # or an uncertain in-flight effect still refuses.
    violated = observation(confirmed_active, condition="pick achieved", subject=confirmed.task_id, status="violated",
                           basis="native_measured", observed_at=104, expires_at=110)
    stage = (record(confirmed_active, execution_id="pick-effect", task_subtask_id="pick", policy="mutating_once", created_at=101,
                    completed_at=102, result={"ok": True, "side_effect_state": "committed"}),
             record(confirmed_active, (violated,), execution_id="pick-check", task_subtask_id="pick", created_at=103.5, completed_at=104.5))
    refused = guard_effect(confirmed_active, stage, "display", plan, now=105)
    assert refused["failure_code"] == "task_not_ready" and "Verify prerequisite subtask: pick" in refused["error"]
    demanded = replace(learned, inputs=(*learned.inputs, TaskInput("placement-target", "requirement", "Where to put it back")))
    strict = replace(active, task_contract_json=demanded.canonical_bytes().decode(), task_digest=demanded.content_digest())
    assert "Resolve invocation inputs: placement-target" in guard_effect(strict, (), "pick", plan, now=103)["error"]
    uncertain = record(active, execution_id="moving", task_subtask_id="pick", policy="mutating_once",
                       result={"ok": True, "side_effect_state": "unknown"})
    assert guard_effect(active, (uncertain,), "display", plan, now=104)["failure_code"] == "task_not_ready"


def test_cancelled_task_retains_confirmed_runs_without_promoting_outcome(tmp_path):
    from tests.test_task_contract import example_task

    task = example_task()
    active = invocation(skill_id=task.skill_id, revision=task.revision,
        task_contract_json=task.canonical_bytes().decode(), task_digest=task.content_digest())
    cancelled = record(active, task_subtask_id="pick", result={
        "ok": False, "failure_code": "tool_cancelled", "side_effect_state": "unknown",
        "run_ids": ["confirmed-run", "confirmed-run", "other-confirmed-run"]})
    foreign = replace(cancelled, skill_invocation=replace(active, invocation_id="foreign"))
    unbound = replace(cancelled, task_subtask_id="")
    outcome = assemble_skill_outcome(active, (cancelled, foreign, unbound), "cancelled", now=104)
    assert [item.run_id for item in outcome.task_runs] == ["confirmed-run", "other-confirmed-run"]
    assert all(item.subtask_id == "pick" and item.invocation_id == active.invocation_id for item in outcome.task_runs)
    assert outcome.task_status == "unknown" and not outcome.verified_success
    path = tmp_path / "cancelled-task.duckdb"
    store = SkillLibraryStore(path)
    try:
        store.save_runtime_outcome(outcome)
    finally:
        store.close()
    store = SkillLibraryStore(path)
    try:
        assert store.load_runtime_outcome(active.invocation_id, scope=active.scope) == outcome
    finally:
        store.close()


@pytest.mark.parametrize("omission", ["terminal", "clauses"])
def test_root_success_requires_full_terminal_and_clause_coverage(omission):
    from leapflow.domain.demonstration import IntentCondition
    from leapflow.domain.skill_types import TaskCheckpoint
    from tests.test_task_contract import example_task

    task = example_task()
    if omission == "terminal":
        task = replace(task, conditions=(*task.conditions, IntentCondition("extra", "Placement equality measured", "", "terminal")))
    else:
        task = replace(task, subtasks=tuple(replace(node, goal_clause_ids=()) for node in task.subtasks))
    active = invocation(skill_id=task.skill_id, revision=task.revision,
        task_contract_json=task.canonical_bytes().decode(), task_digest=task.content_digest(),
        postconditions=("Returned and released",))
    receipts = tuple(TaskCheckpoint(active.invocation_id, active.task_digest, stage, stage + "-verified",
        observation(active, condition=stage + " achieved", subject=task.task_id,
                    observed_at=101 + index, expires_at=109), 101.5 + index, (stage + "-execution",))
        for index, stage in enumerate(("pick", "display", "return")))
    terminal = observation(active, subject=task.task_id, observed_at=104, expires_at=110)
    result = SkillOutcomeEvidence(active, "completed", (terminal,), completed_at=105, checkpoints=receipts)
    assert result.task_status == "unknown" and not result.postconditions_verified and not result.verified_success


def test_task_terminal_metric_and_subject_are_not_verified_by_human_opinion():
    from tests.test_task_contract import example_task

    task = example_task()
    task = replace(task, conditions=(*task.conditions[:-1], replace(task.conditions[-1], metric_required=True)))
    active = invocation(skill_id=task.skill_id, revision=task.revision, task_contract_json=task.canonical_bytes().decode(),
        task_digest=task.content_digest(), postconditions=(task.conditions[-1].text,))
    human = observation(active, subject=task.task_id, basis="user_observed")
    outcome = SkillOutcomeEvidence(active, "completed", (human,), completed_at=104)
    assert not outcome.postconditions_verified and not outcome.verified_success


def test_observation_of_an_unselected_role_subject_is_kept():
    from leapflow.domain.task import TaskInput, TaskRole
    from leapflow.engine.session.task_progress import checkpoints
    from tests.test_task_contract import example_task

    task = example_task()
    task = replace(task, roles=(TaskRole("source-1-box", "Small blue box", "source-1", "role_2"),),
        inputs=(TaskInput("role_2", "selector", "Box to pick", required=False),),
        conditions=(*(replace(item, role_id="source-1-box") for item in task.conditions),))

    def active(parameters):
        return invocation(skill_id=task.skill_id, revision=task.revision,
            task_contract_json=task.canonical_bytes().decode(), task_digest=task.content_digest(),
            postconditions=(task.conditions[-1].text,), parameters_json=json.dumps(parameters))

    def terminal(invocation_, subject):
        seen = observation(invocation_, subject=subject, basis="user_observed", evidence_refs=("human:1",))
        return assemble_skill_outcome(invocation_, (), "completed", now=105, user_observations=(seen,)).postconditions[0]

    # A plain /skill instruction selects no role subject, so no observation could ever name one.
    plain = active({"instruction": "Run the task"})
    assert terminal(plain, "the blue box on the table").status == "satisfied"
    assert terminal(plain, "").status == "unknown"
    selected = active({"role_2": {"subject": "box-7"}})
    assert terminal(selected, "the blue box on the table").status == "unknown"
    assert terminal(selected, "box-7").status == "satisfied"
    # The same rule admits a measured stage checkpoint of an unselected role.
    effect = record(plain, execution_id="pick-effect", task_subtask_id="pick", policy="mutating_once",
                    created_at=101, completed_at=101.5, result={"ok": True, "side_effect_state": "committed"})
    measured = observation(plain, condition="pick achieved", subject="box-9")
    check = record(plain, (measured,), execution_id="pick-check", task_subtask_id="pick", created_at=101.5, completed_at=103)
    assert [item.observation.subject for item in checkpoints(plain, (effect, check), now=104)] == ["box-9"]
    # Without declared stage checkpoints the answer is kept as evidence, but verifies nothing.
    unchecked = replace(task, subtasks=tuple(replace(node, checkpoint_ids=()) for node in task.subtasks))
    open_stages = replace(plain, task_contract_json=unchecked.canonical_bytes().decode(), task_digest=unchecked.content_digest())
    outcome = assemble_skill_outcome(open_stages, (), "completed", now=105, user_observations=(
        observation(open_stages, subject="the blue box on the table", basis="user_observed", evidence_refs=("human:1",)),))
    assert outcome.task_status == "unknown" and not outcome.verified_success
    assert "stage verification checkpoint is missing or unproven" in outcome_notice(outcome)


def invocation(**overrides):
    return replace(SkillInvocation("inv-1", "turn-1", RecordScope("p", "w", "s"),
        "skill-1", "inspect", 7, "digest-7", evidence_refs=("historical-1",),
        postconditions=("Desired relation holds",), started_at=100), **overrides)


def observation(active=None, **overrides):
    active = active or invocation()
    return replace(PostconditionEvidence(active.invocation_id, active.scope,
        active.postconditions[0], "object-1/target-1", "satisfied", "native_measured",
        ("live-1",), 102, 110), **overrides)


def record(active=None, observations=(), **overrides):
    active = active or invocation()
    return replace(ToolExecutionRecord("exec-1", "s", "turn-1", "cmd", "call", "observe",
        "key", {}, "read_only", "completed", result={"ok": True, "side_effect_state": "none"},
        created_at=101, completed_at=103, skill_invocation=active,
        postcondition_evidence=observations), **overrides)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["partial", "unknown"])
@pytest.mark.parametrize("terminal", ["completed", "failed", "refused", "cancelled"])
@pytest.mark.parametrize("condition_status", ["unknown", "satisfied", "violated", "undeclared"])
async def test_uncertain_effect_notice_stays_recovery_first_without_changing_evidence(state, terminal, condition_status):
    from leapflow.learning.skill_outcome import collect_user_observations

    active = invocation(postconditions=() if condition_status == "undeclared" else invocation().postconditions)
    effect = record(active, execution_id="effect", policy="external_side_effect", status="failed_final",
        result={"ok": False, "failure_code": "guard_failed", "side_effect_state": state})
    records = (effect,)
    if condition_status in {"satisfied", "violated"}:
        check = observation(active, status=condition_status, observed_at=104.5)
        records += (record(active, (check,), execution_id="check", created_at=104, completed_at=105),)
    outcome = assemble_skill_outcome(active, records, terminal, now=106)
    before = outcome.to_dict()

    class Human:
        async def observe_outcome(self, request):
            pytest.fail("Task outcome confirmation cannot settle uncertain effects")

    for current in (outcome, SkillOutcomeEvidence.from_mapping(before)):
        notice = outcome_notice(current)
        assert "unverified" in notice
        assert f"side effects are {state}" in notice
        assert "user-mediated or checkpoint recovery" in notice
        assert "Do not repeat actions blindly" in notice
        assert "not verified task success" in notice
        assert "Obtain an observation or explicit user confirmation" not in notice
        assert await collect_user_observations(current, Human(), ttl_s=60) == ()
        assert current.to_dict() == before and not current.verified_success
    assert outcome.task_status == (condition_status if condition_status in {"satisfied", "violated"} else "unknown")


@pytest.mark.asyncio
async def test_user_confirmation_only_asks_unresolved_conditions_and_cannot_override_native():
    from leapflow.domain.skill_types import UserObservationResponse
    from leapflow.learning.skill_outcome import collect_user_observations

    active = invocation(postconditions=("Desired relation holds", "Another condition"))
    native = observation(active)
    provisional = assemble_skill_outcome(active, (record(active, (native,)),), "completed", now=104)
    requests = []
    class Human:
        async def observe_outcome(self, request):
            requests.append(request)
            return UserObservationResponse(request.request_id, active.invocation_id, active.scope,
                request.condition, "actual subject", "satisfied")
    human = await collect_user_observations(provisional, Human(), ttl_s=60)
    assert [item.condition for item in requests] == ["Another condition"]
    assert human[0].observed_at >= active.started_at
    assert human[0].evidence_refs[0].startswith("user-observation:")
    # A human response cannot silently override an already-established native condition.
    conflicting = observation(active, status="violated", basis="user_observed", evidence_refs=("human:1",))
    combined = assemble_skill_outcome(active, (record(active, (native,)),), "completed", now=104,
        user_observations=(conflicting,))
    assert combined.postconditions[0] == native


@pytest.mark.asyncio
async def test_foreign_user_response_and_approval_are_not_task_evidence():
    from leapflow.domain.skill_types import UserObservationResponse
    from leapflow.learning.skill_outcome import collect_user_observations
    from leapflow.security.approval import ApprovalDecision

    active = invocation()
    provisional = assemble_skill_outcome(active, (), "completed", now=104)
    class ApprovalSurface:
        async def observe_outcome(self, request):
            return ApprovalDecision.ALLOW_ONCE
    assert await collect_user_observations(provisional, ApprovalSurface(), ttl_s=60) == ()
    class ForeignHuman:
        async def observe_outcome(self, request):
            return UserObservationResponse(request.request_id, active.invocation_id,
                RecordScope("p", "foreign", "s"), request.condition, "subject", "satisfied")
    assert await collect_user_observations(provisional, ForeignHuman(), ttl_s=60) == ()


def test_verified_outcome_roundtrip_does_not_infer_from_model_sentence():
    active = invocation()
    outcome = assemble_skill_outcome(active, (record(observations=(observation(),)),), "completed", now=104)
    assert outcome.task_status == "satisfied" and outcome.verified_success
    assert SkillOutcomeEvidence.from_mapping(outcome.to_dict()) == outcome
    assert outcome.invocation.revision == 7
    assert "postconditions verified" in outcome_notice(outcome)
    empty = assemble_skill_outcome(active, (record(result={"ok": True, "text": "Task done"}),), "completed", now=104)
    assert empty.task_status == "unknown" and not empty.verified_success


@pytest.mark.parametrize("change", [
    {"scope": RecordScope("p", "another-workspace", "s")},
    {"invocation_id": "another-invocation"},
    {"evidence_refs": ("historical-1",)},
    {"observed_at": 99},
    {"observed_at": 105},
    {"expires_at": 104},
    {"subject": ""},
    {"evidence_refs": ()},
    {"condition": "Different relation"},
    {"basis": "unverified"},
])
def test_stale_foreign_historical_or_unbound_checks_remain_unknown(change):
    outcome = assemble_skill_outcome(invocation(), (record(observations=(observation(**change),)),), "completed", now=104)
    assert outcome.task_status == "unknown" and not outcome.verified_success


@pytest.mark.parametrize("status", ["completed", "failed", "refused", "cancelled"])
def test_model_assessment_never_promotes_even_with_all_conditions_resolved(status):
    outcome = assemble_skill_outcome(invocation(),
        (record(observations=(observation(basis="model_assessed"),)),), status, now=104)
    assert outcome.task_status == "satisfied" and not outcome.verified_success
    assert "model-assessed" in outcome_notice(outcome)


@pytest.mark.asyncio
@pytest.mark.parametrize("retryable", [False, True])
async def test_failed_measured_observation_survives_ledger_and_restart(tmp_path, retryable):
    path = tmp_path / "conversation.duckdb"
    store = DuckDBConversationStore(path)
    active = invocation()
    try:
        ledger = ToolExecutionLedger(store=store)
        pending, _ = ledger.reserve(session_id="s", turn_id="turn-1", command_id="cmd",
            tool_call_id="negative", tool_name="observe", arguments={},
            policy="external_side_effect", skill_invocation=active)
        # Use the actual producer/ledger clock rather than backdating evidence.
        check = observation(status="violated", observed_at=time.time(),
            expires_at=time.time() + 60)
        completed = ledger.complete(pending, {"ok": False, "retryable": retryable,
            "observation": True, "side_effect_state": "none", "skill_postconditions": [check]})
        expected = assemble_skill_outcome(active, (completed,), "failed", now=completed.completed_at)
        assert expected.task_status == "violated" and not expected.verified_success
        assert expected.side_effect_state == "none"
        key = completed.idempotency_key
    finally:
        store.close()
    store = DuckDBConversationStore(path)
    try:
        restored = store.get_tool_execution_by_key("s", key)
        assert restored.postcondition_evidence == (check,)
        assert assemble_skill_outcome(active, (restored,), "failed", now=completed.completed_at) == expected
    finally:
        store.close()


@pytest.mark.parametrize("change", [
    {"status": "cancelled"}, {"status": "running"},
    {"result": {"ok": False, "side_effect_state": "none"}},
    {"result": {"ok": False, "observation": True, "side_effect_state": "partial"}},
    {"result": {"ok": False, "observation": True, "side_effect_state": "none", "effect_uncertain": True}},
])
def test_failed_or_unfinished_call_without_observation_authority_cannot_supply_check(change):
    failed = record(observations=(observation(status="violated"),), policy="external_side_effect",
        status="failed_final", result={"ok": False, "observation": True, "side_effect_state": "none"})
    outcome = assemble_skill_outcome(invocation(), (replace(failed, **change),), "failed", now=104)
    assert outcome.task_status == "unknown" and not outcome.verified_success


@pytest.mark.parametrize("change", [
    "foreign_session", "foreign_task", "foreign_workspace", "missing_context", "mutation", "effects",
    "cancelled", "expired", "future", "historical", "unbound", "duplicate", "bad_clock", "missing_subject",
])
def test_native_boundary_refuses_stale_foreign_or_nonobservational_measurements(tmp_path, change):
    from leapflow.hardware.snapshot_evidence import native_postconditions
    from leapflow.layout import workspace_id_for_path
    from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context

    started = time.monotonic()
    active = invocation(started_at=time.time() - 1, scope=RecordScope("p", workspace_id_for_path(tmp_path), "s"))
    context = ToolExecutionContext.from_strings(workspace_root=str(tmp_path), session_id="s", task_id="turn-1",
        skill_invocation=active)
    check = {"condition": active.postconditions[0], "subject": "declared-device", "status": "satisfied",
        "evidence_refs": ["native:measured-digest"], "observed_at": time.time(), "valid_for_s": 60,
        "validity_timebase": "node_remaining_duration"}
    wire = {"effect": "read", "status": "succeeded", "side_effect_state": "none",
            "evidence": {"measured_conditions": [check]}}
    valid_token = set_tool_context(context)
    try:
        assert native_postconditions(wire, workcell="node/cell", started_at=started)
    finally:
        reset_tool_context(valid_token)
    if change == "foreign_session":
        context = replace(context, session_id="other")
    elif change == "foreign_task":
        context = replace(context, task_id="other")
    elif change == "foreign_workspace":
        context = replace(context, workspace_root=tmp_path / "other")
    elif change == "missing_context":
        context = None
    elif change == "mutation":
        wire["effect"] = "actuate"
    elif change == "effects":
        wire["side_effect_state"] = "partial"
    elif change == "cancelled":
        wire["status"] = "halted"
    elif change == "expired":
        check["valid_for_s"] = 0
    elif change == "future":
        check["observed_at"] = time.time() + 100
    elif change == "historical":
        check["evidence_refs"] = list(active.evidence_refs)
    elif change == "unbound":
        check["condition"] = "Another meaning"
    elif change == "duplicate":
        wire["evidence"]["measured_conditions"].append(check.copy())
    elif change == "bad_clock":
        check["validity_timebase"] = "remote_monotonic"
    elif change == "missing_subject":
        check["subject"] = ""
    token = set_tool_context(context)
    try:
        assert native_postconditions(wire, workcell="node/cell", started_at=started) == ()
    finally:
        reset_tool_context(token)


def test_incomplete_conditions_and_mutation_after_check_do_not_verify():
    active = invocation(postconditions=("Desired relation holds", "Second condition"))
    partial = assemble_skill_outcome(active, (record(active, (observation(active),)),), "completed", now=104)
    assert partial.task_status == "unknown"
    mutation = record(execution_id="mutation", policy="mutating_once", completed_at=104,
        result={"ok": True, "side_effect_state": "committed"})
    old = assemble_skill_outcome(invocation(), (record(observations=(observation(),)), mutation), "completed", now=105)
    assert old.task_status == "unknown" and old.side_effect_state == "committed"


@pytest.mark.parametrize("basis", ["model_assessed", "user_observed", "native_measured"])
def test_prior_capture_is_consumed_only_when_basis_and_later_effects_allow_it(basis):
    captured = observation(basis=basis, observed_at=101.5)
    evaluation = record(created_at=102, completed_at=103, observations=(captured,))
    outcome = assemble_skill_outcome(invocation(), (evaluation,), "completed", now=104)
    assert outcome.task_status == ("unknown" if basis == "native_measured" else "satisfied")
    assert outcome.verified_success == (basis == "user_observed")
    mutation = record(execution_id="effect", policy="mutating_once", created_at=101, completed_at=102,
        result={"ok": True, "side_effect_state": "committed"})
    after_effect = assemble_skill_outcome(invocation(), (mutation, evaluation), "completed", now=104)
    assert after_effect.task_status == "unknown" and not after_effect.verified_success


def test_conflicting_subjects_are_not_resolved_by_latest_sentence():
    first = record(observations=(observation(),))
    second = record(execution_id="exec-2", observations=(observation(subject="object-2/target-1"),))
    outcome = assemble_skill_outcome(invocation(), (first, second), "completed", now=104)
    assert outcome.task_status == "unknown"
    assert "Conflicting" in outcome.postconditions[0].reason


def test_related_child_records_aggregate_only_explicit_invocation():
    child = record(session_id="sub-session", turn_id="child-turn", observations=(observation(),))
    foreign = record(invocation(invocation_id="other"), observations=())
    result = assemble_skill_outcome(invocation(), (child, foreign), "completed", now=104)
    assert result.verified_success and result.evidence_refs == (child.execution_id,)


@pytest.mark.asyncio
async def test_ledger_preserves_repeated_typed_checks_and_durable_attribution(tmp_path):
    store = DuckDBConversationStore(tmp_path / "conversation.duckdb")
    ledger = ToolExecutionLedger(store=store)
    try:
        active = invocation()
        for number in range(2):
            pending, duplicate = ledger.reserve(session_id="s", turn_id="turn-1", command_id="cmd",
                tool_call_id=str(number), tool_name="observe", arguments={}, policy="read_only", skill_invocation=active)
            assert duplicate is None
            completed = ledger.complete(pending, {"ok": True, "skill_postconditions": [observation()]})
            assert isinstance(completed.result["skill_postconditions"][0], dict)
            assert completed.postcondition_evidence == (observation(),)
        snapshot = ledger.snapshot(turn_id="turn-1")
        assert len(snapshot) == 2
        assert len({item.execution_id for item in snapshot}) == 2
        restored = store.get_tool_execution_by_key("s", completed.idempotency_key)
        assert restored.skill_invocation == active
        assert restored.postcondition_evidence == completed.postcondition_evidence
        pending, _ = ledger.reserve(session_id="s", turn_id="turn-1", command_id="cmd",
            tool_call_id="echo", tool_name="echo", arguments={}, policy="read_only", skill_invocation=active)
        echo = ledger.complete(pending, {"ok": True, "skill_postconditions": [asdict(observation())]})
        assert echo.postcondition_evidence == ()
    finally:
        store.close()


def test_maturity_is_durable_per_digest_not_revision_or_structural_success(tmp_path):
    path = tmp_path / "skills.duckdb"
    library = SkillLibraryStore(path)
    try:
        for number in range(5):
            active = invocation(invocation_id=f"inv-{number}")
            outcome = assemble_skill_outcome(active, (record(active, (observation(active),)),), "completed", now=104 + number)
            library.save_runtime_outcome(outcome)
            library.save_runtime_outcome(outcome)
        assert len(library.load_executions("skill-1")) == 5
        state = library.document_maturity("skill-1", "digest-7", policy=PluginTrustLedger(candidate_at=2))
        assert state["verified_successes"] == 5
        assert state["tier"] != "DRAFT" and not state["approval_exemption"]
        assert library.document_maturity("skill-1", "new-digest")["tier"] == "DRAFT"
        structural = SkillExecution("structural", "skill-1", verdict="unchanged")
        library.save_execution(structural)
        structural.verdict = "regressed"
        library.save_execution(structural)
        assert library.load_executions("skill-1")[0].verdict == "regressed"
    finally:
        library.close()
    library = SkillLibraryStore(path)
    try:
        assert library.document_maturity("skill-1", "digest-7")["verified_successes"] == 5
        unknown = assemble_skill_outcome(invocation(invocation_id="unknown"), (), "cancelled", now=109)
        library.save_runtime_outcome(unknown)
        assert library.document_maturity("skill-1", "digest-7")["success_streak"] == 0
        assert library.compute_skill_health("skill-1")["success_rate"] == pytest.approx(5 / 6)
    finally:
        library.close()


def test_terminal_episode_is_immutable_and_readable_outside_hydration_window(tmp_path):
    from leapflow.storage.evolution_store import DuckDBEvolutionStore

    path = tmp_path / "evolution.duckdb"
    store = DuckDBEvolutionStore(path)
    original = dict(episode_id="turn:original", skill_name="inspect", actions=[{"tool": "observe"}],
        outcome="cancelled", reward=0.0, context={"session_id": "s", "terminal_status": "cancelled"}, timestamp=0.0)
    try:
        assert store.save_episode(**original) is True
        assert store.save_episode(**{**original, "outcome": "executed", "reward": 1.0,
            "skill_name": "another", "actions": [], "context": {}, "timestamp": 999.0}) is False
        assert store.get_episode(original["episode_id"]) == original
        assert store.get_episode("missing' OR TRUE --") is None
        assert store.save_episode(**{**original, "episode_id": "newer", "timestamp": 1.0}) is True
        assert [row["episode_id"] for row in store.load_recent_episodes(limit=1)] == ["newer"]
    finally:
        store.close()
    store = DuckDBEvolutionStore(path)
    try:
        assert store.get_episode(original["episode_id"]) == original
        assert store.episode_count() == 2
    finally:
        store.close()


@pytest.mark.parametrize("shared", [True, False])
def test_concurrent_episode_append_keeps_one_original_terminal_record(tmp_path, shared):
    import duckdb
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from leapflow.storage.evolution_store import DuckDBEvolutionStore

    path = tmp_path / "evolution.duckdb"
    store = DuckDBEvolutionStore(path)
    stores = [store] if shared else [store, DuckDBEvolutionStore(path)]
    writers = [store, store] if shared else stores
    statuses = ("cancelled", "refused")
    expected = {}
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for number in range(12):
                episode_id = f"same-turn-{number}"
                barrier = Barrier(2)

                def append(writer, status):
                    barrier.wait(timeout=5)
                    return writer.save_episode(episode_id, "inspect", [], status, 0.0,
                        context={"terminal_status": status}, timestamp=100.0)

                futures = [pool.submit(append, writer, status) for writer, status in zip(writers, statuses)]
                inserted = [future.result(timeout=10) for future in futures]
                assert sorted(inserted) == [False, True]
                row = store.get_episode(episode_id)
                assert row["outcome"] == statuses[inserted.index(True)]
                assert row["context"]["terminal_status"] == row["outcome"]
                assert row["reward"] == 0.0 and row["timestamp"] == 100.0
                expected[episode_id] = row
        assert store.episode_count() == len(expected)
        with pytest.raises(duckdb.ConstraintException):
            store.save_episode("invalid-new", None, [], "failed", 0.0)
        assert store.get_episode("invalid-new") is None
    finally:
        for writer in stores:
            writer.close()
    store = DuckDBEvolutionStore(path)
    try:
        assert store.episode_count() == len(expected)
        assert {episode_id: store.get_episode(episode_id) for episode_id in expected} == expected
    finally:
        store.close()


@pytest.mark.parametrize("exception_name", ["ConstraintException", "TransactionException"])
@pytest.mark.parametrize("message", [
    'PRIMARY KEY or UNIQUE constraint violation: duplicate key "same-turn"',
    "NOT NULL constraint failed: skill_episodes.skill_name",
    "TransactionContext Error: storage failure",
])
@pytest.mark.parametrize("present", [False, True])
def test_episode_append_only_suppresses_proven_durable_duplicates(tmp_path, monkeypatch, exception_name, message, present):
    import duckdb
    from leapflow.storage.evolution_store import DuckDBEvolutionStore

    store = DuckDBEvolutionStore(tmp_path / "evolution.duckdb")
    try:
        if present:
            assert store.save_episode("same-turn", "inspect", [], "cancelled", 0.0)
        original = store.get_episode("same-turn")
        error = getattr(duckdb, exception_name)(message)

        def reject(sql, params=None):
            raise error

        monkeypatch.setattr(store, "_execute_write", reject)
        if present and "duplicate key" in message.lower():
            assert store.save_episode("same-turn", "inspect", [], "executed", 1.0) is False
        else:
            with pytest.raises(type(error)) as raised:
                store.save_episode("same-turn", "inspect", [], "executed", 1.0)
            assert raised.value is error
        assert store.get_episode("same-turn") == original
        assert store.episode_count() == int(present)
    finally:
        store.close()


def test_concurrent_terminal_projection_is_append_once_across_restart(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    path = tmp_path / "terminal.duckdb"
    store = SkillLibraryStore(path)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for number in range(12):
                active = invocation(invocation_id=f"concurrent-{number}",
                    parameters_json='{"instructions":"Inspect café readiness before proceeding"}')
                barrier = Barrier(4)

                def append(status):
                    barrier.wait(timeout=5)
                    outcome = assemble_skill_outcome(active, (), status, now=104)
                    store.save_runtime_outcome(outcome)

                futures = [pool.submit(append, status) for status in ("completed", "refused", "cancelled", "failed")]
                for future in futures:
                    future.result(timeout=10)
        rows = store.load_executions("skill-1", limit=100)
        assert len(rows) == 12 and len({row.execution_id for row in rows}) == 12
        expected = {row.execution_id: row.runtime_outcome for row in rows}
        assert all(not row.runtime_outcome.verified_success for row in rows)
        assert all(row.runtime_outcome.invocation.parameters_json == active.parameters_json for row in rows)
    finally:
        store.close()
    store = SkillLibraryStore(path)
    try:
        assert {row.execution_id: row.runtime_outcome for row in store.load_executions("skill-1", limit=100)} == expected
    finally:
        store.close()


def test_terminal_projection_converges_when_competing_writer_has_not_committed(tmp_path):
    import duckdb
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    path = tmp_path / "terminal.duckdb"
    writer, replay = SkillLibraryStore(path), SkillLibraryStore(path)
    outcome = assemble_skill_outcome(invocation(), (), "cancelled", now=104)
    entered = Event()

    def reconcile():
        entered.set()
        replay.save_runtime_outcome(SkillOutcomeEvidence.from_mapping(outcome.to_dict()))

    try:
        writer._con.execute("BEGIN TRANSACTION")
        writer.save_runtime_outcome(outcome)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(reconcile)
            assert entered.wait(timeout=2)
            # The committed winner is not yet visible to the replay cursor.
            time.sleep(0.05)
            try:
                writer._con.execute("COMMIT")
            except duckdb.TransactionException as exc:
                # Either writer can win the commit race; only the autocommit
                # projection must converge without losing terminal evidence.
                assert f'duplicate key "invocation:{outcome.invocation.invocation_id}"' in str(exc)
            future.result(timeout=5)
        assert replay.load_runtime_outcome(outcome.invocation.invocation_id, scope=outcome.invocation.scope) == outcome
        assert len(replay.load_executions(outcome.invocation.skill_id)) == 1
    finally:
        writer.close()
        replay.close()


@pytest.mark.parametrize("change", [
    {"scope": RecordScope("p", "foreign", "another-session")},
    {"document_digest": "foreign-digest"}, {"revision": 8},
    {"parameters_json": '{"target":"another"}'}, {"task_id": "another-task"},
])
def test_terminal_projection_cannot_adopt_another_callers_invocation_id(tmp_path, change):
    store = SkillLibraryStore(tmp_path / "terminal.duckdb")
    first = assemble_skill_outcome(invocation(), (), "cancelled", now=104)
    foreign = assemble_skill_outcome(invocation(**change), (), "failed", now=104)
    try:
        store.save_runtime_outcome(first)
        with pytest.raises(ValueError, match="invocation"):
            store.save_runtime_outcome(foreign)
        assert store.load_runtime_outcome(first.invocation.invocation_id, scope=first.invocation.scope) == first
    finally:
        store.close()


def test_terminal_constraint_failure_without_durable_duplicate_is_not_swallowed(tmp_path):
    import duckdb

    store = SkillLibraryStore(tmp_path / "terminal.duckdb")
    try:
        # An additional real constraint fails without replacing any store logic.
        store._con.execute("CREATE UNIQUE INDEX test_unique_skill ON leap_skill_execution(skill_id)")
        first = assemble_skill_outcome(invocation(), (), "failed", now=104)
        store.save_runtime_outcome(first)
        second = assemble_skill_outcome(invocation(invocation_id="another"), (), "failed", now=104)
        with pytest.raises(duckdb.ConstraintException):
            store.save_runtime_outcome(second)
        rows = store.load_executions(first.invocation.skill_id)
        assert len(rows) == 1 and rows[0].runtime_outcome == first
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [
    {"request_id": ["unhashable"]}, {"invocation_id": {}}, {"condition": True},
    {"scope": None}, {"scope": {"profile_id": 7, "workspace_id": "w", "session_id": "s"}},
    {"status": ["satisfied"]}, {"subject": {}}, {"subject": "x" * 4097},
    {"request_id": "x" * 4097}, {"observed_at": 102}, {"evidence_refs": ["invented"]},
])
async def test_malformed_human_responses_fail_closed_without_resolving_pending_request(change):
    import asyncio
    from leapflow.daemon.approval_route import approval_route
    from leapflow.daemon.user_observation import DaemonUserOutcomeObserver, outcome_response_enabled
    from leapflow.domain.skill_types import UserObservationRequest, UserObservationResponse

    active = invocation()
    question = UserObservationRequest("question", active, active.postconditions[0], "subject")
    valid = UserObservationResponse("question", active.invocation_id, active.scope,
        question.condition, question.subject, "unknown").to_dict()
    observer = DaemonUserOutcomeObserver()
    queue = asyncio.Queue()
    route = approval_route.set((queue, "owner"))
    capability = outcome_response_enabled.set(True)
    task = asyncio.create_task(observer.observe_outcome(question))
    try:
        await asyncio.wait_for(queue.get(), 1)
        assert not (await observer.resolve("owner", {**valid, **change}))["ok"]
        assert not task.done()
        assert (await observer.resolve("owner", valid))["ok"]
        assert (await asyncio.wait_for(task, 1)).status == "unknown"
        assert not observer._pending
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        outcome_response_enabled.reset(capability)
        approval_route.reset(route)


def test_outcome_constructor_cannot_promote_incomplete_or_foreign_envelope():
    active = invocation(postconditions=("Desired relation holds", "Other condition"))
    partial = SkillOutcomeEvidence(active, "completed", (observation(active),), completed_at=104)
    assert not partial.verified_success
    with pytest.raises(ValueError, match="belong"):
        SkillOutcomeEvidence(active, "completed", (observation(scope=RecordScope("x", "y", "z")),), completed_at=104)
    for status in ("failed", "cancelled", "refused"):
        outcome = assemble_skill_outcome(invocation(), (record(observations=(observation(),)),), status, now=104)
        assert not outcome.verified_success
        assert "model-assessed" not in outcome_notice(outcome)


@pytest.mark.asyncio
async def test_effectiveness_replays_verified_outcomes_without_duplicate_or_restart_reward(tmp_path):
    from leapflow.learning.effectiveness import LearningEffectivenessTracker, RuntimeOutcomeSource

    path = tmp_path / "metrics.duckdb"
    store = SkillLibraryStore(path)
    tracker = LearningEffectivenessTracker(emit_interval_s=0)
    tracker.record_pattern_discovered()
    # The legacy tool-status counter remains separate from durable task success.
    tracker.record_execution(success=True)
    try:
        assert isinstance(store, RuntimeOutcomeSource)
        cases = [
            ("native", "completed", "native_measured", "satisfied", "none"),
            ("human", "completed", "user_observed", "satisfied", "none"),
            ("model", "completed", "model_assessed", "satisfied", "none"),
            ("unknown", "completed", None, "unknown", "none"),
            ("negative", "failed", "native_measured", "violated", "none"),
            ("refused", "refused", None, "unknown", "none"),
            ("cancelled", "cancelled", None, "unknown", "none"),
            ("partial", "completed", "native_measured", "satisfied", "partial"),
        ]
        for name, terminal, basis, status, effects in cases:
            active = invocation(invocation_id=name, document_digest="digest-8" if name == "partial" else "digest-7")
            checks = (observation(active, basis=basis, status=status),) if basis else ()
            outcome = assemble_skill_outcome(active, (record(active, checks),), terminal, now=104)
            outcome = replace(outcome, side_effect_state=effects)
            store.save_runtime_outcome(outcome)
            store.save_runtime_outcome(outcome)
            # A late delivery cannot replace the durable terminal winner.
            store.save_runtime_outcome(replace(outcome, terminal_status="completed"))
        store.save_execution(SkillExecution("structural", "skill-1", verdict="regressed", created_at=104))
        first = await tracker.project_runtime_outcomes(store, profile_id="p", now=105)
        assert first.executions_total == 8 and first.verified_successes == 2
        assert first.verified_outcomes == 3 and first.assessed_outcomes == 5
        assert (first.completed, first.failed, first.refused, first.cancelled) == (5, 1, 1, 1)
        assert (first.satisfied, first.violated, first.unknown) == (4, 1, 3)
        assert first.document_revisions_observed == 2 and not first.truncated and not first.invalid_rows
        assert await tracker.project_runtime_outcomes(store, profile_id="p", now=105) == first
        emitted = tracker.maybe_emit()
        assert emitted["patterns_discovered"] == emitted["executions_total"] == 1
        assert emitted["runtime_outcomes"]["verification_coverage"] == 3 / 8
        assert emitted["runtime_outcomes"]["success_rate"] == 2 / 8
        assert "object-1" not in str(emitted) and "historical-1" not in str(emitted)
    finally:
        store.close()
    store = SkillLibraryStore(path)
    try:
        restarted = LearningEffectivenessTracker()
        assert await restarted.project_runtime_outcomes(store, profile_id="p", now=105) == first
        assert restarted.current_metrics.executions_total == 0
        assert store.document_maturity("skill-1", "digest-7")["verified_successes"] == 2
    finally:
        store.close()


@pytest.mark.asyncio
async def test_effectiveness_filters_scope_before_limit_and_reports_bounded_window(tmp_path):
    from leapflow.learning.effectiveness import LearningEffectivenessTracker

    store = SkillLibraryStore(tmp_path / "metrics.duckdb")
    tracker = LearningEffectivenessTracker(window_duration_s=50)
    try:
        for name, scope, completed in [
            ("own-1", RecordScope("p", "w", "s"), 104),
            ("own-2", RecordScope("p", "w", "s"), 105),
            ("other-profile", RecordScope("foreign", "w", "s"), 106),
            ("other-workspace", RecordScope("p", "foreign", "s"), 106),
            ("other-session", RecordScope("p", "w", "foreign"), 106),
            ("ownerless", RecordScope("p", "", "s"), 106),
        ]:
            store.save_runtime_outcome(assemble_skill_outcome(invocation(invocation_id=name, scope=scope),
                (), "cancelled", now=completed))
        aggregate = await tracker.project_runtime_outcomes(store, profile_id="p", now=110)
        scoped = await tracker.project_runtime_outcomes(store, profile_id="p", scope=invocation().scope, now=110, limit=1)
        assert scoped.executions_total == 1 and scoped.cancelled == 1 and scoped.truncated
        assert aggregate.executions_total == 4 and tracker.summary()["runtime_outcomes"] == aggregate.summary()
        rows = store.load_runtime_outcome_rows(profile_id="p", scope=invocation().scope, since=60, until=110, limit=1)
        assert len(rows) == 2 and all(row[0].startswith("invocation:own-") for row in rows)
        assert scoped.window_start_ts == 60 and scoped.window_end_ts == 110
        assert (await tracker.project_runtime_outcomes(store, profile_id="p", now=200)).executions_total == 0
        for scope in (RecordScope("p", "", "s"), RecordScope("p", "w", ""), RecordScope("foreign", "w", "s")):
            with pytest.raises(ValueError, match="scope"):
                await tracker.project_runtime_outcomes(store, profile_id="p", scope=scope, now=110)
        for limit in (0, -1, True, 10001):
            with pytest.raises(ValueError, match="bounds"):
                await tracker.project_runtime_outcomes(store, profile_id="p", now=110, limit=limit)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_effectiveness_recomputes_derived_flags_and_rejects_invalid_terminal_rows(tmp_path):
    import json
    import duckdb
    from leapflow.learning.effectiveness import LearningEffectivenessTracker

    store = SkillLibraryStore(tmp_path / "metrics.duckdb")
    tracker = LearningEffectivenessTracker()
    try:
        original = assemble_skill_outcome(invocation(), (), "completed", now=104).to_dict()
        for name, mutation in [
            ("forged", {"task_status": "satisfied", "verified_success": True}),
            ("bad-status", {"terminal_status": "invented"}),
            ("bad-clock", {"completed_at": 103}),
        ]:
            raw = {**original, "invocation": {**original["invocation"], "invocation_id": name},
                   "postconditions": [], **mutation}
            store.save_execution(SkillExecution(f"invocation:{name}", "skill-1", created_at=104))
            store._con.execute("UPDATE leap_skill_execution SET runtime_outcome = ? WHERE id = ?",
                [json.dumps(raw), f"invocation:{name}"])
        # Missing/corrupt ownership cannot enter even an explicitly aggregate read.
        for name, raw in (("legacy", "{}"), ("corrupt", "not-json")):
            store.save_execution(SkillExecution(f"invocation:{name}", "skill-1", created_at=104))
            store._con.execute("UPDATE leap_skill_execution SET runtime_outcome = ? WHERE id = ?",
                [raw, f"invocation:{name}"])
        result = await tracker.project_runtime_outcomes(store, profile_id="p", now=105)
        assert result.executions_total == result.unknown == 1 and result.invalid_rows == 2
        assert result.verified_successes == result.verified_outcomes == result.assessed_outcomes == 0
        store._con.execute("DROP TABLE leap_skill_execution")
        with pytest.raises(duckdb.CatalogException, match="leap_skill_execution"):
            await tracker.project_runtime_outcomes(store, profile_id="p", now=106)
        assert tracker.summary()["runtime_outcomes"] == {**result.summary(), "available": False, "stale": True}
        store._init_schema()
        refreshed = await tracker.project_runtime_outcomes(store, profile_id="p", now=107)
        assert tracker.summary()["runtime_outcomes"] == refreshed.summary()
    finally:
        store.close()


@pytest.mark.asyncio
async def test_skill_health_and_effectiveness_share_authoritative_coverage_after_restart(tmp_path):
    from leapflow.learning.effectiveness import LearningEffectivenessTracker

    active = invocation()
    negative = SkillOutcomeEvidence(active, "failed", (observation(status="violated"),), completed_at=104)
    positive = replace(negative, terminal_status="completed", postconditions=(observation(),))
    human = replace(negative, postconditions=(observation(status="violated", basis="user_observed"),))
    outcomes = [positive, negative, human]
    for change in (
        {"basis": "model_assessed"}, {"basis": "unverified"}, {"status": "unknown"},
        {"evidence_refs": ("historical-1",)}, {"evidence_refs": ()}, {"subject": ""},
        {"expires_at": 104}, {"observed_at": 99}, {"observed_at": 105},
    ):
        outcomes.append(replace(negative, postconditions=(replace(negative.postconditions[0], **change),)))
    outcomes.extend([
        replace(negative, invocation=invocation(postconditions=(active.postconditions[0], "Other condition"))),
        replace(negative, side_effect_state="partial"),
        replace(negative, side_effect_state="unknown"),
        replace(negative, postconditions=()),
    ])
    assert [item.postconditions_verified for item in outcomes] == [True] * 3 + [False] * 13
    path = tmp_path / "health.duckdb"
    for restarted in (False, True):
        store = SkillLibraryStore(path)
        try:
            if not restarted:
                for number, outcome in enumerate(outcomes):
                    bound = replace(outcome.invocation, invocation_id=f"health-{number}")
                    outcome = replace(outcome, invocation=bound, postconditions=tuple(
                        replace(check, invocation_id=bound.invocation_id) for check in outcome.postconditions))
                    store.save_runtime_outcome(outcome)
                # Structural agreement/regression never supplies task verification.
                store.save_execution(SkillExecution("structural-good", "skill-1", verdict="unchanged", created_at=104))
                store.save_execution(SkillExecution("structural-bad", "skill-1", verdict="regressed", created_at=104))
            health = store.compute_skill_health("skill-1")
            metrics = await LearningEffectivenessTracker().project_runtime_outcomes(store, profile_id="p", now=105)
            assert health["total_executions"] == len(outcomes) + 2
            assert metrics.executions_total == len(outcomes)
            assert health["verified_successes"] == metrics.verified_successes == 1
            assert metrics.verified_outcomes == 3
            assert health["verification_coverage"] == metrics.summary()["verification_coverage"] == 3 / len(outcomes)
            assert health["success_rate"] == metrics.summary()["success_rate"] == 1 / len(outcomes)
            assert health["assessment_coverage"] == metrics.summary()["assessment_coverage"]
            assert health["recent_regression_count"] == 1
            assert health["structural_agreement_rate"] == 0.5
        finally:
            store.close()


@pytest.mark.parametrize("change", [
    {"basis": "model_assessed"}, {"status": "unknown"}, {"evidence_refs": ("historical-1",)},
    {"subject": ""}, {"expires_at": 104}, {"observed_at": 99},
])
def test_negative_verification_coverage_requires_the_same_evidence_as_success(change):
    active = invocation()
    negative = SkillOutcomeEvidence(active, "failed", (observation(status="violated"),), completed_at=104)
    assert negative.postconditions_verified and not negative.verified_success
    check = replace(negative.postconditions[0], **change)
    assert not replace(negative, postconditions=(check,)).postconditions_verified
    partial = replace(negative, invocation=invocation(postconditions=(active.postconditions[0], "Other condition")))
    assert not partial.postconditions_verified


@pytest.mark.asyncio
@pytest.mark.parametrize("daemon_mode", [False, True])
async def test_real_context_hydrates_terminal_effectiveness_after_restart(tmp_path, monkeypatch, daemon_mode):
    import httpx
    import leapflow.plugins as plugins
    from conftest import make_settings
    from leapflow.cli.context import Context
    from leapflow.engine.agent_loop import TurnOutcome
    from leapflow.layout import workspace_id_for_path
    from leapflow.tools import shell_tools

    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LEAPFLOW_PROFILE", "default")
    monkeypatch.setenv("LEAPFLOW_WORKSPACE_ROOT", str(tmp_path))
    base = make_settings(str(tmp_path / "data"))
    settings = replace(base, workspace_root=tmp_path, skills_dir=base.profile_layout.skills_dir,
        audit_log_path=base.profile_layout.audit_log_path, hardware_enabled=False,
        observer_auto_start=False, tools_ripgrep_autoinstall=False, copilot_enabled=False,
        llm_api_key="", approval_advisory_risk_enabled=False)
    monkeypatch.setattr("leapflow.config._settings_instance", settings)
    attempted_network = []

    async def refuse_network(request):
        attempted_network.append(str(request.url))
        raise AssertionError("Restart metrics must not request inference or external I/O")

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **kwargs: httpx.MockTransport(refuse_network))
    prior_gate = shell_tools._approval_gate
    try:
        for restart in (False, True):
            monkeypatch.setattr(plugins, "_registry", None)
            monkeypatch.setattr(plugins, "_scoped_registry", None)
            context = Context(settings, mock_host=True)
            try:
                await context.initialize_critical(daemon_mode=daemon_mode)
                await context._ensure_deferred()
                metrics = context._effectiveness_tracker.summary()["runtime_outcomes"]
                assert metrics["available"] and metrics["executions_total"] == int(restart)
                assert metrics["verified_successes"] == 0
                if restart:
                    assert metrics["cancelled"] == metrics["unknown"] == 1
                else:
                    clock = time.time()
                    scope = RecordScope(settings.profile_layout.profile_id, workspace_id_for_path(tmp_path), "restart-session")
                    active = invocation(scope=scope, started_at=clock - 1)
                    evidence = assemble_skill_outcome(active, (), "cancelled", now=clock)
                    outcome = TurnOutcome(scope, str(tmp_path), active.task_id, "cmd", "Inspect readiness",
                        "Cancelled", "cancelled", skill_invocation=active, skill_outcome=evidence)
                    await context.engine._learning_bridge.persist_skill_outcome(outcome)
            finally:
                await context.cleanup()
    finally:
        shell_tools.set_approval_gate(prior_gate)
    assert not attempted_network


def test_an_unnamed_stage_binds_to_the_open_stage_and_the_run_is_attributed_to_it():
    from tests.test_task_contract import example_task
    from leapflow.engine.session.task_progress import guard_effect, open_stage

    task = example_task()
    active = invocation(skill_id=task.skill_id, revision=task.revision,
        task_contract_json=task.canonical_bytes().decode(), task_digest=task.content_digest())
    plan = {"digest": "planned", "skill_id": "capability"}
    # The first physical leaf is the task's own state; a caller that names none is bound to it.
    bound = guard_effect(active, (), "", plan, now=103)
    assert bound == {"ok": True, "review": [], "task_subtask_id": "pick"}
    unknown = guard_effect(active, (), "nowhere", plan, now=103)
    assert unknown["failure_code"] == "task_not_ready"
    assert "Select an eligible physical leaf using task_subtask_id: pick, display, return" in unknown["error"]
    # A committed effect advances the open stage; a passive or failed record does not.
    effect = record(active, execution_id="pick-effect", task_subtask_id="pick", policy="mutating_once",
                    created_at=101, completed_at=102, result={"ok": True, "side_effect_state": "committed"})
    passive = record(active, execution_id="survey", task_subtask_id="pick")
    assert open_stage(task, (passive,)) == "pick"
    assert open_stage(task, (passive, effect)) == "display"
    assert guard_effect(active, (effect,), "", plan, now=104)["task_subtask_id"] == "display"
    # The bound id travels with the result so the ledger attributes the run without a model spelling it.
    completed = record(active, task_subtask_id="").mark_completed({"ok": True, "side_effect_state": "committed", "task_subtask_id": "pick"})
    assert completed.task_subtask_id == "pick"
    assert record(active, task_subtask_id="").mark_completed({"ok": True, "task_subtask_id": "nowhere"}).task_subtask_id == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("selected", ["", "pick"])
@pytest.mark.parametrize("retryable", [True, False])
async def test_failed_guard_attribution_survives_real_ledger_completion(selected, retryable):
    from tests.test_task_contract import example_task
    from leapflow.domain.task import TaskInput
    from leapflow.engine.session.task_progress import guard_effect
    task = example_task()
    task = replace(task, inputs=task.inputs + (TaskInput("required-target", "requirement", "Declared target"),))
    active = invocation(skill_id=task.skill_id, revision=task.revision,
        postconditions=(task.conditions[-1].text,), task_contract_json=task.canonical_bytes().decode(),
        task_digest=task.content_digest())
    ledger = ToolExecutionLedger()
    running, _ = ledger.reserve(session_id=active.scope.session_id, turn_id=active.task_id,
        command_id="cmd", tool_call_id="effect", tool_name="capability", arguments={"task_subtask_id": selected},
        policy="mutating_once", skill_invocation=active)
    refusal = guard_effect(active, (), selected, {"digest": "planned", "skill_id": "capability"}, now=103)
    assert refusal["ok"] is False
    completed = ledger.complete(running, {**refusal, "retryable": retryable})
    assert completed.task_subtask_id == "pick"
    outcome = assemble_skill_outcome(active, ledger.snapshot(turn_id=active.task_id), "completed", now=time.time())
    assert outcome.task_blocker is not None and not outcome.verified_success
    assert outcome.observation_ineligible_conditions == active.postconditions
    assert record(active, task_subtask_id="").mark_failed({"task_subtask_id": "foreign"}, retryable=False).task_subtask_id == ""
    assert record(active, task_subtask_id="pick").mark_failed({"task_subtask_id": "display"}, retryable=False).task_subtask_id == "pick"


@pytest.mark.parametrize("change", [{}, {"side_effect_state": "invalid"}, {"side_effect_uncertain": True, "side_effect_state": "none"}])
def test_task_guard_does_not_advance_with_missing_or_invalid_effect_state(change):
    from tests.test_task_contract import example_task
    from leapflow.engine.session.task_progress import guard_effect
    task = example_task()
    active = invocation(skill_id=task.skill_id, revision=task.revision,
        task_contract_json=task.canonical_bytes().decode(), task_digest=task.content_digest())
    uncertain = record(active, task_subtask_id="pick", policy="mutating_once", result={"ok": True, **change})
    guarded = guard_effect(active, (uncertain,), "display", {"digest": "planned", "skill_id": "capability"}, now=104)
    assert guarded["ok"] is False and "uncertain effects" in guarded["error"]


@pytest.mark.parametrize("change", [{}, {"status": "unknown"}, {"status": "violated"}, {"expires_at": 104},
    {"observed_at": 101}, {"basis": "model_assessed"}, {"evidence_refs": ("historical-1",)}])
def test_progress_retains_mandatory_terminal_work_without_stage_checkpoints(change):
    from tests.test_task_contract import example_task
    from leapflow.engine.session.task_progress import project_progress
    task = example_task()
    task = replace(task, subtasks=tuple(replace(node, checkpoint_ids=()) for node in task.subtasks))
    active = invocation(skill_id=task.skill_id, revision=task.revision,
        postconditions=(task.conditions[-1].text,), task_contract_json=task.canonical_bytes().decode(),
        task_digest=task.content_digest())
    effects = tuple(record(active, execution_id=node.subtask_id, task_subtask_id=node.subtask_id,
        policy="mutating_once", created_at=100.5, completed_at=102,
        result={"ok": True, "side_effect_state": "committed"}) for node in task.subtasks)
    check = replace(observation(active, subject=task.task_id, observed_at=103, expires_at=110), **change)
    observed = record(active, (check,), created_at=102.5, completed_at=103.5)
    missing = project_progress(active, effects, now=104)
    assert missing.unresolved_conditions == ("terminal",) and missing.unresolved_work == 1
    progress = project_progress(active, (*effects, observed), now=104)
    assert progress.unresolved_conditions == (("terminal",) if change else ())
    assert progress.verified_stages == ()
    # Optional terminal conditions never suppress ordinary convergence.
    optional = replace(task, conditions=tuple(replace(item, mandatory=False) for item in task.conditions))
    optional_active = replace(active, task_contract_json=optional.canonical_bytes().decode(), task_digest=optional.content_digest())
    assert project_progress(optional_active, tuple(replace(row, skill_invocation=optional_active) for row in effects), now=104).unresolved_work == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["procedure", "observation", "mixed"])
async def test_pre_effect_blocker_preserves_declared_observation_eligibility(kind):
    from tests.test_task_contract import example_task
    from leapflow.learning.skill_outcome import collect_user_observations
    task = example_task()
    if kind == "observation":
        task = replace(task, subtasks=tuple(replace(node, kind="observation") for node in task.subtasks))
    elif kind == "mixed":
        task = replace(task, subtasks=(*task.subtasks[:-1], replace(task.subtasks[-1], kind="observation")))
    active = invocation(skill_id=task.skill_id, revision=task.revision, postconditions=(task.conditions[-1].text,),
        task_contract_json=task.canonical_bytes().decode(), task_digest=task.content_digest())
    failed = record(active, task_subtask_id="pick", result={"ok": False, "failure_code": "native_refusal", "side_effect_state": "none"})
    # A foreign committed effect cannot make this invocation eligible.
    foreign = record(replace(active, invocation_id="foreign"), policy="mutating_once",
                     result={"ok": True, "side_effect_state": "committed"})
    outcome = assemble_skill_outcome(active, (failed, foreign), "completed", now=104)
    requests = []
    class Human:
        async def observe_outcome(self, request):
            requests.append(request)
            return None
    await collect_user_observations(outcome, Human(), ttl_s=60)
    assert bool(requests) is (kind != "procedure")
    assert (outcome.task_blocker is not None) is (kind != "observation")
    assert outcome.terminal_status == "completed" and outcome.task_status == "unknown"
    assert all(item.status == "unknown" for item in outcome.postconditions)
    assert not outcome.verified_success
    assert SkillOutcomeEvidence.from_mapping(outcome.to_dict()) == outcome
    if kind == "procedure":
        assert "incomplete/blocked" in outcome_notice(outcome)
    # Legacy outcome payloads keep their observation behavior on resume.
    legacy = {key: value for key, value in outcome.to_dict().items()
              if key not in {"task_blocker", "observation_ineligible_conditions"}}
    assert SkillOutcomeEvidence.from_mapping(legacy).task_blocker is None


@pytest.mark.parametrize("state", ["none", "committed", "partial", "unknown"])
def test_progress_distinguishes_commitment_verification_and_unsettled_effects(state):
    from tests.test_task_contract import example_task
    from leapflow.engine.session.task_progress import project_progress
    task = example_task()
    active = invocation(skill_id=task.skill_id, revision=task.revision,
        task_contract_json=task.canonical_bytes().decode(), task_digest=task.content_digest())
    effect = record(active, task_subtask_id="pick", policy="mutating_once",
                    result={"ok": state == "committed", "side_effect_state": state})
    progress = project_progress(active, (effect,), now=104)
    assert progress.verified_stages == ()
    assert progress.committed_stages == (("pick",) if state == "committed" else ())
    assert progress.unsettled_effects is (state in {"partial", "unknown"})
    assert progress.unresolved_work > 0
    assert project_progress(None, (effect,)).unresolved_work == 0


@pytest.mark.parametrize("change,unsettled", [
    ({"status": "failed_final"}, False),
    ({"result": {"ok": False, "side_effect_state": "committed"}}, False),
    ({"status": "running"}, True),
    ({"result": {"ok": True, "side_effect_state": "committed", "effect_uncertain": True}}, True),
    ({"result": {"ok": True}}, True),
])
def test_unsuccessful_effect_is_neither_unattempted_nor_a_completed_stage(change, unsettled):
    from tests.test_task_contract import example_task
    from leapflow.engine.session.task_progress import open_stage, project_progress
    task = example_task()
    active = invocation(skill_id=task.skill_id, revision=task.revision,
        task_contract_json=task.canonical_bytes().decode(), task_digest=task.content_digest())
    records = tuple(record(active, execution_id=node.subtask_id, task_subtask_id=node.subtask_id,
        policy="mutating_once", result={"ok": True, "side_effect_state": "committed"}) for node in task.subtasks)
    failed = replace(records[0], **change)
    progress = project_progress(active, (failed, *records[1:]), now=104)
    assert "pick" not in progress.committed_stages and "pick" not in progress.unattempted_effects
    assert progress.unsettled_effects is unsettled
    assert progress.failed_effects == (() if unsettled else ("pick",))
    assert progress.unresolved_work > 0 and open_stage(task, (failed,)) == "pick"


@pytest.mark.parametrize("attribution", ["", "foreign", "observation"])
def test_unrelated_failure_cannot_suppress_human_task_observation(attribution):
    from tests.test_task_contract import example_task
    task = example_task()
    task = replace(task, subtasks=(*task.subtasks, replace(task.subtasks[-1],
        subtask_id="observation", kind="observation", checkpoint_ids=(), depends_on=())))
    active = invocation(skill_id=task.skill_id, revision=task.revision,
        postconditions=(task.conditions[-1].text,), task_contract_json=task.canonical_bytes().decode(),
        task_digest=task.content_digest())
    failed = record(active, task_subtask_id=attribution,
        result={"ok": False, "failure_code": "native_refusal", "side_effect_state": "none"})
    outcome = assemble_skill_outcome(active, (failed,), "completed", now=104)
    assert outcome.task_blocker is None and not outcome.observation_ineligible_conditions


def test_outcome_observation_eligibility_follows_transitive_declared_dependencies():
    from tests.test_task_contract import example_task
    task = example_task()
    task = replace(task, subtasks=tuple(replace(node, kind="observation")
        if node.subtask_id != "pick" else node for node in task.subtasks),
        conditions=(*task.conditions[:-1], replace(task.conditions[-1], scope="checkpoint")))
    task = replace(task, subtasks=(*task.subtasks[:-1], replace(task.subtasks[-1],
        checkpoint_ids=(*task.subtasks[-1].checkpoint_ids, "terminal"))))
    active = invocation(skill_id=task.skill_id, revision=task.revision,
        postconditions=(task.conditions[-1].text,), task_contract_json=task.canonical_bytes().decode(),
        task_digest=task.content_digest())
    failed = record(active, task_subtask_id="pick",
        result={"ok": False, "failure_code": "native_refusal", "side_effect_state": "none"})
    outcome = assemble_skill_outcome(active, (failed,), "completed", now=104)
    assert outcome.task_blocker is not None
    assert outcome.observation_ineligible_conditions == active.postconditions
    absent = assemble_skill_outcome(active, (), "completed", now=104)
    assert not absent.observation_ineligible_conditions
