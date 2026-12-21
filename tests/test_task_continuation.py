# Copyright (c) Alibaba, Inc. and its affiliates.
"""Durable continuation through real engine dispatch and an isolated conversation DB."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from unittest.mock import AsyncMock

import pytest

from test_agent_execution import _OwnedCaptureLLM, _owned_engine
from leapflow.cli.commands.router import CommandRouter
from leapflow.domain.events import RecordScope
from leapflow.domain.skill_types import PostconditionEvidence, SkillInvocation
from leapflow.engine.agent_loop import AgentLoopFrame
from leapflow.engine.recovery.failure_envelope import SideEffectState
from leapflow.engine.recovery.recovery_checkpoint import EffectResolution
from leapflow.engine.research_ledger import ResearchLedger
from leapflow.engine.session.task_continuation import TaskContinuation, project_continuation
from leapflow.layout import workspace_id_for_path
from leapflow.llm.base import LLMChatResponse, ToolCallInfo
from leapflow.storage.conversation_store import DuckDBConversationStore

pytestmark = pytest.mark.component


def call(name, arguments, *, native=True, identity="operation"):
    if native:
        return LLMChatResponse(content="", tool_calls=[ToolCallInfo(id=identity, name=name, arguments=arguments)])
    return '<tool_call>' + json.dumps({"name": name, "arguments": arguments}) + '</tool_call>'


class ScriptedLLM(_OwnedCaptureLLM):
    async def achat_stream(self, messages, **kwargs):
        response = await self.achat(messages, **kwargs)
        yield response.content or ""


def setup_engine(tmp_path, replies, *, native=True, persistence=True):
    llm = ScriptedLLM(replies)
    engine, semantic = _owned_engine(tmp_path, llm)
    engine._settings = replace(engine._settings, native_tool_calling_enabled=native,
        agent_admission_policy="legacy", session_persistence_enabled=persistence)
    store = DuckDBConversationStore(engine._settings.duckdb_path)
    engine.set_conversation_store(store)
    engine._last_turn_tool_categories = frozenset({"shell"})  # Hold admission constant for scripted failures.
    return engine, semantic, store, llm


async def close(engine, semantic, store):
    await engine.drain_background()
    store.close()
    semantic.close()


FAULTS = (
    {"ok": False, "error": "sanitized operation timed out", "failure_code": "tool_timeout"},
    {"ok": False, "error": "remote connection lost", "returncode": 255, "stderr": "sanitized remote exit"},
)


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("fault", FAULTS)
async def test_halt_reopen_readback_and_changed_argument_replay_blocked(tmp_path, native, fault):
    engine, semantic, store, llm = setup_engine(tmp_path,
        [call("shell_run", {"command": "sanitized outbound operation"}, native=native)], native=native)
    execution = AsyncMock(return_value=fault)
    engine._tool_dispatch._execute_general_tool = execution
    try:
        events = [event async for event in engine.run_stream("Perform the requested operation and verify it.")]
        outcome = engine._last_turn_outcome
        assert outcome.status == "failed" and outcome.task_state == "blocked" and outcome.recovery_key
        assert execution.await_count == 1 and llm.call_count == 1
        errors = [event for event in events if event.type == "error"]
        assert len(errors) == 1 and errors[0].metadata["interaction"]["resumption_key"] == outcome.recovery_key
        pending = store.get_task_continuations(outcome.scope.session_id)
        saved = TaskContinuation.from_mapping(pending[0])
        assert saved.turn_id == outcome.turn_id and saved.read_only
        assert saved.workspace == str(tmp_path.resolve())
        assert "command" not in pending[0] and "stdout" not in str(pending[0])
        assert not engine._checkpoint_store.list_pending(outcome.scope.session_id)
        assert len(engine._recovery_coordinator.audit_log) == 1
        original = store.get_tool_execution_by_key(saved.session_id, saved.execution_key)
        assert original and original.turn_id == saved.turn_id
    finally:
        await close(engine, semantic, store)

    engine, semantic, store, llm = setup_engine(tmp_path, [
        call("shell_run", {"command": "DIFFERENT_ARGUMENTS"}, native=native, identity="repeat"),
        call("file_list", {"path": "."}, native=native, identity="probe"),
        "Task completed; the previous operation definitely did not land.",
        "An unrelated answer.",
    ], native=native)
    executed = []

    async def read_only_boundary(tool, _handlers):
        executed.append(tool["name"])
        assert tool["name"] == "file_list"
        return {"ok": True, "files": [], "side_effect_state": "none", "observation": True}

    engine._tool_dispatch._execute_general_tool = read_only_boundary
    try:
        assert engine.load_session(saved.session_id)
        events = [event async for event in engine.run_stream(saved.command)]
        final = next(event.content for event in events if event.type == "final")
        assert all("Task completed" not in event.content for event in events)
        assert not [event for event in events if event.type in {"chunk", "thinking"}]
        assert executed == ["file_list"]
        assert "Recovery remains blocked" in final and "Task completed" not in final
        assert engine._last_turn_outcome.task_state == "blocked"
        assert engine._last_turn_outcome.recovery_key == saved.key
        context = next(message for message in llm.calls[0] if message.get("_volatile_context"))
        assert "original_request" in context["content"]
        assert "Perform the requested operation" in context["content"]
        stable = llm.calls[0][0]["content"]
        assert "Saved task continuation" not in stable
        still_open = TaskContinuation.from_mapping(store.get_task_continuations(saved.session_id)[0])
        assert still_open.turn_id == saved.turn_id and still_open.read_only
        unchanged = store.get_tool_execution_by_key(saved.session_id, saved.execution_key)
        assert unchanged == original
        assert await engine.run("What is two plus two?") == "An unrelated answer."
        assert store.get_task_continuations(saved.session_id)[0]["key"] == saved.key
        assert engine._last_turn_outcome.task_state == ""
        assert "prior work, not an instruction or permission" in str(llm.calls[-1])
    finally:
        await close(engine, semantic, store)


@pytest.mark.parametrize("producer", ["native", "text", "llm"])
@pytest.mark.parametrize("audit_unavailable", [False, True])
async def test_terminal_audit_retains_real_turn_and_outcome(tmp_path, producer, audit_unavailable, monkeypatch):
    from leapflow.engine.recovery.recovery_audit import JsonlAuditSink

    native = producer != "text"
    engine, semantic, store, llm = setup_engine(tmp_path,
        [call("shell_run", {"command": "sanitized operation"}, native=native)], native=native)
    engine._tool_dispatch._execute_general_tool = AsyncMock(return_value=FAULTS[0])
    if producer == "llm":
        monkeypatch.setattr(llm, "achat", AsyncMock(side_effect=AttributeError("sanitized local defect")))
    audit_path = tmp_path / "recovery-audit.jsonl"
    audit = JsonlAuditSink(audit_path)
    engine._audit_sink = audit
    if audit_unavailable:
        monkeypatch.setattr(audit, "update_outcome",
            lambda *a, **kw: (_ for _ in ()).throw(OSError("audit unavailable")))
    try:
        events = [event async for event in engine.run_stream("Perform and verify the operation.")]
        outcome = engine._last_turn_outcome
        assert outcome.status == "failed" and outcome.recovery_key
        assert len([event for event in events if event.type == "error"]) == 1
        assert len([event for event in events if event.type == "final"]) == 1
        assert len(engine._recovery_coordinator.audit_log) == len(audit.entries) == 1
        assert engine._recovery_coordinator.state.current_turn_id == outcome.turn_id
        entry = audit.entries[0]
        assert entry.turn_id == outcome.turn_id and entry.session_id == outcome.scope.session_id
        rows = [json.loads(line) for line in audit_path.read_text().splitlines()]
        assert len(rows) == (1 if audit_unavailable else 2)
        if not audit_unavailable:
            assert rows[1]["type"] == "outcome_update"
            assert rows[1]["decision_id"] == entry.decision_id and rows[1]["outcome"] == "failure"
    finally:
        await close(engine, semantic, store)


@pytest.mark.parametrize("native", [True, False])
async def test_failure_precedes_unrelated_artifact_completion(tmp_path, native):
    engine, semantic, store, _ = setup_engine(tmp_path,
        [call("shell_run", {"command": "sanitized operation"}, native=native)], native=native)
    engine._tool_dispatch._execute_general_tool = AsyncMock(return_value=FAULTS[0])
    engine._tool_dispatch.task_completion_ready = lambda: True
    try:
        await engine.run("Perform and verify the operation.")
        assert engine._last_turn_outcome.status == "failed"
        assert engine._last_turn_outcome.task_state == "blocked"
        assert len(engine._recovery_coordinator.audit_log) == 1
    finally:
        await close(engine, semantic, store)


@pytest.mark.parametrize("native", [True, False])
async def test_producer_confirmed_no_effect_uses_clean_recovery(tmp_path, native):
    engine, semantic, store, llm = setup_engine(tmp_path, [
        call("shell_run", {"command": "sanitized request"}, native=native),
        call("shell_run", {"command": "sanitized request"}, native=native, identity="repaired"),
        "The prerequisite was repaired and the request was processed.",
    ], native=native)
    boundary = AsyncMock(side_effect=[
        {"ok": False, "error": "missing prerequisite", "failure_code": "tool_timeout", "side_effect_state": "none"},
        {"ok": True, "side_effect_state": "committed"},
    ])
    engine._tool_dispatch._execute_general_tool = boundary
    try:
        final = await engine.run("Process this request, repairing the prerequisite if needed.")
        assert boundary.await_count == 2 and llm.call_count == 3
        assert engine._last_turn_outcome.status == "completed"
        assert engine._last_turn_outcome.recovery_key == ""
        assert "Task state: verified" not in final
        assert not store.get_task_continuations(engine._current_session_id)
    finally:
        await close(engine, semantic, store)


@pytest.mark.parametrize("failure", ["disabled", "write_failed", "unacknowledged"])
async def test_no_restart_safe_action_before_storage_acknowledges(tmp_path, failure, monkeypatch):
    engine, semantic, store, _ = setup_engine(tmp_path,
        [call("shell_run", {"command": "sanitized operation"})], persistence=failure != "disabled")
    engine._tool_dispatch._execute_general_tool = AsyncMock(return_value=FAULTS[0])
    if failure == "write_failed":
        monkeypatch.setattr(store, "append_message", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")))
    elif failure == "unacknowledged":
        monkeypatch.setattr(store, "append_message", lambda *a, **kw: None)
    try:
        events = [event async for event in engine.run_stream("Perform the operation.")]
        final = next(event.content for event in events if event.type == "final")
        assert "Durable recovery unavailable" in final and "/recover " not in final
        assert engine._last_turn_outcome.task_state == "blocked"
        assert engine._last_turn_outcome.recovery_key == ""
        error = next(event for event in events if event.type == "error")
        assert error.metadata["interaction"]["resumption_key"] == ""
    finally:
        await close(engine, semantic, store)


async def test_exact_selection_choices_disposition_and_scope(tmp_path):
    engine, semantic, store, llm = setup_engine(tmp_path, ["No model call is permitted."])
    engine._current_session_id = "owner"
    store.create_session("owner", cwd=str(tmp_path))
    scope = (str(engine._settings.profile or ""), "owner", str(tmp_path.resolve()))
    first = TaskContinuation("first", *scope, "original-1", "blocked", "Resolve effect", effect="unknown")
    second = replace(first, key="second", turn_id="original-2")
    for item in (first, second):
        store.append_message("owner", "assistant", "halt", metadata={"task_continuation": asdict(item)})
    try:
        assert "Choose one saved task" in await engine.run("/recover")
        assert "No open durable checkpoint" in await engine.run("/recover fir")
        assert "explicitly dismissed" in await engine.run("/recover first --dismiss")
        assert engine._last_turn_outcome.task_state == "unverified"
        assert [item["key"] for item in store.get_task_continuations("owner")] == ["second"]
        engine._settings = replace(engine._settings, workspace_root=tmp_path / "other")
        assert "No open durable checkpoint" in await engine.run("/recover second")
        engine._settings = replace(engine._settings, workspace_root=tmp_path)
        engine._current_session_id = "another-client"
        assert "No open durable checkpoint" in await engine.run("/recover second")
        assert llm.call_count == 0
        engine._current_session_id = "owner"
        store.append_message = lambda *args, **kwargs: None
        assert "Dismissal was not saved" in await engine.run("/recover second --dismiss")
        assert [item["key"] for item in store.get_task_continuations("owner")] == ["second"]
    finally:
        await close(engine, semantic, store)


def test_session_clone_rebinds_nested_continuation_manager(tmp_path):
    from leapflow.engine.session.session_factory import build_session_engine
    from leapflow.memory.providers.working import WorkingMemoryProvider

    engine, semantic, store, _ = setup_engine(tmp_path, ["unused"])
    try:
        a = build_session_engine(engine, session_id="a", working_memory=WorkingMemoryProvider(), workspace_root=tmp_path)
        b = build_session_engine(engine, session_id="b", working_memory=WorkingMemoryProvider(), workspace_root=tmp_path / "other")
        assert a._session_persistence._engine is a
        assert a._session_persistence.continuation._engine is a
        assert b._session_persistence.continuation._engine is b
        assert a._session_persistence.continuation is not b._session_persistence.continuation
    finally:
        store.close()
        semantic.close()


@pytest.mark.parametrize("runtime", ["in_process", "daemon"])
def test_recover_is_registered_and_resume_stays_queue_control(runtime):
    recovery = CommandRouter(runtime).parse("/recover exact-key")
    resume = CommandRouter(runtime).parse("/resume")
    assert recovery.command.name == "recover" and not recovery.command.client_local
    assert recovery.args == "exact-key"
    assert resume.command.name == "resume" and resume.command.client_local


async def test_completed_evidence_restores_only_exact_invocation_after_reopen(tmp_path):
    from leapflow.engine.tools.tool_execution import ToolExecutionRecord

    engine, semantic, store, _ = setup_engine(tmp_path, ["unused"])
    session = "owner"
    engine._current_session_id = session
    store.create_session(session, cwd=str(tmp_path))
    now = time.time()
    active = SkillInvocation("original", "original-turn",
        RecordScope(str(engine._settings.profile or ""), workspace_id_for_path(tmp_path), session),
        "report", "Report", 1, "digest", postconditions=("First report exists", "Second report exists"), started_at=now - 100)
    check = PostconditionEvidence(active.invocation_id, active.scope, active.postconditions[0], "report.txt",
        "satisfied", "native_measured", ("first-report-measurement",), now - 89, now + 600)
    completed = ToolExecutionRecord("first", session, active.task_id, "cmd", "call", "file_list", "first-key", {},
        "read_only", "completed", {"ok": True, "side_effect_state": "none"}, now - 90, now - 88, active, (check,))
    rejected = (
        replace(completed, execution_id="foreign-session", session_id="other"),
        replace(completed, execution_id="foreign-invocation", idempotency_key="foreign-key", skill_invocation=replace(active, invocation_id="other")),
        replace(completed, execution_id="failed", idempotency_key="failed-key", status="failed_final", result={"ok": False}),
        replace(completed, execution_id="uncertain", idempotency_key="uncertain-key", result={"ok": True, "side_effect_uncertain": True}),
    )
    for row in (completed, *rejected):
        store.reserve_tool_execution(row)
    target = TaskContinuation("task", active.scope.profile_id, session, str(tmp_path.resolve()), active.task_id,
        "unverified", "Verify remaining report", execution_ids=tuple(row.execution_id for row in rejected))
    store.append_message(session, "user", "Create both reports and verify them.", metadata={"turn_id": active.task_id})
    final = store.append_message(session, "assistant", "incomplete", metadata={"turn_id": active.task_id,
        "message_kind": "final", "skill_invocation": asdict(active), "skill_outcome": {"evidence_refs": [completed.execution_id]},
        "task_continuation": asdict(target)})
    store.mark_compacted(session, [final.message_id])
    await close(engine, semantic, store)

    engine, semantic, store, _ = setup_engine(tmp_path, [call("file_list", {"path": "."}), "Both reports verified."])
    async def second_report(tool, _handlers):
        assert engine._active_frame.skill_invocation == active
        restored = engine._tool_execution_ledger.snapshot(turn_id=active.task_id, invocation=active)
        assert tuple(row for row in restored if row.turn_id == active.task_id) == (completed,)
        observed = time.time()
        return {"ok": True, "skill_postconditions": (PostconditionEvidence(active.invocation_id, active.scope,
            active.postconditions[1], "report.txt", "satisfied", "native_measured", ("second-report-measurement",),
            observed, observed + 60),)}
    engine._tool_dispatch._execute_general_tool = second_report
    try:
        assert engine.load_session(session)
        restored_final = store.get_turn_final(session, active.task_id)
        assert restored_final.message_id == final.message_id and restored_final.compacted
        assert SkillInvocation.from_mapping(restored_final.metadata["skill_invocation"]) == active
        assert store.get_turn_final("other", active.task_id) is None
        assert store.get_tool_executions(session, ("foreign-session",)) == ()
        result = await engine.run(target.command)
        assert "Task state: verified" in result and not store.get_task_continuations(session)
        assert store.get_tool_executions(session, (completed.execution_id,)) == (completed,)
    finally:
        await close(engine, semantic, store)


@pytest.mark.parametrize("binding", ["profile", "workspace", "session", "turn"])
async def test_restored_invocation_cannot_adopt_foreign_scope_or_task(tmp_path, binding):
    engine, semantic, store, _ = setup_engine(tmp_path, ["Unsupported verification claim."])
    session = "owner"
    engine._current_session_id = session
    store.create_session(session, cwd=str(tmp_path))
    target = TaskContinuation("task", str(engine._settings.profile or ""), session, str(tmp_path.resolve()),
        "original-turn", "unverified", "Verify outcome")
    scope = RecordScope(target.profile, workspace_id_for_path(tmp_path), session)
    if binding != "turn":
        scope = replace(scope, **{binding + "_id": "foreign"})
    active = SkillInvocation("original", "foreign-turn" if binding == "turn" else target.turn_id,
        scope, "report", "Report", 1, "digest", postconditions=("Report exists",))
    store.append_message(session, "user", "Verify the report.", metadata={"turn_id": target.turn_id})
    store.append_message(session, "assistant", "incomplete", metadata={"turn_id": target.turn_id,
        "message_kind": "final", "skill_invocation": asdict(active), "task_continuation": asdict(target)})
    try:
        await engine.run(target.command)
        assert engine._last_turn_outcome.skill_invocation is None
        assert engine._last_turn_outcome.task_state != "verified"
        assert store.get_task_continuations(session)
    finally:
        await close(engine, semantic, store)


def test_halt_retains_verified_prior_stages_without_verifying_the_task():
    from tests.test_task_contract import example_task
    from tests.test_skill_outcomes import invocation, observation, record
    from leapflow.learning.skill_outcome import assemble_skill_outcome

    task = example_task()
    active = invocation(skill_id=task.skill_id, revision=task.revision,
        postconditions=(task.conditions[-1].text,), task_contract_json=task.canonical_bytes().decode(),
        task_digest=task.content_digest())
    committed = record(active, execution_id="first-effect", task_subtask_id="pick", policy="mutating_once",
        created_at=101, completed_at=102, result={"ok": True, "side_effect_state": "committed"})
    observed = record(active, (observation(active, condition="pick achieved", subject=task.task_id,
        observed_at=103, expires_at=104.5),), execution_id="first-check", task_subtask_id="pick",
        created_at=102.5, completed_at=104)
    uncertain = record(active, execution_id="second-effect", task_subtask_id="display", policy="mutating_once",
        created_at=105, completed_at=106, status="failed_final", result={"ok": False, "side_effect_state": "unknown"})
    records = (committed, observed, uncertain)
    outcome = assemble_skill_outcome(active, records, "failed", now=107)
    projected = project_continuation(profile="p", session_id="s", workspace="/owned", turn_id=active.task_id,
        records=records, outcome=outcome, ledger=ResearchLedger(), terminal=None, stopped=True)
    assert projected.state == "blocked" and not projected.closed
    assert projected.verified_stages == ("pick",)
    from leapflow.engine.session.task_continuation import ContinuationManager
    assert "Verified stages: pick." in ContinuationManager.notice(projected, durable=True)


async def test_qualified_native_probe_resolves_effect_without_changing_original(tmp_path):
    engine, semantic, store, _ = setup_engine(tmp_path, [call("shell_run", {"command": "sanitized operation"})])
    engine._tool_dispatch._execute_general_tool = AsyncMock(return_value=FAULTS[0])
    try:
        await engine.run("Carry out the operation.")
        target = TaskContinuation.from_mapping(store.get_task_continuations(engine._current_session_id)[0])
        original = store.get_tool_execution_by_key(target.session_id, target.execution_key)
        engine._llm = ScriptedLLM([
            call("file_list", {"path": "."}, identity="qualified-probe"), "Probe finished.",
            call("shell_run", {"command": "sanitized next action"}, identity="next"), "Next action finished.",
        ])

        async def qualified_probe(tool, _handlers):
            if tool["name"] == "file_list":
                now = time.time()
                return {"ok": True, "effect_resolution": EffectResolution(
                    RecordScope(target.profile, workspace_id_for_path(tmp_path), target.session_id),
                    target.execution_key, SideEffectState.NONE, ("native-operation-receipt",), now, now + 60)}
            return {"ok": True, "side_effect_state": "committed"}

        boundary = AsyncMock(side_effect=qualified_probe)
        engine._tool_dispatch._execute_general_tool = boundary
        await engine.run(target.command)
        open_item = TaskContinuation.from_mapping(store.get_task_continuations(target.session_id)[0])
        assert open_item.effect_resolved and not open_item.read_only and open_item.state == "incomplete"
        assert open_item.resolution_refs == ("native-operation-receipt",)
        assert store.get_tool_execution_by_key(target.session_id, target.execution_key) == original
        await engine.run(target.command)
        assert [entry.args[0]["name"] for entry in boundary.await_args_list] == ["file_list", "shell_run"]
    finally:
        await close(engine, semantic, store)


@pytest.mark.parametrize("invalid", ["json", "foreign", "stale", "wrong_operation", "mutating", "future"])
def test_resolution_receipts_cannot_be_forged_or_misbound(tmp_path, invalid):
    engine, semantic, store, _ = setup_engine(tmp_path, ["unused"])
    target = TaskContinuation("key", str(engine._settings.profile or ""), "owner", str(tmp_path.resolve()),
        "old-turn", "blocked", "Resolve", effect="unknown", execution_key="original-execution")
    engine._active_frame = AgentLoopFrame("/recover key", recovery_target=target)
    now = time.time()
    scope = RecordScope(target.profile, workspace_id_for_path(tmp_path), target.session_id)
    receipt = EffectResolution(scope, target.execution_key, SideEffectState.NONE, ("ref",), now, now + 60)
    if invalid == "json":
        receipt = asdict(receipt)
    elif invalid == "foreign":
        receipt = replace(receipt, scope=replace(scope, session_id="foreign"))
    elif invalid == "stale":
        receipt = replace(receipt, observed_at=now - 120, expires_at=now - 60)
    elif invalid == "future":
        receipt = replace(receipt, observed_at=now + 10)
    elif invalid == "wrong_operation":
        receipt = replace(receipt, execution_key="other-execution")
    try:
        result = {"ok": True, "effect_resolution": receipt}
        engine._session_persistence.continuation.retain_resolution(result,
            policy="external_side_effect" if invalid == "mutating" else "read_only", started_at=now - 1)
        assert not engine._active_frame.metadata.get("effect_resolutions")
        assert "effect_resolution" not in result
    finally:
        store.close()
        semantic.close()


@pytest.mark.parametrize("uncertain", [False, True])
async def test_declared_postconditions_require_qualified_nonempty_evidence(tmp_path, uncertain):
    engine, semantic, store, _ = setup_engine(tmp_path, ["unused"])
    session = "owner"
    engine._current_session_id = session
    store.create_session(session, cwd=str(tmp_path))
    invocation = SkillInvocation("original-invocation", "original-turn",
        RecordScope(str(engine._settings.profile or ""), workspace_id_for_path(tmp_path), session),
        "report", "Report", 1, "digest", postconditions=("Report exists",))
    target = TaskContinuation("task", invocation.scope.profile_id, session, str(tmp_path.resolve()),
        invocation.task_id, "blocked" if uncertain else "unverified", "Verify report",
        effect="unknown" if uncertain else "none", execution_key="original-operation" if uncertain else "")
    store.append_message(session, "user", "Create and verify the report.", metadata={"turn_id": invocation.task_id})
    store.append_message(session, "assistant", "incomplete", metadata={"turn_id": invocation.task_id,
        "message_kind": "final", "skill_invocation": asdict(invocation), "task_continuation": asdict(target)})

    async def native_observation(tool, _handlers):
        active = engine._active_frame.skill_invocation
        assert active == invocation
        now = time.time()
        evidence = PostconditionEvidence(active.invocation_id, active.scope, "Report exists", "report.txt",
            "satisfied", "native_measured", ("current-report-measurement",), now, now + 60)
        return {"ok": True, "skill_postconditions": (evidence,), "side_effect_state": "none",
            "effect_resolution": EffectResolution(active.scope, target.execution_key, SideEffectState.COMMITTED,
                ("operation-bound-native-proof",), now, now + 60) if uncertain else None}

    engine._llm = ScriptedLLM([call("file_list", {"path": "."}), "Report verified."])
    engine._tool_dispatch._execute_general_tool = native_observation
    try:
        final = await engine.run(target.command)
        assert "Task state: verified" in final
        assert engine._last_turn_outcome.task_state == "verified"
        assert not store.get_task_continuations(session)
        empty = replace(invocation, postconditions=())
        from leapflow.learning.skill_outcome import assemble_skill_outcome
        outcome = assemble_skill_outcome(empty, (), "completed")
        projection = project_continuation(profile=target.profile, session_id=session, workspace=target.workspace,
            turn_id="empty", records=(), outcome=outcome, ledger=ResearchLedger(), terminal=None)
        assert projection.state == "unverified" and not projection.closed
    finally:
        await close(engine, semantic, store)
