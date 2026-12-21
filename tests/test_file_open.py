# Copyright (c) Alibaba, Inc. and its affiliates.
"""Optional native preview dispatch with real approval, scope and uncertainty contracts."""
from __future__ import annotations

import pytest

from test_daemon_realtime import Human
from leapflow.platform.adapters.mock import MockExecutionAdapter, MockPerceptionAdapter
from leapflow.security.approval import ApprovalDecision
from leapflow.security.grants import JsonApprovalGrantStore
from leapflow.security.orchestrator import ApprovalOrchestrator
from leapflow.skills.semantic_adapter import SemanticAdapter, ExecutionPort
from leapflow.skills.file_open import FileOpeningPort
from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context


@pytest.fixture
def preview_runtime(tmp_path):
    human = Human(ApprovalDecision.ALLOW_SESSION)
    gate = ApprovalOrchestrator(human, grants=JsonApprovalGrantStore(tmp_path / "grants.json"))
    execution = MockExecutionAdapter()
    adapter = SemanticAdapter(MockPerceptionAdapter(), execution)
    target = tmp_path / "photo ; $(touch unexpected).jpg"
    target.write_bytes(b"image")
    token = set_tool_context(ToolExecutionContext.from_strings(
        workspace_root=str(tmp_path), session_id="s", orchestrator=gate))
    yield adapter, execution, target, human, gate
    reset_tool_context(token)


@pytest.mark.asyncio
async def test_file_open_reports_dispatch_not_visibility_and_reuses_grant(preview_runtime):
    adapter, execution, target, human, _ = preview_runtime
    for _ in range(2):
        result = await adapter.file_open({"path": str(target)})
        assert result["ok"] and result["dispatched"] and result["side_effect_state"] == "committed"
        assert result["path"] == str(target) and not result["visible_window_verified"]
    assert len(human.requests) == 1 and human.requests[0].action.session_id == "s"
    assert human.requests[0].action.resource == str(target)
    assert [item["type"] for item in execution.history] == ["file_open", "file_open"]


@pytest.mark.asyncio
async def test_dispatch_evidence_is_stable_and_not_whole_task_completion(preview_runtime):
    from leapflow.engine.tools.tool_execution import TaskCompletionTracker

    adapter, execution, target, _, _ = preview_runtime
    first = await adapter.file_open({"path": str(target)})
    second = await adapter.file_open({"path": str(target)})
    assert first["task_progress"] == second["task_progress"]
    assert first["opened_paths"] == [str(target)]
    assert "other unfinished" in first["next_step"]
    tracker = TaskCompletionTracker()
    added = tracker.record(step_id="open-photo", tool_name="file_open", arguments={"path": str(target)}, result=first)
    assert any(evidence.opened_paths == (str(target),) for evidence in added)
    assert not tracker.ready_for_final_response()  # An open is not proof that unrelated work is done.
    target.write_bytes(b"changed image")
    third = await adapter.file_open({"path": str(target)})
    assert first["task_progress"] != third["task_progress"]


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_mock", [False, True])
async def test_offline_host_binding_never_impersonates_real_desktop(explicit_mock):
    from unittest.mock import MagicMock
    from leapflow.cli.context import Context
    from leapflow.llm.services.protocol import ServiceError
    from leapflow.platform.adapters.darwin import DarwinExecutionAdapter
    from leapflow.platform.facade import VirtualSystemInterface
    from leapflow.platform.mock import MockBridge, UnavailableHost

    context = object.__new__(Context)
    context.effective_mock = explicit_mock
    context.engine = None
    context.event_bus = MagicMock()
    context._platform_event_callback = None
    rpc = MockBridge() if explicit_mock else UnavailableHost()
    manifest = await VirtualSystemInterface(rpc).handshake()
    await context._rewire_host_backend(rpc, manifest, bridge_online=False)
    adapter = SemanticAdapter(context._platform_perception, context._platform_execution)
    if explicit_mock:
        assert (await adapter.list_windows({}))["windows"][0]["title"] == "Mock Window"
        assert isinstance(context._platform_execution, MockExecutionAdapter)
        status = await context.host_backend_stop()
        assert status["backend"] == "mock" and not status["started"]
        assert (await adapter.list_windows({}))["windows"][0]["title"] == "Mock Window"
        assert isinstance(context.rpc, MockBridge)
    else:
        assert not manifest.capabilities
        assert isinstance(context._platform_execution, DarwinExecutionAdapter)
        for operation in (adapter.list_windows({}), adapter.list_apps({}),
                          adapter.screenshot({"pid": 1, "window_id": 1}),
                          adapter.observe_ui({"pid": 1, "window_id": 1})):
            with pytest.raises(ServiceError) as failure:
                await operation
            assert failure.value.failure.code == "host_backend_unavailable"
            assert failure.value.failure.side_effect_state == "none"
        status = await context.host_backend_stop()
        assert status["backend"] == "unavailable" and not status["started"]
        assert isinstance(context._platform_execution, DarwinExecutionAdapter)


@pytest.mark.asyncio
async def test_unavailable_host_failure_survives_tool_dispatch(tmp_path):
    from test_agent_execution import _adaptive_engine
    from leapflow.platform.adapters.darwin import DarwinExecutionAdapter, DarwinPerceptionAdapter
    from leapflow.platform.facade import VirtualSystemInterface
    from leapflow.platform.mock import UnavailableHost

    engine, memory, _ = _adaptive_engine(str(tmp_path))
    rpc = UnavailableHost()
    manifest = await VirtualSystemInterface(rpc).handshake()
    adapter = SemanticAdapter(DarwinPerceptionAdapter(rpc, manifest), DarwinExecutionAdapter(rpc, manifest))
    try:
        result = await engine._tool_dispatch._execute_tool_with_ledger(
            {"name": "list_windows", "arguments": {}}, {"list_windows": adapter.list_windows})
        assert result["failure_code"] == "host_backend_unavailable"
        assert result["failure_class"] == "capability_unavailable"
        assert result["failure_source"] == "desktop" and not result["retryable"]
        assert result["side_effect_state"] == "none" and not result.get("side_effect_uncertain")
    finally:
        memory.close()


@pytest.mark.asyncio
async def test_offline_native_dispatch_keeps_real_argv_port(preview_runtime, monkeypatch):
    from leapflow.platform.adapters.darwin import DarwinExecutionAdapter, DarwinPerceptionAdapter
    from leapflow.platform.facade import VirtualSystemInterface
    from leapflow.platform.mock import UnavailableHost
    from unittest.mock import AsyncMock

    _, _, target, human, _ = preview_runtime
    rpc = UnavailableHost()
    manifest = await VirtualSystemInterface(rpc).handshake()
    execution = DarwinExecutionAdapter(rpc, manifest)
    process = AsyncMock()
    process.returncode = 0
    launch = AsyncMock(return_value=process)
    monkeypatch.setattr("asyncio.create_subprocess_exec", launch)
    adapter = SemanticAdapter(DarwinPerceptionAdapter(rpc, manifest), execution)
    result = await adapter.file_open({"path": str(target)})
    assert result["ok"] and result["dispatched"] and not result["visible_window_verified"]
    assert not result.get("mock") and len(human.requests) == 1
    assert launch.call_args.args == ("/usr/bin/open", "--", str(target))


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["native", "text", "stream"])
async def test_photo_open_with_unavailable_observation_stops_without_relaunch(
    preview_runtime, tmp_path, monkeypatch, mode,
):
    import json
    from dataclasses import replace
    from unittest.mock import AsyncMock
    from test_agent_execution import _adaptive_engine
    from leapflow.engine._stream_helpers import StreamSink
    from leapflow.llm.base import LLMChatResponse, ToolCallInfo
    from leapflow.platform.adapters.darwin import DarwinExecutionAdapter, DarwinPerceptionAdapter
    from leapflow.platform.facade import VirtualSystemInterface
    from leapflow.platform.mock import UnavailableHost

    _, _, target, human, _ = preview_runtime
    rpc = UnavailableHost()
    manifest = await VirtualSystemInterface(rpc).handshake()
    adapter = SemanticAdapter(DarwinPerceptionAdapter(rpc, manifest), DarwinExecutionAdapter(rpc, manifest))
    process = AsyncMock()
    process.returncode = 0
    launch = AsyncMock(return_value=process)
    monkeypatch.setattr("asyncio.create_subprocess_exec", launch)
    engine, memory, _ = _adaptive_engine(str(tmp_path))
    engine._settings = replace(engine._settings, native_tool_calling_enabled=mode == "native",
        agent_admission_policy="legacy", agent_stall_rounds=2, llm_context_length=1_000_000)
    engine._budget_config = replace(engine._budget_config, max_iterations=20, iter_ceiling=0)
    engine._guardrail = None
    requests = []

    async def reply(messages, **kwargs):
        requests.append(kwargs)
        if not kwargs.get("tools") and any("This turn stopped because:" in str(m.get("content", ""))
                                          for m in messages):
            return LLMChatResponse(content="File dispatched; desktop observation is unavailable.")
        name = "file_open" if len(requests) == 1 else "list_windows"
        arguments = {"path": str(target)} if name == "file_open" else {}
        if mode == "native":
            return LLMChatResponse(content="", tool_calls=[ToolCallInfo(
                id=str(len(requests)), name=name, arguments=arguments)])
        return LLMChatResponse(content="<tool_call>" + json.dumps(
            {"name": name, "arguments": arguments}) + "</tool_call>")

    async def stream(messages, **kwargs):
        yield (await reply(messages, **kwargs)).content

    monkeypatch.setattr(engine._llm, "achat", reply)
    monkeypatch.setattr(engine._llm, "achat_stream", stream)
    monkeypatch.setattr(engine._tool_dispatch, "_unified_tool_handlers", lambda: {
        "file_open": adapter.file_open, "list_windows": adapter.list_windows})
    monkeypatch.setattr(engine._tool_dispatch, "_capability_unavailable", lambda name: None)
    try:
        frame = engine._build_root_frame("Open the photo")
        answer = await engine._run_agent_loop(frame, sink=StreamSink() if mode == "stream" else None)
        assert launch.call_count == 1 and len(human.requests) == 1
        assert len(requests) < 10 and answer and "unavailable" in answer.lower()
        assert not frame.metadata.get("task_completion_ready")
    finally:
        await engine.drain_background()
        memory.close()


@pytest.mark.asyncio
async def test_denial_preserved_without_dispatch(preview_runtime):
    adapter, execution, target, human, _ = preview_runtime
    human.decision = ApprovalDecision.DENY
    result = await adapter.file_open({"path": str(target)})
    assert not result["ok"] and result["failure_code"] == "approval_denied"
    assert "not" in result["error"].lower() and not execution.history
    assert result["side_effect_state"] == "none"


@pytest.mark.asyncio
async def test_broken_gate_fails_closed(preview_runtime, monkeypatch):
    adapter, execution, target, _, gate = preview_runtime
    async def fail(descriptor):
        raise RuntimeError("broken gate")
    monkeypatch.setattr(gate, "evaluate", fail)
    result = await adapter.file_open({"path": str(target)})
    assert not result["ok"] and result["failure_code"] == "approval_unavailable"
    assert not execution.history


@pytest.mark.asyncio
async def test_missing_file_or_application_never_prompts(preview_runtime):
    adapter, execution, target, human, _ = preview_runtime
    assert (await adapter.file_open({"path": str(target) + ".missing"}))["failure_code"] == "file_missing"
    assert (await adapter.file_open({"path": str(target), "app_id": "undeclared"}))["failure_code"] == "application_unavailable"
    assert not human.requests and all(item["type"] == "list_apps" for item in execution.history)


@pytest.mark.asyncio
async def test_optional_port_does_not_expand_execution_contract(preview_runtime):
    adapter, execution, target, human, _ = preview_runtime
    assert isinstance(execution, ExecutionPort) and isinstance(execution, FileOpeningPort)
    class OlderAdapter(MockExecutionAdapter):
        open_file = None
    older = OlderAdapter()
    assert isinstance(older, ExecutionPort) and not isinstance(older, FileOpeningPort)
    adapter = SemanticAdapter(MockPerceptionAdapter(), older)
    result = await adapter.file_open({"path": str(target)})
    assert result["failure_code"] == "file_open_unavailable" and not human.requests


@pytest.mark.asyncio
async def test_symlink_change_during_real_prompt_refuses_dispatch(preview_runtime, tmp_path):
    adapter, execution, target, human, _ = preview_runtime
    other = tmp_path / "other.jpg"
    other.write_bytes(b"different")
    original = human.request_approval
    async def redirect(request):
        target.unlink()
        target.symlink_to(other)
        return await original(request)
    human.request_approval = redirect
    result = await adapter.file_open({"path": str(target)})
    assert result["failure_code"] == "path_changed" and result["side_effect_state"] == "none"
    assert not execution.history


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["exception", "malformed", "failed"])
async def test_dispatch_failure_retains_uncertainty(preview_runtime, mode, monkeypatch):
    adapter, execution, target, _, _ = preview_runtime
    async def fail(path, app_id=""):
        if mode == "exception":
            raise OSError("dispatch may have landed")
        if mode == "malformed":
            return {"ok": True}
        return {"ok": False, "dispatched": False, "side_effect_state": "unknown", "error": "native failure"}
    monkeypatch.setattr(execution, "open_file", fail)
    result = await adapter.file_open({"path": str(target)})
    assert not result["ok"] and result["side_effect_state"] == "unknown"
    assert target.read_bytes() == b"image" and not result["visible_window_verified"]


@pytest.mark.asyncio
async def test_binary_preview_does_not_unblock_protected_storage(preview_runtime):
    from leapflow.security.path_sensitivity import classify_path_sensitivity
    adapter, execution, target, human, _ = preview_runtime
    assert not classify_path_sensitivity(target).readable
    protected = target.with_suffix(".duckdb")
    protected.write_bytes(b"private storage")
    result = await adapter.file_open({"path": str(protected)})
    assert result["failure_code"] == "path_blocked" and not execution.history and not human.requests


@pytest.mark.asyncio
async def test_typed_native_failure_preserves_source_and_effects(preview_runtime, monkeypatch):
    from leapflow.llm.services.protocol import ServiceError
    adapter, execution, target, _, _ = preview_runtime
    async def fail(path, app_id=""):
        raise ServiceError("context timeout", service_id="native-preview", code="dispatch_uncertain",
                           category="native_dispatch", recoverable=True, side_effect_state="committed")
    monkeypatch.setattr(execution, "open_file", fail)
    result = await adapter.file_open({"path": str(target)})
    assert result["failure_code"] == "dispatch_uncertain" and result["failure_class"] == "native_dispatch"
    assert result["failure_source"] == "native-preview" and result["side_effect_state"] == "committed"
    assert not result["retryable"]


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", ["nan", "inf", "0", "-1"])
async def test_invalid_timeout_never_prompts_or_dispatches(preview_runtime, monkeypatch, timeout):
    adapter, execution, target, human, _ = preview_runtime
    monkeypatch.setenv("LEAPFLOW_SHELL_TIMEOUT", timeout)
    result = await adapter.file_open({"path": str(target)})
    assert not result["ok"] and result["side_effect_state"] == "none"
    assert not execution.history and not human.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_stage", [None, "creation", "wait"])
async def test_darwin_argv_dispatch_reaps_child_even_during_creation(tmp_path, monkeypatch, cancel_stage):
    import asyncio
    from leapflow.domain.platform import PlatformManifest
    from leapflow.platform.adapters.darwin import DarwinExecutionAdapter

    target = tmp_path / "photo ; $(touch unexpected).jpg"
    target.write_bytes(b"image")
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []
    class Process:
        returncode = None
        killed = False
        async def wait(self):
            if cancel_stage == "wait" and not self.killed:
                entered.set()
                await release.wait()
            self.returncode = -9 if self.killed else 0
            return self.returncode
        def kill(self):
            self.killed = True
            self.returncode = -9
    process = Process()
    async def launch(*argv, **kwargs):
        calls.append(argv)
        if cancel_stage == "creation":
            entered.set()
            await release.wait()
        return process
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    adapter = DarwinExecutionAdapter(MockExecutionAdapter(), PlatformManifest("macos", "test", ()))
    task = asyncio.create_task(adapter.open_file(str(target), "com.apple.Preview"))
    if cancel_stage:
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
        assert process.killed and process.returncode == -9
    else:
        result = await task
        assert result["ok"] and not result["visible_window_verified"] and not process.killed
    assert calls == [("/usr/bin/open", "-b", "com.apple.Preview", "--", str(target))]
    assert not (tmp_path / "unexpected").exists()
