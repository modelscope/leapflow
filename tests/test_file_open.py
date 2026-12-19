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
