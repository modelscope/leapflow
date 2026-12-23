# Copyright (c) Alibaba, Inc. and its affiliates.
"""Tests for P0 tool-calling / result hardening in the agent loop:

- A1: pre-execution required-argument validation (_validate_tool_arguments)
- B2: structure-aware tool-result truncation (_truncate_result_for_budget)

Both are pure module functions, exercised directly.
"""
from __future__ import annotations

import asyncio
import json
import os

import pytest

from leapflow.engine._message_helpers import _validate_tool_arguments
from leapflow.engine.context.result_budget import (
    fit_result_to_budget as _truncate_result_for_budget,
    head_tail_truncate as _head_tail_truncate,
)
from leapflow.tools.name_resolver import ToolSpec


def _spec(name: str, required: set[str], params: set[str]) -> ToolSpec:
    return ToolSpec(name=name, parameters=frozenset(params), required=frozenset(required))


# ── A1: argument validation ──────────────────────────────────────────

def test_validate_missing_required_returns_structured_error() -> None:
    spec = _spec("edit_file", {"path"}, {"path", "edits", "diff"})
    result = _validate_tool_arguments(spec, {"edits": []})  # path missing
    assert result is not None
    assert result["ok"] is False and result["error_type"] == "invalid_arguments"
    assert result["missing"] == ["path"]
    assert result["failure_code"] == "missing_required_fields"
    assert "path" in result["accepted_parameters"]
    assert "required parameter" in result["recovery_hint"]
    # Must not penalize failure budgets or trip the batch-stop gate.
    assert result["counts_as_failure"] is False and result["retryable"] is True
    assert "execution_policy" not in result


def test_validate_present_required_passes() -> None:
    spec = _spec("edit_file", {"path"}, {"path", "edits"})
    assert _validate_tool_arguments(spec, {"path": "/x", "edits": []}) is None


def test_validate_no_required_is_skipped() -> None:
    spec = _spec("terminal_list", set(), set())
    assert _validate_tool_arguments(spec, {}) is None


def test_validate_present_but_empty_is_not_missing() -> None:
    # Presence-only: an empty but present required value is the handler's concern
    # (e.g. text_replace new="" is a valid delete), not a validation rejection.
    spec = _spec("text_replace", {"text", "old", "new"}, {"text", "old", "new"})
    assert _validate_tool_arguments(spec, {"text": "abc", "old": "a", "new": ""}) is None


def test_validate_none_spec_is_skipped() -> None:
    assert _validate_tool_arguments(None, {"anything": 1}) is None


def test_validate_names_a_required_key_nested_in_an_object_argument() -> None:
    spec = _spec("run", {"target", "name"}, {"target", "name", "options"})
    result = _validate_tool_arguments(spec, {"name": "x", "options": {"target": "t"}})
    assert result is not None and result["misplaced"] == {"target": "options"}
    assert "target (inside options)" in result["error"]
    assert "top level" in result["recovery_hint"]
    assert result["counts_as_failure"] is False


def test_empty_hardware_call_repair_uses_advertised_envelope() -> None:
    from types import SimpleNamespace

    from leapflow.hardware.skill_tool_defs import build_skill_tools
    from leapflow.tools.name_resolver import ToolRegistry

    def noop() -> None:
        pass

    service = SimpleNamespace(**{f"hw_skill_{op}": noop for op in ("list", "run", "status", "stop", "label")})
    definition = next(tool for tool in build_skill_tools(service) if tool.name == "hw_skill_run")
    registry = ToolRegistry.from_definitions([{
        "function": {"name": definition.name, "parameters": definition.parameters_schema,
                     "x_leapflow": definition.x_leapflow},
    }], {})
    result = _validate_tool_arguments(registry.specs["hw_skill_run"], {})
    assert result is not None
    assert result["missing"] == ["skill", "workcell"]
    assert result["side_effect_state"] == "none"
    assert "top-level keys: skill, workcell" in result["recovery_hint"]
    assert "payload fields inside args" in result["recovery_hint"]


def test_validate_defers_keys_nested_in_the_declared_payload_to_the_handler() -> None:
    spec = ToolSpec(
        name="hw_skill_run",
        parameters=frozenset({"workcell", "skill", "args"}),
        required=frozenset({"workcell", "skill"}),
        payload_parameter="args",
    )
    nested = {"args": {"workcell": "c", "skill": "s", "steps": []}}
    assert _validate_tool_arguments(spec, nested) is None
    # A key missing outright is still the engine's to report.
    partial = _validate_tool_arguments(spec, {"args": {"workcell": "c"}})
    assert partial is not None and partial["missing"] == ["skill", "workcell"]
    assert partial["misplaced"] == {"workcell": "args"}


def test_registry_reads_the_payload_parameter_from_tool_metadata() -> None:
    from leapflow.tools.name_resolver import ToolRegistry

    definition = {
        "type": "function",
        "function": {
            "name": "hw_skill_run",
            "parameters": {"type": "object", "properties": {"args": {"type": "object"}}},
            "x_leapflow": {"payload_parameter": "args"},
        },
    }
    registry = ToolRegistry.from_definitions([definition], {})
    assert registry.specs["hw_skill_run"].payload_parameter == "args"


# ── B2: structure-aware truncation ───────────────────────────────────

def test_truncate_within_budget_is_unchanged() -> None:
    payload = {"ok": True, "stdout": "small output"}
    text = _truncate_result_for_budget(payload, 1000)
    assert json.loads(text) == payload


def test_truncate_preserves_head_and_tail_of_large_field() -> None:
    payload = {"ok": False, "stdout": "HEAD_MARKER" + ("x" * 6000) + "TAIL_ERROR"}
    text = _truncate_result_for_budget(payload, 800)
    assert len(text) <= 800
    obj = json.loads(text)  # still valid JSON (shrank the field, not the JSON string)
    assert "TAIL_ERROR" in obj["stdout"]   # the actual error at the tail survives
    assert "HEAD_MARKER" in obj["stdout"]  # head survives
    assert "elided" in obj["stdout"]       # explicit elision marker


def test_truncate_nondict_payload_is_safe() -> None:
    text = _truncate_result_for_budget("a very long string " * 100, 50)
    assert len(text) <= 50


def test_head_tail_truncate_keeps_both_ends() -> None:
    text = "START" + ("m" * 1000) + "END"
    out = _head_tail_truncate(text, 200)
    assert out.startswith("START") and out.endswith("END") and "elided" in out
    assert len(out) < len(text)


def test_head_tail_truncate_short_text_unchanged() -> None:
    assert _head_tail_truncate("short", 200) == "short"


def test_truncate_list_field_pruned_and_annotated() -> None:
    """List fields (e.g. file_list entries) must be pruned, not string-cut."""
    entries = [{"name": f"file_{i}.py", "type": "file", "size": 1000} for i in range(80)]
    payload = {"ok": True, "kind": "file_list_evidence", "path": "/proj", "entries": entries, "entry_count": 80}
    text = _truncate_result_for_budget(payload, 1000)
    obj = json.loads(text)  # must be valid JSON — not a raw string cut
    assert obj["ok"] is True
    assert len(obj["entries"]) < 80           # entries were pruned
    assert "entries_omitted" in obj           # omission count is explicit
    assert obj["entries_omitted"] + len(obj["entries"]) == 80


def test_truncate_over_budget_dict_never_returns_malformed_json() -> None:
    """When every shrinking strategy fails, a valid sentinel dict is returned."""
    # A dict where string truncation alone cannot bring it under budget because
    # the overhead fields themselves exceed the budget.
    payload = {"ok": True, "kind": "file_list_evidence", "entries": [], "entry_count": 0,
               "irreducible": "x" * 100}
    text = _truncate_result_for_budget(payload, 80)  # budget is tiny
    # Must parse as JSON (no raw cut)
    obj = json.loads(text)
    assert isinstance(obj, dict)


def test_compaction_preserves_invalid_argument_repair_hints() -> None:
    from leapflow.engine.context.context_control import ToolEvidenceBuilder
    builder = ToolEvidenceBuilder()
    invalid = {
        "ok": False,
        "error": "Invalid arguments for edit_file: missing required parameter(s): path",
        "error_type": "invalid_arguments",
        "missing": ["path"],
        "accepted_parameters": ["diff", "edits", "path"],
        "retryable": True,
        "counts_as_failure": False,
    }
    compact = builder.build("edit_file", {}, invalid)
    assert compact["error_type"] == "invalid_arguments"
    assert compact["missing"] == ["path"]
    assert compact["accepted_parameters"] == ["diff", "edits", "path"]
    assert compact["counts_as_failure"] is False


def test_compaction_preserves_a_failed_skill_recovery_contract() -> None:
    """A failed skill keeps what the model needs to retry differently: the
    measured result (reach/limit), the next step, and the effect verdict."""
    from leapflow.engine.context.context_control import ToolEvidenceBuilder
    failed = {
        "ok": False,
        "error": "unreachable",
        "message": "step 7 reaches only 111 of 303 mm",
        "next_step": "Add a via point or move the target closer.",
        "side_effect_state": "none",
        "effect_uncertain": False,
        "result": {"reach": {"requested_mm": 303.0, "reachable_mm": 111.0, "joint": "j4"}},
    }
    compact = ToolEvidenceBuilder().build("hw_skill_run", {}, failed)
    assert compact["message"] == failed["message"]
    assert compact["next_step"] == failed["next_step"]
    assert compact["side_effect_state"] == "none" and compact["effect_uncertain"] is False
    assert compact["result"]["reach"]["reachable_mm"] == 111.0


def test_compaction_does_not_repeat_a_message_equal_to_the_error() -> None:
    from leapflow.engine.context.context_control import ToolEvidenceBuilder
    compact = ToolEvidenceBuilder().build("hw_skill_run", {}, {"ok": False, "error": "x", "message": "x"})
    assert "message" not in compact


def test_compaction_preserves_anchor_not_unique_match_count() -> None:
    from leapflow.engine.context.context_control import ToolEvidenceBuilder
    builder = ToolEvidenceBuilder()
    result = {"ok": False, "error": "not unique", "error_type": "anchor_not_unique", "match_count": 3}
    compact = builder.build("edit_file", {}, result)
    assert compact["error_type"] == "anchor_not_unique" and compact["match_count"] == 3


def test_readiness_hard_stop_survives_compaction_as_deterministic_recovery() -> None:
    """A fail-closed readiness refusal must keep its hard-stop markers through
    compaction so the turn ends with the repair instruction, not an LLM paraphrase."""
    from leapflow.engine._message_helpers import _last_tool_failures_recovery_message
    from leapflow.engine.context.context_control import ToolEvidenceBuilder
    from leapflow.security.permission_failures import (
        build_readiness_failure,
        is_permission_hard_stop_payload,
    )

    refusal = build_readiness_failure(
        device_id="arm",
        channel_id="joint1",
        unmet=[{"interlock_id": "homed", "channel_id": "homed", "value": True}],
    )
    compact = ToolEvidenceBuilder().build("hw_actuate", {}, refusal)
    assert compact["failure_class"] == "device_not_ready"
    assert is_permission_hard_stop_payload(compact)

    messages = [{"role": "tool", "content": json.dumps(compact)}]
    recovery = _last_tool_failures_recovery_message(messages, include_generic=False)
    assert recovery.startswith("arm.joint1 is not ready to command")


# ── failure visibility: stdout/stderr survive compaction; shell_run sets error ──

def test_compact_error_preserves_shell_output() -> None:
    """A failed shell result must keep stderr (the traceback) + returncode so the
    agent can diagnose the cause instead of seeing a bare 'unknown error'."""
    from leapflow.engine.context.context_control import ToolEvidenceBuilder
    builder = ToolEvidenceBuilder()
    failed = {
        "ok": False,
        "returncode": 1,
        "stdout": "partial output",
        "stderr": "Traceback (most recent call last):\n  ...\nModuleNotFoundError: No module named 'yfinance'",
        "error": "ModuleNotFoundError: No module named 'yfinance'",
    }
    compact = builder.build("shell_run", {}, failed)
    assert compact["ok"] is False and compact["returncode"] == 1
    assert "ModuleNotFoundError" in compact["stderr"]   # traceback preserved
    assert "yfinance" in compact["error"]


def test_compact_error_preserves_stderr_without_error_field() -> None:
    from leapflow.engine.context.context_control import ToolEvidenceBuilder
    builder = ToolEvidenceBuilder()
    result = {"ok": False, "returncode": 2, "stdout": "", "stderr": "boom: the real error"}
    compact = builder.build("shell_run", {}, result)
    assert "boom: the real error" in compact["stderr"] and compact["returncode"] == 2


def test_shell_run_populates_error_on_failure() -> None:
    import os

    from leapflow.tools.shell_tools import shell_run
    # cmd.exe (the Windows shell backend) has no ';' separator; '&&' works on both.
    joiner = "&&" if os.name == "nt" else ";"
    result = asyncio.run(shell_run({"command": f"echo BOOM_ERR 1>&2 {joiner} exit 2"}))
    assert result["ok"] is False and result["returncode"] == 2
    assert "BOOM_ERR" in result["error"] and "BOOM_ERR" in result["stderr"]
    assert result["failure_code"] == "shell_nonzero_exit"
    assert result["retryable"] is False
    assert "change the command" in result["recovery_hint"]


def test_shell_run_classifies_io_exit_251_without_overgeneralizing() -> None:
    from leapflow.tools.shell_tools import _classify_nonzero_shell_exit

    assert _classify_nonzero_shell_exit(251, "Error opening input files: Input/output error") == (
        "environment_unavailable",
        "shell_io_failure",
    )
    assert _classify_nonzero_shell_exit(251, "application-defined failure") == (
        "shell_command_failed",
        "shell_nonzero_exit",
    )


def test_shell_run_missing_command_has_stable_failure_contract() -> None:
    from leapflow.tools.shell_tools import shell_run

    result = asyncio.run(shell_run({}))
    assert result["ok"] is False
    assert result["failure_code"] == "shell_command_required"
    assert result["failure_class"] == "invalid_request"
    assert result["retryable"] is False and result["returncode"] is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell pipeline")
def test_shell_run_finds_runtime_scripts_without_activating_environment(tmp_path, monkeypatch) -> None:
    from leapflow.tools import shell_tools

    scripts = tmp_path / "bin"
    scripts.mkdir()
    probe = scripts / "runtime_probe"
    probe.write_text("#!/bin/sh\nprintf 'runtime-help\\n'\n", encoding="utf-8")
    probe.chmod(0o755)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(shell_tools.sysconfig, "get_path", lambda name: str(scripts))

    result = asyncio.run(shell_tools.shell_run({
        "command": "which runtime_probe && runtime_probe --help 2>&1 | head -40",
    }))

    assert result["ok"] is True, result
    assert str(probe) in result["stdout"]
    assert "runtime-help" in result["stdout"]
    assert os.environ["PATH"] == "/usr/bin:/bin"


def test_shell_child_path_preserves_inherited_environment(monkeypatch) -> None:
    from leapflow.tools.shell_tools import _shell_environment

    monkeypatch.setenv("SHELL_TEST_MARKER", "inherited")
    inherited = dict(os.environ)
    env = _shell_environment()
    assert env["SHELL_TEST_MARKER"] == "inherited"
    assert os.environ == inherited
    assert env["PATH"].endswith(inherited["PATH"])
    monkeypatch.setenv("PATH", env["PATH"])
    assert _shell_environment()["PATH"] == env["PATH"]


@pytest.mark.parametrize("command,cwd,code", [
    ("", None, "shell_command_required"),
    ("echo ok", "absent", "shell_invalid_cwd"),
    ("sudo echo ok", None, "approval_denied"),
    ("reboot", None, "shell_command_blocked"),
])
def test_shell_pre_execution_failure_has_no_effect(command, cwd, code, tmp_path, monkeypatch) -> None:
    from leapflow.engine.recovery.failure_envelope import SideEffectState
    from leapflow.engine.recovery.recovery_coordinator import RecoveryCoordinator
    from leapflow.engine.recovery.strategies import default_strategies
    from leapflow.engine.recovery.unified_classifier import UnifiedErrorClassifier
    from leapflow.plugins.tool_plugins.shell_terminal import ShellTerminalPlugin
    from leapflow.tools import shell_tools

    monkeypatch.setattr(shell_tools, "_approval_gate", None)
    params = {"command": command}
    if cwd:
        params["cwd"] = str(tmp_path / cwd)
    result = asyncio.run(shell_tools.shell_run(params))
    assert result["failure_code"] == code
    assert result["side_effect_state"] == "none"
    spec = next(tool for tool in ShellTerminalPlugin().tools if tool.name == "shell_run")
    envelope = UnifiedErrorClassifier().classify_tool_result(
        result, tool_name=spec.name, execution_policy=spec.execution_policy)
    assert envelope.side_effect_state is SideEffectState.NONE
    decision = RecoveryCoordinator(strategies=default_strategies()).evaluate(envelope)
    assert decision.strategy_key != "<side_effect_gated>"
    if code in {"shell_command_required", "shell_invalid_cwd"}:
        assert not decision.is_terminal
    else:
        assert decision.is_terminal


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell command sequence")
def test_shell_mutation_then_nonzero_remains_effect_gated(tmp_path) -> None:
    from leapflow.engine.recovery.failure_envelope import SideEffectState
    from leapflow.engine.recovery.recovery_coordinator import RecoveryCoordinator
    from leapflow.engine.recovery.unified_classifier import UnifiedErrorClassifier
    from leapflow.tools.shell_tools import shell_run

    result = asyncio.run(shell_run({"command": "printf changed > effect.txt; exit 1", "cwd": str(tmp_path)}))
    assert (tmp_path / "effect.txt").read_text() == "changed"
    assert result["side_effect_state"] == "unknown"
    envelope = UnifiedErrorClassifier().classify_tool_result(
        result, tool_name="shell_run", execution_policy="external_side_effect")
    assert envelope.side_effect_state is SideEffectState.UNKNOWN
    assert RecoveryCoordinator().evaluate(envelope).strategy_key == "<side_effect_gated>"


@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("error_type", [OSError, FileNotFoundError])
def test_shell_launch_error_distinguishes_started_process(started, error_type, monkeypatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from leapflow.tools import shell_tools

    process = SimpleNamespace(pid=os.getpid(), communicate=AsyncMock(side_effect=error_type("read failed")))
    monkeypatch.setattr(shell_tools, "ProcessGroup", lambda: SimpleNamespace(attach=lambda pid: None))
    spawn = AsyncMock(return_value=process) if started else AsyncMock(side_effect=error_type("spawn failed"))
    monkeypatch.setattr(shell_tools.asyncio, "create_subprocess_shell", spawn)
    result = asyncio.run(shell_tools.shell_run({"command": "echo ok"}))
    assert result["failure_code"] == ("shell_invalid_cwd" if error_type is FileNotFoundError else "shell_execution_failed")
    assert result["side_effect_state"] == ("unknown" if started else "none")


def test_shell_timeout_keeps_uncertain_effect_and_kills_process(monkeypatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from leapflow.tools import shell_tools

    process = SimpleNamespace(pid=os.getpid(), communicate=AsyncMock(side_effect=asyncio.TimeoutError), kill=Mock())
    group = SimpleNamespace(attach=Mock(), terminate=Mock(return_value=False))
    monkeypatch.setattr(shell_tools, "ProcessGroup", lambda: group)
    monkeypatch.setattr(shell_tools.asyncio, "create_subprocess_shell", AsyncMock(return_value=process))
    result = asyncio.run(shell_tools.shell_run({"command": "echo ok"}))
    assert result["failure_code"] == "shell_timeout"
    assert result["side_effect_state"] == "unknown"
    group.terminate.assert_called_once()
    process.kill.assert_called_once()


@pytest.mark.skipif(os.name == "nt", reason="POSIX tilde expansion")
@pytest.mark.parametrize("command", [
    "printf '%s\\n' ~141.7)",
    "printf 'ok\\n' # ink would be ~141.7)",
    "python3 - <<'EOF'\n# ink would be ~141.7)\nprint('calculation-ok')\nEOF",
])
def test_shell_literal_tilde_does_not_require_a_user_home(command, tmp_path) -> None:
    from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context
    from leapflow.tools.shell_tools import _command_workspace_escape_path

    token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(tmp_path)))
    try:
        assert _command_workspace_escape_path(command) is None
    finally:
        reset_tool_context(token)


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell heredoc")
def test_shell_heredoc_comment_executes_through_real_approval(tmp_path, monkeypatch) -> None:
    from leapflow.security.orchestrator import ApprovalOrchestrator
    from leapflow.tools import shell_tools
    from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context
    from test_approval_layer import _Gate
    from leapflow.security.approval import ApprovalDecision

    gate = _Gate(ApprovalDecision.ALLOW_ONCE)
    monkeypatch.setattr(shell_tools, "_approval_gate", ApprovalOrchestrator(gate))
    token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(tmp_path), session_id="own"))
    try:
        result = asyncio.run(shell_tools.shell_run({
            "command": "python3 <<'EOF'\n# ink would be ~141.7)\nprint('calculation-ok')\nEOF",
        }))
        assert result["ok"] is True, result
        assert "calculation-ok" in result["stdout"]
        assert len(gate.requests) == 1
    finally:
        reset_tool_context(token)


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell tilde expansion")
def test_shell_tilde_expansion_keeps_workspace_escape_checks(tmp_path, monkeypatch) -> None:
    from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context
    from leapflow.tools.shell_tools import _command_workspace_escape_path

    workspace = tmp_path / "work"
    workspace.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "outside"))
    token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(workspace)))
    try:
        assert _command_workspace_escape_path("cat ~/secret.txt") == tmp_path / "outside" / "secret.txt"
        # Unknown users stay literal, but their relative traversal is still scoped.
        assert _command_workspace_escape_path("cat ~141.7/../../secret.txt") == tmp_path / "secret.txt"
    finally:
        reset_tool_context(token)


def test_shell_unresolvable_cwd_returns_pre_execution_evidence(tmp_path) -> None:
    from leapflow.engine.recovery.failure_envelope import SideEffectState
    from leapflow.engine.recovery.recovery_coordinator import RecoveryCoordinator
    from leapflow.engine.recovery.strategies import default_strategies
    from leapflow.engine.recovery.unified_classifier import UnifiedErrorClassifier
    from leapflow.tools.shell_tools import shell_run

    result = asyncio.run(shell_run({"command": "echo ok", "cwd": "~141.7/absent"}))
    assert result["ok"] is False and result["failure_code"] == "shell_invalid_cwd"
    assert result["side_effect_state"] == "none"
    envelope = UnifiedErrorClassifier().classify_tool_result(
        result, tool_name="shell_run", execution_policy="external_side_effect")
    assert envelope.side_effect_state is SideEffectState.NONE
    assert not RecoveryCoordinator(strategies=default_strategies()).evaluate(envelope).is_terminal


def test_shell_path_resolution_failure_does_not_dispatch(tmp_path, monkeypatch) -> None:
    from unittest.mock import AsyncMock
    from leapflow.tools import shell_tools
    from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context

    expanduser = os.path.expanduser

    def unavailable_home(path):
        if path == "~unavailable/file":
            raise OSError("Home lookup unavailable")
        return expanduser(path)

    spawn = AsyncMock()
    monkeypatch.setattr(shell_tools.asyncio, "create_subprocess_shell", spawn)
    token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(tmp_path)))
    monkeypatch.setattr(os.path, "expanduser", unavailable_home)
    try:
        result = asyncio.run(shell_tools.shell_run({"command": "cat ~unavailable/file"}))
        assert result["failure_code"] == "shell_invalid_path"
        assert result["side_effect_state"] == "none"
        assert "No command was started" in result["recovery_hint"]
        spawn.assert_not_called()
    finally:
        reset_tool_context(token)


def test_shell_run_success_has_no_error_field() -> None:
    from leapflow.tools.shell_tools import shell_run
    result = asyncio.run(shell_run({"command": "echo ok"}))
    assert result["ok"] is True and "error" not in result and "ok" in result["stdout"]


def test_shell_run_emits_safe_audit_digests() -> None:
    from leapflow.tools.shell_tools import shell_run

    command = "echo audit-output"
    result = asyncio.run(shell_run({"command": command}))
    assert result["ok"] is True
    assert len(result["command_digest"]) == 64
    assert len(result["stdout_sha256"]) == 64
    assert len(result["stderr_sha256"]) == 64
    assert result["audit_returncode"] == 0
    assert result["command_digest"] != command


def test_workspace_context_resolves_relative_paths_and_blocks_cross_workspace(tmp_path) -> None:
    from leapflow.tools.execution_context import (
        ToolExecutionContext,
        reset_tool_context,
        set_tool_context,
    )
    from leapflow.tools.file_operations import code_search, file_read
    from leapflow.tools.repo_map import repo_map
    from leapflow.tools.shell_tools import shell_run

    workspace = tmp_path / "work"
    other = tmp_path / "other"
    workspace.mkdir()
    other.mkdir()
    (workspace / "alpha.txt").write_text("needle in workspace", encoding="utf-8")
    (other / "secret.txt").write_text("needle outside", encoding="utf-8")

    token = set_tool_context(
        ToolExecutionContext.from_strings(
            workspace_root=str(workspace),
            session_id="sess-work",
            task_id="turn-test",
        )
    )
    try:
        read_result = asyncio.run(file_read({"path": "alpha.txt"}))
        assert read_result["ok"] is True
        assert read_result["path"] == str((workspace / "alpha.txt").resolve())

        search_result = asyncio.run(code_search({"pattern": "needle", "path": "."}))
        assert search_result["ok"] is True
        assert search_result["path"] == str(workspace.resolve())
        assert search_result["match_count"] == 1

        repo_result = asyncio.run(repo_map({"path": "."}))
        assert repo_result["ok"] is True
        assert repo_result["root"] == str(workspace.resolve())

        pwd_command = "echo %CD%" if os.name == "nt" else "pwd"
        shell_result = asyncio.run(shell_run({"command": pwd_command}))
        assert shell_result["ok"] is True, shell_result
        assert shell_result["cwd"] == str(workspace.resolve())

        blocked = asyncio.run(file_read({"path": str(other / "secret.txt")}))
        assert blocked["ok"] is False
        assert blocked["error_type"] == "outside_workspace"
        assert blocked["workspace_root"] == str(workspace.resolve())

        blocked_shell = asyncio.run(shell_run({"command": f"cat {other / 'secret.txt'}"}))
        assert blocked_shell["ok"] is False
        assert blocked_shell["error_type"] == "outside_workspace"
        assert blocked_shell["workspace_root"] == str(workspace.resolve())
        assert blocked_shell["side_effect_state"] == "none"
    finally:
        reset_tool_context(token)


def test_shell_gate_blocks_expanded_and_relative_escapes(tmp_path, monkeypatch) -> None:
    """The gate must judge the resolved target, not how the operand is spelled.

    A guard that only inspects literal ``/``/``~`` operands passes ``$HOME/...``
    and ``../../..`` straight through, so the same file is reachable by choosing
    a different spelling and the workspace boundary stops being a boundary.
    """
    import os

    from leapflow.tools.execution_context import (
        ToolExecutionContext,
        reset_tool_context,
        set_tool_context,
    )
    from leapflow.tools.shell_tools import shell_run

    workspace = tmp_path / "work"
    other = tmp_path / "other"
    workspace.mkdir()
    (workspace / "sub").mkdir()
    other.mkdir()
    (workspace / "alpha.txt").write_text("inside", encoding="utf-8")
    (other / "secret.txt").write_text("outside", encoding="utf-8")
    monkeypatch.setenv("LEAP_TEST_OUTSIDE", str(other))

    token = set_tool_context(
        ToolExecutionContext.from_strings(workspace_root=str(workspace), session_id="sess-gate")
    )
    try:
        for command in (
            "cat $LEAP_TEST_OUTSIDE/secret.txt",
            "cat ${LEAP_TEST_OUTSIDE}/secret.txt",
            "cat ../other/secret.txt",
            "cat --file=$LEAP_TEST_OUTSIDE/secret.txt",
            "cd $LEAP_TEST_OUTSIDE && cat secret.txt",
        ):
            result = asyncio.run(shell_run({"command": command}))
            assert result["ok"] is False, command
            assert result["error_type"] == "outside_workspace", command
            assert result["resolved_path"].startswith(str(other.resolve())), command
            assert result["side_effect_state"] == "none", command

        # Traversal that stays inside must still run: the gate judges the resolved
        # target, so `sub/../alpha.txt` is an ordinary in-workspace read, and the
        # content must come back. On Windows no cmd-era builtin reads a '..'
        # operand (Git's MSYS cat falls back to stdin and hangs, cmd's `type`
        # rejects the path), so the read goes through PowerShell's Get-Content —
        # as a command argument; the shell backend stays cmd.
        if os.name == "nt":
            command = 'powershell -NoProfile -Command "Get-Content sub/../alpha.txt"'
        else:
            command = "cat sub/../alpha.txt"
        inside = asyncio.run(shell_run({"command": command}))
        assert inside["ok"] is True
        assert inside["stdout"].strip() == "inside"
    finally:
        reset_tool_context(token)


def test_shell_gate_allows_search_list_variables(tmp_path, monkeypatch) -> None:
    """Expanding a variable must not turn ordinary commands into refusals.

    ``$PATH`` expands to an ``os.pathsep``-joined list that begins with ``/`` but
    names no file. Treating that as a path operand blocked ``echo $PATH`` and
    ``PATH=$PATH:./bin npm test``, which have nothing to do with the workspace
    boundary.
    """
    from leapflow.tools.execution_context import (
        ToolExecutionContext,
        reset_tool_context,
        set_tool_context,
    )
    from leapflow.tools.shell_tools import _command_workspace_escape_path

    workspace = tmp_path / "work"
    workspace.mkdir()
    monkeypatch.setenv("PATH", "/usr/local/bin:/usr/bin:/bin")
    monkeypatch.setenv("LEAP_TEST_HOME", str(tmp_path / "outside"))

    token = set_tool_context(
        ToolExecutionContext.from_strings(workspace_root=str(workspace), session_id="sess-list")
    )
    try:
        for command in (
            "echo $PATH",
            "export PATH=$PATH:/usr/local/bin && make",
            "PATH=$PATH:./node_modules/.bin npm test",
        ):
            assert _command_workspace_escape_path(command, cwd=workspace) is None, command

        # A single-path variable must still be detected as an escape target.
        blocked = _command_workspace_escape_path("cat $LEAP_TEST_HOME/secret", cwd=workspace)
        assert blocked == (tmp_path / "outside" / "secret").resolve()
    finally:
        reset_tool_context(token)


def test_shell_gate_redirects_leapflow_config_targets(tmp_path) -> None:
    """Refusing a config path must name the capability that serves the goal.

    Without the redirect the model only learns "not here" and moves the same
    probe to another spelling, which is the loop the config tools exist to end.

    Detection and refusal are now separate steps — the shell gate reports the
    escaping path and the shared refusal builder carries the hint — so both are
    asserted here.
    """
    from leapflow.config import get_settings
    from leapflow.tools.execution_context import (
        ToolExecutionContext,
        reset_tool_context,
        set_tool_context,
        workspace_scope_refusal,
    )
    from leapflow.tools.shell_tools import _command_workspace_escape_path

    workspace = tmp_path / "work"
    workspace.mkdir()
    config_path = get_settings().layout.global_config_dir / "user.yaml"

    token = set_tool_context(
        ToolExecutionContext.from_strings(workspace_root=str(workspace), session_id="sess-hint")
    )
    try:
        escaping = _command_workspace_escape_path(f"cat {config_path}", cwd=workspace)
        assert escaping == config_path.resolve()
        error = workspace_scope_refusal(escaping, operation="shell_run command")
    finally:
        reset_tool_context(token)

    assert error is not None
    assert error["error_type"] == "outside_workspace"
    assert "config_get" in error["error"]
    assert "Approval is required" in error["error"]
