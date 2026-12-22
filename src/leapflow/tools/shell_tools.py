# Copyright (c) Alibaba, Inc. and its affiliates.
"""Shell command execution with timeout, safety, and output redaction.

All handlers follow the unified tool convention: receive params dict, return result dict.
Safety layers:
1. Hardline block: always-blocked destructive patterns (rm -rf /, fork bomb, etc.)
2. Dangerous detection: patterns requiring user confirmation (sudo, chmod, etc.)
3. Output redaction: secrets stripped from stdout/stderr before returning to LLM
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional, Protocol, runtime_checkable

from leapflow.tools.execution_context import (
    current_tool_context,
    is_within_allowed_roots,
    require_workspace_access,
    resolve_workspace_path,
)
from leapflow.utils.process_group import ProcessGroup
from leapflow.utils.shell_lex import split_args

logger = logging.getLogger(__name__)


# Raw capture ceilings. These bound what the tool returns before the context
# layers (evidence builder, result budget, trim) decide how much reaches the
# model. Build and test logs routinely exceed 10K, and truncating there dropped
# the tail — which is where the actual failure usually is.
_MAX_STDOUT = 40_000
_MAX_STDERR = 20_000
_DEFAULT_TIMEOUT = 30.0
# Internal ceiling for the shell process timeout. Raised from the original
# hard-coded 120 s; injectable at startup via set_max_shell_timeout so
# long-running builds and tests are no longer unconditionally killed.
_max_shell_timeout_s: float = 300.0

# ``251`` alone is not meaningful across all commands. The I/O markers make the
# classification specific to the observed infrastructure failure instead of
# turning every command that happens to reuse that exit code into a terminal
# environment incident.
_SHELL_IO_ERROR_MARKERS: FrozenSet[str] = frozenset({
    "input/output error",
    "i/o error",
    "errno 5",
})
_SHELL_SYNTAX_ERROR_MARKERS: FrozenSet[str] = frozenset({
    "syntax error",
    "unexpected token",
    "unterminated",
    "unmatched ",
})
_SHELL_COMMAND_NOT_FOUND_MARKERS: FrozenSet[str] = frozenset({
    "command not found",
    "not recognized as an internal or external command",
    "no such file or directory",
})


def _shell_failure_result(
    *,
    error: str,
    failure_class: str,
    failure_code: str,
    retryable: bool,
    side_effect_state: str,
    returncode: int | None = None,
    stdout: str = "",
    stderr: str = "",
    cwd: str | None = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a failure contract with explicit evidence about this attempt's effects."""
    result: Dict[str, Any] = {
        "ok": False,
        "error": error,
        "failure_class": failure_class,
        "failure_code": failure_code,
        "retryable": retryable,
        "side_effect_state": side_effect_state,
        "returncode": returncode,
        "stdout": stdout,
        "stderr": stderr,
        "cwd": cwd,
    }
    if extra:
        result.update(extra)
    return result


def _annotate_shell_refusal(
    refusal: Dict[str, Any], *, failure_class: str, failure_code: str
) -> Dict[str, Any]:
    """Preserve a gate's diagnostic fields while applying shell failure semantics."""
    return {
        **refusal,
        "ok": False,
        "failure_class": failure_class,
        "failure_code": failure_code,
        "retryable": False,
        "side_effect_state": "none",
        "returncode": refusal.get("returncode"),
    }


def _classify_nonzero_shell_exit(returncode: int | None, detail: str) -> tuple[str, str]:
    """Classify a completed non-zero process without relying on its raw message."""
    normalized = detail.lower()
    if returncode == 251 and any(marker in normalized for marker in _SHELL_IO_ERROR_MARKERS):
        return "environment_unavailable", "shell_io_failure"
    if any(marker in normalized for marker in _SHELL_SYNTAX_ERROR_MARKERS):
        return "invalid_command", "shell_syntax_error"
    if returncode == 127 or any(marker in normalized for marker in _SHELL_COMMAND_NOT_FOUND_MARKERS):
        return "invalid_command", "shell_command_not_found"
    return "shell_command_failed", "shell_nonzero_exit"


def _shell_audit_metadata(
    command: str, *, stdout: str = "", stderr: str = "", returncode: int | None = None
) -> Dict[str, Any]:
    """Return safe shell audit fields without persisting command or output text."""
    def digest(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()

    return {
        "command_digest": digest(command),
        "stdout_sha256": digest(stdout),
        "stderr_sha256": digest(stderr),
        "audit_returncode": returncode,
    }


def set_max_shell_timeout(seconds: float) -> None:
    """Set the maximum shell-process timeout (clamping ceiling, not the default).

    Called at engine / application startup from settings so operators can
    tune the ceiling without touching source code.
    """
    global _max_shell_timeout_s
    _max_shell_timeout_s = max(10.0, float(seconds))


@runtime_checkable
class CommandApprovalGate(Protocol):
    """Protocol for command approval (injectable, no hardcoded behavior)."""

    async def check(self, command: str) -> bool:
        """Return True if the command is approved, False to block."""
        ...


@runtime_checkable
class ActionApprovalEvaluator(Protocol):
    """Protocol for structured action approval evaluators."""

    async def evaluate(self, action: Any) -> Any:
        """Return an approval result for a structured action."""
        ...


# Hardline blocks: NEVER bypassed regardless of approval
_HARDLINE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\brm\s+.*-[^\s]*r[^\s]*f|\brm\s+.*-[^\s]*f[^\s]*r", re.IGNORECASE),
    re.compile(r"\brm\s+-rf\s+/\s*$", re.IGNORECASE),
    re.compile(r"\bmkfs\b", re.IGNORECASE),
    re.compile(r"\bdd\s+.*of=/dev/", re.IGNORECASE),
    re.compile(r":()\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),  # fork bomb
    re.compile(r"\b>\.?/dev/[sh]d[a-z]", re.IGNORECASE),
    re.compile(r"\bshutdown\b|\breboot\b|\bhalt\b|\bpoweroff\b", re.IGNORECASE),
]

# Dangerous patterns: blocked by default, approvable via CommandApprovalGate
_DANGEROUS_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bsudo\b", re.IGNORECASE),
    re.compile(r"\bchmod\s+[0-7]*7[0-7]*\b", re.IGNORECASE),
    re.compile(r"\bchown\b", re.IGNORECASE),
    re.compile(r"\bcurl\b.*\|\s*(ba)?sh", re.IGNORECASE),
    re.compile(r"\bwget\b.*\|\s*(ba)?sh", re.IGNORECASE),
    re.compile(r"\b(?:python[23]?|perl|ruby|node|bash|sh|zsh|ksh)\s+<<", re.IGNORECASE),
    re.compile(r"\b(pip|npm|brew)\s+install\b", re.IGNORECASE),
    re.compile(r"\bgit\s+push\s+.*--force\b", re.IGNORECASE),
    re.compile(r"\brm\s+-r\b", re.IGNORECASE),
    re.compile(r"\bkill\s+-9\b", re.IGNORECASE),
    re.compile(r"\biptables\b|\bnft\b", re.IGNORECASE),
    re.compile(r"\bsystemctl\s+(stop|disable|mask)\b", re.IGNORECASE),
]

# CWD paths that should never be used for shell execution
_BLOCKED_CWD_PREFIXES: FrozenSet[str] = frozenset({
    "/System", "/usr", "/bin", "/sbin", "/var/root",
})

# Commands that stop the leapd hosting this turn. The turn runs inside that
# process, so a restart issued from here (even detached via nohup/disown) tears
# the turn down mid-flight and the client sees an unexplained disconnect. Not
# approvable: the only safe executor of a daemon restart is the user, after the
# turn. ``leap daemon stop|restart`` itself also refuses via the inherited
# LEAPFLOW_HOST_DAEMON_PID marker; this is the defense in depth that also
# covers direct signals.
_LEAPD_PROCESS = r"(?:leapd\b|daemon\s+serve\b)"
_SELF_TERMINATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bleap\s+daemon\s+(?:stop|restart)\b", re.IGNORECASE),
    re.compile(rf"\b(?:pkill|killall)\b[^\n;&|]*{_LEAPD_PROCESS}", re.IGNORECASE),
    re.compile(
        rf"\bkill\b[^\n;&|]*(?:\$\(|`)[^)`]*(?:{_LEAPD_PROCESS}|leapd\.pid)",
        re.IGNORECASE,
    ),
]
_KILL_OPERANDS = re.compile(r"\bkill\b((?:\s+-?[\w-]+)+)")
_SELF_TERMINATION_NEXT_STEP = (
    "Do not stop or restart leapd from inside a turn: this turn runs in that process. "
    "For an unreachable fleet node call hw_fleet_reconnect (registration is also "
    "retried automatically). For a restart-required setting, finish the turn and tell "
    "the user to run `leap daemon restart` themselves."
)


def _host_daemon_pids() -> set[str]:
    pids = {str(os.getpid())}
    marker = os.environ.get("LEAPFLOW_HOST_DAEMON_PID", "").strip()
    if marker:
        pids.add(marker)
    return pids


def _is_self_termination(command: str) -> bool:
    """Return whether ``command`` would stop the leapd that runs this turn."""
    if any(p.search(command) for p in _SELF_TERMINATION_PATTERNS):
        return True
    # Expand only this protected marker, never arbitrary shell text or substitutions.
    marker = os.environ.get("LEAPFLOW_HOST_DAEMON_PID", str(os.getpid()))
    target_text = re.sub(r"\$\{LEAPFLOW_HOST_DAEMON_PID\}|\$LEAPFLOW_HOST_DAEMON_PID\b", marker, command)
    target_text = target_text.replace('"', "").replace("'", "")
    pids = _host_daemon_pids()
    for match in _KILL_OPERANDS.finditer(target_text):
        tokens = match.group(1).split()
        if "-0" in tokens:  # liveness probe, sends no signal
            continue
        if any(token in pids for token in tokens):
            return True
    return False


# Module-level approval gate (injected by orchestrator; None = auto-deny dangerous)
_approval_gate: CommandApprovalGate | None = None


def set_approval_gate(gate: CommandApprovalGate | None) -> None:
    """Install a command approval gate for dangerous-command review."""
    global _approval_gate
    _approval_gate = gate


def _is_hardline_blocked(command: str) -> bool:
    return any(p.search(command) for p in _HARDLINE_PATTERNS)


def _is_dangerous(command: str) -> bool:
    return any(p.search(command) for p in _DANGEROUS_PATTERNS)


def _is_cwd_blocked(cwd: str | None) -> bool:
    if not cwd:
        return False
    resolved = os.path.realpath(os.path.expanduser(cwd))
    return any(resolved.startswith(prefix) for prefix in _BLOCKED_CWD_PREFIXES)


async def _approve_command(command: str, cwd: str | None) -> tuple[bool, str]:
    if _approval_gate is None:
        return False, "Dangerous command blocked (no approval gate configured)"
    try:
        if isinstance(_approval_gate, ActionApprovalEvaluator):
            from leapflow.security.actions import ActionDescriptor

            result = await _approval_gate.evaluate(ActionDescriptor.shell(command, cwd=cwd))
            if getattr(result, "approved", False):
                return True, ""
            message = str(getattr(result, "denial_message", "") or "Dangerous command requires approval (denied)")
            return False, message
        approved = await _approval_gate.check(command)
        return approved, "" if approved else "Dangerous command requires approval (denied)"
    except Exception:
        logger.debug("shell approval check failed", exc_info=True)
        return False, "Dangerous command requires approval (denied)"


def _expand_operand(token: str) -> str:
    """Return the inspectable path operand carried by a shell token.

    Strips a leading ``--flag=`` and expands variable references, because the
    shell expands them at execution time: ``$HOME/x`` and ``/Users/me/x`` reach
    the same file, so a gate comparing raw text would guard the spelling rather
    than the target. Unset variables are left literal by ``expandvars`` and then
    fail the prefix/traversal tests below, which is the safe direction.

    Expansions that are not a single filesystem operand are discarded: a variable
    holding a search list (``$PATH``) expands to ``os.pathsep``-joined entries
    that begin with ``/`` but name no file, so treating it as a path would block
    ordinary commands like ``echo $PATH`` or ``PATH=$PATH:./bin npm test``. On
    Windows, mixed-shell environments (MSYS/git-bash) join the same list with
    ``:``, so both separators disqualify — except a drive-letter colon.
    """
    candidate = token.split("=", 1)[-1]
    if "$" not in candidate:
        return candidate
    expanded = os.path.expandvars(candidate)
    body = expanded[2:] if len(expanded) >= 2 and expanded[1] == ":" else expanded
    if os.pathsep in body or ":" in body or any(char.isspace() for char in expanded):
        return ""
    return expanded


def _has_parent_traversal(operand: str) -> bool:
    """Return whether a relative operand walks upward out of its base directory."""
    return ".." in Path(operand).parts


# Drive-letter operands (``C:\...`` / ``C:/...``) address files exactly like
# POSIX ``/...`` ones; without this the gate never inspects them on Windows.
_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")


def _command_workspace_escape_path(command: str, cwd: Path | None = None) -> Path | None:
    """Return the first path operand that resolves outside the workspace.

    Detection only — the caller routes the result through
    ``require_workspace_access`` so the operand is gated by the same
    check/bypass/approve sequence as every other path-oriented tool.

    Shell is intentionally a broad escape hatch, so this stays a conservative
    guard rather than a full shell parser. It does normalize what the shell
    itself would expand before deciding: variable references (``$HOME``,
    ``${HOME}``) and relative traversal (``../..``) address exactly the same
    files as an absolute path, so inspecting only literal ``/`` or ``~`` tokens
    would let a daemon-backed turn read another TUI's workspace through a
    different spelling.

    Command substitution (``$(...)``, backticks) and similar indirection remain
    out of reach by design; the hardline patterns, approval gate, and execution
    ledger are the defenses there.
    """
    ctx = current_tool_context()
    if ctx is None:
        return None
    base = cwd if cwd is not None else ctx.workspace_root
    try:
        tokens = split_args(command)
    except ValueError:
        tokens = command.split()
    for token in tokens:
        if token.startswith(("http://", "https://")):
            continue
        operand = _expand_operand(token)
        if not operand:
            continue
        # Shells leave an unknown ~user literal. Path.expanduser() raises instead,
        # so approximate values in script comments could fail before execution.
        expanded = Path(os.path.expanduser(operand))
        if expanded.is_absolute() or _WINDOWS_ABSOLUTE.match(operand):
            path = expanded
        elif operand.startswith("~") or _has_parent_traversal(operand):
            path = base / expanded
        else:
            continue
        resolved = path.resolve()
        if not is_within_allowed_roots(resolved, ctx):
            return resolved
    return None


def _shell_environment() -> dict[str, str]:
    """Expose this runtime's installed commands without mutating the host environment.

    Daemons launched by absolute Python paths need not inherit an activated
    environment. Derive its scripts directory from Python's installation scheme,
    preserving the remaining PATH and every other inherited environment value.
    """
    env = dict(os.environ)
    scripts = sysconfig.get_path("scripts")
    paths = env.get("PATH", os.defpath).split(os.pathsep)
    if scripts not in paths:
        paths.insert(0, scripts)
    env["PATH"] = os.pathsep.join(paths)
    return env


def _shell_path_failure(
    exc: OSError | ValueError | RuntimeError, *, failure_code: str, cwd: str | None = None,
) -> Dict[str, Any]:
    """A failed path check cannot have dispatched this shell command."""
    logger.warning("shell path resolution failed before execution", exc_info=True)
    return _shell_failure_result(
        error=str(exc), failure_class="invalid_request", failure_code=failure_code,
        retryable=False, side_effect_state="none", cwd=cwd,
        extra={"recovery_hint": "No command was started. Correct the path or use the active workspace."},
    )


async def shell_run(params: Dict[str, Any]) -> Dict[str, Any]:
    """Execute a shell command with timeout protection and safety layers."""
    command = params.get("command", "")
    raw_cwd = params.get("cwd") or None
    try:
        cwd_path = resolve_workspace_path(raw_cwd, default=".") if raw_cwd else None
    except (OSError, ValueError, RuntimeError) as exc:
        return _shell_path_failure(exc, failure_code="shell_invalid_cwd")
    if cwd_path is None:
        ctx = current_tool_context()
        cwd_path = ctx.workspace_root if ctx is not None else None
    cwd = str(cwd_path) if cwd_path is not None else None
    timeout = min(float(params.get("timeout", _DEFAULT_TIMEOUT)), _max_shell_timeout_s)

    if not isinstance(command, str) or not command.strip():
        return _shell_failure_result(
            error="Missing required parameter: command",
            failure_class="invalid_request",
            failure_code="shell_command_required",
            retryable=False,
            side_effect_state="none",
            cwd=cwd,
        )

    if _is_self_termination(command):
        return _shell_failure_result(
            error=(
                "Command blocked: it would stop the leapd process that is running this "
                "turn, terminating the turn mid-flight."
            ),
            failure_class="safety_policy",
            failure_code="self_termination_blocked",
            retryable=False,
            side_effect_state="none",
            cwd=cwd,
            extra={"next_step": _SELF_TERMINATION_NEXT_STEP},
        )

    if _is_hardline_blocked(command):
        return _shell_failure_result(
            error="Command blocked by safety policy (destructive pattern detected)",
            failure_class="safety_policy",
            failure_code="shell_command_blocked",
            retryable=False,
            side_effect_state="none",
            cwd=cwd,
        )

    if _is_cwd_blocked(cwd):
        return _shell_failure_result(
            error=f"Working directory blocked by safety policy: {cwd}",
            failure_class="safety_policy",
            failure_code="shell_cwd_blocked",
            retryable=False,
            side_effect_state="none",
            cwd=cwd,
        )

    if cwd_path is not None:
        scope_error = await require_workspace_access(
            cwd_path,
            operation="shell_run cwd",
            effect="execute",
            detail=command,
            metadata={"command": command},
        )
        if scope_error:
            return _annotate_shell_refusal(
                scope_error,
                failure_class="scope_denied",
                failure_code="workspace_access_denied",
            )

    try:
        escape_target = _command_workspace_escape_path(str(command), cwd=cwd_path)
    except (OSError, ValueError, RuntimeError) as exc:
        return _shell_path_failure(exc, failure_code="shell_invalid_path", cwd=cwd)
    if escape_target is not None:
        scope_error = await require_workspace_access(
            escape_target,
            operation="shell_run command",
            effect="execute",
            detail=command,
            metadata={"command": command},
        )
        if scope_error:
            return _annotate_shell_refusal(
                scope_error,
                failure_class="scope_denied",
                failure_code="workspace_access_denied",
            )

    if _is_dangerous(command):
        approved, message = await _approve_command(command, cwd)
        if not approved:
            return _shell_failure_result(
                error=message,
                failure_class="authorization",
                failure_code="approval_denied",
                retryable=False,
                side_effect_state="none",
                cwd=cwd,
            )

    group: Optional[ProcessGroup] = None
    proc: Any = None
    try:
        _popen_kwargs: Dict[str, Any] = {}
        if sys.platform == "win32":  # pragma: no cover - platform specific
            _popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            _popen_kwargs["start_new_session"] = True
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=_shell_environment(),
            **_popen_kwargs,
        )
        # Attach immediately so the shell's descendants inherit group membership
        # and a timeout can kill the whole tree, not just the shell itself.
        try:
            group = ProcessGroup()
            group.attach(proc.pid)
        except OSError:
            group = None
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(), timeout=timeout,
        )
        stdout_text = stdout_bytes.decode(errors="replace")[:_MAX_STDOUT]
        stderr_text = stderr_bytes.decode(errors="replace")[:_MAX_STDERR]

        # Redact secrets from output before returning to LLM
        try:
            from leapflow.security.redact import redact_sensitive_text
            stdout_text = redact_sensitive_text(stdout_text)
            stderr_text = redact_sensitive_text(stderr_text)
        except ImportError:
            pass

        result: Dict[str, Any] = {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": stdout_text,
            "stderr": stderr_text,
            "cwd": cwd,
            **_shell_audit_metadata(
                command,
                stdout=stdout_text,
                stderr=stderr_text,
                returncode=proc.returncode,
            ),
        }
        if proc.returncode != 0:
            # Surface a concrete error: the tail of stderr holds the real cause
            # (e.g. the last line of a Python traceback), so downstream never has
            # to fall back to a bare "unknown error".
            detail = stderr_text.strip() or stdout_text.strip()
            error = detail[-800:] if detail else f"Command failed with exit code {proc.returncode}"
            failure_class, failure_code = _classify_nonzero_shell_exit(proc.returncode, detail)
            return _shell_failure_result(
                error=error,
                failure_class=failure_class,
                failure_code=failure_code,
                retryable=False,
                side_effect_state="unknown",
                returncode=proc.returncode,
                stdout=stdout_text,
                stderr=stderr_text,
                cwd=cwd,
                extra={
                    **_shell_audit_metadata(
                        command,
                        stdout=stdout_text,
                        stderr=stderr_text,
                        returncode=proc.returncode,
                    ),
                    "recovery_hint": (
                        "Inspect the return code, stdout, and stderr, then change the command or use "
                        "another diagnostic; do not repeat the identical failed action."
                    ),
                },
            )
        return result
    except asyncio.TimeoutError:
        # Kill the whole tree: leaving the shell's children running would leak
        # the very work that timed out.
        from leapflow.daemon.lifecycle import DaemonSignal

        killed = group is not None and group.terminate(DaemonSignal.SIGKILL.value)
        if not killed and proc is not None:
            try:
                proc.kill()
            except (ProcessLookupError, OSError):
                pass
        return _shell_failure_result(
            error=f"Command timed out after {timeout}s",
            failure_class="execution_timeout",
            failure_code="shell_timeout",
            retryable=True,
            side_effect_state="unknown",
            cwd=cwd,
            extra=_shell_audit_metadata(command),
        )
    except (FileNotFoundError, NotADirectoryError) as exc:
        return _shell_failure_result(
            error=str(exc),
            failure_class="invalid_request",
            failure_code="shell_invalid_cwd",
            retryable=False,
            side_effect_state="none" if proc is None else "unknown",
            cwd=cwd,
            extra=_shell_audit_metadata(command),
        )
    except Exception as exc:
        logger.warning("shell execution failed", exc_info=True)
        return _shell_failure_result(
            error=str(exc),
            failure_class="shell_execution_error",
            failure_code="shell_execution_failed",
            retryable=False,
            side_effect_state="none" if proc is None else "unknown",
            cwd=cwd,
            extra=_shell_audit_metadata(command),
        )
