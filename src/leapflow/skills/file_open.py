# Copyright (c) Alibaba, Inc. and its affiliates.
"""Governed optional native-file dispatch; visible-window evidence remains separate."""
from __future__ import annotations

import asyncio
import hashlib
import math
import os
from dataclasses import replace
from typing import Any, Protocol, runtime_checkable

from leapflow.llm.services.protocol import ServiceError
from leapflow.security.actions import ActionDescriptor
from leapflow.security.path_sensitivity import classify_path_sensitivity
from leapflow.tools.execution_context import (
    check_current_execution, current_tool_context, note_cancellation,
    require_workspace_access, resolve_workspace_path,
)


@runtime_checkable
class FileOpeningPort(Protocol):
    """Optional capability, not an expansion of the published execution contract."""

    async def open_file(self, path: str, app_id: str = "") -> dict[str, Any]: ...


async def _consent(gate: Any, descriptor: ActionDescriptor) -> dict[str, Any] | None:
    context = current_tool_context()
    if context is not None and context.task_effect_guard is not None:
        refusal = context.task_effect_guard(descriptor)
        if refusal:
            return refusal
    try:
        decision = await gate.evaluate(descriptor)
    except Exception:
        return {"error": "Desktop approval failed; nothing was dispatched.",
                "failure_code": "approval_unavailable", "retryable": False}
    if not getattr(decision, "approved", False):
        return {"error": getattr(decision, "denial_message", "") or "Desktop consent denied.",
                "failure_code": "approval_denied", "retryable": False}
    check_current_execution()
    return None


async def open_local_file(execution: Any, params: dict[str, Any]) -> dict[str, Any]:
    """Validate capability, resource and consent before bounded OS dispatch."""
    result: dict[str, Any] = {"ok": False, "dispatched": False,
                             "visible_window_verified": False, "side_effect_state": "none"}
    if not isinstance(execution, FileOpeningPort):
        return {**result, "error": "This execution adapter has no native file-opening capability.",
                "failure_code": "file_open_unavailable", "retryable": False}
    raw, app_id = params.get("path"), params.get("app_id", "")
    if (not isinstance(raw, str) or not raw.strip() or not isinstance(app_id, str)
            or "\x00" in raw or "\x00" in app_id):
        return {**result, "error": "Supply a local file path and optional declared app_id.",
                "failure_code": "invalid_path", "retryable": False}
    dispatch_started = False
    try:
        context = current_tool_context()
        if context is None or not context.session_id:
            return {**result, "error": "Native file opening requires a workspace/session-bound caller.",
                    "failure_code": "missing_scope", "retryable": False}
        path = resolve_workspace_path(raw)
        if not path.is_file():
            return {**result, "error": "Local file does not exist or is not a regular file.",
                    "failure_code": "file_missing", "retryable": False}
        identity = path.stat()
        sensitivity = classify_path_sensitivity(path)
        # Binary-content refusal applies to text decoding, not native OS preview.
        if not sensitivity.readable and sensitivity.category != "binary_file":
            return {**result, "error": "This file is protected managed state.",
                    "failure_code": "path_blocked", "retryable": False}
        timeout = float(os.environ.get("LEAPFLOW_SHELL_TIMEOUT", "60.0"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Native dispatch requires a finite positive shell timeout")
        if app_id:
            apps = await asyncio.wait_for(execution.list_apps(), timeout)
            records = apps.get("apps") if isinstance(apps, dict) else None
            if not isinstance(records, list) or not any(
                    isinstance(app, dict) and app.get("bundle_id") == app_id for app in records):
                return {**result, "error": "Select an exact app_id from list_apps.",
                        "failure_code": "application_unavailable", "retryable": False}
        refusal = await require_workspace_access(path, operation="file_open", effect="read")
        if refusal is not None:
            return {**result, **refusal, "failure_code": "workspace_access_denied"}
        from leapflow.plugins import get_registry

        gate = context.orchestrator or get_registry().get_desktop_gate()
        if not callable(getattr(gate, "evaluate", None)):
            return {**result, "error": "Native file opening requires a working desktop approval gate.",
                    "failure_code": "approval_unavailable", "retryable": False}
        descriptor = replace(ActionDescriptor.platform_action("desktop", "file_open",
            {"path": str(path), "app_id": app_id}, metadata={"effect": "execute"}),
            resource=str(path), session_id=context.session_id)
        if sensitivity.requires_approval:
            refusal = await _consent(gate, replace(ActionDescriptor.file_read(
                str(path), mode="native_preview"), session_id=context.session_id))
            if refusal is not None:
                return {**result, **refusal}
        refusal = await _consent(gate, descriptor)
        if refusal is not None:
            return {**result, **refusal}
        current = path.stat()
        if resolve_workspace_path(raw) != path or (
                current.st_dev, current.st_ino, current.st_mtime_ns, current.st_size) != (
                identity.st_dev, identity.st_ino, identity.st_mtime_ns, identity.st_size):
            return {**result, "error": "File changed after approval; resolve and re-admit it.",
                    "failure_code": "path_changed", "retryable": False}
        check_current_execution()
        dispatch_started = True
        dispatched = await asyncio.wait_for(execution.open_file(str(path), app_id), timeout)
        if (not isinstance(dispatched, dict) or type(dispatched.get("ok")) is not bool
                or type(dispatched.get("dispatched")) is not bool
                or dispatched.get("side_effect_state") not in {"none", "partial", "unknown", "committed"}
                or dispatched["ok"] and (not dispatched["dispatched"]
                    or dispatched["side_effect_state"] != "committed")):
            return {**result, "error": "Native dispatch returned an invalid verdict; verify windows before retrying.",
                    "failure_code": "file_open_invalid_result", "retryable": False,
                    "side_effect_state": "unknown"}
        result.update(dispatched, path=str(path), visible_window_verified=False, retryable=False)
        if result["ok"]:
            identity_key = f"{path}:{app_id}:{identity.st_mtime_ns}:{identity.st_size}"
            result.update(
                opened_paths=[str(path)],
                task_progress={"key": hashlib.sha256(identity_key.encode()).hexdigest()},
                next_step=("Native file dispatch succeeded. Report it without claiming visible-window proof. "
                           "Do not reopen it or launch visual checks unless the user requested them; "
                           "continue only with other unfinished user-requested actions."),
            )
        check_current_execution()
        return result
    except asyncio.CancelledError:
        if dispatch_started:
            note_cancellation("Native file opening state: " + (
                result["side_effect_state"] if result["side_effect_state"] != "none" else "unknown"
            ) + "; verify windows before repeating it.")
        raise
    except ServiceError as error:
        state = error.failure.side_effect_state
        if state not in {"none", "partial", "unknown", "committed"} or dispatch_started and state == "none":
            state = "unknown"
        return {**result, "error": str(error), "failure_code": error.failure.code,
                "failure_class": error.failure.category, "failure_source": error.failure.source,
                "side_effect_state": state, "retryable": False}
    except (OSError, ValueError, RuntimeError, TimeoutError) as error:
        return {**result, "error": str(error), "failure_code": "file_open_failed", "retryable": False,
                "side_effect_state": "unknown" if dispatch_started else "none"}
