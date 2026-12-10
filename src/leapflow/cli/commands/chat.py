# Copyright (c) Alibaba, Inc. and its affiliates.
"""Chat subcommand — single-turn conversational mode with rich output."""

from __future__ import annotations

import asyncio
import logging
import sys
import uuid
from contextlib import aclosing
from pathlib import Path
from typing import TYPE_CHECKING, Any, AsyncIterator, Awaitable, Callable

from leapflow.cli.helpers import require_initialized

if TYPE_CHECKING:
    from leapflow.cli.context import Context
    from leapflow.daemon.client import DaemonClient


ApprovalResolver = Callable[[str, str], Awaitable[object]]
OutcomeResolver = Callable[[Any], Awaitable[object]]
logger = logging.getLogger(__name__)


def terminal_exit_code(status: str, task_status: str = "") -> int:
    """Transport completion is distinct from verified task success."""
    if status == "cancelled":
        return 130
    return 1 if status in ("failed", "refused") or task_status == "violated" else 0


async def render_chat_stream(
    events: AsyncIterator[object],
    approval_resolver: ApprovalResolver | None = None,
    outcome_resolver: OutcomeResolver | None = None,
) -> int:
    """Render a stream of engine events to the terminal."""
    from leapflow.cli.tui_app import detect_theme, LeapConsole, StreamRenderer

    theme = detect_theme()
    console = LeapConsole(theme)

    renderer = StreamRenderer(console)
    renderer.start()
    exit_code = 0

    try:
        async for event in events:
            if isinstance(event, str):
                renderer.feed(event)
            elif event.type == "chunk":
                renderer.feed(event.content)
            elif event.type == "thinking":
                renderer.feed_thinking(event.content)
            elif event.type == "tool_start":
                renderer.tool_started(event.content, metadata=event.metadata)
            elif event.type == "tool_complete":
                renderer.tool_finished(event.content, metadata=event.metadata)
            elif event.type == "final":
                # The authoritative final includes postcondition/terminal notices
                # which may not have appeared in token chunks.
                renderer.set_final_response(event.content)
                metadata = event.metadata or {}
                exit_code = exit_code or terminal_exit_code(str(metadata.get("terminal_status", "")),
                    str(metadata.get("task_status", "")))
            elif event.type == "error":
                renderer.feed(event.content)
                exit_code = 130 if (event.metadata or {}).get("cancelled") else 1
            elif event.type == "approval_request":
                await _handle_approval_event(event, approval_resolver)
            elif event.type == "outcome_request" and outcome_resolver is not None:
                await outcome_resolver(event)
    finally:
        renderer.finish()

    return exit_code


async def _handle_approval_event(event: Any, approval_resolver: ApprovalResolver | None) -> None:
    if approval_resolver is None:
        return
    from leapflow.cli.approval_view import prompt_approval
    from leapflow.security.approval import ApprovalDecision, ApprovalRequest

    metadata = event.metadata or {}
    payload = metadata.get("approval")
    if not isinstance(payload, dict):
        return
    pending_id = str(payload.get("pending_id") or "")
    if not pending_id:
        return
    request = ApprovalRequest.from_dict(payload)
    decision = await prompt_approval(request)
    value = decision.value if isinstance(decision, ApprovalDecision) else str(decision)
    await approval_resolver(pending_id, value)


async def cmd_chat_daemon(
    client: "DaemonClient", prompt: str, thinking: bool, *, session_id: str = "", profile_id: str = "",
) -> int:
    """One caller-owned turn; cancellation never targets another client's work."""
    from leapflow.daemon.client import DaemonRpcError, DaemonUnavailableError
    from leapflow.domain.skill_types import UserObservationRequest
    from leapflow.layout import workspace_id_for_path
    from leapflow.utils.terminal_io import TerminalIOProvider

    request_id = uuid.uuid4().hex
    session_id = session_id or request_id
    workspace = str(Path.cwd().resolve())
    observer = TerminalIOProvider()

    async def observe(event: Any) -> None:
        metadata = event.metadata or {}
        if metadata.get("replayed_request"):
            return
        try:
            question = UserObservationRequest.from_mapping(metadata.get("observation", {}))
        except (ValueError, TypeError, KeyError, AttributeError):
            return
        scope = question.invocation.scope
        if (metadata.get("request_id") != request_id or scope.session_id != session_id
                or scope.workspace_id != workspace_id_for_path(Path(workspace))
                or profile_id and scope.profile_id != profile_id):
            return
        response = await observer.observe_outcome(question)
        if response is not None:
            result = await client.outcome_respond(request_id, response.to_dict())
            if not result.get("ok"):
                sys.stderr.write(str(result.get("error") or "Observation was not recorded.") + "\n")

    finished = False
    try:
        async with aclosing(client.engine_chat(prompt, enable_thinking=thinking,
            workspace_root=workspace, session_id=session_id, request_id=request_id,
            observe_outcomes=True)) as events:
            code = await render_chat_stream(events,
                lambda pending_id, decision: client.approval_resolve(pending_id, decision), observe)
        finished = True
        return code
    finally:
        if not finished:
            try:
                await asyncio.shield(client.engine_cancel(request_id))
            except (DaemonUnavailableError, DaemonRpcError, OSError, TimeoutError):
                logger.warning("cli.turn_cancel_unconfirmed request_id=%s", request_id, exc_info=True)


async def cmd_chat(ctx: "Context", prompt: str, thinking: bool) -> int:
    require_initialized(ctx)
    from leapflow.utils.terminal_io import TerminalIOProvider

    engine = ctx.engine
    previous_observer = engine._user_outcome_observer
    engine.set_user_outcome_observer(TerminalIOProvider())
    try:
        async with aclosing(engine.run_stream(prompt, enable_thinking=thinking)) as events:
            code = await render_chat_stream(events)
        outcome = engine._last_turn_outcome
        return code or (terminal_exit_code(outcome.status,
            outcome.skill_outcome.task_status if outcome.skill_outcome else "") if outcome else 1)
    finally:
        engine.set_user_outcome_observer(previous_observer)
