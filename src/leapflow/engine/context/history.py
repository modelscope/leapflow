# Copyright (c) Alibaba, Inc. and its affiliates.
"""Budgeted session history paging, separate from tool-schema disclosure."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, AsyncIterator

from leapflow.engine.session.response_replay import ResponseReplay
from leapflow.llm.replay import ReplayUnavailableError, tool_identities
from leapflow.llm.model_capabilities import ModelCapabilities
from leapflow.llm.request_budget import ContextAdmissionError, RequestPreparer, RequestSizeError, admit_request
from leapflow.llm.services.codec import estimate_wire_tokens

logger = logging.getLogger(__name__)


def measure_request(engine: Any, messages: list[dict[str, Any]], tools: Any = None) -> tuple[int, int]:
    """Use the same provider shaping/admission as the final direct call."""
    provider = engine._llm
    options = {"max_tokens": engine._settings.llm_max_output_tokens,
               "_context_length": engine.active_context_length,
               "_context_margin_ratio": engine._settings.context_hard_limit_ratio}
    if tools:
        options["tools"] = tools
    frame = getattr(engine, "_active_frame", None)
    requested = bool(getattr(frame, "enable_thinking", False))
    assembler = getattr(engine, "_prompt_assembler", None)
    plan = getattr(assembler, "_provider_plan", None)
    thinking = requested and (plan is None or plan.reasoning.value != "off")
    try:
        if isinstance(provider, RequestPreparer):
            request = provider.prepare_request(messages, {**options, "enable_thinking": thinking, "_forecast": True})
        else:
            capacity = options.pop("_context_length")
            ratio = options.pop("_context_margin_ratio")
            request = admit_request(messages, options, context_length=capacity,
                output_tokens=options["max_tokens"], tokens_per_image=ModelCapabilities().tokens_per_image,
                margin_ratio=ratio)
        return request.input_tokens, request.input_budget
    except ContextAdmissionError as exc:
        return exc.tokens, exc.budget
    except (ReplayUnavailableError, RequestSizeError):
        # Final direct admission routes this typed failure through recovery. A
        # read-only forecast must not move it outside the provider-call boundary.
        tokens, _ = estimate_wire_tokens(messages, {"tools": tools}, ModelCapabilities().tokens_per_image)
        return tokens, max(0, int(engine.active_context_length * engine._settings.context_hard_limit_ratio)
                           - engine._settings.llm_max_output_tokens)


def closed_range(messages: list[dict[str, Any]]) -> bool:
    """Require a complete dialogue and every declared tool result, never infer effects."""
    if not messages or messages[0].get("role") != "user" or messages[-1].get("role") != "assistant":
        return False
    if tool_identities(messages[-1]) or not messages[-1].get("content"):
        return False
    pending: set[str] = set()
    for message in messages:
        if message.get("role") == "assistant":
            if pending:
                return False
            pending = tool_identities(message)
        elif message.get("role") == "tool":
            identity = str(message.get("tool_call_id") or "")
            if identity not in pending:
                return False
            pending.remove(identity)
    return not pending


async def session_ranges(engine: Any) -> AsyncIterator[list[dict[str, Any]]]:
    """Yield complete adjacent ranges newest-first, fetching only bounded pages."""
    store = engine._conversation_store
    session_id = str(engine._current_session_id or "")
    page = getattr(store, "page_messages", None)
    if not callable(page) or not session_id:
        return
    session = store.get_session(session_id)
    if session is None or not session.cwd or Path(session.cwd).resolve() != Path(engine._settings.workspace_root).resolve():
        return
    before = None
    pending: list[Any] = []
    current_turn = str(engine._current_turn_id or "")
    while True:
        rows = page(session_id, limit=64, before=before)
        if not isinstance(rows, list) or not rows:
            return
        for row in rows:
            metadata = row.metadata or {}
            if str(metadata.get("turn_id") or "") == current_turn and current_turn:
                continue
            if metadata.get("_compressed_summary"):
                pending.clear()
                message = ResponseReplay.stored_message(row)
                yield [{**message, "_history": True, "_history_row": row}]
                continue
            # A tool reference with no matching invocation is evidence-owned, not dialogue.
            if row.role == "tool" and not row.tool_call_id:
                continue
            if row.role not in {"user", "assistant", "tool"}:
                continue
            if pending and str(pending[-1].metadata.get("turn_id") or "") != str(metadata.get("turn_id") or ""):
                pending.clear()  # An unfinished newer turn cannot absorb an older complete range.
            pending.append(row)
            if row.role == "user":
                selected = list(reversed(pending))
                pending.clear()
                messages = [{**ResponseReplay.stored_message(item), "_history": True, "_history_row": item}
                            for item in selected]
                owners = {str(item.metadata.get("turn_id") or "") for item in selected}
                if len(owners) == 1 and closed_range(messages):
                    yield messages
        last = rows[-1]
        cursor = (last.created_at, last.message_id)
        if before == cursor:
            return
        before = cursor
        await asyncio.sleep(0)


def insert_history(current: list[dict[str, Any]], history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Retain role/control order; history precedes the first current request."""
    index = next((i for i, message in enumerate(current) if message.get("role") != "system"
                  and not message.get("_compressed_summary")), len(current))
    return [*current[:index], *history, *current[index:]]


async def budgeted_history(engine: Any, messages: list[dict[str, Any]], tools: Any = None) -> list[dict[str, Any]]:
    """Page useful adjacent originals within remaining capacity, without expanding WM."""
    frozen = [message for message in messages if message.get("_compressed_summary")]
    frozen_ids = {message.get("_source_message_id") for message in frozen}
    current = [message for message in messages if not message.get("_history_omission")
               and (not message.get("_history") or message.get("_compressed_summary"))]
    omitted: list[str] = []
    used, budget = measure_request(engine, current, tools)
    room = max(0, budget - used)
    selected: list[list[dict[str, Any]]] = []
    discovered_frozen: list[list[dict[str, Any]]] = []
    adjacent = True
    durable = False
    try:
        async for group in session_ranges(engine):
            durable = True
            if any(message.get("_source_message_id") in frozen_ids for message in group):
                continue
            if all(message.get("_compressed_summary") for message in group):
                discovered_frozen.append(group)
                frozen_ids.update(message.get("_source_message_id") for message in group)
                weight, _ = estimate_wire_tokens(group, {}, ModelCapabilities().tokens_per_image)
                room = max(0, room - weight)
                continue
            pinned = any(message.get("_pinned_evidence") for message in group)
            weight, _ = estimate_wire_tokens(group, {}, ModelCapabilities().tokens_per_image)
            if not pinned and (not adjacent or weight > room):
                if adjacent:
                    omitted.extend(str(message["_source_message_id"]) for message in group)
                adjacent = False  # Scan for frozen/pinned records, not unrelated older details.
                continue
            selected.append(group)
            room -= weight
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
        logger.warning("Session history paging unavailable; retaining the bounded local view", exc_info=True)
        durable = False
    if not durable:
        return messages
    # First discovery is chronological; already frozen segments keep their exact order.
    current = insert_history(current, [message for group in reversed(discovered_frozen) for message in group])
    while True:
        history = [message for group in reversed(selected) for message in group]
        result = insert_history(current, history)
        if omitted:
            result.append({"role": "user", "_volatile_context": True, "_history_omission": True, "content":
                "[Historical range omitted from this request budget; originals remain in this session. "
                "Retrieve session_detail message_ids if needed: " + ", ".join(omitted[:32]) + "]"})
        used, budget = measure_request(engine, result, tools)
        if used <= budget:
            return result
        index = next((i for i in range(len(selected) - 1, -1, -1)
                      if not any(message.get("_pinned_evidence") for message in selected[i])), None)
        if index is None:
            return result  # Essential/frozen overflow remains the final admission owner's decision.
        omitted.extend(str(message["_source_message_id"]) for message in selected.pop(index))
