# Copyright (c) Alibaba, Inc. and its affiliates.
"""Translation between chat-completions payloads and the OpenAI Responses API.

Some OpenAI-compatible gateways reject native function tools on
``/chat/completions`` and direct the client to ``/v1/responses``.  This module
owns the pure wire-shape translation so the provider can retry a tool-bearing
request on the Responses endpoint without duplicating protocol details.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from leapflow.llm.base import ToolCallInfo

logger = logging.getLogger(__name__)

_CHAT_TOOL_PASSTHROUGH = ("name", "description", "parameters", "strict")
_CHAT_PARAM_PASSTHROUGH = ("temperature", "top_p", "user", "metadata", "parallel_tool_calls")


@dataclass
class ResponsesResult:
    """Normalized completion produced from a Responses API payload."""

    content: str = ""
    thinking: Optional[str] = None
    tool_calls: List[ToolCallInfo] = field(default_factory=list)
    finish_reason: Optional[str] = None
    model: Optional[str] = None
    usage: Dict[str, int] = field(default_factory=dict)


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        value = obj.get(name, default)
    else:
        value = getattr(obj, name, default)
    return default if value is None else value


def is_responses_redirect_error(message: str) -> bool:
    """Return True when a 400 error directs tool requests to ``/responses``."""
    text = (message or "").lower()
    if "/responses" not in text and "responses api" not in text:
        return False
    return "tool" in text or "function" in text


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, Mapping):
                if part.get("type") in ("text", "input_text", "output_text"):
                    parts.append(str(part.get("text") or ""))
                elif part.get("type") == "refusal":
                    parts.append(str(part.get("refusal") or ""))
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    if isinstance(content, Mapping):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _convert_content_parts(content: List[Any]) -> List[Dict[str, Any]]:
    parts: List[Dict[str, Any]] = []
    for part in content:
        if not isinstance(part, Mapping):
            continue
        ptype = part.get("type")
        if ptype in ("text", "input_text"):
            parts.append({"type": "input_text", "text": str(part.get("text") or "")})
        elif ptype == "image_url":
            url = part.get("image_url")
            if isinstance(url, Mapping):
                url = url.get("url")
            if url:
                parts.append({"type": "input_image", "image_url": str(url)})
        elif ptype in ("input_image", "input_file"):
            parts.append(dict(part))
    return parts


def _build_input(messages: List[Mapping[str, Any]]) -> tuple[Optional[str], List[Dict[str, Any]]]:
    """Split system instructions and convert chat messages into input items."""
    instructions: List[str] = []
    items: List[Dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role in ("system", "developer"):
            text = _content_to_text(content)
            if text:
                instructions.append(text)
            continue
        if role == "tool":
            items.append({
                "type": "function_call_output",
                "call_id": str(msg.get("tool_call_id") or msg.get("name") or ""),
                "output": _content_to_text(content),
            })
            continue
        if role == "assistant":
            text = _content_to_text(content)
            if text:
                items.append({"role": "assistant", "content": text})
            for tool_call in msg.get("tool_calls") or []:
                if not isinstance(tool_call, Mapping):
                    continue
                function = tool_call.get("function") or {}
                raw_args = function.get("arguments", "{}")
                if not isinstance(raw_args, str):
                    raw_args = json.dumps(raw_args, ensure_ascii=False)
                items.append({
                    "type": "function_call",
                    "call_id": str(tool_call.get("id") or ""),
                    "name": str(function.get("name") or ""),
                    "arguments": raw_args,
                })
            continue
        if isinstance(content, list):
            items.append({"role": str(role or "user"), "content": _convert_content_parts(content)})
        else:
            items.append({"role": str(role or "user"), "content": _content_to_text(content)})
    joined = "\n\n".join(part for part in instructions if part)
    return (joined or None), items


def _convert_tools(tools: Any) -> Optional[List[Dict[str, Any]]]:
    if not tools:
        return None
    converted: List[Dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), Mapping):
            function = tool["function"]
            spec: Dict[str, Any] = {"type": "function"}
            for key in _CHAT_TOOL_PASSTHROUGH:
                if key in function:
                    spec[key] = function[key]
            converted.append(spec)
        else:
            converted.append(dict(tool))
    return converted or None


def _convert_tool_choice(choice: Any) -> Any:
    if isinstance(choice, Mapping) and choice.get("type") == "function":
        function = choice.get("function")
        if isinstance(function, Mapping) and function.get("name"):
            return {"type": "function", "name": function["name"]}
    return choice


def chat_request_to_responses(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Translate chat-completions request kwargs into Responses request kwargs."""
    body: Dict[str, Any] = {"model": request.get("model")}
    instructions, input_items = _build_input(request.get("messages") or [])
    body["input"] = input_items
    if instructions:
        body["instructions"] = instructions
    tools = _convert_tools(request.get("tools"))
    if tools:
        body["tools"] = tools
    if "tool_choice" in request and request["tool_choice"] is not None:
        body["tool_choice"] = _convert_tool_choice(request["tool_choice"])
    max_tokens = request.get("max_completion_tokens", request.get("max_tokens"))
    if max_tokens is not None:
        body["max_output_tokens"] = max_tokens
    for key in _CHAT_PARAM_PASSTHROUGH:
        if key in request and request[key] is not None:
            body[key] = request[key]
    if isinstance(request.get("reasoning"), Mapping):
        body["reasoning"] = dict(request["reasoning"])
    elif request.get("reasoning_effort") not in (None, "none"):
        body["reasoning"] = {"effort": request["reasoning_effort"]}
    extra_body = request.get("extra_body")
    if isinstance(extra_body, Mapping):
        for key, value in extra_body.items():
            body.setdefault(key, value)
    return body


def parse_responses_payload(payload: Any) -> ResponsesResult:
    """Normalize a Responses API response into text, thinking, tool calls, and usage."""
    texts: List[str] = []
    thinking_parts: List[str] = []
    tool_calls: List[ToolCallInfo] = []
    for item in _field(payload, "output", []) or []:
        item_type = _field(item, "type")
        if item_type == "message":
            for part in _field(item, "content", []) or []:
                part_type = _field(part, "type")
                if part_type in ("output_text", "text"):
                    text = _field(part, "text", "")
                    if text:
                        texts.append(str(text))
                elif part_type == "refusal":
                    refusal = _field(part, "refusal", "")
                    if refusal:
                        texts.append(str(refusal))
        elif item_type == "reasoning":
            for part in list(_field(item, "summary", []) or []) + list(_field(item, "content", []) or []):
                text = _field(part, "text")
                if text:
                    thinking_parts.append(str(text))
        elif item_type == "function_call":
            raw_args = _field(item, "arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except (json.JSONDecodeError, TypeError):
                args = {}
            if not isinstance(args, dict):
                args = {}
            tool_calls.append(ToolCallInfo(
                id=str(_field(item, "call_id", "") or _field(item, "id", "")),
                name=str(_field(item, "name", "") or ""),
                arguments=args,
                raw_arguments=raw_args if isinstance(raw_args, str) else None,
            ))
    if not texts:
        fallback_text = _field(payload, "output_text", "")
        if isinstance(fallback_text, str):
            texts.append(fallback_text)
    status = _field(payload, "status")
    if tool_calls:
        finish_reason = "tool_calls"
    elif status == "incomplete":
        finish_reason = "length"
    elif status in (None, "completed"):
        finish_reason = "stop"
    else:
        finish_reason = str(status)
    usage = _field(payload, "usage")
    input_tokens = int(_field(usage, "input_tokens", 0) or 0) if usage is not None else 0
    output_tokens = int(_field(usage, "output_tokens", 0) or 0) if usage is not None else 0
    total_tokens = int(_field(usage, "total_tokens", input_tokens + output_tokens) or 0) if usage is not None else 0
    usage_map: Dict[str, int] = {}
    if usage is not None:
        usage_map = {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": total_tokens,
        }
        cached = _field(_field(usage, "input_tokens_details"), "cached_tokens", 0)
        if isinstance(cached, int) and cached > 0:
            usage_map["cached_tokens"] = cached
    return ResponsesResult(
        content="".join(texts),
        thinking="".join(thinking_parts) or None,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        model=_field(payload, "model"),
        usage=usage_map,
    )
