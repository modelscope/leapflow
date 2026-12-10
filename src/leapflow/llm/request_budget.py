# Copyright (c) Alibaba, Inc. and its affiliates.
"""Shared final-request admission for direct providers and model services."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any, Callable, Protocol, runtime_checkable

from leapflow.llm.services.codec import estimate_wire_tokens


@dataclass(frozen=True)
class PreparedRequest:
    """Provider-shaped request and the budget actually used for admission."""

    messages: list[dict[str, Any]]
    options: dict[str, Any]
    input_tokens: int
    input_budget: int
    output_tokens: int
    observe_usage: Callable[[dict[str, Any]], None] | None = None


@dataclass
class RequestCalibration:
    """One adapter's compatible estimate generation; no prompts or global store."""

    generation: str = ""
    residual: int = 0
    revision: int = 0

    def bind(self, generation: str, baseline: int) -> Callable[[dict[str, Any]], None]:
        revision = self.revision
        def observe(usage: dict[str, Any]) -> None:
            from leapflow.llm.services.telemetry import normalize_usage

            actual = normalize_usage(usage).get("prompt_tokens")
            if generation == self.generation and revision == self.revision and type(actual) is int:
                self.residual = max(self.residual, actual - baseline, 0)
        return observe


def request_calibration(provider: Any, scope: str, context: int, ratio: float,
                        options: dict[str, Any], counter: Any = None, *, forecast: bool = False) -> RequestCalibration:
    """Reset on endpoint/model, input/output mode, schema, or capacity change."""
    calibration = getattr(provider, "_request_calibration", None)
    if not isinstance(calibration, RequestCalibration):
        calibration = RequestCalibration()
        if not forecast:
            provider._request_calibration = calibration
    if forecast:
        calibration = replace(calibration)
    declaration = {key: value for key, value in options.items() if key not in {
        "stream", "stream_options", "timeout", "extra_headers", "extra_query", "system"}}
    generation = hashlib.sha256(json.dumps([scope, context, ratio, id(counter), declaration],
        sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
    if calibration.generation != generation:
        calibration.generation, calibration.residual = generation, 0
        calibration.revision += 1
    return calibration


@runtime_checkable
class RequestPreparer(Protocol):
    def prepare_request(self, messages: list[dict[str, Any]], options: dict[str, Any]) -> PreparedRequest: ...


class ContextAdmissionError(RuntimeError):
    """Typed overflow, routed through normal context-overflow recovery."""

    def __init__(self, tokens: int, budget: int) -> None:
        super().__init__(f"Context length exceeded: prepared input {tokens} tokens exceeds budget {budget}; retain essential sources and compact closed ranges")
        self.tokens = tokens
        self.budget = budget


def admit_request(messages: list[dict[str, Any]], options: dict[str, Any], *,
                  context_length: int, output_tokens: int, tokens_per_image: int,
                  margin_ratio: float = 1.0, shared_window: bool = True,
                  max_request_bytes: int | None = None,
                  max_output_tokens: int | None = None, overhead_tokens: int = 0,
                  estimation_residual: int = 0,
                  token_counter: Callable[[list[dict[str, Any]], dict[str, Any]], int] | None = None,
                  calibration: RequestCalibration | None = None,
                  wire_body: dict[str, Any] | None = None) -> PreparedRequest:
    """Count the final shape; apply output and estimation allowance exactly once."""
    if output_tokens < 1:
        raise ValueError("Output allowance must be positive")
    if max_output_tokens is not None and output_tokens > max_output_tokens:
        raise ContextAdmissionError(output_tokens, max_output_tokens)
    ratio = min(1.0, max(0.0, margin_ratio))
    margin = 0 if token_counter is not None else context_length - int(context_length * ratio)
    budget = max(0, context_length - (output_tokens if shared_window else 0) - margin)
    body = wire_body if wire_body is not None else {"messages": messages, **options}
    wire_messages = body.get("messages", [])
    wire_options = {key: value for key, value in body.items() if key != "messages"}
    observer = None
    if token_counter is not None:
        tokens = int(token_counter(wire_messages, wire_options)) + max(0, overhead_tokens)
    else:
        baseline, _ = estimate_wire_tokens(wire_messages, wire_options, tokens_per_image)
        baseline += max(0, overhead_tokens)
        tokens = baseline + max(0, estimation_residual, calibration.residual if calibration else 0)
        if calibration is not None:
            observer = calibration.bind(calibration.generation, baseline)
    if tokens > budget:
        raise ContextAdmissionError(tokens, budget)
    if max_request_bytes is not None:
        size = len(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode())
        if size > max_request_bytes:
            raise RequestSizeError(size, max_request_bytes)
    return PreparedRequest(messages, options, tokens, budget, output_tokens, observer)


def resolve_body_overrides(messages: list[dict[str, Any]], options: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resolve SDK structural overrides before capability lookup and replay shaping."""
    options = dict(options)
    extra = dict(options.get("extra_body") or {})
    messages = extra.pop("messages", messages)
    for key in ("model", "max_tokens", "max_completion_tokens", "tools", "system",
                "stream", "response_format", "tool_choice"):
        if key in extra:
            options[key] = extra.pop(key)
    if "extra_body" in options:
        options["extra_body"] = extra
    return messages, options


def sdk_wire_body(messages: list[dict[str, Any]], options: dict[str, Any]) -> dict[str, Any]:
    """SDK body merge: transport-only kwargs are not serialized model input."""
    body = {"messages": messages, **{key: value for key, value in options.items()
        if key not in {"extra_body", "extra_headers", "extra_query", "timeout"}}}
    body.update(options.get("extra_body") or {})
    return body


def strip_cache_markers(value: Any) -> Any:
    """Automatic-cache transports do not accept explicit block/tool markers."""
    if isinstance(value, dict):
        return {key: strip_cache_markers(item) for key, item in value.items() if key != "cache_control"}
    if isinstance(value, list):
        return [strip_cache_markers(item) for item in value]
    return value


class RequestSizeError(RuntimeError):
    """Declared transport capacity exceeded before external transmission."""

    def __init__(self, size: int, limit: int) -> None:
        super().__init__(f"Request byte limit exceeded ({size}/{limit}); narrow or page the authorized source")
        self.size = size
        self.limit = limit
