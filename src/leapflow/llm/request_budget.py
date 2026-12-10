# Copyright (c) Alibaba, Inc. and its affiliates.
"""Shared final-request admission for direct providers and model services."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from leapflow.llm.services.codec import estimate_wire_tokens


@dataclass(frozen=True)
class PreparedRequest:
    """Provider-shaped request and the budget actually used for admission."""

    messages: list[dict[str, Any]]
    options: dict[str, Any]
    input_tokens: int
    input_budget: int
    output_tokens: int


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
                  max_request_bytes: int | None = None) -> PreparedRequest:
    """Count the final shape; apply output and estimation allowance exactly once."""
    allowance = context_length - output_tokens if shared_window else context_length
    budget = max(0, int(allowance * min(1.0, max(0.0, margin_ratio))))
    tokens, _ = estimate_wire_tokens(messages, options, tokens_per_image)
    if tokens > budget:
        raise ContextAdmissionError(tokens, budget)
    if max_request_bytes is not None:
        size = len(json.dumps({"messages": messages, **options}, ensure_ascii=False).encode())
        if size > max_request_bytes:
            raise RequestSizeError(size, max_request_bytes)
    return PreparedRequest(messages, options, tokens, budget, output_tokens)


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
