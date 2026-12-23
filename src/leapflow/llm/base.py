# Copyright (c) Alibaba, Inc. and its affiliates.
"""Abstract LLM interface."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Protocol, runtime_checkable

MessageDict = Dict[str, Any]
ChunkCallback = Optional[Callable[[str], None]]


@dataclass
class ToolCallInfo:
    """A single native tool call extracted from an LLM response."""

    id: str
    name: str
    arguments: Dict[str, Any]
    raw_arguments: str | None = None
    argument_error: str | None = None

    @classmethod
    def from_wire(cls, id: str, name: str, raw: Any) -> ToolCallInfo:
        """Decode an OpenAI-compatible call without treating malformed input as {}."""
        raw_text = raw if isinstance(raw, str) else None
        if raw is None or (raw_text is not None and not raw_text.strip()):
            return cls(id, name, {}, raw_text, "no argument object was returned")
        try:
            parsed = json.loads(raw_text) if raw_text is not None else raw
        except (ValueError, RecursionError):
            return cls(id, name, {}, raw_text, "arguments were not valid JSON")
        if not isinstance(parsed, dict):
            return cls(id, name, {}, raw_text, "arguments were not a JSON object")
        return cls(id, name, parsed, raw_text)


@dataclass
class LLMChatResponse:
    """Normalized chat result shared across providers."""

    content: str
    role: str = "assistant"
    usage: Dict[str, int] = field(default_factory=dict)
    model: str | None = None
    finish_reason: str | None = None
    thinking_content: str | None = None
    tool_calls: List[ToolCallInfo] = field(default_factory=list)
    inference_call_id: str = ""


@runtime_checkable
class AsyncCloseableProvider(Protocol):
    """Optional lifecycle contract for owned clients; legacy providers are unchanged."""

    async def aclose(self) -> None:
        """Release all owned clients idempotently."""
        ...


class LLMProvider(ABC):
    """Minimal async-first LLM interface (DIP: engine depends on this)."""

    @abstractmethod
    async def achat(
        self,
        messages: List[MessageDict],
        *,
        stream: bool = True,
        enable_thinking: bool = False,
        on_chunk: ChunkCallback = None,
        **kwargs: Any,
    ) -> LLMChatResponse:
        """Return a full assistant completion (non-streaming or collapsed stream).

        When ``stream=True`` and ``on_chunk`` is provided, each content delta
        is passed to the callback during accumulation (for progress display).
        """

    @abstractmethod
    async def achat_stream(
        self,
        messages: List[MessageDict],
        *,
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Yield incremental text deltas (best-effort; provider-dependent)."""
