# Copyright (c) Alibaba, Inc. and its affiliates.
"""OpenAI-compatible chat client with provider profiles, retries, and streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx
import openai
from openai import AsyncOpenAI, OpenAI

from leapflow.llm.base import ChunkCallback, LLMChatResponse, LLMProvider, ToolCallInfo
from leapflow.llm.replay import make_replay, replay_scope, restore_replay
from leapflow.llm.request_budget import PreparedRequest, admit_request, request_calibration, resolve_body_overrides, sdk_wire_body, strip_cache_markers
from leapflow.llm.services.telemetry import ProviderAttempt, new_call_id

logger = logging.getLogger(__name__)

_RETRYABLE_ERRORS = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
    openai.RateLimitError,
    openai.NotFoundError,
)


def _sanitize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strip internal ``_``-prefixed keys from messages before sending to the provider API.

    LeapFlow uses underscore-prefixed keys (``_volatile_context``,
    ``_compressed_summary``, ``_frozen_memory``, ``_DB_PERSISTED_*``, etc.) as
    in-band metadata for cache strategy and context management.  These keys must
    not leak into HTTP request bodies sent to the model provider.

    Standard OpenAI API fields (``role``, ``content``, ``tool_calls``,
    ``tool_call_id``, ``name``, ``cache_control``, etc.) never start with ``_``
    and are therefore always preserved.

    Returns a **new list of shallow-copied dicts** — the caller's original
    *messages* list is never mutated.
    """
    return [
        {k: v for k, v in msg.items() if not k.startswith("_")}
        for msg in messages
    ]


def _extract_cached_tokens(usage: Any) -> int:
    """Best-effort cached-prompt-token count across OpenAI-compatible providers.

    Recognizes OpenAI (``usage.prompt_tokens_details.cached_tokens``) and
    DeepSeek (``usage.prompt_cache_hit_tokens``) prefix-cache reporting. Returns
    0 when the provider reports no prefix-cache hit, so effective-cost accounting
    degrades gracefully on providers without cache telemetry.
    """
    cached = 0
    details = getattr(usage, "prompt_tokens_details", None)
    if details is not None:
        value = getattr(details, "cached_tokens", None)
        if isinstance(value, int) and value > 0:
            cached = value
    hit = getattr(usage, "prompt_cache_hit_tokens", None)
    if isinstance(hit, int) and hit > cached:
        cached = hit
    return cached


def _parse_provider_usage(usage: Any) -> Dict[str, int]:
    """Metadata extraction is contained and independent of response payload parsing."""
    result: Dict[str, int] = {}
    try:
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = getattr(usage, key, None)
            if type(value) is int and value >= 0:
                result[key] = value
        cached = _extract_cached_tokens(usage)
        if cached:
            result["cached_tokens"] = cached
    except Exception:  # noqa: BLE001 - telemetry never enters provider retry handling
        logger.warning("OpenAI usage extraction failed", exc_info=True)
    return result


@dataclass(frozen=True)
class _ProviderProfile:
    """Provider-specific behavior flags."""

    name: str
    stream_options: bool = True
    thinking_param: Optional[str] = None
    thinking_type_toggle: bool = False
    thinking_content_field: Optional[str] = None


_PROVIDERS: Dict[str, _ProviderProfile] = {
    "openai": _ProviderProfile("openai"),
    "azure": _ProviderProfile("azure"),
    "anthropic_proxy": _ProviderProfile("anthropic_proxy"),
    "dashscope": _ProviderProfile(
        "dashscope",
        thinking_param="enable_thinking",
        thinking_content_field="reasoning_content",
    ),
    "deepseek": _ProviderProfile(
        "deepseek",
        thinking_param="thinking",
        thinking_type_toggle=True,
        thinking_content_field="reasoning_content",
    ),
    "groq": _ProviderProfile("groq"),
    "generic": _ProviderProfile("generic"),
}


def _normalize_host(url: str) -> str:
    u = url.lower().strip()
    u = re.sub(r"^https?://", "", u)
    u = u.split("/")[0]
    return u


def detect_provider_from_base_url(base_url: str) -> str:
    """Infer a coarse provider key from an OpenAI-compatible `base_url`.

    Args:
        base_url: Root or versioned API base URL.

    Returns:
        Provider key used to select request shaping behavior.
    """
    host = _normalize_host(base_url)
    if "dashscope" in host or "aliyuncs" in host:
        return "dashscope"
    if "deepseek" in host:
        return "deepseek"
    if "groq.com" in host:
        return "groq"
    if "openai.azure.com" in host or ".azure.com" in host:
        return "azure"
    if "openai.com" in host:
        return "openai"
    return "generic"


def _profile_for(provider: Optional[str], base_url: str) -> _ProviderProfile:
    key = (provider or "").strip().lower()
    if not key:
        key = detect_provider_from_base_url(base_url)
    return _PROVIDERS.get(key, _PROVIDERS["generic"])


class _ToolDeltas:
    """Retain raw incremental arguments; only complete JSON objects are executable."""

    def __init__(self) -> None:
        self.calls: dict[int, dict[str, Any]] = {}

    def add(self, delta: Any) -> None:
        for item in getattr(delta, "tool_calls", None) or ():
            index = getattr(item, "index", 0)
            call = self.calls.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            if getattr(item, "id", None):
                call["id"] = item.id
            function = getattr(item, "function", None)
            if function is not None:
                for key in ("name", "arguments"):
                    value = getattr(function, key, None)
                    if isinstance(value, str):
                        call["function"][key] += value

    def raw(self) -> list[dict[str, Any]]:
        return [self.calls[index] for index in sorted(self.calls)]

    def parsed(self, finish_reason: str | None) -> list[ToolCallInfo]:
        if finish_reason != "tool_calls":
            return []
        result = []
        for call in self.raw():
            fn = call["function"]
            try:
                arguments = json.loads(fn["arguments"])
            except (ValueError, TypeError):
                continue
            if call["id"] and fn["name"] and isinstance(arguments, dict):
                result.append(ToolCallInfo(id=call["id"], name=fn["name"], arguments=arguments,
                                           raw_arguments=fn["arguments"]))
        return result


class OpenAIChatResponse(LLMChatResponse):
    """Concrete chat response type used by :class:`OpenAIChat`."""


class OpenAIChat(LLMProvider):
    """OpenAI SDK client with sync/async, streaming, thinking hooks, and retries."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        *,
        max_retries: int = 3,
        provider: Optional[str] = None,
        timeout_s: float = 180.0,
        max_tokens: int = 8192,
        async_http_client: httpx.AsyncClient | None = None,
    ) -> None:
        timeout = httpx.Timeout(
            connect=30.0,
            read=timeout_s,
            write=30.0,
            pool=30.0,
        )
        # ``max_retries=0`` is load-bearing: the SDK retries twice by default, and this
        # class already owns a retry policy with backoff. Leaving the SDK's default in
        # place multiplies them -- effective attempts become ``max_retries * 3`` and a
        # hard timeout blocks for three times the configured budget before surfacing,
        # which breaks the turn-level deadline and recovery-budget accounting that
        # assume ``timeout_s`` bounds one attempt. Measured: a 45s timeout failed after
        # 137s. One retry owner, and it is this class.
        self._sync = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        async_options: Dict[str, Any] = {}
        if async_http_client is not None:
            async_options["http_client"] = async_http_client
        try:
            self._async = AsyncOpenAI(
                api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0,
                **async_options,
            )
        except Exception:
            self._sync.close()
            raise
        self._close_task: asyncio.Task[None] | None = None
        self._model = model
        self._max_tokens = max_tokens
        self._max_retries = max(1, int(max_retries))
        self._base_url = base_url
        self._profile = _profile_for(provider, base_url)
        logger.info("LLM provider profile selected: %s", self._profile.name)

    @property
    def model(self) -> str:
        return self._model

    def prepare_request(self, messages: List[Dict[str, Any]], options: Dict[str, Any]) -> PreparedRequest:
        """Restore transport history and admit each actual endpoint attempt."""
        from leapflow.llm.model_capabilities import ModelCapabilityRegistry

        messages, options = resolve_body_overrides(messages, options)
        model = options.setdefault("model", self._model)
        caps = ModelCapabilityRegistry().resolve(model, self._base_url)
        context = int(options.pop("_context_length", caps.context_length))
        if caps.authoritative:
            context = min(context, caps.context_length)
        ratio = float(options.pop("_context_margin_ratio", 1.0))
        counter = options.pop("_token_counter", None)
        forecast = bool(options.pop("_forecast", False))
        residual = int(options.pop("_estimation_residual", 0))
        changed = options.pop("_on_replay_change", None)
        output_key = "max_completion_tokens" if "max_completion_tokens" in options else "max_tokens"
        output = int(options.setdefault(output_key, caps.default_output_tokens or self._max_tokens))
        scope = replay_scope(self._profile.name, self._base_url, model)
        thinking_requested = bool(options.pop("_replay_required", options.pop("enable_thinking", False)))
        streaming = bool(options.pop("_streaming", options.get("stream", False)))
        mode = self._thinking_kwargs(thinking_requested)
        if mode:
            options["extra_body"] = {**mode.get("extra_body", {}), **options.get("extra_body", {})}
        thinking_mode = options.get("extra_body", {}).get(self._profile.thinking_param)
        required = self._profile.thinking_type_toggle and isinstance(thinking_mode, dict) and thinking_mode.get("type") == "enabled"
        restored = restore_replay(messages, scope, required=required)
        if changed is not None and any(a.get("role") != b.get("role") for a, b in zip(messages, restored)):
            changed()
        wire = strip_cache_markers(_sanitize_messages(restored))
        if streaming:
            options.update(stream=True, **self._stream_options())
        options = strip_cache_markers(options)
        return admit_request(wire, options, context_length=context, output_tokens=output,
                             tokens_per_image=caps.tokens_per_image, margin_ratio=ratio,
                             shared_window=caps.shared_context_window,
                             max_output_tokens=caps.max_output_tokens if caps.authoritative else None,
                             overhead_tokens=caps.request_overhead_tokens,
                             max_request_bytes=caps.max_request_bytes,
                             token_counter=counter, estimation_residual=residual,
                             calibration=request_calibration(self, scope, context, ratio, options, counter, forecast=forecast),
                             wire_body=sdk_wire_body(wire, options))

    def _response_replay(self, response: LLMChatResponse, model: str) -> None:
        """Keep original prose and raw argument strings, separate from rendering."""
        if response.replay is not None:
            return
        message: dict[str, Any] = {"role": "assistant", "content": response.content}
        if response.thinking_content is not None:
            message["reasoning_content"] = response.thinking_content
        if response.tool_calls:
            message["tool_calls"] = [{"id": call.id, "type": "function", "function": {
                "name": call.name, "arguments": call.raw_arguments if call.raw_arguments is not None
                else json.dumps(call.arguments, ensure_ascii=False)}} for call in response.tool_calls]
        response.replay = make_replay(replay_scope(self._profile.name, self._base_url, model), message)

    def _original_replay(self, message: Any, model: str) -> Any:
        original = {"role": getattr(message, "role", "assistant"), "content": getattr(message, "content", None)}
        thinking = getattr(message, self._profile.thinking_content_field or "reasoning_content", None)
        if isinstance(thinking, str):
            original["reasoning_content"] = thinking
        calls = getattr(message, "tool_calls", None) or []
        if calls:
            original["tool_calls"] = [{"id": call.id, "type": "function", "function": {
                "name": call.function.name, "arguments": call.function.arguments}} for call in calls]
        return make_replay(replay_scope(self._profile.name, self._base_url, model), original)

    async def aclose(self) -> None:
        """Close both SDK clients once, even if the awaiting consumer is canceled."""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close_clients())
        await asyncio.shield(self._close_task)

    async def _close_clients(self) -> None:
        try:
            await self._async.close()
        finally:
            self._sync.close()

    def _thinking_kwargs(self, enable_thinking: bool) -> Dict[str, Any]:
        parameter = self._profile.thinking_param
        if not parameter:
            return {}
        if self._profile.thinking_type_toggle:
            return {"extra_body": {parameter: {"type": "enabled" if enable_thinking else "disabled"}}}
        if not enable_thinking:
            return {}
        return {"extra_body": {parameter: True}}

    def _stream_options(self) -> Dict[str, Any]:
        if not self._profile.stream_options:
            return {}
        return {"stream_options": {"include_usage": True}}

    def _extract_text_and_thinking(self, message: Any) -> tuple[str, Optional[str]]:
        content = getattr(message, "content", None) or ""
        thinking: Optional[str] = None
        if self._profile.thinking_content_field:
            thinking = getattr(message, self._profile.thinking_content_field, None)
        if thinking is None:
            reasoning = getattr(message, "reasoning_content", None)
            if isinstance(reasoning, str):
                thinking = reasoning
        return content, thinking

    async def _sleep_backoff(self, attempt: int) -> None:
        base = 0.75 * (2**attempt)
        jitter = random.random() * 0.35
        await asyncio.sleep(base + jitter)

    async def achat(
        self,
        messages: List[Dict[str, Any]],
        *,
        stream: bool = True,
        enable_thinking: bool = False,
        on_chunk: ChunkCallback = None,
        **kwargs: Any,
    ) -> OpenAIChatResponse:
        on_replay = kwargs.pop("_on_replay", None)
        delivered = False

        def accept(replay: Any) -> None:
            nonlocal delivered
            delivered = True
            if on_replay is not None:
                on_replay(replay)

        def emit(text: str) -> None:
            nonlocal delivered
            delivered = True
            if on_chunk is not None:
                on_chunk(text)

        call_id = new_call_id()
        last_err: Optional[BaseException] = None
        for attempt in range(self._max_retries):
            prepared = self.prepare_request(messages, {**kwargs, "_replay_required": enable_thinking, "_streaming": stream})
            try:
                with ProviderAttempt(call_id, attempt + 1, self._profile.name,
                                     prepared.options.get("model", self._model), usage_observer=prepared.observe_usage) as accounting:
                    if stream:
                        response = await self._achat_stream_collapsed(
                            prepared.messages, enable_thinking=enable_thinking,
                            on_chunk=emit, accounting=accounting, _on_replay=accept, **prepared.options,
                        )
                    else:
                        response = await self._achat_nonstream(
                            prepared.messages, enable_thinking=enable_thinking, accounting=accounting, **prepared.options
                        )
                    self._response_replay(response, prepared.options.get("model", self._model))
                    accept(response.replay)
                    return accounting.response(response)
            except _RETRYABLE_ERRORS as exc:
                last_err = exc
                if delivered:
                    raise
                if attempt >= self._max_retries - 1:
                    logger.warning("LLM request failed after %d attempts: %s", self._max_retries, exc)
                    break
                logger.debug("LLM retry %d/%d: %s", attempt + 1, self._max_retries, exc)
                await self._sleep_backoff(attempt)
            except Exception:
                raise
        assert last_err is not None
        raise last_err

    async def _achat_nonstream(
        self,
        messages: List[Dict[str, Any]],
        *,
        enable_thinking: bool,
        accounting: ProviderAttempt | None = None,
        **kwargs: Any,
    ) -> OpenAIChatResponse:
        create_kwargs = {
            "model": kwargs.pop("model", self._model),
            "messages": messages,
            **self._thinking_kwargs(enable_thinking),
            **kwargs,
        }
        t0 = time.monotonic()
        resp = await self._async.chat.completions.create(**create_kwargs)
        dt_ms = int((time.monotonic() - t0) * 1000)
        usage_map = _parse_provider_usage(getattr(resp, "usage", None))
        if accounting is not None:
            accounting.observe(usage_map, getattr(resp, "model", None))
        choice = resp.choices[0]
        msg = choice.message
        text, thinking = self._extract_text_and_thinking(msg)
        usage_map["latency_ms"] = dt_ms

        # Extract native tool_calls from the response message
        tool_calls_raw = getattr(msg, "tool_calls", None) or []
        tool_calls_parsed: list[ToolCallInfo] = []
        for tc in tool_calls_raw:
            tc_id = getattr(tc, "id", "") or ""
            fn = getattr(tc, "function", None)
            if fn is None:
                continue
            fn_name = getattr(fn, "name", "") or ""
            fn_args_raw = getattr(fn, "arguments", "{}") or "{}"
            try:
                fn_args = json.loads(fn_args_raw) if isinstance(fn_args_raw, str) else fn_args_raw
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(fn_args, dict):
                continue
            tool_calls_parsed.append(ToolCallInfo(
                id=tc_id, name=fn_name, arguments=fn_args,
                raw_arguments=fn_args_raw if isinstance(fn_args_raw, str) else None,
            ))

        return OpenAIChatResponse(
            content=text or "",
            role=getattr(msg, "role", "assistant") or "assistant",
            usage=usage_map,
            model=getattr(resp, "model", None),
            finish_reason=getattr(choice, "finish_reason", None),
            thinking_content=thinking,
            tool_calls=tool_calls_parsed,
            replay=self._original_replay(msg, create_kwargs["model"]),
        )

    async def _achat_stream_collapsed(
        self,
        messages: List[Dict[str, Any]],
        *,
        enable_thinking: bool,
        on_chunk: ChunkCallback = None,
        accounting: ProviderAttempt | None = None,
        **kwargs: Any,
    ) -> OpenAIChatResponse:
        on_replay = kwargs.pop("_on_replay", None)
        create_kwargs = {
            "model": kwargs.pop("model", self._model),
            "messages": messages,
            "stream": True,
            **self._stream_options(),
            **self._thinking_kwargs(enable_thinking),
            **kwargs,
        }
        t0 = time.monotonic()
        stream = await self._async.chat.completions.create(**create_kwargs)

        parts: List[str] = []
        thinking_parts: List[str] = []
        finish_reason: Optional[str] = None
        model_name: Optional[str] = None
        usage_map: Dict[str, int] = {}
        tool_deltas = _ToolDeltas()

        async for chunk in stream:
            if getattr(chunk, "model", None):
                model_name = chunk.model
            usage_map.update(_parse_provider_usage(getattr(chunk, "usage", None)))
            if accounting is not None:
                accounting.observe(usage_map, model_name)
            ch0 = chunk.choices[0] if chunk.choices else None
            if ch0 is None:
                continue
            if getattr(ch0, "finish_reason", None):
                finish_reason = ch0.finish_reason
            delta = ch0.delta
            tool_deltas.add(delta)
            d_content = getattr(delta, "content", None)
            if d_content:
                parts.append(d_content)
                if on_chunk is not None:
                    on_chunk(d_content)
            field = self._profile.thinking_content_field or "reasoning_content"
            d_think = getattr(delta, field, None)
            if isinstance(d_think, str) and d_think:
                thinking_parts.append(d_think)
            if on_replay is not None:
                original = {"role": "assistant", "content": "".join(parts)}
                if thinking_parts:
                    original["reasoning_content"] = "".join(thinking_parts)
                if tool_deltas.calls:
                    original["tool_calls"] = tool_deltas.raw()
                on_replay(make_replay(replay_scope(self._profile.name, self._base_url, create_kwargs["model"]), original, complete=False))

        dt_ms = int((time.monotonic() - t0) * 1000)
        usage_map.setdefault("latency_ms", dt_ms)
        thinking = "".join(thinking_parts) if thinking_parts else None

        tool_calls_parsed = tool_deltas.parsed(finish_reason)
        original = {"role": "assistant", "content": "".join(parts)}
        if thinking is not None:
            original["reasoning_content"] = thinking
        if tool_deltas.calls:
            original["tool_calls"] = tool_deltas.raw()
        replay = make_replay(replay_scope(self._profile.name, self._base_url, create_kwargs["model"]), original,
                             complete=not tool_deltas.calls or len(tool_calls_parsed) == len(tool_deltas.calls))

        return OpenAIChatResponse(
            content="".join(parts),
            usage=usage_map,
            model=model_name,
            finish_reason=finish_reason,
            thinking_content=thinking,
            tool_calls=tool_calls_parsed,
            replay=replay,
        )

    async def achat_stream(
        self,
        messages: List[Dict[str, Any]],
        *,
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        on_replay = kwargs.pop("_on_replay", None)
        call_id = new_call_id()
        last_err: Optional[BaseException] = None
        for attempt in range(self._max_retries):
            prepared = self.prepare_request(messages, {**kwargs, "_replay_required": enable_thinking, "_streaming": True})
            create_kwargs = {"messages": prepared.messages, **prepared.options}
            parts: list[str] = []
            reasoning: list[str] = []
            tool_deltas = _ToolDeltas()
            finish_reason = None
            try:
                with ProviderAttempt(call_id, attempt + 1, self._profile.name, create_kwargs["model"],
                                     usage_observer=prepared.observe_usage) as accounting:
                    stream = await self._async.chat.completions.create(**create_kwargs)
                    async for chunk in stream:
                        accounting.observe(_parse_provider_usage(getattr(chunk, "usage", None)),
                                           getattr(chunk, "model", None))
                        ch0 = chunk.choices[0] if chunk.choices else None
                        if ch0 is None:
                            continue
                        finish_reason = getattr(ch0, "finish_reason", None) or finish_reason
                        delta = ch0.delta
                        tool_deltas.add(delta)
                        d_content = getattr(delta, "content", None)
                        thought = getattr(delta, self._profile.thinking_content_field or "reasoning_content", None)
                        if isinstance(thought, str):
                            reasoning.append(thought)
                        if d_content:
                            parts.append(d_content)
                        if on_replay is not None:
                            original = {"role": "assistant", "content": "".join(parts)}
                            if reasoning:
                                original["reasoning_content"] = "".join(reasoning)
                            if tool_deltas.calls:
                                original["tool_calls"] = tool_deltas.raw()
                            on_replay(make_replay(replay_scope(self._profile.name, self._base_url, create_kwargs["model"]),
                                                  original, complete=False))
                        if d_content:
                            yield d_content
                    original = {"role": "assistant", "content": "".join(parts)}
                    if reasoning:
                        original["reasoning_content"] = "".join(reasoning)
                    if tool_deltas.calls:
                        original["tool_calls"] = tool_deltas.raw()
                    complete = not tool_deltas.calls or len(tool_deltas.parsed(finish_reason)) == len(tool_deltas.calls)
                    if on_replay is not None:
                        on_replay(make_replay(replay_scope(self._profile.name, self._base_url, create_kwargs["model"]),
                                              original, complete=complete))
                    return
            except _RETRYABLE_ERRORS as exc:
                last_err = exc
                if parts or reasoning or tool_deltas.calls:
                    raise
                if attempt >= self._max_retries - 1:
                    logger.warning("LLM stream failed after %d attempts: %s", self._max_retries, exc)
                    break
                logger.debug("LLM stream retry %d/%d: %s", attempt + 1, self._max_retries, exc)
                await self._sleep_backoff(attempt)
        assert last_err is not None
        raise last_err

    def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        stream: bool = True,
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> OpenAIChatResponse:
        """Synchronous chat with retry (uses the synchronous OpenAI client)."""
        call_id = new_call_id()
        last_err: Optional[BaseException] = None
        for attempt in range(self._max_retries):
            prepared = self.prepare_request(messages, {**kwargs, "_replay_required": enable_thinking, "_streaming": stream})
            try:
                with ProviderAttempt(call_id, attempt + 1, self._profile.name,
                                     prepared.options.get("model", self._model), usage_observer=prepared.observe_usage) as accounting:
                    if stream:
                        response = self._chat_stream_collapsed(
                            prepared.messages, enable_thinking=enable_thinking, accounting=accounting, **prepared.options
                        )
                    else:
                        response = self._chat_nonstream(
                            prepared.messages, enable_thinking=enable_thinking, accounting=accounting, **prepared.options
                        )
                    self._response_replay(response, prepared.options.get("model", self._model))
                    return accounting.response(response)
            except _RETRYABLE_ERRORS as exc:
                last_err = exc
                if attempt >= self._max_retries - 1:
                    logger.warning("LLM request failed after %d attempts: %s", self._max_retries, exc)
                    break
                logger.debug("LLM retry %d/%d: %s", attempt + 1, self._max_retries, exc)
                time.sleep(0.75 * (2**attempt) + random.random() * 0.35)
            except Exception:
                raise
        assert last_err is not None
        raise last_err

    def _chat_nonstream(
        self,
        messages: List[Dict[str, Any]],
        *,
        enable_thinking: bool,
        accounting: ProviderAttempt | None = None,
        **kwargs: Any,
    ) -> OpenAIChatResponse:
        create_kwargs = {
            "model": kwargs.pop("model", self._model),
            "messages": messages,
            **self._thinking_kwargs(enable_thinking),
            **kwargs,
        }
        t0 = time.monotonic()
        resp = self._sync.chat.completions.create(**create_kwargs)
        dt_ms = int((time.monotonic() - t0) * 1000)
        usage_map = _parse_provider_usage(getattr(resp, "usage", None))
        if accounting is not None:
            accounting.observe(usage_map, getattr(resp, "model", None))
        choice = resp.choices[0]
        msg = choice.message
        text, thinking = self._extract_text_and_thinking(msg)
        usage_map["latency_ms"] = dt_ms

        # Extract native tool_calls from the response message (sync path)
        tool_calls_raw = getattr(msg, "tool_calls", None) or []
        tool_calls_parsed: list[ToolCallInfo] = []
        for tc in tool_calls_raw:
            tc_id = getattr(tc, "id", "") or ""
            fn = getattr(tc, "function", None)
            if fn is None:
                continue
            fn_name = getattr(fn, "name", "") or ""
            fn_args_raw = getattr(fn, "arguments", "{}") or "{}"
            try:
                fn_args = json.loads(fn_args_raw) if isinstance(fn_args_raw, str) else fn_args_raw
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(fn_args, dict):
                continue
            tool_calls_parsed.append(ToolCallInfo(
                id=tc_id, name=fn_name, arguments=fn_args,
                raw_arguments=fn_args_raw if isinstance(fn_args_raw, str) else None,
            ))

        return OpenAIChatResponse(
            content=text or "",
            role=getattr(msg, "role", "assistant") or "assistant",
            usage=usage_map,
            model=getattr(resp, "model", None),
            finish_reason=getattr(choice, "finish_reason", None),
            thinking_content=thinking,
            tool_calls=tool_calls_parsed,
            replay=self._original_replay(msg, create_kwargs["model"]),
        )

    def _chat_stream_collapsed(
        self,
        messages: List[Dict[str, Any]],
        *,
        enable_thinking: bool,
        accounting: ProviderAttempt | None = None,
        **kwargs: Any,
    ) -> OpenAIChatResponse:
        on_replay = kwargs.pop("_on_replay", None)
        create_kwargs = {
            "model": kwargs.pop("model", self._model),
            "messages": messages,
            "stream": True,
            **self._stream_options(),
            **self._thinking_kwargs(enable_thinking),
            **kwargs,
        }
        t0 = time.monotonic()
        stream = self._sync.chat.completions.create(**create_kwargs)

        parts: List[str] = []
        thinking_parts: List[str] = []
        finish_reason: Optional[str] = None
        model_name: Optional[str] = None
        usage_map: Dict[str, int] = {}
        tool_deltas = _ToolDeltas()

        for chunk in stream:
            if getattr(chunk, "model", None):
                model_name = chunk.model
            usage_map.update(_parse_provider_usage(getattr(chunk, "usage", None)))
            if accounting is not None:
                accounting.observe(usage_map, model_name)
            ch0 = chunk.choices[0] if chunk.choices else None
            if ch0 is None:
                continue
            if getattr(ch0, "finish_reason", None):
                finish_reason = ch0.finish_reason
            delta = ch0.delta
            tool_deltas.add(delta)
            d_content = getattr(delta, "content", None)
            if d_content:
                parts.append(d_content)
            field = self._profile.thinking_content_field or "reasoning_content"
            d_think = getattr(delta, field, None)
            if isinstance(d_think, str) and d_think:
                thinking_parts.append(d_think)
            if on_replay is not None:
                original = {"role": "assistant", "content": "".join(parts)}
                if thinking_parts:
                    original["reasoning_content"] = "".join(thinking_parts)
                if tool_deltas.calls:
                    original["tool_calls"] = tool_deltas.raw()
                on_replay(make_replay(replay_scope(self._profile.name, self._base_url, create_kwargs["model"]), original, complete=False))

        dt_ms = int((time.monotonic() - t0) * 1000)
        usage_map.setdefault("latency_ms", dt_ms)
        thinking = "".join(thinking_parts) if thinking_parts else None
        return OpenAIChatResponse(
            content="".join(parts),
            usage=usage_map,
            model=model_name,
            finish_reason=finish_reason,
            thinking_content=thinking,
            tool_calls=tool_deltas.parsed(finish_reason),
        )
