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
from typing import Any, AsyncIterator, Dict, List, Mapping, Optional

import httpx
import openai
from openai import AsyncOpenAI, OpenAI

from leapflow.llm.base import ChunkCallback, LLMChatResponse, LLMProvider, ToolCallInfo
from leapflow.llm.openai_responses import (
    chat_request_to_responses,
    is_responses_redirect_error,
    parse_responses_payload,
)
from leapflow.llm.services.telemetry import ProviderAttempt, new_call_id
from leapflow.llm_endpoint import normalize_openai_base_url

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
        async_http_client: httpx.AsyncClient | None = None,
    ) -> None:
        timeout = httpx.Timeout(
            connect=30.0,
            read=timeout_s,
            write=30.0,
            pool=30.0,
        )
        canonical_base_url = normalize_openai_base_url(base_url)
        if canonical_base_url != base_url:
            logger.info(
                "Normalized OpenAI base_url from %s to %s (SDK appends /chat/completions)",
                base_url, canonical_base_url,
            )
            base_url = canonical_base_url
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
        self._max_retries = max(1, int(max_retries))
        self._base_url = base_url
        self._profile = _profile_for(provider, base_url)
        # Learned wire preference: some OpenAI-compatible gateways reject
        # function tools on /chat/completions and direct tool requests to
        # /responses. Once observed, tool-bearing requests use that wire.
        self._use_responses_api = False
        logger.info("LLM provider profile selected: %s", self._profile.name)

    @property
    def model(self) -> str:
        return self._model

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

    def _build_create_kwargs(
        self,
        messages: List[Dict[str, Any]],
        *,
        enable_thinking: bool,
        stream: bool,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Assemble chat-completions SDK request kwargs."""
        create_kwargs: Dict[str, Any] = {
            "model": kwargs.pop("model", self._model),
            "messages": messages,
        }
        if stream:
            create_kwargs["stream"] = True
            create_kwargs.update(self._stream_options())
        create_kwargs.update(self._thinking_kwargs(enable_thinking))
        create_kwargs.update(kwargs)
        return create_kwargs

    def _should_use_responses(self, create_kwargs: Mapping[str, Any]) -> bool:
        """Whether a tool-bearing request must use the learned Responses wire."""
        return self._use_responses_api and bool(create_kwargs.get("tools"))

    def _switch_to_responses(self, create_kwargs: Mapping[str, Any], exc: Exception) -> bool:
        """Learn the Responses wire from a 400 rejecting tools on chat/completions."""
        if not create_kwargs.get("tools") or not is_responses_redirect_error(str(exc)):
            return False
        self._use_responses_api = True
        logger.info(
            "Provider requires /responses for function tools; retrying on the Responses API"
        )
        return True

    def _responses_from_payload(
        self,
        payload: Any,
        t0: float,
        accounting: ProviderAttempt | None,
    ) -> OpenAIChatResponse:
        parsed = parse_responses_payload(payload)
        if accounting is not None:
            accounting.observe(dict(parsed.usage), parsed.model)
        usage_map = dict(parsed.usage)
        usage_map["latency_ms"] = int((time.monotonic() - t0) * 1000)
        return OpenAIChatResponse(
            content=parsed.content,
            usage=usage_map,
            model=parsed.model,
            finish_reason=parsed.finish_reason,
            thinking_content=parsed.thinking,
            tool_calls=parsed.tool_calls,
        )

    async def _responses_nonstream_async(
        self, create_kwargs: Mapping[str, Any], accounting: ProviderAttempt | None,
    ) -> OpenAIChatResponse:
        request = chat_request_to_responses(create_kwargs)
        t0 = time.monotonic()
        payload = await self._async.responses.create(**request)
        return self._responses_from_payload(payload, t0, accounting)

    def _responses_nonstream_sync(
        self, create_kwargs: Mapping[str, Any], accounting: ProviderAttempt | None,
    ) -> OpenAIChatResponse:
        request = chat_request_to_responses(create_kwargs)
        t0 = time.monotonic()
        payload = self._sync.responses.create(**request)
        return self._responses_from_payload(payload, t0, accounting)

    async def _create_completion_async(self, create_kwargs: Dict[str, Any]) -> Any:
        return await self._async.chat.completions.create(**create_kwargs)

    def _create_completion_sync(self, create_kwargs: Dict[str, Any]) -> Any:
        return self._sync.chat.completions.create(**create_kwargs)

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
        messages = _sanitize_messages(messages)
        call_id = new_call_id()
        last_err: Optional[BaseException] = None
        for attempt in range(self._max_retries):
            try:
                with ProviderAttempt(call_id, attempt + 1, self._profile.name,
                                     kwargs.get("model", self._model)) as accounting:
                    if stream:
                        response = await self._achat_stream_collapsed(
                            messages, enable_thinking=enable_thinking,
                            on_chunk=on_chunk, accounting=accounting, **kwargs,
                        )
                    else:
                        response = await self._achat_nonstream(
                            messages, enable_thinking=enable_thinking, accounting=accounting, **kwargs
                        )
                    return accounting.response(response)
            except _RETRYABLE_ERRORS as exc:
                last_err = exc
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
        create_kwargs = self._build_create_kwargs(
            messages, enable_thinking=enable_thinking, stream=False, **kwargs
        )
        if self._should_use_responses(create_kwargs):
            return await self._responses_nonstream_async(create_kwargs, accounting)
        t0 = time.monotonic()
        try:
            resp = await self._create_completion_async(create_kwargs)
        except openai.BadRequestError as exc:
            if not self._switch_to_responses(create_kwargs, exc):
                raise
            return await self._responses_nonstream_async(create_kwargs, accounting)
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
                fn_args = {}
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
        create_kwargs = self._build_create_kwargs(
            messages, enable_thinking=enable_thinking, stream=True, **kwargs
        )
        if self._should_use_responses(create_kwargs):
            response = await self._responses_nonstream_async(create_kwargs, accounting)
            if on_chunk is not None and response.content:
                on_chunk(response.content)
            return response
        t0 = time.monotonic()
        try:
            stream = await self._create_completion_async(create_kwargs)
        except openai.BadRequestError as exc:
            if not self._switch_to_responses(create_kwargs, exc):
                raise
            response = await self._responses_nonstream_async(create_kwargs, accounting)
            if on_chunk is not None and response.content:
                on_chunk(response.content)
            return response

        parts: List[str] = []
        thinking_parts: List[str] = []
        finish_reason: Optional[str] = None
        model_name: Optional[str] = None
        usage_map: Dict[str, int] = {}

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
            d_content = getattr(delta, "content", None)
            if d_content:
                parts.append(d_content)
                if on_chunk is not None:
                    on_chunk(d_content)
            field = self._profile.thinking_content_field or "reasoning_content"
            d_think = getattr(delta, field, None)
            if isinstance(d_think, str) and d_think:
                thinking_parts.append(d_think)

        dt_ms = int((time.monotonic() - t0) * 1000)
        usage_map.setdefault("latency_ms", dt_ms)
        thinking = "".join(thinking_parts) if thinking_parts else None

        # Extract native tool_calls from final streamed chunk (if available)
        # Note: tool_calls in streaming arrive as incremental deltas;
        # the OpenAI SDK accumulates them on the final chunk's message.
        # For streaming mode, we accumulate tool_call deltas.
        tool_calls_parsed: list[ToolCallInfo] = []
        # tool_calls are NOT reliably available from stream chunks in all providers;
        # this is handled by the non-stream path. Streaming + tool_calls should use
        # stream=False mode (which engine._unified_tool_loop already does).

        return OpenAIChatResponse(
            content="".join(parts),
            usage=usage_map,
            model=model_name,
            finish_reason=finish_reason,
            thinking_content=thinking,
            tool_calls=tool_calls_parsed,
        )

    async def achat_stream(
        self,
        messages: List[Dict[str, Any]],
        *,
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        messages = _sanitize_messages(messages)
        create_kwargs = self._build_create_kwargs(
            messages, enable_thinking=enable_thinking, stream=True, **kwargs
        )

        call_id = new_call_id()
        last_err: Optional[BaseException] = None
        for attempt in range(self._max_retries):
            try:
                with ProviderAttempt(call_id, attempt + 1, self._profile.name, create_kwargs["model"]) as accounting:
                    if self._should_use_responses(create_kwargs):
                        response = await self._responses_nonstream_async(create_kwargs, accounting)
                        if response.content:
                            yield response.content
                        return
                    try:
                        stream = await self._create_completion_async(create_kwargs)
                    except openai.BadRequestError as exc:
                        if not self._switch_to_responses(create_kwargs, exc):
                            raise
                        response = await self._responses_nonstream_async(create_kwargs, accounting)
                        if response.content:
                            yield response.content
                        return
                    async for chunk in stream:
                        accounting.observe(_parse_provider_usage(getattr(chunk, "usage", None)),
                                           getattr(chunk, "model", None))
                        ch0 = chunk.choices[0] if chunk.choices else None
                        if ch0 is None:
                            continue
                        delta = ch0.delta
                        d_content = getattr(delta, "content", None)
                        if d_content:
                            yield d_content
                    return
            except _RETRYABLE_ERRORS as exc:
                last_err = exc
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
        messages = _sanitize_messages(messages)

        call_id = new_call_id()
        last_err: Optional[BaseException] = None
        for attempt in range(self._max_retries):
            try:
                with ProviderAttempt(call_id, attempt + 1, self._profile.name,
                                     kwargs.get("model", self._model)) as accounting:
                    if stream:
                        response = self._chat_stream_collapsed(
                            messages, enable_thinking=enable_thinking, accounting=accounting, **kwargs
                        )
                    else:
                        response = self._chat_nonstream(
                            messages, enable_thinking=enable_thinking, accounting=accounting, **kwargs
                        )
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
        create_kwargs = self._build_create_kwargs(
            messages, enable_thinking=enable_thinking, stream=False, **kwargs
        )
        if self._should_use_responses(create_kwargs):
            return self._responses_nonstream_sync(create_kwargs, accounting)
        t0 = time.monotonic()
        try:
            resp = self._create_completion_sync(create_kwargs)
        except openai.BadRequestError as exc:
            if not self._switch_to_responses(create_kwargs, exc):
                raise
            return self._responses_nonstream_sync(create_kwargs, accounting)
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
                fn_args = {}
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
        )

    def _chat_stream_collapsed(
        self,
        messages: List[Dict[str, Any]],
        *,
        enable_thinking: bool,
        accounting: ProviderAttempt | None = None,
        **kwargs: Any,
    ) -> OpenAIChatResponse:
        create_kwargs = self._build_create_kwargs(
            messages, enable_thinking=enable_thinking, stream=True, **kwargs
        )
        if self._should_use_responses(create_kwargs):
            return self._responses_nonstream_sync(create_kwargs, accounting)
        t0 = time.monotonic()
        try:
            stream = self._create_completion_sync(create_kwargs)
        except openai.BadRequestError as exc:
            if not self._switch_to_responses(create_kwargs, exc):
                raise
            return self._responses_nonstream_sync(create_kwargs, accounting)

        parts: List[str] = []
        thinking_parts: List[str] = []
        finish_reason: Optional[str] = None
        model_name: Optional[str] = None
        usage_map: Dict[str, int] = {}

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
            d_content = getattr(delta, "content", None)
            if d_content:
                parts.append(d_content)
            field = self._profile.thinking_content_field or "reasoning_content"
            d_think = getattr(delta, field, None)
            if isinstance(d_think, str) and d_think:
                thinking_parts.append(d_think)

        dt_ms = int((time.monotonic() - t0) * 1000)
        usage_map.setdefault("latency_ms", dt_ms)
        thinking = "".join(thinking_parts) if thinking_parts else None
        return OpenAIChatResponse(
            content="".join(parts),
            usage=usage_map,
            model=model_name,
            finish_reason=finish_reason,
            thinking_content=thinking,
        )
