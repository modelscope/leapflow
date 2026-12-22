# Copyright (c) Alibaba, Inc. and its affiliates.
"""Function tools on OpenAI-compatible /chat/completions require a reasoning contract.

A gateway routing to a reasoning model defaults ``reasoning_effort`` to a
non-none value, then rejects function tools with HTTP 400 unless the request
sets ``reasoning_effort="none"``. LeapFlow's TUI asks for thinking whenever
``show_thinking`` is enabled, even for models whose registered capabilities say
thinking is unsupported, so the provider must both honor declared capability
and adapt to endpoints that require or reject the parameter. These tests pin
that behavior without any network access.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import openai
import pytest
from openai.resources.chat import AsyncCompletions, Completions
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from leapflow.engine.context.context_disclosure import (
    DisclosureLevel,
    PromptAssemblyPlan,
    ReasoningDisclosure,
)
from leapflow.engine.prompt_assembler import PromptAssembler
from leapflow.llm.model_capabilities import ModelCapabilities, ModelCapabilityRegistry
from leapflow.llm.openai_provider import OpenAIChat

TOOLS = [{
    "type": "function",
    "function": {"name": "echo", "description": "Echo", "parameters": {"type": "object"}},
}]


def _provider(**kwargs) -> OpenAIChat:
    return OpenAIChat(
        api_key="sk-test-not-a-real-key",
        base_url="https://routify-pub.alibaba-inc.com/protocol/openai/v1",
        model="gpt-6.3-astra",
        **kwargs,
    )


def _completion() -> ChatCompletion:
    return ChatCompletion.model_validate({
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-6.3-astra",
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "ok"},
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    })


def _chunk() -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate({
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gpt-6.3-astra",
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }],
    })


def _bad_request(message: str) -> openai.BadRequestError:
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    response = httpx.Response(400, request=request)
    return openai.BadRequestError(message, response=response, body={"error": {"message": message}})


async def _agen():
    yield _chunk()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    ["async_nonstream", "async_collapsed", "async_raw", "sync_nonstream", "sync_collapsed"],
)
async def test_tools_get_profile_reasoning_effort_on_every_wire_path(monkeypatch, mode) -> None:
    provider = _provider(max_retries=1)
    seen: list[dict] = []

    async def async_create(**kwargs):
        seen.append(kwargs)
        return _completion() if mode == "async_nonstream" else _agen()

    def sync_create(**kwargs):
        seen.append(kwargs)
        return _completion() if mode == "sync_nonstream" else iter([_chunk()])

    monkeypatch.setattr(AsyncCompletions, "create", AsyncMock(side_effect=async_create))
    monkeypatch.setattr(Completions, "create", Mock(side_effect=sync_create))
    try:
        for tools in (TOOLS, None):
            extra = {"tools": tools} if tools else {}
            if mode == "sync_nonstream":
                provider.chat([], stream=False, enable_thinking=False, **extra)
            elif mode == "sync_collapsed":
                provider.chat([], stream=True, enable_thinking=False, **extra)
            elif mode == "async_raw":
                assert [part async for part in provider.achat_stream(
                    [], enable_thinking=False, **extra
                )] == ["ok"]
            elif mode == "async_collapsed":
                response = await provider.achat([], stream=True, enable_thinking=False, **extra)
                assert response.content == "ok"
            else:
                response = await provider.achat([], stream=False, enable_thinking=False, **extra)
                assert response.content == "ok"
        assert seen[0]["reasoning_effort"] == "none"
        assert "reasoning_effort" not in seen[1]
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_explicit_reasoning_effort_is_never_overridden(monkeypatch) -> None:
    provider = _provider(max_retries=1)
    create = AsyncMock(return_value=_completion())
    monkeypatch.setattr(AsyncCompletions, "create", create)
    try:
        await provider.achat(
            [], stream=False, enable_thinking=False, tools=TOOLS, reasoning_effort="high",
        )
        assert create.call_args.kwargs["reasoning_effort"] == "high"
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_profile_with_own_thinking_contract_is_not_given_reasoning_effort(monkeypatch) -> None:
    provider = _provider(provider="dashscope", max_retries=1)
    create = AsyncMock(return_value=_completion())
    monkeypatch.setattr(AsyncCompletions, "create", create)
    try:
        await provider.achat([], stream=False, enable_thinking=False, tools=TOOLS)
        assert "reasoning_effort" not in create.call_args.kwargs
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_conflict_400_retries_with_none_and_remembers_for_next_turn(monkeypatch) -> None:
    provider = _provider(max_retries=1)
    conflict = _bad_request(
        "Function tools with reasoning_effort are not supported for gpt-6.3-astra "
        "in /v1/chat/completions. To use function tools, use /v1/responses or set "
        "reasoning_effort to 'none'."
    )
    create = AsyncMock(side_effect=[conflict, _completion(), _completion()])
    monkeypatch.setattr(AsyncCompletions, "create", create)
    try:
        first = await provider.achat(
            [], stream=False, enable_thinking=True, tools=TOOLS,
        )
        assert first.content == "ok"
        assert create.await_count == 2
        assert "reasoning_effort" not in create.call_args_list[0].kwargs
        assert create.call_args_list[1].kwargs["reasoning_effort"] == "none"
        assert provider._tools_reasoning_effort_required is True

        second = await provider.achat(
            [], stream=False, enable_thinking=True, tools=TOOLS,
        )
        assert second.content == "ok"
        assert create.await_count == 3
        assert create.call_args_list[2].kwargs["reasoning_effort"] == "none"
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_unknown_parameter_400_falls_back_without_reasoning_effort(monkeypatch) -> None:
    provider = _provider(max_retries=1)
    unsupported = _bad_request("Unknown parameter: 'reasoning_effort'.")
    create = AsyncMock(side_effect=[unsupported, _completion(), _completion()])
    monkeypatch.setattr(AsyncCompletions, "create", create)
    try:
        first = await provider.achat(
            [], stream=False, enable_thinking=False, tools=TOOLS,
        )
        assert first.content == "ok"
        assert create.await_count == 2
        assert create.call_args_list[0].kwargs["reasoning_effort"] == "none"
        assert "reasoning_effort" not in create.call_args_list[1].kwargs
        assert provider._tools_reasoning_effort_supported is False

        second = await provider.achat(
            [], stream=False, enable_thinking=False, tools=TOOLS,
        )
        assert second.content == "ok"
        assert create.await_count == 3
        assert "reasoning_effort" not in create.call_args_list[2].kwargs
    finally:
        await provider.aclose()


def test_engine_thinking_gate_respects_declared_model_capability() -> None:
    plan = PromptAssemblyPlan(level=DisclosureLevel.CORE, reasoning=ReasoningDisclosure.ON)
    registry = ModelCapabilityRegistry()
    registry.register("no-thinking-model", ModelCapabilities(supports_thinking=False))
    registry.register("thinking-model", ModelCapabilities(supports_thinking=True))

    def assembler_for(model: str, caps=registry) -> PromptAssembler:
        engine = SimpleNamespace(
            _model_capabilities=caps,
            _llm=SimpleNamespace(model=model),
            _settings=SimpleNamespace(llm_model=model),
        )
        return PromptAssembler(engine)

    assert assembler_for("no-thinking-model")._planned_enable_thinking(plan, True) is False
    assert assembler_for("thinking-model")._planned_enable_thinking(plan, True) is True
    assert assembler_for("thinking-model")._planned_enable_thinking(plan, False) is False
    assert assembler_for("thinking-model", caps=None)._planned_enable_thinking(plan, True) is True
