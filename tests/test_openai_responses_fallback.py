# Copyright (c) Alibaba, Inc. and its affiliates.
"""Adaptive Responses API fallback for gateways rejecting tools on chat/completions.

Some OpenAI-compatible gateways refuse native function tools on
``/chat/completions`` and direct clients to ``/v1/responses``.  The provider
must learn that wire preference from one 400, retry tool-bearing requests on
the Responses endpoint, and keep text-only requests on the original wire.
These tests pin the wire translation and recovery without network access.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import openai
import pytest
from openai.resources.chat import AsyncCompletions, Completions
from openai.resources.responses import AsyncResponses, Responses
from openai.types.chat import ChatCompletion

from leapflow.llm.openai_provider import OpenAIChat
from leapflow.llm.openai_responses import (
    chat_request_to_responses,
    is_responses_redirect_error,
    parse_responses_payload,
)

TOOLS = [{
    "type": "function",
    "function": {"name": "echo", "description": "Echo", "parameters": {"type": "object"}},
}]
REDIRECT_MESSAGE = (
    "Function tools with reasoning_effort are not supported for gpt-6.3-astra "
    "in /v1/chat/completions. To use function tools, use /v1/responses or set "
    "reasoning_effort to 'none'."
)


def _provider(**kwargs) -> OpenAIChat:
    return OpenAIChat(
        api_key="sk-test-not-a-real-key",
        base_url="https://routify-pub.alibaba-inc.com/protocol/openai/v1",
        model="gpt-6.3-astra",
        **kwargs,
    )


def _payload(output, *, status="completed", model="gpt-6.3-astra", usage=None) -> SimpleNamespace:
    return SimpleNamespace(output=output, status=status, model=model, usage=usage)


def _text_payload(text: str = "hello", **kwargs) -> SimpleNamespace:
    item = SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text=text)])
    return _payload([item], **kwargs)


def _bad_request(message: str) -> openai.BadRequestError:
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    response = httpx.Response(400, request=request)
    return openai.BadRequestError(message, response=response, body={"error": {"message": message}})


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (REDIRECT_MESSAGE, True),
        ("Function tools are unsupported. Use the Responses API instead.", True),
        ("Invalid API key", False),
        ("Function tools with reasoning_effort are not supported in /v1/chat/completions.", False),
    ],
)
def test_redirect_error_detection(message: str, expected: bool) -> None:
    assert is_responses_redirect_error(message) is expected


def test_chat_request_translates_tools_choice_limits_and_reasoning() -> None:
    request = {
        "model": "gpt-6.3-astra",
        "messages": [
            {"role": "system", "content": "stable system"},
            {"role": "system", "content": "volatile context"},
            {"role": "user", "content": "what time is it"},
        ],
        "tools": TOOLS,
        "tool_choice": {"type": "function", "function": {"name": "echo"}},
        "max_tokens": 321,
        "temperature": 0.2,
        "reasoning_effort": "high",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = chat_request_to_responses(request)
    assert body["instructions"] == "stable system\n\nvolatile context"
    assert body["input"] == [{"role": "user", "content": "what time is it"}]
    assert body["tools"] == [{
        "type": "function",
        "name": "echo",
        "description": "Echo",
        "parameters": {"type": "object"},
    }]
    assert body["tool_choice"] == {"type": "function", "name": "echo"}
    assert body["max_output_tokens"] == 321
    assert body["temperature"] == 0.2
    assert body["reasoning"] == {"effort": "high"}
    assert "stream" not in body
    assert "stream_options" not in body
    assert "messages" not in body


def test_reasoning_effort_none_is_never_forwarded() -> None:
    body = chat_request_to_responses({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "none",
    })
    assert "reasoning" not in body
    assert "reasoning_effort" not in body


def test_tool_round_trip_messages_convert_to_responses_items() -> None:
    messages = [
        {"role": "user", "content": "use the tool"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "echo", "arguments": "{\"x\": 1}"},
            }],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"echo\": 1}"},
    ]
    body = chat_request_to_responses({"model": "m", "messages": messages})
    assert body["input"] == [
        {"role": "user", "content": "use the tool"},
        {"type": "function_call", "call_id": "call_1", "name": "echo", "arguments": "{\"x\": 1}"},
        {"type": "function_call_output", "call_id": "call_1", "output": "{\"echo\": 1}"},
    ]


def test_parse_payload_extracts_text_tool_calls_thinking_and_usage() -> None:
    usage = SimpleNamespace(
        input_tokens=11,
        output_tokens=7,
        total_tokens=18,
        input_tokens_details=SimpleNamespace(cached_tokens=5),
    )
    payload = _payload(
        [
            SimpleNamespace(type="reasoning", summary=[SimpleNamespace(text="step by step")]),
            SimpleNamespace(type="function_call", id="fc_1", call_id="call_1",
                            name="echo", arguments="{\"x\": 1}"),
        ],
        usage=usage,
    )
    parsed = parse_responses_payload(payload)
    assert parsed.content == ""
    assert parsed.thinking == "step by step"
    assert parsed.finish_reason == "tool_calls"
    assert len(parsed.tool_calls) == 1
    call = parsed.tool_calls[0]
    assert (call.id, call.name, call.arguments) == ("call_1", "echo", {"x": 1})
    assert parsed.usage == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
        "cached_tokens": 5,
    }

    text_parsed = parse_responses_payload(_text_payload("answer"))
    assert text_parsed.content == "answer"
    assert text_parsed.finish_reason == "stop"
    assert text_parsed.thinking is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("arguments", "expected_error"), [
    ("{}", None),
    ("", "no argument object was returned"),
    ('{"x":', "arguments were not valid JSON"),
    ("[]", "arguments were not a JSON object"),
    ("null", "arguments were not a JSON object"),
])
async def test_tool_argument_shape_is_distinguished_on_both_wires(monkeypatch, arguments, expected_error) -> None:
    chat_call = SimpleNamespace(id="call_1", function=SimpleNamespace(name="echo", arguments=arguments))
    message = SimpleNamespace(content="", tool_calls=[chat_call])
    chat_payload = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")])
    monkeypatch.setattr(AsyncCompletions, "create", AsyncMock(return_value=chat_payload))
    monkeypatch.setattr(Completions, "create", Mock(return_value=chat_payload))
    provider = _provider(max_retries=1)
    try:
        async_result = await provider.achat([], stream=False, tools=TOOLS)
        sync_result = provider.chat([], stream=False, tools=TOOLS)
        responses_result = parse_responses_payload(_payload([
            SimpleNamespace(type="function_call", call_id="call_1", name="echo", arguments=arguments)
        ]))
    finally:
        await provider.aclose()
    for result in (async_result, sync_result, responses_result):
        [call] = result.tool_calls
        assert call.arguments == {}
        assert call.argument_error == expected_error
        assert call.raw_arguments == arguments


@pytest.mark.asyncio
async def test_tool_400_switches_to_responses_and_remembers_wire(monkeypatch) -> None:
    provider = _provider(max_retries=1)
    chat_create = AsyncMock(side_effect=_bad_request(REDIRECT_MESSAGE))
    responses_create = AsyncMock(return_value=_text_payload("hello"))
    monkeypatch.setattr(AsyncCompletions, "create", chat_create)
    monkeypatch.setattr(AsyncResponses, "create", responses_create)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "who are you"},
    ]
    try:
        response = await provider.achat(messages, stream=False, tools=TOOLS)
        assert response.content == "hello"
        assert chat_create.await_count == 1
        assert chat_create.call_args.kwargs["tools"] == TOOLS
        assert "reasoning_effort" not in chat_create.call_args.kwargs
        assert responses_create.await_count == 1
        request = responses_create.call_args.kwargs
        assert request["instructions"] == "sys"
        assert request["input"] == [{"role": "user", "content": "who are you"}]
        assert request["tools"] == [{
            "type": "function",
            "name": "echo",
            "description": "Echo",
            "parameters": {"type": "object"},
        }]
        assert "messages" not in request
        assert "reasoning_effort" not in request
        assert provider._use_responses_api is True

        second = await provider.achat(messages, stream=False, tools=TOOLS)
        assert second.content == "hello"
        assert chat_create.await_count == 1
        assert responses_create.await_count == 2
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_after_switch_text_only_requests_keep_chat_completions(monkeypatch, recorded_chat_body: bytes) -> None:
    provider = _provider(max_retries=1)
    provider._use_responses_api = True
    completion = ChatCompletion.model_validate_json(recorded_chat_body)
    chat_create = AsyncMock(return_value=completion)
    responses_create = AsyncMock(return_value=_text_payload("unused"))
    monkeypatch.setattr(AsyncCompletions, "create", chat_create)
    monkeypatch.setattr(AsyncResponses, "create", responses_create)
    try:
        response = await provider.achat(
            [{"role": "user", "content": "hi"}], stream=False, enable_thinking=False,
        )
        assert response.content == completion.choices[0].message.content
        assert chat_create.await_count == 1
        assert responses_create.await_count == 0
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_unrelated_400_is_not_redirected(monkeypatch) -> None:
    provider = _provider(max_retries=1)
    chat_create = AsyncMock(side_effect=_bad_request("Invalid API key"))
    responses_create = AsyncMock(return_value=_text_payload("unused"))
    monkeypatch.setattr(AsyncCompletions, "create", chat_create)
    monkeypatch.setattr(AsyncResponses, "create", responses_create)
    try:
        with pytest.raises(openai.BadRequestError):
            await provider.achat([{"role": "user", "content": "hi"}], stream=False, tools=TOOLS)
        assert provider._use_responses_api is False
        assert responses_create.await_count == 0
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_collapsed_stream_with_tools_after_switch_uses_responses(monkeypatch) -> None:
    provider = _provider(max_retries=1)
    provider._use_responses_api = True
    chat_create = AsyncMock(side_effect=AssertionError("chat completions must not be called"))
    responses_create = AsyncMock(return_value=_text_payload("streamed"))
    monkeypatch.setattr(AsyncCompletions, "create", chat_create)
    monkeypatch.setattr(AsyncResponses, "create", responses_create)
    chunks: list[str] = []
    try:
        response = await provider.achat(
            [{"role": "user", "content": "hi"}], stream=True, tools=TOOLS, on_chunk=chunks.append,
        )
        assert response.content == "streamed"
        assert chunks == ["streamed"]
        assert chat_create.await_count == 0
        assert responses_create.await_count == 1
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_raw_stream_with_tools_after_switch_uses_responses(monkeypatch) -> None:
    provider = _provider(max_retries=1)
    provider._use_responses_api = True
    chat_create = AsyncMock(side_effect=AssertionError("chat completions must not be called"))
    responses_create = AsyncMock(return_value=_text_payload("streamed"))
    monkeypatch.setattr(AsyncCompletions, "create", chat_create)
    monkeypatch.setattr(AsyncResponses, "create", responses_create)
    try:
        parts = [part async for part in provider.achat_stream(
            [{"role": "user", "content": "hi"}], tools=TOOLS,
        )]
        assert parts == ["streamed"]
        assert chat_create.await_count == 0
        assert responses_create.await_count == 1
    finally:
        await provider.aclose()


def test_sync_chat_falls_back_to_responses(monkeypatch) -> None:
    provider = _provider(max_retries=1)
    chat_create = Mock(side_effect=_bad_request(REDIRECT_MESSAGE))
    responses_create = Mock(return_value=_text_payload("sync-ok"))
    monkeypatch.setattr(Completions, "create", chat_create)
    monkeypatch.setattr(Responses, "create", responses_create)
    try:
        response = provider.chat(
            [{"role": "user", "content": "hi"}], stream=False, tools=TOOLS,
        )
        assert response.content == "sync-ok"
        assert chat_create.call_count == 1
        assert responses_create.call_count == 1
        assert provider._use_responses_api is True
    finally:
        provider._sync.close()
