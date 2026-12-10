# Copyright (c) Alibaba, Inc. and its affiliates.
"""Strict offline transport replay, private-export, and final-wire admission contracts."""
from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from leapflow.llm.anthropic_provider import AnthropicChat
from leapflow.llm.model_capabilities import ModelCapabilityRegistry
from leapflow.llm.openai_provider import OpenAIChat, _ToolDeltas, _profile_for
from leapflow.llm.replay import ReplayUnavailableError, attach_replay, make_replay, replay_scope, restore_replay
from leapflow.llm.request_budget import ContextAdmissionError, RequestSizeError, admit_request


def openai_client(create: AsyncMock | None = None) -> OpenAIChat:
    client = object.__new__(OpenAIChat)
    client._model = "test-model"
    client._base_url = "https://api.deepseek.com"
    client._profile = _profile_for("deepseek", client._base_url)
    client._max_tokens = 512
    client._max_retries = 1
    client._async = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=create if create is not None else AsyncMock())))
    return client


def anthropic_client() -> AnthropicChat:
    client = object.__new__(AnthropicChat)
    client._model = "test-model"
    client._base_url = "https://api.anthropic.com"
    client._max_tokens = 512
    return client


def test_original_reasoning_and_prose_override_postprocessed_text() -> None:
    client = openai_client()
    original = {"role": "assistant", "content": "  Original\n", "reasoning_content": "Private reasoning"}
    scope = replay_scope("deepseek", client._base_url, client.model)
    history = [attach_replay({"role": "assistant", "content": "Sanitized final", "tool_calls": []}, make_replay(scope, original))]
    prepared = client.prepare_request(history, {"max_tokens": 100, "_replay_required": True})
    assert prepared.messages == [original]
    assert history[0]["content"] == "Sanitized final"
    assert "_provider_replay" not in json.dumps(prepared.messages)
    assert prepared.options["extra_body"]["thinking"]["type"] == "enabled"


@pytest.mark.parametrize("reasoning", [None, "  Original reasoning Ω\n"])
def test_engine_tool_continuation_replays_original_prose_reasoning_and_raw_arguments(reasoning) -> None:
    from leapflow.engine._message_helpers import _build_native_tool_assistant_message
    from leapflow.llm.base import ToolCallInfo

    client = openai_client()
    arguments = '{ "path": "文档.py", "range": [1, 9] }'
    tool = ToolCallInfo(id="call", name="inspect", arguments={"path": "文档.py", "range": [1, 9]})
    fallback = _build_native_tool_assistant_message([tool], thinking_content=reasoning)
    assert fallback["role"] == "assistant" and fallback["content"] == ""
    assert fallback["tool_calls"] == [{"id": "call", "type": "function", "function": {
        "name": "inspect", "arguments": json.dumps(tool.arguments, ensure_ascii=False)}}]
    assert ("reasoning_content" in fallback) == (reasoning is not None)
    if reasoning is not None:
        assert fallback["reasoning_content"] == reasoning
    original = {"role": "assistant", "content": "  Original preamble Ω\n", "tool_calls": [
        {"id": "call", "type": "function", "function": {"name": "inspect", "arguments": arguments}}]}
    if reasoning is not None:
        original["reasoning_content"] = reasoning
    replay = make_replay(replay_scope("deepseek", client._base_url, client.model), original)
    messages = [attach_replay(fallback, replay), {"role": "tool", "tool_call_id": "call", "content": "Observed Ω"}]
    before = deepcopy(messages)
    prepared = client.prepare_request(messages, {"enable_thinking": reasoning is not None})

    assert prepared.messages == [original, {"role": "tool", "tool_call_id": "call", "content": "Observed Ω"}]
    assert len(prepared.messages[0]["tool_calls"]) == 1
    assert messages == before


def test_native_signed_blocks_restore_without_duplicate_tool_calls() -> None:
    client = anthropic_client()
    blocks = [{"type": "thinking", "thinking": "Reason", "signature": "signed-original"},
              {"type": "text", "text": "Original prose"},
              {"type": "tool_use", "id": "call", "name": "inspect", "input": {}}]
    replay = make_replay(replay_scope("anthropic", client._base_url, client.model), {"role": "assistant", "content": blocks})
    message = attach_replay({"role": "assistant", "content": "", "tool_calls": [
        {"id": "call", "function": {"name": "inspect", "arguments": "{}"}}]}, replay)
    prepared = client.prepare_request([message, {"role": "tool", "tool_call_id": "call", "content": "Done"}], {})
    assert prepared.messages[0]["content"] == blocks
    assert sum(block["type"] == "tool_use" for block in prepared.messages[0]["content"]) == 1
    assert prepared.messages[1]["content"][0]["tool_use_id"] == "call"


def test_closed_incompatible_history_is_data_and_revokes_enforcement() -> None:
    client = openai_client()
    changed = MagicMock()
    original = {"role": "assistant", "content": "Original", "reasoning_content": "Hidden"}
    message = attach_replay({"role": "assistant", "content": "Visible"}, make_replay("other-scope", original))
    prepared = client.prepare_request([message], {"_on_replay_change": changed})
    assert prepared.messages[0]["role"] == "user"
    assert "Historical source data" in prepared.messages[0]["content"]
    assert "Hidden" not in json.dumps(prepared.messages)
    changed.assert_called_once()


def test_unfinished_exchange_enters_uncertain_effect_checkpoint_recovery() -> None:
    from leapflow.engine.recovery.unified_classifier import UnifiedErrorClassifier
    from leapflow.engine.recovery.failure_envelope import SideEffectState
    from leapflow.engine.recovery.recovery_coordinator import RecoveryCoordinator
    from leapflow.engine.recovery.recovery_decision import RecoveryAction

    message = {"role": "assistant", "content": "", "tool_calls": [{"id": "pending"}],
               "_provider_replay": {"scope": "old", "message_json": "{}"}}
    with pytest.raises(ReplayUnavailableError) as failure:
        restore_replay([message], "new")
    envelope = UnifiedErrorClassifier().classify_llm_error(failure.value)
    assert envelope.category == "replay_unavailable"
    assert envelope.side_effect_state is SideEffectState.UNKNOWN
    decision = RecoveryCoordinator().evaluate(envelope)
    assert decision.action is RecoveryAction.HALT_WITH_CHECKPOINT
    assert decision.interaction is not None


def test_private_replay_is_filtered_from_dict_and_dataclass_exports() -> None:
    from leapflow.daemon.session_coordinator import SessionCoordinator
    from leapflow.storage.conversation_store import ConversationMessage

    private = make_replay("scope", {"role": "assistant", "content": "Private"}).metadata()
    metadata = {"turn_id": "turn", "_provider_replay": private, "nested": [{"_provider_replay": private, "ok": True}]}
    row = ConversationMessage("message", "session", "assistant", "Visible", metadata=metadata)
    for value in (row, {"content": "Visible", "metadata": metadata, "_provider_replay": private}):
        exported = SessionCoordinator._conversation_message_to_dict(value)
        assert "Private" not in json.dumps(exported)
        assert exported["metadata"]["turn_id"] == "turn"
    assert metadata["_provider_replay"] == private


@pytest.mark.parametrize("capacity", [128_000, 256_000, 512_000, 1_000_000])
def test_exact_count_shared_and_separate_windows(capacity: int) -> None:
    messages = [{"role": "user", "content": "Unicode 文档"}]
    options = {"max_tokens": 1024}
    def count(messages, options):
        return capacity - 1024
    request = admit_request(messages, options, context_length=capacity, output_tokens=1024,
                            tokens_per_image=1600, margin_ratio=0.92, token_counter=count)
    assert request.input_budget == capacity - 1024
    with pytest.raises(ContextAdmissionError):
        admit_request(messages, options, context_length=capacity, output_tokens=1025,
                      tokens_per_image=1600, token_counter=count)
    request = admit_request(messages, options, context_length=capacity, output_tokens=1025,
                            tokens_per_image=1600, token_counter=count, shared_window=False)
    assert request.input_budget == capacity


def test_margin_is_applied_once_to_capacity_and_residual_is_positive() -> None:
    result = admit_request([], {"max_tokens": 100}, context_length=1000, output_tokens=100,
                           tokens_per_image=1600, margin_ratio=0.9, estimation_residual=20, overhead_tokens=10)
    assert result.input_budget == 800
    assert result.input_tokens >= 30


def test_native_system_and_nested_result_images_are_counted_once() -> None:
    from leapflow.llm.services.codec import estimate_wire_tokens

    image = {"type": "image", "source": {"type": "base64", "data": "x" * 100_000}}
    messages = [{"role": "user", "content": [{"type": "tool_result", "content": [image]}]}]
    tokens, images = estimate_wire_tokens(messages, {"system": [image]}, 1600)
    assert images == 2
    assert 3200 <= tokens < 3400


def test_byte_limit_counts_unicode_serialized_structure() -> None:
    with pytest.raises(RequestSizeError):
        admit_request([{"role": "user", "content": "文" * 100}], {"max_tokens": 1},
                      context_length=1000, output_tokens=1, tokens_per_image=1600, max_request_bytes=200)


def test_usage_observation_never_becomes_authoritative_maximum() -> None:
    registry = ModelCapabilityRegistry()
    before = registry.resolve("unknown-model")
    registry.update_from_usage("unknown-model", {"prompt_tokens": 700_000, "completion_tokens": 500})
    after = registry.resolve("unknown-model")
    assert after.context_length == before.context_length
    assert not after.authoritative
    assert after.observed_context_lower_bound == 700_500


def test_final_openai_shape_has_no_nested_markers_or_maximum_output_guess() -> None:
    client = openai_client()
    messages = [{"role": "user", "content": [{"type": "text", "text": "Hi", "cache_control": {"type": "ephemeral"}}]}]
    observed = []
    def count(messages, options):
        observed.append(deepcopy(options))
        assert options["thinking"]["type"] == "enabled"
        assert "extra_body" not in options
        assert options["stream"] is True
        assert "cache_control" not in json.dumps({"messages": messages, **options})
        return 20
    request = client.prepare_request(messages, {"_replay_required": True, "_streaming": True, "_token_counter": count})
    assert request.output_tokens == 512
    assert len(observed) == 1


@pytest.mark.parametrize("factory", [openai_client, anthropic_client])
def test_final_wire_cache_allowance_covers_tools_system_and_history_without_prefix_drift(factory) -> None:
    from leapflow.engine.context.context_disclosure import CacheBoundary
    from leapflow.engine.prompt_cache import AnthropicCacheStrategy, PrefixCacheOptimizer
    from leapflow.llm.request_budget import sdk_wire_body

    client = factory()
    native = isinstance(client, AnthropicChat)
    strategy = AnthropicCacheStrategy() if native else PrefixCacheOptimizer()
    marker = {"type": "ephemeral"}
    tools = [{"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}},
              "cache_control": marker}]
    messages = [
        {"role": "system", "content": [{"type": "text", "text": f"STATIC Ω {index}", "cache_control": marker} for index in range(6)]},
        {"role": "user", "content": "FROZEN Ω", "_compressed_summary": True},
        {"role": "system", "content": "Volatile retrieval", "_volatile_context": True},
        {"role": "user", "content": "Older question"},
        {"role": "assistant", "content": "Older answer"},
        {"role": "user", "content": "Current request"},
    ]
    before, tools_before = deepcopy(messages), deepcopy(tools)
    bodies = []
    for current in ("Current request", "Next request Ω"):
        turn = [*messages[:-1], {**messages[-1], "content": current}]
        optimized = strategy.optimize(turn, cache_boundary=CacheBoundary.COMMITTED)
        request = client.prepare_request(optimized, {"tools": tools, "enable_thinking": False})
        body = sdk_wire_body(request.messages, request.options)
        assert json.dumps(body).count('"cache_control"') == (4 if native else 0)
        assert "FROZEN Ω" in json.dumps(body, ensure_ascii=False)
        assert request.input_tokens <= request.input_budget
        assert "_compressed_summary" not in json.dumps(body)
        bodies.append(body)
    assert bodies[0]["tools"] == bodies[1]["tools"]
    if native:
        assert bodies[0]["system"] == bodies[1]["system"]
        assert bodies[0]["messages"][:-1] == bodies[1]["messages"][:-1]
    else:
        assert bodies[0]["messages"][:-1] == bodies[1]["messages"][:-1]
    assert messages == before and tools == tools_before


@pytest.mark.asyncio
async def test_native_nonstream_callback_never_reaches_wire() -> None:
    client = anthropic_client()
    client._max_retries = 1
    block = SimpleNamespace(type="text", text="Original")
    response = SimpleNamespace(content=[block], model="test-model", usage=None, stop_reason="end_turn")
    create = AsyncMock(return_value=response)
    client._async = SimpleNamespace(messages=SimpleNamespace(create=create))
    captures = []
    result = await client.achat([{"role": "user", "content": "Hi"}], stream=False, _on_replay=captures.append)
    assert "_on_replay" not in create.call_args.kwargs
    assert captures[-1] == result.replay
    assert captures[-1].message()["content"][0]["text"] == "Original"


def test_partial_tool_deltas_are_never_executable() -> None:
    deltas = _ToolDeltas()
    def delta(arguments):
        return SimpleNamespace(tool_calls=[SimpleNamespace(index=0, id="call", function=SimpleNamespace(name="inspect", arguments=arguments))])
    deltas.add(delta('{"path":'))
    assert deltas.parsed("tool_calls") == []
    assert deltas.raw()[0]["function"]["arguments"] == '{"path":'
    deltas.add(SimpleNamespace(tool_calls=[SimpleNamespace(index=0, id=None, function=SimpleNamespace(name=None, arguments='"file"}'))]))
    assert deltas.parsed("length") == []
    assert deltas.parsed("tool_calls")[0].arguments == {"path": "file"}


@pytest.mark.asyncio
async def test_interrupted_stream_retains_returned_data_without_retry() -> None:
    create = AsyncMock()
    client = openai_client(create)
    captures = []
    async def chunks():
        yield SimpleNamespace(choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(content="Partial", reasoning_content="Reason"))])
        raise asyncio.CancelledError()
    create.return_value = chunks()
    stream = client.achat_stream([{"role": "user", "content": "Hi"}], _on_replay=captures.append)
    assert await stream.__anext__() == "Partial"
    with pytest.raises(asyncio.CancelledError):
        await stream.__anext__()
    assert captures[-1].message()["content"] == "Partial"
    assert captures[-1].message()["reasoning_content"] == "Reason"
    assert captures[-1].complete is False
    assert create.await_count == 1


@pytest.mark.asyncio
async def test_smaller_failover_is_readmitted_before_transmission() -> None:
    from leapflow.llm.provider_chain import FailoverChain, ProviderConfig

    first_create = AsyncMock(side_effect=RuntimeError("billing unavailable"))
    second_create = AsyncMock()
    first, second = openai_client(first_create), openai_client(second_create)
    chain = FailoverChain([ProviderConfig("first", "test-only", first._base_url, "test-model", context_length=100_000),
                           ProviderConfig("second", "test-only", second._base_url, "test-model", context_length=10_000)])
    chain._providers = {0: first, 1: second}
    with pytest.raises(ContextAdmissionError):
        await chain.achat([{"role": "user", "content": "x" * 60_000}], stream=False, max_tokens=100,
                          _context_length=100_000)
    assert chain.active_provider_name == "second"
    assert second_create.await_count == 0


def test_positive_residual_is_not_compounded_and_resets_incompatible_generation() -> None:
    client = openai_client()
    messages = [{"role": "user", "content": "Hi"}]
    options = {"max_tokens": 100, "_context_length": 1000}
    first = client.prepare_request(messages, options)
    first.observe_usage({"prompt_tokens": first.input_tokens + 50})
    second = client.prepare_request(messages, options)
    assert second.input_tokens == first.input_tokens + 50
    second.observe_usage({"prompt_tokens": first.input_tokens + 50})
    assert client.prepare_request(messages, options).input_tokens == second.input_tokens
    client._base_url = "https://another.example/v1"
    reset = client.prepare_request(messages, options)
    assert reset.input_tokens == first.input_tokens
    first.observe_usage({"prompt_tokens": 999})
    assert client.prepare_request(messages, options).input_tokens == reset.input_tokens


@pytest.mark.asyncio
async def test_successful_provider_usage_calibrates_next_actual_call() -> None:
    create = AsyncMock()
    client = openai_client(create)
    messages = [{"role": "user", "content": "Hi"}]
    options = {"stream": False, "max_tokens": 100, "_context_length": 1000}
    estimate = client.prepare_request(messages, {"max_tokens": 100, "_context_length": 1000})
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        role="assistant", content="Done", tool_calls=[]), finish_reason="stop")],
        model="test-model", usage=SimpleNamespace(prompt_tokens=estimate.input_tokens + 100,
                                                  completion_tokens=1, total_tokens=estimate.input_tokens + 101))
    create.return_value = response
    await client.achat(messages, **options)
    calibrated = client.prepare_request(messages, {"max_tokens": 100, "_context_length": 1000})
    assert calibrated.input_tokens == estimate.input_tokens + 100
    assert client._request_calibration.residual == 100


def test_exact_counter_sees_sdk_merge_without_transport_metadata() -> None:
    client = openai_client()
    def count(messages, options):
        assert options["late_notice"] == "Important " * 100
        assert not any(key in options for key in ("extra_body", "timeout", "extra_headers", "extra_query"))
        return 500
    request = client.prepare_request([{"role": "user", "content": "Hi"}], {
        "max_tokens": 10, "_context_length": 1000, "_token_counter": count,
        "extra_body": {"late_notice": "Important " * 100}, "timeout": 12,
        "extra_headers": {"x-test": "metadata"}, "extra_query": {"test": "metadata"}})
    assert request.input_tokens == 500
    assert request.options["timeout"] == 12


@pytest.mark.parametrize("factory", [openai_client, anthropic_client])
def test_sdk_overrides_are_resolved_before_capacity_output_and_shape(factory) -> None:
    client = factory()
    before = [{"role": "user", "content": "Original"}]
    seen = []
    def count(messages, options):
        seen.append((messages, options))
        assert options["model"] == "gpt-4o"
        assert options["max_tokens"] == 100
        assert "Override" in json.dumps(messages)
        return 127_901
    with pytest.raises(ContextAdmissionError) as failure:
        client.prepare_request(before, {"max_tokens": 10, "_context_length": 1_000_000,
            "_token_counter": count, "extra_body": {"model": "gpt-4o", "max_tokens": 100,
                "messages": [{"role": "user", "content": "Override"}]}})
    assert failure.value.budget == 127_900
    assert before == [{"role": "user", "content": "Original"}]
    assert len(seen) == 1


def test_forecast_does_not_reset_actual_calibration_or_reanimate_stale_callback() -> None:
    client = openai_client()
    messages = [{"role": "user", "content": "Hi"}]
    options = {"max_tokens": 100, "_context_length": 1000}
    initial = client.prepare_request(messages, options)
    initial.observe_usage({"prompt_tokens": initial.input_tokens + 50})
    client.prepare_request(messages, {**options, "_forecast": True, "response_format": {"type": "json_object"}})
    assert client.prepare_request(messages, options).input_tokens == initial.input_tokens + 50
    client.prepare_request(messages, {**options, "tool_choice": "none"})
    returned = client.prepare_request(messages, options)
    initial.observe_usage({"prompt_tokens": 999})
    assert client.prepare_request(messages, options).input_tokens == returned.input_tokens == initial.input_tokens


@pytest.mark.parametrize("enabled", [True, False])
def test_replay_requirement_follows_final_declared_thinking_mode(enabled) -> None:
    client = openai_client()
    messages = [{"role": "assistant", "content": "Legacy final without replay"}]
    request = client.prepare_request(messages, {"enable_thinking": not enabled,
        "extra_body": {"thinking": {"type": "enabled" if enabled else "disabled"}}})
    assert request.messages[0]["role"] == ("user" if enabled else "assistant")
    assert request.options["extra_body"]["thinking"]["type"] == ("enabled" if enabled else "disabled")
    assert messages[0]["role"] == "assistant"


def test_normalized_native_usage_is_idempotent_across_all_consumers() -> None:
    from leapflow.engine.turn_usage import TurnUsageTracker
    from leapflow.llm.services.telemetry import InferenceAttempt, ProviderAttempt, freeze_usage, normalize_usage, usage_totals

    raw = {"input_tokens": 100, "output_tokens": 50,
           "cache_read_input_tokens": 800, "cache_creation_input_tokens": 200}
    usage = normalize_usage(raw)
    assert usage["prompt_tokens"] == 1100 and usage["total_tokens"] == 1150
    assert normalize_usage(usage) == usage
    legacy = {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
              "cache_read_input_tokens": 800, "cache_creation_input_tokens": 200}
    assert normalize_usage(legacy)["total_tokens"] == 1150
    tracker = TurnUsageTracker()
    tracker.record_api_call(usage, call_id="call")
    tracker.record_api_call(usage, call_id="call")
    assert tracker.summary().prompt_tokens == 1100
    assert tracker.summary().total_tokens == 1150
    assert tracker.combined_usage()["combined"]["known_prompt_tokens"] == 1100
    attempt = InferenceAttempt("old", "old:1", "specialist", "anthropic", "model", "returned", 1,
                               usage_json=json.dumps(legacy))
    assert usage_totals([attempt])["specialist"]["known_prompt_tokens"] == 1100
    assert json.loads(freeze_usage(usage)) == usage
    partial = ProviderAttempt("stream", 1, "anthropic", "model")
    partial.observe(raw)
    partial.observe({"output_tokens": 75})
    assert json.loads(partial.usage_json)["total_tokens"] == 1175


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["nonstream", "collapsed", "raw", "sync"])
@pytest.mark.parametrize("overflow", [False, True])
async def test_internal_retry_reprepares_original_replay_and_readmits_generation(monkeypatch, mode, overflow):
    import httpx
    import openai
    from unittest.mock import Mock

    create = AsyncMock()
    client = openai_client(create)
    client._max_retries = 2
    original = {"role": "assistant", "content": "Original prose", "reasoning_content": "Private original"}
    scope = replay_scope("deepseek", client._base_url, client.model)
    messages = [attach_replay({"role": "assistant", "content": "Visible final"}, make_replay(scope, original))]
    seen = []
    def count(wire, options):
        seen.append((deepcopy(wire), deepcopy(options)))
        return 1000 if overflow and len(seen) == 2 else 20
    failure = openai.APITimeoutError(request=httpx.Request("POST", "https://example.invalid"))
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        role="assistant", content="Done", tool_calls=[]), finish_reason="stop")], model="changed-model", usage=None)
    async def chunks():
        yield SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", delta=SimpleNamespace(content="Done"))])
    create.side_effect = [failure, response if mode == "nonstream" else chunks()]
    sync_create = Mock(side_effect=[failure, response])
    client._sync = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=sync_create)))
    async def change_generation(attempt):
        client._model = "changed-model"
    monkeypatch.setattr(client, "_sleep_backoff", change_generation)
    monkeypatch.setattr("leapflow.llm.openai_provider.time.sleep", lambda delay: setattr(client, "_model", "changed-model"))
    async def invoke():
        options = {"max_tokens": 100, "_context_length": 1000, "_token_counter": count}
        if mode == "raw":
            return [part async for part in client.achat_stream(messages, enable_thinking=True, **options)]
        if mode == "sync":
            return client.chat(messages, stream=False, enable_thinking=True, **options)
        return await client.achat(messages, stream=mode == "collapsed", enable_thinking=True, **options)
    if overflow:
        with pytest.raises(ContextAdmissionError):
            await invoke()
    else:
        await invoke()
    assert len(seen) == 2
    assert seen[0][0] == [original]
    assert seen[1][0][0]["role"] == "user"
    assert "Visible final" in seen[1][0][0]["content"]
    assert "Private original" not in json.dumps(seen[1])
    assert seen[1][1]["model"] == "changed-model"
    assert (sync_create.call_count if mode == "sync" else create.await_count) == (1 if overflow else 2)
    assert messages[0]["content"] == "Visible final"


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True])
async def test_actual_sdk_transmission_matches_admitted_structure_and_byte_boundary(monkeypatch, native):
    if native:
        pytest.importorskip("anthropic")
    import httpx
    from dataclasses import replace
    from pathlib import Path
    from leapflow.llm.model_capabilities import ModelCapabilities
    from leapflow.llm.request_budget import sdk_wire_body

    captures = []
    def transport(request):
        captures.append(request.content)
        if native:
            body = {"id": "test", "type": "message", "role": "assistant", "model": "test-model",
                "content": [{"type": "text", "text": "Done"}], "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 20, "output_tokens": 1}}
        else:
            body = json.loads((Path(__file__).parent / "_fixtures/llm_responses/recorded_chat_completion.json")
                              .read_text(encoding="utf-8"))
            body["model"] = "test-model"
            body["choices"][0]["message"]["content"] = "Done"
            body["usage"].update(prompt_tokens=20, completion_tokens=1, total_tokens=21)
        return httpx.Response(200, json=body)
    http = httpx.AsyncClient(transport=httpx.MockTransport(transport))
    client = (AnthropicChat(api_key="test-only", model="test-model", base_url="https://example.invalid",
                max_tokens=64, async_http_client=http) if native else
              OpenAIChat(api_key="test-only", model="test-model", base_url="https://example.invalid/v1",
                max_tokens=64, async_http_client=http, provider="deepseek"))
    marker = {"type": "ephemeral"}
    messages = [{"role": "system", "content": [{"type": "text", "text": f"STATIC Ω {i}", "cache_control": marker} for i in range(6)]},
                {"role": "user", "content": [{"type": "text", "text": "Authorized 文档 Ω", "cache_control": marker}]}]
    options = {"max_tokens": 64, "extra_body": {"late_notice": "Keep the current constraint Ω"}}
    before = deepcopy(messages)
    caps = ModelCapabilities(context_length=100_000, max_output_tokens=64)
    monkeypatch.setattr(ModelCapabilityRegistry, "resolve", lambda self, model, base_url="": caps)
    prepared = client.prepare_request(messages, options)
    wire = sdk_wire_body(prepared.messages, prepared.options)
    expected = json.dumps(wire, ensure_ascii=False, separators=(",", ":")).encode()
    try:
        caps = replace(caps, max_request_bytes=len(expected))
        await client.achat(messages, stream=False, **options)
        assert len(captures) == 1 and len(captures[0]) == len(expected)
        assert json.loads(captures[0]) == wire
        assert captures[0].count(b'"cache_control"') == (4 if native else 0)
        caps = replace(caps, max_request_bytes=len(expected) - 1)
        with pytest.raises(RequestSizeError):
            await client.achat(messages, stream=False, **options)
        assert len(captures) == 1
        assert messages == before
    finally:
        await client.aclose()
