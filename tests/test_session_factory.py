# Copyright (c) Alibaba, Inc. and its affiliates.
"""Tests for the Stage 3 per-session engine factory (P3-1).

Proves the shallow-copy factory isolates the concurrency-corrupting substrate
(working memory + per-turn state + idempotency ledger) while sharing stateless
services, and that two per-session engines run concurrent turns without the
cross-contamination the single shared engine exhibits (Stage 1c).
"""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import pytest

from conftest import make_settings


def _build_base_engine(td: str, llm):
    from leapflow.engine.engine import AgentEngine
    from leapflow.engine import build_default_registry
    from leapflow.memory import (
        EpisodicMemoryProvider,
        SemanticMemoryProvider,
        WorkingMemoryProvider,
    )
    from leapflow.platform.mock import MockBridge

    settings = make_settings(td)
    rpc = MockBridge()
    wm = WorkingMemoryProvider(max_tokens=1024)
    lt = SemanticMemoryProvider(source=settings.duckdb_path)
    imm = EpisodicMemoryProvider()

    class _Simple:
        def classify(self, *a, **k):
            return "simple"

        async def aclassify(self, *a, **k):
            return "simple"

    reg = build_default_registry(rpc, llm, wm, lt)
    engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, _Simple())
    return engine, lt


class _EchoLLM:
    """Returns the last user message as plain-text content (input-derived).

    Plain text with no tool call is treated as the final answer by the unified
    loop, so the turn terminates in one round and the output reflects only this
    turn's own input — making cross-contamination directly observable.
    """

    async def achat(self, messages, *, stream=True, enable_thinking=False, **kwargs):
        from leapflow.llm.base import LLMChatResponse
        user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user = str(m.get("content") or "")
                break
        return LLMChatResponse(content=user)

    async def achat_stream(self, messages, *, enable_thinking=False, **kwargs):
        if False:
            yield ""


def test_build_session_engine_isolates_substrate() -> None:
    from leapflow.engine.session.session_factory import build_session_engine
    from leapflow.memory import WorkingMemoryProvider

    with tempfile.TemporaryDirectory() as td:
        base, lt = _build_base_engine(td, _EchoLLM())
        try:
            wm_a = WorkingMemoryProvider(max_tokens=512)
            wm_b = WorkingMemoryProvider(max_tokens=512)
            a = build_session_engine(
                base,
                session_id="sess-a",
                working_memory=wm_a,
                workspace_root="/tmp/work-a",
            )
            b = build_session_engine(
                base,
                session_id="sess-b",
                working_memory=wm_b,
                workspace_root="/tmp/work-b",
            )

            # Fresh, distinct per-session substrate.
            assert a._wm is wm_a and b._wm is wm_b and a._wm is not b._wm
            assert a._tool_execution_ledger is not b._tool_execution_ledger
            assert a._current_session_id == "sess-a" and b._current_session_id == "sess-b"
            assert a._settings.workspace_root == Path("/tmp/work-a").resolve()
            assert b._settings.workspace_root == Path("/tmp/work-b").resolve()
            assert a._settings is not b._settings and a._settings is not base._settings
            assert base._settings.workspace_root != Path("/tmp/work-a").resolve()
            assert a._active_frame is None and b._active_frame is None
            assert a._cancel_requested is False and b._cancel_requested is False

            # Stateless services shared by reference (not duplicated).
            assert a._llm is b._llm is base._llm

            # Working-memory isolation: a write to A is invisible to B.
            a._wm.remember_chat({"role": "user", "content": "only-in-A"})
            assert len(list(b._wm.as_chat_messages())) == 0
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_session_and_child_compressors_preserve_config_and_live_owner() -> None:
    from leapflow.engine.context.context_compressor import CompressorConfig, ContextCompressor
    from leapflow.engine.session.session_factory import build_child_session_engine, build_session_engine
    from leapflow.llm.base import LLMChatResponse
    from leapflow.llm.services.telemetry import current_capture
    from leapflow.memory import WorkingMemoryProvider
    from leapflow.layout import workspace_id_for_path

    class CompressionBoundary(_EchoLLM):
        def __init__(self):
            self.scopes = []

        async def achat(self, messages, **options):
            self.scopes.append(current_capture().scope)
            return LLMChatResponse(content="Summary", usage={})

    async def archive(messages):
        raise AssertionError("Child must not borrow parent archive authority")

    with tempfile.TemporaryDirectory() as td:
        llm = CompressionBoundary()
        base, lt = _build_base_engine(td, llm)
        try:
            config = CompressorConfig(context_length=128_000, trim_threshold_chars=2700,
                summarize_threshold_messages=19, archive_fn=archive,
                summarize_fn=base._make_compression_summarize_fn())
            # Runtime overrides and the unscaled base must survive cloning.
            config.trim_threshold_chars = 7100
            config.summarize_threshold_messages = 21
            base._compressor = ContextCompressor(config)
            original = {key: value for key, value in vars(config).items() if key != "summarize_fn"}
            engines = [build_session_engine(base, session_id=sid,
                working_memory=WorkingMemoryProvider(max_tokens=512), workspace_root=Path(td) / sid)
                for sid in ("parent-a", "parent-b")]
            for engine in engines:
                cloned = engine._compressor._config
                assert cloned is not config and cloned.enabled_stages is not config.enabled_stages
                assert {key: value for key, value in vars(cloned).items() if key != "summarize_fn"} == original
                assert cloned.archive_fn is archive
            engines[0]._compressor._config.enabled_stages.remove("archive")
            assert "archive" in engines[1]._compressor._config.enabled_stages
            assert "archive" in config.enabled_stages
            frame = engines[0]._build_child_frame("Independent analysis", depth=1)
            child = build_child_session_engine(engines[0], frame)
            assert child._compressor._config.archive_fn is None
            assert child._compressor._config.trim_threshold_chars == 7100
            assert child._compressor._config._base_trim_threshold == config._base_trim_threshold
            assert engines[0]._compressor._config.archive_fn is archive
            for engine in [*engines, child]:
                assert await engine._compressor._config.summarize_fn("Summarize") == "Summary"
                assert engine._usage_tracker.combined_usage()["primary"]["calls"] == 1
            assert [scope.session_id for scope in llm.scopes] == ["parent-a", "parent-b", frame.session_id]
            assert llm.scopes[2].workspace_id == workspace_id_for_path(engines[0]._settings.workspace_root)
            assert not base._usage_tracker.inference_records()
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_concurrent_session_engines_are_isolated() -> None:
    from leapflow.engine.session.session_factory import build_session_engine
    from leapflow.memory import WorkingMemoryProvider

    with tempfile.TemporaryDirectory() as td:
        base, lt = _build_base_engine(td, _EchoLLM())
        try:
            a = build_session_engine(
                base,
                session_id="A",
                working_memory=WorkingMemoryProvider(max_tokens=512),
                workspace_root="/tmp/work-a",
            )
            b = build_session_engine(
                base,
                session_id="B",
                working_memory=WorkingMemoryProvider(max_tokens=512),
                workspace_root="/tmp/work-b",
            )
            out_a, out_b = await asyncio.gather(
                a._unified_tool_loop("MARKER-AAA-111"),
                b._unified_tool_loop("MARKER-BBB-222"),
            )
            # Per-session engines must not cross-contaminate (contrast Stage 1c).
            assert "111" in out_a and "222" not in out_a
            assert "222" in out_b and "111" not in out_b
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_concurrent_evidence_calls_preserve_workspace_session_and_call_count(tmp_path) -> None:
    import json
    from leapflow.engine.session.session_factory import build_session_engine
    from leapflow.llm.services.telemetry import current_capture
    from leapflow.memory import EpisodicMemoryProvider, WorkingMemoryProvider
    from leapflow.platform.event_bus import EventBus
    from leapflow.storage.conversation_store import DuckDBConversationStore

    class CapturingLLM(_EchoLLM):
        def __init__(self):
            self.calls = []

        async def achat(self, messages, **kwargs):
            self.calls.append((current_capture().scope.session_id, json.dumps(messages, default=str)))
            await asyncio.sleep(0)
            return await super().achat(messages, **kwargs)

    llm = CapturingLLM()
    base, memory = _build_base_engine(str(tmp_path), llm)
    bus = EventBus(EpisodicMemoryProvider(), WorkingMemoryProvider())
    store = DuckDBConversationStore(tmp_path / "shared.duckdb")
    base.set_event_bus(bus)
    base.set_conversation_store(store)
    a, b = [build_session_engine(base, session_id=identity,
        working_memory=WorkingMemoryProvider(max_tokens=4096), workspace_root=tmp_path / identity)
        for identity in ("a", "b")]
    try:
        await asyncio.gather(a.run("operator-a reports unbound contact"), b.run("operator-b reports contact unknown"))
        calls = dict(llm.calls)
        assert len(llm.calls) == 2  # Evidence retention/reconciliation adds no mandatory model call.
        assert "operator-a" in calls["a"] and "operator-b" not in calls["a"]
        assert "operator-b" in calls["b"] and "operator-a" not in calls["b"]
        for engine, other in ((a, b), (b, a)):
            assert engine._session_evidence and engine._session_evidence is not other._session_evidence
            assert engine._prompt_assembler is not other._prompt_assembler
            assert all(row["session_id"] == engine._current_session_id for row in engine._session_evidence.values())
            assert not engine._session_persistence.evidence_detail(other._current_session_id)["ok"]
            assert engine._usage_tracker.combined_usage()["primary"]["calls"] == 1
        assert not base._session_evidence and not base._usage_tracker.inference_records()
        assert not bus._event_buffer
    finally:
        await a._session_persistence.drain_background()
        await b._session_persistence.drain_background()
        await bus.shutdown()
        store.close()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_guard", [False, True])
async def test_concurrent_session_guardrail_baselines_are_independent(custom_guard) -> None:
    """Starting B in another workspace cannot reset A's active-turn call budget."""
    from leapflow.engine.session.session_factory import build_session_engine
    from leapflow.engine.tools.tool_guardrails import CompositeGuardrail, TurnCapGuard
    from leapflow.memory import WorkingMemoryProvider

    class CustomGuard:
        def __init__(self) -> None:
            self.cap = TurnCapGuard(max_calls=3, hard_max_calls=5)

        def check(self, history):
            return self.cap.check(history)

        def reset(self):
            self.cap.reset()

    def history(count: int) -> list[dict]:
        return [{"role": "assistant", "tool_calls": [
            {"id": str(index), "function": {"name": "read", "arguments": {"index": index}}},
        ]} for index in range(count)]

    with tempfile.TemporaryDirectory() as td:
        base, lt = _build_base_engine(td, _EchoLLM())
        try:
            base._guardrail = CustomGuard() if custom_guard else CompositeGuardrail(
                guards=[TurnCapGuard(max_calls=3, hard_max_calls=5)],
            )
            base._guardrail.check(history(120))
            base._last_guardrail_halt = object()
            a, b = [build_session_engine(
                base, session_id=name, working_memory=WorkingMemoryProvider(max_tokens=512),
                workspace_root=f"/tmp/work-{name}",
            ) for name in ("a", "b")]
            assert a._guardrail is not b._guardrail and a._guardrail is not base._guardrail
            assert a._last_guardrail_halt is b._last_guardrail_halt is None
            a_started, b_started = asyncio.Event(), asyncio.Event()

            async def run_a():
                assert not a._guardrail.check(history(120)).violated  # Fresh baseline.
                a_started.set()
                await asyncio.wait_for(b_started.wait(), timeout=2)
                violation = a._guardrail.check(history(123))
                assert violation.violated and violation.reason.endswith("(3/3)")
                assert a._current_session_id == "a"

            async def run_b():
                await asyncio.wait_for(a_started.wait(), timeout=2)
                b._guardrail.reset()
                assert not b._guardrail.check(history(200)).violated
                b_started.set()
                await asyncio.sleep(0)
                assert not b._guardrail.check(history(201)).violated
                assert b._current_session_id == "b"

            await asyncio.gather(run_a(), run_b())
            assert a._settings.workspace_root != b._settings.workspace_root
            assert not base._guardrail.check(history(122)).violated
        finally:
            lt.close()


def test_fresh_composite_guardrail_restores_soft_cap_without_mutating_original() -> None:
    from leapflow.engine.tools.tool_guardrails import CompositeGuardrail, TurnCapGuard

    cap = TurnCapGuard(max_calls=3, hard_max_calls=8)
    guard = CompositeGuardrail(guards=[cap])
    guard.check([])
    assert guard.extend_turn_cap(2) == 5
    fresh = guard.fresh()
    assert fresh._guards[0] is not cap
    assert fresh._guards[0].cap == 3 and cap.cap == 5
    assert not fresh.check([]).violated
    assert fresh.extend_turn_cap(3) == 6 and cap.cap == 5
    assert CompositeGuardrail(guards=[CustomNoCapGuard()]).extend_turn_cap(3) is None


class CustomNoCapGuard:
    def check(self, history):
        from leapflow.engine.tools.tool_guardrails import GuardrailViolation
        return GuardrailViolation(violated=False)

    def reset(self):
        pass


def test_ensure_session_creates_a_provided_session_id() -> None:
    """A daemon-bound (client-owned) session id is created-if-not-exists, so a
    distinct per-TUI session persists even though the engine did not mint it."""
    from types import SimpleNamespace

    with tempfile.TemporaryDirectory() as td:
        base, lt = _build_base_engine(td, _EchoLLM())
        try:
            class _Store:
                def __init__(self) -> None:
                    self.created: list = []
                    self._sessions: dict = {}
                    self.messages: list = []

                def get_session(self, sid):
                    return self._sessions.get(sid)

                def create_session(self, sid, **kw):
                    self._sessions[sid] = SimpleNamespace(session_id=sid)
                    self.created.append(sid)
                    return self._sessions[sid]

                def append_message(self, sid, role, content, **kw):
                    self.messages.append((sid, role))

            store = _Store()
            base._conversation_store = store
            base._settings = SimpleNamespace(session_persistence_enabled=True, llm_model="m")
            # Simulate the daemon binding the engine to a client-provided id.
            base._current_session_id = "client-owned-id"
            assert base._session_persistence._ensure_session("hello there") == "client-owned-id"
            assert store.created == ["client-owned-id"]        # created for the provided id
            assert ("client-owned-id", "user") in store.messages
            # A second turn reuses the existing session (no duplicate create).
            base._session_persistence._ensure_session("second message")
            assert store.created == ["client-owned-id"]
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_parallel_tools_are_bounded_by_max_parallel() -> None:
    """TC-P1: read-only tools in one batch run concurrently but never exceed
    agent.max_parallel_tools in flight at once."""
    from dataclasses import replace

    from leapflow.engine.tools.execution_trace import ExecutionTrace
    from leapflow.engine.tools.tool_concurrency import ToolCall

    with tempfile.TemporaryDirectory() as td:
        base, lt = _build_base_engine(td, _EchoLLM())
        try:
            base._settings = replace(base._settings, agent_max_parallel_tools=2)
            in_flight = 0
            peak = 0

            async def _stub(tool_call_dict, handlers, *, tool_call_id):
                nonlocal in_flight, peak
                in_flight += 1
                peak = max(peak, in_flight)
                await asyncio.sleep(0.02)
                in_flight -= 1
                return {"ok": True}

            base._tool_dispatch._execute_tool_with_ledger = _stub  # type: ignore[assignment]
            calls = [ToolCall(id=f"c{i}", name="file_read", arguments={"path": f"/x{i}.py"}) for i in range(5)]
            await base._tool_dispatch._execute_tools_concurrent(calls, {}, trace=ExecutionTrace(), messages=[])
            assert peak == 2  # 5 read-only calls, capped at 2 concurrent
        finally:
            lt.close()
