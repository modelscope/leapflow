# Copyright (c) Alibaba, Inc. and its affiliates.
"""Tests for compression provider isolation in the PCD cache-aware mechanism.

Integration tests that verify the dedicated compression provider is constructed
and used independently of the primary LLM provider, so compression traffic
does not pollute the main conversation prefix cache.

All providers are mocked — no real LLM tokens are consumed and no network
calls are made.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List
from unittest.mock import patch

import pytest

from conftest import make_settings
from leapflow.llm.base import LLMChatResponse
from leapflow.llm.replay import make_replay


# ── Mock providers ────────────────────────────────────────────────────────


class MockLLMProvider:
    """Tracking mock LLM provider that records all achat calls."""

    def __init__(self, name: str = "primary") -> None:
        self.name = name
        self.model = f"{name}-model"
        self.calls: List[dict] = []
        self._call_count = 0

    async def achat(
        self,
        messages: List[Dict[str, Any]],
        *,
        stream: bool = True,
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> Any:
        self.calls.append({"messages": deepcopy(messages), "kwargs": kwargs, "stream": stream,
                           "enable_thinking": enable_thinking})
        self._call_count += 1
        return LLMChatResponse(content="  Compressed summary of context.  ", model=self.model,
            usage={"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            replay=make_replay(self.name, {"role": "assistant", "content": f"{self.name} original"}))

    async def achat_stream(
        self,
        messages: List[Dict[str, Any]],
        *,
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        if False:
            yield ""  # pragma: no cover

    @property
    def call_count(self) -> int:
        return self._call_count


# ── Engine builder helper ─────────────────────────────────────────────────


def _build_engine(
    td: str,
    llm: Any,
    *,
    compression_provider: str = "",
    compression_model: str = "",
    compression_api_key: str = "",
    compression_base_url: str = "",
):
    """Build a base AgentEngine with configurable compression settings."""
    from leapflow.engine.engine import AgentEngine
    from leapflow.engine import build_default_registry
    from leapflow.memory import (
        EpisodicMemoryProvider,
        SemanticMemoryProvider,
        WorkingMemoryProvider,
    )
    from leapflow.platform.mock import MockBridge

    settings = make_settings(td)
    # Apply compression settings
    settings = replace(
        settings,
        workspace_root=Path(td),
        compression_provider=compression_provider,
        compression_model=compression_model,
        compression_api_key=compression_api_key,
        compression_base_url=compression_base_url,
    )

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


@pytest.mark.parametrize("config", [
    {},
    {"compression_model": "summary-model"},
    {"compression_provider": "deepseek"},
    {"compression_provider": "openai", "compression_model": "summary-model",
     "compression_api_key": "test-only", "compression_base_url": "https://compression.example/v1"},
])
def test_real_engine_constructs_compression_provider_from_effective_settings(tmp_path, config):
    primary, compression = MockLLMProvider("primary"), MockLLMProvider("compression")
    with patch("leapflow.llm.openai_provider.OpenAIChat", return_value=compression) as create:
        engine, memory = _build_engine(str(tmp_path), primary, **config)
    try:
        if not config:
            create.assert_not_called()
            assert engine._compression_provider is None
        else:
            create.assert_called_once_with(
                api_key=config.get("compression_api_key", engine._settings.llm_api_key),
                base_url=config.get("compression_base_url", engine._settings.llm_base_url),
                model=config.get("compression_model", engine._settings.llm_model),
                max_retries=engine._settings.llm_max_retries,
                provider=config.get("compression_provider") or None,
            )
            assert engine._compression_provider is compression
            assert engine._compression_provider is not primary
    finally:
        memory.close()


@pytest.mark.asyncio
async def test_constructor_failure_uses_primary_through_real_summary_callback(tmp_path):
    primary = MockLLMProvider("primary")
    with patch("leapflow.llm.openai_provider.OpenAIChat", side_effect=RuntimeError("offline constructor failure")):
        engine, memory = _build_engine(str(tmp_path), primary, compression_model="summary-model")
    try:
        assert engine._compression_provider is None
        assert await engine._compressor._config.summarize_fn("Summarize") == "Compressed summary of context."
        assert primary.call_count == 1
        record, = engine.usage_tracker.inference_records()
        assert record.tool_call_id == "context_compaction" and record.model == primary.model
    finally:
        await engine.drain_background()
        memory.close()


@pytest.mark.asyncio
async def test_summary_callback_resolves_live_provider_and_preserves_primary_replay(tmp_path):
    primary, compression = MockLLMProvider("primary"), MockLLMProvider("compression")
    engine, memory = _build_engine(str(tmp_path), primary)
    engine._prompt_assembler._begin_turn_context("Continue")
    engine._current_session_id = "owned"
    engine._active_frame = engine._build_root_frame("Continue")
    summarize = engine._compressor._config.summarize_fn
    try:
        response = await engine._learning_bridge.call_primary(primary, [{"role": "user", "content": "Continue"}], stream=False)
        frame_replay = engine._active_frame.metadata["_provider_replay"]
        assert frame_replay == response.replay
        engine._compression_provider = compression
        for index in range(3):
            assert await summarize(f"Summarize batch {index}") == "Compressed summary of context."
        assert primary.call_count == 1 and compression.call_count == 3
        for index, call in enumerate(compression.calls):
            assert call["messages"] == [{"role": "user", "content": f"Summarize batch {index}"}]
            assert call["stream"] is False and call["enable_thinking"] is False
            assert "_on_replay" not in call["kwargs"]
        assert engine._active_frame.metadata["_provider_replay"] is frame_replay
        records = engine.usage_tracker.inference_records()
        assert len(records) == 4
        assert [record.model for record in records] == [primary.model, *[compression.model] * 3]
        assert [record.tool_call_id for record in records] == ["", *["context_compaction"] * 3]
        assert all(record.scope.session_id == "owned" for record in records)
        assert engine.usage_tracker.summary().total_tokens == 440
        engine._compression_provider = None
        assert await summarize("Fallback summary") == "Compressed summary of context."
        assert primary.call_count == 2
        assert engine._active_frame.metadata["_provider_replay"] is frame_replay
        engine._llm = None
        assert await summarize("No provider") == ""
        assert len(engine.usage_tracker.inference_records()) == 5
    finally:
        await engine.drain_background()
        memory.close()


# ═══════════════════════════════════════════════════════════════════════════
# Session snapshot round-trip — DuckDB persistence
# ═══════════════════════════════════════════════════════════════════════════


class TestSessionSnapshotRoundTrip:
    """Snapshot persistence → retrieval → resume freeze cycle."""

    def test_snapshot_persist_and_retrieve(self, tmp_path: Path) -> None:
        """update_session_snapshot → get_session_snapshot round-trip."""
        from leapflow.storage.conversation_store import (
            DuckDBConversationStore,
            SessionSnapshot,
        )

        db_path = tmp_path / "conv.duckdb"
        store = DuckDBConversationStore(db_path)
        try:
            sid = "test-session-001"
            store.create_session(sid, title="Test Session")

            # Persist snapshot
            store.update_session_snapshot(
                sid,
                system_prompt="You are LeapFlow.",
                tool_schema='[{"function":{"name":"file_read"}}]',
                disclosure_level="full",
            )

            # Retrieve
            snapshot = store.get_session_snapshot(sid)
            assert snapshot is not None
            assert isinstance(snapshot, SessionSnapshot)
            assert snapshot.system_prompt == "You are LeapFlow."
            assert snapshot.tool_schema == '[{"function":{"name":"file_read"}}]'
            assert snapshot.disclosure_level == "full"
        finally:
            store.close()

    def test_snapshot_returns_none_for_legacy_session(self, tmp_path: Path) -> None:
        """Session without snapshot data returns None."""
        from leapflow.storage.conversation_store import DuckDBConversationStore

        db_path = tmp_path / "conv.duckdb"
        store = DuckDBConversationStore(db_path)
        try:
            sid = "legacy-session"
            store.create_session(sid)
            snapshot = store.get_session_snapshot(sid)
            assert snapshot is None
        finally:
            store.close()

    def test_snapshot_returns_none_for_nonexistent_session(self, tmp_path: Path) -> None:
        """Non-existent session → None."""
        from leapflow.storage.conversation_store import DuckDBConversationStore

        db_path = tmp_path / "conv.duckdb"
        store = DuckDBConversationStore(db_path)
        try:
            snapshot = store.get_session_snapshot("does-not-exist")
            assert snapshot is None
        finally:
            store.close()

    def test_snapshot_update_overwrites(self, tmp_path: Path) -> None:
        """A second update_session_snapshot overwrites the first."""
        from leapflow.storage.conversation_store import DuckDBConversationStore

        db_path = tmp_path / "conv.duckdb"
        store = DuckDBConversationStore(db_path)
        try:
            sid = "overwrite-session"
            store.create_session(sid)

            store.update_session_snapshot(sid, "prompt-v1", "schema-v1", "core")
            store.update_session_snapshot(sid, "prompt-v2", "schema-v2", "full")

            snapshot = store.get_session_snapshot(sid)
            assert snapshot is not None
            assert snapshot.system_prompt == "prompt-v2"
            assert snapshot.tool_schema == "schema-v2"
            assert snapshot.disclosure_level == "full"
        finally:
            store.close()
