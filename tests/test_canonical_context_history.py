# Copyright (c) Alibaba, Inc. and its affiliates.
"""Offline durable paging and cancellation-safe canonical compaction contracts."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from leapflow.engine.context.canonical_compaction import compact_canonical, forecast_growth
from leapflow.engine.context.context_compressor import CompressorConfig, ContextCompressor
from leapflow.engine.context.history import budgeted_history, session_ranges
from leapflow.engine.session.response_replay import ResponseReplay
from leapflow.storage.conversation_store import DuckDBConversationStore


@pytest.fixture
def store(tmp_path):
    owner = DuckDBConversationStore(tmp_path / "conversation.duckdb")
    owner.create_session("owned", cwd=str(tmp_path))
    try:
        yield owner
    finally:
        owner.close()


def engine_for(store, tmp_path, *, capacity=128_000):
    return SimpleNamespace(_conversation_store=store, _current_session_id="owned", _current_turn_id="active",
        active_context_length=capacity, _llm=None, _cancel_requested=False,
        _settings=SimpleNamespace(workspace_root=tmp_path, llm_max_output_tokens=64, context_hard_limit_ratio=1.0,
                                  session_persistence_enabled=True, recovery_turn_deadline_s=1.0),
        _active_frame=SimpleNamespace(metadata={}), _calibration_manager=MagicMock(), _usage_tracker=MagicMock(),
        _compressor=ContextCompressor(CompressorConfig()))


def add_turn(store, turn="old", text="x" * 3000):
    request = store.append_message("owned", "user", text, metadata={"turn_id": turn, "message_kind": "request"})
    answer = store.append_message("owned", "assistant", "answer " + text,
                                  metadata={"turn_id": turn, "message_kind": "final"})
    return [request, answer]


def history_messages(rows):
    return [{**ResponseReplay.stored_message(row), "_history": True, "_history_row": row} for row in rows]


@pytest.mark.asyncio
async def test_history_pages_beyond_startup_and_working_memory_limits(store, tmp_path):
    for index in range(260):
        add_turn(store, f"turn-{index}", f"constraint-{index}")
    engine = engine_for(store, tmp_path)
    result = await budgeted_history(engine, [{"role": "system", "content": "Instructions"},
                                             {"role": "user", "content": "Continue"}])
    users = [message["content"] for message in result if message["role"] == "user"]
    assert users == [*[f"constraint-{i}" for i in range(260)], "Continue"]
    again = await budgeted_history(engine, result)
    assert [message.get("_source_message_id") for message in again] == [message.get("_source_message_id") for message in result]


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity", [128_000, 256_000, 512_000, 1_000_000])
async def test_large_original_middle_constraint_survives_without_character_clipping(store, tmp_path, capacity):
    text = "a" * (capacity // 2) + "\nMIDDLE: preserve the temperature constraint Ω\n" + "b" * (capacity // 2)
    rows = add_turn(store, text=text)
    engine = engine_for(store, tmp_path, capacity=capacity)
    result = await budgeted_history(engine, [{"role": "user", "content": "Continue"}])
    assert result[0]["content"] == text
    assert result[0]["_source_message_id"] == rows[0].message_id
    assert engine._compressor.preflight_check(result, context_length=capacity) == result


@pytest.mark.asyncio
@pytest.mark.parametrize("protection", ["current", "open_tool", "pinned", "frozen", "projection"])
async def test_canonical_compaction_excludes_protected_and_unresolved_ranges(store, tmp_path, protection):
    rows = add_turn(store)
    messages = history_messages(rows)
    if protection == "current":
        for message in messages:
            message.pop("_history")
    elif protection == "open_tool":
        messages[-1].update(content="", tool_calls=[{"id": "pending", "function": {"name": "inspect", "arguments": "{}"}}])
    else:
        flag = {"pinned": "_pinned_evidence", "frozen": "_compressed_summary", "projection": "_generated_projection"}[protection]
        messages[0][flag] = True
    engine = engine_for(store, tmp_path, capacity=2400)
    engine._active_frame.metadata.update(canonical_messages=list(messages), context_round_tokens=0)
    summarize = AsyncMock(return_value="Must not replace protected work")
    engine._compressor._config.summarize_fn = summarize
    before = deepcopy(messages)

    assert await compact_canonical(engine, messages) == before
    summarize.assert_not_awaited()
    assert engine._active_frame.metadata["canonical_messages"] == before
    assert store.get_messages("owned") == rows


@pytest.mark.asyncio
async def test_canonical_summary_receives_full_tool_exchange_without_private_replay(store, tmp_path):
    import json
    from leapflow.llm.replay import make_replay

    arguments = '{ "path": "/src/main.py", "range": [1, 900] }'
    calls = [{"id": "inspect", "function": {"name": "file_read", "arguments": arguments}}]
    private = make_replay("scope", {"role": "assistant", "content": "", "reasoning_content": "PRIVATE REASONING"}).metadata()
    result = json.dumps({"ok": False, "error": "Traceback <module> Ω", "content": "x" * 60_000 + "MIDDLE CONSTRAINT Ω"})
    rows = [
        store.append_message("owned", "user", "Fix the database; preserve Ω", metadata={"turn_id": "old"}),
        store.append_message("owned", "assistant", "", tool_calls=calls,
                             metadata={"turn_id": "old", "_provider_replay": private}),
        store.append_message("owned", "tool", result, tool_call_id="inspect", metadata={"turn_id": "old"}),
        store.append_message("owned", "assistant", "The read failed; no fix was performed", metadata={"turn_id": "old"}),
    ]
    engine = engine_for(store, tmp_path, capacity=2400)
    messages = history_messages(rows)
    engine._active_frame.metadata.update(canonical_messages=list(messages), context_round_tokens=0)
    async def summarize(prompt):
        sources = json.loads(prompt.splitlines()[-1])
        assert [source["source_message_id"] for source in sources] == [row.message_id for row in rows]
        assert [source["content"] for source in sources] == [row.content for row in rows]
        assert sources[1]["tool_calls"] == calls
        assert sources[2]["tool_call_id"] == "inspect"
        assert "PRIVATE REASONING" not in prompt and "_provider_replay" not in prompt
        return "Read failed; the database remains unchanged. Preserve Ω."
    engine._compressor._config.summarize_fn = summarize

    compacted = await compact_canonical(engine, messages)
    assert engine._active_frame.metadata["context_compaction"]["recovery"] == "committed"
    assert len(compacted) == 1 and compacted[0]["_compressed_summary"]
    assert all(row.message_id in compacted[0]["content"] for row in rows)
    originals = store.get_messages("owned", active_only=False, message_ids=[row.message_id for row in rows])
    assert [row.content for row in originals] == [row.content for row in rows]
    assert originals[1].metadata["_provider_replay"] == private


def test_atomic_commit_is_idempotent_and_originals_remain_retrievable(store, tmp_path):
    rows = add_turn(store)
    summary = store.commit_summary("owned", rows, "Faithful summary", workspace_root=str(tmp_path))
    assert summary is not None
    assert store.commit_summary("owned", rows, "Different retry", workspace_root=str(tmp_path)) == summary
    assert store.page_messages("owned") == [summary]
    originals = store.get_messages("owned", active_only=False, message_ids=[row.message_id for row in rows])
    assert len(originals) == 2 and all(row.compacted and not row.active for row in originals)
    assert [row.content for row in originals] == [row.content for row in rows]


@pytest.mark.parametrize("mutation", ["pinned", "content", "inactive", "workspace"])
def test_atomic_commit_rejects_stale_and_foreign_sources(store, tmp_path, mutation):
    rows = add_turn(store)
    if mutation == "pinned":
        store._conn.execute("UPDATE conversation_messages SET metadata_json = '{\"pinned_evidence\":true}' WHERE message_id = ?",
                            [rows[0].message_id])
    elif mutation == "content":
        store._conn.execute("UPDATE conversation_messages SET content = 'changed' WHERE message_id = ?", [rows[0].message_id])
    elif mutation == "inactive":
        store._conn.execute("UPDATE conversation_messages SET active = FALSE WHERE message_id = ?", [rows[0].message_id])
    workspace = str(tmp_path / "foreign") if mutation == "workspace" else str(tmp_path)
    assert store.commit_summary("owned", rows, "Summary", workspace_root=workspace) is None
    assert not any(row.metadata.get("_compressed_summary") for row in store.get_messages("owned", active_only=False))


@pytest.mark.asyncio
async def test_compaction_awaits_responsive_work_and_commits_before_canonical_replay(store, tmp_path):
    rows = add_turn(store)
    engine = engine_for(store, tmp_path, capacity=2400)
    messages = [{"role": "system", "content": "Instructions"}, *history_messages(rows),
                {"role": "user", "content": "Continue"}]
    canonical = list(messages)
    engine._active_frame.metadata.update(canonical_messages=canonical, context_round_tokens=100)
    started, release = asyncio.Event(), asyncio.Event()
    prompts = []
    async def summarize(prompt):
        prompts.append(prompt)
        started.set()
        await release.wait()
        return "The historical answer preserved the original constraints."
    engine._compressor._config.summarize_fn = summarize
    task = asyncio.create_task(compact_canonical(engine, messages))
    await started.wait()
    await asyncio.sleep(0)
    assert not task.done() and canonical == messages
    assert all(row.active for row in store.get_messages("owned"))
    assert rows[0].content in prompts[0]  # Full original source, not a preview.
    release.set()
    result = await task
    assert any(message.get("_compressed_summary") for message in result)
    assert canonical == result
    assert engine._active_frame.metadata["context_compaction"]["saved_tokens"] > 0
    assert all(not row.active for row in store.get_messages("owned", active_only=False, message_ids=[r.message_id for r in rows]))


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["cancel", "generation", "source", "persistence", "timeout", "canonical", "owner", "config"])
async def test_uncommitted_compaction_retains_originals(store, tmp_path, failure):
    rows = add_turn(store)
    engine = engine_for(store, tmp_path, capacity=2400)
    messages = history_messages(rows)
    before = deepcopy(messages)
    engine._active_frame.metadata.update(canonical_messages=list(messages), context_round_tokens=100)
    started, release = asyncio.Event(), asyncio.Event()
    async def summarize(prompt):
        started.set()
        await release.wait()
        return "Faithful summary"
    engine._compressor._config.summarize_fn = summarize
    if failure == "timeout":
        engine._settings.recovery_turn_deadline_s = 0.01
    if failure == "persistence":
        def refuse(*args, **kwargs):
            raise OSError("test disk failure")
        store.commit_summary = refuse
    task = asyncio.create_task(compact_canonical(engine, messages))
    await started.wait()
    if failure == "cancel":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        if failure == "generation":
            engine._current_turn_id = "different-turn"
        elif failure == "canonical":
            engine._active_frame.metadata["canonical_messages"].append({"role": "user", "content": "new owner state"})
        elif failure == "owner":
            engine._active_frame.metadata["canonical_messages"] = list(messages)
        elif failure == "config":
            engine._settings.llm_max_output_tokens = 128
        elif failure == "source":
            store._conn.execute("UPDATE conversation_messages SET content = 'changed' WHERE message_id = ?", [rows[0].message_id])
        if failure != "timeout":
            release.set()
        assert await task == messages
    assert messages == before
    assert not any(row.metadata.get("_compressed_summary") for row in store.get_messages("owned"))
    if failure != "canonical":
        assert engine._active_frame.metadata["canonical_messages"] == messages


@pytest.mark.asyncio
async def test_no_occupancy_trigger_and_no_non_durable_eviction(store, tmp_path):
    rows = add_turn(store)
    engine = engine_for(store, tmp_path, capacity=2400)
    messages = history_messages(rows)
    called = MagicMock()
    engine._compressor._config.summarize_fn = called
    assert await compact_canonical(engine, messages) == messages
    called.assert_not_called()
    engine._active_frame.metadata["context_round_tokens"] = 0
    engine._settings.session_persistence_enabled = False
    assert await compact_canonical(engine, messages) == messages
    called.assert_not_called()
    assert engine._active_frame.metadata["context_compaction"]["recovery"] == "non_durable"


@pytest.mark.asyncio
async def test_frozen_discovery_is_chronological_and_append_only_across_budget_gap(store, tmp_path):
    first = store.commit_summary("owned", add_turn(store, "first", "first"), "FIRST", workspace_root=str(tmp_path))
    second = store.commit_summary("owned", add_turn(store, "second", "second"), "SECOND", workspace_root=str(tmp_path))
    add_turn(store, "too-large", "x" * 50_000)
    engine = engine_for(store, tmp_path, capacity=1200)
    result = await budgeted_history(engine, [{"role": "system", "content": "Instructions"},
                                             {"role": "user", "content": "Continue"}])
    frozen = [m for m in result if m.get("_compressed_summary")]
    assert [m["_source_message_id"] for m in frozen] == [first.message_id, second.message_id]
    assert any(m.get("_history_omission") for m in result)
    again = await budgeted_history(engine, result)
    assert [m for m in again if m.get("_compressed_summary")] == frozen
    assert sum(bool(m.get("_history_omission")) for m in again) == 1


def test_atomic_commit_rejects_incomplete_interval_and_changed_idempotent_source(store, tmp_path):
    rows = add_turn(store)
    middle = store.append_message("owned", "assistant", "inserted", metadata={"turn_id": "old"})
    store._conn.execute("UPDATE conversation_messages SET created_at = ? WHERE message_id = ?",
                        [(rows[0].created_at + rows[-1].created_at) / 2, middle.message_id])
    assert store.commit_summary("owned", rows, "Summary", workspace_root=str(tmp_path)) is None
    all_rows = store.get_messages("owned")
    summary = store.commit_summary("owned", all_rows, "Summary", workspace_root=str(tmp_path))
    assert summary is not None
    store._conn.execute("UPDATE conversation_messages SET content = 'mutated' WHERE message_id = ?", [rows[0].message_id])
    assert store.commit_summary("owned", all_rows, "Summary", workspace_root=str(tmp_path)) is None


def test_atomic_commit_rolls_back_insert_source_flags_and_session_counters(store, tmp_path, monkeypatch):
    rows = add_turn(store)
    before = store.get_session("owned")
    convert = store._row_to_message
    def fail_after_write(row):
        value = convert(row)
        if value.message_id.startswith("summary-"):
            raise OSError("test failure after source update")
        return value
    monkeypatch.setattr(store, "_row_to_message", fail_after_write)
    with pytest.raises(OSError):
        store.commit_summary("owned", rows, "Summary", workspace_root=str(tmp_path))
    assert store.get_messages("owned") == rows
    assert store.get_session("owned") == before


def test_growth_uses_only_likely_admitted_batch_bound(store, tmp_path):
    engine = engine_for(store, tmp_path)
    engine._effective_tool_result_budget = lambda: 300
    tools = [{"type": "function", "function": {"name": "inspect"}},
             {"type": "function", "function": {"name": "unrelated"}}]
    message = {"role": "assistant", "tool_calls": [{"function": {"name": "inspect"}}]}
    assert forecast_growth(engine, [message], tools, 10) == 364
    assert forecast_growth(engine, [{**message, "_history": True}], tools, 10) == 10
    assert forecast_growth(engine, [message], [], 10) == 10
    assert forecast_growth(engine, [message], tools, 500) == 500


@pytest.mark.asyncio
async def test_compaction_uses_remaining_turn_deadline_and_never_starts_after_exhaustion(store, tmp_path):
    import time
    from leapflow.engine.recovery.recovery_budget import RecoveryBudget
    from unittest.mock import AsyncMock

    engine = engine_for(store, tmp_path, capacity=2400)
    messages = history_messages(add_turn(store))
    engine._active_frame.metadata.update(canonical_messages=list(messages), context_round_tokens=0)
    clock = RecoveryBudget(turn_deadline_s=0.02)
    clock.start_deadline()
    engine._recovery_coordinator = SimpleNamespace(_budget=clock)
    cancelled = asyncio.Event()
    async def summarize(prompt):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
    engine._compressor._config.summarize_fn = summarize
    assert await compact_canonical(engine, messages) == messages
    assert cancelled.is_set()
    assert engine._active_frame.metadata["context_compaction"]["reason"] == "TimeoutError"
    engine._active_frame.metadata["context_round_tokens"] = 0
    clock._deadline_start = time.monotonic() - 1
    summarize = AsyncMock(return_value="Never called")
    engine._compressor._config.summarize_fn = summarize
    assert await compact_canonical(engine, messages) == messages
    summarize.assert_not_called()
    assert engine._active_frame.metadata["context_compaction"]["reason"] == "turn_deadline"
    clock.turn_deadline_s = 0
    assert clock.remaining_deadline_s() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["empty", "provider", "larger"])
async def test_summary_failure_fallback_retains_originals_and_references(store, tmp_path, failure):
    engine = engine_for(store, tmp_path, capacity=2400)
    rows = add_turn(store)
    messages = history_messages(rows)
    engine._active_frame.metadata.update(canonical_messages=list(messages), context_round_tokens=0)
    async def summarize(prompt):
        assert all(row.message_id in prompt and row.content in prompt for row in rows)
        if failure == "provider":
            raise RuntimeError("offline summarizer failure")
        return "" if failure == "empty" else "z" * 50_000
    engine._compressor._config.summarize_fn = summarize
    assert await compact_canonical(engine, messages) == messages
    assert engine._active_frame.metadata["canonical_messages"] == messages
    assert store.get_messages("owned") == rows
    assert engine._active_frame.metadata["context_compaction"]["saved_tokens"] == 0


def test_summary_sources_stop_before_protected_gap_and_summarizer_budget(store, tmp_path):
    from leapflow.engine.context.canonical_compaction import select_sources
    from leapflow.llm.request_budget import ContextAdmissionError

    first = history_messages(add_turn(store, "first"))
    pinned = history_messages(add_turn(store, "pinned"))
    pinned[0]["_pinned_evidence"] = True
    last = history_messages(add_turn(store, "last"))
    engine = engine_for(store, tmp_path)
    assert select_sources(engine, [*first, *pinned, *last], 100_000) == first
    class SmallSummarizer:
        def prepare_request(self, messages, options):
            assert first[0]["content"] in messages[0]["content"]
            raise ContextAdmissionError(3000, 1000)
    engine._compression_provider = SmallSummarizer()
    assert select_sources(engine, [*first, *last], 100_000) == []
    assert first[0]["content"] == store.get_messages("owned")[0].content


@pytest.mark.asyncio
async def test_capacity_reload_compacts_new_ranges_without_mutating_frozen_segments(store, tmp_path):
    frozen_row = store.commit_summary("owned", add_turn(store, "frozen", "old"), "EXACT Ω", workspace_root=str(tmp_path))
    frozen = {**ResponseReplay.stored_message(frozen_row), "_compressed_summary": True}
    rows = add_turn(store)
    engine = engine_for(store, tmp_path)
    messages = [frozen, *history_messages(rows), {"role": "user", "content": "Continue"}]
    canonical = list(messages)
    engine._active_frame.metadata.update(canonical_messages=canonical, context_round_tokens=0)
    summarize = AsyncMock(return_value="Faithful summary")
    engine._compressor._config.summarize_fn = summarize
    assert await compact_canonical(engine, messages) == messages
    summarize.assert_not_awaited()
    engine.active_context_length = 2400
    engine._compressor.reconfigure(token_budget=2400, context_length=2400)
    engine._active_frame.metadata["context_round_tokens"] = 0
    result = await compact_canonical(engine, messages)
    summarize.assert_awaited_once()
    assert store.get_messages("owned", message_ids=[frozen_row.message_id]) == [frozen_row]
    assert sum(m.get("_source_message_id") == frozen_row.message_id for m in canonical) == 1
    assert [m for m in canonical if m.get("_source_message_id") == frozen_row.message_id] == [frozen]
    assert [m for m in result if m.get("_source_message_id") == frozen_row.message_id] == [frozen]
    assert engine._active_frame.metadata["context_compaction"]["saved_tokens"] > 0


@pytest.mark.asyncio
async def test_paging_keeps_complete_tool_exchange_and_excludes_unbound_evidence(store, tmp_path):
    store.append_message("owned", "user", "Inspect", metadata={"turn_id": "old"})
    store.append_message("owned", "assistant", "", tool_calls=[{"id": "call", "function": {"name": "inspect", "arguments": "{}"}}],
                         metadata={"turn_id": "old", "message_kind": "execution"})
    store.append_message("owned", "tool", "Result", tool_call_id="call", metadata={"turn_id": "old"})
    store.append_message("owned", "tool", "PRIVATE UNBOUND EVIDENCE", metadata={"turn_id": "old"})
    store.append_message("owned", "assistant", "Finished", metadata={"turn_id": "old", "message_kind": "final"})
    ranges = [group async for group in session_ranges(engine_for(store, tmp_path))]
    assert len(ranges) == 1
    assert [message["role"] for message in ranges[0]] == ["user", "assistant", "tool", "assistant"]
    assert "PRIVATE UNBOUND EVIDENCE" not in str(ranges)


@pytest.mark.asyncio
async def test_incomplete_page_tail_does_not_absorb_older_closed_turn(store, tmp_path):
    rows = add_turn(store, "complete", "CONSTRAINT Ω")
    for index in range(150):
        store.append_message("owned", "assistant", "orphaned", metadata={"turn_id": f"orphan-{index}"})
    ranges = [group async for group in session_ranges(engine_for(store, tmp_path))]
    assert len(ranges) == 1
    assert [message["_source_message_id"] for message in ranges[0]] == [row.message_id for row in rows]


@pytest.mark.asyncio
async def test_omission_notice_has_final_wire_headroom_and_preserves_pinned_frozen_sources(store, tmp_path):
    from leapflow.llm.request_budget import admit_request
    from leapflow.engine.context.history import measure_request

    frozen_row = store.commit_summary("owned", add_turn(store, "frozen", "old"), "EXACT Ω", workspace_root=str(tmp_path))
    pinned = add_turn(store, "pinned", "PINNED CONSTRAINT Ω")
    for row in pinned:
        store._conn.execute("UPDATE conversation_messages SET metadata_json = ? WHERE message_id = ?",
                            ['{"turn_id":"pinned","pinned_evidence":true}', row.message_id])
    omitted = add_turn(store, "unfit", "x" * 5000)
    for index in range(3):
        add_turn(store, f"recent-{index}", "y" * 200)
    engine = engine_for(store, tmp_path, capacity=1500)
    class ExactProvider:
        def prepare_request(self, messages, options):
            def count(wire, shaped):
                return 100 + sum(len(message.get("content", "")) for message in wire)
            return admit_request(messages, options, context_length=1500, output_tokens=64,
                                 tokens_per_image=1600, token_counter=count)
    engine._llm = ExactProvider()
    current = [{"role": "system", "content": "Instructions"}, {"role": "user", "content": "Continue"}]
    result = await budgeted_history(engine, current, [{"name": "inspect"}])
    assert all(any(m.get("_source_message_id") == row.message_id for m in result) for row in pinned)
    assert any(m.get("_source_message_id") == frozen_row.message_id for m in result)
    notices = [message for message in result if message.get("_history_omission")]
    assert len(notices) == 1
    assert all(row.message_id in notices[0]["content"] for row in omitted)
    used, budget = measure_request(engine, result)
    assert used <= budget
    again = await budgeted_history(engine, result)
    assert [m.get("_source_message_id") for m in again] == [m.get("_source_message_id") for m in result]
    assert store.get_messages("owned", active_only=False, message_ids=[r.message_id for r in omitted]) == omitted
