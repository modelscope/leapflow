# Copyright (c) Alibaba, Inc. and its affiliates.
"""Scenario-based tests for the memory subsystem and storage layer."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
import duckdb

from leapflow.domain.trajectory import (
    ActionType,
    RawAction,
    StateSnapshot,
    Trajectory,
    TrajectoryStep,
)
from leapflow.memory import (
    EpisodicMemoryProvider, SemanticMemoryProvider, WorkingMemoryProvider,
)
from leapflow.memory.providers.working import resolve_working_memory_max_tokens
from leapflow.memory.manager import MemoryManager
from leapflow.memory.protocol import MemoryEntry, MemoryKind, SignalDomain
from leapflow.platform.event_bus import EventBus
from leapflow.platform.protocol import EventTypes
from leapflow.storage.skill_library import StoredSkill
from leapflow.storage.connection import LocalConnectionHolder
from leapflow.storage.duckdb_connect import DatabaseLockedError


# ── Storage lock fallback ───────────────────────────────────────────


def test_connection_holder_uses_volatile_duckdb_when_primary_is_locked(
    tmp_path,
    monkeypatch,
) -> None:
    import leapflow.storage.connection as connection_module

    primary_path = tmp_path / "leap.duckdb"
    original_connect = connection_module._lock_aware_connect

    def flaky_connect(db_path: Path):
        if Path(db_path) == primary_path:
            raise DatabaseLockedError(primary_path, RuntimeError("locked"))
        return original_connect(db_path)

    monkeypatch.setattr(connection_module, "_lock_aware_connect", flaky_connect)

    holder = LocalConnectionHolder(primary_path, volatile_on_lock=True)
    conn = holder.connection
    volatile_path = holder.db_path

    try:
        assert holder.is_volatile is True
        assert holder.locked_error is not None
        assert volatile_path != primary_path
        assert volatile_path.name == "leap.duckdb"
        assert conn.execute("SELECT 1").fetchone() == (1,)
        assert volatile_path.exists()
    finally:
        holder.close()

    assert volatile_path.exists() is False


def test_write_buffer_drops_permanent_failures(tmp_path) -> None:
    from leapflow.storage.write_buffer import WriteBuffer

    db_path = tmp_path / "buffer.duckdb"
    conn = duckdb.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE items(id INTEGER PRIMARY KEY)")
        buffer = WriteBuffer(lambda: conn, max_count=10)
        buffer.append("bad-sql", "INSERT INTO missing_table VALUES (?)", [1])

        assert buffer.flush() == 0
        assert buffer.pending == 0
    finally:
        conn.close()


# ── Working memory ─────────────────────────────────────────────────


def test_working_memory_chat_roundtrip() -> None:
    wm = WorkingMemoryProvider(max_tokens=2048)
    wm.remember_chat({"role": "user", "content": "hello"})
    wm.remember_chat({"role": "assistant", "content": "hi there"})

    msgs = wm.as_chat_messages()
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"] == "hello"
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["content"] == "hi there"


def test_working_memory_overflow() -> None:
    wm = WorkingMemoryProvider(max_tokens=64)
    for i in range(50):
        wm.remember_chat({"role": "user", "content": f"message-{i} " + "x" * 200})

    msgs = wm.as_chat_messages()
    assert len(msgs) < 50
    assert msgs[-1]["content"].startswith("message-49")
    assert wm.evicted_messages > 0


def test_working_memory_auto_budget_scales_with_context_window() -> None:
    assert resolve_working_memory_max_tokens(0, 32_000) == 16_384
    assert resolve_working_memory_max_tokens(0, 1_000_000) == 125_000
    assert resolve_working_memory_max_tokens(0, 2_000_000) == 131_072
    assert resolve_working_memory_max_tokens(12_000, 1_000_000) == 12_000


def test_working_memory_snapshot_exposes_retention_and_eviction() -> None:
    wm = WorkingMemoryProvider(max_tokens=64)
    wm.remember_chat({"role": "user", "content": "x" * 400})
    snapshot = wm.snapshot()
    assert snapshot["max_tokens"] == 64
    assert snapshot["token_count"] <= 64
    assert snapshot["evicted_messages"] >= 1


def test_session_resume_restores_persisted_tool_evidence(tmp_path) -> None:
    from dataclasses import replace
    from test_session_factory import _build_base_engine, _EchoLLM
    from leapflow.storage.conversation_store import DuckDBConversationStore

    engine, memory = _build_base_engine(str(tmp_path), _EchoLLM())
    engine._settings = replace(engine._settings, workspace_root=tmp_path)
    store = DuckDBConversationStore(tmp_path / "conversation.duckdb")
    engine.set_conversation_store(store)
    try:
        store.create_session("session-1", cwd=str(tmp_path))
        store.append_message("session-1", "user", "Research the topic",
                             metadata={"turn_id": "turn-1", "message_kind": "request"})
        evidence = store.append_message("session-1", "tool",
            '{"ok": true, "kind": "web_fetch_evidence", "text": "source finding"}',
            tool_name="web_fetch", metadata={"turn_id": "turn-1"})
        store.append_message("session-1", "assistant", "Initial findings",
                             metadata={"turn_id": "turn-1", "message_kind": "final"})
        assert engine.load_session("session-1") is True
        restored = "\n".join(str(message["content"]) for message in engine._wm.as_chat_messages())
        assert "source finding" not in restored
        assert len(engine._wm.completed_dialogue()) == 2
        detail = engine._session_persistence.evidence_detail("session-1", message_ids=[evidence.message_id])
        assert "source finding" in detail["messages"][0]["content"]
        assert detail["messages"][0]["metadata"]["turn_id"] == "turn-1"
        assert not engine._session_persistence.evidence_detail("foreign", message_ids=[evidence.message_id])["ok"]
        engine._settings = replace(engine._settings, workspace_root=tmp_path / "foreign")
        assert not engine.load_session("session-1")
    finally:
        store.close()
        memory.close()


def test_persisted_evidence_is_independent_of_prompt_result_budget(tmp_path) -> None:
    import json
    from dataclasses import replace
    from test_session_factory import _build_base_engine, _EchoLLM
    from leapflow.storage.conversation_store import DuckDBConversationStore

    engine, memory = _build_base_engine(str(tmp_path), _EchoLLM())
    engine._settings = replace(engine._settings, workspace_root=tmp_path)
    store = DuckDBConversationStore(tmp_path / "evidence.duckdb")
    engine.set_conversation_store(store)
    engine._current_session_id = "owned"
    engine._current_turn_id = "origin"
    payload = {"ok": True, "result": {"description": "x" * 2000},
               "evidence": {"status": "retained", "kind": "image", "artifact_id": "owned-image"}}
    try:
        store.create_session("owned", cwd=str(tmp_path))
        engine._session_persistence._persist_message(
            "owned", "tool", '{"ok": true, "truncated": true}', tool_name="capture",
            evidence_payload=payload, metadata={"source_chars": len(json.dumps(payload)), "truncated": True})
        row = store.get_messages("owned")[0]
        assert json.loads(row.content) == payload
        local = engine._session_persistence.evidence_detail("owned", message_ids=[row.message_id])
        record = local["messages"][0]
        assert json.loads(record["content"])["evidence"]["artifact_id"] == "owned-image"
        assert record["metadata"]["turn_id"] == "origin"
        assert record["metadata"]["prompt_retained_chars"] < record["metadata"]["retained_chars"]
        assert record["metadata"]["prompt_truncated"] is True
        assert record["metadata"]["truncated"] is False
        assert "owned-image" not in engine._session_persistence.historical_evidence_context()
        assert engine.load_session("owned")
        assert "owned-image" not in json.dumps(engine._wm.as_chat_messages())
        assert engine._session_persistence.evidence_detail("owned", message_ids=[row.message_id])["messages"]
    finally:
        store.close()
        memory.close()


@pytest.mark.asyncio
async def test_task_evidence_byte_budget_privacy_and_exact_attribution(tmp_path) -> None:
    import json
    from dataclasses import replace
    from conftest import make_settings
    from leapflow.domain.events import RecordScope
    from leapflow.engine.context.evidence import admit_evidence, admitted_value, admission_parts, tool_envelope
    from leapflow.privacy.policy import PrivacyManager

    settings = make_settings(str(tmp_path))
    scope = RecordScope("default", "workspace-a", "session-a")
    immediate, working = EpisodicMemoryProvider(), WorkingMemoryProvider()
    bus = EventBus(immediate, working, privacy_filter=PrivacyManager())
    # Multi-byte text and quoting count toward the wire budget, not Python character count.
    payload = {f"reading-{index}": "測定値" * 220 for index in range(10)}
    payload.update(side_effect_state="unknown", image_base64="encoded-media", password="sensitive-value")
    envelope = tool_envelope(scope, "capture", "source-a", {"device_id": "arm-a"}, payload)
    parts = admission_parts(envelope)
    assert len(parts) > 1
    from leapflow.engine.context.evidence import envelope_payload
    assert all(len(json.dumps(envelope_payload(part), ensure_ascii=False).encode("utf-8")) <= 16384 for part in parts)
    receipt = await admit_evidence(bus, settings, envelope)
    assert receipt["admitted"]
    record = {"session_id": scope.session_id, "metadata": {"task_evidence": receipt}}
    expanded = admitted_value(record, scope)
    assert expanded["reading-9"] == payload["reading-9"]
    assert expanded["side_effect_state"] == "unknown"
    assert "sensitive-value" not in json.dumps(receipt)
    assert "encoded-media" not in json.dumps(receipt)
    assert not admitted_value(record, replace(scope, session_id="foreign"))
    assert not (await admit_evidence(bus, settings, envelope))["admitted"]
    assert (await admit_evidence(bus, settings, replace(envelope, scope=replace(scope, session_id="session-b"))))["admitted"]
    # The private pipeline must never deliver another client's source to global memory.
    assert not working.as_chat_messages()
    assert not bus._event_buffer
    protected = tool_envelope(scope, "capture", "protected", {}, {"text": "password: do-not-retain", "ok": True})
    protected_receipt = await admit_evidence(bus, settings, protected)
    assert "do-not-retain" not in json.dumps(protected_receipt)
    assert "REDACTED" in json.dumps(protected_receipt)
    await bus.shutdown()


@pytest.mark.parametrize("encoded", [False, True])
def test_native_wrapped_evidence_preserves_source_metadata(encoded) -> None:
    import json
    from leapflow.domain.events import RecordScope
    from leapflow.engine.context.evidence import tool_envelope

    source = {"observed_at": 123.0, "observation_timebase": "node_wall_clock",
        "unit": "mm", "frame": "table", "evidence_refs": ["frame:owned"],
        "source_dependence": ["camera-chain"], "calibration": {"digest": "calibration-owned"},
        "uncertainty": {"width_mm": 2.0}, "side_effect_state": "partial",
        "image_base64": "encoded-private-media", "password": "sensitive-value"}
    result = {"ok": True, "side_effect_state": "none",
        "result": json.dumps(source) if encoded else source}
    envelope = tool_envelope(RecordScope("p", "w", "s"), "hw_skill_run", "execution-owned", {}, result)
    assert envelope.observed_at == 123.0 and envelope.timebase == "node_wall_clock"
    assert envelope.unit == "mm" and envelope.frame == "table"
    assert envelope.evidence_refs == ("execution-owned", "frame:owned")
    assert envelope.source_dependence == ("camera-chain",)
    assert json.loads(envelope.calibration_json)["digest"] == "calibration-owned"
    assert json.loads(envelope.uncertainty_json)["width_mm"] == 2.0
    assert json.loads(envelope.value_json)["side_effect_state"] == "none"
    assert "encoded-private-media" not in envelope.value_json and "sensitive-value" not in envelope.value_json
    assert "$.result.image_base64" in envelope.omitted and "$.result.password" in envelope.omitted


@pytest.mark.asyncio
async def test_task_evidence_durable_expansion_and_archived_correction_resume(tmp_path) -> None:
    import json
    from dataclasses import replace
    from test_session_factory import _build_base_engine, _EchoLLM
    from leapflow.domain.events import RecordScope
    from leapflow.engine.context.evidence import admit_evidence, tool_envelope
    from leapflow.layout import workspace_id_for_path
    from leapflow.storage.conversation_store import DuckDBConversationStore

    engine, memory = _build_base_engine(str(tmp_path), _EchoLLM())
    engine._settings = replace(engine._settings, workspace_root=tmp_path)
    engine._current_session_id, engine._current_turn_id = "owned", "origin"
    bus = EventBus(EpisodicMemoryProvider(), WorkingMemoryProvider())
    store = DuckDBConversationStore(tmp_path / "corrections.duckdb")
    engine.set_conversation_store(store)
    try:
        store.create_session("owned", cwd=str(tmp_path))
        scope = RecordScope(engine._settings.profile, workspace_id_for_path(tmp_path), "owned")
        envelope = tool_envelope(scope, "inspect", "exact-origin", {"entity": "item", "workcell": "node/cell"},
            {"side_effect_state": "unknown", "text": "mention unrelated-origin without attributing it"})
        receipt = await admit_evidence(bus, engine._settings, envelope)
        assert receipt["admitted"]
        engine._session_persistence._persist_message("owned", "tool", "compact", tool_name="inspect",
            metadata={"task_evidence": receipt})
        row = store.get_messages("owned")[0]
        assert row.metadata["pinned_evidence"]
        # Expansion authorizes exact IDs only, even when unrelated IDs appear in source text.
        detail = engine._session_persistence.evidence_detail("owned", message_ids=[row.message_id],
            source_refs=["unrelated-origin", "exact-origin"])
        assert detail["matched_source_refs"] == ["exact-origin"]
        engine._session_evidence.clear()
        durable = engine._session_persistence.evidence_detail("owned", source_refs=["exact-origin"])
        assert durable["matched_source_refs"] == ["exact-origin"]
        assert json.loads(durable["messages"][0]["content"])["side_effect_state"] == "unknown"
        store._conn.execute("UPDATE conversation_messages SET active = FALSE WHERE message_id = ?", [row.message_id])
        assert engine.load_session("owned")
        engine._current_turn_id = "new-turn"
        projection = engine._session_persistence.task_evidence_context()
        assert "exact-origin" in projection and "unknown" in projection
        assert "current_physical_state_established" in projection
        assert engine._session_persistence.evidence_detail("foreign", source_refs=["exact-origin"])["ok"] is False
    finally:
        await bus.shutdown()
        store.close()
        memory.close()


@pytest.mark.asyncio
async def test_operator_source_expansion_and_plugin_session_scoping(tmp_path) -> None:
    from dataclasses import replace
    from test_session_factory import _build_base_engine, _EchoLLM
    from leapflow.memory.protocol import MemoryEntry
    from leapflow.plugins.tool_plugins.memory_research import MemoryResearchPlugin
    from leapflow.storage.conversation_store import DuckDBConversationStore
    from leapflow.tools.execution_context import ToolExecutionContext, set_tool_context, reset_tool_context

    engine, memory = _build_base_engine(str(tmp_path), _EchoLLM())
    engine._settings = replace(engine._settings, workspace_root=tmp_path)
    engine._current_session_id, engine._current_turn_id = "owned", "operator-turn"
    bus = EventBus(EpisodicMemoryProvider(), WorkingMemoryProvider())
    engine.set_event_bus(bus)
    store = DuckDBConversationStore(tmp_path / "operator.duckdb")
    engine.set_conversation_store(store)
    text = "The earlier interpretation was wrong. " + "evidence " * 1400 + "operator-tail"
    manager = MemoryManager()
    await memory.initialize()
    manager.add_provider(memory)
    plugin = MemoryResearchPlugin()
    plugin.bind_runtime(memory_manager=manager)
    context = ToolExecutionContext.from_strings(workspace_root=str(tmp_path), session_id="owned",
        evidence_detail=engine._session_persistence.evidence_detail)
    token = set_tool_context(context)
    try:
        engine._session_persistence._ensure_session(text)
        await engine._session_persistence.retain_user_report(text)
        source = "user:operator-turn"
        for clear_cache in (False, True):
            if clear_cache:
                engine._session_evidence.clear()
            detail = engine._session_persistence.evidence_detail("owned", source_refs=[source])
            original = next(row for row in detail["messages"] if row["role"] == "user")
            assert original["content"] == text
            assert detail["matched_source_refs"] == [source]
        added = await plugin._memory_add_handler({"content": "Operator revised an earlier interpretation",
            "evidence_refs": [source], "entity": "item", "workcell": "node/cell"})
        assert added["ok"] and added["result"]["verified_fact"] is False
        denied = await plugin._memory_add_handler({"content": "Unattributed interpretation",
            "evidence_refs": ["unavailable-source"]})
        assert denied["ok"] is False
        private = MemoryEntry(content="Owned session evidence", metadata={"scope": "session"})
        manager.tag_entry_workspace(private, str(tmp_path))
        identity = await manager.insert(private, session_id="owned")
        own = await plugin._memory_search_handler({"query": "", "entry_ids": [identity]})
        assert own["ok"] and own["result"]["results"][0]["id"] == identity
        reset_tool_context(token)
        token = set_tool_context(replace(context, session_id="foreign"))
        foreign = await plugin._memory_search_handler({"query": "", "entry_ids": [identity]})
        assert foreign["ok"] and foreign["result"]["results"] == []
    finally:
        reset_tool_context(token)
        await bus.shutdown()
        store.close()
        memory.close()


@pytest.mark.asyncio
async def test_evidence_incomplete_shards_metadata_budget_and_scoped_links(tmp_path) -> None:
    import json
    from dataclasses import replace
    from conftest import make_settings
    from leapflow.domain.events import RecordScope
    from leapflow.engine.context.evidence import (
        admit_evidence, admitted_value, admission_parts, project_evidence, tool_envelope,
    )
    from leapflow.layout import workspace_id_for_path

    scope = RecordScope("default", workspace_id_for_path(tmp_path), "owned")
    settings = make_settings(str(tmp_path))
    bus = EventBus(EpisodicMemoryProvider(), WorkingMemoryProvider())
    try:
        payload = {f"reading-{index}": "測定値" * 220 for index in range(10)}
        envelope = tool_envelope(scope, "capture", "large-source", {}, payload)
        parts = admission_parts(envelope)
        assert len(parts) > 2
        assert (await admit_evidence(bus, settings, parts[2]))["admitted"]
        receipt = await admit_evidence(bus, settings, envelope)
        assert receipt["admitted"] and receipt["detail_incomplete"]
        record = {"session_id": scope.session_id, "metadata": {"task_evidence": receipt}}
        assert admitted_value(record, scope) != payload
        oversized = replace(envelope, source_id="x" * 20000, evidence_refs=("x" * 20000,))
        assert not (await admit_evidence(bus, settings, oversized))["admitted"]
        rows = []
        for identity, entity, links, turn in (
            ("origin", "item", (), "old"),
            ("other-entity", "other", (), "old"),
            ("correction", "item", ("origin", "other-entity", "missing", "correction"), "current"),
        ):
            evidence = tool_envelope(scope, "inspect", identity, {"entity": entity, "workcell": "node/cell"},
                {"text": "old-unpinned-source" if not links else "Correction interpretation"})
            admitted = await admit_evidence(bus, settings, replace(evidence, supersedes=links))
            rows.append({"session_id": "owned", "metadata": {"workspace_root": str(tmp_path),
                "turn_id": turn, "task_evidence": admitted}})
        projection = project_evidence(rows, session_id="owned", workspace_root=str(tmp_path),
            turn_id="current", profile_id="default")
        assert "old-unpinned-source" not in projection
        assert "attributed_not_semantically_verified" in projection
        assert "outside_entity_workcell_scope" in projection
        assert "unresolved_expand_authorized_detail" in projection
        assert "invalid_self_reference" in projection
        assert "current_physical_state_established" in projection
        malformed = json.loads(rows[-1]["metadata"]["task_evidence"]["payload_json"])
        malformed["value"]["supersedes"] = 123
        rows[-1]["metadata"]["task_evidence"]["payload_json"] = json.dumps(malformed)
        assert not project_evidence(rows, session_id="owned", workspace_root=str(tmp_path),
            turn_id="current", profile_id="default")
    finally:
        await bus.shutdown()


@pytest.mark.asyncio
async def test_memory_corrections_scope_source_time_and_failed_insertion(tmp_path) -> None:
    import json
    from leapflow.memory.protocol import MemoryQuery

    provider = SemanticMemoryProvider(source=tmp_path / "memory.duckdb")
    await provider.initialize()
    manager = MemoryManager()
    manager.add_provider(provider)
    own, foreign = str(tmp_path / "own"), str(tmp_path / "foreign")
    try:
        original = json.loads(await manager.handle_tool_call("memory_add", {
            "content": "The object was inferred empty", "entity": "object", "workcell": "node/cell",
            "observed_at": 100.0, "evidence_refs": ["user:source"],
        }, workspace_root=own, authorized_source_refs=("user:source",)))
        assert original["success"] and original["verified_fact"] is False
        corrected = json.loads(await manager.handle_tool_call("memory_add", {
            "content": "Operator corrected the earlier empty interpretation", "entity": "object",
            "workcell": "node/cell", "supersedes": [original["id"]], "observed_at": 110.0,
        }, workspace_root=own))
        assert corrected["success"]
        result = json.loads(await manager.handle_tool_call("memory_search", {"query": "", "entry_ids": [original["id"]]}, workspace_root=own))
        entries = {row["id"]: row for row in result["results"]}
        assert entries[original["id"]]["superseded_by"] == [corrected["id"]]
        assert corrected["id"] in entries
        assert entries[corrected["id"]]["metadata"]["evidence_kind"] == "inference"
        assert await manager.search(MemoryQuery(entry_ids=[original["id"]], workspace_root=own, time_range=(95, 105)))
        assert not await manager.search(MemoryQuery(entry_ids=[original["id"]], workspace_root=own, time_range=(105, 115)))
        denied = json.loads(await manager.handle_tool_call("memory_add", {"content": "wrong scope",
            "entity": "object", "workcell": "node/cell", "supersedes": [original["id"]]}, workspace_root=foreign))
        assert "error" in denied
        denied = json.loads(await manager.handle_tool_call("memory_add", {"content": "wrong identity",
            "entity": "other", "workcell": "node/cell", "supersedes": [original["id"]]}, workspace_root=own))
        assert "error" in denied
        denied = json.loads(await manager.handle_tool_call("memory_add", {"content": "forged citation",
            "evidence_refs": ["not-authorized"]}, workspace_root=own))
        assert "error" in denied
        empty = json.loads(await MemoryManager().handle_tool_call("memory_add", {"content": "not stored"}, workspace_root=own))
        assert "error" in empty
    finally:
        provider.close()


@pytest.mark.asyncio
async def test_memory_search_bounds_candidate_metadata_and_discloses_omissions(tmp_path) -> None:
    import json
    from leapflow.memory.protocol import MemoryQuery

    provider = SemanticMemoryProvider(source=tmp_path / "bounded-memory.duckdb")
    await provider.initialize()
    manager = MemoryManager()
    manager.add_provider(provider)
    identities = []
    try:
        for index in range(32):
            entry = MemoryEntry(content="Candidate " + str(index) + "x" * 2200,
                metadata={"entity": "item", "workcell": "node/cell", "source": "measurement",
                    "evidence_refs": ["exact-source"], "verified_fact": False,
                    "large_detail": "z" * 80000, "scope": "workspace"})
            manager.tag_entry_workspace(entry, str(tmp_path))
            identities.append(await manager.insert(entry))
        text = await manager.handle_tool_call("memory_search",
            {"query": "", "entry_ids": identities, "limit": 32}, workspace_root=str(tmp_path))
        result = json.loads(text)
        assert len(text) < 32768
        assert result["related_search_complete"] is False
        assert result["omitted_related"] > 0
        assert len(result["results"]) + result["omitted_related"] == 32
        row = result["results"][0]
        assert row["metadata"]["evidence_refs"] == ["exact-source"]
        assert row["metadata"]["entity"] == "item" and row["metadata"]["verified_fact"] is False
        assert "large_detail" in row["omitted_metadata"] and "evidence_refs" not in row["omitted_metadata"]
        assert row["truncated"] and row["expansion"]["arguments"]["entry_ids"] == [row["id"]]
        stored = await manager.search(MemoryQuery(entry_ids=[row["id"]], workspace_root=str(tmp_path)))
        assert len(stored[0].metadata["large_detail"]) == 80000  # Projection cannot mutate durable detail.
    finally:
        provider.close()


def test_working_memory_pattern_counting() -> None:
    wm = WorkingMemoryProvider()
    assert wm.get_pattern_count("click_save") == 0

    assert wm.increment_pattern("click_save") == 1
    assert wm.increment_pattern("click_save") == 2
    assert wm.get_pattern_count("click_save") == 2

    wm.increment_pattern("open_dialog")
    assert wm.get_pattern_count("open_dialog") == 1
    assert wm.get_pattern_count("click_save") == 2

    wm.clear()
    assert wm.get_pattern_count("click_save") == 0


# ── Long-term memory ─────────────────────────────────────────────


def test_long_term_insert_and_search(long_term_memory: SemanticMemoryProvider) -> None:
    long_term_memory.insert_raw("note", "meeting notes about planning")
    long_term_memory.insert_raw("note", "grocery shopping list")
    long_term_memory.insert_raw("file_event", "File modified: /tmp/report.pdf")

    all_meeting = long_term_memory.search_keywords(["meeting"])
    assert len(all_meeting) == 1
    assert all_meeting[0].kind == "note"
    assert "meeting" in all_meeting[0].content.lower()

    note_only = long_term_memory.search_keywords(["meeting"], kinds=["note"])
    assert len(note_only) == 1
    assert note_only[0].kind == "note"

    file_hits = long_term_memory.search_keywords(["report"], kinds=["file_event"])
    assert len(file_hits) == 1
    assert file_hits[0].kind == "file_event"

    no_match = long_term_memory.search_keywords(["meeting"], kinds=["file_event"])
    assert no_match == []


def test_long_term_metadata_preserved(long_term_memory: SemanticMemoryProvider) -> None:
    mid = long_term_memory.insert_raw(
        "note",
        "meeting notes",
        metadata={"topic": "planning", "priority": "high"},
    )

    by_search = long_term_memory.search_keywords(["meeting"], kinds=["note"])
    assert len(by_search) == 1
    assert by_search[0].metadata["topic"] == "planning"
    assert by_search[0].metadata["priority"] == "high"

    by_id = long_term_memory.get_by_id(mid)
    assert by_id is not None
    assert by_id.metadata == {"topic": "planning", "priority": "high"}


def test_memory_manager_scope_gate_filters_other_workspaces(tmp_path: Path) -> None:
    manager = MemoryManager()
    workspace = tmp_path / "active_project"
    workspace.mkdir()
    active = MemoryEntry(
        kind=MemoryKind.CONVERSATION,
        domain=SignalDomain.SYSTEM,
        content="Architecture notes for active_project",
        metadata={"path": str(workspace / "README.md")},
    )
    other = MemoryEntry(
        kind=MemoryKind.CONVERSATION,
        domain=SignalDomain.SYSTEM,
        content="Architecture notes for active_project but from another workspace",
        metadata={"path": str(tmp_path / "other_workspace" / "paper.pdf")},
    )
    global_note = MemoryEntry(
        kind=MemoryKind.CONVERSATION,
        domain=SignalDomain.SYSTEM,
        content="Architecture notes for active_project without path metadata",
        metadata={},
    )

    scoped = manager._scope_entries(
        [active, other, global_note],
        workspace_root=str(workspace),
        scope_keywords=["architecture"],
    )

    assert scoped == [active, global_note]


class _ListProvider:
    """Minimal provider that stores entries and does substring keyword search."""

    name = "list"

    def __init__(self) -> None:
        self.entries: list[MemoryEntry] = []

    async def initialize(self, **kwargs: object) -> None: ...
    async def shutdown(self) -> None: ...

    async def insert(self, entry: MemoryEntry) -> str:
        self.entries.append(entry)
        return entry.entry_id

    async def search(self, query):  # type: ignore[no-untyped-def]
        kws = [k.lower() for k in query.keywords]
        hits = [e for e in self.entries if any(k in e.content.lower() for k in kws)]
        return hits or list(self.entries)

    async def delete(self, entry_id: str) -> bool:
        return False

    def accepts(self, entry: MemoryEntry) -> bool:
        return True


def test_memory_manager_search_isolates_by_workspace_tag(tmp_path: Path) -> None:
    """A shared daemon: search() drops other-workspace-tagged entries but keeps
    same-workspace and untagged (global) ones."""
    from leapflow.memory.protocol import MemoryQuery

    ws_a = str((tmp_path / "ws_a").resolve())
    ws_b = str((tmp_path / "ws_b").resolve())
    same = MemoryEntry(content="note A", metadata={"workspace_root": ws_a}, score=3.0)
    other = MemoryEntry(content="note B", metadata={"workspace_root": ws_b}, score=2.0)
    global_note = MemoryEntry(content="note global", metadata={}, score=1.0)

    manager = MemoryManager()
    provider = _ListProvider()
    provider.entries = [same, other, global_note]
    manager.add_provider(provider)

    scoped = asyncio.run(
        manager.search(MemoryQuery(keywords=["note"], workspace_root=ws_a, limit=10))
    )
    assert same in scoped and global_note in scoped
    assert other not in scoped

    # No workspace scope → no isolation (backward compatible).
    unscoped = asyncio.run(manager.search(MemoryQuery(keywords=["note"], limit=10)))
    assert other in unscoped


def test_memory_tag_entry_workspace_is_idempotent(tmp_path: Path) -> None:
    ws = str((tmp_path / "proj").resolve())
    entry = MemoryEntry(content="x")
    MemoryManager.tag_entry_workspace(entry, ws)
    assert entry.metadata["workspace_root"] == ws
    # An existing tag must be preserved, not overwritten by another workspace.
    MemoryManager.tag_entry_workspace(entry, str(tmp_path / "other"))
    assert entry.metadata["workspace_root"] == ws


def test_memory_add_tool_tags_workspace_and_search_isolates(tmp_path: Path) -> None:
    """memory_add tags the active workspace; cross-workspace memory_search never
    returns it, same-workspace search does."""
    ws_a = str((tmp_path / "a").resolve())
    ws_b = str((tmp_path / "b").resolve())
    manager = MemoryManager()
    manager.add_provider(_ListProvider())

    async def scenario() -> tuple[str, str]:
        await manager.handle_tool_call(
            "memory_add", {"content": "secret plan for A"}, workspace_root=ws_a
        )
        from_a = await manager.handle_tool_call(
            "memory_search", {"query": "secret plan"}, workspace_root=ws_a
        )
        from_b = await manager.handle_tool_call(
            "memory_search", {"query": "secret plan"}, workspace_root=ws_b
        )
        return from_a, from_b

    from_a, from_b = asyncio.run(scenario())
    assert "secret plan for A" in from_a
    assert "secret plan for A" not in from_b


# ── Immediate memory ───────────────────────────────────────────────


def test_immediate_memory_ttl_expiry() -> None:
    imm = EpisodicMemoryProvider(ttl=0.01)
    imm.ingest("clipboard", "some text", path=None)
    assert imm.active_count == 1

    time.sleep(0.02)

    assert imm.recent(limit=5) == []
    assert imm.search_fragments(["text"]) == []
    assert imm.active_count == 0


def test_immediate_memory_promotion() -> None:
    promoted: list = []

    def on_promote(frag):
        promoted.append(frag)

    imm = EpisodicMemoryProvider(ttl=60.0, on_promote=on_promote, max_entries=3)
    frag = imm.ingest("clipboard", "important clipboard text", path=None)

    result = imm.touch(frag.fragment_id)
    assert result is not None
    assert len(promoted) == 1
    assert promoted[0].fragment_id == frag.fragment_id
    assert promoted[0].content == "important clipboard text"
    assert promoted[0].referenced is True


# ── Event bus ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_event_bus_subscribe_and_dispatch(working_memory: WorkingMemoryProvider) -> None:
    imm = EpisodicMemoryProvider(ttl=60.0)
    bus = EventBus(immediate=imm, working=working_memory)
    received: list = []
    bus.subscribe(lambda ev: received.append((ev.event_type, ev.payload)))

    await bus.handle_event(EventTypes.FS_CHANGE, {
        "path": "/file.txt",
        "flags": 0x100,
        "ts": time.time(),
    })

    assert len(received) == 1
    assert received[0][0] == "fs.change"
    assert received[0][1]["path"] == "/file.txt"
    assert received[0][1]["action"] == "created"

    recent = imm.recent(limit=5)
    assert len(recent) == 1
    assert "file.txt" in recent[0].content.lower()


@pytest.mark.asyncio
async def test_event_bus_reorder_buffer(working_memory: WorkingMemoryProvider) -> None:
    imm = EpisodicMemoryProvider(ttl=60.0)
    bus = EventBus(immediate=imm, working=working_memory)
    received: list = []
    bus.subscribe(lambda ev: received.append(ev.event_type))

    bus.enable_reorder(settle_s=0.05)
    # Submit UI action (later ts) before focus change (earlier ts)
    await bus.handle_event(EventTypes.UI_ACTION, {
        "_mono_ts": 2.0,
        "action": "click",
        "app_bundle_id": "com.test.app",
        "timestamp": time.time(),
    })
    await bus.handle_event(EventTypes.APP_FOCUS_CHANGE, {
        "_mono_ts": 1.0,
        "bundle_id": "com.test.app",
        "app_name": "Test App",
    })
    await asyncio.sleep(0.08)

    assert len(received) == 2
    assert received[0] == "app.focus_change"
    assert received[1] == "ui.action"

    await bus.disable_reorder()


# ── Trajectory store ───────────────────────────────────────────────


def test_trajectory_store_roundtrip(trajectory_store) -> None:
    step = TrajectoryStep(
        state=StateSnapshot(
            timestamp=1.0,
            focused_app="com.app",
            snapshot_level="light",
        ),
        action=RawAction(
            timestamp=1.0,
            action_type=ActionType.UI_CLICK,
            target="Save",
            app_bundle_id="com.app",
            app_name="App",
            params={"x": 100},
        ),
        post_state=StateSnapshot(
            timestamp=1.1,
            focused_app="com.app",
            snapshot_level="light",
        ),
    )
    traj = Trajectory(
        trajectory_id="t1",
        user_id="test_user",
        start_time=1.0,
        end_time=2.0,
        steps=[step],
        metadata={"goal": "test"},
    )

    trajectory_store.save_trajectory(traj)
    loaded = trajectory_store.load_trajectory("t1")
    assert loaded is not None
    assert loaded.trajectory_id == "t1"
    assert loaded.user_id == "test_user"
    assert loaded.start_time == 1.0
    assert loaded.end_time == 2.0
    assert loaded.metadata["goal"] == "test"
    assert loaded.step_count == 1

    loaded_step = loaded.steps[0]
    assert loaded_step.action.action_type == ActionType.UI_CLICK
    assert loaded_step.action.target == "Save"
    assert loaded_step.action.app_bundle_id == "com.app"
    assert loaded_step.action.params == {"x": 100}
    assert loaded_step.state.focused_app == "com.app"

    summaries = trajectory_store.list_trajectories()
    assert any(s["id"] == "t1" for s in summaries)


# ── Skill library ──────────────────────────────────────────────────


def test_skill_library_crud(skill_library) -> None:
    skill_library.save_skill(StoredSkill(
        skill_id="s1",
        title="My Skill",
        steps=["a", "b"],
        version=1,
        confidence=0.8,
        trigger_phrases=["do something"],
        parameters=[{"name": "path", "description": "target dir"}],
        pre_conditions=["finder available"],
        source_trajectory_id="t1",
        source_episode_id="e1",
        status="active",
    ))

    loaded = skill_library.load_skill("s1")
    assert loaded is not None
    assert loaded.skill_id == "s1"
    assert loaded.title == "My Skill"
    assert loaded.steps == ["a", "b"]
    assert loaded.version == 1
    assert loaded.confidence == 0.8
    assert loaded.trigger_phrases == ["do something"]
    assert loaded.parameters == [{"name": "path", "description": "target dir"}]
    assert loaded.pre_conditions == ["finder available"]
    assert loaded.source_trajectory_id == "t1"
    assert loaded.source_episode_id == "e1"
    assert loaded.status == "active"

    active = skill_library.load_all_active()
    assert len(active) == 1
    assert active[0].skill_id == "s1"


def test_tool_execution_store_roundtrip_and_unique_key(tmp_path: Path) -> None:
    from leapflow.engine.tools.tool_execution import ToolExecutionRecord
    from leapflow.storage.conversation_store import DuckDBConversationStore

    store = DuckDBConversationStore(tmp_path / "conversation.duckdb")
    try:
        record = ToolExecutionRecord.create(
            session_id="session-1",
            turn_id="turn-1",
            command_id="command-1",
            tool_call_id="tool-a",
            tool_name="shell_run",
            idempotency_key="idem-1",
            arguments={"command": "git push"},
            policy="external_side_effect",
        )
        duplicate = ToolExecutionRecord.create(
            session_id="session-1",
            turn_id="turn-1",
            command_id="command-1",
            tool_call_id="tool-b",
            tool_name="shell_run",
            idempotency_key="idem-1",
            arguments={"command": "git push"},
            policy="external_side_effect",
        )

        store.reserve_tool_execution(record)
        store.reserve_tool_execution(duplicate)
        completed = record.mark_completed({"ok": True, "stdout": "pushed"})
        store.complete_tool_execution(completed)

        loaded = store.get_tool_execution_by_key("session-1", "idem-1")
        rows = store._conn.execute("SELECT COUNT(*) FROM tool_executions").fetchone()[0]

        assert rows == 1
        assert loaded is not None
        assert loaded.execution_id == record.execution_id
        assert loaded.tool_call_id == "tool-a"
        assert loaded.arguments == {"command": "git push"}
        assert loaded.result == {"ok": True, "stdout": "pushed"}
        assert loaded.status == "completed"
    finally:
        store.close()


def test_conversation_store_workspace_filter_and_message_pagination(tmp_path: Path) -> None:
    from leapflow.storage.conversation_store import DuckDBConversationStore

    work_a = str((tmp_path / "work-a").resolve())
    work_b = str((tmp_path / "work-b").resolve())
    store = DuckDBConversationStore(tmp_path / "conversation-filter.duckdb")
    try:
        store.create_session("session-a", title="A", cwd=work_a)
        store.create_session("session-b", title="B", cwd=work_b)
        store.append_message("session-a", "user", "first qwen note")
        store.append_message("session-a", "assistant", "second qwen note")
        store.append_message("session-b", "user", "other qwen note")

        listed = store.list_sessions(limit=10, active_only=False, cwd=work_a)
        page = store.get_messages("session-a", limit=1, offset=1, active_only=True)
        found = store.search_messages("qwen", limit=10, cwd=work_a)

        assert [s.session_id for s in listed] == ["session-a"]
        assert [m.content for m in page] == ["second qwen note"]
        assert {r.session_id for r in found} <= {"session-a"}
        assert any(r.session_id == "session-a" for r in found)
    finally:
        store.close()


# ── Cross-tier integration ─────────────────────────────────────────


def test_memory_tiers_integration(tmp_db) -> None:
    lt = SemanticMemoryProvider(source=tmp_db)
    lt._ensure_connection()
    try:

        def promote_to_long_term(frag):
            lt.insert_raw(
                kind=frag.event_type,
                content=frag.content,
                path=frag.path,
                metadata=frag.metadata,
            )

        imm = EpisodicMemoryProvider(ttl=60.0, on_promote=promote_to_long_term)
        frag = imm.ingest(
            "clipboard",
            "promoted clipboard snippet",
            path=None,
            metadata={"source": "test"},
        )
        imm.touch(frag.fragment_id)

        hits = lt.search_keywords(["clipboard"], kinds=["clipboard"])
        assert len(hits) == 1
        assert hits[0].content == "promoted clipboard snippet"
        assert hits[0].metadata["source"] == "test"
    finally:
        lt.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cross_domain", [False, True])
async def test_manager_admission_isolates_session_private_records_even_with_broad_provider(tmp_path, cross_domain):
    from leapflow.memory.protocol import MemoryQuery

    manager = MemoryManager()
    manager.add_provider(WorkingMemoryProvider(max_tokens=16000))
    for owner in ("a", "b"):
        await manager.insert(MemoryEntry(content=f"Private {owner} observation", metadata={
            "scope": "session", "workspace_root": str(tmp_path)}), session_id=owner)
    await manager.insert(MemoryEntry(content="Unowned workspace observation", metadata={"scope": "workspace"}))
    await manager.insert(MemoryEntry(content="Global observation", metadata={"scope": "global"}))
    entries = await manager.search(MemoryQuery(keywords=["observation"], workspace_root=str(tmp_path),
                                               session_scope="a", cross_domain=cross_domain))
    assert {entry.content for entry in entries} == {"Private a observation", "Global observation"}
    anonymous = await manager.search(MemoryQuery(keywords=["observation"], workspace_root=str(tmp_path),
                                                 cross_domain=cross_domain))
    assert {entry.content for entry in anonymous} == {"Global observation"}
