# Copyright (c) Alibaba, Inc. and its affiliates.
"""Document activation through the real engine, with exact caller attribution."""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_agent_execution import _OwnedCaptureLLM, _owned_engine
from leapflow.learning.document import SkillDocument, canonical_metadata
from leapflow.llm.base import LLMChatResponse, ToolCallInfo
from leapflow.skills.curator import SkillCurator
from leapflow.skills.index import SkillIndex
from leapflow.skills.injector import SkillInjector
from leapflow.storage.connection import LocalConnectionHolder
from leapflow.storage.skill_curation_store import DuckDBSkillCurationStore
from leapflow.storage.skill_docs import SkillDocStore

pytestmark = pytest.mark.component


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("stage", ["start", "completion"])
async def test_repeated_public_cancellation_settles_frozen_workflow_evidence(tmp_path, streaming, stage):
    from leapflow.domain.event_types import EvolutionEventType
    from leapflow.engine.tools.action_executor import RecordedActionExecutor
    from leapflow.evolution.action_recorder import ActionRecorder
    from leapflow.evolution.outbox import EvolutionEventOutbox
    from leapflow.storage.evolution_event_store import DuckDBEvolutionEventStore
    from leapflow.storage.skill_library import SkillLibraryStore

    events = DuckDBEvolutionEventStore(tmp_path / "events.duckdb")
    outbox = EvolutionEventOutbox(events, flush_interval_s=0.001)
    entered, release = asyncio.Event(), asyncio.Event()
    target = EvolutionEventType.ACTION_STARTED if stage == "start" else EvolutionEventType.ACTION_COMPLETED

    class DiskBoundary:
        calls = 0
        async def publish(self, event, *, critical=False):
            if event.event_type == target:
                self.calls += 1
                entered.set()
                await release.wait()
            await outbox.publish(event, critical=critical)

    disk = DiskBoundary()
    store = SkillDocStore(tmp_path / "skills")
    store.save(SkillDocument(name="inspect-relation", description="Inspect the current relation",
        metadata=canonical_metadata({}, revision=3, skill_id="relation-doc", source="learned")))
    library_path = tmp_path / "skills.duckdb"
    library = SkillLibraryStore(library_path)
    index = SkillIndex(store.skills_dir)
    llm = _OwnedCaptureLLM(["Inspection finished", "Next task"])
    engine, semantic = _owned_engine(tmp_path, llm, skill_index=index, skill_library=library,
        skill_injector=SkillInjector(store.skills_dir, index=index),
        action_executor=RecordedActionExecutor(ActionRecorder(disk)))

    async def invoke():
        if streaming:
            return [event async for event in engine.run_stream("/inspect-relation subject")]
        return await engine.run("/inspect-relation subject")

    task = asyncio.create_task(invoke())
    try:
        await asyncio.wait_for(entered.wait(), 2)
        # Streaming publishes its loop task; run() is cancelled by its caller.
        for _ in range(3):
            if streaming:
                engine.cancel()
            else:
                task.cancel()
            await asyncio.sleep(0)
        release.set()
        result = (await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 5))[0]
        if streaming:
            assert any(event.type == "error" and "Cancelled" in event.content for event in result)
        else:
            assert isinstance(result, asyncio.CancelledError)
        await engine.drain_background()
        await outbox.flush()
        outcome = engine._last_turn_outcome.skill_outcome
        invocation = outcome.invocation
        assert invocation.revision == 3 and invocation.name == "inspect-relation"
        assert invocation.parameters_json == '{"instruction": "subject"}'
        # Cancellation after terminal capture cannot rewrite the original outcome.
        status = "cancelled" if stage == "start" else "completed"
        assert outcome.terminal_status == status and not outcome.verified_success
        recorded = events.read(profile_id=invocation.scope.profile_id, session_id=invocation.scope.session_id)
        assert [row.event.event_type for row in recorded] == [EvolutionEventType.ACTION_STARTED,
            EvolutionEventType.ACTION_FAILED if stage == "start" else EvolutionEventType.ACTION_COMPLETED]
        assert recorded[-1].event.payload["result"]["terminal_status"] == status
        assert recorded[-1].event.payload["result"]["skill_outcome_ref"]["document_digest"] == invocation.document_digest
        assert disk.calls == 1 and engine._skill_dispatcher._document_actions == {}
        assert len(library.load_executions("relation-doc")) == 1
        assert engine._active_skill_invocation is None
        if stage == "start":
            assert not llm.calls
        engine._llm = _OwnedCaptureLLM(["Next task"])
        assert await engine.run("Unrelated request") == "Next task"
        assert engine._last_turn_outcome.skill_invocation is None
        library.close()
        library = SkillLibraryStore(library_path)
        execution = library.load_executions("relation-doc")
        assert len(execution) == 1 and execution[0].runtime_outcome == outcome
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await engine.drain_background()
        await outbox.close()
        semantic.close()
        events.close()
        library.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("conclusion", ["satisfied", "violated", "unknown"])
async def test_actual_human_input_precedes_exact_once_terminal_persistence(tmp_path, streaming, conclusion):
    from test_tui_command_queue import _make_app, _wait_for
    from leapflow.storage.skill_library import SkillLibraryStore

    store = SkillDocStore(tmp_path / "skills")
    store.save(SkillDocument(name="inspect-relation", description="Inspect the current relation",
        postconditions=["Desired relation holds"], metadata=canonical_metadata({}, revision=3,
            skill_id="relation-doc", source="learned")))
    library_path = tmp_path / "skills.duckdb"
    library = SkillLibraryStore(library_path)
    index = SkillIndex(store.skills_dir)
    llm = _OwnedCaptureLLM(["Inspection finished"])
    engine, semantic = _owned_engine(tmp_path, llm, skill_index=index, skill_library=library,
        skill_injector=SkillInjector(store.skills_dir, index=index))
    app, console, _ = _make_app()
    app._input_area.buffer.text = "my unsent next task"
    engine.set_user_outcome_observer(app)

    async def invoke():
        if streaming:
            events = [event async for event in engine.run_stream("/inspect-relation")]
            return next(event.content for event in events if event.type == "final")
        return await engine.run("/inspect-relation")

    task = asyncio.create_task(invoke())
    try:
        await _wait_for(lambda: app._observation_input is not None)
        assert engine._last_turn_outcome is None and library.load_executions("relation-doc") == []
        app.submit_text(conclusion)
        if conclusion != "unknown":
            await _wait_for(lambda: "Identify the actual subject" in app._observation_hint)
            app.submit_text("actual object / actual destination")
        answer = await asyncio.wait_for(task, timeout=5)
        outcome = engine._last_turn_outcome
        assert outcome.skill_outcome.task_status == conclusion
        assert outcome.skill_outcome.verified_success is (conclusion == "satisfied")
        assert outcome.skill_outcome.postconditions[0].basis == "user_observed"
        assert outcome.skill_invocation.revision == 3
        assert "Skill outcome" in answer and len(llm.calls) == 1
        assert app._pending_input.qsize() == 0 and app._input_area.buffer.text == "my unsent next task"
        assert any("Desired relation holds" in message for message in console.systems)
        assert not outcome.executions  # Human responses are not fabricated tool executions.
        await engine._session_persistence.finalize_owned_turn("/inspect-relation", "different text")
        await engine.drain_background()
        assert len(library.load_executions("relation-doc")) == 1
        digest = outcome.skill_invocation.document_digest
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await engine.drain_background()
        semantic.close()
        library.close()
    library = SkillLibraryStore(library_path)
    try:
        maturity = library.document_maturity("relation-doc", digest)
        assert maturity["verified_successes"] == (conclusion == "satisfied")
        assert maturity["verified_failures"] == (conclusion == "violated")
        assert maturity["unverified_outcomes"] == (conclusion == "unknown")
        assert not maturity["approval_exemption"]
    finally:
        library.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_model_activation_continues_current_loop(tmp_path: Path, streaming: bool) -> None:
    store = SkillDocStore(tmp_path / "skills")
    store.save(SkillDocument(name="check-time", description="Read time", instructions=["Read time_get."],
        postconditions=["Time was observed"], metadata=canonical_metadata({}, revision=4, source="learned",
            requires_tools=["time_get"], dependencies_assessed=True)))
    llm = _OwnedCaptureLLM([
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="describe-activation", name="tool_describe",
            arguments={"tool_name": "skill_activate"})]),
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="activate", name="skill_activate",
            arguments={"name": "check-time", "parameters": {"format": "iso"}})]),
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="describe-time", name="tool_describe",
            arguments={"tool_name": "time_get"})]),
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="read", name="time_get", arguments={})]),
        "Observed time", "Hello",
    ])
    index = SkillIndex(store.skills_dir)
    engine, semantic = _owned_engine(tmp_path, llm, skill_index=index,
        skill_injector=SkillInjector(store.skills_dir, index=index))
    try:
        if streaming:
            events = [event async for event in engine.run_stream("Execute my check-time skill")]
            assert events
        else:
            answer = await engine.run("Execute my check-time skill")
            assert answer.startswith("Observed time\n\nSkill outcome")
            assert "unverified" in answer
        outcome = engine._last_turn_outcome
        assert outcome.skill_invocation is not None, llm.calls
        assert outcome.skill_invocation.name == "check-time"
        assert outcome.skill_invocation.revision == 4
        assert outcome.skill_invocation.parameters_json == '{"format": "iso"}'
        assert any(record.tool_name == "time_get" for record in outcome.executions)
        assert any("Document revision: 4" in str(message.get("content", ""))
                   for message in llm.calls[2])
        assert engine._active_skill_invocation is None
        assert await engine.run("Hello") == "Hello"
        assert engine._last_turn_outcome.skill_invocation is None
    finally:
        await engine.drain_background()
        semantic.close()


@pytest.mark.asyncio
async def test_disable_persists_without_document_revision(tmp_path: Path) -> None:
    from leapflow.cli.commands.slash_handlers import _execute_skill

    store = SkillDocStore(tmp_path / "skills")
    store.save(SkillDocument(name="disabled-procedure", description="Saved draft"))
    original = (store.skills_dir / "disabled-procedure" / "SKILL.md").read_bytes()
    holder = LocalConnectionHolder(tmp_path / "curation.duckdb")
    curator = SkillCurator(DuckDBSkillCurationStore(holder))
    index = SkillIndex(store.skills_dir, curator=curator)
    ctx = SimpleNamespace(skill_index=index, skill_curator=curator, registry=None, skill_lib=None)
    assert _execute_skill(ctx, "skill disable", "disabled-procedure")["ok"]
    assert _execute_skill(ctx, "skill show", "disabled-procedure")["curation_state"] == "archived"
    assert (store.skills_dir / "disabled-procedure" / "SKILL.md").read_bytes() == original
    holder.close()
    holder = LocalConnectionHolder(tmp_path / "curation.duckdb")
    index = SkillIndex(store.skills_dir, curator=SkillCurator(DuckDBSkillCurationStore(holder)))
    llm = _OwnedCaptureLLM(["must not run"])
    engine, semantic = _owned_engine(tmp_path, llm, skill_index=index,
        skill_injector=SkillInjector(store.skills_dir, index=index))
    try:
        assert "disabled" in await engine.run("/disabled-procedure")
        assert llm.calls == []
        assert engine._last_turn_outcome.status == "refused"
        assert engine._last_turn_outcome.skill_invocation is None
        assert index.get_entry("disabled-procedure").curation_state == "archived"
    finally:
        await engine.drain_background()
        semantic.close()
        holder.close()


@pytest.mark.asyncio
async def test_slash_snapshot_and_related_children_only(tmp_path: Path) -> None:
    from leapflow.engine.session.session_factory import build_session_engine

    store = SkillDocStore(tmp_path / "skills")
    store.save(SkillDocument(name="inspect", description="Inspect", metadata={"revision": 2}))
    llm = _OwnedCaptureLLM(["Inspection done", "Next task"])
    index = SkillIndex(store.skills_dir)
    engine, semantic = _owned_engine(tmp_path, llm, skill_index=index,
        skill_injector=SkillInjector(store.skills_dir, index=index))
    try:
        answer = await engine.run("/inspect subject")
        assert answer.startswith("Inspection done\n\nSkill outcome")
        assert "undeclared" in answer
        invocation = engine._last_turn_outcome.skill_invocation
        assert invocation.revision == 2 and invocation.document_digest
        assert invocation.task_id == engine._last_turn_outcome.turn_id
        engine._active_frame.skill_invocation = invocation
        frame = engine._build_child_frame("Related check", depth=1)
        assert frame.skill_invocation is invocation
        from leapflow.memory import WorkingMemoryProvider

        unrelated = build_session_engine(engine, session_id="unrelated",
            working_memory=WorkingMemoryProvider(max_tokens=16000))
        assert unrelated._active_skill_invocation is None
        assert await engine.run("Next task") == "Next task"
        assert engine._last_turn_outcome.skill_invocation is None
    finally:
        await engine.drain_background()
        semantic.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("metadata", [
    {"revision": 0}, {"revision": True}, {"revision": 1.5},
    {"revision": "invalid"}, {"requires_tools": ["Bash(*)"]},
])
async def test_validator_defect_freezes_only_exact_bytes_across_restart(tmp_path, streaming, metadata):
    import hashlib

    from leapflow.storage.skill_library import SkillExecution, SkillLibraryStore

    store = SkillDocStore(tmp_path / "skills")
    store.save(SkillDocument(name="broken-contract", description="Read a condition",
        metadata=canonical_metadata({}, skill_id="frozen-document", **metadata)))
    original = (store.skills_dir / "broken-contract" / "SKILL.md").read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    library_path = tmp_path / "skills.duckdb"
    for attempt in range(2):
        library = SkillLibraryStore(library_path)
        llm = _OwnedCaptureLLM(["must not execute"])
        index = SkillIndex(store.skills_dir)
        engine, semantic = _owned_engine(tmp_path, llm, skill_index=index, skill_library=library,
            skill_injector=SkillInjector(store.skills_dir, index=index))
        try:
            if streaming:
                events = [event async for event in engine.run_stream("/broken-contract")]
                answer = next(event.content for event in events if event.type == "final")
            else:
                answer = await engine.run("/broken-contract")
            assert "contract defect" in answer.lower()
            assert llm.calls == [] and engine._last_turn_outcome.status == "refused"
            maturity = library.document_maturity("frozen-document", digest)
            assert maturity["frozen"] and maturity["tier"] == "DRAFT"
            assert maturity["verified_failures"] == 0 and not maturity["approval_exemption"]
            assert not library.document_maturity("frozen-document", "corrected-digest")["frozen"]
            assert not library.document_maturity("different-skill", digest)["frozen"]
            defects = library.load_executions("frozen-document")
            assert len(defects) == 1 and defects[0].verdict == "internal_defect"
            library.save_execution(SkillExecution(execution_id=defects[0].execution_id,
                skill_id="frozen-document", verdict="unchanged"))
            assert library.document_maturity("frozen-document", digest)["frozen"]
            assert (store.skills_dir / "broken-contract" / "SKILL.md").read_bytes() == original
        finally:
            await engine.drain_background()
            semantic.close()
            library.close()


@pytest.mark.asyncio
async def test_turn_review_dedup_survives_eviction_and_cold_restart(tmp_path, monkeypatch):
    import asyncio
    from dataclasses import asdict, replace
    from leapflow.memory.providers.evolution import EvolutionMemoryProvider
    from leapflow.storage.evolution_store import DuckDBEvolutionStore

    events = []

    class Bus:
        async def handle_event(self, name, payload):
            events.append((name, payload))

    path = tmp_path / "episodes.duckdb"
    store = DuckDBEvolutionStore(path)
    evolution = EvolutionMemoryProvider(max_episodes=1)
    llm = _OwnedCaptureLLM([
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="describe", name="tool_describe",
            arguments={"tool_name": "time_get"})]),
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="time", name="time_get", arguments={})]),
        "Time observed",
    ])
    engine, semantic = _owned_engine(tmp_path, llm, evolution=evolution)
    engine.set_evolution_store(store)
    engine.set_event_bus(Bus())
    monkeypatch.setattr(type(engine._settings), "episode_emit_reward_threshold", 0.0, raising=False)
    try:
        assert await engine.run("Get the current time") == "Time observed"
        await engine.drain_background()
        first = engine._last_turn_outcome
        assert first.executions and len(events) == 1
        original = store.load_recent_episodes()[0]
        await asyncio.gather(*(engine._learning_bridge._post_turn_review(replace(first, status="cancelled"))
                               for _ in range(8)))
        assert store.get_episode(original["episode_id"]) == original and len(events) == 1
        newest = evolution.record_episode("later", [], "failed", -0.5, timestamp=original["timestamp"] + 1)
        store.save_episode(**asdict(newest))
        assert evolution.get_episode(original["episode_id"]) is None
        await engine._learning_bridge._post_turn_review(replace(first, status="failed"))
        assert len(events) == 1 and store.episode_count() == 2
        store.close()
        store = DuckDBEvolutionStore(path)
        engine.set_evolution_store(store)
        engine._evolution = EvolutionMemoryProvider(max_episodes=1)
        for row in store.load_recent_episodes(limit=1):
            engine._evolution.record_episode(**row)
        assert engine._evolution.get_episode(original["episode_id"]) is None
        await engine._learning_bridge._post_turn_review(replace(first, status="refused"))
        assert store.get_episode(original["episode_id"]) == original and len(events) == 1
        # Distinct captured failed/refused/cancelled turns are not deduplicated together.
        for status in ("failed", "refused", "cancelled"):
            turn = replace(first, turn_id=first.turn_id + "-" + status, status=status)
            await engine._learning_bridge._post_turn_review(turn)
        assert store.episode_count() == 5 and len(events) == 4
        assert {payload["terminal_status"] for _, payload in events[1:]} == {"failed", "refused", "cancelled"}
        assert all(payload["session_id"] == first.scope.session_id for _, payload in events)
        assert all(row["reward"] <= 0 for row in store.load_recent_episodes())
    finally:
        await engine.drain_background()
        semantic.close()
        store.close()


@pytest.mark.asyncio
async def test_local_episode_write_failure_retries_original_capture(tmp_path, monkeypatch):
    from dataclasses import replace
    from leapflow.memory.providers.evolution import EvolutionMemoryProvider
    from leapflow.storage.evolution_store import DuckDBEvolutionStore

    store = DuckDBEvolutionStore(tmp_path / "episodes.duckdb")
    evolution = EvolutionMemoryProvider()
    llm = _OwnedCaptureLLM([
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="describe", name="tool_describe",
            arguments={"tool_name": "time_get"})]),
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="time", name="time_get", arguments={})]),
        "Time observed",
    ])
    engine, semantic = _owned_engine(tmp_path, llm, evolution=evolution)
    engine.set_evolution_store(store)
    events = []

    class Bus:
        async def handle_event(self, name, payload):
            events.append((name, payload))

    engine.set_event_bus(Bus())
    monkeypatch.setattr(type(engine._settings), "episode_emit_reward_threshold", 0.0, raising=False)
    save = store.save_episode

    def fail_write(**kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr(store, "save_episode", fail_write)
    try:
        assert await engine.run("Get the current time") == "Time observed"
        await engine.drain_background()
        first = engine._last_turn_outcome
        original = next(iter(evolution._episodes.values()))
        assert store.episode_count() == 0 and not events
        monkeypatch.setattr(store, "save_episode", save)
        await engine._learning_bridge._post_turn_review(replace(first, status="cancelled"))
        row = store.get_episode(original.episode_id)
        assert row["context"]["terminal_status"] == "completed" and row["reward"] == 0.0
        assert row["timestamp"] == original.timestamp and row["outcome"] == original.outcome
        assert len(events) == 1 and events[0][1]["terminal_status"] == "completed"
        await engine._learning_bridge._post_turn_review(replace(first, status="failed"))
        assert len(events) == 1
    finally:
        await engine.drain_background()
        semantic.close()
        store.close()


@pytest.mark.parametrize(("provenance", "expected"), [
    ({"trajectory_id": "source-1"}, ("trajectory:source-1",)),
    ({"sources": [{"trajectory_id": "source-1"}, {"trajectory_id": "source_2"},
                  {"trajectory_id": "source-1"}]}, ("trajectory:source-1", "trajectory:source_2")),
    ({"trajectory_id": "source-1", "locator": "https://private.invalid/media?token=redacted",
      "frame_refs": ["private-frame"], "workcell": "private-cell"}, ("trajectory:source-1",)),
    ({"sources": [{"trajectory_id": "source-1"}, None, "foreign", {"trajectory_id": 7}]},
     ("trajectory:source-1",)),
    ({"sources": [{"trajectory_id": "x" * 256}]}, ("trajectory:" + "x" * 256,)),
    ({"sources": [{"trajectory_id": str(number)} for number in range(64)]},
     tuple("trajectory:" + str(number) for number in range(64))),
    ({"sources": [{"trajectory_id": str(number)} for number in range(65)]}, ()),
    ({"trajectory_id": "x" * 257}, ()),
    ({"trajectory_id": "https://private.invalid/media"}, ()),
    ({"trajectory_id": "../private-frame"}, ()),
    ({"trajectory_id": "source\nforged"}, ()),
    ({"trajectory_id": ""}, ()),
    ({"trajectory_id": True}, ()),
    ({"sources": {"trajectory_id": "source-1"}}, ()),
    ({"sources": None, "trajectory_id": "source-1"}, ()),
    ([{"trajectory_id": "source-1"}], ()),
    (None, ()),
])
def test_canonical_media_source_attribution_is_bounded_and_opaque(tmp_path, provenance, expected):
    import hashlib
    from leapflow.learning.document import ProvenanceEntry

    store = SkillDocStore(tmp_path / "skills")
    store.save(SkillDocument(name="inspect-relation", description="Inspect readiness",
        instructions=["Inspect current readiness"], postconditions=["Readiness observed"],
        provenance=[ProvenanceEntry("legacy", reference="trajectory:legacy"),
                    ProvenanceEntry("legacy", reference="trajectory:legacy")],
        metadata=canonical_metadata({}, revision=3, skill_id="relation-doc", source="learned",
            provenance=provenance)))
    original = store.read_content("inspect-relation")
    resolved = SkillInjector(store.skills_dir).resolve("inspect-relation")
    assert resolved.evidence_refs == tuple(dict.fromkeys(("trajectory:legacy", *expected)))
    assert resolved.content == original and store.read_content("inspect-relation") == original
    assert resolved.document_digest == hashlib.sha256(original.encode()).hexdigest()
    assert resolved.postconditions == ("Readiness observed",) and resolved.revision == 3


@pytest.mark.parametrize("canonical", [False, True])
@pytest.mark.parametrize(("identity", "expected"), [
    ("legacy-source", ("trajectory:legacy-source",)),
    ("", ()),
    ("https://private.invalid/media", ()),
    ("x" * 257, ()),
])
def test_legacy_source_identity_is_captured_without_overriding_selected_lessons(tmp_path, canonical, identity, expected):
    import yaml

    metadata = {"revision": 3, "skill_id": "legacy-doc", "source_trajectory_id": identity}
    if canonical:
        metadata = {"leapflow": metadata}
    folder = tmp_path / "legacy-doc"
    folder.mkdir()
    path = folder / "SKILL.md"
    def publish(values):
        path.write_text("---\n" + yaml.safe_dump({"name": "legacy-doc", "description": "Inspect readiness",
            "metadata": values}) + "---\n\nInspect readiness.\n", encoding="utf-8")
    publish(metadata)
    injector = SkillInjector(tmp_path)
    assert injector.resolve("legacy-doc").evidence_refs == expected
    owned = metadata["leapflow"] if canonical else metadata
    owned["provenance"] = {"sources": [{"trajectory_id": "selected-source"}]}
    publish(metadata)
    assert injector.resolve("legacy-doc").evidence_refs == ("trajectory:selected-source",)
    owned["provenance"] = {"sources": [{"trajectory_id": "selected-source"}] * 65}
    publish(metadata)
    assert injector.resolve("legacy-doc").evidence_refs == ()  # No legacy bypass of bounds.


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_canonical_media_source_attribution_stays_frozen_during_invocation(tmp_path, streaming):
    store = SkillDocStore(tmp_path / "skills")
    def publish(identity, revision):
        store.save(SkillDocument(name="inspect-relation", description="Inspect readiness",
            instructions=["Inspect current readiness"], metadata=canonical_metadata({},
                revision=revision, skill_id="relation-doc", source="learned",
                provenance={"trajectory_id": identity})))
    publish("source-before", 3)
    entered, release = asyncio.Event(), asyncio.Event()
    class ProviderBoundary(_OwnedCaptureLLM):
        async def achat(self, messages, **kwargs):
            entered.set()
            await release.wait()
            return await super().achat(messages, **kwargs)
    index = SkillIndex(store.skills_dir)
    engine, semantic = _owned_engine(tmp_path, ProviderBoundary(["Inspection finished"]),
        skill_index=index, skill_injector=SkillInjector(store.skills_dir, index=index))
    async def invoke():
        if streaming:
            return [event async for event in engine.run_stream("/inspect-relation")]
        return await engine.run("/inspect-relation")
    task = asyncio.create_task(invoke())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        publish("source-after", 4)
        release.set()
        await asyncio.wait_for(task, 5)
        await engine.drain_background()
        captured = engine._last_turn_outcome.skill_invocation
        assert captured.revision == 3 and captured.evidence_refs == ("trajectory:source-before",)
        current = SkillInjector(store.skills_dir).resolve("inspect-relation")
        assert current.revision == 4 and current.evidence_refs == ("trajectory:source-after",)
        assert captured.document_digest != current.document_digest
        assert not engine._last_turn_outcome.skill_outcome.verified_success
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await engine.drain_background()
        semantic.close()


def test_invalid_dependencies_remain_visible(tmp_path: Path) -> None:
    folder = tmp_path / "invalid"
    folder.mkdir()
    (folder / "SKILL.md").write_text("---\nname: invalid\nmetadata:\n  leapflow:\n    requires_tools: ['Bash(*)']\n---\nProcedure", encoding="utf-8")
    entry = SkillIndex(tmp_path).get_entry("invalid")
    assert entry is not None and entry.readiness_error
    with pytest.raises(ValueError, match="exact top-level"):
        SkillInjector(tmp_path).resolve("invalid")


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("prefix", ["/teach", "/teach import"])
async def test_media_command_uses_real_engine_and_declared_tool_without_chat_model(tmp_path, monkeypatch, streaming, prefix):
    from leapflow.plugins import ToolPluginRegistry
    from leapflow.plugins.tool_plugins.media_learning import MediaLearningPlugin

    plugins = ToolPluginRegistry()
    plugins.register(MediaLearningPlugin())
    plugins.assemble()
    monkeypatch.setattr("leapflow.plugins._registry", plugins)
    llm = _OwnedCaptureLLM(["must not select or execute another operation"])
    engine, semantic = _owned_engine(tmp_path, llm)
    request = prefix + ' "demo with spaces.mp4" --goal "Readiness condition"'
    try:
        if streaming:
            events = [event async for event in engine.run_stream(request)]
            answer = next(event.content for event in events if event.type == "final")
            assert any(event.type == "tool_start" and event.content == "learn_from_media" for event in events)
        else:
            answer = await engine.run(request)
        assert "dependencies are unavailable" in answer
        assert llm.calls == []
        outcome = engine._last_turn_outcome
        assert outcome.request == request and outcome.status == "refused"
        assert outcome.skill_invocation is None
        assert len(outcome.executions) == 1 and outcome.executions[0].tool_name == "learn_from_media"
        assert outcome.scope.session_id and engine._current_task_contract.workspace_root == str(tmp_path)
        assert not engine._active_skill_invocation
    finally:
        await engine.drain_background()
        semantic.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_natural_language_source_uses_ordinary_model_tool_selection(tmp_path, monkeypatch, streaming):
    from leapflow.plugins import ToolPluginRegistry
    from leapflow.plugins.tool_plugins.media_learning import MediaLearningPlugin

    plugins = ToolPluginRegistry()
    plugins.register(MediaLearningPlugin())
    plugins.assemble()
    monkeypatch.setattr("leapflow.plugins._registry", plugins)
    llm = _OwnedCaptureLLM([LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="import", name="learn_from_media",
        arguments={"sources": ["https://example.com/demo.mp4"]})]), "Evidence is unavailable"])
    engine, semantic = _owned_engine(tmp_path, llm)
    try:
        request = "watch me in this video: https://example.com/demo.mp4 and learn the useful procedure"
        if streaming:
            events = [event async for event in engine.run_stream(request)]
            assert any(event.type == "tool_complete" for event in events)
        else:
            await engine.run(request)
        assert len(llm.calls) == 2
        assert any(tool["function"]["name"] == "learn_from_media" for tool in llm.schemas[0])
        assert engine._last_turn_outcome.skill_invocation is None
        assert any(record.tool_name == "learn_from_media" for record in engine._last_turn_outcome.executions)
    finally:
        await engine.drain_background()
        semantic.close()
