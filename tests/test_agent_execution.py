# Copyright (c) Alibaba, Inc. and its affiliates.
"""Scenario-based integration tests for the agent execution pipeline."""

from __future__ import annotations

import asyncio
import tempfile
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from conftest import StubLLM, make_settings
from leapflow.engine.engine import (
    AgentEngine,
)
from leapflow.engine.tool_dispatch_engine import ToolDispatchEngine
from leapflow.engine._tool_helpers import (
    build_default_registry,
)
from leapflow.memory import (
    EpisodicMemoryProvider, SemanticMemoryProvider, WorkingMemoryProvider,
)
from _fixtures.agent_execution import _FixedClassifier


# ═══════════════════════════════════════════════════════════════════
# Engine scenarios
# ═══════════════════════════════════════════════════════════════════


@pytest.mark.asyncio
async def test_simple_query_returns_answer() -> None:
    """memory_recent intent: LLM synthesizes an answer from recent events."""
    answer = (
        '{"thought":"done","action":{"type":"answer","name":"final",'
        '"payload":{"text":"You edited README.md"}}}'
    )
    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        from leapflow.platform.mock import MockBridge

        rpc = MockBridge()
        llm = StubLLM([answer])
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        imm.ingest("event.fs_change", "File modified: /tmp/README.md", path="/tmp/README.md")
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("memory_recent")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)
            out = await engine.run("What did I change recently?")
            assert "README" in out
            assert llm.call_count == 1
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_react_loop_tool_then_answer() -> None:
    """Unified tool loop: executes a tool call, then returns final answer."""
    # Provide a parseable tool call (time_get), then a plain text final answer
    tool_reply = '<tool_call>{"name": "time_get", "arguments": {}}</tool_call>'
    final_reply = "UI observed successfully"
    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        from leapflow.platform.mock import MockBridge

        rpc = MockBridge()
        llm = StubLLM(
            [
                tool_reply,
                final_reply,
            ]
        )
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("complex")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)
            out = await engine.run("Observe the desktop and tell me what you see.")
            assert out == "UI observed successfully"
            assert llm.call_count >= 2
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_native_tool_evidence_survives_into_follow_up_turn() -> None:
    """A later question sees references without replaying historical tool speech."""
    from leapflow.llm.base import LLMChatResponse, LLMProvider, ToolCallInfo
    from leapflow.platform.mock import MockBridge

    class CaptureNativeLLM(LLMProvider):
        def __init__(self) -> None:
            self.calls: list[list[dict[str, object]]] = []

        async def achat(self, messages, *, stream=True, enable_thinking=False, **kwargs):
            self.calls.append(list(messages))
            if len(self.calls) == 1:
                return LLMChatResponse(
                    content="",
                    tool_calls=[ToolCallInfo(id="clock-1", name="time_get", arguments={})],
                )
            if len(self.calls) == 2:
                return LLMChatResponse(content="The time was collected.")
            return LLMChatResponse(content="Follow-up answered from retained evidence.")

        async def achat_stream(self, messages, *, enable_thinking=False, **kwargs):
            if False:
                yield ""

    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        settings = settings.__class__(**{
            **settings.__dict__,
            "native_tool_calling_enabled": True,
            "llm_context_length": 1_000_000,
            "agent_admission_policy": "legacy",  # Execution script, not discovery policy.
        })
        rpc = MockBridge()
        llm = CaptureNativeLLM()
        wm = WorkingMemoryProvider(max_tokens=125_000)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, _FixedClassifier("complex"))
            assert await engine.run("Collect the current time.") == "The time was collected."
            assert await engine.run("What did you collect previously?") == "Follow-up answered from retained evidence."
            follow_up_prompt = "\n".join(
                str(message.get("content", "")) for message in llm.calls[2]
            )
            assert "## Historical evidence candidates" in follow_up_prompt
            assert "[Tool Evidence" not in follow_up_prompt
            assert "time_get" in follow_up_prompt
            assert engine.context_budget_snapshot["working_memory"]["max_tokens"] == 125_000
            assert engine.context_budget_snapshot["working_memory_trimmed"] is False
            assert wm.evicted_messages == 0
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_dense_tool_batch_retains_bounded_evidence_for_follow_up() -> None:
    """Large research payloads remain bounded, exact on-demand references."""
    from leapflow.llm.base import LLMChatResponse, LLMProvider, ToolCallInfo
    from leapflow.platform.mock import MockBridge

    class DenseResearchLLM(LLMProvider):
        def __init__(self) -> None:
            self.calls: list[list[dict[str, object]]] = []

        async def achat(self, messages, *, stream=True, enable_thinking=False, **kwargs):
            self.calls.append(list(messages))
            if len(self.calls) == 1:
                return LLMChatResponse(
                    content="",
                    tool_calls=[
                        ToolCallInfo(
                            id=f"fetch-{index}",
                            name="web_fetch",
                            arguments={"url": f"https://example.test/{index}"},
                        )
                        for index in range(8)
                    ],
                )
            if len(self.calls) == 2:
                return LLMChatResponse(content="Research collected.")
            return LLMChatResponse(content="Follow-up synthesized.")

        async def achat_stream(self, messages, *, enable_thinking=False, **kwargs):
            if False:
                yield ""

    async def _large_fetch(tool_call, _handlers):
        url = str(tool_call["arguments"]["url"])
        return {
            "ok": True,
            "url": url,
            "final_url": url,
            "status": 200,
            "text": f"FINDING-{url.rsplit('/', 1)[-1]} " + ("x" * 40_000),
        }

    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        settings = settings.__class__(**{
            **settings.__dict__,
            "native_tool_calling_enabled": True,
            "llm_context_length": 1_000_000,
            "agent_admission_policy": "legacy",  # Execution script, not discovery policy.
        })
        rpc = MockBridge()
        llm = DenseResearchLLM()
        wm = WorkingMemoryProvider(max_tokens=125_000)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, _FixedClassifier("complex"))
            engine._tool_dispatch._execute_general_tool = AsyncMock(side_effect=_large_fetch)  # type: ignore[method-assign]
            assert await engine.run("Research eight sources.") == "Research collected."
            assert await engine.run("Synthesize the retained research.") == "Follow-up synthesized."
            records = list(engine._session_evidence.values())
            assert len(records) <= 128
            assert sum(len(record["content"]) for record in records) <= 262_144
            assert all(len(record["content"]) <= 32_768 for record in records)
            assert "FINDING-7" in records[-1]["content"]
            detail = engine._session_persistence.evidence_detail(
                engine._current_session_id, message_ids=[records[-1]["message_id"]])
            assert detail["messages"][0]["metadata"]["truncated"] is True
            follow_up_prompt = "\n".join(
                str(message.get("content", "")) for message in llm.calls[2]
            )
            assert "FINDING-0" not in follow_up_prompt and "FINDING-7" not in follow_up_prompt
            assert "## Historical evidence candidates" in follow_up_prompt
            assert wm.evicted_messages == 0
        finally:
            lt.close()


# Current status (verified during the P0 test-cleanup pass): this test remains a
# genuine XFAIL, not a stale marker. Running it without the decorator still fails
# on cross-contamination, because a single shared AgentEngine keeps per-turn
# substrate on the instance. That is by design — Stage 3 solved concurrency by
# giving each session its OWN engine via build_session_engine (wired in
# daemon/session_coordinator.py), and the passing positive proof lives in
# tests/test_session_factory.py::test_concurrent_session_engines_are_isolated.
@pytest.mark.xfail(
    reason=(
        "Documents a SINGLE shared engine's limitation: two turns run concurrently on one "
        "engine instance cross-contaminate, because per-turn substrate (active frame, working "
        "memory, prompt assembly) lives on that instance. Stage 3 resolves concurrency with "
        "Approach D — the daemon runs each session on its OWN engine (build_session_engine) "
        "bounded by TurnAdmission — rather than isolating a single shared engine, so this stays "
        "xfail intentionally. The positive proof is test_concurrent_session_engines_are_isolated "
        "(separate per-session engines run concurrent turns with no cross-contamination)."
    ),
    strict=False,
)
@pytest.mark.asyncio
async def test_concurrent_engine_turns_are_isolated() -> None:
    import json as _json
    from leapflow.engine.engine import AgentEngine
    from leapflow.engine import build_default_registry
    from leapflow.llm.base import LLMChatResponse, LLMProvider
    from leapflow.platform.mock import MockBridge

    class _EchoLLM(LLMProvider):
        async def achat(self, messages, *, stream=True, enable_thinking=False, **kwargs):
            user = ""
            for m in reversed(messages):
                if m.get("role") == "user":
                    user = str(m.get("content") or "")
                    break
            payload = {"thought": "d", "action": {"type": "answer", "name": "final", "payload": {"text": user}}}
            return LLMChatResponse(content=_json.dumps(payload))

        async def achat_stream(self, messages, *, enable_thinking=False, **kwargs):
            if False:
                yield ""

    class _Simple:
        def classify(self, *a, **k):
            return "simple"

        async def aclassify(self, *a, **k):
            return "simple"

    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        rpc = MockBridge()
        llm = _EchoLLM()
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, _Simple())
            out_a, out_b = await asyncio.gather(
                engine._unified_tool_loop("MARKER-AAA-111"),
                engine._unified_tool_loop("MARKER-BBB-222"),
            )
            # Each turn must reflect only its own input (no cross-contamination).
            assert "111" in out_a and "222" not in out_a
            assert "222" in out_b and "111" not in out_b
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_child_frame_runs_isolated_from_parent() -> None:
    """RB4: a recursive child frame runs the full loop without contaminating the
    parent's per-turn subsystems.

    This is the completeness check for per-turn state isolation: if any per-turn
    subsystem were not swapped around the child run, the parent's reference would
    change (or its state mutate) and an assertion below would fail.
    """
    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        from leapflow.platform.mock import MockBridge

        rpc = MockBridge()
        llm = StubLLM(["child final answer"])  # single round: direct final answer, no tools
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("complex")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)

            # Capture the parent (engine baseline) per-turn subsystems.
            parent_governance = engine._context_governance_controller
            parent_ledger = engine._research_ledger
            parent_usage = engine._usage_tracker
            parent_commitment = engine._prefix_commitment
            parent_compressor = engine._compressor
            assert engine._active_frame is None

            # Per-turn identity must also be scoped to the frame (saved/restored
            # around the child), so a child cannot leak its ids to the parent.
            engine._current_session_id = "parent-sess"
            engine._current_turn_id = "parent-turn"
            engine._current_command_id = "parent-cmd"

            # A child frame must have fresh, distinct subsystems.
            child = engine._build_child_frame("do a subtask", depth=1)
            assert child.governance is not parent_governance
            assert child.ledger is not parent_ledger
            assert child.usage_tracker is not parent_usage
            assert child.depth == 1

            out = await engine._run_child_frame(child)
            assert out == "child final answer"

            # Parent's per-turn subsystems must be restored (references unchanged).
            assert engine._context_governance_controller is parent_governance
            assert engine._research_ledger is parent_ledger
            assert engine._usage_tracker is parent_usage
            assert engine._prefix_commitment is parent_commitment
            assert engine._compressor is parent_compressor
            assert engine._active_frame is None
            # Per-turn ids restored to the parent's after the child run.
            assert engine._current_session_id == "parent-sess"
            assert engine._current_turn_id == "parent-turn"
            assert engine._current_command_id == "parent-cmd"
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_full_loop_subagent_executor_runs_isolated() -> None:
    """RB4 wiring: EngineFrameSubagentExecutor runs a delegated subagent through
    the engine's full loop on an isolated child frame, restricted to permitted
    tools and leaving the parent's per-turn state untouched.
    """
    from leapflow.engine.subagent import EngineFrameSubagentExecutor, SubagentConfig

    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        from leapflow.platform.mock import MockBridge

        rpc = MockBridge()
        llm = StubLLM(["subagent completed the task"])  # single-round final answer
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("complex")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)
            parent_ledger = engine._research_ledger
            parent_governance = engine._context_governance_controller

            executor = EngineFrameSubagentExecutor(
                run_child=engine._run_subagent_goal,
                tool_names=["time_get", "shell_run", "delegate_task"],
                settings=settings,
            )
            # depth=1 with max_depth=2 gates delegate_task out of the child.
            config = SubagentConfig(goal="do a focused subtask", depth=1)
            result = await executor.execute_subagent(config)

            assert result.status == "completed"
            assert "subagent" in result.summary
            # The child ran on an isolated frame: parent references are intact.
            assert engine._research_ledger is parent_ledger
            assert engine._context_governance_controller is parent_governance
            assert engine._active_frame is None
        finally:
            lt.close()


def test_engine_recalibrate_difficulty_applies_and_resets(tmp_path) -> None:
    """S3-L3: enabled calibration installs a bounded scale_k derived from the
    baseline from stored turn signals; reset reverts it exactly.
    """
    import dataclasses

    from leapflow.domain.event_types import EvolutionEventType
    from leapflow.storage.evolution_event_store import DuckDBEvolutionEventStore
    from leapflow.storage.evolution_store import DuckDBEvolutionStore

    settings = dataclasses.replace(make_settings(str(tmp_path)), agent_calibration_enabled=True)
    from leapflow.platform.mock import MockBridge

    rpc = MockBridge()
    llm = StubLLM(["x"])
    wm = WorkingMemoryProvider(max_tokens=1024)
    lt = SemanticMemoryProvider(source=settings.duckdb_path)
    imm = EpisodicMemoryProvider()
    store = DuckDBEvolutionStore(str(tmp_path / "evo.duckdb"))
    audit_store = DuckDBEvolutionEventStore(tmp_path / "audit.duckdb")
    try:
        reg = build_default_registry(rpc, llm, wm, lt)
        classifier = _FixedClassifier("complex")
        engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)
        engine.set_calibration_event_store(audit_store)
        baseline = engine._budget_config.scale_k

        # 20 over-predicted turns: high difficulty costs *less* effort than low.
        for i in range(20):
            difficulty = 0.9 if i % 2 == 0 else 0.1
            steps = 2 if difficulty > 0.5 else 4
            store.save_episode(
                episode_id=f"e{i}", skill_name="turn_x", actions=[],
                outcome="completed", reward=1.0,
                context={"final_difficulty": difficulty, "steps": steps},
            )

        result = engine.recalibrate_difficulty(store)
        assert result.applied is True
        assert engine._budget_config.scale_k < baseline          # over-predicted -> reduce
        assert 0.25 <= engine._budget_config.scale_k <= 3.0       # clamped
        events = audit_store.read(
            profile_id=settings.profile,
            event_type=EvolutionEventType.CALIBRATION_UPDATED,
        )
        assert len(events) == 1
        assert events[0].event.payload["parameter"] == "difficulty_scale"

        engine.reset_calibration()
        assert engine._budget_config.scale_k == baseline          # exact revert
    finally:
        audit_store.close()
        store.close()
        lt.close()


def test_engine_recalibrate_difficulty_disabled_is_noop(tmp_path) -> None:
    """S3-L3: with calibration disabled (default), recalibration never changes the weight."""
    from leapflow.storage.evolution_store import DuckDBEvolutionStore

    settings = make_settings(str(tmp_path))  # agent_calibration_enabled defaults False
    from leapflow.platform.mock import MockBridge

    rpc = MockBridge()
    llm = StubLLM(["x"])
    wm = WorkingMemoryProvider(max_tokens=1024)
    lt = SemanticMemoryProvider(source=settings.duckdb_path)
    imm = EpisodicMemoryProvider()
    store = DuckDBEvolutionStore(str(tmp_path / "evo.duckdb"))
    try:
        reg = build_default_registry(rpc, llm, wm, lt)
        engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, _FixedClassifier("complex"))
        baseline = engine._budget_config.scale_k
        for i in range(20):
            store.save_episode(
                episode_id=f"e{i}", skill_name="turn_x", actions=[],
                outcome="completed", reward=1.0,
                context={"final_difficulty": 0.9, "steps": 1},
            )
        result = engine.recalibrate_difficulty(store)
        assert result.applied is False
        assert "disabled" in result.reason
        assert engine._budget_config.scale_k == baseline
    finally:
        store.close()
        lt.close()


def test_engine_recalibrate_thresholds_applies_and_resets(tmp_path) -> None:
    """S3-L4: premature-finalization signal raises the finalize threshold
    (bounded, from baseline), rebuilding governance; reset reverts to None.
    """
    import dataclasses

    from leapflow.storage.evolution_store import DuckDBEvolutionStore

    settings = dataclasses.replace(make_settings(str(tmp_path)), agent_calibration_enabled=True)
    from leapflow.platform.mock import MockBridge

    rpc = MockBridge()
    llm = StubLLM(["x"])
    wm = WorkingMemoryProvider(max_tokens=1024)
    lt = SemanticMemoryProvider(source=settings.duckdb_path)
    imm = EpisodicMemoryProvider()
    store = DuckDBEvolutionStore(str(tmp_path / "evo.duckdb"))
    try:
        reg = build_default_registry(rpc, llm, wm, lt)
        engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, _FixedClassifier("complex"))
        baseline = settings.context_finalizing_ratio
        # 20 finalizing-posture turns that failed -> premature -> raise threshold.
        for i in range(20):
            store.save_episode(
                episode_id=f"e{i}", skill_name="turn_x", actions=[],
                outcome="failed", reward=-0.5,
                context={"final_posture": "finalizing", "final_difficulty": 0.5},
            )
        result = engine.recalibrate_thresholds(store)
        assert result.applied is True
        assert engine._calibrated_finalizing_ratio >= baseline    # premature -> raise (or clamp)
        assert 0.6 <= engine._calibrated_finalizing_ratio <= 0.98  # clamped band

        engine.reset_threshold_calibration()
        assert engine._calibrated_finalizing_ratio is None
    finally:
        store.close()
        lt.close()


def test_engine_orientation_view_aggregates_ledger(tmp_path) -> None:
    """S4-D1: orientation_view is a read-only unified query over existing state;
    the current research ledger forms the working layer. Changes nothing.
    """
    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        from leapflow.platform.mock import MockBridge

        rpc = MockBridge()
        llm = StubLLM(["x"])
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, _FixedClassifier("complex"))
            engine._research_ledger.note("finding", "A uses DuckDB")
            engine._research_ledger.note("open_question", "does B cache?")

            orientation = engine.orientation_view()
            working_texts = [it.text for it in orientation.by_layer("working")]
            assert "A uses DuckDB" in working_texts
            assert any("does B cache?" in t for t in working_texts)
            # Read-only: the ledger is unchanged (open question still tracked).
            assert engine._research_ledger.open_question_count == 1
        finally:
            lt.close()


def test_child_frame_gets_isolated_session(tmp_path) -> None:
    """S4-E: a recursive child frame persists under its own isolated ``sub_``
    session, never the parent turn's session.
    """
    import dataclasses

    class _FakeConvStore:
        def __init__(self) -> None:
            self.created: list = []

        def create_session(self, session_id, **kwargs) -> None:
            self.created.append(session_id)

    with tempfile.TemporaryDirectory() as td:
        settings = dataclasses.replace(make_settings(td), session_persistence_enabled=True)
        from leapflow.platform.mock import MockBridge

        rpc = MockBridge()
        llm = StubLLM(["x"])
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, _FixedClassifier("complex"))
            engine._conversation_store = _FakeConvStore()

            root_sid = engine._session_persistence._ensure_session_for_frame(engine._build_root_frame("hello"), "hello")
            child = engine._build_child_frame("sub goal", depth=1)
            child_sid = engine._session_persistence._ensure_session_for_frame(child, "sub goal")

            assert child_sid is not None and child_sid.startswith("sub_")
            assert child_sid != root_sid                     # isolated from the root session
            assert child_sid != engine._current_session_id   # never the parent's session
        finally:
            lt.close()


def test_periodic_recalibration_runs_every_interval(tmp_path) -> None:
    """E-2: with a positive interval, S3 calibration re-runs every N root turns
    (0 = one-shot only). Bounded/gated like the underlying recalibration.
    """
    import dataclasses

    from leapflow.storage.evolution_store import DuckDBEvolutionStore

    settings = dataclasses.replace(
        make_settings(str(tmp_path)),
        agent_calibration_enabled=True,
        agent_calibration_interval_turns=2,
    )
    from leapflow.platform.mock import MockBridge

    rpc = MockBridge()
    llm = StubLLM(["x"])
    wm = WorkingMemoryProvider(max_tokens=1024)
    lt = SemanticMemoryProvider(source=settings.duckdb_path)
    imm = EpisodicMemoryProvider()
    store = DuckDBEvolutionStore(str(tmp_path / "evo.duckdb"))
    try:
        reg = build_default_registry(rpc, llm, wm, lt)
        engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, _FixedClassifier("complex"))
        # Over-predicted episodes so recalibration reduces scale_k when it fires.
        for i in range(20):
            difficulty = 0.9 if i % 2 == 0 else 0.1
            steps = 2 if difficulty > 0.5 else 4
            store.save_episode(
                episode_id=f"e{i}", skill_name="turn_x", actions=[],
                outcome="completed", reward=1.0,
                context={"final_difficulty": difficulty, "steps": steps},
            )
        engine.set_calibration_store(store)
        baseline = engine._budget_config.scale_k

        engine._calibration_manager._maybe_periodic_recalibration()          # turn 1: counter 1 < 2 -> no change
        assert engine._budget_config.scale_k == baseline
        engine._calibration_manager._maybe_periodic_recalibration()          # turn 2: interval hit -> recalibrate
        assert engine._budget_config.scale_k < baseline
    finally:
        store.close()
        lt.close()


def test_periodic_recalibration_off_by_default(tmp_path) -> None:
    """E-2: interval 0 (default) never re-calibrates even when enabled."""
    import dataclasses

    from leapflow.storage.evolution_store import DuckDBEvolutionStore

    settings = dataclasses.replace(make_settings(str(tmp_path)), agent_calibration_enabled=True)
    from leapflow.platform.mock import MockBridge

    rpc = MockBridge()
    llm = StubLLM(["x"])
    wm = WorkingMemoryProvider(max_tokens=1024)
    lt = SemanticMemoryProvider(source=settings.duckdb_path)
    imm = EpisodicMemoryProvider()
    store = DuckDBEvolutionStore(str(tmp_path / "evo.duckdb"))
    try:
        reg = build_default_registry(rpc, llm, wm, lt)
        engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, _FixedClassifier("complex"))
        for i in range(20):
            store.save_episode(
                episode_id=f"e{i}", skill_name="turn_x", actions=[],
                outcome="completed", reward=1.0,
                context={"final_difficulty": 0.9, "steps": 1},
            )
        engine.set_calibration_store(store)
        baseline = engine._budget_config.scale_k
        for _ in range(5):
            engine._calibration_manager._maybe_periodic_recalibration()
        assert engine._budget_config.scale_k == baseline    # interval 0 -> never fires
    finally:
        store.close()
        lt.close()


def _long_messages(pairs: int = 30) -> list:
    msgs = [{"role": "system", "content": "You are a helpful agent."}]
    for i in range(pairs):
        msgs.append({"role": "user", "content": ("context token " * 40) + f" #{i}"})
        msgs.append({"role": "assistant", "content": ("response detail " * 40) + f" #{i}"})
    return msgs


def _writeback_engine(td, *, enabled: bool):
    import dataclasses

    from conftest import make_settings
    settings = dataclasses.replace(
        make_settings(td), llm_context_length=400, agent_compression_writeback=enabled,
    )
    from leapflow.platform.mock import MockBridge
    rpc = MockBridge()
    llm = StubLLM(["x"])
    wm = WorkingMemoryProvider(max_tokens=1024)
    lt = SemanticMemoryProvider(source=settings.duckdb_path)
    imm = EpisodicMemoryProvider()
    reg = build_default_registry(rpc, llm, wm, lt)
    engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, _FixedClassifier("complex"))
    return engine, lt


def test_compression_writeback_persists_when_enabled() -> None:
    """E-3 (CL-8): with writeback on, structural compression is persisted back into
    the loop's message history (so the frozen prefix stays byte-stable). Off = intact.
    """
    with tempfile.TemporaryDirectory() as td:
        engine, lt = _writeback_engine(td, enabled=True)
        try:
            messages = _long_messages()
            before = len(messages)
            engine._prompt_assembler._prepare_llm_messages(messages)
            assert len(messages) < before        # write-back shrank the history
            assert messages[0]["role"] == "system"  # cacheable prefix preserved
        finally:
            lt.close()


def test_compression_writeback_off_leaves_history_intact() -> None:
    with tempfile.TemporaryDirectory() as td:
        engine, lt = _writeback_engine(td, enabled=False)
        try:
            messages = _long_messages()
            before = len(messages)
            engine._prompt_assembler._prepare_llm_messages(messages)
            assert len(messages) == before       # default off: history unchanged
        finally:
            lt.close()


def _adaptive_engine(td):
    from conftest import make_settings
    from leapflow.platform.mock import MockBridge
    settings = make_settings(td)
    rpc = MockBridge()
    llm = StubLLM(["x"])
    wm = WorkingMemoryProvider(max_tokens=1024)
    lt = SemanticMemoryProvider(source=settings.duckdb_path)
    imm = EpisodicMemoryProvider()
    reg = build_default_registry(rpc, llm, wm, lt)
    engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, _FixedClassifier("complex"))
    return engine, lt, settings


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["native", "text", "stream"])
@pytest.mark.parametrize("stop", ["stall", "context", "completion", "productive", "actions"])
async def test_terminal_tool_selection_cannot_resume_execution(tmp_path, monkeypatch, mode, stop):
    """Replay runaway observations without shell execution or desktop operations."""
    import json
    from leapflow.engine._stream_helpers import StreamSink
    from leapflow.llm.base import LLMChatResponse, ToolCallInfo

    engine, memory, _ = _adaptive_engine(str(tmp_path))
    calls = []
    final_requests = []

    async def observe(arguments):
        calls.append(dict(arguments))
        return {"ok": True, "stdout": "" if stop == "actions" else
                str(len(calls)) if stop == "productive" else "already open",
                "stderr": "", "exit_code": 0, "execution_policy": "mutating_idempotent"}

    class LoopLLM(StubLLM):
        async def achat(self, messages, **kwargs):
            self._call_count += 1
            finalizing = any("This turn stopped because:" in str(m.get("content", "")) for m in messages)
            if finalizing:
                final_requests.append(kwargs)
                assert not kwargs.get("tools")
                return LLMChatResponse(content="Dispatch completed; visibility was not verified.")
            if stop in {"productive", "actions"} and len(calls) == 10:
                return LLMChatResponse(content="All ten steps completed.")
            arguments = {"command": f"observation variant {self._call_count}"}
            if mode == "native":
                assert kwargs.get("tools")
                return LLMChatResponse(content="", tool_calls=[ToolCallInfo(
                    id=f"call-{self._call_count}", name="shell_run", arguments=arguments)])
            return LLMChatResponse(content='<tool_call>' + json.dumps(
                {"name": "shell_run", "arguments": arguments}) + '</tool_call>')

        async def achat_stream(self, messages, **kwargs):
            yield (await self.achat(messages, **kwargs)).content

    engine._llm = LoopLLM()
    engine._settings = replace(engine._settings, native_tool_calling_enabled=mode == "native",
        agent_stall_rounds=2, agent_admission_policy="legacy", llm_context_length=1_000_000)
    engine._budget_config = replace(engine._budget_config, max_iterations=20, iter_ceiling=0,
                                    soft_limit=16, warning_threshold=12)
    engine._guardrail = None
    monkeypatch.setattr(engine._tool_dispatch, "_unified_tool_handlers", lambda: {"shell_run": observe})
    # This replay starts after capability disclosure; discovery has separate tests.
    monkeypatch.setattr(engine._tool_dispatch, "_capability_unavailable", lambda name: None)
    prepare = engine._prompt_assembler._prepare_llm_messages

    def prepare_and_stop(messages, **kwargs):
        prepared = prepare(messages, **kwargs)
        if len(calls) == 1 and kwargs.get("round_number", 0) > 0:
            if stop == "context":
                engine._last_context_snapshot["forced_final_answer"] = True
            elif stop == "completion":
                engine._active_frame.metadata["task_completion_ready"] = True
        return prepared

    monkeypatch.setattr(engine._prompt_assembler, "_prepare_llm_messages", prepare_and_stop)
    try:
        frame = engine._build_root_frame("Open an image, then perform the requested remaining steps")
        answer = await engine._run_agent_loop(frame, sink=StreamSink() if mode == "stream" else None)
        if stop in {"productive", "actions"}:
            assert len(calls) == 10 and answer == "All ten steps completed."
            assert not final_requests
        else:
            assert len(calls) == (3 if stop == "stall" else 1)
            assert len(final_requests) == 1 and "visibility was not verified" in answer
            assert frame.metadata["tool_stop_reason"]
    finally:
        await engine.drain_background()
        memory.close()


def test_observation_identity_does_not_follow_command_spelling(tmp_path):
    from leapflow.engine.agent_loop import AgentLoopFrame

    engine, memory, _ = _adaptive_engine(str(tmp_path))
    frame = AgentLoopFrame(user_text="open image")
    try:
        for n in range(30):
            result = {"ok": True, "stdout": "already open", "stderr": "", "returncode": 0,
                      "execution_id": str(n), "tool_call_id": str(n)}
            engine._record_executed_calls(frame, [{"name": "shell_run", "arguments": {"command": str(n)},
                                                  "result": result}])
        assert len(frame.executed_calls) == 1
        engine._record_executed_calls(frame, [{"name": "shell_run", "arguments": {},
            "result": {"ok": True, "stdout": "new evidence", "exit_code": 0}}])
        assert len(frame.executed_calls) == 2
        engine._record_executed_calls(frame, [{"name": "shell_run", "arguments": {"command": "repeated"},
            "result": {"ok": True, "duplicate_suppressed": True}}])
        assert len(frame.executed_calls) == 2
        engine._record_executed_calls(frame, [{"name": "shell_run", "arguments": {"command": "missing"}}])
        assert len(frame.executed_calls) == 2
    finally:
        memory.close()


def test_deterministic_finalization_retains_the_actual_stop_reason(tmp_path):
    engine, memory, _ = _adaptive_engine(str(tmp_path))
    try:
        reason = "no new evidence or actions for 6 consecutive rounds"
        answer = engine._budget_exhausted_response([], stop_reason=reason)
        assert reason in answer and "reasoning step limit" not in answer
        assert "uncertain actions" in answer and "continue" in answer
    finally:
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True])
async def test_forced_synthesis_rejects_tool_requests(tmp_path, native):
    from leapflow.llm.base import LLMChatResponse, ToolCallInfo

    engine, memory, _ = _adaptive_engine(str(tmp_path))
    try:
        engine._llm.achat = AsyncMock(return_value=LLMChatResponse(
            content="" if native else '<tool_call>{"name":"shell_run","arguments":{}}</tool_call>',
            tool_calls=[ToolCallInfo(id="ignored", name="shell_run", arguments={})] if native else []))
        assert await engine._synthesize_forced_answer([{"role": "user", "content": "open image"}]) == ""
    finally:
        memory.close()


def test_progress_gated_budget_extension_decision() -> None:
    """P0: extend the budget only when productively unfinished (open ledger work,
    not stalled, within resources); stop when stalled or the ledger is complete.
    """
    from leapflow.engine.agent_loop import AgentLoopFrame

    with tempfile.TemporaryDirectory() as td:
        engine, lt, settings = _adaptive_engine(td)
        try:
            frame = AgentLoopFrame(user_text="x")
            # Open question + not stalled + resources ok -> extend.
            engine._research_ledger.note("open_question", "How does X cache?")
            frame.stalled_rounds = 0
            assert engine._should_extend_budget(frame) is True
            # Stalled beyond threshold -> stop (let it converge).
            frame.stalled_rounds = settings.agent_stall_rounds
            assert engine._should_extend_budget(frame) is False
            # Ledger reports completion (0 open questions) -> stop.
            frame.stalled_rounds = 0
            engine._research_ledger.note("resolved", "How does X cache")
            assert engine._research_ledger.open_question_count == 0
            assert engine._should_extend_budget(frame) is False
        finally:
            lt.close()


def test_soft_limit_notice_names_real_signals_and_is_sent_once() -> None:
    """The soft-limit nudge states rounds used/cap and the condition that refused
    an extension; it is injected once per turn, never claims the budget or the
    context window is exhausted, and leaves continuation to the model."""
    from leapflow.engine.agent_loop import AgentLoopFrame
    from leapflow.engine.budget import BudgetConfig, IterationBudget

    with tempfile.TemporaryDirectory() as td:
        engine, lt, settings = _adaptive_engine(td)
        try:
            frame = AgentLoopFrame(user_text="x")
            budget = IterationBudget(BudgetConfig(max_iterations=8, soft_limit=6, warning_threshold=4))
            for _ in range(6):
                budget.consume()
            assert budget.status().value == "soft_limit"
            frame.stalled_rounds = settings.agent_stall_rounds
            notice = engine._soft_limit_notice(budget, frame)
            assert "6 of 8 reasoning rounds" in notice
            assert f"{settings.agent_stall_rounds} consecutive rounds" in notice
            assert "exhaust" not in notice and "context" not in notice
            assert "continue with the next step" in notice
            # Ledger-complete and cost-limited refusals name their own condition.
            frame.stalled_rounds = 0
            assert "no open questions" in engine._soft_limit_notice(budget, frame)
            engine._within_resource_limits = lambda: False
            assert "cost budget is spent" in engine._soft_limit_notice(budget, frame)
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_soft_limit_nudge_is_injected_once_per_turn() -> None:
    """Once the soft limit is hit without an extension the nudge is appended once,
    not after every remaining round: per-round re-injection is what made the model
    report a budget that was never exhausted."""
    import json
    from dataclasses import replace
    from leapflow.llm.base import LLMChatResponse

    class LoopLLM(StubLLM):
        def __init__(self) -> None:
            super().__init__()
            self.prompts = []

        async def achat(self, messages, **kwargs):
            self._call_count += 1
            self.prompts.append(list(messages))
            if self._call_count <= 3:
                call = {"name": "time_get", "arguments": {"step": self._call_count}}
                return LLMChatResponse(content="\u27e6" + json.dumps(call) + "\u27e7")
            return LLMChatResponse(content="Finished the readings.")

        async def achat_stream(self, messages, **kwargs):
            yield (await self.achat(messages, **kwargs)).content

    with tempfile.TemporaryDirectory() as td:
        engine, lt, _ = _adaptive_engine(td)
        try:
            # Soft limit at round 2; rounds 2-3 run under it before the cap ends the turn.
            engine._budget_config = replace(
                engine._budget_config, max_iterations=4, soft_limit=2, warning_threshold=1, iter_ceiling=0,
            )
            engine._settings = replace(engine._settings, native_tool_calling_enabled=False)
            engine._within_resource_limits = lambda: False
            llm = LoopLLM()
            engine._llm = llm
            answer = await engine._unified_tool_loop("Collect several distinct readings")
            assert answer == "Finished the readings."
            nudges = [
                sum("reasoning rounds" in str(msg.get("content", "")) for msg in prompt)
                for prompt in llm.prompts
            ]
            # Round 1 precedes the soft limit; rounds 2-3 and the finalization see exactly one.
            assert nudges == [0, 0, 1, 1]
        finally:
            lt.close()


def test_update_progress_and_stall_tracks_progress() -> None:
    """P0: stall counter increments when the progress marker is unchanged and
    resets when new evidence/ledger progress appears."""
    from leapflow.engine.agent_loop import AgentLoopFrame

    with tempfile.TemporaryDirectory() as td:
        engine, lt, _ = _adaptive_engine(td)
        try:
            frame = AgentLoopFrame(user_text="x")
            engine._last_context_snapshot = {"context_governance": {"evidence_count": 1, "sources_seen": 1}}
            engine._update_progress_and_stall(frame)     # first marker recorded
            assert frame.stalled_rounds == 0
            engine._update_progress_and_stall(frame)     # unchanged -> stall++
            assert frame.stalled_rounds == 1
            engine._update_progress_and_stall(frame)
            assert frame.stalled_rounds == 2
            # New evidence surfaces -> progress -> reset.
            engine._last_context_snapshot = {"context_governance": {"evidence_count": 9, "sources_seen": 3}}
            engine._update_progress_and_stall(frame)
            assert frame.stalled_rounds == 0
        finally:
            lt.close()


def test_record_executed_calls_counts_only_new_successful_actions() -> None:
    """Successful executions advance the stall marker; failures do not, and an
    identical successful call adds nothing new (a polling loop is not progress)."""
    from leapflow.engine.agent_loop import AgentLoopFrame

    with tempfile.TemporaryDirectory() as td:
        engine, lt, _ = _adaptive_engine(td)
        try:
            frame = AgentLoopFrame(user_text="x")
            engine._record_executed_calls(frame, [
                {"name": "hw_skill_run", "arguments": {"skill": "motion.sequence", "steps": [1]},
                 "result": {"ok": False, "error": "unreachable"}},
                {"name": "hw_skill_run", "arguments": {"steps": [2], "skill": "motion.sequence"},
                 "result": {"ok": True}},
                {"name": "hw_skill_run", "arguments": '{"skill": "motion.sequence", "steps": [2]}',
                 "result": {"ok": True}},
                {"name": "hw_skill_run", "arguments": {"skill": "motion.sequence", "steps": [3]},
                 "result": {"ok": True}},
            ])
            assert len(frame.executed_calls) == 2
            assert all(name.startswith("hw_skill_run:") for name in frame.executed_calls)
            # The execution breadth is part of the stall marker.
            engine._update_progress_and_stall(frame)
            engine._update_progress_and_stall(frame)
            assert frame.stalled_rounds == 1
            frame.executed_calls.add("hw_skill_run:{\"skill\":\"motion.sequence\",\"steps\":[4]}")
            engine._update_progress_and_stall(frame)
            assert frame.stalled_rounds == 0 and frame.execution_progress is True
            # New actions outweigh a ledger that already reports no open questions.
            engine._research_ledger.note("open_question", "Where is the block?")
            engine._research_ledger.note("resolved", "Where is the block")
            assert engine._should_extend_budget(frame) is True
            engine._update_progress_and_stall(frame)
            assert frame.execution_progress is False
            assert engine._should_extend_budget(frame) is False
        finally:
            lt.close()


def test_record_executed_calls_follows_a_declared_progress_key() -> None:
    """A result that declares task_progress is keyed by that declaration: the same
    program with different arguments is one action, a different program is new, and
    a failed run's declaration counts for nothing."""
    from leapflow.engine.agent_loop import AgentLoopFrame

    with tempfile.TemporaryDirectory() as td:
        engine, lt, _ = _adaptive_engine(td)
        try:
            frame = AgentLoopFrame(user_text="x")
            engine._record_executed_calls(frame, [
                {"name": "hw_skill_run", "arguments": {"speed": 0.3},
                 "result": {"ok": True, "task_progress": {"key": "wc:grasp:d1"}}},
                {"name": "hw_skill_run", "arguments": {"speed": 0.6},
                 "result": {"ok": True, "task_progress": {"key": "wc:grasp:d1"}}},
                {"name": "hw_context_snapshot", "arguments": {},
                 "result": {"ok": True, "task_progress": {"key": "snap-a"}}},
                {"name": "hw_context_snapshot", "arguments": {},
                 "result": {"ok": True, "task_progress": {"key": "snap-b"}}},
                {"name": "hw_skill_run", "arguments": {"speed": 0.9},
                 "result": {"ok": False, "task_progress": {"key": "wc:grasp:d2"}}},
            ])
            assert frame.executed_calls == {
                "hw_skill_run:progress:wc:grasp:d1",
                "hw_context_snapshot:progress:snap-a",
                "hw_context_snapshot:progress:snap-b",
            }
        finally:
            lt.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("repeat_same_call", [False, True])
async def test_execution_only_turn_is_not_misread_as_stalled(repeat_same_call) -> None:
    """A hardware-style turn gathers no file/shell evidence; each new successful
    action is progress, while the same successful call repeated is a stall."""
    import json
    from dataclasses import replace
    from leapflow.llm.base import LLMChatResponse

    class ActionLLM(StubLLM):
        def __init__(self) -> None:
            super().__init__()

        async def achat(self, messages, **kwargs):
            self._call_count += 1
            if self._call_count <= 4:
                step = 1 if repeat_same_call else self._call_count
                call = {"name": "time_get", "arguments": {"step": step}}
                return LLMChatResponse(content="\u27e6" + json.dumps(call) + "\u27e7")
            return LLMChatResponse(content="Sequence complete.")

        async def achat_stream(self, messages, **kwargs):
            yield (await self.achat(messages, **kwargs)).content

    with tempfile.TemporaryDirectory() as td:
        engine, lt, _ = _adaptive_engine(td)
        try:
            engine._budget_config = replace(
                engine._budget_config, max_iterations=6, soft_limit=5, warning_threshold=3, iter_ceiling=0,
            )
            engine._settings = replace(engine._settings, native_tool_calling_enabled=False,
                                       agent_validate_tool_args=False)
            engine._llm = ActionLLM()
            engine._tool_dispatch._capability_unavailable = lambda name: None

            async def action(args):
                return {"ok": True, "task_progress": {"key": str(args["step"])}}

            engine._tool_dispatch._unified_tool_handlers = lambda: {"time_get": action}
            answer = await engine._unified_tool_loop("Run the whole sequence")
            frame = engine._active_frame
            if repeat_same_call:
                # Four identical successful calls: new evidence never arrives, so the
                # stall counter climbs (and the repetition guardrail may halt sooner).
                assert frame.stalled_rounds >= 2
            else:
                assert answer == "Sequence complete."
                assert frame.stalled_rounds == 0
                assert engine._should_extend_budget(frame) is True
        finally:
            lt.close()


def test_stagnation_guard_ignores_injected_context() -> None:
    """Guardrail fix: StagnationGuard counts only genuine tool results, not
    injected user context (ledger/live signals/memory), so a context-heavy long
    task with successful tools is not falsely flagged as stagnating."""
    from leapflow.engine.tools.tool_guardrails import StagnationGuard

    guard = StagnationGuard(window=5, min_success_rate=0.5)
    history: list = []
    for i in range(5):
        history.append({"role": "tool", "content": '{"ok": true, "n": %d}' % i})
        history.append({"role": "user", "content": "MEMORY_CONTEXT: prior experience ..."})
        history.append({"role": "user", "content": "## Research Ledger (task state) ..."})

    assert guard.check(history).violated is False   # noise excluded; all tools succeeded


def test_stagnation_guard_flags_genuine_tool_failures() -> None:
    from leapflow.engine.tools.tool_guardrails import StagnationGuard

    guard = StagnationGuard(window=5, min_success_rate=0.5)
    history = [{"role": "tool", "content": '{"ok": false, "error": "boom"}'} for _ in range(6)]
    assert guard.check(history).violated is True    # genuine failures -> flagged


def test_guardrail_halt_suppressed_while_progressing() -> None:
    """Guardrail is progress-aware: a halt/nudge is suppressed while the task is
    advancing (stall counter 0) and only escalates once the task is stalled."""
    from leapflow.engine.agent_loop import AgentLoopFrame
    from leapflow.engine.tools.tool_guardrails import GuardrailViolation

    class _HaltGuard:
        def check(self, history):
            return GuardrailViolation(violated=True, reason="loop", severity="halt", suggestion="stop")

        def reset(self):
            pass

    with tempfile.TemporaryDirectory() as td:
        engine, lt, _ = _adaptive_engine(td)
        try:
            engine._guardrail = _HaltGuard()
            frame = AgentLoopFrame(user_text="x")
            engine._active_frame = frame
            msgs = [{"role": "user", "content": "x"}]

            frame.stalled_rounds = 0
            assert engine._tool_dispatch._check_guardrail(msgs) is None      # progressing -> halt suppressed
            frame.stalled_rounds = 2
            assert engine._tool_dispatch._check_guardrail(msgs) == "halt"     # stalled -> halt fires
        finally:
            lt.close()


def test_repetition_guard_is_result_aware() -> None:
    """Root-cause guard: a repeated tool call only halts when it also returns the
    *same* result (zero information gain). A call whose result changes each time
    (legitimate polling) is progress and must not be flagged. The no-progress
    halt is ``progress_independent`` so the engine honours it without consulting
    the coarse global stall marker."""
    from leapflow.engine.tools.tool_guardrails import RepetitionGuard

    def _call(name: str, args: str, cid: int) -> dict:
        return {
            "role": "assistant",
            "tool_calls": [{"id": cid, "function": {"name": name, "arguments": args}}],
        }

    def _result(cid: int, content: str) -> dict:
        return {"role": "tool", "tool_call_id": cid, "content": content}

    guard = RepetitionGuard(max_repeats=3)

    # Same call + identical result three times -> stuck loop -> halt.
    stuck: list = []
    for i in range(3):
        stuck.append(_call("hw_list", "{}", i))
        stuck.append(_result(i, '{"ok": true, "count": 1}'))
    v = guard.check(stuck)
    assert v.violated and v.severity == "halt" and v.progress_independent

    # Same call but a changing result each time (polling) -> not flagged.
    polling: list = []
    for i in range(3):
        polling.append(_call("hw_read", '{"d": "s"}', 100 + i))
        polling.append(_result(100 + i, '{"ok": true, "value": %d}' % i))
    assert guard.check(polling).violated is False


def test_failure_fingerprint_and_guard_ignore_volatile_screenshot_details() -> None:
    import json

    from leapflow.engine.tools.tool_guardrails import FailureFingerprint, RepetitionGuard

    first = FailureFingerprint.from_result(
        "screenshot",
        {"screenshot_out_file": "/tmp/leapflow_screenshot_aaaaaaaa.png", "timestamp": 1700000000},
        {
            "ok": False,
            "failure_code": "cua_driver_unavailable",
            "returncode": 251,
            "error": "Traceback: File /tmp/leapflow_screenshot_aaaaaaaa.png, line 41 at 1700000000",
        },
    )
    second = FailureFingerprint.from_result(
        "screenshot",
        {"screenshot_out_file": "/tmp/leapflow_screenshot_bbbbbbbb.png", "timestamp": 1700000001},
        {
            "ok": False,
            "failure_code": "cua_driver_unavailable",
            "returncode": 251,
            "error": "Traceback: File /tmp/leapflow_screenshot_bbbbbbbb.png, line 99 at 1700000001",
        },
    )
    assert first.digest == second.digest

    history: list[dict] = []
    for index, fingerprint in enumerate((first, second, first)):
        history.append({
            "role": "assistant",
            "tool_calls": [{
                "id": index,
                "function": {
                    "name": "screenshot",
                    "arguments": '{"screenshot_out_file":"/tmp/leapflow_screenshot_%08x.png"}' % index,
                },
            }],
        })
        history.append({
            "role": "tool",
            "tool_call_id": index,
            "content": json.dumps({
                "ok": False,
                "failure_code": fingerprint.failure_code,
                "returncode": fingerprint.returncode,
                "error": "driver unavailable at line %d" % (index + 1),
            }),
        })
    assert RepetitionGuard(max_repeats=3).check(history).violated is True


def test_progress_independent_halt_fires_while_progressing() -> None:
    """A ``progress_independent`` halt (the same tool returning the same result)
    must stop the loop even when the global stall marker still reads as advancing
    -- otherwise a genuine no-op loop spins until the iteration budget is spent
    and the user gets a canned step-limit notice instead of an answer."""
    from leapflow.engine.agent_loop import AgentLoopFrame
    from leapflow.engine.tools.tool_guardrails import GuardrailViolation

    class _NoProgressHaltGuard:
        def check(self, history):
            return GuardrailViolation(
                violated=True,
                reason="loop",
                severity="halt",
                suggestion="stop",
                progress_independent=True,
            )

        def reset(self):
            pass

    with tempfile.TemporaryDirectory() as td:
        engine, lt, _ = _adaptive_engine(td)
        try:
            engine._guardrail = _NoProgressHaltGuard()
            frame = AgentLoopFrame(user_text="x")
            engine._active_frame = frame
            frame.stalled_rounds = 0
            msgs = [{"role": "user", "content": "x"}]
            # Not stalled, yet the halt fires because it is progress-independent.
            assert engine._tool_dispatch._check_guardrail(msgs) == "halt"
        finally:
            lt.close()


def test_turn_cap_guard_per_turn_semantics() -> None:
    """TurnCapGuard must count only the current turn's tool calls.

    Scenario: turn 1 makes 8 tool calls (cap=10). After reset + prime,
    turn 2 makes 3 calls. Turn 2 must NOT be halted because turn 1's
    8 calls are excluded by the per-turn baseline. A single turn that
    exceeds the cap MUST halt."""
    from leapflow.engine.tools.tool_guardrails import TurnCapGuard

    def _assistant_with_n_calls(n: int, start_id: int = 0) -> list:
        """Build n assistant messages, each with one tool_call."""
        return [
            {
                "role": "assistant",
                "tool_calls": [{"id": start_id + i, "function": {"name": "t", "arguments": "{}"}}],
            }
            for i in range(n)
        ]

    guard = TurnCapGuard(max_calls=10)

    # ── Turn 1 ──
    prior_turns: list = []  # empty at start
    messages_t1: list = [{"role": "user", "content": "turn-1"}]
    # Prime baseline (prior turns = 0 calls)
    guard.reset()
    guard.check(messages_t1)

    # Simulate 8 tool calls during turn 1
    messages_t1.extend(_assistant_with_n_calls(8))
    v = guard.check(messages_t1)
    assert not v.violated, "8 calls under cap of 10 should not halt"

    # ── Turn 2 ──
    # Prior turns now include turn 1's 8 calls
    prior_turns = list(messages_t1)
    messages_t2: list = prior_turns + [{"role": "user", "content": "turn-2"}]
    guard.reset()
    guard.check(messages_t2)  # Prime: baseline captures 8 prior calls

    # Add 3 new calls in turn 2
    messages_t2.extend(_assistant_with_n_calls(3, start_id=100))
    v = guard.check(messages_t2)
    assert not v.violated, "Turn 2 has only 3 calls; prior turn's 8 must be excluded"

    # ── Single turn exceeding cap ──
    guard.reset()
    over_msgs: list = [{"role": "user", "content": "big-turn"}]
    guard.check(over_msgs)  # Prime baseline (0 prior calls)
    over_msgs.extend(_assistant_with_n_calls(12))
    v = guard.check(over_msgs)
    assert v.violated, "12 calls in one turn must trigger the cap"
    assert v.severity == "halt"
    assert v.progress_independent


def _turn_cap_history(results: list, *, start: int = 0, distinct: bool = True) -> list[dict]:
    """Build correlated native assistant/tool records for a cap evaluation window."""
    import json

    history = []
    for index, result in enumerate(results, start):
        history.append({
            "role": "assistant",
            "tool_calls": [{"id": str(index), "function": {
                "name": "hw_skill_run", "arguments": {"step": index if distinct else 0},
            }}],
        })
        if result is not None:
            history.append({"role": "tool", "tool_call_id": str(index), "content": json.dumps(result)})
    return history


def test_turn_cap_extension_uses_only_current_window_and_resets() -> None:
    from leapflow.engine.tools.tool_guardrails import TurnCapGuard

    guard = TurnCapGuard(max_calls=4, hard_max_calls=8)
    history = _turn_cap_history([{"ok": True}] * 120)
    assert not guard.check(history).violated
    history += _turn_cap_history([{"ok": True}] * 4, start=120)
    assert guard.check(history).extendable
    assert guard.extend(2) == 6
    history += _turn_cap_history([{"ok": False}] * 2, start=124)
    violation = guard.check(history)
    assert violation.violated and not violation.extendable
    guard.reset()
    assert guard.cap == 4
    assert not guard.check(history).violated
    history += _turn_cap_history([{"ok": True}] * 4, start=126)
    assert guard.check(history).extendable
    assert guard.extend(100) == 104  # Past the hard cap the guard never clamps; the engine gates.
    history += _turn_cap_history([{"ok": True}] * 4, start=130)
    assert not guard.check(history).violated


def test_turn_cap_hard_cap_is_a_stricter_gate_not_a_stop() -> None:
    from leapflow.engine.tools.tool_guardrails import TurnCapGuard

    guard = TurnCapGuard(max_calls=4, hard_max_calls=6)
    guard.check([])
    history = _turn_cap_history([{"ok": True}] * 4)
    soft = guard.check(history)
    assert soft.violated and soft.extendable and not soft.strict
    assert guard.extend(2) == 6
    history += _turn_cap_history([{"ok": True}] * 2, start=4)
    hard = guard.check(history)
    assert hard.violated and hard.extendable and hard.strict  # the engine's marker must now agree
    assert hard.reason.endswith("(6/6)")
    assert guard.extend(2) == 8
    history += _turn_cap_history([{"ok": True}] * 2, start=6)
    assert guard.check(history).strict  # and stays strict past the hard cap

    # A rerun of the same declared program is not distinct work, whatever its arguments.
    repeated = TurnCapGuard(max_calls=4, hard_max_calls=6)
    repeated.check([])
    same = _turn_cap_history([{"ok": True, "task_progress": {"key": "program-1"}}] * 4)
    assert not repeated.check(same).extendable


def test_turn_cap_window_ignores_consent_outcomes() -> None:
    from leapflow.engine.tools.tool_guardrails import TurnCapGuard

    guard = TurnCapGuard(max_calls=4, hard_max_calls=6)
    guard.check([])
    # Two approvals refused by the user are not failed attempts: the two runs decide.
    history = _turn_cap_history(
        [{"ok": True}] * 2 + [{"ok": False, "failure_code": "approval_denied"}, {"ok": False, "requires_approval": True}])
    assert guard.check(history).extendable
    only_consent = _turn_cap_history([{"ok": False, "failure_code": "approval_denied"}] * 4)
    assert not guard.check(only_consent).extendable  # nothing executed, nothing to judge


@pytest.mark.parametrize("results,distinct,extendable", [
    ([{"ok": True}] * 4, True, True),
    ([{"ok": True}] * 2 + [{"ok": False}] * 2, True, True),
    ([{"ok": True}] + [{"ok": False}] * 3, True, False),
    ([{"ok": True}] * 4, False, False),
    ([None] * 4, True, False),
    ([{"ok": False, "counts_as_failure": False}] * 4, True, False),
    ([{"ok": False, "failure_class": "invalid_request"}] * 4, True, False),
    ([{"ok": False, "side_effect_state": "none"}] * 4, True, False),
    ([{"ok": False, "duplicate_suppressed": True}] * 4, True, False),
    ([{"ok": True, "argument_repair": {"field": "x"}}] * 4, True, True),
])
def test_turn_cap_window_productivity(results, distinct, extendable) -> None:
    from leapflow.engine.tools.tool_guardrails import TurnCapGuard

    guard = TurnCapGuard(max_calls=4, hard_max_calls=8)
    guard.check([])
    violation = guard.check(_turn_cap_history(results, distinct=distinct))
    assert violation.violated and violation.progress_independent
    assert violation.extendable is extendable


@pytest.mark.parametrize("hard_cap,count", [(None, 4), (4, 4), (2, 4), (6, 6), (6, 9)])
def test_turn_cap_hard_cap_reports_the_limit_even_on_batch_overshoot(hard_cap, count) -> None:
    """A batch may overshoot the cap; the halt names the hard limit and, being a
    productive window, remains extendable -- the engine decides past the cap."""
    from leapflow.engine.tools.tool_guardrails import TurnCapGuard

    guard = TurnCapGuard(max_calls=4, hard_max_calls=hard_cap)
    guard.check([])
    violation = guard.check(_turn_cap_history([{"ok": True}] * count))
    assert violation.violated and violation.extendable
    assert violation.strict is (max(4, hard_cap or 4) == 4)  # strict only once the hard cap is the cap in force
    expected_limit = max(4, hard_cap or 4)
    assert violation.reason.endswith(f"({count}/{expected_limit})")


def test_turn_cap_canonical_arguments_and_configurable_ratios() -> None:
    from leapflow.engine.tools.tool_guardrails import TurnCapGuard

    history = _turn_cap_history([{"ok": True}] * 4)
    for index, msg in enumerate(history[::2]):
        msg["tool_calls"][0]["function"]["arguments"] = (
            '{"a": 1, "b": 2}' if index % 2 else '{"b": 2, "a": 1}'
        )
    guard = TurnCapGuard(max_calls=4, hard_max_calls=8, min_window_distinct=0.5)
    guard.check([])
    assert not guard.check(history).extendable  # JSON key order is not progress.
    guard = TurnCapGuard(max_calls=4, hard_max_calls=8, min_window_distinct=0.25)
    guard.check([])
    assert guard.check(history).extendable
    guard = TurnCapGuard(max_calls=4, hard_max_calls=8, min_window_success=0.75)
    guard.check([])
    assert not guard.check(_turn_cap_history([{"ok": True}] * 2 + [{"ok": False}] * 2)).extendable


@pytest.mark.parametrize("within_limits", [True, False])
def test_dispatch_turn_cap_extension_obeys_resources_not_coarse_stall(within_limits) -> None:
    from types import SimpleNamespace
    from leapflow.engine.tools.tool_guardrails import CompositeGuardrail, TurnCapGuard

    cap = TurnCapGuard(max_calls=2, hard_max_calls=6)
    engine = SimpleNamespace(
        _guardrail=CompositeGuardrail(guards=[cap]),
        _active_frame=SimpleNamespace(stalled_rounds=8),
        _settings=SimpleNamespace(guardrail_calls_extension_step=3),
        _within_resource_limits=lambda: within_limits,
        _last_guardrail_halt=None,
    )
    engine._guardrail.check([])
    messages = _turn_cap_history([{"ok": True}] * 2)
    original = list(messages)
    verdict = ToolDispatchEngine(engine)._check_guardrail(messages)
    if within_limits:
        assert verdict is None and cap.cap == 5
        assert messages == original  # No prompt/cache mutation.
        assert engine._last_guardrail_halt is None
    else:
        assert verdict == "halt" and cap.cap == 2
        assert engine._last_guardrail_halt.reason.endswith("(2/2)")


@pytest.mark.parametrize("stalled_rounds,new_actions,extends", [(0, True, True), (1, True, False), (0, False, False)])
def test_dispatch_past_hard_cap_needs_the_engine_progress_marker(stalled_rounds, new_actions, extends) -> None:
    """Past the hard cap a productive window is not enough: the turn must be free of
    any stalled round and still executing new actions since its last marker."""
    from types import SimpleNamespace
    from leapflow.engine.tools.tool_guardrails import CompositeGuardrail, TurnCapGuard

    cap = TurnCapGuard(max_calls=2, hard_max_calls=2)
    executed = {"hw_skill_run:progress:a", "hw_skill_run:progress:b"}
    frame = SimpleNamespace(
        stalled_rounds=stalled_rounds, executed_calls=executed,
        progress_marker=() if new_actions else (0, 0, len(executed)),
    )
    progress = AgentEngine._execution_progressing
    engine = SimpleNamespace(
        _guardrail=CompositeGuardrail(guards=[cap]), _active_frame=frame,
        _settings=SimpleNamespace(guardrail_calls_extension_step=3),
        _within_resource_limits=lambda: True,
        _execution_progressing=lambda f: progress(None, f),
        _last_guardrail_halt=None,
    )
    engine._guardrail.check([])
    verdict = ToolDispatchEngine(engine)._check_guardrail(_turn_cap_history([{"ok": True}] * 2))
    assert (verdict is None) is extends
    assert cap.cap == (5 if extends else 2)


def test_repetition_halt_cannot_be_lifted_by_productive_turn_cap() -> None:
    from leapflow.engine.tools.tool_guardrails import CompositeGuardrail

    guard = CompositeGuardrail(max_calls_per_turn=6, max_calls_per_turn_hard=12)
    guard.check([])
    history = _turn_cap_history([{"ok": True}] * 3)
    history += _turn_cap_history([{"ok": True}] * 3, start=3, distinct=False)
    violation = guard.check(history)
    assert violation.violated and "same result" in violation.reason
    assert not violation.extendable


def test_guardrail_finalize_prompt_and_fallback_are_actionable(monkeypatch) -> None:
    from leapflow.engine.tools.tool_guardrails import GuardrailViolation
    from leapflow.llm.base import LLMChatResponse

    with tempfile.TemporaryDirectory() as td:
        engine, lt, _ = _adaptive_engine(td)
        try:
            reason = "Turn tool-call cap reached (150/150)"
            engine._last_guardrail_halt = GuardrailViolation(True, reason=reason, severity="halt")
            engine._llm = AsyncMock()
            engine._llm.achat.return_value = LLMChatResponse(content="Remaining work needs another turn.")
            monkeypatch.setattr(engine._prompt_assembler, "_prepare_llm_messages", lambda msgs, **kw: msgs)
            messages = [{"role": "user", "content": "Complete the task"}]
            original = list(messages)
            assert asyncio.run(engine._synthesize_forced_answer(messages, stop_reason=reason))
            call = engine._llm.achat.call_args
            prompt = str(call.args[0][-1]["content"])
            assert reason in prompt and "user's language" in prompt
            assert "completed steps" in prompt and "not yet executed" in prompt
            assert "continue" in prompt and "approval gates" in prompt
            assert "tools" not in call.kwargs and messages == original
            fallback = engine._budget_exhausted_response(messages)
            assert reason in fallback and "Reply 'continue'" in fallback
            assert "reasoning step limit" not in fallback
            engine._prompt_assembler._begin_turn_context("continue")
            assert engine._last_guardrail_halt is None
            plain = engine._budget_exhausted_response(messages)
            assert "reasoning step limit" in plain and "not the context window" in plain
            assert "Reply 'continue'" in plain
        finally:
            lt.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("streaming", [True, False])
async def test_turn_cap_extension_through_unified_loop_passes_the_hard_cap(native, streaming) -> None:
    """A turn executing new actions every round is extended past the hard cap rather
    than halted; only a repeating turn stops there (next test)."""
    from dataclasses import replace
    from leapflow.engine.tools.tool_guardrails import CompositeGuardrail
    from leapflow.llm.base import LLMChatResponse, ToolCallInfo

    class CapLLM(StubLLM):
        async def achat(self, messages, **kwargs):
            self._call_count += 1
            if self._call_count <= 4:
                args = {"step": self._call_count}
                if native:
                    return LLMChatResponse(content="", tool_calls=[
                        ToolCallInfo(id=str(self._call_count), name="time_get", arguments=args),
                    ])
                import json
                return LLMChatResponse(content='⟦' + json.dumps({
                    "name": "time_get", "arguments": args,
                }) + '⟧')
            return LLMChatResponse(content="Partially complete. Reply 'continue' for the remaining work.")

        async def achat_stream(self, messages, **kwargs):
            response = await self.achat(messages, **kwargs)
            yield response.content

    with tempfile.TemporaryDirectory() as td:
        engine, lt, _ = _adaptive_engine(td)
        try:
            engine._settings = replace(
                engine._settings, native_tool_calling_enabled=native,
                agent_admission_policy="legacy",  # Isolate the productive-call cap contract.
                guardrail_calls_extension_step=2, llm_context_length=1_000_000,
            )
            engine._guardrail = CompositeGuardrail(max_calls_per_turn=2, max_calls_per_turn_hard=4)
            llm = CapLLM()
            engine._llm = llm
            if streaming:
                events = [event async for event in engine.run_stream("Collect several distinct readings")]
                answer = events[-1].content
                assert events[-1].type == "final"
                assert len([event for event in events if event.type == "tool_complete"]) == 4
            else:
                answer = await engine._unified_tool_loop("Collect several distinct readings")
            assert llm.call_count == 5  # Four real calls, then the model's own finalization.
            assert engine._last_guardrail_halt is None  # productive window passed the hard cap
            assert "continue" in answer and "(4/4)" not in answer
        finally:
            lt.close()


@pytest.mark.parametrize("streaming", [True, False])
async def test_turn_cap_past_hard_cap_still_halts_a_repeating_turn(streaming) -> None:
    """Past the hard cap the engine's progress marker decides: a turn repeating
    the same action is not producing new work and halts at the cap."""
    from dataclasses import replace
    from leapflow.engine.tools.tool_guardrails import CompositeGuardrail, TurnCapGuard
    from leapflow.llm.base import LLMChatResponse, ToolCallInfo

    class RepeatLLM(StubLLM):
        async def achat(self, messages, **kwargs):
            self._call_count += 1
            if self._call_count <= 6:
                return LLMChatResponse(content="", tool_calls=[
                    ToolCallInfo(id=str(self._call_count), name="time_get", arguments={"step": 1}),
                ])
            return LLMChatResponse(content="Partially complete. Reply 'continue' for the remaining work.")

        async def achat_stream(self, messages, **kwargs):
            response = await self.achat(messages, **kwargs)
            yield response.content

    with tempfile.TemporaryDirectory() as td:
        engine, lt, _ = _adaptive_engine(td)
        try:
            engine._settings = replace(
                engine._settings, native_tool_calling_enabled=True,
                agent_admission_policy="legacy", guardrail_calls_extension_step=2, llm_context_length=1_000_000,
            )
            engine._guardrail = CompositeGuardrail(guards=[TurnCapGuard(max_calls=2, hard_max_calls=4)])
            llm = RepeatLLM()
            engine._llm = llm
            if streaming:
                answer = [event async for event in engine.run_stream("Poll the clock")][-1].content
            else:
                answer = await engine._unified_tool_loop("Poll the clock")
            assert llm.call_count == 5  # four polls, then the halted turn's tool-free synthesis
            assert engine._last_guardrail_halt.reason.endswith("(4/4)")
            assert "(4/4)" in answer
        finally:
            lt.close()


def test_synthesize_forced_answer_returns_model_answer() -> None:
    """When the loop stops without a written answer, a single tool-free round lets
    the model answer from the gathered context instead of emitting the canned
    'reasoning step limit' notice; a synthesis failure degrades to ''."""
    answer = "Only the host machine is registered; no external USB devices are connected."
    with tempfile.TemporaryDirectory() as td:
        engine, lt, _ = _adaptive_engine(td)
        try:
            engine._llm = StubLLM([answer])
            msgs = [
                {"role": "user", "content": "any usb devices connected?"},
                {"role": "tool", "tool_call_id": 0, "content": '{"ok": true, "count": 1}'},
            ]
            got = asyncio.run(engine._synthesize_forced_answer(msgs))
            assert got == answer

            class _BoomLLM:
                async def achat(self, *a, **k):
                    raise RuntimeError("provider down")

            engine._llm = _BoomLLM()
            assert asyncio.run(engine._synthesize_forced_answer(msgs)) == ""
        finally:
            lt.close()


def _with_coordinator(engine):
    from leapflow.engine.recovery.recovery_budget import RecoveryBudget
    from leapflow.engine.recovery.recovery_coordinator import RecoveryCoordinator
    from leapflow.engine.recovery.strategies import default_strategies
    engine._recovery_coordinator = RecoveryCoordinator(
        strategies=default_strategies(), budget=RecoveryBudget(total_recovery_actions=12),
    )
    return engine._recovery_coordinator


def test_recoverable_tool_failures_feed_back_never_break() -> None:
    """TF: many consecutive recoverable tool failures are fed back for autonomous
    diagnosis (no halt) — no blanket count-based break."""
    with tempfile.TemporaryDirectory() as td:
        engine, lt, _ = _adaptive_engine(td)
        try:
            _with_coordinator(engine)
            failed = [("shell_run", {"ok": False, "error": "boom", "retryable": True})] * 10
            assert engine._tool_dispatch._evaluate_tool_failures(failed, turn_id=1) is None   # never halts
        finally:
            lt.close()


def test_recoverable_tool_failures_do_not_spend_recovery_budget() -> None:
    """TF: tool failures are agent-level observations, not infrastructure recovery,
    so feeding them back must not deplete the shared system recovery budget."""
    with tempfile.TemporaryDirectory() as td:
        engine, lt, _ = _adaptive_engine(td)
        try:
            coord = _with_coordinator(engine)
            before = coord.budget.remaining()
            engine._tool_dispatch._evaluate_tool_failures(
                [("shell_run", {"ok": False, "error": "x", "retryable": True})] * 8, turn_id=1,
            )
            assert coord.budget.remaining() == before   # zero-cost feedback
        finally:
            lt.close()


def test_non_recoverable_tool_failure_halts_via_coordinator() -> None:
    """TF: only a genuinely non-recoverable failure (e.g. permission denied) halts
    the turn — routed through the single recovery decision point."""
    with tempfile.TemporaryDirectory() as td:
        engine, lt, _ = _adaptive_engine(td)
        try:
            _with_coordinator(engine)
            perm = [("gateway_send", {
                "ok": False,
                "failure_class": "authorization",
                "error": "permission denied",
                "execution_policy": "external_side_effect",
            })]
            reason = engine._tool_dispatch._evaluate_tool_failures(perm, turn_id=1)
            assert reason is not None and reason != ""
        finally:
            lt.close()


def test_turn_recovery_rearm_after_progress_content_only() -> None:
    """P1-A: progress re-arms content-level one-shots (so a long task can recover
    again) but keeps storm-prone infrastructure one-shots strict for the turn."""
    from leapflow.engine.recovery.turn_recovery import TurnRecoveryState

    rec = TurnRecoveryState()
    assert rec.try_length_continuation() is True    # content one-shot fires
    assert rec.try_length_continuation() is False   # exhausted within the streak
    assert rec.try_provider_failover() is True      # infra one-shot fires

    assert rec.rearm_after_progress() is True        # progress re-arms content guards
    assert rec.try_length_continuation() is True     # available again
    assert rec.try_compress() is True                # content guard re-armed too
    assert rec.try_provider_failover() is False      # infra stays strict

    # No-op (returns False) when no content guard had been used.
    assert TurnRecoveryState().rearm_after_progress() is False


def test_should_stop_after_tool_result_is_policy_driven() -> None:
    """P1-B: the side-effect batch-stop gate is driven by the declared
    execution_policy, not a hardcoded tool-name list."""
    from leapflow.engine._message_helpers import _should_stop_after_tool_result

    # Any mutating/side-effect policy failure stops the batch…
    assert _should_stop_after_tool_result("any_tool", {"ok": False, "execution_policy": "external_side_effect"}) is True
    assert _should_stop_after_tool_result("any_tool", {"ok": False, "execution_policy": "mutating_once"}) is True
    # …while a read-only failure does not — even for a tool that used to be in the
    # hardcoded side-effect name list (proves it is now policy-driven).
    assert _should_stop_after_tool_result("shell_run", {"ok": False, "execution_policy": "read_only"}) is False
    # A non-failure never stops the batch.
    assert _should_stop_after_tool_result("gateway_send", {"ok": True}) is False


@pytest.mark.asyncio
async def test_tool_execution_ledger_skips_duplicate_external_tool() -> None:
    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        from leapflow.platform.mock import MockBridge

        rpc = MockBridge()
        llm = StubLLM([])
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        calls: list[dict[str, object]] = []

        async def shell_handler(args):
            calls.append(dict(args))
            return {"ok": True, "stdout": "pushed"}

        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("complex")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)
            engine._current_session_id = "session-1"
            engine._session_turn_count = 1
            engine._prompt_assembler._begin_turn_context("push once")
            call = {"name": "shell_run", "arguments": {"command": "git push"}}

            first = await engine._tool_dispatch._execute_tool_with_ledger(call, {"shell_run": shell_handler}, tool_call_id="a")
            second = await engine._tool_dispatch._execute_tool_with_ledger(call, {"shell_run": shell_handler}, tool_call_id="b")

            assert len(calls) == 1
            assert first["ok"] is True
            assert first["execution_policy"] == "external_side_effect"
            assert second["already_executed"] is True
            assert second["original_result"]["stdout"] == "pushed"
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_tool_execution_ledger_waits_for_inflight_duplicate_external_tool() -> None:
    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        from leapflow.platform.mock import MockBridge

        rpc = MockBridge()
        llm = StubLLM([])
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        started = asyncio.Event()
        release = asyncio.Event()
        calls: list[dict[str, object]] = []

        async def shell_handler(args):
            calls.append(dict(args))
            started.set()
            await release.wait()
            return {"ok": True, "stdout": "pushed"}

        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("complex")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)
            engine._current_session_id = "session-1"
            engine._session_turn_count = 1
            engine._prompt_assembler._begin_turn_context("push once")
            call = {"name": "shell_run", "arguments": {"command": "git push"}}

            first_task = asyncio.create_task(
                engine._tool_dispatch._execute_tool_with_ledger(call, {"shell_run": shell_handler}, tool_call_id="a")
            )
            await started.wait()
            second_task = asyncio.create_task(
                engine._tool_dispatch._execute_tool_with_ledger(call, {"shell_run": shell_handler}, tool_call_id="b")
            )
            await asyncio.sleep(0)

            assert len(calls) == 1
            assert not second_task.done()

            release.set()
            first, second = await asyncio.gather(first_task, second_task)

            assert first["ok"] is True
            assert second["already_executed"] is True
            assert second["ok"] is True
            assert second["original_result"]["stdout"] == "pushed"
            assert len(calls) == 1
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_tool_execution_ledger_allows_repeated_read_only_tool() -> None:
    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        from leapflow.platform.mock import MockBridge

        rpc = MockBridge()
        llm = StubLLM([])
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        calls: list[dict[str, object]] = []

        async def file_list_handler(args):
            calls.append(dict(args))
            return {"ok": True, "entries": []}

        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("complex")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)
            engine._current_session_id = "session-1"
            engine._session_turn_count = 1
            engine._prompt_assembler._begin_turn_context("list twice")
            call = {"name": "file_list", "arguments": {"path": "."}}

            first = await engine._tool_dispatch._execute_tool_with_ledger(call, {"file_list": file_list_handler}, tool_call_id="a")
            second = await engine._tool_dispatch._execute_tool_with_ledger(call, {"file_list": file_list_handler}, tool_call_id="b")

            assert len(calls) == 2
            assert first["execution_policy"] == "read_only"
            assert second["execution_policy"] == "read_only"
            assert "already_executed" not in second
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_side_effect_failure_stops_remaining_native_tool_batch() -> None:
    from leapflow.engine.tools.execution_trace import ExecutionTrace
    from leapflow.llm.base import ToolCallInfo
    from leapflow.platform.mock import MockBridge

    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        rpc = MockBridge()
        llm = StubLLM([])
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        calls: list[str] = []

        async def execute_tool(tool_call, _handlers):
            calls.append(str(tool_call.get("arguments", {}).get("command")))
            return {"ok": False, "returncode": 1, "stderr": "cd: no such file or directory"}

        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("complex")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)
            engine._tool_dispatch._execute_general_tool = AsyncMock(side_effect=execute_tool)  # type: ignore[method-assign]
            engine._current_session_id = "session-1"
            engine._session_turn_count = 1
            engine._prompt_assembler._begin_turn_context("run git commands")
            messages: list[dict[str, object]] = []

            results = await engine._tool_dispatch._execute_tools_concurrent(
                [
                    ToolCallInfo(id="tc1", name="shell_run", arguments={"command": "cd missing"}),
                    ToolCallInfo(id="tc2", name="shell_run", arguments={"command": "git status"}),
                ],
                {"shell_run": execute_tool},
                trace=ExecutionTrace(),
                messages=messages,
            )

            assert calls == ["cd missing"]
            assert len(results) == 2
            assert results[0]["result"]["ok"] is False
            assert results[1]["result"]["execution_skipped"] is True
            assert results[1]["result"]["counts_as_failure"] is False
            assert ToolDispatchEngine._count_consecutive_tool_failures(messages) == 1
            # Every emitted tool_call must get a matching tool-result message,
            # even the one skipped by the batch stop: otherwise the next request
            # carries an assistant tool_calls message with fewer responses than
            # calls and the provider rejects it with HTTP 400 ("insufficient tool
            # messages following tool_calls message").
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            assert {m["tool_call_id"] for m in tool_msgs} == {"tc1", "tc2"}
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_app_connector_context_is_injected_without_extra_llm_call() -> None:
    class CaptureLLM(StubLLM):
        def __init__(self) -> None:
            super().__init__(["Use platform_connect for supported app onboarding."])
            self.seen_messages: list[list[dict[str, object]]] = []

        async def achat(self, messages, *, stream=True, enable_thinking=False, **kwargs):
            self.seen_messages.append(list(messages))
            return await super().achat(messages, stream=stream, enable_thinking=enable_thinking, **kwargs)

    with tempfile.TemporaryDirectory() as td:
        settings = replace(make_settings(td), agent_admission_policy="legacy")
        from leapflow.gateway.server import GatewayServer
        from leapflow.platform.mock import MockBridge
        from leapflow.tools.gateway_tool import set_gateway_approval_gate, set_gateway_server

        rpc = MockBridge()
        llm = CaptureLLM()
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        server = GatewayServer(settings.profile_dir)
        server.discover_manifests()
        set_gateway_server(server)
        set_gateway_approval_gate(None)
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("complex")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)

            out = await engine.run("接入飞书")

            system_prompt = str(llm.seen_messages[0][0].get("content", ""))
            assert out == "Use platform_connect for supported app onboarding."
            assert "App Connector Capability Index" in system_prompt
            assert "`feishu`" in system_prompt
            assert "`telegram`" in system_prompt
            assert "platform_connect" in system_prompt
            assert llm.call_count == 1
        finally:
            await server.stop()
            set_gateway_approval_gate(None)
            set_gateway_server(None)
            lt.close()


@pytest.mark.asyncio
async def test_app_connector_llm_tool_call_uses_same_unified_loop() -> None:
    tool_reply = '<tool_call>{"name": "platform_connect", "arguments": {"action": "guide", "platform": "telegram"}}</tool_call>'
    with tempfile.TemporaryDirectory() as td:
        settings = replace(make_settings(td), agent_admission_policy="legacy")
        from leapflow.gateway.server import GatewayServer
        from leapflow.platform.mock import MockBridge
        from leapflow.tools.gateway_tool import set_gateway_approval_gate, set_gateway_server

        rpc = MockBridge()
        llm = StubLLM([tool_reply, "Telegram guide ready"])
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        server = GatewayServer(settings.profile_dir)
        server.discover_manifests()
        set_gateway_server(server)
        set_gateway_approval_gate(None)
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("complex")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)

            engine._last_turn_tool_categories = frozenset({"gateway"})  # Explicit legacy continuity.
            events = [event async for event in engine.run_stream("配置 Telegram")]

            tool_events = [event for event in events if event.type in {"tool_start", "tool_complete"}]
            assert [event.content for event in tool_events] == ["platform_connect", "platform_connect"]
            assert tool_events[1].metadata["ok"] is True
            assert events[-1].type == "final"
            assert "Telegram guide ready" in events[-1].content
            assert llm.call_count == 2
        finally:
            await server.stop()
            set_gateway_approval_gate(None)
            set_gateway_server(None)
            lt.close()


@pytest.mark.asyncio
async def test_app_connector_empty_final_uses_onboarding_recovery_state() -> None:
    tool_reply = (
        '<tool_call>{"name": "platform_connect", "arguments": '
        '{"action": "guide", "platform": "feishu", '
        '"options": {"binary": "definitely-missing-cli-for-onboarding-test"}}}</tool_call>'
    )
    with tempfile.TemporaryDirectory() as td:
        settings = replace(make_settings(td), agent_admission_policy="legacy")
        from leapflow.gateway.server import GatewayServer
        from leapflow.platform.mock import MockBridge
        from leapflow.tools.gateway_tool import set_gateway_approval_gate, set_gateway_server

        rpc = MockBridge()
        llm = StubLLM([tool_reply, "", ""])
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        server = GatewayServer(settings.profile_dir)
        server.discover_manifests()
        set_gateway_server(server)
        set_gateway_approval_gate(None)
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("complex")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)

            engine._last_turn_tool_categories = frozenset({"gateway"})  # Explicit legacy continuity.
            final = await engine.run("继续接入")
        finally:
            await server.stop()
            set_gateway_approval_gate(None)
            set_gateway_server(None)
            lt.close()

    assert llm.call_count == 3  # tool_call + empty + empty-retry
    assert "App onboarding is paused" in final
    assert "cli_missing" in final
    assert "definitely-missing-cli-for-onboarding-test" in final


@pytest.mark.asyncio
async def test_engine_remembers_context() -> None:
    """Engine run stores user query and assistant reply in working memory."""
    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        from leapflow.platform.mock import MockBridge

        rpc = MockBridge()
        # Unified loop: plain text response is returned as final answer
        llm = StubLLM(
            [
                "Hello from the assistant.",
            ]
        )
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("complex")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)
            query = "What can you do?"
            out = await engine.run(query)
            assert "Hello from the assistant." in out

            messages = wm.as_chat_messages()
            roles = [m["role"] for m in messages]
            contents = [str(m["content"]) for m in messages]
            assert "user" in roles
            assert "assistant" in roles
            assert query in contents
            assert any("Hello from the assistant." in c for c in contents)
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_streaming_engine_estimates_context_tokens_without_provider_usage() -> None:
    """Streaming providers often omit usage; status still needs prompt utilization."""
    from leapflow.llm.base import LLMChatResponse, LLMProvider
    from leapflow.platform.mock import MockBridge

    class StreamingOnlyLLM(LLMProvider):
        async def achat(self, messages, *, stream=True, enable_thinking=False, on_chunk=None, **kwargs):
            return LLMChatResponse(content="fallback")

        async def achat_stream(self, messages, *, enable_thinking=False, **kwargs):
            yield "streamed answer"

    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        settings = settings.__class__(
            **{
                **settings.__dict__,
                "stream_output": True,
                "native_tool_calling_enabled": False,
            }
        )
        rpc = MockBridge()
        llm = StreamingOnlyLLM()
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("complex")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)

            events = [event async for event in engine.run_stream("Summarize a long conversation")]

            assert any(event.type == "final" for event in events)
            assert engine.context_token_count > 0
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_immediate_memory_integration() -> None:
    """EpisodicMemoryProvider fragments surface in memory_recent responses."""
    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        from leapflow.platform.mock import MockBridge

        rpc = MockBridge()
        llm = StubLLM(["You recently modified /tmp/README.md"])
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        imm.ingest("event.fs_change", "File modified: /tmp/README.md", path="/tmp/README.md")
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("memory_recent")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)
            out = await engine.run("What did I change just now?")
            assert "README" in out
        finally:
            lt.close()


# ═══════════════════════════════════════════════════════════════════
# Idempotency guard and failure recovery tests
# ═══════════════════════════════════════════════════════════════════


def test_platform_action_idempotency_key_deduplicates_identical_calls() -> None:
    """Unified idempotency keys replace the old platform_action fingerprint."""
    from leapflow.engine.tools.tool_execution import build_idempotency_key

    args = {"platform": "feishu", "action": "im.send_message", "payload": {"chat_id": "oc_1", "text": "hi"}}
    key1 = build_idempotency_key(
        session_id="session-1",
        turn_id="turn-1",
        tool_name="platform_action",
        arguments=args,
        policy="external_side_effect",
    )
    key2 = build_idempotency_key(
        session_id="session-1",
        turn_id="turn-2",
        tool_name="platform_action",
        arguments=args,
        policy="external_side_effect",
    )
    different_payload = build_idempotency_key(
        session_id="session-1",
        turn_id="turn-1",
        tool_name="platform_action",
        arguments={"platform": "feishu", "action": "im.send_message", "payload": {"chat_id": "oc_2", "text": "hi"}},
        policy="external_side_effect",
    )
    other_tool = build_idempotency_key(
        session_id="session-1",
        turn_id="turn-1",
        tool_name="file_list",
        arguments={"path": "."},
        policy="read_only",
    )

    assert key1 == key2, "External side effects deduplicate across turns in the same session"
    assert key1 != different_payload, "Different payload must produce a different idempotency key"
    assert key1 != other_tool, "Tool name and policy participate in the key"


def test_last_tool_failures_recovery_message_from_unknown_action() -> None:
    """_last_tool_failures_recovery_message extracts context from unknown_platform_action results."""
    import json
    from leapflow.engine._message_helpers import _last_tool_failures_recovery_message

    failure_payload = {
        "ok": False,
        "failure_code": "unknown_platform_action",
        "error": "Unknown platform action: feishu.im.chat.list",
        "platform": "feishu",
        "requested_action": "im.chat.list",
        "available_action_names": ["im.send_message", "im.list_chats", "im.search_chats"],
        "recovery_hint": "Use exactly one registered action name from available_action_names.",
        "retryable": True,
    }
    messages = [
        {"role": "tool", "content": json.dumps(failure_payload)},
    ]
    result = _last_tool_failures_recovery_message(messages)

    assert result, "Should produce non-empty recovery message"
    assert "feishu.im.chat.list" in result or "im.chat.list" in result
    assert "im.list_chats" in result
    assert "im.send_message" in result


def test_last_tool_failures_recovery_message_missing_fields() -> None:
    """_last_tool_failures_recovery_message handles Missing required fields errors."""
    import json
    from leapflow.engine._message_helpers import _last_tool_failures_recovery_message

    failure_payload = {
        "ok": False,
        "error": "Missing required fields: text",
    }
    messages = [{"role": "tool", "content": json.dumps(failure_payload)}]
    result = _last_tool_failures_recovery_message(messages)

    assert result
    assert "text" in result


def test_generic_tool_failure_can_be_deferred_to_forced_synthesis() -> None:
    """Raw generic tool output must not preempt the tool-free synthesis round."""
    import json
    from leapflow.engine._message_helpers import _last_tool_failures_recovery_message

    failure_payload = {
        "ok": False,
        "failure_code": "shell_nonzero_exit",
        "error": "raw diagnostic output",
        "recovery_hint": "change the command",
    }
    messages = [{"role": "tool", "content": json.dumps(failure_payload)}]

    assert _last_tool_failures_recovery_message(messages, include_generic=False) == ""
    assert "raw diagnostic output" in _last_tool_failures_recovery_message(messages)


def test_structured_tool_failure_precedes_forced_synthesis() -> None:
    """Deterministic recovery guidance remains available in structured-only mode."""
    import json
    from leapflow.engine._message_helpers import _last_tool_failures_recovery_message

    failure_payload = {
        "ok": False,
        "failure_code": "missing_required_fields",
        "error": "Missing required fields: text",
    }
    messages = [{"role": "tool", "content": json.dumps(failure_payload)}]

    result = _last_tool_failures_recovery_message(messages, include_generic=False)
    assert "text" in result
    assert "Please provide" in result


def test_duplicate_suppression_is_not_counted_as_consecutive_tool_failure() -> None:
    """Suppressed duplicate side effects are control signals, not failed executions."""
    import json
    from leapflow.engine._message_helpers import _last_tool_failures_recovery_message

    root_failure = {
        "ok": False,
        "error": "git push rejected",
        "stderr": "non-fast-forward",
        "execution_policy": "external_side_effect",
    }
    duplicate_suppressed = {
        "ok": False,
        "already_executed": True,
        "duplicate_suppressed": True,
        "counts_as_failure": False,
        "error": "An identical side-effect attempt is already recorded. Review the original result before retrying.",
    }
    messages = [
        {"role": "tool", "content": json.dumps(root_failure)},
        {"role": "tool", "content": json.dumps(duplicate_suppressed)},
    ]

    assert ToolDispatchEngine._count_consecutive_tool_failures(messages) == 1
    recovery = _last_tool_failures_recovery_message(messages)
    assert "git push rejected" in recovery
    assert "consecutive tool failures" not in recovery
    assert "duplicate execution was not replayed" not in recovery


def test_successful_tool_result_yields_no_recovery_message() -> None:
    """A turn whose latest tool call succeeded has no failure to report."""
    import json
    from leapflow.engine._message_helpers import _last_tool_failures_recovery_message

    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "sure"},
        {"role": "tool", "content": json.dumps({"ok": True, "data": {}})},
    ]
    assert _last_tool_failures_recovery_message(messages) == ""


def _native_call(name: str) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": name, "type": "function", "function": {"name": name, "arguments": "{}"}}],
    }


def test_repaired_failure_is_not_reported_after_a_later_success() -> None:
    """A failure the model already repaired must not become the turn's final word.

    Regression: a turn ended on the tool-call cap right after a successful
    ``hw_skill_run``; the fallback reported an earlier, self-repaired
    missing-argument error as "3 consecutive tool failures" and hid the success.
    """
    import json
    from leapflow.engine._message_helpers import _last_tool_failures_recovery_message

    missing = {
        "ok": False,
        "failure_code": "missing_required_fields",
        "error": "Invalid arguments for hw_skill_run: missing required parameter(s): skill, workcell",
        "missing": ["skill", "workcell"],
    }
    guard_failed = {"ok": False, "error": "grasp guard failed: jaws closed on nothing"}
    messages = [
        {"role": "user", "content": "pick up the cup"},
        _native_call("hw_skill_run"),
        {"role": "tool", "content": json.dumps(guard_failed)},
        _native_call("hw_skill_run"),
        {"role": "tool", "content": json.dumps(missing)},
        _native_call("hw_skill_run"),
        {"role": "tool", "content": json.dumps({"ok": True, "skill": "lift"})},
        {"role": "user", "content": "SYSTEM GUARDRAIL: Turn tool-call cap reached (50/50)."},
    ]

    assert _last_tool_failures_recovery_message(messages, include_generic=False) == ""
    assert _last_tool_failures_recovery_message(messages) == ""


def test_argument_repair_prompt_does_not_count_as_a_consecutive_failure() -> None:
    """``counts_as_failure: False`` results neither extend nor end a failure run."""
    import json
    from leapflow.engine._message_helpers import _extract_recent_tool_failures

    real = {"ok": False, "error": "grasp guard failed"}
    repair = {"ok": False, "failure_code": "missing_required_fields", "counts_as_failure": False, "error": "x"}
    messages = [
        _native_call("hw_skill_run"),
        {"role": "tool", "content": json.dumps(real)},
        _native_call("hw_skill_run"),
        {"role": "tool", "content": json.dumps(repair)},
    ]

    assert _extract_recent_tool_failures(messages) == [real]


def test_previous_turn_failures_are_not_part_of_the_run() -> None:
    """The previous turn's final answer bounds the run of failures."""
    import json
    from leapflow.engine._message_helpers import _extract_recent_tool_failures

    old = {"ok": False, "error": "old failure"}
    new = {"ok": False, "error": "new failure"}
    messages = [
        _native_call("shell_run"),
        {"role": "tool", "content": json.dumps(old)},
        {"role": "assistant", "content": "That command failed."},
        {"role": "user", "content": "try again"},
        _native_call("shell_run"),
        {"role": "tool", "content": json.dumps(new)},
    ]

    assert _extract_recent_tool_failures(messages) == [new]


def test_text_mode_failures_still_form_a_consecutive_run() -> None:
    """Text-mode tool calls are assistant text followed by a result note."""
    import json
    from leapflow.engine._message_helpers import _extract_recent_tool_failures

    first = {"ok": False, "error": "first"}
    second = {"ok": False, "error": "second"}
    messages = [
        {"role": "assistant", "content": '<tool_call>{"name": "shell_run"}</tool_call>'},
        {"role": "user", "content": f"Tool result (shell_run):\n{json.dumps(first)}"},
        {"role": "assistant", "content": '<tool_call>{"name": "shell_run"}</tool_call>'},
        {"role": "user", "content": f"Tool result (shell_run):\n{json.dumps(second)}"},
    ]

    assert _extract_recent_tool_failures(messages) == [second, first]


@pytest.mark.asyncio
async def test_permission_failure_hard_stops_text_tool_loop() -> None:
    """Authorization failures are terminal business blockers, not retry prompts."""
    tool_reply = '<tool_call>{"name": "platform_action", "arguments": {"platform": "feishu", "action": "im.list_chats", "payload": {}}}</tool_call>'
    failure_payload = {
        "ok": False,
        "platform": "feishu",
        "action": "im.list_chats",
        "capability": "im.chat.read",
        "failure_class": "authorization",
        "failure_code": "access_denied",
        "missing_scopes": ["im:chat:read"],
        "scope_relation": "all_required",
        "scope_source": "authoritative",
        "recoverability": "admin_required",
        "retryable": False,
        "blocks_approval": True,
    }

    with tempfile.TemporaryDirectory() as td:
        settings = replace(make_settings(td), agent_admission_policy="legacy")
        from leapflow.platform.mock import MockBridge

        rpc = MockBridge()
        llm = StubLLM([tool_reply, "SHOULD NOT BE CALLED"])
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("complex")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)
            engine._tool_dispatch._execute_general_tool = AsyncMock(return_value=failure_payload)  # type: ignore[method-assign]

            engine._last_turn_tool_categories = frozenset({"gateway"})  # Isolate terminal authorization handling.
            out = await engine.run("列出飞书群聊")

            assert llm.call_count == 1
            engine._tool_dispatch._execute_general_tool.assert_awaited_once()  # type: ignore[attr-defined]
            assert "Authorization failed" in out
            assert "im:chat:read" in out
            assert "Do NOT retry" in out
            assert "SHOULD NOT BE CALLED" not in out
            assert engine._last_turn_outcome.final_answer == out
            assert engine._last_turn_outcome.status == "refused"
        finally:
            lt.close()


@pytest.mark.asyncio
async def test_permission_failure_hard_stops_native_tool_loop() -> None:
    """Native tool-calling must also stop immediately on authorization blockers."""
    from leapflow.llm.base import LLMChatResponse, LLMProvider, ToolCallInfo
    from leapflow.platform.mock import MockBridge

    failure_payload = {
        "ok": False,
        "platform": "feishu",
        "action": "im.list_chats",
        "capability": "im.chat.read",
        "failure_class": "authorization",
        "failure_code": "access_denied",
        "missing_scopes": ["im:chat:read"],
        "scope_relation": "all_required",
        "scope_source": "authoritative",
        "recoverability": "admin_required",
        "retryable": False,
        "blocks_approval": True,
    }

    class PermissionLLM(LLMProvider):
        def __init__(self) -> None:
            self.call_count = 0

        async def achat(self, messages, *, stream=True, enable_thinking=False, on_chunk=None, **kwargs):
            self.call_count += 1
            if self.call_count == 1:
                return LLMChatResponse(
                    content="",
                    tool_calls=[
                        ToolCallInfo(
                            id="tc1",
                            name="platform_action",
                            arguments={"platform": "feishu", "action": "im.list_chats", "payload": {}},
                        ),
                        ToolCallInfo(
                            id="tc2",
                            name="platform_action",
                            arguments={
                                "platform": "feishu",
                                "action": "im.send_message",
                                "payload": {"chat_id": "chat-1", "text": "should-not-send"},
                            },
                        ),
                    ],
                )
            return LLMChatResponse(content="SHOULD NOT BE CALLED")

        async def achat_stream(self, messages, *, enable_thinking=False, **kwargs):
            if False:
                yield ""

    with tempfile.TemporaryDirectory() as td:
        settings = make_settings(td)
        settings = replace(settings, native_tool_calling_enabled=True, agent_admission_policy="legacy")
        rpc = MockBridge()
        llm = PermissionLLM()
        wm = WorkingMemoryProvider(max_tokens=1024)
        lt = SemanticMemoryProvider(source=settings.duckdb_path)
        imm = EpisodicMemoryProvider()
        try:
            reg = build_default_registry(rpc, llm, wm, lt)
            classifier = _FixedClassifier("complex")
            engine = AgentEngine(settings, rpc, llm, wm, lt, imm, reg, classifier)
            engine._tool_dispatch._execute_general_tool = AsyncMock(return_value=failure_payload)  # type: ignore[method-assign]

            engine._last_turn_tool_categories = frozenset({"gateway"})  # Isolate terminal authorization handling.
            out = await engine.run("列出飞书群聊")

            assert llm.call_count == 1
            engine._tool_dispatch._execute_general_tool.assert_awaited_once()  # type: ignore[attr-defined]
            assert "Authorization failed" in out
            assert "im:chat:read" in out
            assert "SHOULD NOT BE CALLED" not in out
            assert engine._last_turn_outcome.final_answer == out
            assert engine._last_turn_outcome.status == "refused"
        finally:
            lt.close()


def test_permission_recovery_text_quotes_only_listed_scopes() -> None:
    """The deterministic renderer must never invent or expand scope names."""
    from leapflow.engine._message_helpers import _build_permission_recovery_text

    text = _build_permission_recovery_text({
        "platform": "feishu",
        "capability": "im.chat.read",
        "failure_class": "authorization",
        "failure_code": "missing_scope",
        "missing_scopes": ["im:chat:read"],
        "scope_relation": "all_required",
        "recoverability": "admin_required",
        "console_url": "https://open.feishu.cn/app/cli_xxx/auth",
    })

    assert "im:chat:read" in text
    assert "one of" not in text.lower()
    assert "https://open.feishu.cn/app/cli_xxx/auth" in text
    assert "Do NOT retry" in text


def test_permission_recovery_text_uses_one_of_only_when_declared() -> None:
    """"one of" phrasing only appears when scope_relation explicitly says so."""
    from leapflow.engine._message_helpers import _build_permission_recovery_text

    text = _build_permission_recovery_text({
        "platform": "feishu",
        "capability": "im.message.send",
        "failure_class": "authorization",
        "failure_code": "missing_scope",
        "required_scopes": ["im:message.send_as_user", "im:message:send_as_bot"],
        "scope_relation": "one_of",
        "recoverability": "admin_required",
    })

    assert "ANY ONE" in text
    assert "im:message.send_as_user" in text
    assert "im:message:send_as_bot" in text


def test_permission_override_message_replaces_free_text_after_unresolved_failure() -> None:
    """An unresolved permission failure as the turn's last tool signal must
    override any free-text LLM answer, preventing scope hallucination."""
    import json
    from leapflow.engine._message_helpers import _permission_override_message

    failure_payload = {
        "ok": False,
        "platform": "feishu",
        "capability": "im.chat.read",
        "failure_class": "authorization",
        "failure_code": "missing_scope",
        "missing_scopes": ["im:chat:read"],
        "scope_relation": "all_required",
        "console_url": "https://open.feishu.cn/app/cli_xxx/auth",
    }
    messages = [
        {"role": "user", "content": "list my groups"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "platform_action", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": json.dumps(failure_payload)},
    ]

    override = _permission_override_message(messages)

    assert override
    assert "im:chat:read" in override
    assert "im:chat.group_info" not in override


def test_permission_override_message_empty_after_successful_followup() -> None:
    """No override once a later tool call in the same turn succeeded."""
    import json
    from leapflow.engine._message_helpers import _permission_override_message

    messages = [
        {"role": "user", "content": "list my groups"},
        {"role": "tool", "content": json.dumps({"ok": False, "failure_class": "authorization", "failure_code": "missing_scope"})},
        {"role": "tool", "content": json.dumps({"ok": True, "data": {}})},
    ]

    assert _permission_override_message(messages) == ""


# ── Owned outcomes and demand-driven provider acceptance ────────────────────


class _OwnedCaptureLLM(StubLLM):
    def __init__(self, replies):
        super().__init__(replies)
        self.calls = []
        self.schemas = []

    async def achat(self, messages, **kwargs):
        from copy import deepcopy
        from leapflow.llm.base import LLMChatResponse

        self.calls.append(deepcopy(messages))
        self.schemas.append(deepcopy(kwargs.get("tools", [])))
        reply = self._replies[min(self._call_count, len(self._replies) - 1)]
        self._call_count += 1
        return reply if isinstance(reply, LLMChatResponse) else LLMChatResponse(content=reply)


def _owned_engine(tmp_path, llm, **services):
    from leapflow.platform.mock import MockBridge

    settings = replace(make_settings(str(tmp_path)), workspace_root=tmp_path,
                       native_tool_calling_enabled=True, memory_integration_enabled=True)
    rpc = MockBridge()
    wm = WorkingMemoryProvider(max_tokens=16000)
    semantic = SemanticMemoryProvider(source=settings.duckdb_path)
    registry = build_default_registry(rpc, llm, wm, semantic)
    return AgentEngine(settings, rpc, llm, wm, semantic, EpisodicMemoryProvider(),
                       registry, _FixedClassifier("complex"), **services), semantic


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_owned_history_contains_complete_pairs_without_duplicate_current_input(tmp_path, streaming):
    llm = _OwnedCaptureLLM(["answer one", "answer two", "answer three", "answer four"])
    engine, semantic = _owned_engine(tmp_path, llm)
    requests = ["same request", "same request", "third request", "fourth request"]
    try:
        outcomes = []
        for request in requests:
            if streaming:
                events = [event async for event in engine.run_stream(request)]
                final = next(event.content for event in events if event.type == "final")
            else:
                final = await engine.run(request)
            outcome = engine._last_turn_outcome
            outcomes.append(outcome)
            assert outcome.request == request and outcome.final_answer == final
            assert outcome.status == "completed"
        assert len({outcome.turn_id for outcome in outcomes}) == 4
        for index, call in enumerate(llm.calls):
            users = [message["content"] for message in call if message["role"] == "user"]
            assert users == requests[max(0, index - 2):index + 1]
            for previous in range(max(0, index - 2), index):
                assert sum(message.get("content") == outcomes[previous].final_answer
                           for message in call) == 1
        assert "answer one" not in str(llm.calls[-1])
        assert len(engine._wm.completed_dialogue()) == 8
        assert all("file_read" not in {tool["function"]["name"] for tool in tools}
                   for tools in llm.schemas)
    finally:
        await engine.drain_background()
        semantic.close()


@pytest.mark.asyncio
async def test_delayed_memory_sync_retains_originating_turn_and_workspace(tmp_path):
    from leapflow.engine.session.session_factory import build_session_engine
    from leapflow.memory.manager import MemoryManager
    from leapflow.memory.protocol import MemoryKind, MemoryQuery

    release = asyncio.Event()

    class DelayedMemory(MemoryManager):
        async def sync_turn(self, outcome):
            await release.wait()
            await super().sync_turn(outcome)

    manager = DelayedMemory()
    llm = _OwnedCaptureLLM(["first A answer", "second A answer", "private B answer"])
    base, semantic = _owned_engine(tmp_path, llm, memory_manager=manager)
    manager.add_provider(semantic)
    await manager.initialize_all()
    engines = [build_session_engine(base, session_id=f"session-{name}", workspace_root=tmp_path / name,
                                   working_memory=WorkingMemoryProvider(max_tokens=16000))
               for name in ("A", "B")]
    try:
        a, b = engines
        await a.run("First A question")
        first = a._last_turn_outcome
        await a.run("Second A question")
        await b.run("B question")
        assert not release.is_set()
        a._last_context_snapshot["mutated_after_schedule"] = True
        assert "mutated_after_schedule" not in first.context_json
        release.set()
        await asyncio.gather(*(engine.drain_background() for engine in engines))
        for engine, expected in ((a, {"first A answer", "second A answer"}), (b, {"private B answer"})):
            entries = await manager.search(MemoryQuery(kinds=[MemoryKind.CONVERSATION],
                workspace_root=str(engine._settings.workspace_root), session_scope=engine._current_session_id))
            assert {entry.content for entry in entries} == expected
            assert all(entry.metadata["verified_fact"] is False for entry in entries)
            assert all(entry.metadata["terminal_status"] == "completed" for entry in entries)
        assert not a._background_tasks and not b._background_tasks
    finally:
        release.set()
        await asyncio.gather(*(engine.drain_background() for engine in engines))
        semantic.close()


@pytest.mark.asyncio
async def test_delayed_review_and_event_use_captured_outcome_and_owned_lifecycle(tmp_path, monkeypatch):
    from leapflow.llm.base import LLMChatResponse, ToolCallInfo
    from leapflow.memory.providers.evolution import EvolutionMemoryProvider

    release, event_started, event_release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    events = []
    evolution = EvolutionMemoryProvider()
    llm = _OwnedCaptureLLM([
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="read", name="time_get", arguments={})]),
        "first answer", "later answer",
    ])
    engine, semantic = _owned_engine(tmp_path, llm, evolution=evolution)
    engine._settings = replace(engine._settings, agent_admission_policy="legacy")
    monkeypatch.setattr(type(engine._settings), "episode_emit_reward_threshold", 0.0, raising=False)

    class Bus:
        async def handle_event(self, name, payload):
            events.append((name, payload))
            event_started.set()
            await event_release.wait()

    engine.set_event_bus(Bus())
    review = engine._learning_bridge._post_turn_review

    async def delayed(outcome):
        await release.wait()
        await review(outcome)

    monkeypatch.setattr(engine._learning_bridge, "_post_turn_review", delayed)
    try:
        assert await engine.run("Get the current time") == "first answer"
        first = engine._last_turn_outcome
        assert first.executions
        assert await engine.run("Now greet me") == "later answer"
        engine._last_context_snapshot["late_mutation"] = True
        release.set()
        await asyncio.wait_for(event_started.wait(), timeout=2)
        assert engine._background_tasks  # Event emission is still inside the review task.
        name, payload = events[0]
        assert name == "learning.episode_recorded"
        assert payload["turn_id"] == first.turn_id and payload["session_id"] == first.scope.session_id
        assert payload["workspace_root"] == first.workspace_root
        episode = next(iter(evolution._episodes.values()))
        assert episode.reward == 0.0 and episode.context["task_usefulness"] == "unverified"
        assert episode.context["final_content_preview"] == "first answer"
        assert episode.context["turn_id"] == first.turn_id and "late_mutation" not in episode.context
        count = len(evolution._episodes)
        for status in ("failed", "refused", "cancelled"):
            await review(replace(first, status=status))
        assert len(evolution._episodes) == count
        event_release.set()
        await engine.drain_background()
        assert not engine._background_tasks
    finally:
        release.set()
        event_release.set()
        await engine.drain_background()
        semantic.close()


@pytest.mark.asyncio
async def test_forced_synthesis_is_captured_before_background_sync(tmp_path):
    from leapflow.engine.budget import BudgetConfig
    from leapflow.llm.base import LLMChatResponse, ToolCallInfo

    llm = _OwnedCaptureLLM([LLMChatResponse(content="tool preamble", tool_calls=[
        ToolCallInfo(id="describe", name="tool_describe", arguments={"tool_name": "file_read"})]),
        "Visible forced answer"])
    engine, semantic = _owned_engine(tmp_path, llm)
    engine._budget_config = BudgetConfig(max_iterations=2)
    try:
        result = await engine.run("Read the fresh document")
        assert result == "Visible forced answer"
        assert engine._last_turn_outcome.final_answer == result
        assert engine._last_turn_outcome.status == "failed", "Synthesis alone does not verify task completion"
        assert "tool preamble" != engine._last_turn_outcome.final_answer
        assert len(engine._last_turn_outcome.executions) == 1
    finally:
        await engine.drain_background()
        semantic.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_pre_loop_exception_is_audited_once(tmp_path, monkeypatch, streaming):
    from leapflow.storage.conversation_store import DuckDBConversationStore

    engine, semantic = _owned_engine(tmp_path, _OwnedCaptureLLM(["unused"]))
    store = DuckDBConversationStore(tmp_path / "audit.duckdb")
    engine.set_conversation_store(store)

    def broken_frame(*args, **kwargs):
        raise TypeError("pre-loop defect")

    monkeypatch.setattr(engine, "_build_root_frame", broken_frame)
    try:
        with pytest.raises(TypeError, match="pre-loop defect"):
            if streaming:
                _ = [event async for event in engine.run_stream("Owned failed request")]
            else:
                await engine.run("Owned failed request")
        outcome = engine._last_turn_outcome
        assert outcome.request == "Owned failed request" and outcome.status == "failed"
        assert outcome.scope.session_id and outcome.scope.workspace_id
        assert outcome.final_answer == ""
        finals = [message for message in store.get_messages(outcome.scope.session_id)
                  if message.metadata.get("message_kind") == "final"]
        assert len(finals) == 1 and finals[0].metadata["turn_id"] == outcome.turn_id
    finally:
        await engine.drain_background()
        store.close()
        semantic.close()


@pytest.mark.asyncio
async def test_stream_cancellation_is_audited_and_next_turn_can_complete(tmp_path):
    from leapflow.llm.base import LLMChatResponse

    entered = asyncio.Event()

    class BlockingLLM(_OwnedCaptureLLM):
        async def achat(self, messages, **kwargs):
            entered.set()
            await asyncio.Event().wait()
            return LLMChatResponse(content="unreachable")

    engine, semantic = _owned_engine(tmp_path, BlockingLLM(["unused"]))
    try:
        async def consume():
            return [event async for event in engine.run_stream("Cancel this turn")]

        task = asyncio.create_task(consume())
        await asyncio.wait_for(entered.wait(), timeout=2)
        engine.cancel()
        events = await asyncio.wait_for(task, timeout=2)
        assert any(event.type == "error" and "Cancelled" in event.content for event in events)
        cancelled = engine._last_turn_outcome
        assert cancelled.status == "cancelled" and cancelled.request == "Cancel this turn"
        engine._llm = _OwnedCaptureLLM(["next answer"])
        assert await engine.run("Next request") == "next answer"
        assert engine._last_turn_outcome.status == "completed"
        assert engine._last_turn_outcome.turn_id != cancelled.turn_id
    finally:
        await engine.drain_background()
        semantic.close()


@pytest.mark.asyncio
async def test_explicit_skill_preloads_only_resolved_document_dependencies(tmp_path):
    from leapflow.skills.index import SkillIndex
    from leapflow.skills.injector import SkillInjector

    skills = tmp_path / "skills"
    document = skills / "read-report"
    document.mkdir(parents=True)
    (document / "SKILL.md").write_text("---\nname: Report Reader\ndescription: Read a report\n"
        "metadata:\n  hermes:\n    requires_tools: [file_read]\n---\nExplain the supplied report.", encoding="utf-8")
    llm = _OwnedCaptureLLM(["Skill answer", "Greeting answer"])
    engine, semantic = _owned_engine(tmp_path, llm, skill_index=SkillIndex(skills), skill_injector=SkillInjector(skills))
    try:
        request = "/read_report explain section 2"
        answer = await engine.run(request)
        assert answer.startswith("Skill answer")
        assert "Task postconditions are undeclared" in answer
        assert engine._last_turn_outcome.skill_outcome.task_status == "unknown"
        assert not engine._last_turn_outcome.skill_outcome.verified_success
        first_tools = {tool["function"]["name"] for tool in llm.schemas[0]}
        assert "file_read" in first_tools and "file_write" not in first_tools
        assert engine._last_turn_outcome.request == request
        assert engine._active_capability_plan["source"] == "skill:Report Reader"
        assert await engine.run("Hello") == "Greeting answer"
        assert "file_read" not in {tool["function"]["name"] for tool in llm.schemas[1]}
    finally:
        await engine.drain_background()
        semantic.close()

