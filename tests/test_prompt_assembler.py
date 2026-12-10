# Copyright (c) Alibaba, Inc. and its affiliates.
"""Unit tests for PromptAssembler — the engine's per-turn prompt/context assembly."""
from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from leapflow.engine._stream_helpers import TaskContract
from leapflow.engine.prompt_assembler import PromptAssembler


# ── Minimal engine stub ──────────────────────────────────────────────


def _stub_engine(
    *,
    workspace_root: str = "/tmp/test-workspace",
    turn_count: int = 1,
    task_contract: TaskContract | None = None,
    skill_index: Any = None,
    wm_messages: List[Dict[str, Any]] | None = None,
    knowledge_store: Any = None,
    environment_fingerprint_id: str = "",
    last_turn_tool_categories: frozenset[str] = frozenset(),
    session_tool_names: frozenset[str] = frozenset(),
) -> SimpleNamespace:
    """Build a minimal engine-like object with only the attributes PromptAssembler reads."""
    settings = SimpleNamespace(
        agent_admission_policy="legacy",
        workspace_root=workspace_root,
        research_protocol_length_threshold=120,
    )
    from leapflow.memory.providers.working import WorkingMemoryProvider

    wm = WorkingMemoryProvider()
    for message in wm_messages or []:
        wm.remember_chat(message)
    engine = SimpleNamespace(
        _settings=settings,
        _session_turn_count=turn_count,
        _current_task_contract=task_contract,
        _skill_index=skill_index,
        _wm=wm,
        _knowledge_store=knowledge_store,
        _knowledge_store_unavailable=False,
        _environment_fingerprint_id=environment_fingerprint_id,
        _last_turn_tool_categories=last_turn_tool_categories,
        _session_tool_names=session_tool_names,
        _manifests_by_name=None,
        _focus_state=SimpleNamespace(
            render_prompt_context=lambda _res: "",
        ),
        _reference_resolver=SimpleNamespace(
            resolve=lambda _txt, _fs: SimpleNamespace(
                target_id=None, needs_clarification=False
            ),
        ),
        _last_reference_resolution=None,
    )
    return engine


# ── TaskContract building ────────────────────────────────────────────


class TestBuildTaskContract:
    def test_basic_contract_fields(self) -> None:
        engine = _stub_engine(workspace_root="/home/user/project", turn_count=3)
        assembler = PromptAssembler(engine)
        contract = assembler._build_task_contract("do something")
        assert contract.task_id.startswith("turn-3-")
        assert contract.task_id != assembler._build_task_contract("do something").task_id
        assert contract.original_request == "do something"
        assert "/home/user/project" in contract.workspace_root
        assert contract.allowed_roots == (contract.workspace_root,)

    def test_whitespace_stripped_from_request(self) -> None:
        engine = _stub_engine()
        assembler = PromptAssembler(engine)
        contract = assembler._build_task_contract("  hello world  ")
        assert contract.original_request == "hello world"

    def test_short_text_no_research_protocol(self) -> None:
        protocol = PromptAssembler._research_protocol_for("short text")
        assert len(protocol) == 2
        assert "missing fact" in protocol[0]

    def test_long_text_gets_research_protocol(self) -> None:
        long_text = "x" * 200
        protocol = PromptAssembler._research_protocol_for(long_text)
        assert len(protocol) > 0
        assert protocol == PromptAssembler._research_protocol_for("short")
        assert not any("WRITE" in line for line in protocol)


# ── Task contract block rendering ────────────────────────────────────


class TestTaskContractBlock:
    def test_no_contract_returns_empty(self) -> None:
        engine = _stub_engine(task_contract=None)
        assembler = PromptAssembler(engine)
        assert assembler._task_contract_block() == ""

    def test_contract_renders_heading(self) -> None:
        contract = TaskContract(
            task_id="turn-1",
            original_request="test",
            workspace_root="/tmp",
            allowed_roots=("/tmp",),
        )
        engine = _stub_engine(task_contract=contract)
        assembler = PromptAssembler(engine)
        block = assembler._task_contract_block()
        assert block.startswith("## Task Contract")
        assert "turn-1" in block


# ── System prompt with task contract ─────────────────────────────────


class TestAppendTaskContract:
    def test_appends_to_existing_system(self) -> None:
        contract = TaskContract(
            task_id="turn-1",
            original_request="hello",
            workspace_root="/tmp",
            allowed_roots=("/tmp",),
        )
        engine = _stub_engine(task_contract=contract)
        assembler = PromptAssembler(engine)
        result = assembler._append_task_contract_to_system("You are a helpful assistant.")
        assert "You are a helpful assistant." in result
        assert "## Task Contract" in result

    def test_strips_old_contract_before_appending(self) -> None:
        old_system = "You are an assistant.\n\n## Task Contract\n- Task ID: turn-0"
        contract = TaskContract(
            task_id="turn-1",
            original_request="new task",
            workspace_root="/tmp",
            allowed_roots=("/tmp",),
        )
        engine = _stub_engine(task_contract=contract)
        assembler = PromptAssembler(engine)
        result = assembler._append_task_contract_to_system(old_system)
        assert "turn-0" not in result
        assert "turn-1" in result

    def test_no_contract_returns_original(self) -> None:
        engine = _stub_engine(task_contract=None)
        assembler = PromptAssembler(engine)
        result = assembler._append_task_contract_to_system("system text")
        assert result == "system text"


# ── Strip task contract block ────────────────────────────────────────


class TestStripTaskContractBlock:
    def test_removes_trailing_contract(self) -> None:
        content = "Preamble text.\n\n## Task Contract\n- Task ID: turn-1"
        result = PromptAssembler._strip_task_contract_block(content)
        assert "## Task Contract" not in result
        assert "Preamble text." in result

    def test_content_only_contract(self) -> None:
        result = PromptAssembler._strip_task_contract_block("## Task Contract\n- stuff")
        assert result == ""

    def test_no_contract_unchanged(self) -> None:
        content = "Just normal text."
        assert PromptAssembler._strip_task_contract_block(content) == content


# ── Session summary context ──────────────────────────────────────────


class TestBuildSessionSummaryContext:
    def test_empty_messages(self) -> None:
        engine = _stub_engine(wm_messages=[])
        assembler = PromptAssembler(engine)
        result = assembler._build_session_summary_context(max_messages=10)
        assert result == ""

    def test_user_turn_preserved_as_original_history_without_duplicate_summary(self) -> None:
        from leapflow.engine.context.context_disclosure import DisclosureLevel, PromptAssemblyPlan

        msgs = [
            {"role": "user", "content": "What is Python?"},
            {"role": "assistant", "content": "Python is a programming language."},
        ]
        engine = _stub_engine(wm_messages=msgs)
        assembler = PromptAssembler(engine)
        assert assembler._build_session_summary_context(max_messages=0) == ""
        history = assembler._prior_turns_for_plan(PromptAssemblyPlan(level=DisclosureLevel.CORE))
        assert [{k: v for k, v in row.items() if k != "_history"} for row in history] == msgs
        assert all(row.get("_history") for row in history)

    def test_tool_call_turn_extracted(self) -> None:
        msgs = [
            {"role": "user", "content": "run ls"},
            {"role": "assistant", "content": "[Called: shell, read_file]"},
        ]
        engine = _stub_engine(wm_messages=msgs)
        assembler = PromptAssembler(engine)
        result = assembler._build_session_summary_context(max_messages=10)
        assert result == ""

    def test_history_is_independent_of_pcd_pair_limit(self) -> None:
        from leapflow.engine.context.context_disclosure import DisclosureLevel, PromptAssemblyPlan

        msgs = [message for i in range(20) for message in (
            {"role": "user", "content": f"Question {i}"},
            {"role": "assistant", "content": f"Answer {i}"},
        )]
        engine = _stub_engine(wm_messages=msgs)
        assembler = PromptAssembler(engine)
        assert assembler._build_session_summary_context(max_messages=3) == ""
        for level in DisclosureLevel:
            plan = PromptAssemblyPlan(level=level, max_prior_turns=2)
            history = assembler._prior_turns_for_plan(plan)
            assert [row["content"] for row in history] == [row["content"] for row in msgs]
            assert all(row.get("_history") for row in history)


# ── Skill section ────────────────────────────────────────────────────


class TestBuildSkillSection:
    def test_no_skill_index(self) -> None:
        engine = _stub_engine(skill_index=None)
        assembler = PromptAssembler(engine)
        assert assembler._build_skill_section(include_skills=True) == ""

    def test_skills_excluded_by_plan(self) -> None:
        engine = _stub_engine(skill_index=SimpleNamespace(
            get_entries=lambda: [{"name": "test"}],
            compact_index_text=lambda entries: "test skill",
        ))
        assembler = PromptAssembler(engine)
        assert assembler._build_skill_section(include_skills=False) == ""

    def test_empty_entries(self) -> None:
        engine = _stub_engine(skill_index=SimpleNamespace(
            get_entries=lambda: [],
            compact_index_text=lambda entries: "",
        ))
        assembler = PromptAssembler(engine)
        assert assembler._build_skill_section(include_skills=True) == ""

    def test_populated_skills(self) -> None:
        entries = [{"name": "deploy", "description": "Deploy app"}]
        engine = _stub_engine(skill_index=SimpleNamespace(
            get_entries=lambda: entries,
            compact_index_text=lambda ents: "- deploy: Deploy app",
        ))
        assembler = PromptAssembler(engine)
        result = assembler._build_skill_section(include_skills=True)
        assert "Learned Skills" in result
        assert "deploy" in result


# ── Tool category recording ──────────────────────────────────────────


class TestRecordToolCallCategories:
    def test_records_categories_from_manifest(self) -> None:
        manifest = SimpleNamespace(name="shell", category="execution", is_core=True)
        engine = _stub_engine(last_turn_tool_categories=frozenset())
        engine._manifests_by_name = {"shell": manifest}
        assembler = PromptAssembler(engine)
        call = SimpleNamespace(name="shell")
        assembler._record_tool_call_categories([call])
        assert "execution" in engine._last_turn_tool_categories
        assert engine._session_tool_names == frozenset({"shell"})

    def test_skips_system_and_general_categories(self) -> None:
        manifest = SimpleNamespace(name="internal", category="system", is_core=True)
        engine = _stub_engine(last_turn_tool_categories=frozenset())
        engine._manifests_by_name = {"internal": manifest}
        assembler = PromptAssembler(engine)
        call = SimpleNamespace(name="internal")
        assembler._record_tool_call_categories([call])
        assert len(engine._last_turn_tool_categories) == 0
        assert engine._session_tool_names == frozenset()

    def test_accumulates_across_calls(self) -> None:
        m1 = SimpleNamespace(name="shell", category="execution", is_core=False)
        m2 = SimpleNamespace(name="read_file", category="filesystem", is_core=False)
        engine = _stub_engine(last_turn_tool_categories=frozenset({"execution"}))
        engine._manifests_by_name = {"shell": m1, "read_file": m2}
        assembler = PromptAssembler(engine)
        call = SimpleNamespace(name="read_file")
        assembler._record_tool_call_categories([call])
        assert "execution" in engine._last_turn_tool_categories
        assert "filesystem" in engine._last_turn_tool_categories

    def test_session_tool_names_outlive_the_per_turn_categories(self) -> None:
        manifest = SimpleNamespace(name="shell", category="execution", is_core=False)
        engine = _stub_engine(session_tool_names=frozenset({"text_replace"}))
        engine._manifests_by_name = {"shell": manifest}
        assembler = PromptAssembler(engine)

        assembler._record_tool_call_categories([SimpleNamespace(name="shell")])
        engine._last_turn_tool_categories = frozenset()  # the next turn resets its categories
        assembler._record_tool_call_categories([])

        assert engine._session_tool_names == frozenset({"shell", "text_replace"})


# ── Task scope keywords ──────────────────────────────────────────────


class TestTaskScopeKeywords:
    def test_includes_workspace_name(self) -> None:
        contract = TaskContract(
            task_id="turn-1",
            original_request="hello",
            workspace_root="/home/user/myproject",
            allowed_roots=("/home/user/myproject",),
        )
        engine = _stub_engine(task_contract=contract, workspace_root="/home/user/myproject")
        assembler = PromptAssembler(engine)
        kw = assembler._task_scope_keywords("find files")
        assert "myproject" in kw

    def test_deduplicates(self) -> None:
        engine = _stub_engine()
        assembler = PromptAssembler(engine)
        kw = assembler._task_scope_keywords("test test test")
        assert kw.count("test") == 1


# ── Provider volatile context gating ──────────────────────────────────


class TestProviderVolatileContext:
    """Verify PCD level and category gating in _provider_volatile_context."""

    @staticmethod
    def _provider(
        provider_id: str,
        categories: frozenset[str],
        output: str,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            provider_id=provider_id,
            categories=categories,
            render_volatile_context=lambda *, session_id, disclosure_level: output,
        )

    @staticmethod
    def _tool_def(name: str, category: str) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": f"{name} tool",
                "parameters": {},
            },
            "x_leapflow": {"category": category, "risk_level": "read_only"},
        }

    def _make_assembler_with_providers(
        self,
        providers: Dict[str, Any],
        current_session_id: str = "test-session",
    ) -> PromptAssembler:
        engine = _stub_engine()
        engine._volatile_context_providers = providers
        engine._current_session_id = current_session_id
        return PromptAssembler(engine)

    def test_core_level_returns_empty(self) -> None:
        from leapflow.engine.context.context_disclosure import DisclosureLevel, PromptAssemblyPlan

        provider = self._provider("hw", frozenset({"hardware"}), "hw context")
        assembler = self._make_assembler_with_providers({"hw": provider})
        plan = PromptAssemblyPlan(
            level=DisclosureLevel.CORE,
            tool_definitions=(self._tool_def("hw_read", "hardware"),),
        )
        result = assembler._provider_volatile_context(plan)
        assert result == ""

    def test_expanded_with_matching_category(self) -> None:
        from leapflow.engine.context.context_disclosure import DisclosureLevel, PromptAssemblyPlan

        provider = self._provider("hw", frozenset({"hardware"}), "hw context")
        assembler = self._make_assembler_with_providers({"hw": provider})
        plan = PromptAssemblyPlan(
            level=DisclosureLevel.EXPANDED,
            tool_definitions=(self._tool_def("hw_read", "hardware"),),
        )
        result = assembler._provider_volatile_context(plan)
        assert result == "hw context"

    def test_expanded_without_matching_category(self) -> None:
        from leapflow.engine.context.context_disclosure import DisclosureLevel, PromptAssemblyPlan

        provider = self._provider("hw", frozenset({"hardware"}), "hw context")
        assembler = self._make_assembler_with_providers({"hw": provider})
        plan = PromptAssemblyPlan(
            level=DisclosureLevel.EXPANDED,
            tool_definitions=(self._tool_def("shell", "execution"),),
        )
        result = assembler._provider_volatile_context(plan)
        assert result == ""

    def test_full_includes_all_providers(self) -> None:
        from leapflow.engine.context.context_disclosure import DisclosureLevel, PromptAssemblyPlan

        p_hw = self._provider("hw", frozenset({"hardware"}), "hw context")
        p_net = self._provider("net", frozenset({"network"}), "net context")
        assembler = self._make_assembler_with_providers({"hw": p_hw, "net": p_net})
        plan = PromptAssemblyPlan(
            level=DisclosureLevel.FULL,
            tool_definitions=(self._tool_def("shell", "execution"),),  # no matching category
        )
        result = assembler._provider_volatile_context(plan)
        assert "hw context" in result
        assert "net context" in result

    def test_empty_providers_returns_empty(self) -> None:
        from leapflow.engine.context.context_disclosure import DisclosureLevel, PromptAssemblyPlan

        assembler = self._make_assembler_with_providers({})
        plan = PromptAssemblyPlan(level=DisclosureLevel.EXPANDED)
        result = assembler._provider_volatile_context(plan)
        assert result == ""

    def test_provider_exception_contained(self) -> None:
        from leapflow.engine.context.context_disclosure import DisclosureLevel, PromptAssemblyPlan

        def _boom(*, session_id: str, disclosure_level: str) -> str:
            raise RuntimeError("provider crash")

        failing = SimpleNamespace(
            provider_id="boom",
            categories=frozenset({"hardware"}),
            render_volatile_context=_boom,
        )
        assembler = self._make_assembler_with_providers({"boom": failing})
        plan = PromptAssemblyPlan(
            level=DisclosureLevel.FULL,
            tool_definitions=(),
        )
        result = assembler._provider_volatile_context(plan)
        assert result == ""


# ── Compression admission integrity ─────────────────────────────────


class TestCompressionAdmission:
    def test_raw_observation_is_not_adopted_as_a_finding(self, tmp_path) -> None:
        from test_session_factory import _build_base_engine, _EchoLLM

        engine, memory = _build_base_engine(str(tmp_path), _EchoLLM())
        try:
            engine._prompt_assembler._begin_turn_context("Explain the requested section")
            messages = [
                {"role": "system", "content": "System"},
                {"role": "user", "content": "Explain the requested section"},
                {"role": "tool", "content": "Incidental first paragraph\n" + "x" * 20_000},
            ]
            prepared = engine._prompt_assembler._prepare_llm_messages(messages)
            assert engine._research_ledger.is_empty
            assert any("Explain the requested section" in str(m.get("content")) for m in prepared)
            assert not any("auto-extracted" in str(m.get("content")) for m in prepared)
        finally:
            memory.close()

    def test_adopted_notes_survive_without_becoming_authority(self, tmp_path) -> None:
        from test_session_factory import _build_base_engine, _EchoLLM

        engine, memory = _build_base_engine(str(tmp_path), _EchoLLM())
        try:
            engine._prompt_assembler._begin_turn_context("Explain section 2")
            engine._research_ledger.note("finding", "Section 2 reports the measured result (source: README:2)")
            frozen = {"role": "assistant", "content": "Earlier frozen summary", "_compressed_summary": True}
            prepared = engine._prompt_assembler._prepare_llm_messages([
                {"role": "system", "content": "System"}, frozen,
                {"role": "user", "content": "Explain section 2"},
            ])
            assert frozen in prepared
            ledger_text = engine._research_ledger.render()
            assert "README:2" in ledger_text
            assert "authoritative" not in ledger_text
            assert any(ledger_text in str(m.get("content")) for m in prepared)
            engine._prompt_assembler._begin_turn_context("Hello")
            assert engine._research_ledger.is_empty
        finally:
            memory.close()

    def test_provenance_is_bounded_and_survives_state_roundtrip(self) -> None:
        from leapflow.engine.research_ledger import ResearchLedger

        ledger = ResearchLedger(max_total_chars=4000)
        for index in range(32):
            ledger.note("finding", f"Adopted finding {index}", source_ids=("README:2",),
                        turn_id="origin", session_id="session", workspace_root="/workspace")
        assert ledger._total_chars() <= ledger.max_total_chars
        state = ledger.to_state()
        restored = ResearchLedger(max_total_chars=3200)
        restored.load_state(state)
        assert restored._total_chars() <= restored.max_total_chars
        assert restored.to_state()["provenance"]
        assert "README:2" in restored.render()
        for note, provenance in restored.to_state()["provenance"].items():
            assert note in restored.to_state()["findings"]
            assert provenance["turn_id"] == "origin"
            assert provenance["adopted"] is True and provenance["verified_fact"] is False


class TestOutcomeReporting:
    """Real-engine prompt delivery, not a claim that a scripted model obeys prose."""

    @staticmethod
    def _facts(messages):
        notice, = [message for message in messages
                   if str(message.get("content", "")).startswith("## Current task reporting evidence")]
        assert notice.get("_volatile_context") is True
        assert "cache_control" not in notice
        return json.loads(notice["content"].splitlines()[1])

    @staticmethod
    def _task_engine(tmp_path, llm):
        from test_agent_execution import _owned_engine
        from test_skill_outcomes import invocation
        from test_task_contract import example_task

        engine, memory = _owned_engine(tmp_path, llm)
        engine._prompt_assembler._begin_turn_context("Execute the requested task")
        engine._active_frame = engine._build_root_frame("Execute the requested task")
        task = example_task()
        active = invocation(task_id=engine._current_turn_id, skill_id=task.skill_id, revision=task.revision,
            task_contract_json=task.canonical_bytes().decode(), task_digest=task.content_digest(),
            postconditions=("Returned and released",))
        engine._active_frame.skill_invocation = active
        return engine, memory, active

    @staticmethod
    def _complete(engine, active, result, *, stage="pick", policy="mutating_once", call="effect"):
        pending, duplicate = engine._tool_execution_ledger.reserve(
            session_id=active.scope.session_id, turn_id=active.task_id, command_id="cmd",
            tool_call_id=call, tool_name="producer", arguments={"task_subtask_id": stage},
            policy=policy, skill_invocation=active,
        )
        assert duplicate is None
        return engine._tool_execution_ledger.complete(pending, result)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("native", [False, True])
    async def test_plain_query_gets_contract_without_extra_report_or_call(self, tmp_path, streaming, native):
        from test_agent_execution import _owned_engine
        from test_task_execution import RequestCaptureLLM

        llm = RequestCaptureLLM(["42."])
        engine, memory = _owned_engine(tmp_path, llm)
        engine._settings = replace(engine._settings, native_tool_calling_enabled=native)
        try:
            if streaming:
                events = [event async for event in engine.run_stream("What is six times seven?")]
                assert [event.content for event in events if event.type == "final"] == ["42."]
            else:
                assert await engine.run("What is six times seven?") == "42."
            assert len(llm.calls) == 1
            prompt = str(llm.calls[0])
            assert "## Outcome Reporting" in prompt
            assert "Never open with success and contradict it later" in prompt
            assert "optional follow-ups as optional" in prompt
            assert "Do not force a task-status report" in prompt
            assert "## Current task reporting evidence" not in prompt
        finally:
            await engine.drain_background()
            memory.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("state", ["none", "committed", "partial", "unknown"])
    async def test_task_evidence_is_regenerated_before_answer_and_counted(self, tmp_path, state):
        from test_agent_execution import _OwnedCaptureLLM
        from leapflow.engine.context.context_disclosure import CacheBoundary
        from leapflow.prompts.templates import UNIFIED_SYSTEM_TEMPLATE

        engine, memory, active = self._task_engine(tmp_path, _OwnedCaptureLLM(["Unused"]))
        stable = UNIFIED_SYSTEM_TEMPLATE.format(tool_catalog="", skill_section="", app_connector_section="")
        frozen = {"role": "assistant", "content": "Earlier frozen summary", "_compressed_summary": True}
        raw = [{"role": "system", "content": stable}, frozen,
               {"role": "user", "content": "Execute the requested task"}]
        try:
            initial = engine._prompt_assembler._prepare_llm_messages(raw, defer_cache_optimization=True)
            assert self._facts(initial)["unattempted_stages"] == 3
            result = {"ok": state == "committed", "side_effect_state": state}
            if state != "committed":
                result["failure_code"] = "producer_refusal"
            completed = self._complete(engine, active, result)
            engine._research_ledger.note("open_question", "Required terminal relation remains unverified")
            prepared = engine._prompt_assembler._prepare_llm_messages(raw, defer_cache_optimization=True)
            facts = self._facts(prepared)
            assert facts["unattempted_stages"] == 2
            assert facts["failed_stages"] == int(state == "none")
            assert facts["committed_stages"] == int(state == "committed")
            assert facts["unsettled_effects"] == (state in {"partial", "unknown"})
            assert facts["side_effect_state"] == state
            assert facts["required_effects_blocked"] == (state == "none")
            assert facts["verified_success_if_completed_now"] is False
            assert facts["unresolved_terminal_conditions"] == 1
            assert frozen in prepared and "Required terminal relation" in str(prepared)
            assert "reporting evidence" not in str(raw) and engine._last_turn_outcome is None
            assert engine._tool_execution_ledger.snapshot(turn_id=active.task_id) == (completed,)
            assert engine.context_budget_snapshot["total_tokens"] == engine._context_controller.estimator.snapshot(
                prepared, tools=None, context_length=engine._active_context_length()).total_tokens
            engine._current_cache_boundary = CacheBoundary.COMMITTED
            cached = engine._prompt_assembler._apply_message_cache_strategy(prepared)
            assert self._facts(cached) == facts
            assert len(next(m["content"] for m in cached if m.get("_volatile_context"))) < 1300
        finally:
            memory.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("writeback", [False, True])
    async def test_reporting_is_regenerated_after_real_history_compression(self, tmp_path, writeback):
        from test_agent_execution import _OwnedCaptureLLM
        from leapflow.engine.context.context_compressor import CompressorConfig, ContextCompressor
        from leapflow.engine.context.history import measure_request
        from leapflow.engine.session.response_replay import ResponseReplay
        from leapflow.prompts.templates import UNIFIED_SYSTEM_TEMPLATE
        from leapflow.storage.conversation_store import DuckDBConversationStore

        engine, memory, active = self._task_engine(tmp_path, _OwnedCaptureLLM(["Unused"]))
        store = DuckDBConversationStore(tmp_path / "history.duckdb")
        store.create_session("report-history", cwd=str(tmp_path))
        engine._conversation_store = store
        engine._current_session_id = "report-history"
        engine._settings = replace(engine._settings, agent_compression_writeback=writeback,
                                   session_persistence_enabled=True, context_hard_limit_ratio=1.0)
        summaries = []
        async def summarize(prompt):
            summaries.append(prompt)
            return "Earlier closed exchanges retained their constraints."
        engine._compressor = ContextCompressor(CompressorConfig(summarize_fn=summarize))
        rows = [store.append_message("report-history", role, f"Old exchange {index}: " + "old context " * 200,
                    metadata={"turn_id": f"old-{index // 2}", "message_kind": "request" if role == "user" else "final"})
                for index in range(24) for role in ["user" if index % 2 == 0 else "assistant"]]
        stable = UNIFIED_SYSTEM_TEMPLATE.format(tool_catalog="", skill_section="", app_connector_section="")
        frozen = {"role": "assistant", "content": "Earlier frozen summary", "_compressed_summary": True}
        raw = [{"role": "system", "content": stable}, frozen,
               *[{**ResponseReplay.stored_message(row), "_history": True, "_history_row": row} for row in rows],
               {"role": "user", "content": "Report the requested task"}]
        try:
            self._complete(engine, active, {"ok": False, "side_effect_state": "partial"})
            projection = engine._prompt_assembler._prepare_llm_messages(raw, defer_cache_optimization=True)
            tokens, _ = measure_request(engine, projection)
            engine._settings = replace(engine._settings,
                llm_context_length=tokens + engine._settings.llm_max_output_tokens + 1024)
            engine._active_frame.metadata.update(canonical_messages=list(raw), context_round_tokens=0)
            prepared = await engine._prompt_assembler._prepare_owned_messages(raw, defer_cache_optimization=True)
            compaction = engine.context_budget_snapshot["canonical_compaction"]
            assert compaction["recovery"] == "committed" and compaction["saved_tokens"] > 0
            assert summaries and all(row.content in summaries[0] for row in rows
                                     if row.message_id in compaction["source_message_ids"])
            assert len(prepared) < len(raw) and frozen in prepared
            assert frozen in engine._active_frame.metadata["canonical_messages"]
            assert prepared[0]["content"].startswith(stable)
            assert self._facts(prepared)["side_effect_state"] == "partial"
            assert self._facts(prepared)["verified_success_if_completed_now"] is False
            assert not any(str(m.get("content", "")).startswith("## Current task reporting evidence") for m in raw)
            assert engine._last_turn_outcome is None
            assert len(store.get_messages("report-history", active_only=False,
                message_ids=[row.message_id for row in rows])) == len(rows)
        finally:
            store.close()
            memory.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("proof", ["fresh", "stale", "foreign", "model", "undeclared"])
    async def test_zero_progress_is_not_proof_of_success(self, tmp_path, proof):
        import time
        from test_agent_execution import _OwnedCaptureLLM
        from test_skill_outcomes import invocation, observation

        engine, memory, _ = self._task_engine(tmp_path, _OwnedCaptureLLM(["Unused"]))
        active = invocation(task_id=engine._current_turn_id, started_at=time.time(),
                            postconditions=() if proof == "undeclared" else ("Desired relation holds",))
        engine._active_frame.skill_invocation = active
        try:
            pending, _ = engine._tool_execution_ledger.reserve(session_id="s", turn_id=active.task_id,
                command_id="cmd", tool_call_id="check", tool_name="observe", arguments={},
                policy="read_only", skill_invocation=active)
            now = time.time()
            check = observation(replace(active, postconditions=("Desired relation holds",)),
                                observed_at=now, expires_at=now + 60)
            if proof == "stale":
                check = replace(check, expires_at=now - 1)
            elif proof == "foreign":
                check = replace(check, invocation_id="foreign-invocation")
            elif proof == "model":
                check = replace(check, basis="model_assessed")
            engine._tool_execution_ledger.complete(pending,
                {"ok": True, "side_effect_state": "none", "skill_postconditions": [check]})
            assert engine._task_progress().unresolved_work == 0
            prepared = engine._prompt_assembler._prepare_llm_messages(
                [{"role": "system", "content": "System"}, {"role": "user", "content": "Report the result"}])
            assert self._facts(prepared)["verified_success_if_completed_now"] == (proof == "fresh")
        finally:
            memory.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stop_reason", [None, "round limit"])
    async def test_forced_synthesis_uses_same_evidence_without_extra_validation(self, tmp_path, stop_reason):
        from test_agent_execution import _OwnedCaptureLLM
        from leapflow.engine._message_helpers import _FORCED_FINALIZE_PROMPT

        llm = _OwnedCaptureLLM(["Incomplete: the required work is not yet executed."])
        engine, memory, _ = self._task_engine(tmp_path, llm)
        try:
            answer = await engine._synthesize_forced_answer(
                [{"role": "system", "content": "System"}, {"role": "user", "content": "Report the result"}],
                stop_reason=stop_reason)
            assert answer.startswith("Incomplete:") and len(llm.calls) == 1 and llm.schemas == [[]]
            assert _FORCED_FINALIZE_PROMPT in str(llm.calls[0])
            assert "say so in the opening" in str(llm.calls[0])
            assert self._facts(llm.calls[0])["unattempted_stages"] == 3
            assert engine._last_turn_outcome is None
        finally:
            memory.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_published_skill_evidence_is_delivered_and_retired_next_turn(self, tmp_path, streaming):
        from test_agent_execution import _OwnedCaptureLLM, _owned_engine
        from leapflow.skills.index import SkillIndex
        from leapflow.skills.injector import SkillInjector

        skills = tmp_path / "skills"
        document = skills / "report-task"
        document.mkdir(parents=True)
        (document / "SKILL.md").write_text("---\nname: Report Task\ndescription: Explain a report\n---\nExplain the supplied report.", encoding="utf-8")
        llm = _OwnedCaptureLLM(["The report outcome is unverified.", "Hello."])
        engine, memory = _owned_engine(tmp_path, llm, skill_index=SkillIndex(skills), skill_injector=SkillInjector(skills))
        try:
            if streaming:
                events = [event async for event in engine.run_stream("/report_task")]
                answer = next(event.content for event in events if event.type == "final")
            else:
                answer = await engine.run("/report_task")
            assert self._facts(llm.calls[0])["verified_success_if_completed_now"] is False
            assert "unverified" in answer and not engine._last_turn_outcome.skill_outcome.verified_success
            assert await engine.run("Hello") == "Hello."
            assert len(llm.calls) == 2
            assert not any(str(m.get("content", "")).startswith("## Current task reporting evidence") for m in llm.calls[1])
        finally:
            await engine.drain_background()
            memory.close()

    @pytest.mark.asyncio
    async def test_concurrent_session_reporting_uses_only_its_own_invocation(self, tmp_path):
        import asyncio
        from test_agent_execution import _OwnedCaptureLLM, _owned_engine
        from test_skill_outcomes import invocation
        from leapflow.domain.events import RecordScope
        from leapflow.engine.session.session_factory import build_session_engine
        from leapflow.layout import workspace_id_for_path
        from leapflow.memory import WorkingMemoryProvider

        llm = _OwnedCaptureLLM(["An evidence-based answer."])
        base, memory = _owned_engine(tmp_path, llm)
        engines = [build_session_engine(base, session_id=name, workspace_root=tmp_path / name,
                   working_memory=WorkingMemoryProvider()) for name in ("session-a", "session-b")]
        try:
            for engine in engines:
                engine._prompt_assembler._begin_turn_context("Report the current task")
                engine._active_frame = engine._build_root_frame("Report the current task")
                engine._active_frame.skill_invocation = invocation(task_id=engine._current_turn_id,
                    scope=RecordScope("p", workspace_id_for_path(engine._settings.workspace_root), engine._current_session_id))
            self._complete(engines[0], engines[0]._active_frame.skill_invocation,
                           {"ok": False, "side_effect_state": "partial"}, stage="")
            await asyncio.gather(*(engine._synthesize_forced_answer([
                {"role": "system", "content": "System"}, {"role": "user", "content": "Report the current task"},
            ]) for engine in engines))
            assert [self._facts(call)["side_effect_state"] for call in llm.calls] == ["partial", "none"]
            assert [self._facts(call)["verified_success_if_completed_now"] for call in llm.calls] == [False, False]
            assert not base._tool_execution_ledger.snapshot(turn_id=engines[0]._current_turn_id)
            assert base._active_frame is None
        finally:
            memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["summarize", "archive", "drop"])
@pytest.mark.parametrize("forced", [False, True])
async def test_generated_projection_never_enters_summaries_or_archives(stage, forced):
    import asyncio
    from leapflow.engine.context.context_compressor import CompressorConfig, ContextCompressor
    from leapflow.engine.context.evidence import EVIDENCE_PACKET

    archived = []
    async def retain(rows):
        archived.extend(rows)

    compressor = ContextCompressor(CompressorConfig(token_budget=400, enabled_stages=[stage], archive_fn=retain))
    frozen = {"role": "user", "content": "Frozen source summary", "_compressed_summary": True}
    messages = [{"role": "system", "content": "Stable static head"}, frozen,
        *[{"role": "user" if index % 2 == 0 else "assistant", "content": "old context " * 100}
          for index in range(60)]]
    packet = {"role": "system", "content": "DYNAMIC SOURCE PROJECTION", "_volatile_context": True,
              EVIDENCE_PACKET: True}
    messages.insert(15, packet)
    prepared = compressor.force_compress(messages) if forced else compressor.compress(messages)
    await asyncio.sleep(0)
    assert frozen in prepared and messages[0] == prepared[0]
    assert not archived  # Synchronous compatibility stages never persist source replacements.
    if forced:
        assert "DYNAMIC SOURCE PROJECTION" not in str(prepared)
    else:
        assert packet in prepared  # No pressure-owned retirement occurs during source deduplication.
    assert all(message in prepared for message in messages if message is not packet)
    assert packet in messages  # Request-local retirement leaves the caller untouched.


@pytest.mark.asyncio
async def test_per_call_evidence_replacement_preserves_prefix_and_frozen_summary(tmp_path):
    from test_session_factory import _build_base_engine, _EchoLLM
    from leapflow.engine.context.evidence import EVIDENCE_PACKET
    from leapflow.platform.event_bus import EventBus
    from leapflow.memory import EpisodicMemoryProvider, WorkingMemoryProvider

    engine, memory = _build_base_engine(str(tmp_path), _EchoLLM())
    engine._settings = replace(engine._settings, workspace_root=tmp_path)
    engine._current_session_id = "owned"
    engine._prompt_assembler._begin_turn_context("Resolve the physical state")
    bus = EventBus(EpisodicMemoryProvider(), WorkingMemoryProvider())
    engine.set_event_bus(bus)
    messages = [{"role": "system", "content": "Stable static head"},
        {"role": "system", "content": "Frozen earlier summary", "_compressed_summary": True},
        {"role": "user", "content": "Resolve the physical state"}]
    try:
        await engine._session_persistence.retain_user_report("Operator reports unbound contact")
        first = engine._prompt_assembler._prepare_llm_messages(messages, tools=[])
        assert sum(bool(row.get(EVIDENCE_PACKET)) for row in first) == 1
        assert "unbound contact" in next(row["content"] for row in first if row.get(EVIDENCE_PACKET))
        # A second observation in the same turn must replace the packet, not duplicate it.
        from leapflow.domain.events import RecordScope
        from leapflow.layout import workspace_id_for_path
        from leapflow.engine.context.evidence import admit_evidence, tool_envelope
        scope = RecordScope(engine._settings.profile, workspace_id_for_path(tmp_path), "owned")
        receipt = await admit_evidence(bus, engine._settings, tool_envelope(scope, "inspect", "fresh-read", {},
            {"side_effect_state": "unknown", "observed_at": 123.0, "timebase": "node_wall_clock"}))
        engine._session_persistence._persist_message("owned", "tool", "short", metadata={"task_evidence": receipt})
        second = engine._prompt_assembler._prepare_llm_messages(first, tools=[])
        assert sum(bool(row.get(EVIDENCE_PACKET)) for row in second) == 1
        assert "fresh-read" in next(row["content"] for row in second if row.get(EVIDENCE_PACKET))
        def stable(rows):
            return [row for row in rows if row.get("role") == "system" and not row.get("_volatile_context")]
        assert stable(first) == stable(second)
        assert next(row["content"] for row in second if row.get("_compressed_summary")) == "Frozen earlier summary"
        assert not engine._usage_tracker.inference_records()
    finally:
        await bus.shutdown()
        memory.close()
