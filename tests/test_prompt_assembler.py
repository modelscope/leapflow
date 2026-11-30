# Copyright (c) Alibaba, Inc. and its affiliates.
"""Unit tests for PromptAssembler — the engine's per-turn prompt/context assembly."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List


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

    def test_user_turn_preserved(self) -> None:
        msgs = [
            {"role": "user", "content": "What is Python?"},
            {"role": "assistant", "content": "Python is a programming language."},
        ]
        engine = _stub_engine(wm_messages=msgs)
        assembler = PromptAssembler(engine)
        result = assembler._build_session_summary_context(max_messages=0)
        assert "[user]" in result
        assert "What is Python?" in result
        assert "[assistant]" in result

    def test_tool_call_turn_extracted(self) -> None:
        msgs = [
            {"role": "user", "content": "run ls"},
            {"role": "assistant", "content": "[Called: shell, read_file]"},
        ]
        engine = _stub_engine(wm_messages=msgs)
        assembler = PromptAssembler(engine)
        result = assembler._build_session_summary_context(max_messages=10)
        assert result == ""

    def test_max_messages_respected(self) -> None:
        msgs = [message for i in range(20) for message in (
            {"role": "user", "content": f"Question {i}"},
            {"role": "assistant", "content": f"Answer {i}"},
        )]
        engine = _stub_engine(wm_messages=msgs)
        assembler = PromptAssembler(engine)
        result = assembler._build_session_summary_context(max_messages=3)
        # The most recent three pairs are replayed, never duplicated in the summary.
        assert "Question 16" in result
        assert "Question 17" not in result
        assert "Question 0" not in result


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
