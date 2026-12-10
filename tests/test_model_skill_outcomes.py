# Copyright (c) Alibaba, Inc. and its affiliates.
"""Production evaluation/observation composition, with provider I/O at the boundary."""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest

from leapflow.domain.events import RecordScope
from leapflow.domain.skill_types import PostconditionEvidence, SkillInvocation
from leapflow.engine.tools.tool_execution import ToolExecutionLedger
from leapflow.hardware.snapshot_evidence import SnapshotEvidenceService
from leapflow.layout import workspace_id_for_path
from leapflow.learning.skill_outcome import assemble_skill_outcome
from leapflow.security.orchestrator import ApprovalOrchestrator
from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context
from leapflow.tools.model_tools import ModelTools
from test_model_tools import Human, compose, session_artifact
from test_snapshot_evidence import bus, cache, settings as snapshot_settings, snapshot


@pytest.fixture
def settings(monkeypatch, tmp_path):
    return snapshot_settings.__wrapped__(monkeypatch, tmp_path)

pytestmark = pytest.mark.component
CONDITION = "The selected object rests on the selected support"
SUBJECT = "selected object / selected support"


def active_invocation(runtime):
    return SkillInvocation("invocation", "task", RecordScope(runtime.profile,
        workspace_id_for_path(runtime.workspace_root), "own"), "skill", "inspect", 1,
        "document-digest", postconditions=(CONDITION,), started_at=time.time() - 1)


@asynccontextmanager
async def evaluation_environment(runtime, *, answer=None, human=None, invocation=None):
    active = invocation or active_invocation(runtime)
    human = human or Human()
    gate = ApprovalOrchestrator(human)
    token = set_tool_context(ToolExecutionContext.from_strings(
        workspace_root=str(runtime.workspace_root), session_id="own", task_id="task",
        orchestrator=gate, skill_invocation=active))
    sink = SnapshotEvidenceService(lambda: runtime, bus())
    owner, registry, _, _, requests = compose(answer or {
        "assessment": "success", "rationale": "Observed relation in the selected live view",
        "evidence_ids": ["scene"]}, task="evaluation", processing_location="local")
    registry.bind_runtime(settings=runtime, model_approval_gate=gate)
    try:
        reference = await sink.retain_snapshot(snapshot(), workcell="node/cell", started_at=time.monotonic())
        manager = cache(runtime)
        episode = session_artifact(manager, runtime.workspace_root, "own", "episode.json", b'{"task":"task"}')
        data = {"episode_ref": episode.entry_id, "outcome_summary": "Inspect the current relation",
            "rubric": CONDITION, "evidence": [{"id": "scene", "description": SUBJECT}],
            "postcondition": {"condition": CONDITION, "subject": SUBJECT}}
        entry = manager.resolve_session_entry(reference.artifact_id,
            workspace_id=active_invocation(runtime).scope.workspace_id, session_id="own", max_bytes=1048576)
        yield active, registry, requests, human, data, {"scene": reference.artifact_id}, entry
    finally:
        reset_tool_context(token)
        await owner.aclose()
        await sink.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("assessment,status", [("success", "satisfied"), ("failure", "violated"), ("uncertain", "unknown")])
async def test_live_evaluation_reaches_typed_ledger_without_native_authority(settings, assessment, status):
    answer = {"assessment": assessment, "rationale": "Relation assessed from the view", "evidence_ids": ["scene"]}
    async with evaluation_environment(settings, answer=answer) as (active, registry, requests, human, data, artifacts, entry):
        ledger = ToolExecutionLedger()
        pending, _ = ledger.reserve(session_id="own", turn_id="task", command_id="cmd", tool_call_id="call",
            tool_name="model_query", arguments=data, policy="read_only", skill_invocation=active)
        result = await registry.tool_handlers["model_query"]("specialist", data, artifacts)
        assert result["ok"], result
        check, = result["skill_postconditions"]
        assert isinstance(check, PostconditionEvidence)
        assert check.condition == CONDITION and check.subject == SUBJECT
        assert check.status == status and check.basis == "model_assessed"
        assert check.evidence_refs == (entry.entry_id,)
        assert check.observed_at < pending.created_at
        completed = ledger.complete(pending, result)
        json.dumps(completed.result)
        outcome = assemble_skill_outcome(active, (completed,), "completed")
        assert outcome.task_status == status and not outcome.verified_success
        # Session-local retention is policy-allowed; only the evidence transfer asks for consent.
        assert [request.action.kind for request in human.requests] == ["network.fetch"]
        assert len(requests) == 1 and result["provenance"]["contract_revision"] == "advisory.v2"


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["condition", "rubric", "profile", "workspace", "session", "task", "no_invocation"])
async def test_binding_refused_before_destination_consent_or_inference(settings, fault):
    active = active_invocation(settings)
    if fault in {"profile", "workspace", "session"}:
        active = replace(active, scope=replace(active.scope, **{fault + "_id": "foreign"}))
    if fault == "task":
        active = replace(active, task_id="foreign")
    async with evaluation_environment(settings, invocation=active) as (_, registry, requests, human, data, artifacts, _):
        if fault == "condition":
            data["postcondition"]["condition"] = data["rubric"] = "Another relation"
        if fault == "rubric":
            data["rubric"] = "All task conditions, including uninspected ones"
        token = None
        if fault == "no_invocation":
            token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(settings.workspace_root),
                session_id="own", task_id="task", orchestrator=ApprovalOrchestrator(human)))
        try:
            result = await registry.tool_handlers["model_query"]("specialist", data, artifacts)
            assert not result["ok"] and result["failure_code"] == "model_invalid_request", result
            assert not requests and not human.requests
        finally:
            reset_tool_context(token)


@pytest.mark.asyncio
async def test_bound_question_is_frozen_across_consent(settings):
    class EditingHuman(Human):
        async def request_approval(self, request):
            if request.action.kind == "network.fetch":
                data["postcondition"]["subject"] = "unrelated object"
                data["postcondition"]["condition"] = "unrelated condition"
            return await super().request_approval(request)

    async with evaluation_environment(settings, human=EditingHuman()) as (_, registry, _, _, data, artifacts, _):
        result = await registry.tool_handlers["model_query"]("specialist", data, artifacts)
        assert result["ok"], result
        check, = result["skill_postconditions"]
        assert check.subject == SUBJECT and check.condition == CONDITION


@pytest.mark.asyncio
async def test_batch_checks_are_flat_and_survive_ordinary_ledger_serialization(settings):
    async with evaluation_environment(settings) as (active, registry, requests, _, data, artifacts, _):
        result = await registry.tool_handlers["model_query_batch"]("specialist", [
            {"id": name, "input": data, "artifacts": artifacts} for name in ("first", "second")])
        assert result["ok"], result
        assert len(result["skill_postconditions"]) == 2 and len(requests) == 2
        assert all("skill_postconditions" not in value for value in result["results"].values())
        ledger = ToolExecutionLedger()
        pending, _ = ledger.reserve(session_id="own", turn_id="task", command_id="cmd", tool_call_id="call",
            tool_name="model_query_batch", arguments={}, policy="read_only", skill_invocation=active)
        completed = ledger.complete(pending, result)
        json.dumps(completed.result)
        assert len(completed.postcondition_evidence) == 2
        assert not assemble_skill_outcome(active, (completed,), "completed").verified_success


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["historical", "future", "before_invocation", "missing_capture", "bad_capture",
    "bad_record", "bad_value", "wrong_digest", "expired", "missing_expiry", "foreign_source", "historical_ref"])
async def test_invalid_provenance_cannot_create_task_evidence(settings, fault):
    async with evaluation_environment(settings) as (active, _, _, _, data, _, entry):
        metadata = json.loads(json.dumps(entry.metadata))
        value = metadata["record"]["value"]
        if fault == "historical":
            value["historical"] = True
        if fault == "future":
            value["observed_at"] = time.time() + 60
        if fault == "before_invocation":
            value["observed_at"] = active.started_at - 1
        if fault == "missing_capture":
            value.pop("capture_id")
        if fault == "bad_capture":
            value["capture_id"] = []
        if fault == "bad_record":
            metadata["record"] = []
        if fault == "bad_value":
            metadata["record"]["value"] = []
        if fault == "wrong_digest":
            value["content_hash"] = "another-digest"
        entry = replace(entry, metadata=metadata)
        if fault == "expired":
            entry = replace(entry, expires_at=time.time() - 1)
        if fault == "missing_expiry":
            entry = replace(entry, expires_at=None)
        if fault == "foreign_source":
            entry = replace(entry, source="uploaded_media")
        if fault == "historical_ref":
            active = replace(active, evidence_refs=(entry.entry_id,))
        assert ModelTools._evaluation_postconditions(active, data, {"result": {
            "assessment": "success", "rationale": "Model claimed success", "evidence_ids": ["scene"]}},
            [("scene", entry)]) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("selected", [[], ["text-only"], ["invented"]])
async def test_only_selected_admitted_visual_evidence_can_support_check(settings, selected):
    answer = {"assessment": "success", "rationale": "Model claimed success", "evidence_ids": selected}
    async with evaluation_environment(settings, answer=answer) as (_, registry, _, _, data, artifacts, _):
        data["evidence"].append({"id": "text-only", "description": "Executing agent said done"})
        result = await registry.tool_handlers["model_query"]("specialist", data, artifacts)
        if selected == ["invented"]:
            assert not result["ok"] and result["failure_code"] == "model_invalid_output"
        else:
            assert result["ok"] and result["skill_postconditions"] == ()


@pytest.mark.asyncio
async def test_unbound_teacher_evaluation_remains_compatible(settings):
    async with evaluation_environment(settings) as (_, registry, _, _, data, artifacts, _):
        data.pop("postcondition")
        result = await registry.tool_handlers["model_query"]("specialist", data, artifacts)
        assert result["ok"] and "skill_postconditions" not in result
