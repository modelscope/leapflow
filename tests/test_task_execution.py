# Copyright (c) Alibaba, Inc. and its affiliates.
"""Video-only request contracts and real engine delivery, without physical transfer claims.

The helper's selection, rendering and request invariants share fixtures here;
existing activation/media suites retain their ordinary workflow coverage.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import time
from copy import deepcopy
from dataclasses import asdict, replace

import pytest
from PIL import Image

from test_agent_execution import _OwnedCaptureLLM, _owned_engine
from test_media_analysis import composition, finite_import  # noqa: F401 - real publication fixtures
from test_task_contract import example_task
from test_skill_tools import rigs as native_rigs  # noqa: F401 - real node/host fixture
from leapflow.domain.demonstration import DemonstrationTransition, EvidenceClaim, SourceInterval
from leapflow.domain.events import RecordScope
from leapflow.domain.skill_types import SkillInvocation
from leapflow.domain.task import (
    CapabilityAdvice, CapabilitySnapshot, ReferenceTrajectory, ReferenceTransition,
    TaskReference, TaskRequirement, TaskSource,
)
from leapflow.engine.context.context_compressor import CompressorConfig, ContextCompressor
from leapflow.learning.document import SkillDocument
from leapflow.learning.media_source import MediaImportLimits, MediaSourceError
from leapflow.learning.task_artifact import project_task
from leapflow.learning.task_execution import (
    EvidenceReason, ExecutionView, HistoricalPacket, ReferenceSelection, TASK_BASELINE, TASK_CONTEXT,
    TASK_LIVE, TASK_OMITTED, TASK_VIEW, acquire_references, ordered_stages, prepare_history,
    prepare_view, presentation_status, reference_authority, render_packet, returned_live_image,
    select_references, stage_references, video_task, visible_tool_images,
)
from leapflow.llm.base import LLMChatResponse, ToolCallInfo
from leapflow.llm.vision_capability import VisionCapability, VisionVerdictStore
from leapflow.plugins import ToolPluginRegistry
from leapflow.plugins.protocol import ToolMetadata
from leapflow.skills.index import SkillIndex
from leapflow.skills.injector import SkillInjector
from leapflow.storage.skill_docs import SkillDocStore

pytestmark = pytest.mark.component


def image_bytes(color="blue"):
    output = io.BytesIO()
    Image.new("RGB", (160, 120), color).save(output, "PNG")
    return output.getvalue()


def semantic_task():
    task = example_task()
    references = tuple(TaskReference(f"r{i}", "one" if i < 2 or i > 3 else "two",
        hashlib.sha256(image_bytes()).hexdigest(), "image", SourceInterval(pts, pts))
        for i, pts in enumerate((100, 120, 0, 1, 140, 150)))
    transitions = tuple(ReferenceTransition("two" if i == 1 else "one", DemonstrationTransition(
        f"t{i}", SourceInterval(references[i * 2].interval.start_s, references[i * 2 + 1].interval.start_s), (),
        (EvidenceClaim("Initial scene" if i == 0 else "Carried subject", "observed", (f"r{i * 2}",)),),
        (EvidenceClaim("Initial scene" if i == 2 else "Displayed subject" if i == 1 else "Carried subject",
            "observed", (f"r{i * 2 + 1}",)),),
        EvidenceClaim("Actor establishes the required relation", "inferred", (f"r{i * 2}",)),
        EvidenceClaim("Required relation established", "observed", (f"r{i * 2 + 1}",)),
        ordering_after=("t0",) if i == 2 else (), uncertainties=("Contact force unknown",),
        evidence_refs=(f"r{i * 2}", f"r{i * 2 + 1}"))) for i in range(3))
    clauses = tuple(replace(clause, support="supported", claim=EvidenceClaim(clause.text, "observed", (f"r{i * 2 + 1}",)))
        for i, clause in enumerate(task.goal_validation.clauses))
    return replace(task, references=references,
        sources=(TaskSource("one", "1" * 64, SourceInterval(0, 200), (SourceInterval(0, 200),), ()),
                 TaskSource("two", "2" * 64, SourceInterval(0, 2), (SourceInterval(0, 2),), ())),
        subtasks=tuple(replace(node, transition_ids=(f"t{i}",), procedure=(node.intent,),
            evidence_refs=(f"r{i * 2}", f"r{i * 2 + 1}")) for i, node in enumerate(task.subtasks)),
        goal_validation=replace(task.goal_validation, status="supported", clauses=clauses),
        reference_trajectory=ReferenceTrajectory(transitions=transitions))


def advisory_task():
    """Frozen publication advice deliberately disagrees with eligible native alternatives."""
    task = semantic_task()
    advice = tuple(CapabilityAdvice(f"t{i % 3}", status,
        chain=("perceive.locate", "grasp.cycle"), prerequisites=("record:grasp.qualification",),
        gaps=("OPTIONAL_BRANCH_GAP",)) for i, status in enumerate(
            ("blocked", "unresolved", "adaptation_required", "matched")))
    return replace(task, capability_snapshot=CapabilitySnapshot(advice))


def invocation(task=None, *, scope=RecordScope("p", "w", "s")):
    task = task or semantic_task()
    return SkillInvocation("inv", "turn", scope, task.skill_id, "video-task", task.revision, "doc-digest",
        parameters_json='{"subject":"current object"}', evidence_refs=("trajectory:media-owned",),
        task_contract_json=task.canonical_bytes().decode(), task_digest=task.content_digest())


class ReaderBoundary:
    """Scoped evidence I/O boundary; production selection/loop/rendering stay real."""
    def __init__(self, *, failure=None, delay=0):
        self.calls = []
        self.contexts = []
        self.failure = failure
        self.delay = delay
        self.entered = asyncio.Event()
        self.cancelled = False

    async def verify_task_reference(self, task, entry, *, scope):
        raise AssertionError("Retrieval must not fabricate a checkpoint verification")

    async def read_task_references(self, task, **arguments):
        from leapflow.tools.execution_context import current_tool_context
        self.calls.append(arguments)
        self.contexts.append(current_tool_context())
        self.entered.set()
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        if self.failure:
            raise self.failure
        refs = {ref.ref_id: ref for ref in task.references}
        frame = image_bytes()
        return tuple({"ref_id": ref, "historical": True, "source_alias": refs[ref].source_alias,
            "source_pts": asdict(refs[ref].interval), "task_digest": task.content_digest(),
            "sha256": refs[ref].sha256, "_frame": frame, "size_bytes": len(frame),
            "monotonic_deadline": time.monotonic() + 60} for ref in arguments["reference_ids"])


def live_result(frame="live-1", *, color="red"):
    return {"ok": True, "observation": True, "side_effect_state": "none", "result": {
        "frame": frame, "capture_id": "capture-" + frame, "camera": "camera", "observed_at": 123.0,
        "valid_for_s": 60.0, "validity_timebase": "node_remaining_duration", "width": 160, "height": 120,
        "tiles": [{"camera": "camera", "x": 0, "y": 0, "width": 160, "height": 120}]},
        "_attachments": [{"mime": "image/png", "data": base64.b64encode(image_bytes(color)).decode()}]}


def live_image(active=None):
    active = active or invocation()
    result = live_result()
    return returned_live_image(active, scope=active.scope, call_id="snap", result=result,
        images=result["_attachments"], started_mono=time.monotonic())


def packet_view():
    active = invocation()
    selection = select_references(semantic_task())
    return ExecutionView(active, semantic_task(), packet=HistoricalPacket(selection,
        references_json='[{"ref_id":"r1","historical":true}]', sheet_url="data:image/png;base64," +
        base64.b64encode(image_bytes()).decode(), deadline=time.monotonic() + 60))


def packet_text(messages):
    message = next(message for message in messages if message.get(TASK_CONTEXT))
    content = message["content"]
    return json.loads(content[0]["text"] if isinstance(content, list) else content)


def test_frozen_projection_preserves_effect_order_uncertainty_and_intermediate_goal():
    task = semantic_task()
    view = ExecutionView(invocation(task), task, suggested="display")
    text = json.loads(view.compact(max_chars=32000))
    assert [item["id"] for item in text["stages"]] == ["pick", "display", "return"]
    assert [item["clause_id"] for item in text["goal_validation"]["clauses"]] == ["pick", "display", "return"]
    assert text["bindings"] == {"subject": "current object"}
    assert text["advisory_phase"] == "unverified" and text["explicit_stage"] == ""
    assert text["historical_transitions"][0]["transition"]["action"]["basis"] == "inferred"
    assert "Contact force unknown" in str(text)
    assert text["conditions"] == [asdict(item) for item in task.conditions]
    assert json.loads(view.compact(max_chars=200))["context_omitted"] == TASK_OMITTED
    assert video_task(view.invocation) == task
    assert video_task(replace(view.invocation, evidence_refs=("trajectory:ordinary-learned",))) is None
    assert task.canonical_bytes() == view.invocation.task_contract_json.encode()


@pytest.mark.parametrize("max_chars", [32000, 8000, 6000])
def test_historical_readiness_stays_in_artifact_without_dropping_obligations(max_chars):
    task = advisory_task()
    requirement = TaskRequirement("measured", "Required measured outcome", "constraint", task.task_id,
        EvidenceClaim("Required measured outcome", "unknown"))
    task = replace(task, requirements=(requirement,),
        conditions=(replace(task.conditions[0], mandatory=True, metric_required=True), *task.conditions[1:]))
    active = invocation(task)
    before = task.canonical_bytes()
    view = ExecutionView(active, task)
    prepared = prepare_view([], view, live=None, keep=0, sees_images=False, authorized=True, max_chars=max_chars)
    for _ in range(2):
        content = packet_text(prepared)
        assert "capability_snapshot" not in content and "OPTIONAL_BRANCH_GAP" not in str(prepared)
        assert "audit-only" in content["guidance"] and "native admission" in content["guidance"]
        assert content["requirements"] == json.loads(json.dumps([asdict(requirement)]))
        assert content["conditions"][0]["mandatory"] and content["conditions"][0]["metric_required"]
        assert [stage["id"] for stage in content["stages"]] == ["pick", "display", "return"]
        assert content["task_digest"] == active.task_digest
        prepared = prepare_view(prepared, view, live=None, keep=0, sees_images=False, authorized=True, max_chars=max_chars)
    assert task.canonical_bytes() == before == active.task_contract_json.encode()
    assert video_task(active).capability_snapshot == task.capability_snapshot


def test_selection_uses_owning_stage_and_source_qualified_pts():
    task = semantic_task()
    selection = select_references(task)
    assert selection.focus == "pick" and len(selection.references) == 4
    assert ("display", "r3") in selection.references and ("return", "r5") in selection.references
    assert selection.references[:2] == (("pick", "r0"), ("pick", "r1"))
    assert select_references(task, explicit="return", suggested="display").focus == "return"
    # A low PTS from an unrelated video never moves the display before the pick.
    assert [node.subtask_id for node in ordered_stages(task)] == ["pick", "display", "return"]
    combined = replace(task.subtasks[0], transition_ids=("t0", "t1"), evidence_refs=())
    assert stage_references(task, combined) == ("r0", "r1", "r2", "r3")
    missing = select_references(replace(task, goal_validation=replace(task.goal_validation,
        status="unassessed", clauses=tuple(replace(clause, support="unassessed",
            claim=EvidenceClaim(clause.text, "unknown", ()))
            for clause in task.goal_validation.clauses))))
    assert len(missing.gaps) == 3
    assert reference_authority([ToolMetadata("renamed", "Read references", {}, lambda: None,
        provides_capabilities=("learning.task_reference",)).to_openai_schema()]) == ("renamed",)
    assert reference_authority([{"function": {"name": "skill_reference"}}]) == ()


@pytest.mark.asyncio
async def test_combined_acquisition_bounds_ownership_deadline_and_render_identity():
    task = semantic_task()
    active = invocation(task)
    reader = ReaderBoundary()
    limits = MediaImportLimits()
    selection = select_references(task)
    rows = await acquire_references(reader, task, active, selection, limits=limits)
    assert [call["subtask_id"] for call in reader.calls] == ["pick", "display", "return"]
    assert all(call["scope"] == active.scope and call["trajectory_refs"] == ("media-owned",) for call in reader.calls)
    assert sum(len(call["reference_ids"]) for call in reader.calls) == 4
    assert reader.calls[1]["max_bytes"] < reader.calls[0]["max_bytes"]
    packet = render_packet(selection, rows, limits=limits)
    assert packet.sheet_url and packet.deadline == min(row["monotonic_deadline"] for row in rows)
    assert "_frame" not in packet.references_json and "monotonic_deadline" not in packet.references_json
    with Image.open(io.BytesIO(base64.b64decode(packet.sheet_url.split(",", 1)[1]))) as sheet:
        assert sheet.size == (1024, 1024)
    assert len(base64.b64decode(packet.sheet_url.split(",", 1)[1])) <= limits.max_frame_bytes
    assert [row["ref_id"] for row in json.loads(packet.references_json)] == ["r0", "r1", "r3", "r5"]
    slow = ReaderBoundary(delay=.025)
    with pytest.raises(TimeoutError):
        await acquire_references(slow, task, active, selection,
            limits=replace(limits, acquisition_timeout_s=.04))
    assert len(slow.calls) == 2 and slow.cancelled
    with pytest.raises(MediaSourceError):
        await acquire_references(reader, task, active, selection, limits=limits, max_bytes=1)
    with pytest.raises(MediaSourceError):
        await acquire_references(reader, task, active, ReferenceSelection("pick", (("pick", "r0"),) * 5), limits=limits)


@pytest.mark.parametrize("keep", [0, 1, 2, 3])
@pytest.mark.parametrize("sees_images", [False, True])
def test_request_image_cap_idempotence_and_live_priority(keep, sees_images):
    view = packet_view()
    live = live_image(view.invocation)
    raw = [{"role": "system", "content": "stable"}, {"role": "user", "content": "task"}]
    before = deepcopy(raw)
    deadline = view.packet.deadline
    prepared = prepare_view(raw, view, live=live, keep=keep, sees_images=sees_images,
        authorized=True, max_chars=32000)
    urls = visible_tool_images(prepared)
    assert len(urls) <= keep and raw == before
    assert (live.url in urls) is (sees_images and keep > 0)
    assert (view.packet.sheet_url in urls) is (sees_images and keep >= 2)
    text = packet_text(prepared)
    assert [item["clause_id"] for item in text["goal_validation"]["clauses"]] == ["pick", "display", "return"]
    assert len([message for message in prepare_view(prepared, view, live=live, keep=keep,
        sees_images=sees_images, authorized=True, max_chars=32000) if message.get(TASK_CONTEXT)]) == 1
    assert view.packet.deadline == deadline


def test_requested_detail_other_purpose_images_and_dynamic_cap_keep_priority():
    view = packet_view()
    live = live_image()
    images = [{"role": "user", "_tool_attachment": True, "content": [
        {"type": "image_url", "image_url": {"url": "explicit-detail"}},
        {"type": "input_image", "image_url": "requested-other-purpose"}]}]
    before = deepcopy(images)
    for keep in (0, 1, 2):
        prepared = prepare_view(images, view, live=live, keep=keep, sees_images=True,
            authorized=True, max_chars=32000)
        assert len(visible_tool_images(prepared)) == keep
        assert not presentation_status(prepared, view, live)["historical_sheet_visible"]
    assert images == before
    # One spare slot restores the applicable live view before automatic history.
    prepared = prepare_view(images[:0] + [{**images[0], "content": images[0]["content"][:1]}],
        view, live=live, keep=2, sees_images=True, authorized=True, max_chars=32000)
    assert visible_tool_images(prepared) == ("explicit-detail", live.url)


@pytest.mark.parametrize("invalid", ["scope", "multiple", "unpaired", "stale", "timebase", "hash", "refused", "metadata"])
def test_live_pairing_requires_exact_same_call_metadata(invalid):
    active = invocation()
    result = live_result()
    images = result["_attachments"]
    scope = active.scope
    if invalid == "scope":
        scope = RecordScope("p", "foreign", "s")
    elif invalid == "multiple":
        images = images * 2
    elif invalid == "unpaired":
        result["result"].pop("capture_id")
    elif invalid == "stale":
        result["result"]["valid_for_s"] = 0
    elif invalid == "timebase":
        result["result"]["validity_timebase"] = "node_monotonic"
    elif invalid == "metadata":
        result["evidence"] = "unqualified"
    elif invalid == "hash":
        result["evidence"] = {"status": "retained", "frame": "live-1", "capture_id": "capture-live-1",
            "observed_at": 123.0, "content_hash": "different"}
    else:
        result["attachments_refused"] = 1
    assert returned_live_image(active, scope=scope, call_id="snap", result=result,
        images=images, started_mono=time.monotonic()) is None


def test_mosaic_exact_bytes_mapping_expiration_and_original_baseline():
    view = packet_view()
    live = live_image()
    metadata = json.loads(live.metadata_json)
    assert metadata["tiles"] == live_result()["result"]["tiles"]
    baseline = live.metadata_json
    later = replace(live, metadata_json=json.dumps({**metadata, "frame": "later"}), url="later-image")
    prepared = prepare_view([], view, live=later, baseline=baseline, keep=2, sees_images=True,
        authorized=True, max_chars=32000)
    assert packet_text(prepared)["presentation"]["initial_baseline"]["frame"] == "live-1"
    assert later.url in visible_tool_images(prepared)
    expired = replace(view, packet=replace(view.packet, deadline=time.monotonic() - 1))
    prepared = prepare_view([], expired, live=replace(live, deadline=time.monotonic() - 1),
        keep=2, sees_images=True, authorized=True, max_chars=32000)
    assert not visible_tool_images(prepared)
    assert "stale/unpaired/missing/omitted" in str(prepared)


@pytest.mark.asyncio
@pytest.mark.parametrize("keep_recent", [0, 1, 4])
async def test_forced_compression_never_freezes_or_archives_generated_context(keep_recent):
    summarized, archived = [], []
    async def summarize(prompt):
        summarized.append(prompt)
        return "summary of ordinary context"
    async def archive(messages):
        archived.extend(deepcopy(messages))
    compressor = ContextCompressor(CompressorConfig(token_budget=100,
        enabled_stages=["summarize", "archive", "drop"], summarize_keep_recent=keep_recent,
        summarize_fn=summarize, archive_keep_recent=keep_recent, archive_fn=archive))
    frozen = {"role": "system", "content": "frozen", "_compressed_summary": True}
    raw = [{"role": "system", "content": "stable"}, frozen] + [
        {"role": "user", "content": f"ordinary {i}"} for i in range(12)]
    packet = {"role": "user", "content": "generated-private-task-bytes", TASK_CONTEXT: True, "_volatile_context": True}
    prepared = compressor.force_compress([*raw, packet])
    await asyncio.sleep(0)
    assert packet not in prepared and "generated-private-task-bytes" not in str(summarized + archived + prepared)
    assert frozen in prepared and frozen == {"role": "system", "content": "frozen", "_compressed_summary": True}
    assert "projection-retirement" in compressor.last_trace.stages_applied
    assert all(message in prepared for message in raw)
    assert not summarized and not archived
    assert compressor.last_trace.decision_reason == "canonical-compaction-required"


class ObservationPlugin:
    plugin_id = "task-context-fixture"
    category = "hardware"
    dependencies = []

    def __init__(self):
        self.calls = []
        self.response = None

    def bind_runtime(self, **deps):
        pass

    async def snapshot(self, **arguments):
        from leapflow.tools.execution_context import current_tool_context
        self.calls.append(arguments)
        instruction = json.loads(current_tool_context().skill_invocation.parameters_json).get("instruction", "")
        return self.response if self.response is not None else live_result(instruction or "live-1")

    async def forbidden_reference(self, **arguments):
        raise AssertionError("Automatic enrichment must not dispatch a reference tool")

    async def activate_child(self, **arguments):
        from leapflow.tools.execution_context import current_tool_context
        return dict(await current_tool_context().tool_invoker.invoke("skill_activate",
            {"name": "video-task"}, call_id="activate"))

    @property
    def tools(self):
        return [ToolMetadata("snapshot_port", "Inspect a declared current scene", {"type": "object",
            "properties": {"task_subtask_id": {"type": "string"}}}, self.snapshot,
            x_leapflow={"category": "hardware", "risk_level": "low"}, execution_policy="read_only"),
            ToolMetadata("reference_port", "Read task references", {"type": "object"}, self.forbidden_reference,
                x_leapflow={"category": "learning", "risk_level": "low"}, execution_policy="read_only",
                provides_capabilities=("learning.task_reference",)),
            ToolMetadata("activate_recipe", "Activate a reviewed document as a child", {"type": "object"},
                self.activate_child, x_leapflow={"child_tools": ["skill_activate"], "risk_level": "low"},
                execution_policy="read_only")]


class RequestCaptureLLM(_OwnedCaptureLLM):
    on_request = None

    async def achat(self, messages, **kwargs):
        response = await super().achat(messages, **kwargs)
        if self.on_request:
            await self.on_request(len(self.calls))
        return response

    async def achat_stream(self, messages, **kwargs):
        response = await self.achat(messages, **kwargs)
        yield response.content


@pytest.fixture
def video_engine(tmp_path, monkeypatch):
    task = advisory_task()
    store = SkillDocStore(tmp_path / "skills")
    doc = project_task(SkillDocument("video-task", "Task", metadata={"provenance": {"trajectory_id": "media-owned"}}), task)
    store.save(doc, task_content=task.canonical_bytes())
    index = SkillIndex(store.skills_dir)
    plugin = ObservationPlugin()
    plugins = ToolPluginRegistry()
    plugins.discover_builtin()
    plugins.register(plugin)
    plugins.assemble()
    monkeypatch.setattr("leapflow.plugins._registry", plugins)
    reader = ReaderBoundary()
    llm = RequestCaptureLLM([
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="describe", name="tool_describe", arguments={"tool_name": "snapshot_port"})]),
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="snap", name="snapshot_port", arguments={"task_subtask_id": "pick"})]),
        "Observed the current scene; task outcomes are unknown",
    ])
    engine, semantic = _owned_engine(tmp_path, llm, skill_index=index,
        skill_injector=SkillInjector(store.skills_dir, index=index), task_evidence_reader=reader)
    engine._settings = replace(engine._settings, hardware_share_frames=True, llm_supports_vision="true")
    engine.set_vision_capability(VisionCapability(store=VisionVerdictStore(None), mode="true"))
    yield engine, llm, reader, plugin
    semantic.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("native", [False, True])
async def test_actual_provider_requests_deliver_history_and_live_without_extra_calls(video_engine, streaming, native):
    engine, llm, reader, plugin = video_engine
    engine._settings = replace(engine._settings, native_tool_calling_enabled=native)
    if not native:
        llm._replies = [
            '<tool_call>{"name":"tool_describe","arguments":{"tool_name":"snapshot_port"}}</tool_call>',
            '<tool_call>{"name":"snapshot_port","arguments":{"task_subtask_id":"pick"}}</tool_call>',
            "Observed the current scene; task outcomes are unknown"]
    try:
        if streaming:
            await anext_events(engine.run_stream("/video-task initial-scene"))
        else:
            await engine.run("/video-task initial-scene")
        assert len(llm.calls) == 3 and len(plugin.calls) == 1
        for request in llm.calls:
            assert "capability_snapshot" not in packet_text(request)
            assert "OPTIONAL_BRANCH_GAP" not in str(request)
            notice, = [m for m in request if str(m.get("content", "")).startswith("## Current task reporting evidence")]
            facts = json.loads(notice["content"].splitlines()[1])
            assert notice.get("_volatile_context") and facts["unattempted_stages"] == 3
            assert facts["verified_success_if_completed_now"] is False
        assert engine._last_turn_outcome.skill_invocation.task_contract_json == advisory_task().canonical_bytes().decode()
        assert len(reader.calls) == 3  # One packet, cross-stage owning reads, not one packet each round.
        assert len(visible_tool_images(llm.calls[-1])) == 2
        text = packet_text(llm.calls[-1])
        assert text["presentation"]["historical_sheet"] == "shown"
        assert text["presentation"]["live_image"] == "shown"
        assert text["presentation"]["initial_baseline"]["frame"] == "initial-scene"
        assert [clause["clause_id"] for clause in text["goal_validation"]["clauses"]] == ["pick", "display", "return"]
        assert not engine._last_turn_outcome.skill_outcome.verified_success
        assert not any(row.tool_name == "reference_port" for row in engine._last_turn_outcome.executions)
        assert all(not message.get(TASK_CONTEXT) for message in engine._completed_history)
        assert "data:image" not in engine._last_turn_outcome.context_json
        assert not any(key in engine._active_frame.metadata for key in (TASK_VIEW, TASK_LIVE, TASK_BASELINE))
        before = len(reader.calls)
        llm._replies = ["unrelated answer"]
        llm._call_count = 0
        await engine.run("An unrelated ordinary question")
        assert len(reader.calls) == before and not any(message.get(TASK_CONTEXT) for message in llm.calls[-1])
        assert engine._skill_dispatcher.execution_catalog() == []
    finally:
        await engine.drain_background()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_provider_selected_native_alternative_uses_ordinary_governance(
    video_engine, native_rigs, tmp_path, streaming,  # noqa: F811 - imported pytest fixture
):
    """Script only the provider boundary; real host/node plans and permits remain authoritative."""
    from leapflow.hardware.skill_tools import build_skill_tools
    from leapflow.hardware.skills.builtin.scene import skills as scene_skills
    from leapflow.hardware.skills.builtin.sequence import skills as sequence_skills
    from leapflow.plugins import get_registry
    from leapflow.security.orchestrator import ApprovalOrchestrator
    from test_model_tools import Human
    from test_scene_sequence import CUP, NO_LOCATOR_YAML, PICK, _top_box
    from test_skill_tools import QUALIFIED, WRITE_MODE_PERMIT_REQUIRED
    from tests._harness.skill_stubs import TABLE_Z, WORKCELL_ID, perception_registry

    _, _, reader, _ = video_engine
    devices = perception_registry(tmp_path / "sensors.duckdb", (CUP,)).devices
    human = Human()
    rig = native_rigs(tmp_path / "native", cell=NO_LOCATOR_YAML, devices=devices,
        node_skills=(*scene_skills(), *sequence_skills()), share_frames=True,
        write_mode=WRITE_MODE_PERMIT_REQUIRED, gate=ApprovalOrchestrator(human), object_width_mm=CUP.width)
    rig.nodes[0].registry.calibrate_perception()
    assert rig.nodes[0].registry.calibration_store.latest(WORKCELL_ID, "grasp.qualification") is None

    class NativePlugin(ObservationPlugin):
        @property
        def tools(self):
            return [*super().tools, *build_skill_tools(rig.service)]

    plugins = get_registry()
    plugins.unregister_plugin("task-context-fixture")
    plugin = NativePlugin()
    plugins.register(plugin)
    plugins.publish_plugin_tools(plugin)
    assert {"hw_skill_list", "hw_skill_run"} <= plugins.tool_handlers.keys()

    def call(identity, name, arguments):
        return LLMChatResponse(content="", tool_calls=[ToolCallInfo(id=identity, name=name, arguments=arguments)])

    class NativeProvider(RequestCaptureLLM):
        async def achat(self, messages, **kwargs):
            number = len(self.calls)
            if number in (4, 5, 6, 7):
                previous = json.loads(next(m["content"] for m in reversed(messages) if m["role"] == "tool"))
                assert previous["ok"], previous
                arguments = {"workcell": QUALIFIED, "task_subtask_id": "pick"}
                if number == 4:
                    arguments.update(skill="perceive.lift", args={"frame": previous["result"]["frame"],
                        "capture_id": previous["result"]["capture_id"],
                        "targets": [{"label": "cup", "box": _top_box(CUP, TABLE_Z + CUP.height)}]})
                elif number == 5:
                    arguments.update(skill="grasp.propose", args={"object": previous["result"]["objects"][0]["object_id"]})
                elif number == 6:
                    grasp = previous["result"]["grasps"][0]["grasp_id"]
                    steps = [{**step, "ref": step["ref"].replace("g1", grasp)} for step in PICK]
                    arguments.update(skill="motion.sequence", args={"steps": steps}, dry_run=True)
                else:
                    assert previous.get("dry_run") and not human.requests and not rig.sim.batches, previous
                    arguments.update(skill="motion.sequence", args=previous["plan"]["args"],
                        approved_plan=previous["plan"])
                self._replies[number] = call("native-" + str(number), "hw_skill_run", arguments)
            return await super().achat(messages, **kwargs)

    llm = NativeProvider([
        call("describe-list", "tool_describe", {"tool_name": "hw_skill_list"}),
        call("list", "hw_skill_list", {}),
        call("describe-run", "tool_describe", {"tool_name": "hw_skill_run"}),
        call("snapshot", "hw_skill_run", {"workcell": QUALIFIED,
            "skill": "perceive.snapshot", "task_subtask_id": "pick", "args": {}}),
        *["pending provider response"] * 4,
        "Native movement completed; display, return and measured task outcomes remain unverified",
    ])
    index = SkillIndex(tmp_path / "skills")
    engine, semantic = _owned_engine(tmp_path / "provider-native", llm, skill_index=index,
        skill_injector=SkillInjector(tmp_path / "skills", index=index), task_evidence_reader=reader)
    engine.set_tool_result_budget(32000)  # Retain the full native preview through the provider boundary.
    engine._settings = replace(engine._settings, hardware_share_frames=True, llm_supports_vision="true")
    engine.set_vision_capability(VisionCapability(store=VisionVerdictStore(None), mode="true"))
    try:
        if streaming:
            await anext_events(engine.run_stream("/video-task"))
        else:
            await engine.run("/video-task")
        assert len(llm.calls) == 9 and len(reader.calls) == 3
        for request in llm.calls:
            assert "capability_snapshot" not in packet_text(request)
            assert "OPTIONAL_BRANCH_GAP" not in str(request)
        records = engine._last_turn_outcome.executions
        catalog = next(row.result for row in records if row.tool_name == "hw_skill_list")
        entries = {s["skill_id"]: s for s in catalog["workcells"][0]["skills"]}
        assert not entries["perceive.locate"]["available"] and entries["motion.sequence"]["available"]
        assert "perceive.lift" in entries["grasp.propose"]["card"]
        runs = [row.result for row in records if row.tool_name == "hw_skill_run"]
        assert len(runs) == 5 and all(result["ok"] for result in runs)
        assert runs[-1]["side_effect_state"] == "committed" and rig.sim.batches
        assert len(human.requests) == 1
        assert len([row for row in rig.audit.records if row["action"] == "skill_permit"]) == 1
        assert not engine._last_turn_outcome.skill_outcome.verified_success
    finally:
        await engine.drain_background()
        semantic.close()


async def anext_events(events):
    return [event async for event in events]


@pytest.mark.asyncio
@pytest.mark.parametrize("composite", [False, True])
async def test_model_selected_and_composite_child_activation_share_delivery(video_engine, composite):
    engine, llm, reader, _ = video_engine
    name = "activate_recipe" if composite else "skill_activate"
    arguments = {} if composite else {"name": "video-task"}
    llm._replies = [
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="describe-activate", name="tool_describe",
            arguments={"tool_name": name})]),
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="activate", name=name, arguments=arguments)]),
        *llm._replies]
    try:
        await engine.run("Execute the learned video task")
        assert len(llm.calls) == 5 and len(reader.calls) == 3
        assert not any(message.get(TASK_CONTEXT) for message in llm.calls[0])
        assert packet_text(llm.calls[-1])["presentation"]["historical_sheet"] == "shown"
        assert len(visible_tool_images(llm.calls[-1])) == 2
        assert not engine._last_turn_outcome.skill_outcome.verified_success
        if composite:
            child = next(row for row in engine._last_turn_outcome.executions if row.tool_name == "skill_activate")
            assert child.tool_call_id == "activate/activate" and child.result["ok"]
    finally:
        await engine.drain_background()


@pytest.mark.asyncio
async def test_restricted_child_frame_has_no_hidden_reader_admission(video_engine):
    engine, llm, reader, _ = video_engine
    child = engine._build_child_frame("/video-task", depth=1,
        tool_filter=frozenset({"snapshot_port", "tool_describe"}))
    try:
        await engine._run_child_frame(child)
        assert not reader.calls and len(llm.calls) == 3
        assert packet_text(llm.calls[-1])["presentation"]["historical_sheet"] == "omitted"
        assert not any(key in child.metadata for key in (TASK_VIEW, TASK_LIVE, TASK_BASELINE))
        assert engine._active_frame is None
    finally:
        await engine.drain_background()


@pytest.mark.asyncio
@pytest.mark.parametrize("keep", [0, 1, 2])
async def test_actual_provider_image_caps_preserve_whole_task(video_engine, keep):
    engine, llm, reader, _ = video_engine
    engine._settings = replace(engine._settings, agent_tool_images_kept=keep)
    try:
        await engine.run("/video-task")
        assert len(llm.calls) == 3 and len(reader.calls) == 3
        assert len(visible_tool_images(llm.calls[-1])) == keep
        text = packet_text(llm.calls[-1])
        assert [clause["clause_id"] for clause in text["goal_validation"]["clauses"]] == ["pick", "display", "return"]
        assert (text["presentation"]["historical_sheet"] == "shown") is (keep == 2)
    finally:
        await engine.drain_background()


@pytest.mark.asyncio
@pytest.mark.parametrize("revocation", ["sharing", "capability", "qualification"])
async def test_revocation_drops_automatic_images_without_reread(video_engine, revocation):
    engine, llm, reader, _ = video_engine
    async def revoke(number):
        if number != 1:
            return
        if revocation == "sharing":
            engine._settings = replace(engine._settings, hardware_share_frames=False)
        elif revocation == "qualification":
            engine._settings = replace(engine._settings, llm_supports_vision="false")
            engine.set_vision_capability(VisionCapability(store=VisionVerdictStore(None), mode="false"))
        else:
            from leapflow.plugins import get_registry
            get_registry().unregister_plugin("task-context-fixture")
        llm._replies = ["first request", "Task state remains unknown"]
    llm.on_request = revoke
    try:
        await engine.run("/video-task")
        assert len(reader.calls) == 3 and len(llm.calls) == 2
        assert not visible_tool_images(llm.calls[-1])
        assert packet_text(llm.calls[-1])["presentation"]["historical_sheet"] == "omitted"
    finally:
        await engine.drain_background()


@pytest.mark.asyncio
async def test_expired_packet_is_not_renewed_when_prompt_rebuilt(video_engine):
    engine, llm, reader, _ = video_engine
    async def expire(number):
        if number == 1:
            view = engine._active_frame.metadata[TASK_VIEW]
            engine._active_frame.metadata[TASK_VIEW] = replace(view,
                packet=replace(view.packet, deadline=time.monotonic() - 1))
    llm.on_request = expire
    try:
        await engine.run("/video-task")
        assert len(reader.calls) == 3
        text = packet_text(llm.calls[-1])
        assert text["presentation"]["historical_sheet"] == "omitted"
        assert text["presentation"]["live_image"] == "shown"
    finally:
        await engine.drain_background()


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", [False, True])
async def test_request_only_view_survives_cache_paths_and_retires_before_preflight(video_engine, deferred):
    from leapflow.engine.prompt_cache import AnthropicCacheStrategy
    engine, llm, reader, _ = video_engine
    async def check(number):
        if number != 1:
            return
        engine._cache_strategy = AnthropicCacheStrategy()
        raw = [{"role": "system", "content": "stable prefix"}, {"role": "user", "content": "ordinary"}]
        frozen = deepcopy(raw)
        prepared = engine._prompt_assembler._prepare_llm_messages(raw, defer_cache_optimization=deferred)
        assert raw == frozen
        assert packet_text(prepared)["goal_validation"]["clauses"][1]["clause_id"] == "display"
        assert engine._last_context_snapshot["message_tokens"] == engine._context_controller.estimator.estimate_messages(prepared)
        # A genuine preflight overflow must retire, never restore, the generated packet.
        engine._settings = replace(engine._settings, llm_context_length=400)
        engine._compressor = ContextCompressor(CompressorConfig(token_budget=100,
            enabled_stages=["summarize", "drop"], summarize_keep_recent=1, drop_keep_recent=1))
        small = engine._prompt_assembler._prepare_llm_messages(raw, defer_cache_optimization=deferred)
        assert not any(message.get(TASK_CONTEXT) for message in small)
        assert any(message.get("_task_context_omitted") for message in small)
        diagnostic = engine._last_context_snapshot["task_evidence_presentation"]
        assert diagnostic["historical_reason"] == "context_budget_retired"
        assert diagnostic["selection_count"] == 4
        assert diagnostic["acquisition"] == "succeeded" and diagnostic["acquired_count"] == 4
        assert raw == frozen and not visible_tool_images(small)
        llm._replies = ["first", "Task state remains unknown"]
    llm.on_request = check
    try:
        await engine.run("/video-task")
    finally:
        await engine.drain_background()


@pytest.mark.asyncio
async def test_two_workspace_sessions_keep_distinct_live_bytes_and_cancel_independently(video_engine, tmp_path):
    from leapflow.engine.session.session_factory import build_session_engine
    from leapflow.llm.services.telemetry import current_capture
    from leapflow.memory import WorkingMemoryProvider
    base, _, reader, plugin = video_engine
    entered, release = asyncio.Event(), asyncio.Event()
    class SessionCapture(RequestCaptureLLM):
        def __init__(self):
            super().__init__([*base._llm._replies])
            self.requests = {}
            self.counts = {}
        async def achat(self, messages, **kwargs):
            scope = current_capture().scope
            requests = self.requests.setdefault(scope.session_id, [])
            requests.append(deepcopy(messages))
            index = self.counts.get(scope.session_id, 0)
            self.counts[scope.session_id] = index + 1
            if scope.session_id == "session-a" and index == 2:
                entered.set()
                await release.wait()
            reply = self._replies[index]
            return reply if isinstance(reply, LLMChatResponse) else LLMChatResponse(content=reply)
    llm = SessionCapture()
    base._llm = llm
    sessions = [build_session_engine(base, session_id="session-" + name,
        workspace_root=tmp_path / name, working_memory=WorkingMemoryProvider(max_tokens=16000))
        for name in ("a", "b")]
    a, b = sessions
    running = asyncio.create_task(a.run("/video-task private-a"))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        baseline = a._active_frame.metadata[TASK_BASELINE]
        await b.run("/video-task private-b")
        assert a._active_frame.metadata[TASK_BASELINE] == baseline
        for name in ("a", "b"):
            requests = llm.requests["session-" + name]
            text = packet_text(requests[-1])
            assert text["presentation"]["live_identity"]["frame"] == "private-" + name
            assert "private-" + ("b" if name == "a" else "a") not in str(requests)
            assert len(visible_tool_images(requests[-1])) == 2
        assert {call["scope"].session_id for call in reader.calls} == {"session-a", "session-b"}
        assert len(reader.calls) == 6 and len(plugin.calls) == 2
        assert a._task_evidence_reader is b._task_evidence_reader is reader
        assert a._last_context_snapshot is not b._last_context_snapshot
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert a._last_turn_outcome.status == "cancelled" and b._last_turn_outcome.status == "completed"
        assert not any(key in a._active_frame.metadata for key in (TASK_VIEW, TASK_LIVE, TASK_BASELINE))
        resumed = build_session_engine(base, session_id="session-b", resume_session_id="session-b",
            workspace_root=tmp_path / "b", working_memory=WorkingMemoryProvider(max_tokens=16000))
        assert resumed._active_frame is None and resumed._active_skill_invocation is None
        assert base._active_frame is None
    finally:
        release.set()
        await asyncio.gather(running, return_exceptions=True)
        await asyncio.gather(*(engine.drain_background() for engine in sessions))


def test_atomic_omission_reports_actual_visibility_and_is_idempotent():
    view = packet_view()
    arguments = dict(live=live_image(), keep=2, sees_images=True, authorized=True, max_chars=200)
    prepared = prepare_view([], view, **arguments)
    assert not presentation_status(prepared, view, arguments["live"])["context_visible"]
    assert not visible_tool_images(prepared)
    assert sum(bool(message.get("_task_context_omitted")) for message in prepare_view(prepared, view, **arguments)) == 1


@pytest.mark.asyncio
async def test_revocation_during_await_is_recorded_without_reacquisition(video_engine):
    from leapflow.plugins import get_registry
    engine, llm, reader, _ = video_engine
    read = reader.read_task_references
    async def revoke(*args, **kwargs):
        rows = await read(*args, **kwargs)
        if len(reader.calls) == 1:
            get_registry().unregister_plugin("task-context-fixture")
        return rows
    reader.read_task_references = revoke
    llm._replies = ["Task state remains unknown"]
    try:
        await engine.run("/video-task")
        assert len(reader.calls) == 3 and len(llm.calls) == 1
        assert not visible_tool_images(llm.calls[0])
        assert packet_text(llm.calls[0])["historical_failure"]["ok"] is False
    finally:
        await engine.drain_background()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["terminal", "completion", "cancel", "partial", "unknown", "running"])
async def test_ineligible_continuation_never_acquires_new_selection(video_engine, reason, tmp_path):
    engine, llm, reader, _ = video_engine
    async def check(number):
        if number != 1:
            return
        frame = engine._active_frame
        view = frame.metadata[TASK_VIEW]
        frame.metadata[TASK_VIEW] = replace(view, explicit="return", packet=None)
        if reason in {"partial", "unknown", "running"}:
            record, _ = engine._tool_execution_ledger.reserve(session_id=view.invocation.scope.session_id,
                turn_id=view.invocation.task_id, command_id="", tool_call_id="effect", tool_name="declared-effect",
                arguments={"task_subtask_id": "pick"}, policy="external_side_effect", skill_invocation=view.invocation)
            if reason != "running":
                engine._tool_execution_ledger.complete(record, {"ok": False, "side_effect_state": reason})
        if reason == "cancel":
            engine._cancel_requested = True
        if reason == "completion":
            from leapflow.engine.tools.tool_execution import TaskCompletionTracker
            tracker = TaskCompletionTracker()
            for color in ("red", "blue"):
                path = tmp_path / (color + ".png")
                path.write_bytes(image_bytes(color))
                tracker.record(step_id=color, tool_name="screenshot", arguments={},
                    result={"ok": True, "path": str(path), "opened_paths": [str(path)]})
            frame.metadata["_task_completion_tracker"] = tracker
        before = len(reader.calls)
        await engine._skill_dispatcher.prepare_execution_context(engine._skill_dispatcher.execution_catalog(),
                                                                 suppressed=reason == "terminal")
        assert len(reader.calls) == before and frame.metadata[TASK_VIEW].packet is None
        engine._cancel_requested = reason != "completion"
        llm._replies = ["first", "Diagnostic only; outcomes unverified"]
    llm.on_request = check
    try:
        await engine.run("/video-task")
        assert len(reader.calls) == 3
    finally:
        await engine.drain_background()


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True])
async def test_permission_terminal_preserves_no_additional_evidence_work(video_engine, native):
    engine, llm, reader, plugin = video_engine
    engine._settings = replace(engine._settings, native_tool_calling_enabled=native)
    plugin.response = {"ok": False, "failure_class": "authorization", "failure_code": "access_denied",
        "missing_scopes": ["fixture.read"], "scope_relation": "all_required", "scope_source": "authoritative",
        "recoverability": "admin_required", "retryable": False, "blocks_approval": True, "side_effect_state": "none"}
    if not native:
        llm._replies = ['<tool_call>{"name":"tool_describe","arguments":{"tool_name":"snapshot_port"}}</tool_call>',
                        '<tool_call>{"name":"snapshot_port","arguments":{"task_subtask_id":"display"}}</tool_call>']
    try:
        await engine.run("/video-task")
        assert len(llm.calls) == 2 and len(plugin.calls) == 1 and len(reader.calls) == 3
        assert engine._last_turn_outcome.status == "refused"
        assert not any(key in engine._active_frame.metadata for key in (TASK_VIEW, TASK_LIVE, TASK_BASELINE))
    finally:
        await engine.drain_background()


def test_fitting_huge_task_packet_survives_preflight_and_retires_atomically_under_pressure():
    compressor = ContextCompressor(CompressorConfig(token_budget=100000))
    raw = [{"role": "system", "content": "stable"},
        {"role": "user", "content": "secret obligation " * 5000, TASK_CONTEXT: True}]
    prepared = compressor.preflight_check(raw, context_length=100000)
    assert prepared == raw  # Character length alone is not a request-admission limit.
    retired = compressor.force_compress(prepared)
    assert not any(message.get(TASK_CONTEXT) for message in retired)
    assert "secret obligation" not in str(retired)
    assert any(message.get("_task_context_omitted") for message in retired)
    assert raw[1].get(TASK_CONTEXT)


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["missing", "corrupt", "sharing"])
async def test_degraded_history_is_not_activation_failure_or_retried_each_round(video_engine, reason):
    engine, llm, reader, _ = video_engine
    if reason == "missing":
        engine._task_evidence_reader = None
    elif reason == "corrupt":
        reader.failure = MediaSourceError("evidence_changed", "Corrupt historical evidence")
    elif reason == "sharing":
        engine._settings = replace(engine._settings, hardware_share_frames=False)
    try:
        await engine.run("/video-task")
        assert len(llm.calls) == 3 and len(reader.calls) <= 1
        assert not engine._last_turn_outcome.skill_outcome.verified_success
        assert "historical_failure" in packet_text(llm.calls[-1])
    finally:
        await engine.drain_background()


@pytest.mark.asyncio
async def test_awaited_reader_cancellation_has_no_request_or_lingering_packet(video_engine):
    engine, llm, reader, _ = video_engine
    from leapflow.tools.execution_context import current_tool_context
    original = current_tool_context()
    reader.delay = 60
    async def run():
        try:
            return await engine.run("/video-task")
        finally:
            assert current_tool_context() is original
    pending = asyncio.create_task(run())
    try:
        await asyncio.wait_for(reader.entered.wait(), 3)
        context, = reader.contexts
        assert context.skill_invocation == engine._active_frame.skill_invocation
        assert context.task_id == context.skill_invocation.task_id
        assert context.session_id == context.skill_invocation.scope.session_id
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(pending, 3)
        assert reader.cancelled and not llm.calls
        assert not any(key in engine._active_frame.metadata for key in (TASK_VIEW, TASK_LIVE, TASK_BASELINE))
        assert engine._last_turn_outcome.status == "cancelled"
    finally:
        await asyncio.gather(pending, return_exceptions=True)
        await engine.drain_background()


@pytest.mark.asyncio
async def test_real_publication_materializes_without_reimport_or_source_decode(composition, finite_import):  # noqa: F811
    operation, documents, index, source, _ = finite_import
    analyzer, _, repo, scope, human, requests, _, settings = composition
    async def sample(path, times, **arguments):
        frame = image_bytes()
        from leapflow.perception.video.media import SampledFrame
        return tuple(SampledFrame(pts, hashlib.sha256(frame).hexdigest(), frame) for pts in times)
    analyzer.decoder.sample = sample
    result = await operation.learn_from_media([str(source)], workcell="node/cell")
    saved, = result["results"]
    assert saved["status"] == "draft_saved", saved
    snapshot = SkillInjector(documents.skills_dir, index=index).resolve(saved["skill"]["name"])
    active = SkillInvocation("later-inv", "later-turn", scope, snapshot.skill_id, snapshot.name, snapshot.revision,
        snapshot.document_digest, evidence_refs=snapshot.evidence_refs,
        task_contract_json=snapshot.task_content, task_digest=snapshot.task_digest)
    task = video_task(active)
    before = len(requests), len(human.requests), len(analyzer.decoder.calls)
    packet = await prepare_history(ExecutionView(active, task), repo, limits=MediaImportLimits.from_settings(settings), authorized=True)
    assert packet.sheet_url and packet.deadline > time.monotonic() and not packet.failure_json
    assert before == (len(requests), len(human.requests), len(analyzer.decoder.calls))
    assert documents.read_pair(snapshot.name)[0] == snapshot.content


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("ambient", ["absent", "foreign"])
async def test_real_published_reader_uses_engine_owned_context_at_provider_boundary(
    composition, finite_import, tmp_path, monkeypatch, streaming, ambient,  # noqa: F811
):
    import contextvars
    from leapflow.tools.execution_context import ToolExecutionContext, current_tool_context, reset_tool_context, set_tool_context

    operation, documents, index, source, _ = finite_import
    analyzer, _, repo, import_scope, human, requests, _, settings = composition
    async def sample(path, times, **arguments):
        from leapflow.perception.video.media import SampledFrame
        frame = image_bytes()
        return tuple(SampledFrame(pts, hashlib.sha256(frame).hexdigest(), frame) for pts in times)
    analyzer.decoder.sample = sample
    learned = await operation.learn_from_media([str(source)], workcell="node/cell")
    saved, = learned["results"]
    assert saved["status"] == "draft_saved", saved
    snapshot = SkillInjector(documents.skills_dir, index=index).resolve(saved["skill"]["name"])
    plugin = ObservationPlugin()
    plugins = ToolPluginRegistry()
    plugins.discover_builtin()
    plugins.register(plugin)
    plugins.assemble()
    monkeypatch.setattr("leapflow.plugins._registry", plugins)
    llm = RequestCaptureLLM([
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="describe", name="tool_describe", arguments={"tool_name": "snapshot_port"})]),
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="snap", name="snapshot_port", arguments={})]),
        "Execution remains unverified",
    ])
    engine, semantic = _owned_engine(tmp_path / "later-workspace", llm, skill_index=index,
        skill_injector=SkillInjector(documents.skills_dir, index=index), task_evidence_reader=repo)
    engine._settings = replace(engine._settings, profile=settings.profile, hardware_share_frames=True,
                               llm_supports_vision="true", agent_tool_images_kept=2)
    engine.set_vision_capability(VisionCapability(store=VisionVerdictStore(None), mode="true"))
    before = len(requests), len(human.requests), len(analyzer.decoder.calls)
    async def execute():
        # The import fixture's context must not supply the production caller wiring.
        assert current_tool_context() is None
        foreign = ToolExecutionContext.from_strings(workspace_root=str(tmp_path / "foreign"),
            session_id="foreign-session", task_id="foreign-turn") if ambient == "foreign" else None
        token = set_tool_context(foreign)
        try:
            if streaming:
                await anext_events(engine.run_stream("/" + snapshot.name))
            else:
                await engine.run("/" + snapshot.name)
            assert current_tool_context() is foreign
        finally:
            reset_tool_context(token)
    try:
        await asyncio.create_task(execute(), context=contextvars.Context())
        diagnostics = engine._last_context_snapshot["task_evidence_presentation"]
        assert diagnostics["historical_reason"] == "shown", diagnostics
        assert diagnostics["historical_sheet_visible"] and diagnostics["live_image_visible"]
        assert len(visible_tool_images(llm.calls[-1])) == 2 and len(llm.calls) == 3
        active = engine._last_turn_outcome.skill_invocation
        assert active.scope.profile_id == import_scope.profile_id
        assert active.scope.workspace_id != import_scope.workspace_id and active.scope.session_id != import_scope.session_id
        assert before == (len(requests), len(human.requests), len(analyzer.decoder.calls))
        assert documents.read_pair(snapshot.name)[0] == snapshot.content
        assert not engine._last_turn_outcome.skill_outcome.verified_success
        assert not any(message.get(TASK_CONTEXT) for message in engine._completed_history)
        # A foreign profile is refused by the real reader, even with an engine-owned context.
        engine._settings = replace(engine._settings, profile="foreign-profile")
        llm._replies, llm._call_count = ["Blocked; no task verification"], 0
        await asyncio.create_task(execute(), context=contextvars.Context())
        refused = engine._last_context_snapshot["task_evidence_presentation"]
        assert refused["historical_reason"] == "reader_failure" and refused["failure_code"] == "missing_ownership"
        assert not refused["historical_sheet_visible"]
    finally:
        await engine.drain_background()
        semantic.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("case,expected", [
    ("missing", "reader_unavailable"), ("corrupt", "reader_failure"),
    ("exception", "reader_failure"), ("sharing", "sharing_restricted"),
    ("nonvision", "model_nonvision"), ("unqualified", "model_unqualified"),
    ("cap", "image_cap_insufficient"), ("expiry", "materialization_expired"),
    ("render", "render_failed"),
])
async def test_provider_request_omission_reasons_are_redacted_and_no_reacquisition(video_engine, case, expected):
    engine, llm, reader, _ = video_engine
    private = "/private/evidence?credential=do-not-retain"
    if case == "missing":
        engine._task_evidence_reader = None
    elif case == "corrupt":
        reader.failure = MediaSourceError("evidence_changed", private)
    elif case == "exception":
        reader.failure = OSError(private)
    elif case == "sharing":
        engine._settings = replace(engine._settings, hardware_share_frames=False)
    elif case in {"nonvision", "unqualified"}:
        mode = "false" if case == "nonvision" else "auto"
        engine._settings = replace(engine._settings, llm_supports_vision=mode)
        engine.set_vision_capability(VisionCapability(store=VisionVerdictStore(None), mode=mode))
    elif case == "cap":
        engine._settings = replace(engine._settings, agent_tool_images_kept=1)
    if case in {"expiry", "render"}:
        read = reader.read_task_references
        async def changed(*args, **kwargs):
            rows = await read(*args, **kwargs)
            return tuple({**row, **({"monotonic_deadline": time.monotonic() - 1} if case == "expiry"
                                    else {"_frame": b"invalid image"})} for row in rows)
        reader.read_task_references = changed
    # Two ordinary continuations prove rebuilding does not restart acquisition.
    llm._replies = [LLMChatResponse(content="", tool_calls=[ToolCallInfo(
        id="describe", name="tool_describe", arguments={"tool_name": "snapshot_port"})]), "Blocked; task unverified"]
    try:
        await engine.run("/video-task")
        request = llm.calls[-1]
        diagnostics = engine._last_context_snapshot["task_evidence_presentation"]
        assert diagnostics["historical_reason"] == expected
        assert not diagnostics["historical_sheet_visible"] and not visible_tool_images(request)
        assert diagnostics["selected_reference_ids"] == ["r0", "r1", "r3", "r5"]
        assert diagnostics["selection_count"] == 4
        assert private not in str(request) + str(diagnostics) + str(engine._last_turn_outcome)
        assert len(reader.calls) == (0 if case in {"missing", "sharing"} else 1 if case in {"corrupt", "exception"} else 3)
        assert len(llm.calls) == 2
        if case == "corrupt":
            assert diagnostics["failure_code"] == "evidence_changed"
        elif case == "exception":
            assert diagnostics["failure_code"] == "reader_failure"
    finally:
        await engine.drain_background()


def test_final_visibility_diagnostics_follow_surviving_request_images():
    view = packet_view()
    live = live_image()
    prepared = prepare_view([], view, live=live, keep=2, sees_images=True, authorized=True, max_chars=32000)
    status = presentation_status(prepared, view, live)
    assert status["historical_reason"] == "shown" and status["tool_images"] == 2
    # A later context decision can remove images without removing the text packet.
    stripped = [{**message, "content": [part for part in message["content"] if part["type"] == "text"]}
                for message in prepared]
    final = presentation_status(stripped, view, live)
    assert final["historical_reason"] == "context_budget_retired"
    assert not final["historical_sheet_visible"] and final["context_visible"]
    from leapflow.learning.task_execution import TASK_DIAGNOSTICS
    retired = presentation_status([], view, live, acquisition=prepared[-1][TASK_DIAGNOSTICS])
    assert retired["historical_reason"] == "context_budget_retired"
    assert retired["selection_count"] == status["selection_count"]
    assert retired["acquisition"] == status["acquisition"]
    changed = replace(view, explicit="return")
    changed_request = prepare_view([], changed, live=live, keep=2, sees_images=True, authorized=True, max_chars=32000)
    assert presentation_status(changed_request, changed, live)["selected_reference_ids"] == status["selected_reference_ids"]
    occupied = prepare_view([{"role": "user", "_tool_attachment": True, "content": [
        {"type": "image_url", "image_url": {"url": "requested"}}]}], view,
        live=live, keep=2, sees_images=True, authorized=True, max_chars=32000)
    assert presentation_status(occupied, view, live)["historical_reason"] == "image_cap_occupied"
    assert len(visible_tool_images(occupied)) == 2


@pytest.mark.asyncio
async def test_renderer_unavailable_and_byte_budget_are_explained(monkeypatch):
    import builtins
    task = semantic_task()
    rows = await acquire_references(ReaderBoundary(), task, invocation(task), select_references(task),
                                    limits=MediaImportLimits())
    packet = render_packet(select_references(task), rows, limits=replace(MediaImportLimits(), max_frame_bytes=1))
    assert not packet.sheet_url and packet.reason == EvidenceReason.RENDER_BUDGET
    original_import = builtins.__import__
    def without_renderer(name, *args, **kwargs):
        if name == "PIL":
            raise ImportError("Renderer unavailable")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", without_renderer)
    packet = render_packet(select_references(task), rows, limits=MediaImportLimits())
    assert not packet.sheet_url and packet.reason == EvidenceReason.RENDERER_UNAVAILABLE


@pytest.fixture
def regression_harness(monkeypatch):
    from pathlib import Path
    import importlib
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'temp/learn_evolve/scripts'))
    return importlib.import_module('run_real_skill_tui'), importlib.import_module('attach_real_skill')


@pytest.mark.asyncio
async def test_regression_driver_resolves_only_exact_offered_owned_approvals(regression_harness):
    driver, _ = regression_harness
    from unittest.mock import AsyncMock
    client = AsyncMock()
    client.approval_resolve.return_value = {'ok': True}
    owned = {'action': {'session_id': 'owner'}, 'request_id': 'turn', 'pending_id': 'choice', 'choices': ['allow_once', 'deny']}
    approvals = {'pending': [owned, {**owned, 'action': {'session_id': 'other'}},
        {**owned, 'request_id': 'other'}, {**owned, 'pending_id': ''},
        {**owned, 'choices': ['deny']}, {**owned, 'action': {}}]}
    assert await driver.resolve_authorized_approvals(client, approvals, session_id='owner', request_id='turn') == []
    assert await driver.resolve_authorized_approvals(client, approvals, session_id='owner', allow_once=True) == []
    result = await driver.resolve_authorized_approvals(client, approvals, session_id='owner', request_id='turn', allow_once=True)
    assert len(result) == 1 and result[0]['request_id'] == 'turn'
    assert client.approval_resolve.await_args.args == ('choice', 'allow_once')
    assert client.approval_resolve.await_count == 1
    # A missing sample is not a cancellation or a new submission.
    assert await driver.resolve_authorized_approvals(client, {}, session_id='owner', request_id='turn', allow_once=True) == []
    client.engine_cancel.assert_not_called()
    client.engine_chat.assert_not_called()


def test_regression_driver_acknowledges_only_resolved_displayed_modal(regression_harness, monkeypatch):
    driver_module, _ = regression_harness
    # Replace only the external PTY startup; exercise the real driver and modal matcher.
    def start(driver, *args, **kwargs):
        driver._plain = ''
        driver._answered_at = 0
    monkeypatch.setattr(driver_module.Driver, '__init__', start)
    driver = driver_module.InspectedDriver('workspace', 'unused.log', 170, 60)
    sent = []
    monkeypatch.setattr(driver, 'send', lambda text, **kwargs: sent.append((text, kwargs)))
    driver.acknowledge_resolved_modal()
    assert not sent
    driver.resolved_modals.put({'request_id': 'owned-turn', 'pending_id': 'owned-choice',
        'action_summary': 'Run passive survey', 'result': {'ok': True, 'decision': 'allow_once'}})
    driver._plain = 'Another modal: Allow once'
    driver.acknowledge_resolved_modal()
    assert not sent
    driver._plain = 'Run passive survey: Allow once'
    driver.acknowledge_resolved_modal()
    assert sent == [('y', {'line_kill': False})]
    driver.acknowledge_resolved_modal()
    assert len(sent) == 1
    driver.resolved_modals.put({'action_summary': 'Run passive survey',
        'result': {'ok': False, 'decision': 'allow_once'}})
    driver._plain += 'Run passive survey: Allow once'
    driver.acknowledge_resolved_modal()
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_regression_monitor_latches_only_first_unambiguous_owned_turn(regression_harness, monkeypatch, tmp_path):
    driver, _ = regression_harness
    from unittest.mock import AsyncMock
    client = AsyncMock()
    stop = asyncio.Event()
    owner = {'pid': 123, 'workspace_root': 'workspace', 'kind': 'tui', 'session_id': 'owner'}
    pending = {'action': {'session_id': 'owner'}, 'pending_id': 'choice', 'choices': ['allow_once', 'deny']}
    client.status.side_effect = [value for _ in range(4) for value in (
        {'clients': [owner], 'turn_admission': {'active_request_ids': ['first', 'other']}},
        {'context_budget_snapshot': {'context_used': 23}})]
    client.approval_status.side_effect = [
        {'pending': [{**pending, 'request_id': request} for request in ('first', 'other')]},
        {'pending': [{**pending, 'request_id': 'first'}]},
        {},  # Missing samples must not clear identity or trigger cancellation.
        {'pending': [{**pending, 'request_id': 'other'}]},
    ]
    client.approval_resolve.return_value = {'ok': True}
    monkeypatch.setattr(driver, 'DaemonClient', lambda _: client)
    cycles = 0
    async def tick(_):
        nonlocal cycles
        cycles += 1
        if cycles == 4:
            stop.set()
    monkeypatch.setattr(driver.asyncio, 'sleep', tick)
    await driver.monitor(stop, pid=123, workspace='workspace', out=tmp_path, allow_once=True)
    records = [json.loads(line) for line in (tmp_path / 'runtime-samples.ndjson').read_text().splitlines()]
    assert [record['request_id'] for record in records] == ['', 'first', 'first', 'first']
    assert client.approval_resolve.await_count == 1
    assert client.approval_resolve.await_args.args == ('choice', 'allow_once')
    client.engine_cancel.assert_not_called()
    client.engine_chat.assert_not_called()


@pytest.mark.asyncio
async def test_regression_attachment_recovers_original_cursor_without_resubmission(regression_harness):
    _, attachment = regression_harness
    from leapflow.daemon.client import DaemonUnavailableError, DaemonShutdownError
    from leapflow.engine import StreamEvent
    class TransportBoundary:
        def __init__(self):
            self.calls = []
        async def engine_attach(self, request_id, *, after):
            self.calls.append((request_id, after))
            if len(self.calls) == 1:
                yield StreamEvent(type='status', content='', metadata={'stalled': True})
                yield StreamEvent(type='tool_complete', content='Observed')
                raise DaemonUnavailableError('transport lost')
            yield StreamEvent(type='final', content='Incomplete')
    client = TransportBoundary()
    values = [item async for item in attachment.attached_events(client, 'original', after=5)]
    assert client.calls == [('original', 5), ('original', 6)]
    assert [cursor for cursor, _ in values] == [5, 6, 7]
    class ShutdownBoundary:
        async def engine_attach(self, request_id, *, after):
            raise DaemonShutdownError('operator stopped daemon')
            yield
    with pytest.raises(DaemonShutdownError):
        async for _ in attachment.attached_events(ShutdownBoundary(), 'original'):
            pass


@pytest.mark.parametrize('drift', [False, True])
def test_deployment_inspection_preserves_verified_dirty_baseline(regression_harness, monkeypatch, tmp_path, drift):
    import importlib
    from unittest.mock import AsyncMock
    deployment = importlib.import_module('real_skill_regression')
    inventory = importlib.import_module('inspect_grasp_inventory')
    source = 'src/leapflow/runtime.py'
    path = tmp_path / source
    path.parent.mkdir(parents=True)
    path.write_text('new runtime bytes')
    previous = hashlib.sha256(b'previous verified working tree').hexdigest()
    baseline = tmp_path / 'baseline.json'
    baseline.write_text(json.dumps({'remote': {'files': {source: previous}}}))
    remote = {'source': deployment.REMOTE_ROOT + '/src/leapflow/__init__.py',
        'direct': {'dir_info': {'editable': True}}, 'files': {source: 'foreign' if drift else previous}, 'head': 'old'}
    def git_boundary(arguments, **kwargs):
        assert 'ls-files' in arguments, 'Verified baseline must not be compared to HEAD'
        from subprocess import CompletedProcess
        return CompletedProcess(arguments, 0, stdout=source + '\n')
    monkeypatch.setattr(deployment, 'ROOT', tmp_path)
    monkeypatch.setattr(deployment, 'OUT', tmp_path / 'evidence')
    monkeypatch.setattr(deployment, 'BASELINE', baseline)
    monkeypatch.setattr(deployment.subprocess, 'run', git_boundary)
    monkeypatch.setattr(deployment, 'ssh', lambda program: remote)
    monkeypatch.setattr(inventory, 'node_inventory', AsyncMock(return_value={
        'skills': {'runs': [{'finished_at': 1}]}, 'control': {'ok': True, 'sessions': []}}))
    if drift:
        with pytest.raises(ValueError, match='remote drift'):
            deployment.inspect()
        assert not (deployment.OUT / 'deployment-before.json').exists()
        inventory.node_inventory.assert_not_awaited()
    else:
        deployment.inspect()
        report = json.loads((deployment.OUT / 'deployment-before.json').read_text())
        assert report['changes'] == [source] and report['remote']['files'][source] == previous
        assert report['local'][source] == hashlib.sha256(path.read_bytes()).hexdigest()
        inventory.node_inventory.assert_awaited_once()


def test_restart_evidence_is_unique_and_never_overwrites_prior_capture(regression_harness, monkeypatch):
    import importlib
    deployment = importlib.import_module('real_skill_regression')
    programs = []
    monkeypatch.setattr(deployment, 'ssh', lambda program: programs.append(program) or {'ok': True})
    monkeypatch.setattr(deployment, 'save', lambda *args: None)
    deployment.restart_node()
    deployment.restart_node()
    assert programs[0] != programs[1]
    for program in programs:
        compile(program, '<remote-restart>', 'exec')
        assert 'if evidence_path.exists():' in program
        assert 'node-restart-semantic-regression.json' not in program
