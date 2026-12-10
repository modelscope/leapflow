# Copyright (c) Alibaba, Inc. and its affiliates.
"""Real owned persistence and governed model consultation; mock only HTTP/decoder."""
from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from dataclasses import asdict, replace
from pathlib import Path

import httpx
import pytest

from leapflow.cache.manager import CacheManager
from leapflow.config import load_config
from leapflow.config_service import ConfigService
from leapflow.domain.demonstration import (
    DemonstrationLesson, DemonstrationRole, DemonstrationTransition, DemonstrationUnderstanding,
    EvidenceClaim, EvidenceRegion, FlowAlignment, FlowMatch, HistoricalRefinement, ObservationRefinement, SourceInterval, evidence_json, parse_evidence,
)
from leapflow.domain.effect_scope import EffectScope
from leapflow.domain.events import RecordScope
from leapflow.layout import workspace_id_for_path
from leapflow.learning.learnability import DefaultLearnabilityAssessor, LearnabilityDecision
from leapflow.learning.flow_alignment import (
    AlignmentRequest, DemonstrationAlignmentContract, GovernedFlowAligner, LiveAlignmentView,
    normalize_alignment, project_topology, validate_alignment,
)
from leapflow.hardware.skills.protocol import SkillSpec
from leapflow.hardware.skill_results import workcell_view
from leapflow.learning.media_analysis import (
    GovernedDemonstrationAnalyzer, MediaAnalysisBudget, _dense_plan, _mechanics_gaps, temporary_media,
)
from leapflow.learning.media_contract import (
    CompositionRequest, DemonstrationComposition, DemonstrationCompositionContract,
    DemonstrationUnderstandingContract, SourceLessonRef, UnderstandingRequest,
)
from leapflow.learning.media_evidence import OwnedMediaEvidence
from leapflow.learning.media_source import AcquiredMedia, MediaImportLimits, MediaSourceError
from leapflow.llm.provider_registry import LLMProviderRegistry
from leapflow.llm.services.composition import compose_task_contracts
from leapflow.llm.services.config import parse_services
from leapflow.llm.services.protocol import ActiveCallBudget
from leapflow.llm.services.runtime import ModelServiceRuntime
from leapflow.memory import EpisodicMemoryProvider, WorkingMemoryProvider
from leapflow.perception.video.media import MaterializedClip, MediaMetadata, SampledFrame
from leapflow.platform.event_bus import EventBus
from leapflow.security.approval import ApprovalDecision
from leapflow.security.orchestrator import ApprovalOrchestrator
from leapflow.storage.trajectory_store import TrajectoryStore
from leapflow.evolution.artifact_store import ContentAddressedArtifactStore
from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context
from leapflow.tools.model_tools import ModelTools
from tests._harness.media_replay import structured_input

pytestmark = pytest.mark.component
METADATA = MediaMetadata(8, 320, 200, "h264", "mov", "video/mp4", 10)


class Human:
    def __init__(self):
        self.deny_model = False
        self.deny_snapshot = False
        self.requests = []

    async def request_approval(self, request):
        self.requests.append(request)
        if ((self.deny_model and request.action.metadata.get("platform") == "model_services")
                or (self.deny_snapshot and request.action.metadata.get("platform") == "hardware_snapshot")):
            return ApprovalDecision.DENY
        return (ApprovalDecision.ALLOW_SESSION if "allow_session" in request.choices
                else ApprovalDecision.ALLOW_ONCE)


class DecoderBoundary:
    def __init__(self):
        self.calls = []
        self.pause_second = False
        self.entered = asyncio.Event()

    async def probe(self, path, *, limits, budget):
        return METADATA

    async def validate(self, path, *, limits, budget):
        return None

    async def sample(self, path, times, *, interval, limits, budget):
        self.calls.append(("image", times))
        if self.pause_second and len(self.calls) == 2:
            self.entered.set()
            await asyncio.Event().wait()
        return tuple(SampledFrame(time, hashlib.sha256(content).hexdigest(), content)
            for time in times for content in [b"\xff\xd8\xffdecoded-frame" + str(time).encode()])

    async def clip(self, path, *, interval, limits, budget):
        self.calls.append(("video", interval))
        content = b"\x00\x00\x00\x18ftypisomdecoded-clip"
        return MaterializedClip(interval, interval.start_s, interval.end_s - interval.start_s,
                                hashlib.sha256(content).hexdigest(), content)


def recorded_response(payload):
    body = json.loads((Path(__file__).parent / "_fixtures/llm_responses/recorded_chat_completion.json").read_text())
    body["choices"][0]["message"]["content"] = json.dumps(payload)
    return body


def primary_probe_response(payload):
    """Echo the actual synthetic image through the existing hermetic provider boundary."""
    from tests._harness.cassette import CassetteResponse
    from tests._harness.media_replay import bind_request_symbols

    body = recorded_response("$probe_colors")
    body["choices"][0]["message"]["content"] = "$probe_colors"
    response = bind_request_symbols(payload, CassetteResponse(body=json.dumps(body).encode()))
    return httpx.Response(200, content=response.body)


def visual_result(request, branch):
    data = DemonstrationUnderstandingContract.parse_request(
        {key: request[key] for key in UnderstandingRequest.__dataclass_fields__})
    if data.prior_understanding:
        prior = data.prior_understanding[0]
        lessons = tuple(replace(lesson, novelty="covered" if branch in {"covered", "history-change"} else "new",
            existing_skill_refs=(data.compared_skills[0].reference,)) for lesson in prior.lessons)
        result = replace(prior, lessons=lessons, reason="Compared exact procedure ordering and outcome conditions")
        if branch == "history-change":
            result = replace(result, summary="An unsupported replacement historical account")
        return asdict(result)
    if branch in {"skip", "invalid", "false-negative"}:
        result = DemonstrationUnderstanding(data.source_digest, data.source_interval, data.revision,
            "No supported reusable lesson in the inspected scope", data.inspected_intervals,
            data.omitted_intervals, (), (), (), "skip", "Inspected content contains no reusable lesson",
            negative_scope_complete=branch == "false-negative" or not data.omitted_intervals)
        return {**asdict(result), **({"invented": True} if branch == "invalid" else {})}
    if branch in {"ask", "unassessed"}:
        return asdict(DemonstrationUnderstanding(data.source_digest, data.source_interval, data.revision,
            "Readiness meaning is ambiguous", data.inspected_intervals, data.omitted_intervals,
            (), (), (), branch, "Clarify which indication establishes readiness",
            next_questions=("Which indication establishes readiness?",)))
    refs = tuple(item.evidence_ref for item in data.views)
    interval = SourceInterval(data.views[0].interval.start_s, data.views[-1].interval.end_s)
    before = EvidenceClaim("Indicator not lit", "observed", (refs[0],))
    after = EvidenceClaim("Indicator lit", "observed", (refs[-1],))
    transition = DemonstrationTransition("readiness", interval, ("indicator",), (before,), (after,),
        EvidenceClaim("Wait for readiness", "inferred", refs), after,
        uncertainties=("Intervening action is not visible in sampled frames",) if data.omitted_intervals else (),
        evidence_refs=refs)
    lesson = DemonstrationLesson("readiness-lesson", "Observe readiness before continuing", interval,
        ("readiness",), ("Observe the readiness signal before proceeding",), refs,
        preconditions=("An observable readiness indication exists",), postconditions=("Readiness was observed",),
        evidence_sufficient=True, goal_relevance="relevant" if data.goal else "unspecified",
        novelty=branch if branch in {"reinforces", "covered", "contradicts"} else "new",
        existing_skill_refs=(data.compared_skills[0].reference,)
            if data.compared_skills and branch in {"reinforces", "covered", "contradicts"} else ())
    if branch == "constraint":
        lesson = replace(lesson, kind="constraint", procedure=(), preconditions=("The readiness indication must remain visible",))
    if branch == "contracts":
        transition = replace(transition, uncertainties=("The middle interval does not prove the causal mechanism",))
        lesson = replace(lesson, uncertainties=("Execution mechanics still require fresh grounding",),
            novelty=lesson.novelty if data.compared_skills else "unassessed")
    if branch == "unassessed-novelty":
        # The observed omission: a supported lesson answered before attributing novelty.
        lesson = replace(lesson, novelty="unassessed", existing_skill_refs=())
    return asdict(DemonstrationUnderstanding(data.source_digest, data.source_interval, data.revision,
        "Readiness changes between supported states", data.inspected_intervals, data.omitted_intervals,
        (DemonstrationRole("indicator", "Readiness indication"),), (transition,), (lesson,), "learn",
        "A short observation condition is reusable", selected_lesson_ids=(lesson.lesson_id,),
        value=.8, evidence_confidence=.7))


def composition_result(request, branch):
    data = DemonstrationCompositionContract.parse_request(
        {key: request[key] for key in CompositionRequest.__dataclass_fields__})
    refs = tuple(SourceLessonRef(source.trajectory_id, lesson.lesson_id)
                 for source in reversed(data.sources) for lesson in source.understanding.selected_lessons())
    if branch in {"ask", "skip", "unassessed"}:
        return asdict(DemonstrationComposition(data.revision, branch, "Joint scope needs clarification" if branch == "ask" else "No joint procedure selected",
            ignored_lessons=refs, next_questions=("Do these sources describe the same intended task?",) if branch == "ask" else ()))
    selected = refs[:1] if branch == "select_one" else refs
    ignored = refs[1:] if branch == "select_one" else ()
    if branch == "invented":
        selected = (SourceLessonRef("foreign-trajectory", "invented"),)
    return asdict(DemonstrationComposition(data.revision, "learn", "Selected source-qualified lessons support a coherent procedure",
        selected_lessons=selected, ignored_lessons=ignored))


@pytest.mark.asyncio
async def test_primary_refusal_preserves_governance_before_retaining_sources(finite_import, composition):
    from leapflow.llm.services.protocol import ServiceError

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition

    class RefusingPrimary:
        async def acquire_primary_operation(self, tasks, *, limits, charge_request):
            raise ServiceError("Pinned operation refused", code=code, category=category)

    original_primary = operation.primary_models
    operation.primary_models = RefusingPrimary()
    for code, category in (("permission_denied", "authorization"), ("model_changed", "capability_unavailable"),
                           ("evidence_changed", "capability_unavailable"), ("policy_refused", "security"),
                           ("private_source", "privacy"), ("broken_contract", "internal_defect")):
        outcome = await operation.learn_from_media([str(source)])
        assert outcome["ok"] is False and outcome["failure_code"] == code
        assert outcome["failure"]["category"] == category and outcome["results"] == []
    code, category = "model_unavailable", "capability_unavailable"
    outcome = await operation.learn_from_media([str(source)])
    assert outcome["ok"] and not outcome["operation_complete"]
    assert outcome["results"][0]["status"] == "evidence_retained_unassessed"
    assert outcome["results"][0]["next_step"] == "Pinned operation refused"
    assert not documents.load_all() and not requests and not port.calls
    operation.primary_models = original_primary
    mode["http_response"] = lambda payload, data: httpx.Response(503, json={"error": {"message": "Provider temporarily unavailable"}})
    outcome = await operation.learn_from_media([str(source)])
    assert outcome["ok"] and not outcome["operation_complete"]
    retained = outcome["results"][0]
    assert retained["status"] == "evidence_retained_unassessed"
    checkpoint = await repo.load(retained["trajectory_id"], scope=scope)
    assert not checkpoint.manifest.understanding_json and any(
        "Visual understanding unavailable" in text for text in checkpoint.manifest.limitations)
    assert requests and not documents.load_all() and not port.calls


def test_understanding_wire_requires_explicit_lesson_classification():
    _, schema = DemonstrationUnderstandingContract().schemas()
    assert "kind" in schema["properties"]["lessons"]["items"]["required"]


@pytest.fixture
async def composition(tmp_path, monkeypatch):
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LEAPFLOW_PROFILE", "profile")
    monkeypatch.setenv("LEAPFLOW_WORKSPACE_ROOT", str(tmp_path))
    settings = replace(load_config(), llm_api_key="hermetic-primary-key",
        llm_base_url="http://localhost:8080/v1", llm_model="primary-multimodal",
        llm_supports_vision="true", llm_processing_location="local")
    human = Human()
    scope = RecordScope(settings.profile, workspace_id_for_path(tmp_path), "session")
    token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(tmp_path),
        session_id=scope.session_id, task_id="import-task", orchestrator=ApprovalOrchestrator(human)))
    registry = LLMProviderRegistry()
    registry.discover_builtin()
    effects = EffectScope("media-test")
    requests, mode = [], {"branch": "learn"}

    async def respond(request):
        payload = json.loads(request.content)
        message = next(item for item in payload["messages"] if item["role"] == "user")
        if message["content"][0]["text"].startswith("The image has a left half"):
            return primary_probe_response(payload)
        data = structured_input(message["content"])
        requests.append((data, message["content"]))
        if mode.get("http_response") is not None:
            return mode["http_response"](payload, data)
        if mode["branch"] == "cancel":
            mode["entered"].set()
            await asyncio.Event().wait()
        if "sources" in data:
            if mode.get("joint") == "cancel":
                mode["entered"].set()
                await asyncio.Event().wait()
            result = composition_result(data, mode.get("joint", "learn"))
        elif "topology" in data:
            result = alignment_result(data, mode["branch"])
        else:
            branch = mode.get("novelty", "covered") if data.get("prior_understanding") else mode.get("source_branches", {}).get(data["source_digest"], mode["branch"])
            if branch == "cancel":
                mode["entered"].set()
                await asyncio.Event().wait()
            result = visual_result(data, branch)
        if mode.get("compact") and "source_digest" in data:
            for key in ("source_digest", "source_interval", "revision", "inspected_intervals", "omitted_intervals"):
                result.pop(key, None)
        return httpx.Response(200, json=recorded_response(result))

    specs = parse_services({"vision": {"schema_version": 1, "provider": "openai",
        "base_url": "http://localhost:8080/v1", "model": "visual-specialist",
        "task": "demonstration_understanding", "auth": {"mode": "none"},
        "processing_location": "local", "media": {"max_images": 2, "max_videos": 0},
        "limits": {"max_output_tokens": 4096}},
        "video": {"schema_version": 1, "provider": "openai", "base_url": "http://localhost:8080/v1",
        "model": "video-specialist", "task": "demonstration_understanding", "auth": {"mode": "none"},
        "processing_location": "local", "media": {"max_images": 0, "max_videos": 1},
        "limits": {"max_output_tokens": 4096}},
        "align": {"schema_version": 1, "provider": "openai", "base_url": "http://localhost:8080/v1",
        "model": "visual-specialist", "task": "demonstration_alignment", "auth": {"mode": "none"},
        "processing_location": "local", "media": {"max_images": 3, "max_videos": 1},
        "limits": {"max_output_tokens": 4096}},
        "compose": {"schema_version": 1, "provider": "openai", "base_url": "http://localhost:8080/v1",
        "model": "semantic-specialist", "task": "demonstration_composition", "auth": {"mode": "none"},
        "processing_location": "local", "media": {"max_images": 0, "max_videos": 0},
        "limits": {"max_output_tokens": 4096}}})
    owner = ModelServiceRuntime(registry, specs, contracts=compose_task_contracts(effects),
        client_factory=lambda spec: httpx.AsyncClient(transport=httpx.MockTransport(respond)))
    owner.publish_primary(owner.prepare_primary(settings))
    consultation = ModelTools()
    consultation.client, consultation.settings = owner, settings
    trajectories = TrajectoryStore(tmp_path / "learning.duckdb")
    bus = EventBus(EpisodicMemoryProvider(), WorkingMemoryProvider(max_tokens=16000))
    repo = OwnedMediaEvidence(ContentAddressedArtifactStore(tmp_path / "artifacts" / "sha256"),
                              trajectories, bus, settings)
    cache = CacheManager(settings.profile_layout.cache, profile_id=settings.profile)
    decoder = DecoderBoundary()
    analyzer = GovernedDemonstrationAnalyzer(repo, decoder, consultation, cache,
                                             DefaultLearnabilityAssessor(), MediaImportLimits())
    try:
        yield analyzer, owner, repo, scope, human, requests, mode, settings
    finally:
        await owner.aclose()
        effects.dispose()
        trajectories.close()
        await bus.shutdown()
        reset_tool_context(token)


async def retain(analyzer, owner, repo, scope, service="vision", *, content=b"historical-source-never-uploaded-whole"):
    handle = await owner.acquire(service)
    source = AcquiredMedia(scope, "local", hashlib.sha256(content).hexdigest(), "video/mp4", content)
    record = await repo.retain(source, METADATA, goal="", analysis_revision=analyzer.revision(handle))
    return record, handle


@pytest.mark.asyncio
async def test_sparse_images_real_consultation_episodes_restart_and_no_second_grading(composition):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    mode["compact"] = True
    record, handle = await retain(analyzer, owner, repo, scope)
    try:
        result, report = await analyzer.assess(record, handle=handle, budget=MediaAnalysisBudget(analyzer.limits))
        assert report.decision is LearnabilityDecision.LEARN
        assert report.details["result_branch"] == "draft_ready"
        understanding = parse_evidence(DemonstrationUnderstanding, result.manifest.understanding_json)
        assert understanding.omitted_intervals and not understanding.negative_scope_complete
        assert understanding.transitions[0].action.basis == "inferred"
        assert understanding.source_digest == record.manifest.source_digest
        assert understanding.source_interval == record.manifest.source_interval
        contract = DemonstrationUnderstandingContract()
        data = {key: requests[-1][0][key] for key in UnderstandingRequest.__dataclass_fields__}
        answer = asdict(understanding)
        for key, wrong in (("source_digest", "0" * 64), ("revision", "wrong"),
                           ("inspected_intervals", []), ("omitted_intervals", [])):
            with pytest.raises(ValueError, match="pinned"):
                contract.validate_result(data, {**answer, key: wrong})
        assert len(requests) == 2
        blocks = requests[0][1]
        assert len(blocks) == 6 and [part["type"] for part in blocks] == [
            "text", "text", "text", "image_url", "text", "image_url"]
        assert blocks[1] == {"type": "text", "text": "Task instruction:\n" + requests[0][0]["instruction"]}
        assert all(view["label"] in blocks[2 + 2 * index]["text"]
                   for index, view in enumerate(requests[0][0]["views"]))
        assert requests[1][0]["overview"] and len(requests[1][0]["views"]) <= handle.spec.media.max_images
        assert requests[0][0]["artifact_order"] == ["frame_0", "frame_1"]
        provenance = json.loads(result.manifest.model_provenance_json)
        assert provenance["provenance"]["physical_authority"] is False
        assert provenance["consultation"]["status"] == "eligible"
        episodes = repo.trajectories.load_episodes(record.trajectory_id)
        assert len(episodes) == 1 and episodes[0].start_idx == episodes[0].end_idx == 0
        action = episodes[0].semantic_actions[0]
        assert action.raw_action_range == (0, 0)
        assert action.parameters["frame_refs"] == list(understanding.transitions[0].evidence_refs)
        assert action.parameters["postconditions"] == ["Readiness was observed"]
        assert repo.trajectories.load_trajectory(record.trajectory_id).steps == []
        assert analyzer.cache.list_entries(category="media_learning") == []
        before = len(requests), len(analyzer.decoder.calls)
        again, report = await analyzer.assess(await repo.load(record.trajectory_id, scope=scope),
            handle=handle, budget=MediaAnalysisBudget(analyzer.limits))
        assert again == result and (len(requests), len(analyzer.decoder.calls)) == before
    finally:
        await handle.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [2, 3, 4])
async def test_primary_collection_reserves_frames_without_source_starvation(composition, finite_import, tmp_path, count):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    sources = [source]
    for number in range(1, count):
        item = tmp_path / f"source-{number}.mp4"
        item.write_bytes(f"distinct-source-{number}".encode())
        sources.append(item)
    result = await operation.learn_from_media([str(item) for item in sources], workcell="node/cell")
    assert result["ok"], result
    meanings = [data for data, blocks in requests if "source_digest" in data]
    assert len(meanings) == count * 2 and len({data["source_digest"] for data in meanings}) == count
    overviews = [data for data in meanings if not data["overview"]]
    refinements = [data for data in meanings if data["overview"]]
    assert all(len(data["views"]) == 12 // count and data["omitted_intervals"] for data in overviews)
    assert len(refinements) == count and all(len(data["views"]) <= 16 for data in refinements)
    assert len(analyzer.decoder.calls) <= operation.limits.max_frames - 4
    assert all(block["type"] != "video_url" for data, blocks in requests for block in blocks)
    assert len(requests) <= operation.limits.max_model_calls
    assert not any(name == "hw_skill_run" for name, args in port.calls)
    if count == 4:
        # Four supported sources compose into one draft; the task aggregate holds every reference.
        preview, = result["results"]
        assert preview["status"] == "draft_saved", preview
        assert [doc.name for doc in documents.load_all()] == [preview["skill"]["name"]]
        assert CacheManager(settings.profile_layout.cache, profile_id=settings.profile).list_entries(category="media_learning") == []


@pytest.mark.asyncio
async def test_identical_sample_bytes_keep_distinct_pts_and_owned_task_references(composition, finite_import):
    from leapflow.learning.document import SkillDocParser
    from leapflow.learning.task_artifact import validate_pair

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition

    async def sample(path, times, *, interval, limits, budget):
        return tuple(SampledFrame(time, hashlib.sha256(content).hexdigest(), content)
            for time in times for content in [b"\xff\xd8\xffrepeated" if time < 5 else b"\xff\xd8\xfflast"])

    analyzer.decoder.sample = sample
    result = await operation.learn_from_media([str(source)], workcell="node/cell")
    saved, = result["results"]
    assert saved["status"] == "draft_saved", saved
    markdown, companion = documents.read_pair(saved["skill"]["name"])
    task = validate_pair(SkillDocParser().parse(markdown), companion)
    assert len(task.references) == len({ref.ref_id for ref in task.references})
    assert len(task.references) <= 16
    repeated = [ref for ref in task.references if ref.sha256 == task.references[0].sha256]
    # Identical bytes before t=5 s stay distinct references through their source intervals.
    assert len(repeated) > 1 and len({ref.interval for ref in repeated}) == len(repeated)
    transition, = task.reference_trajectory.transitions
    assert transition.transition.before[0].evidence_refs == tuple(ref.ref_id for ref in repeated)
    # A caller materializes at most four bounded references per owned read.
    selected = repeated[:4]
    materialized = await repo.read_task_references(task, scope=scope,
        trajectory_refs=(saved["trajectory_id"],), subtask_id=task.subtasks[0].subtask_id,
        reference_ids=tuple(ref.ref_id for ref in selected), max_bytes=1024)
    assert [ref["source_pts"] for ref in materialized] == [asdict(ref.interval) for ref in selected]
    assert all(ref["historical"] and not ref["egress_authorized"] for ref in materialized)
    for entry in analyzer.cache.list_entries(category="media_learning"):
        analyzer.cache.discard_session_content(entry)
    assert analyzer.cache.list_entries(category="media_learning") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("frames,sources,capacity,quota,reserve", [(16, 4, 16, 1, 4), (5, 4, 16, 1, 1), (3, 4, 16, 1, 0), (16, 4, 1, 1, 4)])
async def test_primary_coarse_policy_is_stable_and_refuses_infeasible_collection(composition, frames, sources, capacity, quota, reserve):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    limits = replace(analyzer.limits, max_frames=frames, max_sources=sources)
    analyzer.limits = limits
    budget = MediaAnalysisBudget(limits)
    operation = await owner.acquire_primary_operation(primary_tasks_for_media(), limits=limits, charge_request=budget.charge_request)
    try:
        handle = operation.handle("demonstration_understanding")
        handle._generation.spec = replace(handle.spec, media=replace(handle.spec.media, max_images=capacity))
        records = []
        for number in range(sources):
            content = f"coarse-policy-source-{number}".encode()
            source = AcquiredMedia(scope, "local", hashlib.sha256(content).hexdigest(), "video/mp4", content)
            records.append(await repo.retain(source, METADATA, goal="", analysis_revision=analyzer.revision(handle)))
        assert budget.refinement_reserve == reserve
        # The overview never takes more than half of the unreserved per-source share.
        assert len(analyzer._view_plan(SourceInterval(0, 8), handle, 10, budget)) == quota
        if quota * sources > frames - reserve:
            with pytest.raises(MediaSourceError, match="cannot share"):
                budget.allocate_coarse(tuple(records), handle)
            assert not analyzer.decoder.calls and budget.remaining_frames == frames
        else:
            budget.allocate_coarse(tuple(records), handle)
            for record in reversed(records):
                await analyzer.assess(record, handle=handle, budget=budget)
            assert budget.remaining_frames == frames - quota * sources >= reserve
    finally:
        await operation.aclose()


def primary_tasks_for_media():
    return ("demonstration_understanding", "demonstration_composition", "demonstration_alignment")


@pytest.mark.asyncio
@pytest.mark.parametrize("duplicate", ["within_refinement", "existing_coarse", "outside_interval"])
async def test_refinement_charges_only_distinct_actual_pts(composition, duplicate):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    budget = MediaAnalysisBudget(analyzer.limits)
    operation = await owner.acquire_primary_operation(primary_tasks_for_media(), limits=analyzer.limits, charge_request=budget.charge_request)
    try:
        await analyzer.consultation.qualify_primary(operation, budget)
        handle = operation.handle("demonstration_understanding")
        content = b"primary-historical-source"
        record = await repo.retain(AcquiredMedia(scope, "local", hashlib.sha256(content).hexdigest(), "video/mp4", content),
            METADATA, goal="", analysis_revision=analyzer.revision(handle))
        record, report = await analyzer.assess(record, handle=handle, budget=budget)
        original = record.manifest.understanding_json
        retained_frames = budget.remaining_frames
        retained_pts = {item.source_interval for item in record.manifest.artifacts if item.kind == "image"}
        interval = SourceInterval(2, 3) if duplicate != "existing_coarse" else SourceInterval(0, .1)
        stamp = 2 if duplicate == "within_refinement" else 0 if duplicate == "existing_coarse" else 4

        async def sample(*args, **kwargs):
            image = b"decoded-duplicate-frame"
            return (SampledFrame(stamp, hashlib.sha256(image).hexdigest(), image),)

        analyzer.decoder.sample = sample
        question = HistoricalRefinement("readiness", "Resolve the decisive interval", interval)
        alignment = operation.handle("demonstration_alignment")
        if duplicate == "within_refinement":
            updated, labels = await analyzer.refine(record, question, handle=alignment, budget=budget, image_slots=13, video_slots=0)
            assert len(labels) == 1 and budget.remaining_frames == retained_frames - 1
            assert updated.manifest.understanding_json == original
            assert len({item.source_interval for item in updated.manifest.artifacts if item.kind == "image"}) == len(retained_pts) + 1
        else:
            with pytest.raises(MediaSourceError, match="distinct|outside"):
                await analyzer.refine(record, question, handle=alignment, budget=budget, image_slots=13, video_slots=0)
            assert budget.remaining_frames == retained_frames
        assert len(requests) == 2 and analyzer.cache.list_entries(category="media_learning") == []
    finally:
        await operation.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("coverage", ["complete_video", "partial_video", "sampled_images"])
async def test_no_lesson_conclusion_respects_actual_provider_coverage(composition, coverage):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    mode["branch"] = "skip"
    if coverage == "partial_video":
        analyzer.limits = replace(analyzer.limits, max_clip_s=2)
    service = "vision" if coverage == "sampled_images" else "video"
    record, handle = await retain(analyzer, owner, repo, scope, service)
    try:
        result, report = await analyzer.assess(record, handle=handle, budget=MediaAnalysisBudget(analyzer.limits))
        complete = coverage == "complete_video"
        assert report.decision is (LearnabilityDecision.SKIP if complete else LearnabilityDecision.ASK)
        assert report.details["result_branch"] == ("no_skill" if complete else "clarification_needed")
        understanding = parse_evidence(DemonstrationUnderstanding, result.manifest.understanding_json)
        assert understanding.negative_scope_complete is complete
        assert bool(understanding.omitted_intervals) is not complete
        assert len(requests) == (2 if service == "vision" else 1)
        assert requests[0][1][1]["text"].startswith("Task instruction:\n")
        assert requests[0][1][2]["type"] == "text"
        assert requests[0][1][2]["text"].startswith("Next media artifact (data): ")
        assert requests[0][1][3]["type"] == ("image_url" if service == "vision" else "video_url")
        if coverage == "partial_video":
            assert understanding.inspected_intervals == (SourceInterval(0, 2),)
            assert understanding.omitted_intervals == (SourceInterval(2, METADATA.duration_s),)
            assert analyzer.decoder.calls == [("video", SourceInterval(0, 2))]
        assert result.manifest.alignment_json == result.manifest.result_json == ""
        assert repo.trajectories.load_episodes(record.trajectory_id) == []
        assert analyzer.cache.list_entries(category="media_learning") == []
    finally:
        await handle.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["denied", "invalid", "false-negative", "budget"])
async def test_refusal_invalid_output_budget_remain_unassessed(composition, failure):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    record, handle = await retain(analyzer, owner, repo, scope)
    human.deny_model = failure == "denied"
    mode["branch"] = failure if failure in {"invalid", "false-negative"} else "learn"
    budget = MediaAnalysisBudget(analyzer.limits)
    if failure == "budget":
        budget.remaining_calls = 0
    try:
        with pytest.raises(MediaSourceError) as error:
            await analyzer.assess(record, handle=handle, budget=budget)
        current = await repo.load(record.trajectory_id, scope=scope)
        assert current.manifest.understanding_json == current.manifest.assessment_json == ""
        assert repo.trajectories.load_episodes(record.trajectory_id) == []
        # A refused answer gets exactly one repair pass that is told why it was refused.
        assert len(requests) == (2 if failure in {"invalid", "false-negative"} else 0)
        if failure in {"invalid", "false-negative"}:
            # The request is repeated unchanged; a note names the refusal, and the refused answer when one was decoded.
            assert requests[1][0] == requests[0][0]
            assert requests[1][1][-1]["text"].startswith("Your previous result was refused by the task contract: ")
        assert error.value.failure.failure_code in {"permission_denied", "model_invalid_output", "analysis_budget"}
        if failure == "false-negative":
            assert requests[0][0]["omitted_intervals"]
            assert error.value.failure.failure_code == "model_invalid_output"
        assert analyzer.cache.list_entries(category="media_learning") == []
    finally:
        await handle.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["decoder", "model"])
async def test_cancel_interrupts_latest_checkpoint_and_reuses_retained_views(composition, phase):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    record, handle = await retain(analyzer, owner, repo, scope)
    if phase == "decoder":
        analyzer.decoder.pause_second = True
        entered = analyzer.decoder.entered
    else:
        mode.update(branch="cancel", entered=asyncio.Event())
        entered = mode["entered"]
    try:
        running = asyncio.create_task(analyzer.assess(record, handle=handle, budget=MediaAnalysisBudget(analyzer.limits)))
        await asyncio.wait_for(entered.wait(), 2)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        current = await repo.load(record.trajectory_id, scope=scope)
        assert current.stage == "interrupted"
        assert current.manifest.understanding_json == current.manifest.assessment_json == ""
        assert len(current.manifest.artifacts) == (2 if phase == "decoder" else 3)
        assert analyzer.cache.list_entries(category="media_learning") == []
        analyzer.decoder.pause_second = False
        mode["branch"] = "learn"
        result, report = await analyzer.assess(current, handle=handle, budget=MediaAnalysisBudget(analyzer.limits))
        assert result.stage == "assessed" and report.decision is LearnabilityDecision.LEARN
        assert len(analyzer.decoder.calls) == (4 if phase == "decoder" else 3)
    finally:
        await handle.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("task", ["composition", "novelty", "alignment"])
@pytest.mark.parametrize("locality, denied", [("unknown", False), ("remote", True), ("remote", False)])
async def test_private_structured_meaning_requires_evidence_consent_without_media(composition, task, locality, denied):
    from leapflow.learning.media_contract import ComparedSkillEvidence, CompositionSource
    from leapflow.tools.execution_context import current_tool_context

    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    record, vision = await retain(analyzer, owner, repo, scope)
    try:
        record, _ = await analyzer.assess(record, handle=vision, budget=MediaAnalysisBudget(analyzer.limits))
    finally:
        await vision.aclose()
    meaning = parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
    second = None
    if task == "composition":
        second, vision = await retain(analyzer, owner, repo, scope, content=b"second-owned-demonstration")
        try:
            second, _ = await analyzer.assess(second, handle=vision, budget=MediaAnalysisBudget(analyzer.limits))
        finally:
            await vision.aclose()
        assert second.trajectory_id != record.trajectory_id
    specs = await current_model_specs(owner)
    service = {"composition": "compose", "novelty": "vision", "alignment": "align"}[task]
    owner.publish(tuple(replace(spec, processing_location=locality) if spec.service_id == service else spec for spec in specs))
    handle = await owner.acquire(service)
    try:
        if task == "composition":
            data = asdict(CompositionRequest("owned-composition", "", (
                CompositionSource(record.trajectory_id, meaning, True),
                CompositionSource(second.trajectory_id,
                    parse_evidence(DemonstrationUnderstanding, second.manifest.understanding_json), True))).with_instruction())
        elif task == "alignment":
            original = DemonstrationUnderstandingContract.parse_request(
                {key: requests[1][0][key] for key in UnderstandingRequest.__dataclass_fields__})
            topology, _ = topology_fixture()
            data = asdict(AlignmentRequest(meaning, topology, original.views, (),
                GovernedFlowAligner.revision(handle), "policy").with_instruction())
        else:
            data = {key: requests[1][0][key] for key in UnderstandingRequest.__dataclass_fields__}
            original = DemonstrationUnderstandingContract.parse_request(data)
            data = asdict(replace(original, overview=(), prior_understanding=(meaning,),
                compared_skills=(ComparedSkillEvidence("skill:revision:digest", "Readiness procedure and its outcome"),)).with_instruction())
        before = len(requests)
        human.deny_model = denied
        assert handle.contract.sensitive_input and handle.contract.evidence_references(data) == {}
        # Editing a plugin object cannot loosen its already admitted privacy declaration.
        handle.contract.contract.sensitive_input = False
        result = await analyzer.consultation.query_owned(handle, data, {}, budget=ActiveCallBudget(5))
        if denied:
            assert not result["ok"] and result["failure_class"] == "authorization", result
            assert result["failure_code"] == "permission_denied"
            assert len(requests) == before
        else:
            assert result["ok"], result
            assert len(requests) == before + 1
            assert requests[-1][0]["artifact_order"] == []
            assert all(part["type"] == "text" for part in requests[-1][1])
            prompts = len(human.requests)
            repeated = await analyzer.consultation.query_owned(handle, data, {}, budget=ActiveCallBudget(5))
            assert repeated["ok"] and len(human.requests) == prompts
            current_tool_context().orchestrator.grants.revoke_where(
                lambda grant: grant.action_kind == "network.fetch", binding={"session_id": scope.session_id})
            human.deny_model = True
            refused = await analyzer.consultation.query_owned(handle, data, {}, budget=ActiveCallBudget(5))
            assert refused["failure_code"] == "permission_denied" and len(requests) == before + 2
        action = human.requests[-1].action
        assert action.metadata["sensitive_payload"] is True
        assert action.metadata["approval_binding"]["evidence_scope"] == "evidence"
        assert ("locality undeclared" in human.requests[-1].display["summary"]) is (locality == "unknown")
        assert (await repo.load(record.trajectory_id, scope=scope)) == record
        if second is not None:
            assert (await repo.load(second.trajectory_id, scope=scope)) == second
        assert analyzer.cache.list_entries(category="media_learning") == []
    finally:
        handle.contract.contract.sensitive_input = True
        await handle.aclose()


@pytest.mark.asyncio
async def test_parent_work_budget_is_charged_and_limits_child():
    parent = ActiveCallBudget(.02)
    child = ActiveCallBudget(1, parent=parent)
    with pytest.raises(TimeoutError):
        await child.run(asyncio.sleep(.1))
    assert parent.remaining <= 0 and .9 < child.remaining < 1
    with pytest.raises(TimeoutError):
        await child.run(asyncio.sleep(0))


@pytest.mark.asyncio
async def test_media_budget_config_roundtrip(composition, monkeypatch):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    config = ConfigService(settings)
    view = config.describe("learning.media_import")
    assert view.category == "Learning" and view.hot_reload == "yes"
    assert "max_model_calls" in view.description and "JSON" in view.value_hint
    config.set("learning.media_import", '{"max_sources":2,"max_model_calls":3}')
    updated = load_config()
    assert MediaImportLimits.from_settings(updated).max_sources == 2
    assert MediaImportLimits.from_settings(updated).max_model_calls == 3
    assert analyzer.limits.max_sources == 4  # existing operation snapshot does not change
    for value in ('{"max_sources":true}', '{"analysis_timeout_s":0}', '{"unknown":1}', '[]', 'bad'):
        with pytest.raises(ValueError):
            config.set("learning.media_import", value)
    monkeypatch.setenv("LEAPFLOW_LEARNING_MEDIA_IMPORT", '{"max_frames":false}')
    with pytest.raises(ValueError):
        load_config()


def topology_fixture(*, workcell="node/cell", selected=True, available=True, full=True, calibration=1):
    spec = SkillSpec("observe", "1", "Observe the declared readiness signal", {"type": "object"},
                     effect="read", motion_allowed=False)
    entry = {**spec.to_dict(), "available": available}
    if not full:
        entry.pop("provides_when")
    cell = {"workcell": workcell, "roles": {"camera": "declared-camera"}, "calibration": {"camera": calibration},
            "skills": [entry], "declarations": {"share_frames": True, "models": {"vision": "bound-model"}}}
    tools = ({"function": {"name": "hw_skill_run"}},)
    return project_topology(tools, (cell,), selected_workcell=workcell if selected else ""), cell


def alignment_result(request, branch="learn"):
    data = DemonstrationAlignmentContract.parse_request(
        {key: request[key] for key in AlignmentRequest.__dataclass_fields__})
    topology = data.topology
    ref = topology.capabilities[0].reference if topology.capabilities else ""
    refs = tuple(item.evidence_ref for item in data.views)
    chain = (ref,) if ref else ()
    match = FlowMatch("readiness", "matched", (),
        chain, chain, ("Readiness is visible",), ("Check readiness before continuing",), evidence_refs=refs)
    if branch == "contracts":
        match = replace(match, status="adaptation_required", capability_chain=tuple(item.reference for item in topology.capabilities if item.workcell),
            adaptations=("Use declared-camera through bound-model rather than historical frame " + refs[0],),
            unresolved_requirements=("Obtain current causal evidence before proceeding",))
    if branch == "observation-gap":
        match = replace(match, status="blocked", role_correspondences=(), required_observations=(),
                        unresolved_requirements=("The selected workcell has no available readiness observation",))
    elif not topology.capabilities or not topology.selected_workcell:
        gap = ("Declare an eligible current readiness observation before execution" if not topology.capabilities
               else "Choose a workcell only if it changes the observation binding")
        match = replace(match, status="unresolved", role_correspondences=(),
                        capability_chain=(), required_observations=(), unresolved_requirements=(gap,))
    result = FlowAlignment(data.understanding.content_digest(), topology.content_digest(), topology.selected_workcell,
        topology.compared_workcells, (match,), ("readiness",), model_revision=data.model_revision,
        policy_revision=data.policy_revision, live_evidence_refs=tuple(item.evidence_ref for item in data.live_views))
    if branch in {"scene", "scene-repeat", "historical", "historical-repeat"}:
        refined = bool(data.live_views) if branch.startswith("scene") else any("refinement_" in view.label for view in data.views)
        if not refined or branch.endswith("repeat"):
            gap = replace(match, status="unresolved", unresolved_requirements=("A decisive comparison remains unobserved",))
            result = replace(result, matches=(gap,))
            if branch.startswith("scene"):
                result = replace(result, observation_requests=(ObservationRefinement("readiness",
                    "Is the declared readiness indication visible in the current scene?", ref, '{"camera":"camera"}'),))
            else:
                result = replace(result, historical_requests=(HistoricalRefinement("readiness",
                    "What is visible in the decisive middle interval?", SourceInterval(2, 3)),))
        elif data.live_views:
            result = replace(result, matches=(replace(match, evidence_refs=(*refs, data.live_views[0].evidence_ref)),))
    if branch == "invented-capability":
        result = replace(result, matches=(replace(match, capability_chain=("other-node/cell::invented",)),))
    return asdict(result)


@pytest.mark.asyncio
async def test_primary_alignment_progressive_catalog_preserves_contracts_and_context_bound(composition):
    from leapflow.hardware.skills.builtin.motion import skills as motion_skills
    from leapflow.hardware.skills.builtin.scene import Lift, Snapshot
    from leapflow.hardware.skills.builtin.sequence import skills as sequence_skills
    from tests._harness.skill_stubs import WORKCELL_YAML

    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    settings = replace(settings, llm_context_length=32768)
    owner.publish_primary(owner.prepare_primary(settings))
    budget = MediaAnalysisBudget(analyzer.limits)
    operation = await owner.acquire_primary_operation(
        ("demonstration_understanding", "demonstration_alignment"),
        limits=analyzer.limits, charge_request=budget.charge_request)
    try:
        handle = operation.handle("demonstration_understanding")
        record = await repo.retain(AcquiredMedia(scope, "local", hashlib.sha256(b"source").hexdigest(),
            "video/mp4", b"source"), METADATA, goal="Observe readiness", analysis_revision=analyzer.revision(handle))
        record, _ = await analyzer.assess(record, handle=handle, budget=budget)
        declared = [skill.spec.to_dict() for skill in (*motion_skills(), *sequence_skills(), Snapshot(), Lift())]
        cell = {**WORKCELL_YAML, "workcell": "node/cell", "skills": [
            {**entry, "available": True} for entry in declared]}
        tools = ({"function": {"name": "hw_skill_run"}},)
        full_topology = project_topology(tools, (cell,), selected_workcell="node/cell")
        compact = workcell_view("node", {**cell, "workcell": "cell"})
        detailed = workcell_view("node", {**cell, "workcell": "cell"}, skill=Snapshot().spec.skill_id)
        compact["skills"] = [next((detail for detail in detailed["skills"] if detail["skill_id"] == item["skill_id"]), item)
            for item in compact["skills"]]
        topology = project_topology(tools, (compact,), selected_workcell="node/cell")
        mode["branch"] = "observation-gap"
        aligned = await GovernedFlowAligner(repo, analyzer.consultation, analyzer.cache, analyzer.limits).align(
            record, topology=topology, handle=operation.handle("demonstration_alignment"), budget=budget)
        data = {key: requests[-1][0][key] for key in AlignmentRequest.__dataclass_fields__}
        request = DemonstrationAlignmentContract.parse_request(data)
        assert request.topology == topology and request.understanding == parse_evidence(
            DemonstrationUnderstanding, record.manifest.understanding_json)
        assert len(request.topology.capabilities) == len(declared)
        complete = [item for item in request.topology.capabilities if item.contract_complete]
        assert len(complete) == 1
        assert json.loads(complete[0].declaration_json)["args_schema"] == Snapshot().spec.args_schema
        assert all(not item.contract_complete for item in request.topology.capabilities if item not in complete)
        assert len(request.views) <= 16 and len(requests[-1][1]) == 2
        assert request.reinspected_labels == () and requests[-1][0]["artifact_order"] == []
        assert request.with_instruction() == request
        assert json.loads(request.instruction.rsplit("\n", 1)[-1])["structural_digest"] == topology.content_digest()
        assert aligned.manifest.understanding_json == record.manifest.understanding_json
        assert parse_evidence(FlowAlignment, aligned.manifest.alignment_json).matches[0].status != "matched"
        changed = {**data, "instruction": data["instruction"] + " omitted obligations"}
        with pytest.raises(ValueError, match="canonical pinned prompt"):
            DemonstrationAlignmentContract().validate_input(changed)
        full = await GovernedFlowAligner(repo, analyzer.consultation, analyzer.cache, analyzer.limits).align(
            aligned, topology=full_topology, handle=operation.handle("demonstration_alignment"), budget=budget)
        assert requests[-1][0]["artifact_order"] == []  # Retained semantics need no repeated pixels.
        await operation.aclose()
        owner.publish_primary(owner.prepare_primary(replace(settings, llm_context_length=8192)))
        operation = await owner.acquire_primary_operation(
            ("demonstration_alignment",), limits=analyzer.limits, charge_request=budget.charge_request)
        count = len(requests)
        with pytest.raises(MediaSourceError, match="context or byte budget") as failure:
            await GovernedFlowAligner(repo, analyzer.consultation, analyzer.cache, analyzer.limits).align(
                full, topology=full_topology, handle=operation.handle("demonstration_alignment"), budget=budget)
        assert failure.value.failure.failure_code == "model_invalid_request"
        assert len(requests) == count  # A genuinely smaller admitted context rejects full disclosure before egress.
    finally:
        await operation.aclose()


@pytest.mark.asyncio
async def test_governed_alignment_cache_and_structural_refresh_preserve_understanding(composition):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    record, understanding_handle = await retain(analyzer, owner, repo, scope)
    align_handle = await owner.acquire("align")
    budget = MediaAnalysisBudget(analyzer.limits)
    try:
        record, _ = await analyzer.assess(record, handle=understanding_handle, budget=budget)
        topology, cell = topology_fixture()
        aligner = GovernedFlowAligner(repo, analyzer.consultation, analyzer.cache, analyzer.limits)
        aligned = await aligner.align(record, topology=topology, handle=align_handle, budget=budget)
        result = parse_evidence(FlowAlignment, aligned.manifest.alignment_json)
        assert result.matches[0].status == "matched" and len(requests) == 3
        assert aligned.manifest.understanding_json == record.manifest.understanding_json
        assert aligned.manifest.assessment_json == record.manifest.assessment_json
        assert aligned.manifest.result_json == ""  # alignment is not skill publication
        assert json.loads(aligned.manifest.model_provenance_json)["alignment"]["provenance"]["physical_authority"] is False
        persisted_request = DemonstrationAlignmentContract.parse_request(json.loads(aligned.manifest.alignment_context_json))
        assert persisted_request.instruction == ""
        alignment_request = persisted_request.with_instruction()
        assert requests[-1][0]["instruction"] == alignment_request.instruction
        assert all(item.label.startswith("historical_") for item in alignment_request.views)
        identity = json.loads(alignment_request.instruction.rsplit("\n", 1)[-1])
        assert identity == {key: json.loads(evidence_json(result))[key] for key in (
            "demonstration_revision", "structural_digest", "selected_workcell", "compared_workcells",
            "model_revision", "policy_revision")}
        schema = DemonstrationAlignmentContract().schemas()[1]
        assert {"model_revision", "policy_revision"} <= set(schema["required"])
        assert "never device IDs or placeholders" in alignment_request.instruction
        assert "exact topology capability.reference strings only" in alignment_request.instruction
        assert "current binding keys (workcell/role, / not ::)" in alignment_request.instruction
        assert "Never map a subject to its actuator" in alignment_request.instruction
        assert 'Exact eligible required_observations: ["node/cell::observe"]' in alignment_request.instruction
        assert 'Exact eligible observation_requests: []' in alignment_request.instruction
        assert 'Exact selected transition IDs: ["readiness"]' in alignment_request.instruction
        assert "an observed historical endpoint stays observed; absent current outcome coverage is current/unverified" in alignment_request.instruction
        assert "current-workcell verification gaps" in alignment_request.instruction
        assert "PARTIAL entity-to-counterpart map" in alignment_request.instruction
        assert "SAME participant position" in alignment_request.instruction
        assert 'Historical entity descriptions: {"indicator":"Readiness indication"}' in alignment_request.instruction
        assert 'Declared current role bindings (identities, not proof of equivalence): {"node/cell/camera":"declared-camera"}' in alignment_request.instruction
        assert result.matches[0].role_correspondences == ()  # An indication is not its sensor.
        from leapflow.learning.media_draft import draft_candidate
        candidate, context = draft_candidate(aligned)
        assert candidate.steps == ["Observe the readiness signal before proceeding"]
        assert candidate.pre_conditions == ["An observable readiness indication exists"]
        assert candidate.post_conditions == ["Readiness was observed"]
        assert context.task.capability_snapshot.references
        assert all(item.category != "historical_gap" or item.blocking_scope == "none"
                   for item in context.task.requirements)
        from leapflow.learning.media_draft import assessment_preview, render_media_result
        preview = assessment_preview(aligned)
        assert preview["alignment"]["matches"][0]["roles"] == []
        rendered = render_media_result({"ok": True, "results": [preview]})
        assert "No declared counterpart bindings" not in rendered
        assert "node/cell" not in rendered
        assert 'Exact prerequisite argument names for complete contracts: {"node/cell::observe":[]}' in alignment_request.instruction
        assert "Empty argument lists mean no pair" in alignment_request.instruction
        assert "prerequisite_bindings MUST be []" in alignment_request.instruction
        assert "Never copy declaration fields such as requires" in alignment_request.instruction
        copied = json.dumps({"requires": json.loads(topology.capabilities[0].declaration_json)["requires"]}, separators=(",", ":"))
        with pytest.raises(ValueError, match="unknown argument"):
            validate_alignment(alignment_request, replace(result, matches=(replace(result.matches[0],
                prerequisite_bindings=((topology.capabilities[0].reference, copied),)),)))
        for restricted in (topology_fixture(full=False)[0], topology_fixture(available=False)[0]):
            assert "Exact eligible required_observations: []" in replace(
                alignment_request, topology=restricted).with_instruction().instruction
        repeated = await aligner.align(await repo.load(record.trajectory_id, scope=scope), topology=topology,
                                      handle=align_handle, budget=budget)
        assert repeated == aligned and len(requests) == 3
        changed, _ = topology_fixture(calibration=2)
        refreshed = await aligner.align(repeated, topology=changed, handle=align_handle, budget=budget)
        assert len(requests) == 4 and len(analyzer.decoder.calls) == 3
        assert refreshed.manifest.understanding_json == record.manifest.understanding_json
        assert parse_evidence(FlowAlignment, refreshed.manifest.alignment_json).structural_digest != result.structural_digest
        assert len(repo.trajectories.load_episodes(record.trajectory_id)) == 1
        assert analyzer.cache.list_entries(category="media_learning") == []
        with pytest.raises(MediaSourceError):
            await repo.checkpoint(refreshed, replace(refreshed.manifest, understanding_json="{}"), stage="understood")
    finally:
        await understanding_handle.aclose()
        await align_handle.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("known_outcome", [True, False])
async def test_transition_starts_never_become_final_document_outcomes(composition, known_outcome):
    from leapflow.learning.doc_generator import EvidenceSkillDocGenerator
    from leapflow.learning.document import SkillDocument, SkillDocParser, SkillDocRenderer
    from leapflow.learning.media_draft import composed_candidate, contribution_document, draft_candidate
    from leapflow.learning.task_artifact import validate_pair

    analyzer, owner, repo, scope, _, _, _, _ = composition
    topology, _ = topology_fixture()
    records, saved = [], []
    align_handle = await owner.acquire("align")
    try:
        for index in range(2):
            record, handle = await retain(analyzer, owner, repo, scope, content=f"source-{index}".encode())
            try:
                record, _ = await analyzer.assess(record, handle=handle, budget=MediaAnalysisBudget(analyzer.limits))
                record = await GovernedFlowAligner(repo, analyzer.consultation, analyzer.cache, analyzer.limits).align(
                    record, topology=topology, handle=align_handle, budget=MediaAnalysisBudget(analyzer.limits))
            finally:
                await handle.aclose()
            saved.append(record)
            request = DemonstrationAlignmentContract.parse_request(json.loads(record.manifest.alignment_context_json))
            first = request.understanding.transitions[0]
            second = replace(first, transition_id="return", before=first.after, after=first.before,
                action=EvidenceClaim("Wait for the initial indication", "inferred", first.evidence_refs),
                effect=first.before[0], ordering_after=(first.transition_id,))
            lesson = replace(request.understanding.lessons[0], transition_ids=(first.transition_id, second.transition_id),
                postconditions=("Initial readiness state restored",) if known_outcome else ())
            meaning = replace(request.understanding, transitions=(first, second), lessons=(lesson,))
            request = replace(request, understanding=meaning, instruction="").with_instruction()
            alignment = parse_evidence(FlowAlignment, record.manifest.alignment_json)
            match = alignment.matches[0]
            matches = tuple(replace(match, transition_id=transition.transition_id,
                expected_conditions=(transition.before[0].text,), verification_conditions=(transition.after[0].text,))
                for transition in (first, second))
            alignment = replace(alignment, demonstration_revision=meaning.content_digest(), matches=matches,
                coverage=tuple(transition.transition_id for transition in (first, second)))
            validate_alignment(request, alignment)
            records.append(replace(record, manifest=replace(record.manifest, understanding_json=evidence_json(meaning),
                alignment_context_json=evidence_json(request), alignment_json=evidence_json(alignment))))
    finally:
        await align_handle.aclose()
    generator = EvidenceSkillDocGenerator()
    candidate, context = draft_candidate(records[0])
    docs = [await generator.generate(candidate, context)]
    tasks = [context.task]
    instructions = "\n".join(docs[0].capability_guidance)
    for capability in request.topology.capabilities:
        card = json.loads(capability.declaration_json).get("card")
        if card:
            assert card not in instructions  # Detailed catalog advice stays out of the portable projection.
            assert all(card not in value for value in docs[0].preconditions)
    joint = DemonstrationComposition("joint", "learn", "Source-qualified lessons share a reversible observation strategy",
        selected_lessons=tuple(SourceLessonRef(record.trajectory_id, "readiness-lesson") for record in records))
    candidate, context = composed_candidate(tuple(records), joint)
    docs.append(await generator.generate(candidate, context))
    tasks.append(context.task)
    base = SkillDocument(name="existing", description="Existing procedure", instructions=["Keep the original procedure"],
        postconditions=["Existing outcome"])
    report = json.loads(records[0].manifest.assessment_json)
    report["details"]["result_branch"] = "evidence_for_existing_skill"
    contribution = replace(records[0], manifest=replace(records[0].manifest, target_skill_ref="skill:existing:1:digest",
        assessment_json=json.dumps(report)))
    docs.append(contribution_document(base, contribution))
    for index, doc in enumerate(docs):
        assert doc is not None
        reloaded = SkillDocParser().parse(SkillDocRenderer().render(doc))
        assert reloaded is not None
        assert not any("Indicator not lit" in value or "Indicator lit" in value for value in reloaded.postconditions)
        assert any("Initial readiness state restored" in value for value in reloaded.postconditions) is known_outcome
        if index < len(tasks):
            task = validate_pair(reloaded, tasks[index].canonical_bytes())
            transitions = task.reference_trajectory.transitions
            assert any(item.transition.transition_id.endswith("readiness")
                and item.transition.before[0].text == "Indicator not lit" for item in transitions)
            assert any(item.transition.transition_id.endswith("return")
                and item.transition.before[0].text == "Indicator lit" for item in transitions)
            advice = task.capability_snapshot.references
            assert any(item.transition_id.endswith("readiness") and item.verification == ("Indicator lit",)
                       for item in advice)
            assert any(item.transition_id.endswith("return") and item.verification == ("Indicator not lit",)
                       for item in advice)
        else:
            assert any("readiness" in value and "Indicator not lit" in value for value in reloaded.preconditions)
            assert any("return" in value and "Indicator lit" in value for value in reloaded.preconditions)
            assert any("Verification obligation for transition" in value and "readiness" in value for value in reloaded.instructions)
            assert any("Verification obligation for transition" in value and "return" in value for value in reloaded.instructions)
    if not known_outcome:
        assert all(any("Task postconditions are unknown" in value for value in doc.postconditions) for doc in docs[:2])
    assert base.instructions == ["Keep the original procedure"] and base.postconditions == ["Existing outcome"]
    assert docs[-1].postconditions[0] == "Existing outcome"
    for record in saved:
        assert await repo.load(record.trajectory_id, scope=scope) == record  # Projection never rewrites saved evidence.


@pytest.mark.asyncio
@pytest.mark.parametrize("image_capacity", [0, 1])
async def test_alignment_media_infeasibility_precedes_consent_and_byte_reads(composition, monkeypatch, image_capacity):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    record, understanding_handle = await retain(analyzer, owner, repo, scope)
    try:
        budget = MediaAnalysisBudget(analyzer.limits)
        record, _ = await analyzer.assess(record, handle=understanding_handle, budget=budget)
        record, refinement_labels = await analyzer.refine(record,
            HistoricalRefinement("readiness", "Inspect the unresolved middle", SourceInterval(2, 3)),
            handle=understanding_handle, budget=budget, image_slots=2, video_slots=0)
        assert len(refinement_labels) == 2
    finally:
        await understanding_handle.aclose()
    specs = await current_model_specs(owner)
    owner.publish(tuple(replace(spec, media=replace(spec.media, max_images=image_capacity))
                        if spec.service_id == "align" else spec for spec in specs))
    align_handle = await owner.acquire("align")
    reads = []
    original = CacheManager.read_session_entry

    def read_entry(cache, entry, **kwargs):
        reads.append(entry.entry_id)
        return original(cache, entry, **kwargs)

    monkeypatch.setattr(CacheManager, "read_session_entry", read_entry)
    prompts = len(human.requests)
    try:
        topology, _ = topology_fixture()
        aligner = GovernedFlowAligner(repo, analyzer.consultation, analyzer.cache, analyzer.limits)
        with pytest.raises(MediaSourceError) as error:
            await aligner.align(record, topology=topology, handle=align_handle,
                                budget=MediaAnalysisBudget(analyzer.limits),
                                refinement_labels=refinement_labels)
        assert error.value.failure.failure_code == "media_unsupported"
        assert len(human.requests) == prompts
        assert reads == [] and len(requests) == 2
        retained = await repo.load(record.trajectory_id, scope=scope)
        assert retained.manifest.understanding_json == record.manifest.understanding_json
        assert retained.manifest.assessment_json == record.manifest.assessment_json
        assert retained.manifest.alignment_json == retained.manifest.result_json == ""
        assert analyzer.cache.list_entries(category="media_learning") == []
    finally:
        await align_handle.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("branch", ["invented-capability", "denied", "lossy", "unavailable", "budget"])
async def test_alignment_refusal_preserves_evidence_and_never_publishes(composition, branch):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    record, understanding_handle = await retain(analyzer, owner, repo, scope)
    align_handle = await owner.acquire("align")
    try:
        record, _ = await analyzer.assess(record, handle=understanding_handle, budget=MediaAnalysisBudget(analyzer.limits))
        topology, cell = topology_fixture(full=branch != "lossy", available=branch != "unavailable")
        mode["branch"] = branch
        human.deny_model = branch == "denied"
        budget = MediaAnalysisBudget(analyzer.limits)
        if branch == "budget":
            budget.remaining_calls = 0
        aligner = GovernedFlowAligner(repo, analyzer.consultation, analyzer.cache, analyzer.limits)
        with pytest.raises(MediaSourceError):
            await aligner.align(record, topology=topology, handle=align_handle, budget=budget)
        current = await repo.load(record.trajectory_id, scope=scope)
        assert current.manifest.alignment_json == current.manifest.result_json == ""
        assert current.manifest.understanding_json == record.manifest.understanding_json
        assert analyzer.cache.list_entries(category="media_learning") == []
    finally:
        await understanding_handle.aclose()
        await align_handle.aclose()


def test_topology_digest_excludes_readings_and_keeps_declaration_versions():
    topology, cell = topology_fixture()
    tools = ({"function": {"name": "hw_skill_run"}},)
    transient = {**cell, "joint_positions": [42], "observed_at": 200, "scene": {"object_id": "expires"}}
    assert project_topology(tools, (transient,), selected_workcell="node/cell").content_digest() == topology.content_digest()
    for changed in ({**cell, "calibration": {"camera": 2}}, {**cell, "roles": {"camera": "other"}},
                    {**cell, "declarations": {"share_frames": False}}):
        assert project_topology(tools, (changed,), selected_workcell="node/cell").content_digest() != topology.content_digest()
    assert project_topology((), (cell,), selected_workcell="node/cell").capabilities == ()
    host = {"name": "hw_skill_run", "parameters": {"type": "object"},
            "x_leapflow": {"execution_policy": "mutating_once"}}
    host_topology = project_topology(({"function": host},), (cell,), selected_workcell="node/cell")
    assert "parameters" not in json.loads(host_topology.structure_json)["node/cell"]["host_tool"]
    assert host_topology.capabilities == topology.capabilities
    for changed_host in ({**host, "parameters": {"type": "object", "required": ["workcell"]}},
                         {**host, "x_leapflow": {"execution_policy": "read_only"}}):
        assert project_topology(({"function": changed_host},), (cell,),
            selected_workcell="node/cell").content_digest() != host_topology.content_digest()
    with pytest.raises(MediaSourceError):
        project_topology(tools, (cell,), selected_workcell="another/cell")
    selected = workcell_view("node", {**cell, "workcell": "cell"}, skill="observe")
    projected = project_topology(tools, (selected,), selected_workcell="node/cell")
    assert projected.capabilities[0].contract_complete
    assert json.loads(projected.structure_json)["node/cell"]["declarations"] == cell["declarations"]
    compact = workcell_view("node", {**cell, "workcell": "cell"})
    compact_topology = project_topology(tools, (compact,), selected_workcell="node/cell")
    assert not compact_topology.capabilities[0].contract_complete
    assert all(value is not None for value in json.loads(compact_topology.capabilities[0].declaration_json).values())
    full_declaration = json.loads(projected.capabilities[0].declaration_json)
    assert full_declaration["leased"] is False and full_declaration["motion_allowed"] is False
    _, legacy = topology_fixture(full=False)
    legacy_view = workcell_view("node", {**legacy, "workcell": "cell"}, skill="observe")
    assert not project_topology(tools, (legacy_view,), selected_workcell="node/cell").capabilities[0].contract_complete


def test_selected_workcell_projection_preserves_contracts_without_broad_disclosure():
    _, cell = topology_fixture()
    entry = cell["skills"][0]
    entry.update(requires=["role:camera"], provides=["record:readiness"], provides_when=["valid"],
                 leased=False, motion_allowed=False, region="bootstrap_until_measured", bounded_planning=False)
    cell["skills"].append({**entry, "skill_id": "other"})
    selected = workcell_view("node", {**cell, "workcell": "cell"}, skill="observe")
    assert len(selected["skills"]) == 1
    card = selected["skills"][0]
    for key in ("args_schema", "requires", "provides", "provides_when", "leased",
                "motion_allowed", "region", "bounded_planning", "effect", "consent", "evidence_media"):
        assert card[key] == entry[key]
    assert selected["declarations"] == cell["declarations"]
    projected = project_topology(({"function": {"name": "hw_skill_run"}},), (selected,), selected_workcell="node/cell")
    assert projected.capabilities[0].contract_complete
    declaration = json.loads(projected.capabilities[0].declaration_json)
    for key in ("requires", "provides", "provides_when", "leased", "motion_allowed", "region", "bounded_planning"):
        assert declaration[key] == entry[key]
    compact = workcell_view("node", {**cell, "workcell": "cell"})
    assert len(compact["skills"]) == 2 and "declarations" not in compact
    for card in compact["skills"]:
        assert "args" in card
        for key in ("requires", "provides", "provides_when", "motion_allowed"):
            assert card[key] == entry[key]  # Discover task-equivalent chains without broad schemas.
        assert not set(card) & {"args_schema", "leased", "region", "bounded_planning"}


@pytest.mark.parametrize("missing", ["args_schema", "requires", "provides", "provides_when", "leased", "motion_allowed"])
def test_selected_workcell_projection_does_not_invent_missing_contracts(missing):
    _, cell = topology_fixture()
    cell["skills"][0].pop(missing)
    cell.pop("declarations")
    selected = workcell_view("node", {**cell, "workcell": "cell"}, skill="observe")
    assert "declarations" not in selected
    if missing == "args_schema":
        assert selected["skills"][0][missing] is None
    else:
        assert missing not in selected["skills"][0]
    projected = project_topology(({"function": {"name": "hw_skill_run"}},), (selected,), selected_workcell="node/cell")
    assert not projected.capabilities[0].contract_complete


@pytest.mark.parametrize("projection", ["node", "host"])
@pytest.mark.parametrize("changed", [
    {"requires": "role:camera"}, {"provides": [42]}, {"provides_when": {"valid": True}},
    {"args_schema": []}, {"leased": "false"}, {"motion_allowed": 0},
    {"effect": "unknown"}, {"consent": "always"}, {"provides": ["invented:authority"]},
])
def test_malformed_selected_node_contract_cannot_establish_a_match(changed, projection):
    topology, cell = topology_fixture()
    cell["skills"][0].update(changed)
    if projection == "host":
        cell = workcell_view("node", {**cell, "workcell": "cell"}, skill="observe")
    projected = project_topology(({"function": {"name": "hw_skill_run"}},), (cell,), selected_workcell="node/cell")
    assert projected.capabilities[0].available  # Preserve the node's reported readiness separately.
    assert not projected.capabilities[0].contract_complete


@pytest.mark.asyncio
async def test_alignment_unselected_workcell_does_not_bind_and_live_descriptor_cannot_fabricate_observation(composition):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    record, understanding_handle = await retain(analyzer, owner, repo, scope)
    align_handle = await owner.acquire("align")
    try:
        record, _ = await analyzer.assess(record, handle=understanding_handle, budget=MediaAnalysisBudget(analyzer.limits))
        topology, cell = topology_fixture(selected=False)
        aligner = GovernedFlowAligner(repo, analyzer.consultation, analyzer.cache, analyzer.limits)
        result = await aligner.align(record, topology=topology, handle=align_handle,
                                     budget=MediaAnalysisBudget(analyzer.limits))
        assert parse_evidence(FlowAlignment, result.manifest.alignment_json).selected_workcell == ""
        selected, _ = topology_fixture()
        # Retained historical pixels cannot masquerade as a fresh production snapshot.
        import time
        entry = analyzer.cache.persist_session_content(b"\xff\xd8\xffhistorical", workspace_id=scope.workspace_id,
            session_id=scope.session_id, category="media_learning", source="demonstration", suffix=".jpg",
            expires_at=time.time() + 60, monotonic_deadline=time.monotonic() + 60, max_session_bytes=1024,
            metadata={"record": {"value": {"historical": True}}})
        view = LiveAlignmentView("live", entry.entry_id, "node/cell", time.time() - 1, entry.expires_at, "invented")
        calls = len(requests)
        with pytest.raises(MediaSourceError) as error:
            await aligner.align(result, topology=selected, handle=align_handle,
                budget=MediaAnalysisBudget(analyzer.limits), live_views=(view,))
        assert error.value.failure.failure_code == "invalid_evidence" and len(requests) == calls
        analyzer.cache.discard_session_content(entry)
    finally:
        await understanding_handle.aclose()
        await align_handle.aclose()


@pytest.mark.asyncio
async def test_alignment_structural_validation_and_cancellation(composition):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    record, understanding_handle = await retain(analyzer, owner, repo, scope)
    align_handle = await owner.acquire("align")
    try:
        record, _ = await analyzer.assess(record, handle=understanding_handle, budget=MediaAnalysisBudget(analyzer.limits))
        topology, cell = topology_fixture()
        aligner = GovernedFlowAligner(repo, analyzer.consultation, analyzer.cache, analyzer.limits)
        aligned = await aligner.align(record, topology=topology, handle=align_handle,
                                      budget=MediaAnalysisBudget(analyzer.limits))
        request = DemonstrationAlignmentContract.parse_request(json.loads(aligned.manifest.alignment_context_json))
        result = parse_evidence(FlowAlignment, aligned.manifest.alignment_json)
        match = result.matches[0]
        variants = [replace(result, selected_workcell="other/cell"), replace(result, structural_digest="changed"),
            replace(result, coverage=()), replace(result, matches=()), replace(result, matches=(match, match)),
            replace(result, matches=(replace(match, evidence_refs=("foreign",)),)),
            replace(result, matches=(replace(match, role_correspondences=(("invented", "node/cell/camera"),)),)),
            replace(result, matches=(replace(match, verification_conditions=()),))]
        for invalid in variants:
            with pytest.raises(ValueError):
                validate_alignment(request, invalid)
        # A copied digest that slipped names the field, so the repair knows what to restore.
        with pytest.raises(ValueError, match="scope: structural_digest"):
            validate_alignment(request, replace(result, structural_digest="changed"))
        gap = replace(result, matches=(replace(match, status="unresolved", unresolved_requirements=("Inspect decisive evidence",)),))
        for restricted in (topology_fixture(full=False)[0], topology_fixture(available=False)[0]):
            with pytest.raises(ValueError, match="available complete"):
                validate_alignment(replace(request, topology=restricted),
                    replace(gap, structural_digest=restricted.content_digest()))
        question = HistoricalRefinement("readiness", "What changed in this interval?", SourceInterval(2, 3))
        validate_alignment(request, replace(gap, historical_requests=(question,)))
        for invalid in (replace(result, historical_requests=(question,)),
                        replace(gap, historical_requests=(replace(question, transition_id="foreign"),)),
                        replace(gap, historical_requests=(replace(question, interval=SourceInterval(7, 9)),)),
                        replace(gap, historical_requests=(replace(question, question=" "),)),
                        replace(gap, historical_requests=(question, question))):
            with pytest.raises(ValueError):
                validate_alignment(request, invalid)
        # Refresh under a changed binding can be cancelled without losing the last
        # complete alignment or relabeling historical evidence as a runtime action.
        changed, _ = topology_fixture(calibration=2)
        mode.update(branch="cancel", entered=asyncio.Event())
        running = asyncio.create_task(aligner.align(aligned, topology=changed, handle=align_handle,
                                                   budget=MediaAnalysisBudget(analyzer.limits)))
        await asyncio.wait_for(mode["entered"].wait(), 2)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        interrupted = await repo.load(record.trajectory_id, scope=scope)
        assert interrupted.stage == "interrupted"
        assert interrupted.manifest.alignment_json == interrupted.manifest.alignment_context_json == ""
        assert json.loads(interrupted.manifest.model_provenance_json)["previous_alignment_manifest"] == aligned.manifest_ref.to_dict()
        assert json.loads(repo.artifacts.get_bytes(aligned.manifest_ref))["alignment_json"] == aligned.manifest.alignment_json
        assert interrupted.manifest.understanding_json == aligned.manifest.understanding_json
        assert analyzer.cache.list_entries(category="media_learning") == []
    finally:
        await understanding_handle.aclose()
        await align_handle.aclose()


@pytest.mark.asyncio
async def test_alignment_accepts_real_admitted_live_export_but_never_reuses_expired_pixels(composition):
    import base64
    import io
    import time
    from PIL import Image
    from leapflow.hardware.snapshot_evidence import SnapshotEvidenceService, export_snapshot_result

    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    record, understanding_handle = await retain(analyzer, owner, repo, scope)
    align_handle = await owner.acquire("align")
    runtime = replace(settings, hardware_share_frames=True)
    sink = SnapshotEvidenceService(lambda: runtime, repo.signals)
    try:
        record, _ = await analyzer.assess(record, handle=understanding_handle, budget=MediaAnalysisBudget(analyzer.limits))
        content = io.BytesIO()
        Image.new("RGB", (8, 8), (20, 30, 40)).save(content, format="PNG")
        shot = {"frame": "live-frame", "capture_id": "live-capture", "camera": "camera",
                "observed_at": time.time(), "valid_for_s": 60, "validity_timebase": "node_remaining_duration",
                "image": {"mime": "image/png", "data": base64.b64encode(content.getvalue()).decode()}}
        exported = await export_snapshot_result(sink, {"ok": True, "result": shot},
            workcell="node/cell", started_at=time.monotonic(), share_frames=True)
        assert exported["ok"], exported
        reference = exported["evidence"]
        view = LiveAlignmentView("live_scene", reference["artifact_id"], "node/cell", reference["observed_at"],
                                 reference["expires_at"], reference["observation_id"])
        topology, cell = topology_fixture()
        aligner = GovernedFlowAligner(repo, analyzer.consultation, analyzer.cache, analyzer.limits)
        aligned = await aligner.align(record, topology=topology, handle=align_handle,
                                     budget=MediaAnalysisBudget(analyzer.limits), live_views=(view,))
        assert parse_evidence(FlowAlignment, aligned.manifest.alignment_json).live_evidence_refs == (reference["artifact_id"],)
        request, blocks = requests[-1]
        assert request["live_views"][0]["observed_at"] == reference["observed_at"]
        assert request["artifact_order"] == ["live_scene"]
        assert request["reinspected_labels"] == [] and request["views"]
        assert [block["type"] for block in blocks] == ["text", "text", "text", "image_url"]
        assert "live_scene" in blocks[2]["text"]
        # A cached match cannot renew a production observation's freshness lease.
        entry = analyzer.cache.resolve_session_entry(reference["artifact_id"], workspace_id=scope.workspace_id,
            session_id=scope.session_id, max_bytes=analyzer.limits.max_frame_bytes)
        analyzer.cache.discard_session_content(entry)
        calls = len(requests)
        with pytest.raises(MediaSourceError):
            await aligner.align(aligned, topology=topology, handle=align_handle,
                                budget=MediaAnalysisBudget(analyzer.limits), live_views=(view,))
        assert len(requests) == calls
        assert (await repo.load(record.trajectory_id, scope=scope)).manifest.understanding_json == record.manifest.understanding_json
    finally:
        await sink.aclose()
        await understanding_handle.aclose()
        await align_handle.aclose()


def _replay_visual_pair_response(store, payload, data, visible):
    """Author only provider semantics; replay the persisted wire response, not domain state."""
    from tests._harness.cassette import CassetteRecord, fingerprint, normalize_request
    from tests._harness.cassette_proxy import CassetteProxy, answer

    if "topology" in data:
        result = parse_evidence(FlowAlignment, alignment_result(data))
        match = result.matches[0]
        match = replace(match, status="matched" if visible else "unresolved",
            expected_conditions=("A current readiness indication needs an independent scene selector",),
            verification_conditions=("Observe the selected current indication before concluding readiness",),
            adaptations=("Locate the current indication independently of its historical image position",),
            unresolved_requirements=() if visible else ("The current indication is occluded; obtain an unobstructed observation",),
            evidence_refs=(*match.evidence_refs, data["live_views"][0]["evidence_ref"]))
        result = asdict(replace(result, matches=(match,)))
    else:
        understanding = parse_evidence(DemonstrationUnderstanding, visual_result(data, "learn"))
        transition = understanding.transitions[0]
        before = replace(transition.before[0], text="The selected historical indication is red")
        after = replace(transition.after[0], text="The selected historical indication is green")
        transition = replace(transition, before=(before,), after=(after,), effect=after,
            action=replace(transition.action, text="Wait for the selected readiness indication to change"))
        result = asdict(replace(understanding, transitions=(transition,)))
    response = answer(json.dumps(result)).render(stream=False, model=payload["model"])
    store.put(CassetteRecord(fingerprint(payload), normalize_request(payload), (response,),
        note="Synthetic readiness video/live-image rubric; not live visual-quality evidence"))
    store.reload()
    replay = CassetteProxy(store, mode="replay", max_calls=1)
    replayed = replay.handle_chat(payload)
    assert not replay.stats.misses and replay.stats.upstream_calls == 0
    return httpx.Response(replayed.status, content=replayed.body, headers={"content-type": replayed.content_type})


@pytest.mark.asyncio
@pytest.mark.parametrize("visible", [True, False], ids=["relocated-visible", "occluded-gap"])
async def test_primary_real_video_live_pair_preserves_correspondence_rubric(composition, tmp_path, visible):
    """Real decoding and admitted live pixels, with authored cassette judgments, never motion."""
    import base64
    import io
    import shutil
    import time
    from PIL import Image, ImageDraw
    from tests._harness.cassette import CassetteStore
    from leapflow.hardware.snapshot_evidence import SnapshotEvidenceService, export_snapshot_result
    from leapflow.learning.doc_generator import EvidenceSkillDocGenerator
    from leapflow.learning.media_draft import draft_candidate
    from leapflow.perception.video.media import FFmpegMediaDecoder, _run

    encoder = shutil.which("ffmpeg")
    if not encoder or not shutil.which("ffprobe"):
        pytest.skip("Representative video/live-image qualification requires configured ffmpeg and ffprobe")
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    source = tmp_path / "readiness-relation.mp4"
    await _run((encoder, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "lavfi", "-i", "color=c=black:s=128x96:r=5:d=1,drawbox=x=20:y=20:w=24:h=24:color=red:t=fill",
        "-f", "lavfi", "-i", "color=c=black:s=128x96:r=5:d=1,drawbox=x=20:y=20:w=24:h=24:color=green:t=fill",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", str(source)), output_limit=65536, timeout_s=15)
    analyzer.decoder = FFmpegMediaDecoder()
    budget = MediaAnalysisBudget(analyzer.limits)
    facts = await analyzer.decoder.probe(source, limits=analyzer.limits, budget=budget.work)
    await analyzer.decoder.validate(source, limits=analyzer.limits, budget=budget.work)
    content = source.read_bytes()
    owned_source = AcquiredMedia(scope, "local", hashlib.sha256(content).hexdigest(), facts.mime, content)
    store = CassetteStore(tmp_path / "pair-cassettes")
    mode["http_response"] = lambda payload, data: _replay_visual_pair_response(store, payload, data, visible)
    operation = await owner.acquire_primary_operation(primary_tasks_for_media(), limits=analyzer.limits,
        charge_request=budget.charge_request)
    sink = SnapshotEvidenceService(lambda: replace(settings, hardware_share_frames=True), repo.signals)
    try:
        await analyzer.consultation.qualify_primary(operation, budget)
        handle = operation.handle("demonstration_understanding")
        record = await repo.retain(owned_source, facts, goal="Observe readiness", analysis_revision=analyzer.revision(handle))
        budget.allocate_coarse((record,), handle)
        record, report = await analyzer.assess(record, handle=handle, budget=budget)
        assert report.decision is LearnabilityDecision.LEARN
        historical = record.manifest.understanding_json
        image = Image.new("RGB", (128, 96), (10, 20, 50))
        ImageDraw.Draw(image).rectangle((75, 45, 99, 69), fill=(0, 220, 0) if visible else (0, 0, 0))
        encoded = io.BytesIO()
        image.save(encoded, format="PNG")
        shot = {"frame": "fresh-scene-frame", "capture_id": "fresh-scene-capture", "camera": "camera",
            "observed_at": time.time(), "valid_for_s": 60, "validity_timebase": "node_remaining_duration",
            "sync": {"synchronized": False}, "objects": {"no_depth": ["look-only"]},
            "image": {"mime": "image/png", "data": base64.b64encode(encoded.getvalue()).decode()}}
        exported = await export_snapshot_result(sink, {"ok": True, "result": shot},
            workcell="node/cell", started_at=time.monotonic(), share_frames=True)
        assert exported["ok"], exported
        ref = exported["evidence"]
        live = LiveAlignmentView("live_scene", ref["artifact_id"], "node/cell", ref["observed_at"],
            ref["expires_at"], ref["observation_id"])
        topology, _ = topology_fixture()
        aligned = await GovernedFlowAligner(repo, analyzer.consultation, analyzer.cache, analyzer.limits).align(
            record, topology=topology, handle=operation.handle("demonstration_alignment"), budget=budget, live_views=(live,))
        result = parse_evidence(FlowAlignment, aligned.manifest.alignment_json)
        match = result.matches[0]
        assert match.status == ("matched" if visible else "unresolved")
        assert bool(match.unresolved_requirements) is not visible
        assert match.role_correspondences == ()  # The indication is not its camera.
        assert match.capability_chain == match.required_observations == ("node/cell::observe",)
        assert match.adaptations and match.verification_conditions
        provenance = json.loads(aligned.manifest.model_provenance_json)["alignment"]["provenance"]
        assert provenance["physical_authority"] is False and provenance["advisory"] is True
        assert result.live_evidence_refs == (ref["artifact_id"],) and ref["artifact_id"] in match.evidence_refs
        data, blocks = requests[-1]
        assert len(blocks) == 2 + 2 * len(data["artifact_order"])
        assert data["artifact_order"][-1] == "live_scene"
        assert all(label in blocks[2 + 2 * index]["text"]
                   for index, label in enumerate(data["artifact_order"]))
        assert all(view["label"].startswith("historical_") for view in data["views"])
        assert all(view["source_time_origin_s"] < facts.duration_s for view in data["views"])
        assert data["live_views"][0]["observed_at"] == ref["observed_at"] > facts.duration_s
        pixels = [Image.open(io.BytesIO(base64.b64decode(block["image_url"]["url"].split(",", 1)[1]))).convert("RGB")
            for block in blocks if block["type"] == "image_url"]
        assert len(pixels) == 1  # Historical meaning is reused without disclosing its pixels again.
        historical_pixels = [Image.open(io.BytesIO(base64.b64decode(block["image_url"]["url"].split(",", 1)[1]))).convert("RGB")
                             for data, blocks in requests if "source_digest" in data
                             for block in blocks if block["type"] == "image_url"]
        red, green = historical_pixels[0].getpixel((32, 32)), historical_pixels[9].getpixel((32, 32))
        assert red[0] > red[1] + 80 and green[1] > green[0] + 80
        assert pixels[-1].getpixel((84, 54)) == ((0, 220, 0) if visible else (0, 0, 0))
        assert pixels[-1].getpixel((32, 32)) == (10, 20, 50)  # Historical position is not a live selector.
        candidate, context = draft_candidate(aligned)
        document = await EvidenceSkillDocGenerator().generate(candidate, context)
        assert document is not None and document.postconditions == ["Readiness was observed"]
        assert "fresh-scene-frame" not in str(document) and "fresh-scene-capture" not in str(document)
        assert aligned.manifest.understanding_json == historical and not aligned.manifest.result_json
        # All ten decodable PTS are already sampled in this two-second source.
        # Reinspection must not duplicate instants; alignment sends only live pixels.
        assert len(requests) == len(store) == 2
        retained_images = sum(item.kind == "image" for item in aligned.manifest.artifacts)
        assert len(requests[0][0]["views"]) == retained_images == 10
        assert not requests[-1][0]["reinspected_labels"]
        assert budget.remaining_frames == analyzer.limits.max_frames - retained_images
        assert all("primary_binding" in item.spec.declaration() for item in operation.handles.values())
    finally:
        await sink.aclose()
        await operation.aclose()
    assert not owner._handles and analyzer.cache.list_entries(category="media_learning") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("catalog_size, foreign", [(3, False), (150, False), (3, True)])
async def test_catalog_always_retrieves_relevant_tools_before_full_projection(composition, catalog_size, foreign):
    from leapflow.learning.alignment_catalog import CallerAlignmentCatalog
    from leapflow.tools.execution_context import current_tool_context

    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    record, handle = await retain(analyzer, owner, repo, scope)
    try:
        record, _ = await analyzer.assess(record, handle=handle, budget=MediaAnalysisBudget(analyzer.limits))
        understanding = parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
    finally:
        await handle.aclose()
    calls = []

    class RetrievalBoundary:
        async def invoke(self, name, arguments, *, call_id):
            calls.append((name, arguments))
            assert name == "tool_search"
            return {"ok": True, "results": [{"name": "foreign" if foreign else "observe_indicator"}]}

    def tool(name):
        return {"function": {"name": name, "description": "Declared observation", "parameters": {"type": "object"},
            "x_leapflow": {"execution_policy": "read_only", "leased": False}}}

    tools = (tool("tool_search"), tool("observe_indicator"), *(tool(f"unrelated_{i}") for i in range(catalog_size - 2)))
    token = set_tool_context(replace(current_tool_context(), capability_catalog=lambda: tools,
                                    tool_invoker=RetrievalBoundary()))
    try:
        budget = MediaAnalysisBudget(analyzer.limits)
        catalog = CallerAlignmentCatalog(analyzer.limits)
        if foreign:
            with pytest.raises(MediaSourceError) as error:
                await catalog.snapshot(understanding, workcell="", budget=budget)
            assert error.value.failure.failure_code == "catalog_invalid"
        else:
            topology = await catalog.snapshot(understanding, workcell="", budget=budget)
            assert [item.reference for item in topology.capabilities] == ["tool::observe_indicator"]
            assert "unrelated_" not in topology.structure_json
            assert len(topology.capabilities) == 1
            assert not topology.capabilities[0].contract_complete
            assert json.loads(topology.capabilities[0].declaration_json)["args_schema"] is None
            selected = await catalog.expand(topology, ("tool::observe_indicator",), budget=budget)
            assert selected.capabilities[0].contract_complete
            assert json.loads(selected.capabilities[0].declaration_json)["args_schema"] == {"type": "object"}
            assert selected.content_digest() != topology.content_digest()
        assert calls == [("tool_search", {"query": understanding.summary, "max_results": 30})]
        assert budget.remaining_reads == analyzer.limits.max_catalog_reads - 1
    finally:
        reset_tool_context(token)


@pytest.fixture
async def finite_import(composition, tmp_path):
    from leapflow.learning.alignment_catalog import CallerAlignmentCatalog
    from leapflow.learning.doc_generator import EvidenceSkillDocGenerator
    from leapflow.learning.media_import import FiniteMediaImporter
    from leapflow.learning.media_source import LocalMediaResolver
    from leapflow.skills.index import SkillIndex
    from leapflow.storage.skill_docs import SkillDocStore
    from leapflow.tools.execution_context import current_tool_context

    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    documents = SkillDocStore(tmp_path / "skills")
    index = SkillIndex(documents.skills_dir)
    topology, cell = topology_fixture()
    # This boundary represents node/tool I/O; catalog selection, contracts,
    # model consultation, approvals, publication and persistence remain real.
    class CatalogBoundary:
        def __init__(self):
            self.calls = []
            self.cell = cell
            self.cells = [cell]
            self.raise_catalog = False
            self.scene_sink = None
            self.scene_response = None

        async def invoke(self, name, arguments, *, call_id):
            self.calls.append((name, arguments))
            if name == "hw_skill_run" and self.scene_sink is not None:
                import time
                from leapflow.hardware.snapshot_evidence import export_snapshot_result
                assert arguments["workcell"] == "node/cell" and arguments["skill"] == "observe"
                return await export_snapshot_result(self.scene_sink, {"ok": True, "result": self.scene_response()},
                    workcell=arguments["workcell"], started_at=time.monotonic(), share_frames=True)
            assert name == "hw_skill_list"  # no actuating capability is admitted
            if self.raise_catalog:
                raise OSError("declared node is unavailable")
            return {"ok": True, "workcells": self.cells}

    port = CatalogBoundary()
    catalog = ({"function": {"name": "hw_skill_run"}},
               {"function": {"name": "hw_skill_list", "description": "Inspect declarations", "parameters": {"type": "object"},
                             "x_leapflow": {"execution_policy": "read_only", "leased": False}}})
    token = set_tool_context(replace(current_tool_context(), capability_catalog=lambda: catalog, tool_invoker=port))
    operation = FiniteMediaImporter(settings=settings, resolvers={"local": LocalMediaResolver()}, decoder=analyzer.decoder,
        evidence=repo, analyzer=analyzer, aligner=GovernedFlowAligner(repo, analyzer.consultation, analyzer.cache, analyzer.limits),
        catalog_factory=lambda: CallerAlignmentCatalog(analyzer.limits), models=owner, cache=analyzer.cache,
        documents=documents, generator=EvidenceSkillDocGenerator(), index=index, claims=set())
    source = tmp_path / "readiness.mp4"
    source.write_bytes(b"historical-source-never-uploaded-whole")
    try:
        yield operation, documents, index, source, port
    finally:
        await operation.aclose()
        reset_tool_context(token)


@pytest.fixture
async def engine_import(composition, tmp_path, monkeypatch):
    from _fixtures.agent_execution import _FixedClassifier
    from test_agent_execution import _OwnedCaptureLLM
    from leapflow.analysis.pipeline import ImitationPipeline
    from leapflow.engine._tool_helpers import build_default_registry
    from leapflow.engine.engine import AgentEngine
    from leapflow.engine.session.session import SessionController
    from leapflow.engine.session.session_factory import build_session_engine
    from leapflow.memory import SemanticMemoryProvider
    from leapflow.perception.video.media import FFmpegMediaDecoder
    from leapflow.platform.mock import MockBridge
    from leapflow.plugins import ToolPluginRegistry
    from leapflow.plugins.scoped_registry import ScopedToolRegistry
    from leapflow.plugins.tool_plugins.media_learning import MediaLearningPlugin
    from leapflow.skills.index import SkillIndex
    from leapflow.skills.injector import SkillInjector
    from leapflow.storage.skill_docs import SkillDocStore
    from leapflow.tools import shell_tools
    from leapflow.tools.execution_context import current_tool_context

    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    settings = replace(settings, native_tool_calling_enabled=True,
                       memory_integration_enabled=True, web_transport="httpx")
    documents = SkillDocStore(tmp_path / "engine-skills")
    index = SkillIndex(documents.skills_dir)
    plugins = ToolPluginRegistry()
    plugins.register(MediaLearningPlugin())
    plugins.bind_runtime(settings=settings, model_services=owner, primary_models=owner, event_bus=repo.signals,
        trajectory_store=repo.trajectories, artifact_store=repo.artifacts,
        doc_store=documents, skill_index=index)
    scoped_plugins = ScopedToolRegistry(plugins)
    scoped_plugins.adopt_existing_plugins()
    plugins.assemble()
    monkeypatch.setattr("leapflow.plugins._registry", plugins)
    monkeypatch.setattr("leapflow.plugins._scoped_registry", scoped_plugins)
    # Only subprocess decoding and the human surface are external boundaries.
    for name in ("probe", "validate", "sample", "clip"):
        async def decode(self, *args, _method=name, **kwargs):
            return await getattr(analyzer.decoder, _method)(*args, **kwargs)
        monkeypatch.setattr(FFmpegMediaDecoder, name, decode)
    previous_gate = shell_tools._approval_gate
    shell_tools.set_approval_gate(current_tool_context().orchestrator)
    llm = _OwnedCaptureLLM(["Import assessment completed"])
    rpc = MockBridge()
    wm = WorkingMemoryProvider(max_tokens=16000)
    semantic = SemanticMemoryProvider(source=settings.duckdb_path)
    registry = build_default_registry(rpc, llm, wm, semantic)
    pipeline = ImitationPipeline(repo.trajectories, rpc=rpc)
    session = SessionController(pipeline, registry)
    base = AgentEngine(settings, rpc, llm, wm, semantic, EpisodicMemoryProvider(),
        registry, _FixedClassifier("complex"), imitation=pipeline, session=session,
        skill_index=index, skill_injector=SkillInjector(documents.skills_dir))
    base.set_event_bus(repo.signals)
    engine = build_session_engine(base, session_id=scope.session_id,
        working_memory=wm, workspace_root=tmp_path)
    try:
        yield engine, llm, documents, index, pipeline, session, registry
    finally:
        await engine.drain_background()
        await scoped_plugins.get_fiber("media_learning").scope.async_dispose()
        shell_tools.set_approval_gate(previous_gate)
        semantic.close()


@pytest.mark.asyncio
async def test_installed_source_adapter_reaches_real_engine_and_withdraws_on_reload(
    composition, engine_import, tmp_path, monkeypatch,
):
    from leapflow.learning.media_source import MediaResolverRegistry, MediaSource
    from leapflow.plugins import get_registry, get_scoped_registry
    from leapflow.plugins.tool_plugins import discover_profile_plugins

    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    engine, llm, documents, index, pipeline, session, registry = engine_import
    mode["branch"] = "skip"
    plugin_file = Path(settings.profile_layout.plugins_dir) / "bounded_media_adapter.py"
    plugin_file.parent.mkdir(parents=True, exist_ok=True)
    plugin_file.write_text('''from leapflow.learning.media_source import HttpMediaResolver

class Resolver(HttpMediaResolver):
    def _select_url(self, trace, source, limits):
        # Installed site adapter reads one bounded declarative reference only.
        if trace.outcome.body == b'<link rel="demonstration" href="/clip.mp4">':
            return "https://93.184.216.34/clip.mp4"
        return super()._select_url(trace, source, limits)

class Plugin:
    plugin_id = "bounded_media_adapter"
    category = "learning"
    dependencies = ["media_source_resolvers", "effect_scope", "settings"]
    tools = []
    def __init__(self):
        self.deps = {}
        self.registered = False
    def bind_runtime(self, **deps):
        self.deps.update(deps)
        if not self.registered and all(key in self.deps for key in self.dependencies):
            undo = self.deps["media_source_resolvers"].register("http", Resolver(self.deps["settings"]))
            self.deps["effect_scope"].effect(undo)
            self.registered = True

plugin = Plugin()
''', encoding="utf-8")
    monkeypatch.setattr("leapflow.config.get_settings", lambda: settings)
    plugins = get_registry()
    adapters = MediaResolverRegistry()
    plugins.bind_runtime(media_source_resolvers=adapters)
    scoped = get_scoped_registry()
    installed = next(item for item in discover_profile_plugins() if item.plugin_id == "bounded_media_adapter")
    fiber = scoped.create_fiber(installed.plugin_id)
    scoped.scoped_register(installed, fiber)
    fiber.activate()
    plugins.bind_runtime(settings=plugins.last_bound_deps["settings"], media_source_resolvers=adapters)
    plugins.publish_plugin_tools(installed)
    pinned = adapters.snapshot({})["http"]
    downloads = []
    content = b"first-owned-adapter-video"
    original_client = httpx.AsyncClient

    async def serve(request):
        downloads.append(request.url.path)
        if request.url.path == "/page":
            return httpx.Response(200, headers={"content-type": "text/html"},
                content=b'<link rel="demonstration" href="/clip.mp4">')
        assert request.url.path == "/clip.mp4"
        return httpx.Response(200, headers={"content-type": "video/mp4"}, content=content)

    class Client(original_client):
        def __init__(self, **kwargs):
            kwargs.setdefault("transport", httpx.MockTransport(serve))
            super().__init__(**kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    try:
        answer = await engine.run('/teach import "https://93.184.216.34/page?token=private"')
        first = engine._last_turn_outcome.executions[-1].result
        assert first["ok"] and first["results"][0]["status"] == "clarification_needed", answer
        record = await repo.load(first["results"][0]["trajectory_id"], scope=scope)
        assert record.manifest.source_digest == hashlib.sha256(content).hexdigest()
        assert len(record.manifest.acquisition) == 2 and "token=private" not in json.dumps(asdict(record.manifest))
        assert downloads == ["/page", "/clip.mp4"] and len(requests) == 2
        assert requests[1][0]["overview"]
        scoped.reload(installed.plugin_id)
        assert adapters.snapshot({})["http"] is not pinned
        with pytest.raises(MediaSourceError) as error:
            await pinned.resolve(MediaSource.parse("https://93.184.216.34/page"), scope=scope, limits=analyzer.limits)
        assert error.value.failure.failure_code == "source_adapter_unavailable"
        content = b"changed-owned-adapter-video"
        await engine.run('/teach "https://93.184.216.34/page"')
        second = engine._last_turn_outcome.executions[-1].result
        assert second["ok"] and second["results"][0]["trajectory_id"] != first["results"][0]["trajectory_id"], second
        assert len(requests) == 4 and downloads == ["/page", "/clip.mp4"] * 2
        scoped.dispose_plugin(installed.plugin_id, prune_metadata=True)
        assert adapters.snapshot({}) == {}
        await engine.run('/teach "https://93.184.216.34/page"')
        refused = engine._last_turn_outcome.executions[-1].result
        assert not refused["ok"] and refused["failure_code"] == "unsupported_source"
        assert len(requests) == 4 and downloads == ["/page", "/clip.mp4"] * 2 + ["/page"]
        assert not documents.load_all() and pipeline.recorder.current_trajectory is None
        assert analyzer.cache.list_entries(category="media_learning") == []
    finally:
        if not scoped.get_fiber(installed.plugin_id).is_disposed:
            scoped.dispose_plugin(installed.plugin_id, prune_metadata=True)
        await scoped.get_fiber("media_learning").scope.async_dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("violation", ["owner", "interval", "digest", "secret", "budget", "type",
    "interval_type", "fact_type", "fact_time", "fact_text", "missing_facts", "too_many_facts", "mime_type"])
async def test_source_adapter_result_is_validated_before_any_admission(composition, finite_import, violation):
    from leapflow.learning.media_source import AcquisitionFact, LocalMediaResolver

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition

    class InvalidAdapter:
        async def resolve(self, selected, **kwargs):
            media = await LocalMediaResolver().resolve(selected, **kwargs)
            if violation == "owner":
                return replace(media, scope=replace(scope, session_id="foreign"))
            if violation == "interval":
                return replace(media, interval=SourceInterval(0, 1))
            if violation == "digest":
                return replace(media, content_digest="0" * 64)
            if violation == "secret":
                return replace(media, acquisition=(AcquisitionFact("https://example.com/v?token=secret", "https://example.com", "public", 1),))
            if violation == "budget":
                await asyncio.Event().wait()
            if violation == "interval_type":
                return replace(media, interval={"start_s": 2, "end_s": 4})
            if violation == "fact_type":
                return replace(media, acquisition=(replace(media.acquisition[0], locator=123),))
            if violation == "fact_time":
                return replace(media, acquisition=(replace(media.acquisition[0], acquired_at=float("nan")),))
            if violation == "fact_text":
                return replace(media, acquisition=(replace(media.acquisition[0], category="x" * 65),))
            if violation == "missing_facts":
                return replace(media, acquisition=())
            if violation == "too_many_facts":
                return replace(media, acquisition=media.acquisition * 100)
            if violation == "mime_type":
                return replace(media, content_type={"mime": "video/mp4"})
            return {"content": media.content}

    operation.resolvers["local"] = InvalidAdapter()
    if violation == "budget":
        operation.limits = replace(operation.limits, acquisition_timeout_s=.02)
    result = await operation.learn_from_media([{"locator": str(source), "start_s": 2, "end_s": 4}])
    assert not result["ok"] and not result["results"], result
    assert result["failure_code"] == ("source_timeout" if violation == "budget" else
        "source_budget" if violation in {"owner", "type"} else "invalid_media")
    if violation == "budget":
        assert result["failure"]["category"] == "retrieval"
    assert "secret" not in json.dumps(result)
    assert not requests and not documents.load_all() and not port.calls and not human.requests
    assert analyzer.cache.list_entries(category="media_learning") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("entry, streaming", [("slash", False), ("slash", True),
    ("concise", False), ("concise", True), ("natural", False), ("natural", True), ("cli", True)])
@pytest.mark.parametrize("branch, expected", [("skip", "clarification_needed"),
    ("ask", "clarification_needed"), ("learn", "draft_saved")])
@pytest.mark.parametrize("source_kind", ["local", "http", "http_ipv6"])
async def test_successful_import_entry_parity(composition, engine_import, tmp_path, monkeypatch, entry, streaming, branch, expected, source_kind):
    import shlex
    from types import SimpleNamespace
    from leapflow.cli.commands.chat import cmd_chat
    from leapflow.cli.commands.teach import media_prompt_from_args
    from leapflow.llm.base import LLMChatResponse, ToolCallInfo

    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    engine, llm, documents, index, pipeline, session, registry = engine_import
    source = tmp_path / "readiness with spaces.mp4"
    content = b"historical-source-never-uploaded-whole"
    source.write_bytes(content)
    locators = {"local": str(source), "http": "https://93.184.216.34/demo.mp4?signature=private",
                "http_ipv6": "http://[::1]:8080/demo.mp4?signature=private"}
    locator = locators[source_kind]
    downloads = []
    if source_kind != "local":
        original_client = httpx.AsyncClient
        async def serve(request):
            downloads.append(request)
            assert request.headers["accept-encoding"] == "identity"
            return httpx.Response(200, headers={"content-type": "video/mp4"}, content=content)
        class Client(original_client):
            def __init__(self, **kwargs):
                kwargs.setdefault("transport", httpx.MockTransport(serve))
                super().__init__(**kwargs)
        monkeypatch.setattr(httpx, "AsyncClient", Client)
    goal = "Readiness condition"
    mode["branch"] = branch
    if entry == "natural":
        request = f"Learn the useful procedure in {locator} for {goal}."
        llm._replies = [LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="media-import",
            name="learn_from_media", arguments={"sources": [locator], "goal": goal})]),
            "Import assessment completed"]
    elif entry == "cli":
        request = media_prompt_from_args(SimpleNamespace(from_video=[locator], goal=goal, skill="", workcell=""))
    else:
        prefix = "/teach import" if entry == "slash" else "/teach"
        request = f"{prefix} {shlex.quote(locator)} --goal {shlex.quote(goal)}"
    original_mode = session.mode
    if entry == "cli":
        assert await cmd_chat(SimpleNamespace(engine=engine, session=session, registry=registry), request, False) == 0
    elif streaming:
        events = [event async for event in engine.run_stream(request)]
        assert any(event.type == "tool_start" and event.content == "learn_from_media" for event in events)
        assert any(event.type == "final" for event in events)
    else:
        await engine.run(request)
    outcome = engine._last_turn_outcome
    imports = [record for record in outcome.executions if record.tool_name == "learn_from_media"]
    assert len(imports) == 1 and imports[0].result["ok"], (outcome.status, outcome.final_answer, llm.calls, session.mode)
    result = imports[0].result["results"][0]
    assert result["status"] == expected, result
    assert imports[0].arguments["sources"] == [locator] and imports[0].arguments["goal"] == goal
    assert outcome.request == request and outcome.status == "completed" and outcome.scope == scope
    assert outcome.skill_invocation is None and not engine._active_skill_invocation
    record = await repo.load(result["trajectory_id"], scope=scope)
    assert record.manifest.goal == goal and record.manifest.admission.scope == scope
    assert len(downloads) == (0 if source_kind == "local" else 1)
    if source_kind == "http_ipv6":
        assert record.manifest.acquisition[0].origin == "http://[::1]:8080"
    assert "signature" not in str(asdict(record.manifest)) and "private" not in str(record.manifest.acquisition)
    assert record.manifest.understanding_json and record.manifest.assessment_json
    assert repo.trajectories.load_trajectory(record.trajectory_id).steps == []
    assert session.mode == original_mode and pipeline.recorder.current_trajectory is None
    assert len(llm.calls) == (2 if entry == "natural" else 0)
    assert len(requests) == 2 and requests[-1][0]["overview"]
    assert bool(documents.load_all()) is (branch == "learn")
    if branch == "learn":
        assert not record.manifest.alignment_json and "alignment" not in result
        assert index.get_entry(result["skill"]["name"]) is not None
    else:
        assert record.manifest.alignment_json == ""
        assert not any(item.tool_name == "tool_search" for item in outcome.executions)
    assert analyzer.cache.list_entries(category="media_learning") == []


@pytest.fixture
def context_text_boundary():
    """Optional external chat/teacher HTTP responder; imports keep their own boundary."""
    return {"respond": None}


@pytest.fixture
def context_lifecycle():
    """Expose actual Context reconstruction without copying runtime state."""
    return {"restart": None}


@pytest.fixture
async def context_import(tmp_path, monkeypatch, daemon_mode, specialists, request, context_text_boundary, context_lifecycle):
    from conftest import make_settings
    import leapflow.plugins as plugins
    from leapflow.cli.context import Context
    from leapflow.perception.video.media import FFmpegMediaDecoder
    from leapflow.tools import shell_tools

    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LEAPFLOW_PROFILE", "default")
    monkeypatch.setenv("LEAPFLOW_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setattr(plugins, "_registry", None)
    monkeypatch.setattr(plugins, "_scoped_registry", None)
    base = make_settings(str(tmp_path / "data"))
    specs = parse_services({task: {"schema_version": 1, "provider": "openai",
        "base_url": "http://decoy.invalid/v1", "model": "decoy-" + task, "task": task,
        "auth": {"mode": "none"}, "processing_location": "local", "allow_remote": True}
        for task in ("demonstration_understanding", "demonstration_composition", "demonstration_alignment")}) if specialists else ()
    settings = replace(base, workspace_root=tmp_path, skills_dir=base.profile_layout.skills_dir,
        audit_log_path=base.profile_layout.audit_log_path, hardware_enabled=False,
        observer_auto_start=False, tools_ripgrep_autoinstall=False, copilot_enabled=False,
        llm_base_url="http://localhost:8080/v1", llm_model="primary-multimodal",
        llm_supports_vision="true", llm_processing_location="local", llm_services=specs,
        approval_advisory_risk_enabled=False)
    settings = replace(settings, **getattr(request, "param", {}))
    monkeypatch.setattr("leapflow.config._settings_instance", settings)
    decoder, human, requests, generations = DecoderBoundary(), Human(), [], []
    transport_errors = []
    context = None

    async def respond(request):
        assert str(request.url) == settings.llm_base_url + "/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == settings.llm_model
        assert request.headers["authorization"] == "Bearer " + settings.llm_api_key
        handles = tuple(context.model_services._handles)
        if not handles:
            assert context_text_boundary["respond"] is not None, "Unexpected non-import provider request"
            return await context_text_boundary["respond"](payload)
        message = next(item for item in payload["messages"] if item["role"] == "user")
        if message["content"][0]["text"].startswith("The image has a left half"):
            assert payload["max_tokens"] == 400 and not payload.get("stream", False)
            return primary_probe_response(payload)
        assert 0 < payload["max_tokens"] <= 16384 and not payload.get("stream", False)
        data = structured_input(message["content"])
        assert len(handles) == 3
        assert {item.spec.task for item in handles} == {
            "demonstration_understanding", "demonstration_composition", "demonstration_alignment"}
        assert all(item.spec.declaration()["primary_binding"] == asdict(context.model_services._primary.binding)
                   for item in handles)
        generations.extend(item._generation for item in handles if item._generation not in generations)
        requests.append((data, message["content"]))
        result = (composition_result(data, "learn") if "sources" in data else
                  alignment_result(data) if "topology" in data else visual_result(data, "learn"))
        return httpx.Response(200, json=recorded_response(result))

    async def checked_response(request):
        try:
            return await respond(request)
        except Exception as exc:
            transport_errors.append(repr(exc))
            raise

    from openai import _base_client as sdk_base_client
    sdk_http = getattr(sdk_base_client, "httpx2", None) or getattr(sdk_base_client, "httpx", None)
    assert sdk_http is not None, "Unknown OpenAI SDK HTTP boundary"

    def install_transport_boundary(module):
        async def handle_async_request(self, request):
            await request.aread()
            response = await checked_response(request)
            try:
                return module.Response(response.status_code, content=await response.aread(),
                    headers=response.headers, extensions=response.extensions)
            finally:
                await response.aclose()

        def refuse_sync_request(self, request):
            message = "Unexpected synchronous provider request: " + str(request.url)
            transport_errors.append(message)
            raise AssertionError(message)

        monkeypatch.setattr(module.AsyncHTTPTransport, "handle_async_request", handle_async_request)
        monkeypatch.setattr(module.HTTPTransport, "handle_request", refuse_sync_request)

    # Cover both our owned bounded clients and the installed SDK's default clients.
    # Patch external I/O methods so SDK-internal class aliases cannot escape.
    for module in {httpx, sdk_http}:
        install_transport_boundary(module)
    for name in ("probe", "validate", "sample", "clip"):
        async def decode(self, *args, _method=name, **kwargs):
            return await getattr(decoder, _method)(*args, **kwargs)
        monkeypatch.setattr(FFmpegMediaDecoder, name, decode)
    previous_gate = shell_tools._approval_gate
    closed_contexts = []

    async def close_context():
        if context is None or context in closed_contexts:
            return
        fiber = plugins.get_scoped_registry().get_fiber("media_learning")
        try:
            if fiber is not None:
                await fiber.scope.async_dispose()
        finally:
            await context.cleanup()
            closed_contexts.append(context)
        assert context.model_services._closed and not context.model_services._handles
        assert not context.model_services._generations

    async def start_context():
        nonlocal context
        context = Context(settings, mock_host=True)
        context.set_approval_handler(human.request_approval)
        await context.initialize_critical(daemon_mode=daemon_mode)
        await context._ensure_deferred()
        return context

    async def restart_context():
        await close_context()
        # A new process has new plugin singletons; keep that same isolation here.
        monkeypatch.setattr(plugins, "_registry", None)
        monkeypatch.setattr(plugins, "_scoped_registry", None)
        return await start_context()

    context_lifecycle["restart"] = restart_context
    try:
        await start_context()
        yield context, decoder, human, requests, generations
    finally:
        await close_context()
        shell_tools.set_approval_gate(previous_gate)
        assert not transport_errors, transport_errors
    assert all(item.closed and item.client.is_closed for item in generations)


@pytest.mark.asyncio
@pytest.mark.parametrize("daemon_mode", [False, True])
@pytest.mark.parametrize("specialists", [False])
async def test_real_context_effectiveness_projects_captured_outcomes_and_contains_storage_failure(
    context_import, tmp_path, daemon_mode, specialists,
):
    import time
    from test_skill_outcomes import invocation, observation, record
    from leapflow.engine.agent_loop import TurnOutcome
    from leapflow.engine.session.session_factory import build_session_engine
    from leapflow.layout import workspace_id_for_path
    from leapflow.learning.skill_outcome import assemble_skill_outcome

    context, decoder, human, requests, generations = context_import
    tracker = context._effectiveness_tracker
    assert tracker.summary()["runtime_outcomes"]["available"]
    assert tracker.summary()["runtime_outcomes"]["executions_total"] == 0
    profile = context.settings.profile_layout.profile_id
    scopes = [RecordScope(profile, workspace_id_for_path(tmp_path), "metrics-owner"),
              RecordScope(profile, workspace_id_for_path(tmp_path / "other"), "metrics-foreign")]
    engines = []
    for number, scope in enumerate(scopes):
        root = tmp_path if number == 0 else tmp_path / "other"
        engine = build_session_engine(context.engine, session_id=scope.session_id,
            working_memory=WorkingMemoryProvider(max_tokens=16000), workspace_root=root)
        engines.append(engine)
        clock = time.time()
        active = invocation(invocation_id=f"metrics-{number}", scope=scope, started_at=clock - 1)
        checks = (observation(active, observed_at=clock - 0.4, expires_at=clock + 60),) if number == 0 else ()
        execution = record(active, checks, session_id=scope.session_id, created_at=clock - 0.8, completed_at=clock - 0.2)
        terminal = "completed" if number == 0 else "cancelled"
        evidence = assemble_skill_outcome(active, (execution,), terminal, now=clock)
        outcome = TurnOutcome(scope, str(root), active.task_id, "cmd", "Inspect readiness", "Unverified text",
            terminal, (execution,), skill_invocation=active, skill_outcome=evidence)
        assert engine._skill_library is context.skill_lib
        await engine._learning_bridge.persist_skill_outcome(outcome)
        await engine._learning_bridge.persist_skill_outcome(outcome)
    try:
        report = await context.run_learning_boundary(session_id=scopes[0].session_id, workspace_root=str(tmp_path))
        assert report["ok"] and report["effectiveness"]["executions_total"] == 1
        assert report["effectiveness"]["verified_successes"] == 1
        assert report["effectiveness"]["cancelled"] == 0
        aggregate = await context._project_learning_effectiveness()
        assert aggregate["executions_total"] == 2 and aggregate["verified_successes"] == aggregate["cancelled"] == 1
        missing_scope = await context.run_learning_boundary(session_id=scopes[0].session_id)
        assert missing_scope["ok"] and missing_scope["effectiveness"] == {"available": False}
        # Fail the real DB read, not a reimplementation of the projection seam.
        context.skill_lib._con.execute("DROP INDEX idx_exec_skill")
        context.skill_lib._con.execute("DROP INDEX idx_exec_hash")
        context.skill_lib._con.execute("ALTER TABLE leap_skill_execution RENAME TO temporarily_unavailable")
        try:
            unavailable = await context.run_learning_boundary(session_id=scopes[0].session_id, workspace_root=str(tmp_path))
            assert unavailable["ok"] and unavailable["effectiveness"] == {"available": False}
            assert tracker.summary()["runtime_outcomes"] == aggregate
        finally:
            context.skill_lib._con.execute("ALTER TABLE temporarily_unavailable RENAME TO leap_skill_execution")
            context.skill_lib._init_schema()
        assert not requests and not decoder.calls and not human.requests
        assert not context.engine._last_turn_outcome and not context.engine._active_skill_invocation
        assert (await context._project_learning_effectiveness(scopes[1]))["unknown"] == 1
    finally:
        for engine in engines:
            await engine.drain_background()


@pytest.mark.asyncio
@pytest.mark.parametrize("daemon_mode", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("specialists", [False])
@pytest.mark.parametrize("context_import", [{"prediction_enabled": True, "prediction_budget": 0,
    "comparison_budget": 0, "replay_budget": 0, "distillation_budget": 0, "grading_budget": 1,
    "semantic_embedding_provider": "none", "evolution_teacher_poll_interval_s": 0.01}], indirect=True)
async def test_real_context_import_outcome_teacher_acceptance_and_rollback(
    context_import, context_text_boundary, context_lifecycle, tmp_path, daemon_mode, streaming, specialists,
):
    import shlex
    from _harness.cassette_proxy import answer
    from leapflow.cli.commands.slash_handlers import command_execute
    from leapflow.domain.skill_types import UserObservationResponse
    from leapflow.engine.session.session_factory import build_session_engine
    from leapflow.skills.injector import SkillInjector

    context, decoder, human, requests, generations = context_import
    engine = (build_session_engine(context.engine, session_id="import-revision-owner",
        working_memory=WorkingMemoryProvider(max_tokens=16000), workspace_root=tmp_path)
        if daemon_mode else context.engine)
    provider_calls, observed = [], []
    instruction = "Confirm visibility before judging readiness"
    async def respond(payload):
        messages = payload["messages"]
        is_teacher = any(item["role"] == "system" and item["content"] ==
            "You are a trajectory evaluator with perfect hindsight." for item in messages)
        provider_calls.append((is_teacher, payload))
        if is_teacher:
            assert not payload.get("stream", False)
            prompt = messages[-1]["content"]
            assert "Never upgrade unknown or model-assessed" in prompt
            receipts = [json.loads(line.split("Host-owned skill_outcome: ", 1)[1])
                for line in prompt.splitlines() if "Host-owned skill_outcome: " in line]
            assert len(receipts) == 1
            receipt = receipts[0]
            observation = receipt["postconditions"][0]
            response = json.dumps({"grades": [], "adaptation_verdicts": [], "skill_refinements": [{
                "invocation_id": receipt["invocation"]["invocation_id"],
                "condition": observation["condition"], "layer": "postcondition",
                "change_kind": "portable_procedure", "explanation": "Readiness could not be observed",
                "instruction": instruction, "evidence_refs": observation["evidence_refs"], "transition_refs": []}]})
        else:
            assert "Observe the readiness signal before proceeding" in json.dumps(messages)
            response = "Inspection completed; readiness remains unverified."
        body = answer(response).render(stream=payload.get("stream", False), model=payload["model"])
        return httpx.Response(body.status, content=body.body, headers={"content-type": body.content_type})
    class HumanOutcomeSurface:
        async def observe_outcome(self, request):
            observed.append(request)
            return UserObservationResponse(request.request_id, request.invocation.invocation_id,
                request.invocation.scope, request.condition, "current readiness indication", "unknown")
    context_text_boundary["respond"] = respond
    engine.set_user_outcome_observer(HumanOutcomeSurface())
    sources = [tmp_path / f"causal readiness {number}.mp4" for number in range(2)]
    for number, source in enumerate(sources):
        source.write_bytes(f"distinct-causal-import-source-{number}".encode())
    try:
        await engine.run("/teach import " + " ".join(shlex.quote(str(source)) for source in sources)
                         + " --goal 'Observe readiness'")
        imported = next(item for item in engine._last_turn_outcome.executions if item.tool_name == "learn_from_media")
        assert imported.result["ok"]
        result = imported.result["results"][0]
        assert result["status"] == "draft_saved" and len(requests) == 5
        name = result["skill"]["name"]
        original = context.doc_store.read_content(name)
        resolved = SkillInjector(context.doc_store.skills_dir, index=context.skill_index).resolve(name)
        assert resolved is not None and resolved.postconditions and resolved.evidence_refs
        provenance = context.doc_store.load(name).metadata["leapflow"]["provenance"]
        assert resolved.evidence_refs == tuple(dict.fromkeys(
            "trajectory:" + source["trajectory_id"] for source in provenance["sources"]))
        assert len(resolved.evidence_refs) == 2
        if streaming:
            assert [event async for event in engine.run_stream("/" + name)]
        else:
            assert "Skill outcome" in await engine.run("/" + name)
        await engine.drain_background()
        outcome = engine._last_turn_outcome.skill_outcome
        assert outcome is not None and outcome.terminal_status == "completed"
        assert outcome.invocation.document_digest == hashlib.sha256(original.encode()).hexdigest()
        assert outcome.invocation.evidence_refs == resolved.evidence_refs
        assert observed and all(item.invocation == outcome.invocation for item in observed)
        assert all(item.status == "unknown" and item.basis == "user_observed" and item.evidence_refs
                   for item in outcome.postconditions)
        assert not outcome.verified_success and not outcome.postconditions_verified
        assert context.skill_lib.load_runtime_outcome(outcome.invocation.invocation_id,
            scope=outcome.invocation.scope) == outcome
        assert context._teacher_worker is not None and context.trajectory_grader is not None
        boundary = await context.run_learning_boundary(session_id=outcome.invocation.scope.session_id,
            workspace_root=str(tmp_path), wait=True, timeout_s=15)
        assert boundary["ok"] and boundary["queued"] and boundary["job"]["status"] == "COMPLETED", boundary
        assert [teacher for teacher, _ in provider_calls] == [False, True]
        assert not context.learning_budget.has_tokens("grading")
        suggestions = context.skill_lib.load_pending_suggestions(scope=outcome.invocation.scope)
        assert len(suggestions) == 1 and suggestions[0].suggestion_type == "runtime_refinement"
        item = suggestions[0]
        assert item.proposed_changes["teacher_job_id"] == boundary["job_ids"][0]
        assert item.proposed_changes["base_document_digest"] == outcome.invocation.document_digest
        assert item.proposed_changes["runtime_evidence"]["source_evidence_refs"] == list(resolved.evidence_refs)
        assert context.doc_store.read_content(name) == original  # Hindsight is only a proposal.
        _assert_causal_teacher_receipt(context, boundary, item, outcome)
        caller = {"session_id": outcome.invocation.scope.session_id, "workspace_root": str(tmp_path)}
        foreign = await command_execute(context, "skill approve", item.suggestion_id,
            session_id="foreign-owner", workspace_root=str(tmp_path / "foreign"))
        assert not foreign["ok"] and context.doc_store.read_content(name) == original
        review = await command_execute(context, "skill review", **caller)
        assert review["suggestion_ids"] == [item.suggestion_id] and instruction in review["message"]
        accepted = await command_execute(context, "skill approve", item.suggestion_id, **caller)
        assert accepted["ok"] and accepted["revision"] == 2, accepted
        context = await _assert_imported_revision_restart_and_rollback(
            context, context_lifecycle["restart"], boundary, item, outcome, original, instruction)
        assert len(requests) == 5 and len(provider_calls) == 2
        assert decoder.calls and human.requests and not context.imitation.recorder.current_trajectory
        if daemon_mode:
            assert context.engine._last_turn_outcome is None
    finally:
        await engine.drain_background()


def _assert_causal_teacher_receipt(context, boundary, item, outcome):
    from leapflow.domain.event_types import EvolutionEventType

    artifacts = context._evolution_artifact_store
    job = boundary["job"]
    result = json.loads(artifacts.get_bytes(job["result_artifact_id"]))
    assert result["skill_suggestion_ids"] == [item.suggestion_id]
    graded = context._evolution_event_store.read(profile_id=outcome.invocation.scope.profile_id,
        session_id=outcome.invocation.scope.session_id, event_type=EvolutionEventType.TEACHER_GRADED)
    assert len(graded) == 1 and graded[0].event.payload["skill_suggestion_ids"] == (item.suggestion_id,)
    metrics = boundary["effectiveness"]
    assert metrics["executions_total"] == metrics["completed"] == metrics["unknown"] == 1
    assert metrics["verified_successes"] == metrics["verified_outcomes"] == metrics["verification_coverage"] == 0


async def _assert_imported_revision_restart_and_rollback(context, restart, boundary, item, outcome, original, instruction):
    from leapflow.cli.commands.slash_handlers import command_execute
    from leapflow.skills.injector import SkillInjector

    name, scope = outcome.invocation.name, outcome.invocation.scope
    after = context.doc_store.read_content(name)
    assert any(instruction in value for value in context.doc_store.load(name).instructions) and after != original
    receipt = context.skill_lib.load_suggestion(item.suggestion_id, scope=scope).proposed_changes["document_revision"]
    artifacts = context._evolution_artifact_store
    assert artifacts.get_bytes(receipt["before_digest"]).decode() == original
    assert artifacts.get_bytes(receipt["after_digest"]).decode() == after
    assert receipt["before_revision"] == 1 and receipt["after_revision"] == 2
    history = context.doc_store.revisions.history(outcome.invocation.skill_id)
    caller = {"session_id": scope.session_id, "workspace_root": str(context.settings.workspace_root)}
    foreign = replace(scope, session_id="foreign-owner", workspace_id="foreign-workspace")

    async def reconstruct(previous, expected, revision, digest, expected_history):
        fresh = await restart()
        assert fresh is not previous and fresh.engine is not previous.engine
        assert fresh.skill_lib is not previous.skill_lib and fresh.doc_store is not previous.doc_store
        assert fresh._evolution_artifact_store is not previous._evolution_artifact_store
        assert fresh._teacher_worker is not previous._teacher_worker
        assert fresh._deferred_initialized and fresh._daemon_mode is previous._daemon_mode
        assert fresh.engine._last_turn_outcome is None and fresh.engine._active_skill_invocation is None
        documents, library = fresh.doc_store, fresh.skill_lib
        assert documents.revisions.reconcile() == []
        assert documents.read_content(name) == expected
        resolved = SkillInjector(documents.skills_dir, index=fresh.skill_index).resolve(name)
        assert resolved is not None and resolved.revision == revision and resolved.document_digest == digest
        assert resolved.evidence_refs == outcome.invocation.evidence_refs
        assert documents.revisions.history(outcome.invocation.skill_id) == expected_history
        assert library.load_suggestion(item.suggestion_id, scope=scope).status == "approved"
        assert library.load_pending_suggestions(scope=scope) == []
        assert library.load_suggestion(item.suggestion_id, scope=foreign) is None
        assert library.load_runtime_outcome(outcome.invocation.invocation_id, scope=scope) == outcome
        with pytest.raises(ValueError, match="does not belong to this caller"):
            library.load_runtime_outcome(outcome.invocation.invocation_id, scope=foreign)
        assert fresh._evolution_artifact_store.get_bytes(receipt["before_digest"]).decode() == original
        assert fresh._evolution_artifact_store.get_bytes(receipt["after_digest"]).decode() == after
        # Re-enter the real boundary; completed jobs may not grade or propose again.
        report = await fresh.run_learning_boundary(**caller, wait=True, timeout_s=15)
        assert report["ok"] and not report["queued"], report
        window = {"window_start_ts", "window_end_ts"}
        assert {key: value for key, value in report["effectiveness"].items() if key not in window} == {
            key: value for key, value in boundary["effectiveness"].items() if key not in window}
        assert all(report["effectiveness"][key] >= boundary["effectiveness"][key] for key in window)
        _assert_causal_teacher_receipt(fresh, boundary, item, outcome)
        assert library.load_pending_suggestions(scope=scope) == []
        assert documents.read_content(name) == expected
        return fresh

    context = await reconstruct(context, after, 2, receipt["after_digest"], history)
    rollback = await command_execute(context, "skill rollback", f"{name} 1", **caller)
    assert rollback["ok"] and rollback["revision"] == 1, rollback
    history = context.doc_store.revisions.history(outcome.invocation.skill_id)
    assert len(history) == 2 and context.doc_store.read_content(name) == original
    context = await reconstruct(context, original, 1, outcome.invocation.document_digest, history)
    repeated = await command_execute(context, "skill approve", item.suggestion_id, **caller)
    assert repeated["ok"] and repeated["revision"] == 1, repeated
    assert context.doc_store.read_content(name) == original
    assert context.doc_store.revisions.history(outcome.invocation.skill_id) == history
    assert context.skill_lib.load_runtime_outcome(outcome.invocation.invocation_id, scope=scope) == outcome
    assert not outcome.verified_success  # Acceptance/rollback cannot rewrite terminal evidence.
    return context


@pytest.mark.asyncio
@pytest.mark.parametrize("daemon_mode", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("specialists", [False, True])
async def test_real_context_primary_import_composition(context_import, tmp_path, daemon_mode, streaming, specialists):
    import shlex
    from leapflow.domain.event_types import EvolutionEventType
    from leapflow.engine.session.session_factory import build_session_engine
    from leapflow.evolution.projection import EvolutionProjectionRunner
    from leapflow.plugins import get_registry
    from leapflow.storage.evolution_event_store import DuckDBEvolutionEventStore

    context, decoder, human, requests, generations = context_import
    engine = (build_session_engine(context.engine, session_id="context-media-session",
        working_memory=WorkingMemoryProvider(max_tokens=16000), workspace_root=tmp_path)
        if daemon_mode else context.engine)
    assert context._daemon_mode is daemon_mode and context._deferred_initialized
    dependencies = get_registry().get_plugin("media_learning")._behavior.dependencies
    assert dependencies["primary_models"] is context.model_services
    assert dependencies["model_services"] is context.model_services
    assert dependencies["model_approval_gate"] is context._approval_orchestrator
    assert dependencies["trajectory_store"] is context.imitation.store
    assert dependencies["artifact_store"] is context._evolution_artifact_store
    assert dependencies["event_bus"] is context.event_bus
    assert dependencies["doc_store"] is context.doc_store
    assert dependencies["skill_index"] is context.skill_index
    assert bool(context.settings.llm_services) is specialists
    sources = [tmp_path / f"readiness source {number}.mp4" for number in range(2)]
    for number, source in enumerate(sources):
        source.write_bytes(f"distinct-context-source-{number}".encode())
    prompt = "/teach import " + " ".join(shlex.quote(str(source)) for source in sources) + " --goal 'Observe readiness'"
    original_mode = context.session.mode
    try:
        if streaming:
            events = [event async for event in engine.run_stream(prompt)]
            assert any(event.type == "tool_start" and event.content == "learn_from_media" for event in events)
            assert any(event.type == "final" for event in events)
        else:
            await engine.run(prompt)
        outcome = engine._last_turn_outcome
        imports = [item for item in outcome.executions if item.tool_name == "learn_from_media"]
        assert len(imports) == 1 and imports[0].result["ok"], outcome.final_answer
        assert outcome.status == "completed" and outcome.scope.workspace_id == workspace_id_for_path(tmp_path)
        result = imports[0].result["results"][0]
        assert result["status"] == "draft_saved", result
        assert len(result["sources"]) == 2 and result["assessment"]["decision"] == "learn"
        repo = OwnedMediaEvidence(context._evolution_artifact_store, context.imitation.store,
                                  context.event_bus, context.settings)
        assert result["trajectory_id"] in {item["trajectory_id"] for item in result["sources"]}
        token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(tmp_path),
            session_id=outcome.scope.session_id, task_id="inspect-retained-result",
            orchestrator=context._approval_orchestrator))
        try:
            for source in result["sources"]:
                record = await repo.load(source["trajectory_id"], scope=outcome.scope)
                assert record.manifest.admission.scope == outcome.scope
                assert record.manifest.understanding_json and not record.manifest.alignment_json
                if record.trajectory_id == result["trajectory_id"]:
                    assert record.stage == "collection_completed"
                    receipt = json.loads(record.manifest.collections_json)[result["collection_id"]]["result"]
                    assert receipt["status"] == "draft_saved" and receipt["skill"] == result["skill"]
                assert repo.trajectories.load_trajectory(record.trajectory_id).steps == []
        finally:
            reset_tool_context(token)
        assert context.session.mode == original_mode and context.imitation.recorder.current_trajectory is None
        assert outcome.skill_invocation is None and not engine._active_skill_invocation
        assert not context.model_services._handles and not context.model_services._generations
        assert len(generations) == 3 and all(item.closed and item.client.is_closed for item in generations)
        # Record actual import/read work, never the actions depicted in media.
        await context._evolution_outbox.flush()
        audit = context._evolution_event_store.read(profile_id=outcome.scope.profile_id,
            session_id=outcome.scope.session_id)
        actions = [row.event for row in audit if row.event.event_type in {
            EvolutionEventType.ACTION_STARTED, EvolutionEventType.ACTION_COMPLETED, EvolutionEventType.ACTION_FAILED}]
        starts = [item for item in actions if item.event_type == EvolutionEventType.ACTION_STARTED]
        completions = [item for item in actions if item.event_type == EvolutionEventType.ACTION_COMPLETED]
        assert len(actions) == 2 * len(starts) and len(completions) == len(starts)
        assert {item.context.action_id for item in completions} == {item.context.action_id for item in starts}
        assert {item.context.causation_id for item in completions} == {item.event_id for item in starts}
        assert all(item.payload["action_type"] == "tool" for item in actions)
        assert {(item.payload["action_name"], item.context.action_id) for item in starts} == {
            (item.tool_name, item.execution_id) for item in outcome.executions}
        import_actions = [item for item in actions if item.payload["action_name"] == "learn_from_media"]
        assert [item.event_type for item in import_actions] == [EvolutionEventType.ACTION_STARTED, EvolutionEventType.ACTION_COMPLETED]
        assert all(item.context.workspace_id == outcome.scope.workspace_id for item in actions)
        assert import_actions[1].context.causation_id == import_actions[0].event_id
        assert import_actions[1].payload["result"]["historical"] and not import_actions[1].payload["result"]["hardware_actuated"]
        assert not (await context._project_learning_effectiveness(outcome.scope))["executions_total"]
        # Seal the real action slice without making a hindsight inference call.
        if context._teacher_worker is not None:
            await context._teacher_worker.close()
        boundary = dict(profile_id=outcome.scope.profile_id, workspace_id=outcome.scope.workspace_id,
                        session_id=outcome.scope.session_id)
        sealed = await context._session_finalizer.finalize(**boundary)
        assert sealed.queued and sealed.evidence_count == len(actions)
        assert not (await context._session_finalizer.finalize(**boundary)).queued
        projected = await context._evolution_projection_runner.project_session(
            profile_id=outcome.scope.profile_id, session_id=outcome.scope.session_id)
        assert projected["summary"]["action_count"] == len(starts) and projected["summary"]["failed_action_count"] == 0
        assert len(projected["episodes"]) == 1
        # Reopen the same durable store and projection checkpoint; no new backend.
        reopened = DuckDBEvolutionEventStore(context.settings.duckdb_path)
        try:
            runner = EvolutionProjectionRunner(reopened)
            assert await runner.project_session(profile_id=outcome.scope.profile_id,
                session_id=outcome.scope.session_id) == projected
            foreign = await runner.project_session(profile_id=outcome.scope.profile_id, session_id="unrelated-session")
            assert foreign["summary"]["action_count"] == 0 and not foreign["episodes"]
            assert reopened.teacher_job(sealed.job_id)["status"] == "PENDING"
        finally:
            reopened.close()
        assert len(requests) == 5  # Two overviews, two reinspections, portable composition.
        meanings = [data for data, _ in requests if "source_digest" in data]
        assert len(meanings) == 4 and len({data["source_digest"] for data in meanings}) == 2
        overviews = [data for data in meanings if not data["overview"]]
        assert len(overviews) == 2 and all(len(data["views"]) == 6 and data["omitted_intervals"] for data in overviews)
        assert len(decoder.calls) == 8 and all(kind == "image" for kind, _ in decoder.calls)
        assert sum(len(times) for _, times in decoder.calls) == 24
        assert all(block["type"] != "video_url" for _, blocks in requests for block in blocks)
        assert human.requests and all(item.action.metadata.get("platform") != "hardware_snapshot" for item in human.requests)
        assert context.doc_store.load(result["skill"]["name"]) is not None
        assert context.skill_index.get_entry(result["skill"]["name"]) is not None
        assert CacheManager(context.settings.profile_layout.cache, profile_id=context.settings.profile).list_entries(category="media_learning") == []
        if daemon_mode:
            assert context.engine._last_turn_outcome is None
    finally:
        await engine.drain_background()


@pytest.mark.asyncio
@pytest.mark.parametrize("daemon_mode", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("specialists", [True])
@pytest.mark.parametrize("context_import, failure", [
    pytest.param({"llm_api_key": "", "llm_base_url": "", "llm_model": ""}, "absent", id="absent-primary"),
    pytest.param({"llm_api_key": ""}, "credentials", id="credentialless-primary"),
    pytest.param({"llm_supports_vision": "false"}, "images", id="images-disabled"),
    pytest.param({"llm_processing_location": "unknown"}, "permission_denied", id="denied-undeclared-locality"),
    pytest.param({"llm_processing_location": "remote"}, "permission_denied", id="denied-egress"),
], indirect=["context_import"])
async def test_real_context_primary_refusal_retains_unassessed_evidence(
    context_import, tmp_path, daemon_mode, streaming, specialists, failure,
):
    import shlex
    from leapflow.engine.session.session_factory import build_session_engine

    context, decoder, human, requests, generations = context_import
    engine = (build_session_engine(context.engine, session_id="refused-media-session",
        working_memory=WorkingMemoryProvider(max_tokens=16000), workspace_root=tmp_path)
        if daemon_mode else context.engine)
    human.deny_model = failure == "permission_denied"
    source = tmp_path / "private readiness source.mp4"
    source.write_bytes(b"owned-source-with-no-model-assessment")
    prompt = f"/teach import {shlex.quote(str(source))} --goal 'Observe readiness'"
    original_mode = context.session.mode
    try:
        if streaming:
            events = [event async for event in engine.run_stream(prompt)]
            assert any(event.type == "tool_start" and event.content == "learn_from_media" for event in events)
        else:
            await engine.run(prompt)
        outcome = engine._last_turn_outcome
        imports = [item for item in outcome.executions if item.tool_name == "learn_from_media"]
        assert len(imports) == 1, outcome.final_answer
        result = imports[0].result
        assert len(result["results"]) == 1, result
        retained = result["results"][0]
        if failure in {"absent", "credentials", "images"}:
            assert result["ok"] and retained["status"] == "evidence_retained_unassessed", result
            assert retained["next_step"]
        else:
            assert not result["ok"] and result["failure_code"] == failure, result
        assert not requests and not generations
        assert not decoder.calls  # Consent is checked by the synthetic probe before private sampling.
        repo = OwnedMediaEvidence(context._evolution_artifact_store, context.imitation.store,
                                  context.event_bus, context.settings)
        token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(tmp_path),
            session_id=outcome.scope.session_id, task_id="inspect-refused-evidence",
            orchestrator=context._approval_orchestrator))
        try:
            record = await repo.load(retained["trajectory_id"], scope=outcome.scope)
            assert record.manifest.admission.scope == outcome.scope
            assert record.manifest.understanding_json == record.manifest.assessment_json == record.manifest.alignment_json == ""
            assert repo.trajectories.load_trajectory(record.trajectory_id).steps == []
            assert repo.trajectories.load_episodes(record.trajectory_id) == []
        finally:
            reset_tool_context(token)
        model_prompts = [item for item in human.requests if item.action.metadata.get("platform") == "model_services"]
        assert bool(model_prompts) is (failure == "permission_denied")
        assert not context.doc_store.load_all()
        assert context.session.mode == original_mode and context.imitation.recorder.current_trajectory is None
        assert outcome.skill_invocation is None and not engine._active_skill_invocation
        assert not context.model_services._handles and not context.model_services._generations
        assert CacheManager(context.settings.profile_layout.cache, profile_id=context.settings.profile).list_entries(category="media_learning") == []
        if daemon_mode:
            assert context.engine._last_turn_outcome is None
    finally:
        await engine.drain_background()


@pytest.mark.asyncio
@pytest.mark.parametrize("daemon_mode", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("specialists", [True])
@pytest.mark.parametrize("context_import", [{"llm_processing_location": "remote"}], indirect=True)
@pytest.mark.parametrize("boundary", ["expiry", "session", "source"])
async def test_real_context_primary_consent_reuse_stops_at_scope_boundary(
    context_import, tmp_path, monkeypatch, daemon_mode, streaming, specialists, boundary,
):
    import shlex
    import time
    from leapflow.engine.session.session_factory import build_session_engine

    context, decoder, human, requests, generations = context_import
    engines = []

    def session_engine(session_id):
        engine = build_session_engine(context.engine, session_id=session_id,
            working_memory=WorkingMemoryProvider(max_tokens=16000), workspace_root=tmp_path)
        engines.append(engine)
        return engine

    engine = session_engine("consented-media-session") if daemon_mode else context.engine
    if not daemon_mode:
        engines.append(engine)
    gate = context._approval_orchestrator

    async def import_new_sources(selected_engine, label):
        sources = [tmp_path / f"{label} source {number}.mp4" for number in range(2)]
        for number, source in enumerate(sources):
            source.write_bytes(f"{label}-distinct-source-{number}".encode())
        prompt = "/teach import " + " ".join(shlex.quote(str(source)) for source in sources)
        prompt += f" --goal 'Observe readiness' --skill {label}-readiness"
        if streaming:
            events = [event async for event in selected_engine.run_stream(prompt)]
            assert any(event.type == "tool_start" and event.content == "learn_from_media" for event in events)
        else:
            await selected_engine.run(prompt)
        outcome = selected_engine._last_turn_outcome
        imports = [item for item in outcome.executions if item.tool_name == "learn_from_media"]
        assert len(imports) == 1, outcome.final_answer
        return outcome, imports[0].result

    def model_prompts():
        return [item for item in human.requests if item.action.metadata.get("platform") == "model_services"]

    try:
        first, result = await import_new_sources(engine, "first")
        assert result["ok"] and result["results"][0]["status"] == "draft_saved", result
        assert len(requests) == 5 and len(model_prompts()) == 1
        grants = [item for item in gate.grants.list() if item.binding.get("platform") == "model_services"]
        assert len(grants) == 1 and grants[0].scope == "session"
        assert grants[0].binding["purpose"] == "finite_demonstration_learning"
        assert grants[0].binding["processing_location"] == "remote"
        assert grants[0].binding["evidence_scope"] == "text_and_evidence"
        assert len(grants[0].binding["sources"]) == 2
        assert all(item.action.session_id == first.scope.session_id for item in model_prompts())
        # Reuse the same immutable sources; a new digest is never covered by this consent.
        human.deny_model = True
        decodes = len(decoder.calls)
        repeated, result = await import_new_sources(engine, "first")
        assert result["ok"] and result["results"][0]["status"] == "draft_saved", result
        assert repeated.scope == first.scope and len(requests) == 5 and len(model_prompts()) == 1
        assert len(decoder.calls) == decodes
        documents = {doc.name: context.doc_store.read_content(doc.name) for doc in context.doc_store.load_all()}
        assert documents
        if boundary == "expiry":
            for grant in grants:
                gate.grants.put(replace(grant, expires_at=0))
            assert not any(item.binding.get("platform") == "model_services" for item in gate.grants.list())
            # Expire the real qualification clock so the exact same scope needs egress again.
            vision = context.model_services._primary.vision
            monkeypatch.setattr(vision, "_clock", lambda: time.time() + vision._positive_ttl_s + 1)
            refused_engine = engine
        elif boundary == "session":
            refused_engine = session_engine("unconsented-media-session")
        else:
            refused_engine = engine
        refused, result = await import_new_sources(refused_engine, "third" if boundary == "source" else "first")
        assert not result["ok"] and result["failure_code"] == "permission_denied", result
        assert len(result["results"]) == 2
        assert len(requests) == 5 and len(model_prompts()) == 2
        assert model_prompts()[-1].action.session_id == refused.scope.session_id
        assert (refused.scope.session_id == first.scope.session_id) is (boundary != "session")
        repo = OwnedMediaEvidence(context._evolution_artifact_store, context.imitation.store,
                                  context.event_bus, context.settings)
        token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(tmp_path),
            session_id=refused.scope.session_id, task_id="inspect-scope-refusal", orchestrator=gate))
        try:
            for retained in result["results"]:
                record = await repo.load(retained["trajectory_id"], scope=refused.scope)
                assert bool(record.manifest.understanding_json) is (boundary == "expiry")
                assert bool(record.manifest.assessment_json) is (boundary == "expiry")
                assert not record.manifest.alignment_json
                assert repo.trajectories.load_trajectory(record.trajectory_id).steps == []
        finally:
            reset_tool_context(token)
        assert {doc.name: context.doc_store.read_content(doc.name) for doc in context.doc_store.load_all()} == documents
        assert context.imitation.recorder.current_trajectory is None
        assert all(item._last_turn_outcome.skill_invocation is None and not item._active_skill_invocation for item in engines)
        assert not context.model_services._handles and not context.model_services._generations
        assert all(item.closed and item.client.is_closed for item in generations)
        assert CacheManager(context.settings.profile_layout.cache, profile_id=context.settings.profile).list_entries(category="media_learning") == []
        if daemon_mode:
            assert context.engine._last_turn_outcome is None
    finally:
        for item in engines:
            await item.drain_background()


def comparison_documents(operation, documents):
    from leapflow.learning.document import SkillDocument

    operation.limits = replace(operation.limits, max_compared_skills=1)
    documents.save(SkillDocument(name="a-unrelated", description="Archive a ledger", goal="Archive a ledger",
        instructions=["Copy accounting entries to the archive"], postconditions=["Ledger is archived"]))
    documents.save(SkillDocument(name="z-relevant", description="Observe readiness before continuing",
        goal="Observe readiness before continuing", instructions=["Observe the readiness signal before proceeding"],
        preconditions=["An observable readiness indication exists"], postconditions=["Readiness was observed"]))


@pytest.mark.asyncio
async def test_visual_task_recall_refines_novelty_without_redecoding_or_rewriting(composition, finite_import):
    from leapflow.learning.doc_generator import EvidenceSkillDocGenerator

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    comparison_documents(operation, documents)
    before = {doc.name: documents.read_content(doc.name) for doc in documents.load_all()}
    result = await operation.learn_from_media([str(source)])
    assert result["ok"] and result["results"][0]["status"] == "no_skill", result
    assert len(requests) == 3 and not port.calls
    initial, temporal, refined = (data for data, _ in requests)
    assert json.loads(initial["compared_skills"][0]["summary"])["name"] == "a-unrelated"
    assert json.loads(refined["compared_skills"][0]["summary"])["name"] == "z-relevant"
    assert temporal["overview"] and refined["views"] == temporal["views"] and refined["prior_understanding"]
    assert not any(part["type"] == "image_url" for part in requests[-1][1])
    record = await repo.load(result["results"][0]["trajectory_id"], scope=scope)
    provenance = json.loads(record.manifest.model_provenance_json)
    prior = await repo.load(provenance["novelty_basis"]["trajectory_id"], scope=scope)
    understood = parse_evidence(DemonstrationUnderstanding, prior.manifest.understanding_json)
    assert provenance["prior_understanding_digest"] == understood.content_digest()
    assert provenance["novelty_basis"]["manifest_digest"] == prior.manifest_ref.artifact_id
    assert prior.trajectory_id != record.trajectory_id and prior.manifest.result_json == ""
    assert parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json).lessons[0].novelty == "covered"
    assert prior.manifest.compared_skill_refs != record.manifest.compared_skill_refs
    assert {doc.name: documents.read_content(doc.name) for doc in documents.load_all()} == before
    calls, decodes = len(requests), len(analyzer.decoder.calls)
    # Restart the operation over the same durable evidence; no process-local cache
    # is needed to recover the exact completed decision.
    restarted = type(operation)(settings=settings, resolvers=operation.resolvers, decoder=analyzer.decoder,
        evidence=repo, analyzer=analyzer, aligner=operation.aligner, catalog_factory=operation.catalog_factory,
        models=owner, cache=analyzer.cache, documents=documents, generator=EvidenceSkillDocGenerator(), index=index)
    restarted.limits = operation.limits
    try:
        again = await restarted.learn_from_media([str(source)])
        assert again["ok"] and again["results"][0]["trajectory_id"] == record.trajectory_id, again
        assert len(requests) == calls and len(analyzer.decoder.calls) == decodes
    finally:
        await restarted.aclose()
    assert analyzer.cache.list_entries(category="media_learning") == []


@pytest.mark.asyncio
async def test_explicit_goal_ranks_relevant_full_procedure_without_redecoding_comparison(composition, finite_import):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    comparison_documents(operation, documents)
    mode["branch"] = "covered"
    result = await operation.learn_from_media([str(source)], goal="Observe readiness before continuing")
    assert result["ok"] and result["results"][0]["status"] == "evidence_for_existing_skill", result
    assert "review store" in result["results"][0]["next_step"]  # This fixture has no revision owner.
    assert len(requests) == 3 and not requests[0][0]["prior_understanding"] and not port.calls
    assert requests[-1][0]["prior_understanding"] and not any(
        part["type"] == "image_url" for part in requests[-1][1])
    summary = json.loads(requests[0][0]["compared_skills"][0]["summary"])
    assert summary["name"] == "z-relevant" and summary["postconditions"] == ["Readiness was observed"]
    assert len(documents.load_all()) == 2


@pytest.mark.asyncio
async def test_same_recording_reinforces_instead_of_asking_an_unanswerable_clarification(composition, finite_import, tmp_path):
    from leapflow.learning.document import SkillDocument, canonical_metadata
    from leapflow.storage.skill_library import SkillLibraryStore

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    library = SkillLibraryStore(tmp_path / "same-recording.duckdb")
    documents.bind_revisions(library, repo.artifacts)
    try:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        documents.save(SkillDocument(name="observe-readiness", description="Observe readiness before continuing",
            goal="Observe readiness before continuing", instructions=["Observe the readiness signal before proceeding"],
            preconditions=["An observable readiness indication exists"], postconditions=["Readiness was observed"],
            metadata=canonical_metadata({}, skill_id="same-recording", media_source_digest=digest,
                media_source_interval={"start_s": 0.0, "end_s": 8.0})))
        before = documents.read_content("observe-readiness")
        mode["branch"] = "unassessed-novelty"
        result = await operation.learn_from_media([str(source)], goal="Observe readiness before continuing")
        assert result["ok"] and result["results"][0]["status"] == "reinforcement_noop", result
        assert not port.calls and documents.read_content("observe-readiness") == before
        assert len(documents.load_all()) == 1
        assert requests[0][0]["compared_skills"][0].get("same_source") is True
        record = await repo.load(result["results"][0]["trajectory_id"], scope=scope)
        understanding = parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
        assert understanding.lessons[0].novelty == "covered"
        assert understanding.lessons[0].existing_skill_refs
        assert any("identical recording provenance" in text for text in understanding.unknowns)
    finally:
        library.close()


@pytest.mark.asyncio
async def test_unattributed_comparison_is_repaired_before_the_analysis_is_accepted(composition, finite_import):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    comparison_documents(operation, documents)
    mode["branch"] = "unassessed-novelty"
    result = await operation.learn_from_media([str(source)], goal="Observe readiness before continuing")
    # A different recording cannot inherit its revision: the refusal is repaired within the
    # bounded loop, and an unrepaired omission retains evidence instead of publishing.
    assert result["ok"] and result["results"][0]["status"] == "evidence_retained_unassessed", result
    assert not port.calls and len(documents.load_all()) == 2
    record = await repo.load(result["results"][0]["trajectory_id"], scope=scope)
    assert not record.manifest.understanding_json
    assert any("Visual understanding unavailable" in text for text in record.manifest.limitations)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["history-change", "budget", "cancel", "concurrent"])
async def test_novelty_refinement_failure_preserves_latest_owned_retry(composition, finite_import, failure):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    comparison_documents(operation, documents)
    mode["novelty"] = failure if failure == "history-change" else "cancel"
    if failure == "budget":
        operation.limits = replace(operation.limits, max_model_calls=2)
    if failure in {"cancel", "concurrent"}:
        mode["entered"] = asyncio.Event()
        task = asyncio.create_task(operation.learn_from_media([str(source)]))
        try:
            await asyncio.wait_for(mode["entered"].wait(), 10)
            if failure == "concurrent":
                denied = await operation.learn_from_media([str(source)])
                assert not denied["ok"] and denied["failure_code"] == "import_in_progress", denied
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        checkpoints = repo.trajectories.list_trajectories(user_id=scope.profile_id)
        assert len(checkpoints) == 2
        retained = [await repo.load(item["id"], scope=scope) for item in checkpoints]
        current = next(item for item in retained if not item.manifest.understanding_json)
        assert current.stage == "interrupted"
    else:
        result = await operation.learn_from_media([str(source)])
        assert result["ok"] and result["results"], result
        current = await repo.load(result["results"][0]["trajectory_id"], scope=scope)
        if failure == "budget":
            assert not result["operation_complete"] and not current.manifest.understanding_json
            assert result["results"][0]["status"] == "evidence_retained_unassessed"
        else:
            assert result["results"][0]["status"] == "no_skill"
    assert not port.calls and len(documents.load_all()) == 2 and not operation._claims
    basis = json.loads(current.manifest.model_provenance_json)["novelty_basis"]
    old = await repo.load(basis["trajectory_id"], scope=scope)
    assert old.manifest.understanding_json and old.manifest.assessment_json
    assert old.manifest.compared_skill_refs != current.manifest.compared_skill_refs
    if failure == "history-change":
        pinned = parse_evidence(DemonstrationUnderstanding, old.manifest.understanding_json)
        normalized = parse_evidence(DemonstrationUnderstanding, current.manifest.understanding_json)
        assert normalized.summary == pinned.summary and normalized.transitions == pinned.transitions
        assert normalized.task_intent == pinned.task_intent
    mode["novelty"] = "covered"
    operation.limits = replace(operation.limits, max_model_calls=analyzer.limits.max_model_calls)
    decodes = len(analyzer.decoder.calls)
    retry = await operation.learn_from_media([str(source)])
    assert retry["ok"] and retry["results"][0]["status"] == "no_skill", retry
    assert retry["results"][0]["trajectory_id"] == current.trajectory_id
    assert len(analyzer.decoder.calls) == decodes and analyzer.cache.list_entries(category="media_learning") == []


@pytest.mark.asyncio
async def test_comparison_target_first_skips_oversized_and_refuses_changed_snapshot(composition, finite_import, monkeypatch):
    from leapflow.learning.document import SkillDocument

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    comparison_documents(operation, documents)
    documents.save(SkillDocument(name="0-oversized", description="Unrelated", goal="Unrelated",
        instructions=["x" * operation.limits.max_manifest_bytes]))
    kwargs = dict(source_basis="unrelated-source", scope=scope, goal="Observe readiness before continuing",
                  revision="analysis", skill_name="a-unrelated")
    compared, target = await operation._comparisons(**kwargs)
    assert json.loads(compared[0].summary)["name"] == "a-unrelated" and target == compared[0].reference
    kwargs.update(goal="", skill_name="")
    compared, target = await operation._comparisons(**kwargs)
    assert json.loads(compared[0].summary)["name"] == "a-unrelated" and target == ""
    # A deleted document is coverage the user withdrew, so it is compared no longer.
    from leapflow.skills.curator import SkillCurator
    from tests.test_skill_curator import InMemoryCurationStore
    index._curator = SkillCurator(InMemoryCurationStore())
    index._curator.record_activity("a-unrelated")
    index._curator.archive("a-unrelated", "user deleted")
    compared, target = await operation._comparisons(**{**kwargs, "goal": "Observe readiness before continuing",
                                                        "skill_name": "a-unrelated"})
    assert "a-unrelated" not in [json.loads(item.summary)["name"] for item in compared] and target == ""
    assert compared
    index._curator = None
    original = documents.read_content
    disclosed = documents.load_all()
    monkeypatch.setattr(documents, "load_all", lambda: disclosed)
    monkeypatch.setattr(documents, "read_content", lambda name: original(name).replace("Archive a ledger", "Replace the procedure"))
    with pytest.raises(MediaSourceError, match="changed during disclosure"):
        await operation._comparisons(**kwargs)


@pytest.mark.asyncio
async def test_finite_import_draft_repeat_retained_followup_and_changed_document(composition, finite_import):
    from leapflow.learning.document import SkillDocRenderer

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    result = await operation.learn_from_media([str(source), str(source)], workcell="node/cell")
    assert result["ok"], result
    saved = result["results"][0]
    assert saved["status"] == "draft_saved" and len(result["results"]) == 1
    assert len(requests) == 3 and len(documents.load_all()) == 1
    assert requests[1][0]["overview"] and "topology" in requests[2][0]
    doc = documents.load(saved["skill"]["name"])
    assert doc.postconditions == ["Readiness was observed"]
    from leapflow.learning.task_artifact import validate_pair
    task = validate_pair(doc, documents.read_pair(doc.name)[1])
    advice = task.capability_snapshot.references[0]
    assert advice.prerequisites == ("Readiness is visible",)
    assert advice.verification == ("Check readiness before continuing",)
    assert "Verification obligation for transition" not in "\n".join(doc.capability_guidance)
    assert index.get_entry(doc.name).source == "learned"
    assert port.calls and all(name == "hw_skill_list" for name, _ in port.calls)
    assert repo.trajectories.load_trajectory(saved["trajectory_id"]).steps == []
    again = await operation.learn_from_media([str(source)], workcell="node/cell")
    assert again["ok"] and again["results"][0]["skill"] == saved["skill"] and len(requests) == 3
    # Retained caller-owned evidence remains usable when the original file disappears.
    relocated = source.with_name("temporarily unavailable.mp4")
    source.rename(relocated)
    try:
        followup = await operation.learn_from_media([{"trajectory_id": saved["trajectory_id"]}], workcell="node/cell")
        assert followup["ok"] and len(requests) == 3, followup
    finally:
        relocated.rename(source)
    doc.instructions.append("An unreviewed correction.")
    with pytest.raises(ValueError, match="companion"):
        documents.save(doc)
    # Reads refuse an unreviewed mixed pair without silently changing reviewed bytes.
    tampered = SkillDocRenderer().render(doc)
    companion = documents.read_pair(doc.name)[1]
    with documents.revision_lock(doc.name):
        documents._publish_content(doc.name, tampered)
    changed = await operation.learn_from_media([{"trajectory_id": saved["trajectory_id"]}], workcell="node/cell")
    assert changed["ok"] and changed["results"][0]["status"] == "artifact_changed_or_unavailable", changed
    assert documents.read_content(doc.name) == tampered
    with pytest.raises(ValueError, match="validated task projection"):
        documents.read_pair(doc.name)
    assert (documents.skills_dir / doc.name / "task.json").read_bytes() == companion
    assert analyzer.cache.list_entries(category="media_learning") == []


@pytest.mark.asyncio
async def test_same_owned_media_two_workcells_refresh_bindings_not_portable_revision(composition, finite_import):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    _, second = topology_fixture(workcell="other/cell", calibration=7)
    second["roles"] = {"camera": "alternative-camera"}
    port.cells.append(second)
    learned = await operation.learn_from_media([str(source)], skill_name="portable-readiness", workcell="node/cell")
    assert learned["ok"], learned
    saved = learned["results"][0]
    original = documents.read_content(saved["skill"]["name"])
    record = await repo.load(saved["trajectory_id"], scope=scope)
    understanding = record.manifest.understanding_json
    first = parse_evidence(FlowAlignment, record.manifest.alignment_json)
    decodes = len(analyzer.decoder.calls)

    async def refresh(workcell):
        result = await operation.learn_from_media([{"trajectory_id": saved["trajectory_id"]}],
            skill_name="portable-readiness", workcell=workcell)
        assert result["ok"] and result["results"][0]["skill"] == saved["skill"], result
        current = await repo.load(saved["trajectory_id"], scope=scope)
        assert current.manifest.understanding_json == understanding
        assert documents.read_content(saved["skill"]["name"]) == original
        assert len(documents.load_all()) == 1 and len(analyzer.decoder.calls) == decodes
        return result["results"][0], parse_evidence(FlowAlignment, current.manifest.alignment_json)

    preview, alternative = await refresh("other/cell")
    assert alternative.selected_workcell == "other/cell" and len(requests) == 4
    assert alternative.demonstration_revision == first.demonstration_revision
    assert alternative.structural_digest != first.structural_digest
    assert alternative.matches[0].capability_chain != first.matches[0].capability_chain
    assert preview["alignment"]["matches"][0]["status"] == "matched"
    second.update(joint_positions=[42], observed_at=200, scene={"object_id": "expiring"})
    _, transient = await refresh("other/cell")
    assert transient == alternative and len(requests) == 4
    second["calibration"] = {"camera": 8}
    _, calibrated = await refresh("other/cell")
    assert calibrated.structural_digest != alternative.structural_digest and len(requests) == 5
    second["roles"] = {}
    second["skills"][0]["available"] = False
    mode["branch"] = "observation-gap"
    preview, removed = await refresh("other/cell")
    assert removed.structural_digest != calibrated.structural_digest and len(requests) == 6
    assert removed.matches[0].status == "blocked" and preview["alignment"]["matches"][0]["unresolved"]
    assert preview["readiness"] == "requires_fresh_supervised_grounding"
    assert requests[1][0]["overview"]
    assert all("topology" in data for data, _ in requests[2:])
    assert all(name == "hw_skill_list" for name, _ in port.calls)
    assert analyzer.cache.list_entries(category="media_learning") == []


async def current_model_specs(owner):
    specs = []
    for name in ("vision", "video", "align", "compose"):
        handle = await owner.acquire(name)
        specs.append(handle.spec)
        await handle.aclose()
    return tuple(specs)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["invented-capability", "catalog", "budget"])
async def test_failed_binding_refresh_invalidates_preview_and_preserves_retry_lineage(composition, finite_import, failure):
    from leapflow.learning.media_draft import render_media_result

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    learned = await operation.learn_from_media([str(source)], skill_name="portable-readiness", workcell="node/cell")
    assert learned["ok"], learned
    saved = learned["results"][0]
    original = documents.read_content(saved["skill"]["name"])
    prior = await repo.load(saved["trajectory_id"], scope=scope)
    decodes = len(analyzer.decoder.calls)
    port.cell["calibration"] = {"camera": 2}
    mode["branch"] = failure
    port.raise_catalog = failure == "catalog"
    limits = operation.limits
    contract = dict(port.cell["skills"][0])
    if failure == "budget":
        operation.limits = replace(limits, max_catalog_reads=1)
        # A compact listing requires a second authoritative detail read; the
        # shared catalog budget refuses it before any refresh inference.
        port.cell["skills"][0].pop("provides_when")
    failed = await operation.learn_from_media([{"trajectory_id": saved["trajectory_id"]}],
        skill_name="portable-readiness", workcell="node/cell")
    assert failed["ok"] and failed["hardware_actuated"] is False, failed
    preview = failed["results"][0]
    assert preview["status"] == "draft_saved" and "alignment" not in preview
    assert preview["readiness"] == "alignment_unassessed"
    assert preview["skill"] == preview["retained_skill"] == saved["skill"]
    assert "(matched)" not in render_media_result(failed)
    current = await repo.load(saved["trajectory_id"], scope=scope)
    assert current.manifest.alignment_json == current.manifest.alignment_context_json == ""
    assert json.loads(current.manifest.model_provenance_json)["previous_alignment_manifest"] == prior.manifest_ref.to_dict()
    assert current.manifest.understanding_json == prior.manifest.understanding_json
    assert current.manifest.assessment_json == prior.manifest.assessment_json
    assert documents.read_content(saved["skill"]["name"]) == original
    mode["branch"], port.raise_catalog, operation.limits = "learn", False, limits
    port.cell["skills"][0].update(contract)
    retried = await operation.learn_from_media([{"trajectory_id": saved["trajectory_id"]}],
        skill_name="portable-readiness", workcell="node/cell")
    assert retried["ok"] and retried["results"][0]["skill"] == saved["skill"], retried
    assert retried["results"][0]["alignment"]["matches"][0]["status"] == "matched"
    assert len(analyzer.decoder.calls) == decodes and len(documents.load_all()) == 1
    assert documents.read_content(saved["skill"]["name"]) == original
    assert analyzer.cache.list_entries(category="media_learning") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("collection", [False, True])
@pytest.mark.parametrize("withdrawal", ["images", "credentials", "primary"])
async def test_unavailable_primary_retains_exact_historical_publication(composition, finite_import, tmp_path, collection, withdrawal):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    sources = [str(source)]
    if collection:
        other = tmp_path / "other.mp4"
        other.write_bytes(b"other-owned-demonstration")
        sources.append(str(other))
    learned = await operation.learn_from_media(sources, skill_name="portable-readiness", workcell="node/cell")
    assert learned["ok"], learned
    saved = learned["results"][0]
    ids = [item["trajectory_id"] for item in saved.get("sources", [saved])]
    original = documents.read_content(saved["skill"]["name"])
    prior = {value: await repo.load(value, scope=scope) for value in ids}
    calls, decodes, catalog_reads = len(requests), len(analyzer.decoder.calls), len(port.calls)
    configuration = owner.prepare_primary(settings)
    unavailable = (owner.prepare_primary(replace(settings, llm_supports_vision="false")) if withdrawal == "images"
        else owner.prepare_primary(replace(settings, llm_api_key="")) if withdrawal == "credentials" else None)
    owner.publish_primary(unavailable)
    result = await operation.learn_from_media([{"trajectory_id": value} for value in reversed(ids)],
        skill_name="portable-readiness", workcell="node/cell")
    assert result["ok"] and result["results"][0]["skill"] == saved["skill"], result
    preview = result["results"][0]
    assert preview["readiness"] == "alignment_unassessed" and preview["next_step"]
    assert all("alignment" not in item for item in preview.get("sources", [preview]))
    assert (len(requests), len(analyzer.decoder.calls), len(port.calls)) == (calls, decodes, catalog_reads)
    for value in ids:
        current = await repo.load(value, scope=scope)
        assert current.manifest.understanding_json == prior[value].manifest.understanding_json
        assert current.manifest.assessment_json == prior[value].manifest.assessment_json
        assert current.manifest.alignment_json == current.manifest.alignment_context_json == ""
        assert json.loads(current.manifest.model_provenance_json)["previous_alignment_manifest"] == prior[value].manifest_ref.to_dict()
    assert documents.read_content(saved["skill"]["name"]) == original and len(documents.load_all()) == 1
    assert not operation._claims and not owner._handles
    owner.publish_primary(configuration)
    retry = await operation.learn_from_media([{"trajectory_id": value} for value in ids],
        skill_name="portable-readiness", workcell="node/cell")
    assert retry["ok"] and retry["results"][0]["skill"] == saved["skill"], retry
    assert retry["results"][0]["readiness"] == "requires_fresh_supervised_grounding"
    assert documents.read_content(saved["skill"]["name"]) == original
    assert len(analyzer.decoder.calls) == decodes and not operation._claims


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["goal", "interval"])
async def test_unavailable_primary_cannot_reuse_different_retained_selection(composition, finite_import, change):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    learned = await operation.learn_from_media([str(source)], workcell="node/cell")
    assert learned["ok"], learned
    saved = learned["results"][0]
    old = await repo.load(saved["trajectory_id"], scope=scope)
    selected = {"trajectory_id": saved["trajectory_id"]}
    if change == "interval":
        selected.update(start_s=0, end_s=1)
    owner.publish_primary(None)
    calls = len(requests)
    result = await operation.learn_from_media([selected], goal="Different task" if change == "goal" else "")
    assert result["ok"] and result["results"][0]["status"] == "evidence_retained_unassessed", result
    assert result["results"][0]["trajectory_id"] != old.trajectory_id
    assert "skill" not in result["results"][0] and len(requests) == calls
    assert (await repo.load(old.trajectory_id, scope=scope)).manifest == old.manifest
    assert len(documents.load_all()) == 1 and not operation._claims


@pytest.mark.asyncio
@pytest.mark.parametrize("collection", [False, True])
async def test_withdrawn_specialist_alignment_does_not_revoke_primary_correspondence(composition, finite_import, tmp_path, collection):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    sources = [str(source)]
    if collection:
        other = tmp_path / "other.mp4"
        other.write_bytes(b"other-owned-demonstration")
        sources.append(str(other))
    learned = await operation.learn_from_media(sources, skill_name="portable-readiness", workcell="node/cell")
    assert learned["ok"], learned
    saved = learned["results"][0]
    original = documents.read_content(saved["skill"]["name"])
    calls, decodes = len(requests), len(analyzer.decoder.calls)
    specs = await current_model_specs(owner)
    owner.publish(tuple(spec for spec in specs if spec.service_id != "align"))
    port.cell["calibration"] = {"camera": 2}
    result = await operation.learn_from_media(sources, skill_name="portable-readiness", workcell="node/cell")
    assert result["ok"], result
    preview = result["results"][0]
    assert preview["skill"] == saved["skill"] and preview["readiness"] == "requires_fresh_supervised_grounding"
    assert all(item["alignment"]["matches"][0]["status"] == "matched" for item in preview.get("sources", (preview,)))
    assert len(requests) == calls + (2 if collection else 1) and len(analyzer.decoder.calls) == decodes
    assert documents.read_content(saved["skill"]["name"]) == original
    owner.publish(specs)
    retry = await operation.learn_from_media(sources, skill_name="portable-readiness", workcell="node/cell")
    assert retry["ok"] and retry["results"][0]["skill"] == saved["skill"], retry
    assert retry["results"][0]["readiness"] == "requires_fresh_supervised_grounding"
    assert len(analyzer.decoder.calls) == decodes and documents.read_content(saved["skill"]["name"]) == original


@pytest.mark.asyncio
@pytest.mark.parametrize("contribution", [False, True])
async def test_portable_draft_preserves_transition_chains_and_declared_observation_contracts(
    composition, finite_import, contribution_store, contribution,
):
    from leapflow.learning.document import SkillDocParser, SkillDocRenderer
    from leapflow.learning.task_artifact import validate_pair

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    mode["branch"] = "contracts"
    observe = SkillSpec("observe", "1", "Inspect the readiness indication on declared-camera", {"type": "object"},
        effect="read", motion_allowed=False, requires=("role:camera", "model:vision"),
        provides=("record:readiness",), provides_when=("valid",))
    advance = SkillSpec("advance", "1", "Advance within the declared operating limits", {"type": "object"},
        requires=("role:camera", "record:readiness"))
    port.cell["skills"] = [{**spec.to_dict(), "available": True} for spec in (observe, advance)]
    original = documents.read_content("existing-readiness")
    result = await operation.learn_from_media([str(source)], workcell="node/cell",
        skill_name="existing-readiness" if contribution else "")
    assert result["ok"], result
    item = result["results"][0]
    assert item["status"] == ("correction_accepted" if contribution else "draft_saved"), result
    doc = documents.load(item["skill"]["name"])
    task = validate_pair(doc, documents.read_pair(doc.name)[1])
    if contribution:
        proposal = contribution_store.load_suggestion(item["suggestion"]["id"])
        assert proposal.status == "approved"
        assert documents.read_content("existing-readiness") != original
        assert documents.read_content(doc.name) == proposal.proposed_changes["proposed_document"]
        assert doc.allowed_tools == "hw_skill_run"
    instructions = "\n".join((*doc.instructions, *doc.capability_guidance, *doc.unresolved_requirements))
    advice = task.capability_snapshot.references[0]
    assert advice.chain == ("hw_skill_run / observe@1", "hw_skill_run / advance@1")
    assert advice.observations == ("hw_skill_run",)
    assert advice.verification == ("Check readiness before continuing",)
    assert "Advisory chain for transition" not in instructions
    assert "Inspect the readiness indication on" not in instructions
    assert "Advance within the declared operating limits" not in instructions
    gaps = {item.text for item in task.requirements if item.category == "historical_gap"}
    assert "The middle interval does not prove the causal mechanism" in gaps
    assert "Execution mechanics still require fresh grounding" in gaps
    assert all(item.blocking_scope == "none" for item in task.requirements if item.category == "historical_gap")
    record = await repo.load(item["trajectory_id"], scope=scope)
    meaning = parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
    assert meaning.lessons[0].uncertainties == ("Execution mechanics still require fresh grounding",)
    assert meaning.lessons[0].novelty == ("new" if record.manifest.compared_skill_refs else "unassessed")
    assessment = json.loads(record.manifest.assessment_json)
    assert assessment["decision"] == "learn" and assessment["details"]["trust"] == "unverified"
    assert assessment["details"]["execution_feasibility"] == "unassessed"
    assert "Obtain current causal evidence before proceeding" in advice.gaps
    declared = [json.loads(value) for value in advice.declarations]
    assert declared[0]["requires"] == ["role:camera", "model:vision"]
    assert declared[1]["requires"] == ["role:camera", "record:readiness"]
    assert declared[0]["provides_when"] == ["valid"]
    assert advice.prerequisites == ("Readiness is visible",)
    assert any("Readiness was observed" in value for value in doc.postconditions)
    assert all("Readiness is visible" not in value and "Check readiness before continuing" not in value
               for value in doc.postconditions)
    rendered = SkillDocRenderer().render(doc)
    private = {"node/cell", "declared-camera", "bound-model"}
    private.update(view["evidence_ref"] for view in requests[-1][0]["views"])
    assert all(identity not in rendered for identity in private)
    assert item["trajectory_id"] not in instructions
    roundtrip = SkillDocParser().parse(rendered)
    assert roundtrip.instructions == doc.instructions and roundtrip.preconditions == doc.preconditions
    assert all(name == "hw_skill_list" for name, _ in port.calls) and len(requests) == 3


@pytest.mark.asyncio
async def test_supported_limited_procedure_without_compared_skills_reaches_alignment_and_draft(composition, finite_import):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    mode["branch"] = "contracts"
    result = await operation.learn_from_media([str(source)], workcell="node/cell")
    assert result["ok"] and result["results"][0]["status"] == "draft_saved", result
    item = result["results"][0]
    record = await repo.load(item["trajectory_id"], scope=scope)
    meaning = parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
    assert record.manifest.compared_skill_refs == () and meaning.lessons[0].novelty == "unassessed"
    from leapflow.learning.task_artifact import validate_pair
    task = validate_pair(documents.load(item["skill"]["name"]), documents.read_pair(item["skill"]["name"])[1])
    assert any(requirement.text == "Execution mechanics still require fresh grounding"
               and requirement.blocking_scope == "none" for requirement in task.requirements)
    assessment = json.loads(record.manifest.assessment_json)
    assert assessment["decision"] == "learn" and assessment["details"]["trust"] == "unverified"
    assert assessment["details"]["execution_feasibility"] == "unassessed"
    assert len(requests) == 3 and requests[1][0]["overview"] and "topology" in requests[-1][0]
    assert all(name == "hw_skill_list" for name, args in port.calls)


@pytest.mark.asyncio
async def test_joint_import_selects_before_alignment_and_reuses_owned_assessment(composition, finite_import, tmp_path):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    other = tmp_path / "other.mp4"
    other.write_bytes(b"another-owned-demonstration")
    result = await operation.learn_from_media([str(source), str(other)], workcell="node/cell")
    assert result["ok"], result
    joint = result["results"][0]
    assert len(result["results"]) == 1 and joint["status"] == "draft_saved"
    assert len(requests) == 7
    assert ["topology" in data for data, _ in requests] == [False, False, False, False, False, True, True]
    assert requests[1][0]["overview"] and requests[3][0]["overview"]
    data, media = requests[4]
    assert "sources" in data and all(item["type"] == "text" for item in media)
    assert len(documents.load_all()) == 1
    doc = documents.load(joint["skill"]["name"])
    from leapflow.domain.task import TaskSpec
    task = TaskSpec.parse(documents.read_pair(doc.name)[1])
    assert {item.condition_id for item in task.conditions if item.scope == "terminal"} == {
        "source-1-terminal-1", "source-2-terminal-1"}
    assert doc.postconditions == ["Source 1: Readiness was observed", "Source 2: Readiness was observed"]
    assert all(item["source_interval"] == {"start_s": 0.0, "end_s": METADATA.duration_s} for item in joint["sources"])
    anchor = await repo.load(joint["trajectory_id"], scope=scope)
    receipt = json.loads(anchor.manifest.collections_json)[joint["collection_id"]]
    assert receipt["admission"]["admitted"] and receipt["admission"]["scope"] == asdict(scope)
    assert receipt["assessment"]["selected_lessons"] == list(reversed([
        {"trajectory_id": item["trajectory_id"], "lesson_id": "readiness-lesson"} for item in receipt["request"]["sources"]]))
    with pytest.raises(MediaSourceError, match="Collection"):
        await repo.checkpoint(anchor, replace(anchor.manifest, collections_json=""), stage="completed")
    followup = await operation.learn_from_media([{"trajectory_id": item["trajectory_id"]} for item in reversed(joint["sources"])], workcell="node/cell")
    assert followup["ok"] and followup["results"][0]["skill"] == joint["skill"] and len(requests) == 7, followup
    assert all(repo.trajectories.load_trajectory(item["trajectory_id"]).steps == [] for item in joint["sources"])
    assert all(name == "hw_skill_list" for name, _ in port.calls)
    assert analyzer.cache.list_entries(category="media_learning") == []
    port.cell["calibration"] = {"camera": 2}
    refreshed = await operation.learn_from_media([str(source), str(other)], workcell="node/cell")
    assert refreshed["ok"] and refreshed["results"][0]["skill"] == joint["skill"] and len(requests) == 9, refreshed
    assert all("topology" in data for data, _ in requests[-2:])
    assert documents.load(doc.name) == doc  # binding-only refresh never revises portable content
    # Overlap with one source is not the same complete import. The existing joint
    # document must remain available to novelty comparison for the smaller scope.
    mode["branch"] = "skip"
    subset = await operation.learn_from_media([str(source)])
    assert subset["ok"] and subset["results"][0]["status"] == "clarification_needed", subset
    assert requests[-1][0]["compared_skills"]


@pytest.mark.asyncio
@pytest.mark.parametrize("branch, expected", [("ask", "clarification_needed"), ("skip", "no_skill"), ("unassessed", "evidence_retained_unassessed")])
async def test_joint_nonprocedural_decision_never_inspects_catalog(composition, finite_import, tmp_path, branch, expected):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    other = tmp_path / "other.mp4"
    other.write_bytes(b"different-historical-source")
    mode["joint"] = branch
    result = await operation.learn_from_media([str(source), str(other)])
    assert result["ok"] and result["results"][0]["status"] == expected, result
    assert len(requests) == 5 and not port.calls and not documents.load_all()
    assert requests[1][0]["overview"] and requests[3][0]["overview"]
    again = await operation.learn_from_media([str(other), str(source)])
    assert again["ok"] and again["results"][0]["status"] == expected and len(requests) == 5


@pytest.mark.asyncio
async def test_joint_ignored_source_is_not_aligned_and_foreign_selection_is_refused(composition, finite_import, tmp_path):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    other = tmp_path / "other.mp4"
    other.write_bytes(b"different-historical-source")
    mode["joint"] = "invented"
    result = await operation.learn_from_media([str(source), str(other)], workcell="node/cell")
    assert result["ok"] and not result["operation_complete"] and result["semantic_completeness"] == "partial", result
    assert result["results"][0]["status"] == "evidence_retained_unassessed"
    assert not documents.load_all() and not port.calls
    assert not result["results"][0].get("assessment", {}).get("selected_lessons")
    mode["joint"] = "select_one"
    result = await operation.learn_from_media([str(source), str(other)], workcell="node/cell")
    assert result["ok"] and result["results"][0]["status"] == "draft_saved", result
    joint = result["results"][0]
    selected = joint["assessment"]["selected_lessons"][0]["trajectory_id"]
    aligned = [item for item in joint["sources"] if item.get("alignment")]
    assert len(aligned) == 1 and aligned[0]["trajectory_id"] == selected
    assert len(joint["assessment"]["ignored_lessons"]) == 1
    from leapflow.learning.media_draft import render_media_result
    rendered = render_media_result(result)
    assert "selected lesson evidence" in rendered and "ignored lesson evidence" in rendered
    assert "Readiness is visible" not in rendered and "node/cell::observe" not in rendered
    assert aligned[0]["alignment"]["matches"][0]["expected"] == ["Readiness is visible"]
    assert aligned[0]["alignment"]["matches"][0]["chain"] == ["node/cell::observe"]
    assert rendered.count("Learning does not actuate hardware or approve execution.") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable_alignment", [False, True])
async def test_joint_pending_publication_recovers_without_redistillation(composition, finite_import, tmp_path, monkeypatch, unavailable_alignment):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    other = tmp_path / "other.mp4"
    other.write_bytes(b"second-owned-source")
    def unavailable():
        raise OSError("index unavailable")
    with monkeypatch.context() as patch:
        patch.setattr(index, "invalidate", unavailable)
        failed = await operation.learn_from_media([str(source), str(other)], workcell="node/cell")
    assert not failed["ok"] and len(documents.load_all()) == 1, failed
    before = documents.load_all()[0]
    calls = len(requests)
    prior = await repo.load(failed["results"][0]["trajectory_id"], scope=scope)
    prior_admission = json.loads(prior.manifest.model_provenance_json)["alignment"]["admission"]
    if unavailable_alignment:
        specs = await current_model_specs(owner)
        owner.publish(tuple(spec for spec in specs if spec.service_id != "align"))
        waiting = await operation.learn_from_media([str(other), str(source)], workcell="node/cell")
        assert waiting["ok"] and waiting["results"][0]["status"] == "draft_saved", waiting
        assert len(requests) == calls and documents.load_all()[0] == before
        owner.publish(specs)
    again = await operation.learn_from_media([str(other), str(source)], workcell="node/cell")
    assert again["ok"] and again["results"][0]["status"] == "draft_saved", again
    assert documents.load_all()[0] == before and len(requests) == calls
    current = await repo.load(prior.trajectory_id, scope=scope)
    admission = json.loads(current.manifest.model_provenance_json)["alignment"]["admission"]
    assert admission["admitted"] and admission["scope"] == asdict(scope)
    assert admission == prior_admission  # Specialist withdrawal does not revoke primary admission.


@pytest.mark.asyncio
@pytest.mark.parametrize("repeated", [False, True])
async def test_joint_cancel_and_shared_budget_keep_owned_checkpoints(composition, finite_import, tmp_path, monkeypatch, repeated):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    other = tmp_path / "other.mp4"
    other.write_bytes(b"second-owned-source")
    # Qualification plus two overview/reinspection pairs; composition has no call left.
    operation.limits = replace(operation.limits, max_model_calls=5)
    refused = await operation.learn_from_media([str(source), str(other)], workcell="node/cell")
    assert refused["ok"] and refused["results"][0]["status"] == "evidence_retained_unassessed", refused
    assert len(requests) == 4 and len(refused["results"][0]["sources"]) == 2
    assert not port.calls and not documents.load_all()
    operation.limits = replace(operation.limits, max_model_calls=9)
    mode.update(joint="cancel", entered=asyncio.Event())
    entered, release = threading.Event(), threading.Event()
    checkpoint = repo.trajectories.checkpoint_media_trajectory

    def pause_interruption(*args, **kwargs):
        if repeated and kwargs["checkpoint"]["stage"] == "interrupted":
            entered.set()
            assert release.wait(5)
        return checkpoint(*args, **kwargs)

    monkeypatch.setattr(repo.trajectories, "checkpoint_media_trajectory", pause_interruption)
    running = asyncio.create_task(operation.learn_from_media([str(source), str(other)], workcell="node/cell"))
    try:
        await asyncio.wait_for(mode["entered"].wait(), 2)
        running.cancel()
        if repeated:
            assert await asyncio.to_thread(entered.wait, 2)
            running.cancel()
            await asyncio.sleep(0.01)
            running.cancel()
            await asyncio.sleep(0.01)
            assert not running.done(), "Cancellation abandoned the other owned source checkpoints"
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 2)
    finally:
        release.set()
        await asyncio.gather(running, return_exceptions=True)
    assert not documents.load_all() and not port.calls and not operation._claims and not operation._tasks
    assert analyzer.cache.list_entries(category="media_learning") == []
    for item in refused["results"][0]["sources"]:
        record = await repo.load(item["trajectory_id"], scope=scope)
        assert record.stage == "interrupted" and record.manifest.assessment_json and not record.manifest.collections_json
    mode["joint"] = "learn"
    retried = await operation.learn_from_media([str(source), str(other)], workcell="node/cell")
    assert retried["ok"] and retried["results"][0]["status"] == "draft_saved", retried
    assert sum("source_digest" in data and "sources" not in data and "topology" not in data for data, _ in requests) == 4


@pytest.mark.asyncio
async def test_importer_shutdown_settles_owned_checkpoints_despite_repeated_cancel(
    composition, finite_import, tmp_path, monkeypatch,
):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    other = tmp_path / "other-shutdown.mp4"
    other.write_bytes(b"second-owned-shutdown-source")
    mode.update(joint="cancel", entered=asyncio.Event())
    entered, release = threading.Event(), threading.Event()
    checkpoint = repo.trajectories.checkpoint_media_trajectory

    def pause_interruption(*args, **kwargs):
        if kwargs["checkpoint"]["stage"] == "interrupted":
            entered.set()
            assert release.wait(5)
        return checkpoint(*args, **kwargs)

    monkeypatch.setattr(repo.trajectories, "checkpoint_media_trajectory", pause_interruption)
    running = asyncio.create_task(operation.learn_from_media([str(source), str(other)]))
    closing = None
    try:
        # Enter composition only after both sources finish bounded analysis. The
        # two-second assertions below measure shutdown, not source preparation.
        await asyncio.wait_for(mode["entered"].wait(), operation.limits.analysis_timeout_s)
        closing = asyncio.create_task(operation.aclose())
        assert await asyncio.to_thread(entered.wait, 2)
        closing.cancel()
        await asyncio.sleep(0.01)
        closing.cancel()
        await asyncio.sleep(0.01)
        assert not closing.done() and not running.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, 2)
        with pytest.raises(asyncio.CancelledError):
            await running
        assert not operation._claims and not operation._tasks
        assert not documents.load_all() and not port.calls
        assert analyzer.cache.list_entries(category="media_learning") == []
        retained = repo.trajectories.list_trajectories(user_id=scope.profile_id)
        assert len(retained) == 2
        for item in retained:
            record = await repo.load(item["id"], scope=scope)
            assert record.stage == "interrupted" and record.manifest.assessment_json
            assert record.manifest.result_json == "" and record.manifest.collections_json == ""
    finally:
        release.set()
        if not running.done():
            running.cancel()
        await asyncio.gather(running, *([closing] if closing is not None else []), return_exceptions=True)


@pytest.mark.asyncio
async def test_finite_import_skip_uses_no_catalog_and_retains_successful_assessment(composition, finite_import):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    mode["branch"] = "skip"
    result = await operation.learn_from_media([str(source)])
    assert result["ok"], result
    assert result["results"][0]["status"] == "clarification_needed" and not documents.load_all() and not port.calls
    assert len(requests) == 2 and requests[1][0]["overview"]
    again = await operation.learn_from_media([str(source)])
    assert again["ok"] and len(requests) == 2 and again["results"][0]["status"] == "clarification_needed"


@pytest.mark.asyncio
@pytest.mark.parametrize("branch, expected", [("ask", "clarification_needed"), ("unassessed", "evidence_retained_unassessed")])
async def test_finite_clarification_is_not_failed_understanding(composition, finite_import, branch, expected):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    mode["branch"] = branch
    result = await operation.learn_from_media([str(source)])
    assert result["ok"] and result["results"][0]["status"] == expected, result
    assert result["results"][0]["assessment"]["details"]["assessed"] is (branch == "ask")
    assert not documents.load_all() and not port.calls and len(requests) == 2
    assert requests[1][0]["overview"]
    again = await operation.learn_from_media([str(source)])
    assert again["ok"] and again["results"][0]["status"] == expected and len(requests) == 2


@pytest.mark.asyncio
async def test_finite_aggregate_budgets_stop_before_second_retention(composition, finite_import, tmp_path):
    operation, documents, index, source, port = finite_import
    operation.limits = replace(operation.limits, max_bytes=len(source.read_bytes()) + 1)
    other = tmp_path / "second.mp4"
    other.write_bytes(b"second-source-content")
    result = await operation.learn_from_media([str(source), str(other)])
    assert not result["ok"] and len(result["results"]) == 1 and not documents.load_all() and not port.calls
    assert result["failure"]["failure_code"] == result["failure_code"]
    operation.limits = replace(operation.limits, max_bytes=1024, max_duration_s=10)
    result = await operation.learn_from_media([str(source), str(other)])
    assert not result["ok"] and result["failure_code"] == "source_budget" and len(result["results"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable_alignment", [False, True])
async def test_finite_cancel_and_publication_retry_reconcile_exact_document(composition, finite_import, monkeypatch, unavailable_alignment):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    mode.update(branch="cancel", entered=asyncio.Event())
    running = asyncio.create_task(operation.learn_from_media([str(source)], workcell="node/cell"))
    await asyncio.wait_for(mode["entered"].wait(), 2)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert not documents.load_all() and not operation._claims
    mode["branch"] = "learn"
    def storage_unavailable():
        raise OSError("index unavailable")
    with monkeypatch.context() as patch:
        patch.setattr(index, "invalidate", storage_unavailable)
        failed = await operation.learn_from_media([str(source)], workcell="node/cell")
    assert not failed["ok"] and failed["failure_code"] == "storage_unavailable"
    assert len(documents.load_all()) == 1  # publication landed, checkpoint still pending
    before = documents.load_all()[0]
    calls = len(requests)
    prior = await repo.load(failed["results"][0]["trajectory_id"], scope=scope)
    prior_admission = json.loads(prior.manifest.model_provenance_json)["alignment"]["admission"]
    if unavailable_alignment:
        specs = await current_model_specs(owner)
        owner.publish(tuple(spec for spec in specs if spec.service_id != "align"))
        waiting = await operation.learn_from_media([str(source)], workcell="node/cell")
        assert waiting["ok"] and waiting["results"][0]["status"] == "draft_saved", waiting
        assert "publication" not in waiting["results"][0]  # Pending private prose is not exposed.
        assert len(requests) == calls and documents.load_all()[0] == before
        owner.publish(specs)
    retried = await operation.learn_from_media([str(source)], workcell="node/cell")
    assert retried["ok"], retried
    assert retried["results"][0]["status"] == "draft_saved"
    assert documents.load_all()[0] == before and len(requests) == calls
    current = await repo.load(prior.trajectory_id, scope=scope)
    admission = json.loads(current.manifest.model_provenance_json)["alignment"]["admission"]
    assert admission["admitted"] and admission["scope"] == asdict(scope)
    assert admission == prior_admission  # Specialist withdrawal does not revoke primary admission.
    assert analyzer.cache.list_entries(category="media_learning") == []


@pytest.fixture
async def contribution_store(finite_import, tmp_path):
    from leapflow.learning.document import SkillDocument, canonical_metadata
    from leapflow.storage.skill_library import SkillLibraryStore

    operation, documents, index, source, port = finite_import
    documents.save(SkillDocument("existing-readiness", "A supported existing procedure", instructions=["Inspect the initial state", "Proceed within declared limits"],
        postconditions=["The initial state is known"], allowed_tools="hw_skill_run",
        metadata=canonical_metadata({}, skill_id="existing-1", source="learned", revision=1, confidence=.9,
                                    requires_tools=["hw_skill_run"], dependencies_assessed=True)))
    library = SkillLibraryStore(tmp_path / "contributions.duckdb")
    documents.bind_revisions(library, operation.evidence.artifacts)
    try:
        yield library
    finally:
        library.close()


@pytest.mark.asyncio
async def test_task_aware_contribution_freezes_pairs_preserves_intent_and_resolves_both_sources(
    composition, finite_import, tmp_path, monkeypatch,
):
    from leapflow.learning.active_learning import SkillMerger
    from leapflow.learning.task_artifact import validate_pair
    from leapflow.skills.injector import SkillInjector
    from leapflow.storage.skill_library import SkillLibraryStore

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    initial = await operation.learn_from_media([str(source)], skill_name="task-aware", workcell="node/cell")
    assert initial["ok"] and initial["results"][0]["status"] == "draft_saved", initial
    before_md, before_json = documents.read_pair("task-aware")
    from leapflow.learning.document import SkillDocParser
    base = validate_pair(SkillDocParser().parse(before_md), before_json)
    library = SkillLibraryStore(tmp_path / "task-contributions.duckdb")
    documents.bind_revisions(library, repo.artifacts)
    repo.revisions = documents.revisions
    supplement = tmp_path / "supplement.mp4"
    supplement.write_bytes(b"independent historical supplemental source")
    mode["branch"] = "constraint"  # Supplemental knowledge, not a replacement procedure.
    approve = human.request_approval
    frozen_reviews = []

    async def inspect_frozen_change(request):
        if request.action.metadata.get("frozen_change_review"):
            assert documents.read_pair("task-aware") == (before_md, before_json)
            frozen_reviews.append(request)
        return await approve(request)

    monkeypatch.setattr(human, "request_approval", inspect_frozen_change)
    try:
        result = await operation.learn_from_media([str(supplement)], skill_name="task-aware", workcell="node/cell")
        preview = result["results"][0]
        assert result["ok"] and "suggestion" in preview, result
        item = library.load_suggestion(preview["suggestion"]["id"])
        assert preview["status"] == "correction_accepted" and len(frozen_reviews) == 1
        assert item.proposed_changes["contribution_kind"] == "supplemental_lesson"
        proposed_md = item.proposed_changes["proposed_document"]
        proposed_json = item.proposed_changes["proposed_task"].encode()
        proposed = validate_pair(SkillDocParser().parse(proposed_md), proposed_json)
        assert proposed.task_goal == base.task_goal and proposed.goal_source == base.goal_source
        assert proposed.goal_validation == base.goal_validation and proposed.conditions == base.conditions
        assert proposed.subtasks[:len(base.subtasks)] == base.subtasks
        assert len(proposed.sources) == 2 and len(proposed.references) > len(base.references)
        assert all(node.kind == "observation" and not node.checkpoint_ids
                   for node in proposed.subtasks[len(base.subtasks):])
        merger = SkillMerger(doc_store=documents)
        assert merger.apply(item, library).version == 2
        assert documents.read_pair("task-aware") == (proposed_md, proposed_json)
        snapshot = SkillInjector(documents.skills_dir, index=index).resolve("task-aware")
        assert snapshot.task == proposed and snapshot.task_digest == proposed.content_digest()
        trajectories = tuple(ref.removeprefix("trajectory:") for ref in snapshot.evidence_refs if ref.startswith("trajectory:"))
        assert preview["trajectory_id"] in trajectories
        for node in (proposed.subtasks[0], proposed.subtasks[-1]):
            references = await repo.read_task_references(proposed, scope=scope, trajectory_refs=trajectories,
                subtask_id=node.subtask_id, reference_ids=node.evidence_refs[:1], max_bytes=1024)
            assert references[0]["historical"] and not references[0]["egress_authorized"]
            entry = analyzer.cache.resolve_session_entry(references[0]["artifact_id"],
                workspace_id=scope.workspace_id, session_id=scope.session_id, max_bytes=1024)
            await repo.verify_task_reference(proposed, entry, scope=scope)
            analyzer.cache.discard_session_content(entry)
        assert documents.revisions.rollback("task-aware", 1).version == 1
        assert documents.read_pair("task-aware") == (before_md, before_json)
        assert snapshot.task == proposed  # Activation retained an immutable revision, not the later sidecar.
        receipt = library.load_suggestion(item.suggestion_id).proposed_changes["document_revision"]
        assert repo.artifacts.get_bytes(receipt["before_task_digest"]) == before_json
        assert repo.artifacts.get_bytes(receipt["after_task_digest"]) == proposed_json
        assert all(name == "hw_skill_list" for name, _ in port.calls)
    finally:
        library.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["partial", "unexpected", "cancel"])
async def test_task_reference_failed_materialization_cleans_only_its_owned_handles(
    composition, finite_import, monkeypatch, phase,
):
    from leapflow.learning.document import SkillDocParser
    from leapflow.learning.task_artifact import validate_pair

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    learned = await operation.learn_from_media([str(source)], skill_name="references", workcell="node/cell")
    content, companion = documents.read_pair("references")
    task = validate_pair(SkillDocParser().parse(content), companion)
    node = task.subtasks[0]
    entered, release = threading.Event(), threading.Event()
    persist = CacheManager.persist_session_content
    calls = 0

    def controlled(cache, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2 and phase == "partial":
            raise OSError("Second materialization unavailable")
        if calls == 2 and phase == "unexpected":
            raise RuntimeError("Unexpected materialization defect")
        entry = persist(cache, *args, **kwargs)
        if phase == "cancel":
            entered.set()
            assert release.wait(5)
        return entry

    monkeypatch.setattr(CacheManager, "persist_session_content", controlled)
    running = asyncio.create_task(repo.read_task_references(task, scope=scope,
        trajectory_refs=(learned["results"][0]["trajectory_id"],), subtask_id=node.subtask_id,
        reference_ids=node.evidence_refs[:2], max_bytes=1024))
    try:
        if phase == "cancel":
            assert await asyncio.to_thread(entered.wait, 2)
            running.cancel()
            await asyncio.sleep(.01)
            running.cancel()
            release.set()
        error = {"cancel": asyncio.CancelledError, "partial": OSError, "unexpected": RuntimeError}[phase]
        with pytest.raises(error):
            await asyncio.wait_for(running, 3)
        assert analyzer.cache.list_entries(category="media_learning") == []
        assert documents.read_pair("references") == (content, companion)
    finally:
        release.set()
        await asyncio.gather(running, return_exceptions=True)


@pytest.mark.asyncio
async def test_published_task_references_follow_the_skill_into_a_later_session(
    composition, finite_import, tmp_path,
):
    """A skill outlives the session and workspace that imported its video; its frames must too."""
    from leapflow.learning.document import SkillDocParser
    from leapflow.learning.task_artifact import validate_pair

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    learned = await operation.learn_from_media([str(source)], skill_name="portable-refs", workcell="node/cell")
    content, companion = documents.read_pair("portable-refs")
    task = validate_pair(SkillDocParser().parse(content), companion)
    trajectory_id = learned["results"][0]["trajectory_id"]
    node = task.subtasks[0]
    other = tmp_path / "other-workspace"
    later = replace(scope, workspace_id=workspace_id_for_path(other), session_id="later-session")
    token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(other),
        session_id=later.session_id, task_id="later-turn", orchestrator=ApprovalOrchestrator(human)))
    try:
        references = await repo.read_task_references(task, scope=later, trajectory_refs=(trajectory_id,),
            subtask_id=node.subtask_id, reference_ids=node.evidence_refs[:1], max_bytes=1024)
        assert references[0]["historical"] and not references[0]["egress_authorized"]
        assert references[0]["_frame"], "the view channel needs the retained image bytes"
        entry = analyzer.cache.resolve_session_entry(references[0]["artifact_id"],
            workspace_id=later.workspace_id, session_id=later.session_id, max_bytes=1024)
        await repo.verify_task_reference(task, entry, scope=later)
        analyzer.cache.discard_session_content(entry)
        # Unpublished evidence stays owned by the session that retained it, and another profile sees nothing.
        with pytest.raises(MediaSourceError):
            await repo.load(trajectory_id, scope=later)
        with pytest.raises(MediaSourceError):
            await repo.read_task_references(task, scope=replace(later, profile_id="foreign"),
                trajectory_refs=(trajectory_id,), subtask_id=node.subtask_id,
                reference_ids=node.evidence_refs[:1], max_bytes=1024)
    finally:
        reset_tool_context(token)


@pytest.mark.asyncio
async def test_task_reference_real_registry_rebind_reload_dispose_and_caller_isolation(
    composition, finite_import, tmp_path,
):
    from leapflow.domain.skill_types import SkillInvocation
    from leapflow.learning.document import SkillDocParser
    from leapflow.learning.task_artifact import validate_pair
    from leapflow.plugins.registry import ToolPluginRegistry
    from leapflow.plugins.scoped_registry import ScopedToolRegistry
    from leapflow.plugins.tool_plugins.media_learning import MediaLearningPlugin

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    learned = await operation.learn_from_media([str(source)], skill_name="registry-reference", workcell="node/cell")
    content, companion = documents.read_pair("registry-reference")
    task = validate_pair(SkillDocParser().parse(content), companion)
    active = SkillInvocation("registry-reference", "reference-turn", scope, task.skill_id,
        "registry-reference", task.revision, hashlib.sha256(content.encode()).hexdigest(),
        evidence_refs=("trajectory:" + learned["results"][0]["trajectory_id"],),
        task_contract_json=companion.decode(), task_digest=task.content_digest())
    plugin, registry = MediaLearningPlugin(), ToolPluginRegistry()
    plugin.__leapflow_plugin_path__ = str(Path(__file__).parents[1] / "src/leapflow/plugins/tool_plugins/media_learning.py")
    plugin.__leapflow_plugin_module__ = "tests._task_media_reload"
    scoped = ScopedToolRegistry(registry)
    fiber = scoped.create_fiber(plugin.plugin_id)
    scoped.scoped_register(plugin, fiber)
    registry.bind_runtime(settings=settings, artifact_store=repo.artifacts)
    registry.assemble()
    fiber.activate()
    node = task.subtasks[0]
    arguments = dict(task_digest=active.task_digest, subtask_id=node.subtask_id,
        reference_ids=list(node.evidence_refs[:1]), max_bytes=1024)
    token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(tmp_path),
        session_id=scope.session_id, task_id=active.task_id, skill_invocation=active))
    handles = []
    try:
        partial = await registry.tool_handlers["skill_reference"](**arguments)
        assert not partial["ok"] and "unavailable" in partial["error"]
        registry.bind_runtime(trajectory_store=repo.trajectories, event_bus=repo.signals, doc_store=documents)
        for field in ("profile_id", "workspace_id", "session_id"):
            other = replace(active, scope=replace(scope, **{field: "foreign"}))
            foreign_token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(tmp_path),
                session_id=scope.session_id, task_id=active.task_id, skill_invocation=other))
            try:
                refused = await registry.tool_handlers["skill_reference"](**arguments)
                assert not refused["ok"] and "caller" in refused["error"]
            finally:
                reset_tool_context(foreign_token)
        foreign_token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(tmp_path),
            session_id=scope.session_id, task_id="different-turn", skill_invocation=active))
        try:
            assert not (await registry.tool_handlers["skill_reference"](**arguments))["ok"]
        finally:
            reset_tool_context(foreign_token)
        before = dict(registry.tool_handlers)
        result = await before["skill_reference"](**arguments)
        assert result["ok"] and result["references"][0]["historical"]
        handles.extend(result["references"])
        registry.bind_runtime(trajectory_store=None)
        assert not (await registry.tool_handlers["skill_reference"](**arguments))["ok"]
        registry.bind_runtime(trajectory_store=repo.trajectories)
        version = registry.version
        new_fiber = scoped.reload(plugin.plugin_id)
        await asyncio.sleep(0)
        assert plugin._behavior._closed  # Sync reload scheduled the real owning effect cleanup.
        assert registry.version > version and registry.tool_handlers["skill_reference"] is not before["skill_reference"]
        assert not (await before["skill_reference"](**arguments))["ok"]
        result = await registry.tool_handlers["skill_reference"](**arguments)
        assert result["ok"]
        handles.extend(result["references"])
        await new_fiber.scope.async_dispose()
        assert "skill_reference" not in registry.tool_handlers
        assert documents.read_pair("registry-reference") == (content, companion)
    finally:
        reset_tool_context(token)
        await scoped.get_fiber(plugin.plugin_id).scope.async_dispose()
        scoped.dispose_plugin(plugin.plugin_id, prune_metadata=True)
        for reference in handles:
            entry = analyzer.cache.resolve_session_entry(reference["artifact_id"],
                workspace_id=scope.workspace_id, session_id=scope.session_id, max_bytes=1024)
            analyzer.cache.discard_session_content(entry)


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["timeout", "dispose"])
async def test_task_reference_timeout_and_disposal_wait_for_owned_cache_cleanup(
    composition, finite_import, tmp_path, monkeypatch, interruption,
):
    from leapflow.domain.skill_types import SkillInvocation
    from leapflow.learning.document import SkillDocParser
    from leapflow.learning.task_artifact import validate_pair
    from leapflow.plugins.registry import ToolPluginRegistry
    from leapflow.plugins.scoped_registry import ScopedToolRegistry
    from leapflow.plugins.tool_plugins.media_learning import MediaLearningPlugin

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    learned = await operation.learn_from_media([str(source)], skill_name="cancel-reference", workcell="node/cell")
    content, companion = documents.read_pair("cancel-reference")
    task = validate_pair(SkillDocParser().parse(content), companion)
    active = SkillInvocation("cancel-reference", "reference-turn", scope, task.skill_id,
        "cancel-reference", task.revision, hashlib.sha256(content.encode()).hexdigest(),
        evidence_refs=("trajectory:" + learned["results"][0]["trajectory_id"],),
        task_contract_json=companion.decode(), task_digest=task.content_digest())
    if interruption == "timeout":
        settings = replace(settings, learning_media_import='{"acquisition_timeout_s": 0.1}')
    registry, plugin = ToolPluginRegistry(), MediaLearningPlugin()
    registry.register(plugin)
    registry.bind_runtime(settings=settings, artifact_store=repo.artifacts, trajectory_store=repo.trajectories,
        event_bus=repo.signals, doc_store=documents)
    scoped = ScopedToolRegistry(registry)
    scoped.adopt_existing_plugins()
    registry.assemble()
    entered, release = threading.Event(), threading.Event()
    persist = CacheManager.persist_session_content

    def paused(cache, *args, **kwargs):
        entry = persist(cache, *args, **kwargs)
        entered.set()
        assert release.wait(5)
        return entry

    monkeypatch.setattr(CacheManager, "persist_session_content", paused)
    token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(tmp_path),
        session_id=scope.session_id, task_id=active.task_id, skill_invocation=active))
    node = task.subtasks[0]
    running = asyncio.create_task(registry.tool_handlers["skill_reference"](task_digest=active.task_digest,
        subtask_id=node.subtask_id, reference_ids=list(node.evidence_refs[:1]), max_bytes=1024))
    disposing = None
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        if interruption == "dispose":
            disposing = asyncio.create_task(scoped.get_fiber(plugin.plugin_id).scope.async_dispose())
            await asyncio.sleep(0.01)
            assert not disposing.done()
        else:
            await asyncio.sleep(0.15)
        assert not running.done()
        release.set()
        if interruption == "dispose":
            await asyncio.wait_for(disposing, 2)
            with pytest.raises(asyncio.CancelledError):
                await running
        else:
            result = await asyncio.wait_for(running, 2)
            assert not result["ok"] and "timed out" in result["error"]
        assert not plugin._behavior._reference_tasks
        assert analyzer.cache.list_entries(category="media_learning") == []
    finally:
        release.set()
        await asyncio.gather(running, *([disposing] if disposing else []), return_exceptions=True)
        reset_tool_context(token)
        await scoped.get_fiber(plugin.plugin_id).scope.async_dispose()


@pytest.mark.asyncio
async def test_historical_retention_revoked_during_model_consent_never_reads_or_sends(
    composition, finite_import, tmp_path, monkeypatch,
):
    from leapflow.domain.skill_types import SkillInvocation
    from leapflow.learning.document import SkillDocParser
    from leapflow.learning.task_artifact import TaskEvidenceReader, validate_pair
    from tests.test_model_tools import compose

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    learned = await operation.learn_from_media([str(source)], skill_name="revocable", workcell="node/cell")
    content, companion = documents.read_pair("revocable")
    task = validate_pair(SkillDocParser().parse(content), companion)
    trajectory_id = learned["results"][0]["trajectory_id"]
    node = task.subtasks[0]
    references = await repo.read_task_references(task, scope=scope, trajectory_refs=(trajectory_id,),
        subtask_id=node.subtask_id, reference_ids=node.evidence_refs[:1], max_bytes=1024)
    active = SkillInvocation("reference-call", "reference-turn", scope, task.skill_id, "revocable", task.revision,
        hashlib.sha256(content.encode()).hexdigest(), evidence_refs=("trajectory:" + trajectory_id,),
        task_contract_json=companion.decode(), task_digest=task.content_digest())
    specialist, registry, scoped, plugin, sent = compose(
        {"selected_id": "a", "rationale": "eligible"}, processing_location="local")
    registry.bind_runtime(settings=settings, artifact_store=repo.artifacts)
    assert plugin._behavior.task_evidence_reader is None
    registry.bind_runtime(trajectory_store=repo.trajectories, event_bus=repo.signals, doc_store=documents)
    assert isinstance(plugin._behavior.task_evidence_reader, TaskEvidenceReader)
    # Explicit dependency removal must not leave the previous reader alive.
    registry.bind_runtime(trajectory_store=None)
    assert plugin._behavior.task_evidence_reader is None
    registry.bind_runtime(trajectory_store=repo.trajectories)
    accessed = []
    original = CacheManager.read_session_entry

    def record_read(*args, **kwargs):
        accessed.append("historical-bytes")
        return original(*args, **kwargs)

    monkeypatch.setattr(CacheManager, "read_session_entry", record_read)

    class RevokingHuman(Human):
        async def request_approval(self, request):
            if request.action.kind == "network.fetch":
                checkpoint = await repo.load(trajectory_id, scope=scope)
                header = checkpoint.header()
                assert repo.trajectories.checkpoint_media_trajectory(trajectory_id, expected=header,
                    checkpoint={**header, "retained": False})
            return await super().request_approval(request)

    observer = RevokingHuman()
    token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(tmp_path),
        session_id=scope.session_id, task_id=active.task_id, skill_invocation=active,
        orchestrator=ApprovalOrchestrator(observer)))
    try:
        result = await registry.tool_handlers["model_query"]("specialist", {
            "goal": "choose", "candidates": [{"id": "a", "description": "eligible"}]},
            {"image": references[0]["artifact_id"]})
        assert not result["ok"] and "revoked" in result["error"], result
        assert any(request.action.kind == "network.fetch" for request in observer.requests)
        assert not sent and not accessed and not specialist._handles
    finally:
        reset_tool_context(token)
        entry = analyzer.cache.resolve_session_entry(references[0]["artifact_id"],
            workspace_id=scope.workspace_id, session_id=scope.session_id, max_bytes=1024)
        analyzer.cache.discard_session_content(entry)
        await scoped.get_fiber(plugin.plugin_id).scope.async_dispose()
        await specialist.aclose()


@pytest.mark.asyncio
async def test_existing_skill_correction_is_reviewed_once_owned_and_reversible(composition, finite_import, contribution_store):
    from leapflow.learning.active_learning import SkillMerger
    from leapflow.learning.document import SkillDocParser, leapflow_metadata
    from leapflow.learning.media_draft import render_media_result

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    original = documents.read_content("existing-readiness")
    result = await operation.learn_from_media([str(source)], skill_name="existing-readiness", workcell="node/cell")
    assert result["ok"] and result["results"][0]["status"] == "correction_accepted", result
    preview = result["results"][0]
    assert "Procedure corrected." in render_media_result(result)
    item = contribution_store.load_suggestion(preview["suggestion"]["id"])
    assert item.status == "approved" and item.existing_skill_id == "existing-1"
    assert item.proposed_changes["contribution_kind"] == "relearned_revision"
    assert item.proposed_changes["media_evidence"]["scope"] == asdict(scope)
    assert documents.read_content("existing-readiness") != original and len(documents.load_all()) == 1
    assert len(requests) == 3 and port.calls and all(name == "hw_skill_list" for name, _ in port.calls)
    assert len([request for request in human.requests if request.action.metadata.get("frozen_change_review")]) == 1
    proposal = SkillDocParser().parse(item.proposed_changes["proposed_document"])
    assert proposal.instructions == documents.load("existing-readiness").instructions
    assert "Observe the readiness signal before proceeding" in "\n".join(proposal.instructions)
    assert proposal.postconditions == ["Readiness was observed"]
    assert proposal.allowed_tools == "hw_skill_run" and leapflow_metadata(proposal.metadata)["requires_tools"] == ["hw_skill_run"]
    assert "node/cell" not in item.proposed_changes["proposed_document"]
    assert preview["trajectory_id"] not in "\n".join(proposal.instructions)
    assert proposal.source_trajectory_id == preview["trajectory_id"]
    published = documents.read_pair("existing-readiness")
    catalog_calls = list(port.calls)
    repeated = await operation.learn_from_media([{"trajectory_id": preview["trajectory_id"]}], skill_name="existing-readiness", workcell="node/cell")
    assert repeated["results"][0]["status"] == "reinforcement_noop" and len(requests) == 4, repeated
    assert requests[-1][0]["prior_understanding"] and requests[-1][0]["artifact_order"] == []
    assert port.calls == catalog_calls
    assert documents.read_pair("existing-readiness") == published
    assert contribution_store.load_pending_suggestions() == []
    assert len([request for request in human.requests if request.action.metadata.get("frozen_change_review")]) == 1
    anchor = await repo.load(preview["trajectory_id"], scope=scope)
    with pytest.raises(MediaSourceError, match="Contribution"):
        await repo.checkpoint(anchor, replace(anchor.manifest, result_json="{}"), stage="completed")
    merger = SkillMerger(doc_store=documents)
    assert merger.apply(item, contribution_store).version == 2
    receipt = contribution_store.load_suggestion(item.suggestion_id).proposed_changes["document_revision"]
    assert repo.artifacts.get_bytes(receipt["before_digest"]).decode() == original
    assert merger.apply(item, contribution_store).version == 2
    assert documents.revisions.rollback("existing-readiness", 1).version == 1
    assert documents.read_content("existing-readiness") == original


@pytest.mark.asyncio
@pytest.mark.parametrize("branch", ["reinforces", "covered"])
async def test_existing_skill_reinforcement_has_no_alignment_revision_or_runtime_success(composition, finite_import, contribution_store, branch):
    from leapflow.learning.active_learning import SkillMerger
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    mode["branch"] = branch
    original = documents.read_content("existing-readiness")
    result = await operation.learn_from_media([str(source)], skill_name="existing-readiness", workcell="node/cell")
    assert result["ok"] and result["results"][0]["suggestion"]["kind"] == "reinforcement", result
    item = contribution_store.load_suggestion(result["results"][0]["suggestion"]["id"])
    assert result["results"][0]["status"] == "reinforcement_noop"
    assert item.proposed_changes["proposed_document"] == "" and len(requests) == 2 and not port.calls
    assert contribution_store.load_pending_suggestions() == []
    assert SkillMerger(doc_store=documents).apply(item, contribution_store).version == 1
    assert contribution_store.load_suggestion(item.suggestion_id).status == "approved"
    assert documents.read_content("existing-readiness") == original and not documents.revisions.history("existing-1")
    assert contribution_store.load_executions("existing-1") == []
    anchor = await repo.load(result["results"][0]["trajectory_id"], scope=scope)
    receipt = json.loads(anchor.manifest.result_json)
    changed = json.loads(json.dumps(receipt))
    changed["contribution"]["proposed_changes"]["proposed_document"] = "Unreviewed mutation"
    with pytest.raises(MediaSourceError, match="Contribution"):
        await repo.checkpoint(anchor, replace(anchor.manifest, result_json=json.dumps(changed)), stage="completed")


@pytest.mark.asyncio
async def test_contribution_queue_interruption_and_stale_parallel_base(composition, finite_import, contribution_store, tmp_path, monkeypatch):
    from leapflow.learning.active_learning import SkillMerger
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    original = documents.read_content("existing-readiness")

    def unavailable(*args, **kwargs):
        raise OSError("Local queue interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(contribution_store, "save_suggestion", unavailable)
        failed = await operation.learn_from_media([str(source)], skill_name="existing-readiness", workcell="node/cell")
    assert not failed["ok"] and documents.read_content("existing-readiness") == original
    record = await repo.load(failed["results"][0]["trajectory_id"], scope=scope)
    assert record.stage == "contribution_pending" and json.loads(record.manifest.result_json)["contribution"]
    calls = len(requests)
    approve = human.request_approval
    entered = asyncio.Event()

    async def wait_for_review(request):
        if request.action.metadata.get("frozen_change_review"):
            entered.set()
            await asyncio.Event().wait()
        return await approve(request)

    async def interrupt_review(selected):
        entered.clear()
        running = asyncio.create_task(operation.learn_from_media(selected,
            skill_name="existing-readiness", workcell="node/cell"))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running
        finally:
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)

    # Source/model admission stays governed; cancel only the actual frozen review.
    with monkeypatch.context() as patch:
        patch.setattr(human, "request_approval", wait_for_review)
        await interrupt_review([{"trajectory_id": record.trajectory_id}])
        assert len(requests) == calls
        first, = contribution_store.load_pending_suggestions()
        assert documents.read_content("existing-readiness") == original
        other = tmp_path / "more-evidence.mp4"
        other.write_bytes(b"independent-supplemental-evidence")
        await interrupt_review([str(other)])
    pending = contribution_store.load_pending_suggestions()
    assert len(pending) == 2
    second_item = next(item for item in pending if item.suggestion_id != first.suggestion_id)
    recovered = await operation.learn_from_media([{"trajectory_id": record.trajectory_id}],
        skill_name="existing-readiness", workcell="node/cell")
    assert recovered["ok"] and recovered["results"][0]["skill"]["revision"] == 2, recovered
    assert SkillMerger(doc_store=documents).apply(first, contribution_store).version == 2
    with pytest.raises(ValueError, match="changed since"):
        SkillMerger(doc_store=documents).apply(second_item, contribution_store)
    assert contribution_store.load_suggestion(second_item.suggestion_id).status == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("branch", ["contradicts", "constraint"])
async def test_existing_skill_constraint_or_correction_preserves_supported_kind(composition, finite_import, contribution_store, branch):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    mode["branch"] = branch
    result = await operation.learn_from_media([str(source)], skill_name="existing-readiness")
    assert result["ok"] and result["results"][0]["status"] == "correction_accepted", result
    # Every recording gets one bounded temporal look before a supported change is reviewed.
    assert len(requests) == 2 and not port.calls
    item = contribution_store.load_suggestion(result["results"][0]["suggestion"]["id"])
    if branch == "constraint":
        assert item.proposed_changes["contribution_kind"] == "supplemental_lesson"
        assert "The readiness indication must remain visible" in item.proposed_changes["proposed_document"]
        assert "Observe the readiness signal before proceeding" not in item.proposed_changes["proposed_document"]
    else:
        assert item.proposed_changes["contribution_kind"] == "relearned_revision"
        assert "Observe the readiness signal before proceeding" in item.proposed_changes["proposed_document"]
    assert len([request for request in human.requests if request.action.metadata.get("frozen_change_review")]) == 1
    assert not contribution_store.load_pending_suggestions()


@pytest.mark.asyncio
@pytest.mark.parametrize("branch", ["scene", "scene-repeat"])
async def test_importer_optional_scene_refinement_uses_real_owned_export(composition, finite_import, branch):
    import base64
    import io
    import time
    from PIL import Image
    from leapflow.hardware.snapshot_evidence import SnapshotEvidenceService

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    mode["branch"] = "scene-repeat" if branch == "scene-repeat" else "scene"
    spec = SkillSpec("observe", "1", "Share a passive readiness image", {"type": "object",
        "properties": {"camera": {"type": "string"}}, "required": ["camera"]},
        effect="read", motion_allowed=False, evidence_media="image")
    port.cell["skills"] = [{**spec.to_dict(), "available": True}]
    content = io.BytesIO()
    Image.new("RGB", (8, 8), (20, 30, 40)).save(content, format="PNG")
    sink = SnapshotEvidenceService(lambda: replace(settings, hardware_share_frames=True), repo.signals)
    port.scene_sink = sink
    port.scene_response = lambda: {"frame": "live-frame", "capture_id": "capture", "camera": "camera",
        "observed_at": time.time(), "valid_for_s": 60, "validity_timebase": "node_remaining_duration",
        "sync": {"synchronized": False}, "objects": {"no_depth": ["look-only"]},
        "image": {"mime": "image/png", "data": base64.b64encode(content.getvalue()).decode()}}
    try:
        result = await operation.learn_from_media([str(source)], workcell="node/cell")
        assert result["ok"] and result["results"][0]["status"] == "draft_saved", result
        record = await repo.load(result["results"][0]["trajectory_id"], scope=scope)
        understanding = record.manifest.understanding_json
        runs = [args for name, args in port.calls if name == "hw_skill_run"]
        assert len(runs) == 1 and runs[0]["args"] == {"camera": "camera"}
        doc = documents.load(result["results"][0]["skill"]["name"])
        assert "live-frame" not in str(doc) and "capture" not in str(doc)
        alignment = parse_evidence(FlowAlignment, record.manifest.alignment_json)
        # Session-local retention is policy-allowed, so the live view reaches alignment.
        assert len(requests) == 4  # Overview, temporal reinspection, catalog alignment, live refinement.
        assert alignment.live_evidence_refs, record.manifest.limitations
        data, blocks = requests[-1]
        view = data["live_views"][0]
        assert view["workcell"] == "node/cell" and view["observed_at"] > 1000
        assert json.loads(view["context_json"])["sync"] == {"synchronized": False}
        assert len(blocks) == 4  # Request, instruction, adjacent caption, and only the fresh current image.
        assert blocks[1]["text"] == "Task instruction:\n" + data["instruction"]
        assert blocks[2]["type"] == "text" and view["label"] in blocks[2]["text"]
        assert blocks[3]["type"] == "image_url"
        assert data["artifact_order"] == [view["label"]]
        assert all(item["kind"] == "image" for item in data["views"])
        assert view["evidence_ref"] not in {item["evidence_ref"] for item in data["views"]}
        assert view["evidence_ref"] not in str(doc)
        assert alignment.matches[0].status == ("unresolved" if branch.endswith("repeat") else "matched")
        assert (await repo.load(record.trajectory_id, scope=scope)).manifest.understanding_json == understanding
        assert result["hardware_actuated"] is False and analyzer.cache.list_entries(category="media_learning") == []
    finally:
        await sink.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("branch", ["historical", "historical-repeat", "budget"])
async def test_importer_decisive_interval_refinement_is_bounded_owned_and_restart_reusable(composition, finite_import, branch):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    mode["branch"] = "historical-repeat" if branch == "historical-repeat" else "historical"
    if branch == "budget":
        # Qualification, overview, reinspection, baseline alignment; no refinement call.
        operation.limits = replace(operation.limits, max_model_calls=4)
    result = await operation.learn_from_media([str(source)], workcell="node/cell")
    assert result["ok"] and result["results"][0]["status"] == "draft_saved", result
    record = await repo.load(result["results"][0]["trajectory_id"], scope=scope)
    refined = [item for item in record.manifest.artifacts if item.label.startswith("refinement_")]
    if branch == "budget":
        assert not refined and len(requests) == 3
        assert "budget exhausted" in " ".join(record.manifest.limitations)
    else:
        assert len(refined) == 2 and len(requests) == 4
        assert [item.source_time_origin_s for item in refined] == pytest.approx([2, 2.9])
        assert all(SourceInterval(2, 3).contains(item.source_interval) for item in refined)
        context = DemonstrationAlignmentContract.parse_request(json.loads(record.manifest.alignment_context_json))
        assert context.understanding == parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
        assert context.refinement_questions == ("What is visible in the decisive middle interval?",), record.manifest.limitations
        blocks = requests[-1][1]
        assert len(blocks) == 6  # Request, instruction, adjacent captions, and only the two requested refinement images.
        assert [part["type"] for part in blocks] == ["text", "text", "text", "image_url", "text", "image_url"]
        assert blocks[1]["text"] == "Task instruction:\n" + requests[-1][0]["instruction"]
        assert requests[-1][0]["artifact_order"] == ["historical_" + item.label for item in refined]
        assert all(label in blocks[2 + 2 * index]["text"]
                   for index, label in enumerate(requests[-1][0]["artifact_order"]))
        if branch == "historical":
            calls, decoding = len(requests), len(analyzer.decoder.calls)
            repeated = await operation.learn_from_media([{"trajectory_id": record.trajectory_id}], workcell="node/cell")
            assert repeated["ok"] and len(requests) == calls and len(analyzer.decoder.calls) == decoding
    assert not any(name == "hw_skill_run" for name, _ in port.calls)
    assert analyzer.cache.list_entries(category="media_learning") == []


def test_refinement_contract_rejects_motion_leases_foreign_roles_and_intervals():
    from leapflow.learning.flow_alignment import passive_observation
    topology, cell = topology_fixture()
    spec = SkillSpec("observe", "1", "Share a passive image", {"type": "object", "properties": {
        "camera": {"type": "string"}}, "required": ["camera"]}, effect="read", motion_allowed=False, evidence_media="image")
    cell["skills"] = [{**spec.to_dict(), "available": True}]
    tools = ({"function": {"name": "hw_skill_run"}},)
    request = ObservationRefinement("readiness", "Resolve the visible indication", "node/cell::observe", '{"camera":"camera"}')
    topology = project_topology(tools, (cell,), selected_workcell="node/cell")
    assert passive_observation(topology, request)[1] == {"camera": "camera"}
    alignment_request, _, _ = bound_prerequisite_case()
    alignment_request = replace(alignment_request, topology=topology)
    assert 'Exact eligible observation_requests: ["node/cell::observe"]' in alignment_request.with_instruction().instruction
    for restricted in (replace(topology, selected_workcell=""),
                       replace(topology, capabilities=(replace(topology.capabilities[0], available=False),)),
                       replace(topology, capabilities=(replace(topology.capabilities[0], contract_complete=False),)),
                       replace(topology, capabilities=(replace(topology.capabilities[0], tool_id="other"),))):
        assert "Exact eligible observation_requests: []" in replace(alignment_request, topology=restricted).with_instruction().instruction
    for field, value in (("effect", "write"), ("motion_allowed", True), ("leased", True),
                         ("evidence_media", "video"), ("evidence_media", "")):
        invalid = {**cell, "skills": [{**cell["skills"][0], field: value}]}
        invalid_topology = project_topology(tools, (invalid,), selected_workcell="node/cell")
        assert "Exact eligible observation_requests: []" in replace(alignment_request, topology=invalid_topology).with_instruction().instruction
        with pytest.raises(ValueError):
            passive_observation(invalid_topology, request)
    for invalid in (replace(request, capability_ref="other/cell::observe"),
                    replace(request, arguments_json='{"camera":"invented"}'),
                    replace(request, arguments_json='{"camera":"camera", "zoom":{"frame":"historical"}}')):
        with pytest.raises(ValueError):
            passive_observation(topology, invalid)
    with pytest.raises(ValueError):
        passive_observation(project_topology(tools, (cell,)), request)


@pytest.mark.asyncio
async def test_historical_refinement_cancel_retries_owned_evidence_without_partial_skill(composition, finite_import, monkeypatch):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    mode["branch"] = "historical"
    entered = asyncio.Event()
    sample = analyzer.decoder.sample

    async def pause_decisive_interval(*args, **kwargs):
        if kwargs["interval"] == SourceInterval(2, 3):
            entered.set()
            await asyncio.Event().wait()
        return await sample(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(analyzer.decoder, "sample", pause_decisive_interval)
        task = asyncio.create_task(operation.learn_from_media([str(source)], workcell="node/cell"))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            assert len(requests) == 3 and requests[1][0]["overview"] and "topology" in requests[2][0]
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert not documents.load_all() and not operation._claims
    assert analyzer.cache.list_entries(category="media_learning") == []
    resumed = await operation.learn_from_media([str(source)], workcell="node/cell")
    assert resumed["ok"] and resumed["results"][0]["status"] == "draft_saved", resumed
    assert len(requests) == 4  # Committed overview/reinspection and baseline match were retained.
    assert sum("source_digest" in data for data, _ in requests) == 2
    record = await repo.load(resumed["results"][0]["trajectory_id"], scope=scope)
    assert record.stage == "completed" and len([item for item in record.manifest.artifacts if item.label.startswith("refinement_")]) == 2
    assert not any(name == "hw_skill_run" for name, _ in port.calls)


@pytest.mark.asyncio
async def test_catalog_and_materialized_media_budgets_are_shared_across_instances(composition, finite_import):
    from leapflow.learning.alignment_catalog import CallerAlignmentCatalog

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    record, handle = await retain(analyzer, owner, repo, scope)
    try:
        record, _ = await analyzer.assess(record, handle=handle, budget=MediaAnalysisBudget(analyzer.limits))
        meaning = parse_evidence(DemonstrationUnderstanding, record.manifest.understanding_json)
        budget = MediaAnalysisBudget(replace(analyzer.limits, max_catalog_reads=1, max_frames=1, max_bytes=64))
        await CallerAlignmentCatalog(analyzer.limits).snapshot(meaning, workcell="node/cell", budget=budget)
        with pytest.raises(MediaSourceError, match="read budget"):
            await CallerAlignmentCatalog(analyzer.limits).snapshot(meaning, workcell="node/cell", budget=budget)
        assert len(port.calls) == 1 and budget.remaining_reads == 0
        for kind, size in (("image", -1), ("video", True), ("image", 0), ("text", 1)):
            with pytest.raises(MediaSourceError):
                budget.admit_media(kind, size)
        assert budget.remaining_media_bytes == 64 and budget.remaining_frames == 1
        budget.admit_media("image", 32)
        for kind, size in (("image", 1), ("video", 33)):
            with pytest.raises(MediaSourceError):
                budget.admit_media(kind, size)
        budget.admit_media("video", 32)
        assert budget.remaining_frames == budget.remaining_media_bytes == 0
    finally:
        await handle.aclose()


@pytest.mark.asyncio
async def test_refinement_consent_revocation_retains_meaning_without_publication_or_another_route(composition, finite_import):
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    mode["branch"] = "historical"
    # Revoke the existing endpoint grant through its real store after coarse
    # matching; then deny the next evidence-egress request at the human boundary.
    from leapflow.tools.execution_context import current_tool_context
    grants = current_tool_context().orchestrator.grants
    original_sample = analyzer.decoder.sample

    async def deny_derived_egress(*args, **kwargs):
        frames = await original_sample(*args, **kwargs)
        if kwargs["interval"] == SourceInterval(2, 3):
            grants.revoke_where(lambda item: item.action_kind == "network.fetch", binding={"session_id": scope.session_id})
            human.deny_model = True
        return frames

    analyzer.decoder.sample = deny_derived_egress
    result = await operation.learn_from_media([str(source)], workcell="node/cell")
    assert not result["ok"] and result["failure"]["category"] == "authorization" and "revoked" in result["error"], result
    assert result["failure_code"] == "permission_denied"
    record = await repo.load(result["results"][0]["trajectory_id"], scope=scope)
    assert record.manifest.understanding_json and not documents.load_all()
    assert len(requests) == 3  # No further egress after overview, reinspection, and baseline alignment.
    assert not record.manifest.alignment_json  # New evidence invalidates the old correspondence; revocation cannot restore authority.
    assert not any(name == "hw_skill_run" for name, _ in port.calls)
    assert analyzer.cache.list_entries(category="media_learning") == []


@pytest.mark.asyncio
async def test_importer_preserves_bounded_page_selection_choices_without_analyzing_a_video(composition, finite_import):
    from leapflow.learning.media_draft import render_media_result
    from leapflow.learning.media_source import HttpMediaResolver
    from leapflow.tools.web_fetch import FetchOutcome

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    fetched = []

    class PageTransport:
        name = "page-boundary"

        def available(self):
            return True

        async def fetch(self, request):
            fetched.append(request.url)
            return FetchOutcome(200, request.url, "text/html",
                b'<video src="one.mp4?token=private-one"></video>'
                b'<video src="two.mp4?token=private-two"></video>', False, self.name, 1)

    operation.resolvers["http"] = HttpMediaResolver(settings, transport=PageTransport())
    result = await operation.learn_from_media(["https://93.184.216.34/page?signature=private-page"])
    assert result["ok"] is False and result["failure_code"] == "source_ambiguous"
    assert result["choices"] == ["video_index=0", "video_index=1"]
    rendered = render_media_result(result)
    assert all(choice in rendered for choice in result["choices"])
    assert "private-" not in rendered and "private-" not in json.dumps(result)
    assert len(fetched) == 1 and not requests and not port.calls
    assert not documents.load_all() and not result["results"]
    assert not operation._claims


@pytest.mark.asyncio
@pytest.mark.parametrize("acquisition_bytes", [True, -1, 1.5, 1, 1025])
async def test_importer_rejects_invalid_adapter_acquisition_totals_before_decoding(
    composition, finite_import, acquisition_bytes,
):
    from leapflow.learning.media_source import LocalMediaResolver

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    operation.limits = replace(operation.limits, max_bytes=1024)

    class AdapterBoundary(LocalMediaResolver):
        async def resolve(self, *args, **kwargs):
            media = await super().resolve(*args, **kwargs)
            return replace(media, acquisition_bytes=acquisition_bytes)

    operation.resolvers["local"] = AdapterBoundary()
    result = await operation.learn_from_media([str(source)])
    assert not result["ok"] and result["failure_code"] == "source_budget", result
    assert not result["results"] and not requests and not port.calls
    assert not analyzer.decoder.calls and not documents.load_all()
    assert not operation._claims
    assert analyzer.cache.list_entries(category="media_learning") == []


@pytest.mark.asyncio
async def test_importer_charges_page_acquisition_across_sources_before_analysis(composition, finite_import):
    from leapflow.learning.media_source import HttpMediaResolver
    from leapflow.tools.web_fetch import FetchOutcome

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    page = b'<video src="clip.mp4"></video>'
    content = b"bounded-video"
    fetched = []

    class TransportBoundary:
        name = "total-acquisition-boundary"

        def available(self):
            return True

        async def fetch(self, request):
            fetched.append((request.url, request.max_bytes))
            is_page = request.url.endswith("page")
            body = page if is_page else content
            return FetchOutcome(200, request.url, "text/html" if is_page else "video/mp4",
                body[:request.max_bytes], len(body) > request.max_bytes, self.name, 1)

    operation.resolvers["http"] = HttpMediaResolver(settings, transport=TransportBoundary())
    # Enough for both clips and the first page, but not the second page.
    operation.limits = replace(operation.limits, max_bytes=len(page) + len(content) * 2)
    result = await operation.learn_from_media(["https://93.184.216.34/one/page", "https://93.184.216.34/two/page"])
    assert not result["ok"] and result["failure_code"] == "source_truncated", result
    assert [limit for _, limit in fetched] == [len(page) + len(content) * 2, len(content) * 2, len(content)]
    assert len(result["results"]) == 1  # the fully acquired first source remains retryable
    record = await repo.load(result["results"][0]["trajectory_id"], scope=scope)
    assert record.stage == "admitted" and not record.manifest.understanding_json
    assert await repo.read(record, "source", max_bytes=1024) == content
    assert not requests and not port.calls and not documents.load_all()
    assert not operation._claims and analyzer.cache.list_entries(category="media_learning") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["withdraw", "timeout"])
async def test_multisource_acquisition_failure_retains_completed_source_for_explicit_retry(
    composition, finite_import, tmp_path, failure,
):
    from leapflow.learning.media_source import LocalMediaResolver, MediaResolverRegistry

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    second = tmp_path / "second.mp4"
    second.write_bytes(b"second-owned-demonstration")
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    class AdapterBoundary(LocalMediaResolver):
        paused = True

        async def resolve(self, selected, **kwargs):
            calls.append(selected.locator)
            media = await super().resolve(selected, **kwargs)
            if selected.locator == str(second) and self.paused:
                entered.set()
                await release.wait()
            return media

    adapter, adapters = AdapterBoundary(), MediaResolverRegistry()
    withdraw = adapters.register("local", adapter)
    operation.resolvers = adapters.snapshot({"local": LocalMediaResolver()})
    if failure == "timeout":
        operation.limits = replace(operation.limits, acquisition_timeout_s=.1)
    running = asyncio.create_task(operation.learn_from_media([str(source), str(second)], goal="Observe readiness"))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        if failure == "withdraw":
            withdraw()
            release.set()
        failed = await asyncio.wait_for(running, 2)
        assert not failed["ok"] and failed["failure_code"] == (
            "source_adapter_unavailable" if failure == "withdraw" else "source_timeout"), failed
        assert len(failed["results"]) == 1
        retained_id = failed["results"][0]["trajectory_id"]
        retained = await repo.load(retained_id, scope=scope)
        assert retained.stage == "admitted" and not retained.manifest.understanding_json
        assert await repo.read(retained, "source", max_bytes=1024) == source.read_bytes()
        assert not requests and not port.calls and not documents.load_all() and not operation._claims
        assert analyzer.cache.list_entries(category="media_learning") == []

        # Retry is explicit and uses the retained first source, not a refetch.
        adapter.paused = False
        withdraw()
        undo = adapters.register("local", adapter)
        try:
            operation.resolvers = adapters.snapshot({"local": LocalMediaResolver()})
            operation.limits = analyzer.limits
            mode["branch"], mode["joint"] = "ask", "ask"
            resumed = await operation.learn_from_media(
                [{"trajectory_id": retained_id}, str(second)], goal="Observe readiness")
            assert resumed["ok"] and resumed["hardware_actuated"] is False, resumed
            assert calls == [str(source), str(second), str(second)]
            assert len(requests) == 5 and not documents.load_all() and not port.calls
            assert requests[1][0]["overview"] and requests[3][0]["overview"]
            assert len(repo.trajectories.list_trajectories(limit=20)) == 2
            assert (await repo.load(retained_id, scope=scope)).manifest.understanding_json
            assert not operation._claims and analyzer.cache.list_entries(category="media_learning") == []
        finally:
            undo()
    finally:
        withdraw()
        release.set()
        if not running.done():
            running.cancel()
        await asyncio.gather(running, return_exceptions=True)


def bound_prerequisite_case(*, paired=False, default="camera"):
    from leapflow.learning.media_contract import HistoricalMediaView

    _, cell = topology_fixture()
    cell["roles"]["camera.wrist"] = "second-camera"
    names = ("left", "right") if paired else ("camera",)
    entry = cell["skills"][0]
    entry.update(args_schema={"type": "object", "properties": {
        name: {"type": "string", "enum": ["camera", "camera.wrist"], "default": default} for name in names}},
        requires=["record:pair.{left}.{right}" if paired else "calib:{camera}"], evidence_media="image")
    tuples = [{"left": role, "right": role} for role in ("camera", "camera.wrist")] if paired else [{"camera": "camera"}]
    entry["prerequisite_bindings"] = {"revision": "1", "status": "assessed", "arguments": list(names),
                                      "bindings": tuples, "reason": ""}
    entry["bindings"] = {name: ["camera", "camera.wrist"] for name in names}
    topology = project_topology(({"function": {"name": "hw_skill_run"}},), (cell,), selected_workcell="node/cell")
    point = SourceInterval(0, 0)
    refs = ("historical-owned",)
    observed = EvidenceClaim("Readiness is visible", "observed", refs)
    transition = DemonstrationTransition("readiness", point, ("indicator",), (observed,), (observed,),
        EvidenceClaim("Observe readiness", "inferred", refs), observed, evidence_refs=refs)
    lesson = DemonstrationLesson("lesson", "Observe readiness", point, ("readiness",), ("Observe readiness",), refs)
    understanding = DemonstrationUnderstanding("a" * 64, point, "historical-1", "Readiness was observed", (point,), (),
        (DemonstrationRole("indicator", "Readiness indication"),), (transition,), (lesson,), "learn", "Reusable observation",
        selected_lesson_ids=("lesson",))
    view = HistoricalMediaView("historical", refs[0], "image", point, 0)
    request = AlignmentRequest(understanding, topology, (view,), (), "model", "policy")
    result = parse_evidence(FlowAlignment, alignment_result(asdict(request)))
    binding = tuples[0]
    match = replace(result.matches[0], prerequisite_bindings=((topology.capabilities[0].reference,
        json.dumps(binding, sort_keys=True, separators=(",", ":"))),))
    return request, replace(result, matches=(match,)), cell


@pytest.mark.parametrize("bad", ["unbound", "camera-b", "foreign", "command", "duplicate"])
def test_matched_alignment_requires_exact_advisory_prerequisite_arguments(bad):
    request, result, cell = bound_prerequisite_case()
    validate_alignment(request, result)
    match = result.matches[0]
    ref, encoded = match.prerequisite_bindings[0]
    changes = {
        "unbound": (), "camera-b": ((ref, '{"camera":"camera.wrist"}'),),
        "foreign": (("other/cell::observe", encoded),),
        "command": ((ref, '{"camera":"camera","pose":[1,2,3]}'),),
        "duplicate": ((ref, encoded), (ref, encoded)),
    }
    with pytest.raises(ValueError):
        validate_alignment(request, replace(result, matches=(replace(match, prerequisite_bindings=changes[bad]),)))
    # A rejected current binding never mutates the immutable historical account.
    assert request.understanding.revision == "historical-1"


def test_noncanonical_binding_spacing_is_accepted_and_normalised():
    # JSON spacing is representation, not meaning: the same arguments in another
    # layout validate and are stored in the canonical form.
    request, result, _ = bound_prerequisite_case()
    match = result.matches[0]
    ref, encoded = match.prerequisite_bindings[0]
    spaced = ((ref, json.dumps(json.loads(encoded), indent=2)),)
    validate_alignment(request, replace(result, matches=(replace(match, prerequisite_bindings=spaced),)))
    assert normalize_alignment(replace(result, matches=(replace(match, prerequisite_bindings=spaced),))) == result


def test_correlated_prerequisites_cannot_be_reconstructed_from_display_unions():
    request, result, cell = bound_prerequisite_case(paired=True)
    validate_alignment(request, result)
    match = result.matches[0]
    ref = match.prerequisite_bindings[0][0]
    with pytest.raises(ValueError, match="exact node-supported"):
        validate_alignment(request, replace(result, matches=(replace(match,
            prerequisite_bindings=((ref, '{"left":"camera","right":"camera.wrist"}'),)),)))
    assert cell["skills"][0]["bindings"]["left"] == cell["skills"][0]["bindings"]["right"]


@pytest.mark.parametrize("change", ["missing", "legacy", "unassessed", "oversized", "removed-camera", "malformed"])
def test_missing_or_changed_node_tuple_evidence_invalidates_matched_status(change):
    request, result, cell = bound_prerequisite_case()
    validate_alignment(request, result)
    entry = cell["skills"][0]
    evidence = entry["prerequisite_bindings"]
    if change == "missing":
        entry.pop("prerequisite_bindings")
    elif change == "legacy":
        evidence["revision"] = "0"
    elif change == "unassessed":
        evidence["status"] = "unassessed"
    elif change == "oversized":
        evidence["bindings"] *= 129
    elif change == "removed-camera":
        evidence["bindings"] = []
    else:
        evidence["bindings"] = [{"camera": "camera", "unrelated": "motion"}]
    topology = project_topology(({"function": {"name": "hw_skill_run"}},), (cell,), selected_workcell="node/cell")
    assert topology.content_digest() != request.topology.content_digest()
    with pytest.raises(ValueError):
        validate_alignment(replace(request, topology=topology), replace(result, structural_digest=topology.content_digest()))
    unresolved = replace(result.matches[0], status="unresolved", prerequisite_bindings=(),
                         unresolved_requirements=("Prerequisite readiness needs authoritative evidence",))
    validate_alignment(replace(request, topology=topology), replace(result,
        structural_digest=topology.content_digest(), matches=(unresolved,)))


@pytest.mark.parametrize("camera", ["camera", "camera.wrist"])
def test_passive_read_defaults_use_the_same_exact_node_prerequisite_authority(camera):
    from leapflow.learning.flow_alignment import passive_observation

    request, result, cell = bound_prerequisite_case(default=camera)
    refinement = ObservationRefinement("readiness", "Is readiness visible?", request.topology.capabilities[0].reference)
    if camera == "camera":
        capability, arguments = passive_observation(request.topology, refinement)
        assert arguments == {"camera": "camera"}
    else:
        with pytest.raises(ValueError, match="exact node-supported"):
            passive_observation(request.topology, refinement)
    # Look-only declarations acquire no new calibration prerequisite.
    entry = cell["skills"][0]
    entry["requires"] = []
    entry.pop("prerequisite_bindings")
    topology = project_topology(({"function": {"name": "hw_skill_run"}},), (cell,), selected_workcell="node/cell")
    assert passive_observation(topology, refinement)[1] == {"camera": camera}


def test_flow_match_prerequisite_evidence_roundtrips_as_immutable_pairs():
    from leapflow.domain.demonstration import evidence_json

    request, result, cell = bound_prerequisite_case(paired=True)
    restored = parse_evidence(FlowAlignment, evidence_json(result))
    assert restored == result and type(restored.matches[0].prerequisite_bindings) is tuple
    validate_alignment(request, restored)


def _configure_cli_media_boundaries(monkeypatch, tmp_path, branch, decoder, requests, human):
    import leapflow.plugins as plugins
    from leapflow.perception.video.media import FFmpegMediaDecoder

    monkeypatch.setattr(plugins, "_registry", None)
    monkeypatch.setattr(plugins, "_scoped_registry", None)
    for key, value in {
        "LEAPFLOW_DATA_DIR": str(tmp_path / "data"), "LEAPFLOW_PROFILE": "bootstrap",
        "LEAPFLOW_WORKSPACE_ROOT": str(tmp_path),
        "LEAPFLOW_LLM_API_KEY": "" if branch == "no_model" else "hermetic-primary-key",
        "LEAPFLOW_LLM_BASE_URL": "http://127.0.0.1:8080/v1",
        "LEAPFLOW_LLM_MODEL": "primary-multimodal", "LEAPFLOW_LLM_SUPPORTS_VISION": "true",
        "LEAPFLOW_LLM_PROCESSING_LOCATION": "local",
        "LEAPFLOW_VLM_API_KEY": "", "LEAPFLOW_VISUAL_TRACK_ENABLED": "false",
        "LEAPFLOW_HARDWARE_ENABLED": "false", "LEAPFLOW_WEB_TRANSPORT": "httpx",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(tmp_path)
    settings = load_config()
    assert not settings.llm_services  # Production PRIMARY-only composition, no specialist declarations.
    for name in ("probe", "validate", "sample", "clip"):
        async def decode(self, *args, _method=name, **kwargs):
            return await getattr(decoder, _method)(*args, **kwargs)
        monkeypatch.setattr(FFmpegMediaDecoder, name, decode)
    monkeypatch.setattr("leapflow.cli.approval_view.prompt_approval", human.request_approval)
    async def respond(request):
        if request.method == "GET":
            assert str(request.url).startswith("https://93.184.216.34/")
            requests.append(("source", str(request.url)))
            return httpx.Response(200, headers={"Content-Type": "video/mp4"}, content=b"cli-video")
        assert request.url.host == "127.0.0.1" and branch != "no_model", request.url
        payload = json.loads(request.content)
        message = next(item for item in payload["messages"] if item["role"] == "user")
        if isinstance(message["content"], str):
            assert any("security-risk classifier" in item.get("content", "") for item in payload["messages"] if item["role"] == "system")
            requests.append(("auxiliary", "risk"))
            body = recorded_response({})
            body["choices"][0]["message"]["content"] = "0.5"
            return httpx.Response(200, json=body)
        if message["content"][0]["text"].startswith("The image has a left half"):
            return primary_probe_response(payload)
        data = structured_input(message["content"])
        requests.append(("model", data))
        result = alignment_result(data) if "topology" in data else visual_result(data, branch)
        return httpx.Response(200, json=recorded_response(result))

    async def send(self, request):
        return await httpx.MockTransport(respond).handle_async_request(request)

    def refuse_sync(self, request):
        raise AssertionError("CLI media tests must not send synchronous provider traffic")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse_sync)
    return settings


@pytest.mark.parametrize("source_kind", ["local", "http"])
@pytest.mark.parametrize("branch, expected", [
    ("no_model", "evidence_retained_unassessed"), ("skip", "clarification_needed"),
    ("ask", "clarification_needed"), ("learn", "draft_saved"),
])
def test_cli_media_full_bootstrap_uses_real_context_and_owned_persistence(
    monkeypatch, tmp_path, capsys, source_kind, branch, expected,
):
    from leapflow.cli import cli
    from leapflow.plugins import get_registry, get_scoped_registry
    from leapflow.tools import shell_tools

    decoder, requests, human = DecoderBoundary(), [], Human()
    previous_gate = shell_tools._approval_gate
    settings = _configure_cli_media_boundaries(monkeypatch, tmp_path, branch, decoder, requests, human)
    assert settings.has_llm_credentials is (branch != "no_model") and not settings.hardware_enabled
    source = tmp_path / "quoted source.mp4"
    source.write_bytes(b"cli-video")
    locator = str(source) if source_kind == "local" else "https://93.184.216.34/clip.mp4?token=private-bootstrap"
    try:
        assert cli.main(["--no-daemon", "--mock-host", "teach", "--from-video", locator,
                         "--goal", "Observe readiness before proceeding"]) == 0
        output = capsys.readouterr().out
        assert expected.replace("_", " ").capitalize() in output, output
        assert "Learning does not actuate hardware" in output
        assert "private-bootstrap" not in output
        trajectories = TrajectoryStore(settings.duckdb_path)
        try:
            imported = [trajectories.load_trajectory(item["id"])
                        for item in trajectories.list_trajectories(limit=20)]
            imported = [item for item in imported if item.metadata.get("demonstration_import")]
            assert len(imported) == 1
            trajectory = imported[0]
            assert trajectory.steps == []
            header = trajectory.metadata["demonstration_import"]
            assert header["retained"] and header["stage"] == "completed"
            scope = RecordScope(**header["scope"])
            assert scope.profile_id == settings.profile and scope.workspace_id == workspace_id_for_path(tmp_path)
            assert scope.session_id
            artifacts = ContentAddressedArtifactStore(settings.profile_layout.evolution_artifacts_dir)
            evidence = OwnedMediaEvidence(artifacts, trajectories, get_registry().last_bound_deps["event_bus"], settings)
            async def reload_owned():
                token = set_tool_context(ToolExecutionContext.from_strings(
                    workspace_root=str(tmp_path), session_id=scope.session_id, task_id="reload-evidence"))
                try:
                    with pytest.raises(MediaSourceError, match="owning workspace/session"):
                        await evidence.load(trajectory.trajectory_id, scope=replace(scope, session_id="foreign"))
                    return await evidence.load(trajectory.trajectory_id, scope=scope)
                finally:
                    reset_tool_context(token)
            checkpoint = asyncio.run(reload_owned())
            assert checkpoint.stage == "completed" and checkpoint.manifest_ref.to_dict() == header["manifest"]
            manifest = checkpoint.manifest
            assert manifest.scope == scope and manifest.admission.scope == scope
            assert manifest.source_digest == hashlib.sha256(b"cli-video").hexdigest()
            assert json.loads(manifest.result_json)["status"] == expected
            assert "private-bootstrap" not in json.dumps(asdict(manifest))
            model_requests = [item for kind, item in requests if kind == "model"]
            assert len(model_requests) == (0 if branch == "no_model" else 2)
            if model_requests:
                assert not model_requests[0]["overview"] and model_requests[1]["overview"]
                assert all("topology" not in item for item in model_requests)
            assert bool(trajectories.load_episodes(trajectory.trajectory_id)) == (branch == "learn")
            documents = list(settings.skills_dir.glob("*/SKILL.md"))
            assert bool(documents) == (branch == "learn")
            if branch == "learn":
                from leapflow.learning.document import SkillDocParser
                from leapflow.learning.task_artifact import validate_pair

                assert not manifest.alignment_json  # No workcell was requested; learning needs no alignment.
                content = documents[0].read_text(encoding="utf-8")
                companion = documents[0].with_name("task.json").read_bytes()
                task = validate_pair(SkillDocParser().parse(content), companion)
                assert task and task.subtasks[0].procedure == ("Observe the readiness signal before proceeding",)
                assert "Resolve current capabilities and scene bindings before execution" in content
                assert "Observe the readiness signal before proceeding" in content
            assert CacheManager(settings.profile_layout.cache, profile_id=settings.profile).list_entries(category="media_learning") == []
            # Retaining the requested evidence and saving the draft are policy decisions, not human choices;
            # sending the evidence to a model still is one.
            assert not any(request.action.metadata.get("platform") == "demonstration_evidence" for request in human.requests)
            assert bool(human.requests) is (branch != "no_model")
        finally:
            trajectories.close()
    finally:
        # Dispose the real import fiber and restore the process-global shell gate.
        fiber = get_scoped_registry().get_fiber("media_learning")
        if fiber is not None:
            asyncio.run(fiber.scope.async_dispose())
        shell_tools.set_approval_gate(previous_gate)
        assert not get_registry().last_bound_deps["model_services"]._handles


@pytest.mark.asyncio
async def test_production_media_tool_dependency_snapshot_builds_real_import(composition, finite_import, monkeypatch):
    from leapflow.tools.media_learning import MediaLearningTool
    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    tool = MediaLearningTool()
    unavailable = json.loads(json.dumps(await tool.learn_from_media([str(source)])))
    assert unavailable["ok"] is False and unavailable["failure_code"] == "learning_unavailable"
    assert unavailable["failure"]["context"]["session_id"] == scope.session_id
    assert unavailable["hardware_actuated"] is False
    monkeypatch.setattr("leapflow.perception.video.media.FFmpegMediaDecoder", lambda: analyzer.decoder)
    tool.bind_runtime(settings=settings, model_services=owner, event_bus=repo.signals,
                      trajectory_store=repo.trajectories, artifact_store=repo.artifacts, doc_store=documents, skill_index=index)
    result = await tool.learn_from_media([str(source)], workcell="node/cell")
    assert result["ok"], result
    assert result["results"][0]["status"] == "draft_saved"
    assert not tool._operations and not tool._claims
    await tool.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase, trigger", [("persist", "cancel"), ("persist", "timeout"), ("discard", "cancel")])
async def test_temporary_media_settles_repeated_cancellation_before_discard(composition, monkeypatch, phase, trigger):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    cache = analyzer.cache
    entered, release = threading.Event(), threading.Event()
    entries = []
    persist, discard = cache.persist_session_content, cache.discard_session_content

    def write(*args, **kwargs):
        if phase == "persist":
            entered.set()
            assert release.wait(5)
        entry = persist(*args, **kwargs)
        entries.append(entry)
        return entry

    def remove(entry):
        if phase == "discard":
            entered.set()
            assert release.wait(5)
        return discard(entry)

    monkeypatch.setattr(cache, "persist_session_content", write)
    monkeypatch.setattr(cache, "discard_session_content", remove)

    async def use():
        async with temporary_media(cache, b"owned-temporary-view", scope=scope, limits=analyzer.limits,
                suffix=".jpg", metadata={"historical": True},
                budget=ActiveCallBudget(0.02) if trigger == "timeout" else None):
            pass

    running = asyncio.create_task(use())
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        if trigger == "timeout":
            await asyncio.sleep(0.05)
        else:
            running.cancel()
            await asyncio.sleep(0.01)
        running.cancel()
        await asyncio.sleep(0.01)
        running.cancel()
        await asyncio.sleep(0.01)
        assert not running.done(), "Temporary media outlived its cancelled owner"
        release.set()
        with pytest.raises(TimeoutError if trigger == "timeout" else asyncio.CancelledError):
            await asyncio.wait_for(running, 2)
        assert entries and all(not Path(entry.path).exists() for entry in entries)
        assert cache.list_entries(category="media_learning") == []
    finally:
        release.set()
        await asyncio.gather(running, return_exceptions=True)


@pytest.mark.asyncio
async def test_frame_budget_is_shared_among_the_sources_actually_analysed(composition):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    limits = replace(analyzer.limits, max_frames=16, max_sources=4)
    budget = MediaAnalysisBudget(limits)
    operation = await owner.acquire_primary_operation(primary_tasks_for_media(), limits=limits,
                                                      charge_request=budget.charge_request)
    try:
        handle = operation.handle("demonstration_understanding")
        content = b"single-demonstration-frame-budget"
        record = await repo.retain(AcquiredMedia(scope, "local", hashlib.sha256(content).hexdigest(),
                                                "video/mp4", content), METADATA, goal="", analysis_revision=analyzer.revision(handle))
        # The overview takes half of the unreserved share; the dense re-inspection keeps the rest.
        assert MediaAnalysisBudget(limits).coarse_frames == 1
        budget.allocate_coarse((record,), handle)
        assert budget.coarse_frames == 6 and budget.refinement_reserve == 4
        assert len(analyzer._view_plan(SourceInterval(0, 8), handle, 10, budget)) == 6
    finally:
        await operation.aclose()


def grasp_account(data: UnderstandingRequest, *, dense: bool, restated: bool = False) -> dict:
    """The coarse overview cannot see the grasp; the dense views show it step by step."""
    refs = tuple(item.evidence_ref for item in data.views)
    shown = tuple(item.evidence_ref for item in data.views if item.label.startswith("dense_"))
    # The grasp lies between the first two overview frames in either pass.
    grasp_end = next(view for view in data.views if view.label == "frame_1" or view.label.startswith("detail_frame_1_"))
    interval = SourceInterval(data.views[0].interval.start_s, grasp_end.interval.start_s)
    endpoints = (refs[0], grasp_end.evidence_ref)
    before = EvidenceClaim("Box rests on the table", "observed", (refs[0],))
    after = EvidenceClaim("Box is held above the table", "observed", (refs[-1],))
    action = EvidenceClaim("Gripper closes on the box and lifts it" if dense else "Grasp and lift (intervening motion unobserved)",
                           "inferred", (*endpoints, *shown))
    transition = DemonstrationTransition("grasp", interval, ("gripper",), (before,), (after,),
                                        action, after, evidence_refs=(*endpoints, *shown),
                                        uncertainties=("Jaw closure lies between dense frames",) if dense else ("The grasp between the frames is not seen",))
    lesson = DemonstrationLesson("grasp-lesson", "Grasp and lift the box", interval, ("grasp",),
        ("Close the gripper on the box", "Lift the box until it clears the table") if dense else (),
        (*endpoints, *shown) if dense else endpoints, kind="procedure" if dense else "observation",
        evidence_sufficient=True, goal_relevance="relevant" if data.goal else "unspecified")
    account = asdict(DemonstrationUnderstanding(data.source_digest, data.source_interval, data.revision,
        "Box is grasped and lifted" if dense else "The box leaves the table by an unseen action",
        data.inspected_intervals, data.omitted_intervals, (DemonstrationRole("gripper", "Gripper"),),
        (transition,), (lesson,), "learn", "A supported grasp is reusable", selected_lesson_ids=("grasp-lesson",),
        value=.8, evidence_confidence=.7))
    if restated:
        # A real answer may carry the per-image state table and simultaneously restate
        # the same instants differently. The table owns the observation, so the run must
        # still complete instead of discarding eight minutes of analysis.
        first = data.views[0]
        account["view_states"] = [
            {"label": view.label, "claims": [
                {"text": claim.text, "basis": claim.basis, "evidence_refs": [view.label]}]}
            for view, claim in ((first, before), (grasp_end, after))]
        account["transitions"][0]["before"] = [asdict(EvidenceClaim("Box is already lifted", "observed", (first.label,)))]
        account["transitions"][0]["after"] = [asdict(EvidenceClaim("Box is still on the table", "observed", (grasp_end.label,)))]
    return account


@pytest.mark.asyncio
@pytest.mark.parametrize("pixels", ["plain", "detail", "repeated", "restated"])
async def test_unseen_transition_mechanics_are_reinspected_densely_before_assessment(composition, monkeypatch, pixels):
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    analyzer.limits = replace(analyzer.limits, max_frames=12)
    detail = pixels == "detail"
    restated = pixels == "restated"
    if pixels == "repeated":
        sample = analyzer.decoder.sample

        async def repeated_images(*args, **kwargs):
            frames = await sample(*args, **kwargs)
            content = b"\xff\xd8\xffdecoded-stationary-frame"
            return tuple(replace(frame, content=content, content_digest=hashlib.sha256(content).hexdigest())
                         for frame in frames)

        monkeypatch.setattr(analyzer.decoder, "sample", repeated_images)
    if detail:
        from io import BytesIO
        from PIL import Image

        sample = analyzer.decoder.sample

        async def actual_images(*args, **kwargs):
            frames = await sample(*args, **kwargs)
            image = Image.new("RGB", (320, 200), "white")
            image.paste("blue", (64, 40, 96, 80))
            result = []
            for frame in frames:
                image.paste((int(frame.source_time_s * 20), 0, 0), (0, 0, 16, 16))
                output = BytesIO()
                image.save(output, format="JPEG")
                content = output.getvalue()
                result.append(replace(frame, content=content, content_digest=hashlib.sha256(content).hexdigest()))
            return tuple(result)

        monkeypatch.setattr(analyzer.decoder, "sample", actual_images)
    budget = MediaAnalysisBudget(analyzer.limits)
    operation = await owner.acquire_primary_operation(primary_tasks_for_media(), limits=analyzer.limits,
                                                      charge_request=budget.charge_request)
    try:
        await analyzer.consultation.qualify_primary(operation, budget)
        handle = operation.handle("demonstration_understanding")
        def response(payload, data):
            request = DemonstrationUnderstandingContract.parse_request(
                {key: data[key] for key in UnderstandingRequest.__dataclass_fields__})
            dense = any(item.label.startswith("dense_") for item in request.views)
            result = grasp_account(request, dense=dense, restated=restated)
            if detail and not dense:
                result["roles"][0]["image_regions"] = [
                    asdict(EvidenceRegion((request.views[0].label,), (.2, .2, .3, .4))),
                    asdict(EvidenceRegion((request.views[1].label,), (.3, .3, .4, .5))),
                    asdict(EvidenceRegion((request.views[-1].label,), (.7, .6, .8, .8)))]
                result["roles"] = (*result["roles"], asdict(DemonstrationRole("other-subject", "Another localized subject", (
                    EvidenceRegion((request.views[1].label,), (.1, .1, .15, .15)),))))
            return httpx.Response(200, json=recorded_response(result))

        mode["http_response"] = response
        content = b"grasp-between-coarse-frames"
        record = await repo.retain(AcquiredMedia(scope, "local", hashlib.sha256(content).hexdigest(),
            "video/mp4", content), METADATA, goal="Pick the box", analysis_revision=analyzer.revision(handle))
        budget.allocate_coarse((record,), handle)
        result, report = await analyzer.assess(record, handle=handle, budget=budget)
        assert report.decision is LearnabilityDecision.LEARN and report.details["generation_eligible"] is True
        overview, dense = (data for data, _ in requests)
        assert [view["label"] for view in overview["views"]] == [f"frame_{index}" for index in range(4)]
        # The gap between frame_0 and frame_1 is re-inspected inside itself, beside the overview that remains.
        gap = SourceInterval(0, overview["views"][1]["interval"]["start_s"])
        labels = [view["label"] for view in dense["views"]]
        assert {view["interval"]["start_s"] for view in overview["views"]} <= {
            view["interval"]["start_s"] for view in dense["views"]}
        assert len(labels) == 8 and len(set(view["interval"]["start_s"] for view in dense["views"])) == 8
        assert any(label.startswith("detail_") for label in labels) is detail
        stamps = [view["interval"]["start_s"] for view in dense["views"] if view["label"].startswith("dense_")]
        assert len(stamps) == 4 and any(gap.start_s < stamp < gap.end_s for stamp in stamps)
        assert any(gap.end_s < stamp < METADATA.duration_s for stamp in stamps)  # Unrepresented time is inspected too.
        assert stamps == sorted(stamps) and len(set(stamps)) == 4
        assert sum(len(times) for _, times in analyzer.decoder.calls) == 8 and budget.remaining_frames == 4
        if detail:
            from leapflow.perception.video.media import DETAIL_WINDOW_PREFIX

            last = overview["views"][-1]["interval"]["start_s"]
            window = (.1, .1, .8, .8)  # Both roles' complete declared extents remain in every comparison.
            assert all(tuple(view["display_window"]) == window for view in dense["views"])
            assert len({tuple(view["display_window"]) for view in dense["views"]}) == 1
            assert {view["interval"]["start_s"] for view in dense["views"] if view["label"].startswith("detail_")} == {
                view["interval"]["start_s"] for view in overview["views"]}
            for artifact in result.manifest.artifacts:
                pixels = Image.open(BytesIO(await repo.read(result, artifact.label, max_bytes=analyzer.limits.max_bytes))) if artifact.kind == "image" else None
                if artifact.label.startswith(("dense_", "detail_")):
                    retained_window, = [tuple(json.loads(fact.removeprefix(DETAIL_WINDOW_PREFIX)))
                                        for fact in artifact.transformations if fact.startswith(DETAIL_WINDOW_PREFIX)]
                    assert retained_window == window
                    assert pixels.size == (320, 100)
                    assert pixels.width * pixels.height <= 320 * 200
                    assert max(pixels.size) <= 320  # The admitted source's longest side never grows.
                    assert "source sha256=" in artifact.transformations[-1] and "same source PTS" in artifact.transformations[-1]
                elif artifact.kind == "image":
                    assert pixels.size == (320, 200)
            assert len(json.loads(result.manifest.model_provenance_json)["detail_selection"]) == 4
            from leapflow.learning.media_analysis import _detail_window

            originals = [item for item in result.manifest.artifacts if item.label.startswith("frame_")]
            role = DemonstrationRole("sparse", "Partially localized", (
                EvidenceRegion((originals[1].artifact.artifact_id,), (.2, .2, .3, .4)),
                EvidenceRegion((originals[2].artifact.artifact_id,), (.3, .3, .4, .5))))
            assert _detail_window(result, (role,)) == (.2, .2, .4, .5)
            assert _detail_window(result, ()) == ()
            foreign = replace(role, image_regions=(EvidenceRegion(("foreign-image",), (.1, .1, .9, .9)),))
            assert _detail_window(result, (foreign,)) == ()
            repeated = replace(originals[1], label="repeated-pixels", source_interval=SourceInterval(last, last),
                               source_time_origin_s=last)
            duplicate = replace(result, manifest=replace(result.manifest,
                artifacts=(*result.manifest.artifacts, repeated)))
            assert _detail_window(duplicate, (role,)) == (.2, .2, .4, .5)
            reversed_manifest = replace(duplicate, manifest=replace(duplicate.manifest,
                artifacts=tuple(reversed(duplicate.manifest.artifacts))))
            assert _detail_window(reversed_manifest, (role,)) == (.2, .2, .4, .5)
        understanding = parse_evidence(DemonstrationUnderstanding, result.manifest.understanding_json)
        assert understanding.transitions[0].action.basis == "inferred"
        if restated:
            # The exact-image state observation won, and the conflict was disclosed.
            assert understanding.transitions[0].before[0].text == "Box rests on the table"
            assert understanding.transitions[0].after[0].text == "Box is held above the table"
            assert any("restated inconsistently" in item for item in understanding.unknowns)
        assert {view["evidence_ref"] for view in dense["views"] if view["label"].startswith("dense_")} <= set(
            understanding.transitions[0].action.evidence_refs)
        assert understanding.selected_lessons()[0].procedure == ("Close the gripper on the box", "Lift the box until it clears the table")
        # This intentionally sparse external answer cites interiors only in its action.
        # Attaching/citing pixels without comparing their states is not full meaning.
        limitation, = result.manifest.limitations
        assert limitation.startswith("Temporal state comparison incomplete:")
        assert all(f"{stamp:.3f} s" in limitation for stamp in stamps)
        inspected_gaps = json.loads(result.manifest.model_provenance_json)["reinspected_intervals"]
        assert asdict(gap) in inspected_gaps
        assert asdict(SourceInterval(gap.end_s, dense["views"][-1]["interval"]["end_s"])) in inspected_gaps
        again, _ = await analyzer.assess(await repo.load(record.trajectory_id, scope=scope), handle=handle,
                                          budget=MediaAnalysisBudget(analyzer.limits))
        assert again == result and len(requests) == 2
    finally:
        await operation.aclose()


def test_dense_plan_follows_unseen_transitions_and_the_remaining_frame_capacity():
    def account(*pairs):
        return DemonstrationUnderstanding("a" * 64, SourceInterval(0, 45.5), "r", "s", (), (), (),
            tuple(DemonstrationTransition(f"t{index}", SourceInterval(*interval), (), (), (),
                EvidenceClaim("step", basis, ("ref",)), EvidenceClaim("effect", basis, ("ref")))
                for index, (interval, basis) in enumerate(pairs)), (), "learn", "supported")
    coarse = {f"frame_{index}": 45.5 * index / 11 for index in range(12)}
    budget = MediaAnalysisBudget(MediaImportLimits(max_frames=28))
    budget.remaining_frames = 16
    # Every bridged transition and uncovered interval is a candidate, including
    # already-procedural overviews; touching windows stay separate and overlaps merge.
    gaps = _mechanics_gaps(account(((0, coarse["frame_1"]), "unknown"), ((coarse["frame_1"], coarse["frame_10"]), "inferred"),
                                   ((coarse["frame_10"], 45.5), "unknown")))
    assert gaps[0] == SourceInterval(coarse["frame_1"], coarse["frame_10"])
    assert set(gaps) == {SourceInterval(0, coarse["frame_1"]), gaps[0], SourceInterval(coarse["frame_10"], 45.5)}
    assert set(_mechanics_gaps(account(((0, 3), "unknown"), ((3, 6), "inferred"), ((6, 9), "observed")))) == {
        SourceInterval(0, 3), SourceInterval(3, 6), SourceInterval(6, 9), SourceInterval(9, 45.5)}
    assert set(_mechanics_gaps(account(((0, 6), "unknown"), ((3, 9), "inferred")))) == {
        SourceInterval(0, 9), SourceInterval(9, 45.5)}
    assert set(_mechanics_gaps(account(((0, 9), "observed")))) == {SourceInterval(0, 9), SourceInterval(9, 45.5)}
    # Keep the whole overview and refine equal actual spacings by gap priority.
    times, context = _dense_plan(gaps, coarse, 16, budget)
    assert len(times) == 4 and len(set(times)) == 4
    assert all(gaps[0].start_s < stamp < gaps[0].end_s for stamp in times)
    assert set(context) == set(coarse)
    assert {"frame_0", "frame_1", "frame_10", "frame_11"} <= set(context)
    assert len(_dense_plan(gaps[1:2], coarse, 16, budget)[0]) == 4
    # Already-short partitions need no new image before larger actual spacings.
    short, long = SourceInterval(0, 0.5), SourceInterval(0.5, 45.5)
    times = _dense_plan((short, long), coarse, 16, budget)[0]
    assert len(times) == 4 and all(long.start_s < stamp < long.end_s for stamp in times)
    budget.remaining_frames = 10
    times, context = _dense_plan(gaps, coarse, 16, budget)
    assert len(times) == 4 and len(context) == 12
    assert len(times) <= budget.remaining_frames - budget.refinement_reserve
    # The refinement reserve and the request capacity are both hard limits.
    budget.remaining_frames = 4
    assert _dense_plan(gaps, coarse, 16, budget)[0] == ()
    budget.remaining_frames = 16
    times, context = _dense_plan(gaps, coarse, 4, budget)
    assert len(times) == 2 and set(context) == {"frame_0", "frame_11"}

    # A partial leaf with several provisional transitions is sampled as one stage,
    # not starved by assigning one frame to each tiny transition in that stage.
    from leapflow.domain.demonstration import GoalClause, IntentSubtask, TaskIntent
    stage = account(*(((start, start + 3), "inferred") for start in range(0, 45, 3)))
    stage = replace(stage, lessons=(DemonstrationLesson("stage", "Long action", SourceInterval(6, 36),
        tuple(f"t{index}" for index in range(2, 12)), ("Generic action",), ("ref",)),),
        task_intent=(TaskIntent("task", "unassessed", "Show the object", clauses=(GoalClause("goal", "Show the object",
            "partial", EvidenceClaim("Unresolved sequence", "inferred", ("ref",))),),
            subtasks=(IntentSubtask("stage", "", (), "procedure", "Show it", ("stage",), goal_clause_ids=("goal",)),)),))
    gaps = _mechanics_gaps(stage)
    assert gaps[0] == SourceInterval(6, 36)
    assert not any(gap != gaps[0] and gaps[0].contains(gap) for gap in gaps)
    times, context = _dense_plan(gaps, coarse, 16, budget)
    # Coverage uses the actual union of retained overview states and new interiors,
    # not just the number of newly decoded images.
    assert sum(6 < stamp < 36 for stamp in (*times, *(coarse[label] for label in context))) >= 6
    assert sum(6 < stamp < 36 for stamp in times) >= 1
    assert {label for label, stamp in coarse.items() if 6 <= stamp <= 36} <= set(context)
    assert {"frame_0", "frame_11"} <= set(context)
    assert len(times) + len(context) <= 16
    # An overview may attach its whole finishing sequence to the presentation
    # lesson. Preserve the overlapping return stage instead of merging all time.
    overlapping = replace(stage, lessons=(
        replace(stage.lessons[0], interval=SourceInterval(4, 41)),
        DemonstrationLesson("return", "Return", SourceInterval(37, 45), (), (), ("ref",))),
        task_intent=(replace(stage.task_intent[0], subtasks=(
            stage.task_intent[0].subtasks[0],
            IntentSubtask("return", "", (), "observation", "Return", ("return",), goal_clause_ids=("goal",)))),))
    gaps = _mechanics_gaps(overlapping)
    assert {SourceInterval(4, 37), SourceInterval(37, 41), SourceInterval(41, 45)} <= set(gaps)
    assert not any(gap.start_s <= 4 and gap.end_s >= 45 for gap in gaps)
    times, context = _dense_plan(gaps, coarse, 16, budget)
    assert {label for label, stamp in coarse.items() if 37 < stamp < 45} <= set(context)
    assert len(times) + len(context) <= 16
    # Comparable new interiors can surround a distinct overview state. Keep
    # that middle state visible so an excursion is not silently turned into a hold.
    coarse = {f"frame_{index}": index * 4.0 for index in range(12)}
    gaps = (SourceInterval(4, 28), SourceInterval(28, 40), SourceInterval(0, 4), SourceInterval(40, 44))
    times, context = _dense_plan(gaps, coarse, 16, budget)
    assert "frame_5" in context
    visible = sorted((*times, *(coarse[label] for label in context)))
    assert any(16 < stamp < 20 for stamp in visible) and any(20 < stamp <= 24 for stamp in visible)
    assert len(times) + len(context) == 16 and not set(times) & set(coarse.values())
    # A narrower priority stage retains all its coarse states and inspects both
    # its early and late partitions; later-stage density cannot erase an excursion.
    gaps = (SourceInterval(4, 20), SourceInterval(28, 40), SourceInterval(20, 28),
            SourceInterval(0, 4), SourceInterval(40, 44))
    times, context = _dense_plan(gaps, coarse, 16, budget)
    assert {f"frame_{index}" for index in range(1, 6)} <= set(context)
    assert any(8 < stamp < 12 for stamp in times) and any(16 < stamp < 20 for stamp in times)
    assert len(times) + len(context) == 16 and not set(times) & set(coarse.values())
    # A priority stage needing more than half the image slots must retain its
    # central restoration too, while inspecting both adjacent interior changes.
    gaps = (SourceInterval(8, 32), SourceInterval(32, 40), SourceInterval(0, 4),
            SourceInterval(4, 8), SourceInterval(40, 44))
    times, context = _dense_plan(gaps, coarse, 16, budget)
    assert set(context) == set(coarse)  # Early level presentation cannot vanish behind stage priority.
    assert any(16 < stamp < 20 for stamp in times) and any(20 < stamp < 24 for stamp in times)
    assert len(times) + len(context) == 16 and not set(times) & set(coarse.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("novelty", ["new", "reinforces"])
async def test_exact_skill_correction_and_equivalent_reinforcement_use_the_existing_owner(composition, finite_import, tmp_path, novelty):
    """An exact identity permits frozen correction, while equivalent evidence is an audited no-op."""
    from leapflow.learning.active_learning import SkillMerger
    from leapflow.learning.document import SkillDocParser
    from leapflow.learning.task_artifact import validate_pair
    from leapflow.storage.skill_library import SkillLibraryStore

    operation, documents, index, source, port = finite_import
    analyzer, owner, repo, scope, human, requests, mode, settings = composition
    initial = await operation.learn_from_media([str(source)], goal="Observe readiness", workcell="node/cell")
    assert initial["ok"] and initial["results"][0]["status"] == "draft_saved", initial
    name = initial["results"][0]["skill"]["name"]
    before = documents.read_pair(name)
    base = validate_pair(SkillDocParser().parse(before[0]), before[1])
    library = SkillLibraryStore(tmp_path / "relearn.duckdb")
    documents.bind_revisions(library, repo.artifacts)
    repo.revisions = documents.revisions
    again = tmp_path / "again.mp4"
    again.write_bytes(b"a second demonstration of the same goal")
    mode["branch"] = mode["novelty"] = novelty
    try:
        result = await operation.learn_from_media([str(again)], goal="Observe readiness",
            skill_name=base.skill_id, workcell="node/cell")
        preview = result["results"][0]
        assert result["ok"] and preview.get("suggestion"), preview
        item = library.load_suggestion(preview["suggestion"]["id"])
        reviews = [request for request in human.requests if request.action.metadata.get("frozen_change_review")]
        if novelty == "reinforces":
            assert preview["status"] == "reinforcement_noop" and not reviews
            assert item.proposed_changes["contribution_kind"] == "reinforcement"
            assert documents.read_pair(name) == before and not library.load_pending_suggestions()
            assert library.load_executions(base.skill_id) == [] and not documents.revisions.history(base.skill_id)
            assert json.loads((await repo.load(preview["trajectory_id"], scope=scope)).manifest.result_json)["contribution"]
            return
        assert preview["status"] == "correction_accepted" and len(reviews) == 1
        assert item.proposed_changes["contribution_kind"] == "relearned_revision"
        proposed = validate_pair(SkillDocParser().parse(item.proposed_changes["proposed_document"]),
                                 item.proposed_changes["proposed_task"].encode())
        assert proposed.revision == 2 and proposed.skill_id == base.skill_id and proposed.task_goal == base.task_goal
        assert all(node.kind == "procedure" for node in proposed.subtasks)
        assert len(proposed.sources) == 1  # the new demonstration, not the old one merged in
        assert SkillMerger(doc_store=documents).apply(item, library).version == 2
        assert documents.read_pair(name) == (item.proposed_changes["proposed_document"], item.proposed_changes["proposed_task"].encode())
        assert documents.revisions.rollback(name, 1).version == 1 and documents.read_pair(name) == before
    finally:
        library.close()
