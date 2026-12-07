# Copyright (c) Alibaba, Inc. and its affiliates.
"""Historical semantic evidence contracts; external model I/O is the only stub."""
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from leapflow.domain.demonstration import (
    DemonstrationLesson, DemonstrationRole, DemonstrationTransition,
    DemonstrationUnderstanding, EvidenceClaim, EvidenceLimits, FlowAlignment,
    FlowMatch, SourceInterval, evidence_json, evidence_schema, parse_evidence,
    validate_understanding,
)
from leapflow.domain.events import DEMONSTRATION_IMPORTED, RecordScope
from leapflow.domain.trajectory import Trajectory
from leapflow.learning.learnability import (
    DefaultLearnabilityAssessor, LearnabilityDecision, LearnabilityInput,
)
from leapflow.llm.services.codec import strict_wire_schema, validate_schema_definition
from leapflow.memory import EpisodicMemoryProvider, WorkingMemoryProvider
from leapflow.perception.video.analyzer import VideoAnalyzer
from leapflow.perception.video.prompts import (
    AnalysisPromptStrategy, DashScopeMessageBuilder, DemonstrationAnalysisPrompts,
)
from leapflow.platform.event_bus import EventBus

pytestmark = pytest.mark.component
SOURCE = "a" * 64
REFS = ("owned-frame-before", "owned-frame-after")
INTERVAL = SourceInterval(12.0, 12.8)


def understanding() -> DemonstrationUnderstanding:
    before = EvidenceClaim("The indicator is not lit", "observed", (REFS[0],))
    after = EvidenceClaim("The indicator is lit", "observed", (REFS[1],))
    transition = DemonstrationTransition("t1", INTERVAL, ("indicator",), (before,), (after,),
        EvidenceClaim("Wait for a readiness indication", "inferred", REFS), after,
        uncertainties=(), evidence_refs=REFS)
    lesson = DemonstrationLesson("lesson1", "Use observed readiness before continuing", INTERVAL,
        ("t1",), ("Observe the readiness indicator; continue only after it is lit.",), REFS,
        preconditions=("An observable readiness indication exists",),
        postconditions=("Readiness was observed",), evidence_sufficient=True, novelty="new")
    return DemonstrationUnderstanding(SOURCE, INTERVAL, "analysis-v1", "A readiness condition is demonstrated",
        (INTERVAL,), (), (DemonstrationRole("indicator", "Readiness indicator"),), (transition,),
        (lesson,), "learn", "A short observation condition is reusable", selected_lesson_ids=("lesson1",),
        value=0.8, evidence_confidence=0.7)


class _MetadataGate:
    def should_pass(self, event):
        return event.payload.get("source_digest") == SOURCE


@pytest.fixture
async def admitted_input():
    immediate = EpisodicMemoryProvider()
    working = WorkingMemoryProvider(max_tokens=16000)
    bus = EventBus(immediate, working)
    received = []
    bus.subscribe(received.append)
    receipt = await bus.admit_record(DEMONSTRATION_IMPORTED,
        {"event_class": "record", "source_digest": SOURCE, "modality": "video"},
        scope=RecordScope("profile", "workspace", "session"),
        dedup_key=SOURCE, noise_gate=_MetadataGate())
    assert receipt.admitted and receipt.event_type == DEMONSTRATION_IMPORTED
    assert received == [] and immediate.recent() == []
    yield LearnabilityInput(Trajectory(steps=[]), external_media=True, admission=receipt,
        understanding=understanding(), source_digest=SOURCE, source_interval=INTERVAL, evidence_refs=REFS)
    await bus.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("actor", ["Human without robot", "Robot", "Mixed actors", "Indeterminate actor"])
async def test_zero_steps_short_lesson_actor_independent(admitted_input, actor):
    observed = replace(understanding(), actor_observations=(EvidenceClaim(actor, "observed", REFS),))
    report = await DefaultLearnabilityAssessor().assess(replace(admitted_input, understanding=observed))
    assert report.decision is LearnabilityDecision.LEARN
    assert report.details["result_branch"] == "draft_ready"
    assert report.details["execution_feasibility"] == "unassessed"
    assert report.details["trust"] == "unverified"
    assert admitted_input.trajectory.step_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["procedure", "recovery", "constraint", "observation"])
async def test_supported_lesson_preserves_limits_without_requiring_absent_comparison(admitted_input, kind):
    current = understanding()
    limitation = "Unseen execution mechanics remain unresolved"
    lesson = replace(current.lessons[0], kind=kind,
        procedure=current.lessons[0].procedure if kind in ("procedure", "recovery") else (),
        uncertainties=(limitation,), novelty="unassessed")
    current = replace(current, lessons=(lesson,), unknowns=(limitation,))
    report = await DefaultLearnabilityAssessor().assess(replace(admitted_input, understanding=current))
    assert report.decision is LearnabilityDecision.LEARN
    assert report.details["generation_eligible"] is (kind in ("procedure", "recovery"))
    assert report.details["unknowns"] == [limitation]
    assert report.details["novelty"] == {"lesson1": "unassessed"}
    assert report.details["execution_feasibility"] == "unassessed"
    assert report.details["trust"] == "unverified"
    assert current.lessons[0].uncertainties == (limitation,)


@pytest.mark.asyncio
@pytest.mark.parametrize("barrier", ["insufficient", "ask", "comparison", "target", "goal"])
async def test_documented_limits_never_override_material_learning_gates(admitted_input, barrier):
    current = understanding()
    lesson = replace(current.lessons[0], uncertainties=("Unseen mechanics",), novelty="unassessed")
    inp = admitted_input
    if barrier == "insufficient":
        lesson = replace(lesson, evidence_sufficient=False)
    elif barrier == "ask":
        current = replace(current, decision="ask", reason="Show the decisive interval")
    elif barrier == "comparison":
        inp = replace(inp, compared_skill_refs=("skill:compared:1:digest",))
    elif barrier == "target":
        inp = replace(inp, target_skill_ref="skill:target:1:digest")
    else:
        inp = replace(inp, goal="Observe readiness")
        lesson = replace(lesson, goal_relevance="uncertain")
    report = await DefaultLearnabilityAssessor().assess(replace(inp, understanding=replace(current, lessons=(lesson,))))
    assert report.decision is LearnabilityDecision.ASK
    assert report.details["generation_eligible"] is False
    assert report.details["trust"] == "unverified"
    if barrier == "ask":
        assert report.reason == "Show the decisive interval"


@pytest.mark.asyncio
async def test_live_raw_step_gate_is_unchanged(admitted_input):
    report = await DefaultLearnabilityAssessor().assess(replace(admitted_input, external_media=False))
    assert report.decision is LearnabilityDecision.SKIP
    assert "Too few steps" in report.reason


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["constraint", "observation"])
async def test_nonprocedural_evidence_does_not_force_a_draft(admitted_input, kind):
    current = understanding()
    lesson = replace(current.lessons[0], kind=kind, procedure=())
    report = await DefaultLearnabilityAssessor().assess(replace(admitted_input,
        understanding=replace(current, lessons=(lesson,))))
    assert report.decision is LearnabilityDecision.LEARN
    assert report.details["result_branch"] == "evidence_retained"
    assert report.details["generation_eligible"] is False


@pytest.mark.asyncio
async def test_complete_no_lesson_finishes_without_skill(admitted_input):
    no_lesson = replace(understanding(), lessons=(), transitions=(), roles=(),
        selected_lesson_ids=(), decision="skip", reason="No reusable lesson in the inspected scope",
        negative_scope_complete=True, value=0.0)
    report = await DefaultLearnabilityAssessor().assess(replace(admitted_input, understanding=no_lesson))
    assert report.decision is LearnabilityDecision.SKIP
    assert report.details["result_branch"] == "no_skill"
    assert report.details["generation_eligible"] is False


@pytest.mark.asyncio
async def test_sparse_coverage_cannot_reject_uninspected_ending(admitted_input):
    sparse = replace(understanding(), inspected_intervals=(SourceInterval(12.0, 12.2),),
        omitted_intervals=(SourceInterval(12.2, 12.8),), lessons=(), transitions=(),
        selected_lesson_ids=(), decision="skip", negative_scope_complete=False)
    report = await DefaultLearnabilityAssessor().assess(replace(admitted_input, understanding=sparse))
    assert report.decision is LearnabilityDecision.ASK
    assert report.details["generation_eligible"] is False
    with pytest.raises(ValueError, match="Negative judgment"):
        validate_understanding(replace(sparse, negative_scope_complete=True), source_digest=SOURCE,
            source_interval=INTERVAL, evidence_refs=REFS)
    endpoints = tuple(SourceInterval(time, time) for time in (INTERVAL.start_s, INTERVAL.end_s))
    transition = replace(understanding().transitions[0], uncertainties=("The intervening action is unobserved",))
    bridge = replace(understanding(), inspected_intervals=endpoints, omitted_intervals=(INTERVAL,),
                     transitions=(transition,))
    intervals = tuple(zip(REFS, endpoints))
    validate_understanding(bridge, source_digest=SOURCE, source_interval=INTERVAL,
                           evidence_refs=REFS, evidence_intervals=intervals)
    with pytest.raises(ValueError, match="inspected source coverage"):
        validate_understanding(replace(bridge, transitions=(replace(transition, evidence_refs=()),)),
            source_digest=SOURCE, source_interval=INTERVAL, evidence_refs=REFS, evidence_intervals=intervals)


@pytest.mark.asyncio
async def test_duplicate_reinforcement_and_targeted_evidence(admitted_input):
    current = understanding()
    current = replace(current, lessons=(replace(current.lessons[0], novelty="reinforces",
        existing_skill_refs=("skill-id:revision-4:digest",)),))
    inp = replace(admitted_input, understanding=current, compared_skill_refs=("skill-id:revision-4:digest",))
    report = await DefaultLearnabilityAssessor().assess(inp)
    assert report.decision is LearnabilityDecision.SKIP
    assert report.details["result_branch"] == "no_skill"
    report = await DefaultLearnabilityAssessor().assess(replace(inp, target_skill_ref="skill-id:revision-4:digest"))
    assert report.decision is LearnabilityDecision.LEARN
    assert report.details["result_branch"] == "evidence_for_existing_skill"
    assert report.details["generation_eligible"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["missing", "refused", "foreign", "ambiguous", "contradiction"])
async def test_unassessed_and_ambiguous_are_not_synthetic_learning(admitted_input, change):
    current = understanding()
    inp = admitted_input
    if change == "missing":
        inp = replace(inp, understanding=None)
    elif change == "refused":
        inp = replace(inp, admission=replace(inp.admission, admitted=False, reason="privacy_refused"))
    elif change == "foreign":
        inp = replace(inp, evidence_refs=())
    elif change == "ambiguous":
        inp = replace(inp, understanding=replace(current, decision="ask", next_questions=("Show the ending",)))
    else:
        inp = replace(inp, compared_skill_refs=("prior",), understanding=replace(current,
            lessons=(replace(current.lessons[0], novelty="contradicts", existing_skill_refs=("prior",)),)))
    report = await DefaultLearnabilityAssessor().assess(inp)
    assert report.decision is LearnabilityDecision.ASK
    assert not report.details["generation_eligible"]


def test_bounded_roundtrip_schema_and_ordering():
    current = understanding()
    decoded = parse_evidence(DemonstrationUnderstanding, evidence_json(current))
    assert decoded == current and decoded.content_digest() == current.content_digest()
    assert type(decoded.lessons) is tuple and type(decoded.transitions[0].before) is tuple
    schema = evidence_schema(DemonstrationUnderstanding)
    validate_schema_definition(schema)
    strict_wire_schema(schema)
    claims = schema["properties"]["transitions"]["items"]["properties"]
    for name in ("action", "effect"):
        assert claims[name]["type"] == "object"
        assert claims[name]["required"] == ["text", "basis"]
    for name in ("before", "after", "intent"):
        assert claims[name]["type"] == "array" and claims[name]["items"]["type"] == "object"
    alignment = FlowAlignment("analysis-v1", "structural-v1", "cell", ("cell",),
        (FlowMatch("t1", "adaptation_required", role_correspondences=(("indicator", "declared-role"),),
                   capability_chain=("node:observe", "node:continue"),
                   unresolved_requirements=("Fresh readiness observation",)),), ("t1",))
    assert parse_evidence(FlowAlignment, evidence_json(alignment)) == alignment
    validate_schema_definition(evidence_schema(FlowAlignment))
    strict_wire_schema(evidence_schema(FlowAlignment))
    invalid = replace(current, transitions=(replace(current.transitions[0], ordering_after=("t1",)),))
    with pytest.raises(ValueError, match="ordering"):
        validate_understanding(invalid, source_digest=SOURCE, source_interval=INTERVAL, evidence_refs=REFS)


@pytest.mark.parametrize("bad", ["extra", "nan", "boolean-number", "oversized", "unknown-id", "duplicate-key", "action-array", "effect-array"])
def test_malformed_evidence_rejected(bad):
    value = asdict(understanding())
    if bad == "extra":
        value["execute"] = True
    elif bad == "nan":
        value["value"] = float("nan")
    elif bad == "boolean-number":
        value["source_interval"]["end_s"] = True
    elif bad == "oversized":
        value["summary"] = "x" * 4097
    elif bad == "unknown-id":
        value["selected_lesson_ids"] = ["invented"]
    elif bad.endswith("-array"):
        field = bad.removesuffix("-array")
        value["transitions"][0][field] = [value["transitions"][0][field]]
    else:
        value = '{"summary":"one","summary":"two"}'
    with pytest.raises(ValueError):
        decoded = parse_evidence(DemonstrationUnderstanding, value)
        validate_understanding(decoded, source_digest=SOURCE, source_interval=INTERVAL, evidence_refs=REFS)
    with pytest.raises(ValueError, match="byte budget"):
        parse_evidence(DemonstrationUnderstanding, evidence_json(understanding()), limits=EvidenceLimits(max_bytes=10))


def novelty_request():
    from leapflow.learning.media_contract import ComparedSkillEvidence, HistoricalMediaView, UnderstandingRequest

    prior = understanding()
    return UnderstandingRequest(SOURCE, INTERVAL, prior.revision, "", (
        HistoricalMediaView("clip", REFS[0], "video", INTERVAL, INTERVAL.start_s),
        HistoricalMediaView("end", REFS[1], "image", SourceInterval(INTERVAL.end_s, INTERVAL.end_s), INTERVAL.end_s),
    ), prior.inspected_intervals, prior.omitted_intervals,
        (ComparedSkillEvidence("skill:exact:4:digest", "Same procedure with a different final relation"),),
        prior_understanding=(prior,)).with_instruction()


def test_novelty_refinement_retains_meaning_and_validates_strict_request_schema():
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract

    contract = DemonstrationUnderstandingContract()
    request = novelty_request()
    assert "action and effect is ONE claim object" in request.instruction
    assert "before/after/intent are arrays" in request.instruction
    assert "BOTH endpoint refs in transition.evidence_refs" in request.instruction
    assert "Missing optional goal/comparison is not insufficient evidence" in request.instruction
    assert "sufficiency for the lesson" in request.instruction
    assert "learn with explicit nonempty selected_lesson_ids" in request.instruction
    contract.validate_input(asdict(request))
    input_schema, result_schema = contract.schemas()
    validate_schema_definition(input_schema)
    strict_wire_schema(input_schema)
    validate_schema_definition(result_schema)
    strict_wire_schema(result_schema)
    assert "evidence_refs" in result_schema["properties"]["transitions"]["items"]["required"]
    assert "selected_lesson_ids" in result_schema["required"]
    prior = request.prior_understanding[0]
    refined = replace(prior, lessons=(replace(prior.lessons[0], novelty="new",
        existing_skill_refs=(request.compared_skills[0].reference,)),), reason="The expected outcome differs")
    contract.validate_result(asdict(request), asdict(refined))
    assert prior.lessons[0].existing_skill_refs == ()


@pytest.mark.parametrize("field", ["summary", "value", "evidence_confidence", "procedure", "postconditions", "before", "missing-lesson"])
def test_novelty_refinement_cannot_rewrite_historical_claims(field):
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract

    request = novelty_request()
    prior = request.prior_understanding[0]
    if field in {"summary", "value", "evidence_confidence"}:
        changed = replace(prior, **{field: "Changed task account" if field == "summary" else .4})
    elif field in {"procedure", "postconditions"}:
        changed = replace(prior, lessons=(replace(prior.lessons[0], **{field: ("Unsupported replacement",)}),))
    elif field == "before":
        transition = replace(prior.transitions[0], before=(EvidenceClaim("Different initial state", "observed", (REFS[0],)),))
        changed = replace(prior, transitions=(transition,))
    else:
        changed = replace(prior, lessons=(), selected_lesson_ids=(), decision="unassessed")
    with pytest.raises(ValueError, match="Novelty refinement"):
        DemonstrationUnderstandingContract().validate_result(asdict(request), asdict(changed))


def test_novelty_refinement_rejects_changed_source_basis():
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract

    request = replace(novelty_request(), source_digest="b" * 64).with_instruction()
    with pytest.raises(ValueError, match="historical source"):
        DemonstrationUnderstandingContract().validate_input(asdict(request))


class _ModelBoundary:
    def __init__(self, content):
        self.content = content
        self.calls = []

    async def achat(self, messages, **kwargs):
        self.calls.append(messages)
        return SimpleNamespace(content=self.content)


@pytest.mark.asyncio
async def test_actual_visual_understanding_shared_without_second_grading(admitted_input):
    model = _ModelBoundary(evidence_json(understanding()))
    prompts = DemonstrationAnalysisPrompts(message_builder=DashScopeMessageBuilder(),
        source_digest=SOURCE, source_interval=INTERVAL, revision="analysis-v1",
        evidence_refs=REFS, inspected_intervals=(INTERVAL,))
    assert isinstance(prompts, AnalysisPromptStrategy)
    assert "action and effect is ONE claim object" in prompts.build_understanding_prompt()
    assert "no sharing one whole-timeline lesson among stages" in prompts.build_understanding_prompt()
    messages = prompts.build_l3_messages(b"fixture-jpeg", 12.0, "Inspect readiness", "")
    analyzer = VideoAnalyzer(model, prompt_strategy=prompts)
    result = await analyzer.understand(messages, source_digest=SOURCE, source_interval=INTERVAL,
        revision="analysis-v1", evidence_refs=REFS, inspected_intervals=(INTERVAL,))
    report = await DefaultLearnabilityAssessor(vlm=model, llm=model).assess(
        replace(admitted_input, understanding=result))
    assert report.decision is LearnabilityDecision.LEARN and len(model.calls) == 1
    with pytest.raises(ValueError, match="actual visual"):
        await analyzer.understand([{"role": "user", "content": "Readiness changed"}],
            source_digest=SOURCE, source_interval=INTERVAL, revision="analysis-v1",
            evidence_refs=REFS, inspected_intervals=(INTERVAL,))
    assert len(model.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["not JSON", "{}", "coverage-change"])
async def test_visual_failures_do_not_become_no_skill(content):
    if content == "coverage-change":
        content = evidence_json(replace(understanding(), omitted_intervals=(INTERVAL,)))
    model = _ModelBoundary(content)
    analyzer = VideoAnalyzer(model)
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,fixture"}}]}]
    with pytest.raises(ValueError):
        await analyzer.understand(messages, source_digest=SOURCE, source_interval=INTERVAL,
            revision="analysis-v1", evidence_refs=REFS, inspected_intervals=(INTERVAL,))
    assert len(model.calls) == 1


def test_novelty_may_cite_the_compared_skill_revisions_it_was_judged_against():
    compared = ("skill:abc:1:" + "d" * 64,)
    cited = replace(understanding(), novelty_evidence_refs=(*REFS, *compared))
    validate_understanding(cited, source_digest=SOURCE, source_interval=INTERVAL, evidence_refs=REFS,
                           compared_skill_refs=compared)
    with pytest.raises(ValueError, match="novelty_evidence_refs cites evidence references that were not inspected: " + compared[0]):
        validate_understanding(cited, source_digest=SOURCE, source_interval=INTERVAL, evidence_refs=REFS)


def test_a_transition_cited_by_two_stages_is_refused_naming_the_shared_lesson():
    from leapflow.domain.demonstration import IntentSubtask, TaskIntent, validate_understanding

    base = understanding()
    leaf = IntentSubtask("s1", "", (), "procedure", "Approach", ("lesson1",))
    shared = replace(base, task_intent=(TaskIntent("task", "pick", "Pick box", subtasks=(leaf,
        IntentSubtask("s2", "", (), "procedure", "Lift", ("lesson1",)))),))
    # The repair pass receives this reason: it must name the lesson to split and stay within the feedback budget.
    with pytest.raises(ValueError) as refused:
        validate_understanding(shared, source_digest=SOURCE, source_interval=INTERVAL, evidence_refs=REFS)
    reason = f"ValueError: {refused.value}"
    assert "t1 (lessons lesson1 cited by s1, s2)" in reason
    assert "cites only its own lessons" in reason and len(reason) <= 240
    disjoint = replace(base, lessons=(*base.lessons, replace(base.lessons[0], lesson_id="lesson2",
        transition_ids=(), evidence_sufficient=False)),
        task_intent=(replace(shared.task_intent[0], subtasks=(leaf, replace(leaf, subtask_id="s2", lesson_ids=("lesson2",)))),))
    validate_understanding(disjoint, source_digest=SOURCE, source_interval=INTERVAL, evidence_refs=REFS)
