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
async def test_advisory_questions_do_not_override_evidence_or_duplicate_gates(admitted_input, barrier):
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
    advisory = barrier in {"ask", "goal"}
    assert report.decision is (LearnabilityDecision.LEARN if advisory else LearnabilityDecision.ASK)
    assert report.details["generation_eligible"] is advisory
    assert report.details["trust"] == "unverified"
    if advisory:
        assert report.details["unknowns"]
    if barrier == "ask":
        assert report.reason == "Show the decisive interval"
    if barrier == "comparison":
        # The gate stays, but it names itself and the action that resolves it instead of
        # ending in an empty clarification the caller cannot answer with more footage.
        assert report.details["result_branch"] == "comparison_unassessed"
        assert report.details["remaining_gate"] == "novelty_attribution"
        assert report.details["next_step"]
        assert not report.details["next_questions"]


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
    assert report.decision is (LearnabilityDecision.LEARN if change == "ambiguous" else LearnabilityDecision.ASK)
    assert report.details["generation_eligible"] is (change == "ambiguous")
    if change == "ambiguous":
        assert report.details["next_questions"] == ["Show the ending"]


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


def test_compared_revisions_require_an_attributed_lesson():
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract

    contract = DemonstrationUnderstandingContract()
    request = novelty_request()
    prior = request.prior_understanding[0]
    unattributed = replace(prior, lessons=(replace(prior.lessons[0], novelty="unassessed",
        existing_skill_refs=()),))
    # A supported lesson that never judged its compared revision would be a duplicate,
    # a correction and a new skill at once, so the bounded repair loop must be told.
    with pytest.raises(ValueError, match="unassessed cannot"):
        contract.validate_result(asdict(request), asdict(unattributed))
    # Identical provenance is decided by the host, never guessed from titles.
    inherited = replace(request, compared_skills=(replace(request.compared_skills[0], same_source=True),)
                        ).with_instruction()
    normalized = contract._normalize_result(inherited, asdict(unattributed))
    assert normalized.lessons[0].novelty == "covered"
    assert normalized.lessons[0].existing_skill_refs == (inherited.compared_skills[0].reference,)
    contract.validate_result(asdict(inherited), asdict(unattributed))


@pytest.mark.parametrize("retained", [False, True])
def test_request_local_citations_expand_before_validation_and_persistence(retained):
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract

    contract = DemonstrationUnderstandingContract()
    request = novelty_request()
    if not retained:
        request = replace(request, prior_understanding=()).with_instruction()
    contract.validate_input(asdict(request))
    assert "exact view.label" in request.instruction
    expected = asdict(replace(understanding(), summary="clip and end remain prose",
        novelty_evidence_refs=REFS))
    contract.validate_result(asdict(request), expected)
    payload = asdict(replace(understanding(), summary="clip and end remain prose",
        novelty_evidence_refs=("clip", "end")))
    payload["transitions"][0]["evidence_refs"] = ["clip", "end"]
    for field in ("before", "after", "intent"):
        for claim in payload["transitions"][0][field]:
            claim["evidence_refs"] = ["clip" if ref == REFS[0] else "end" for ref in claim["evidence_refs"]]
    for field in ("action", "effect"):
        claim = payload["transitions"][0][field]
        claim["evidence_refs"] = ["clip" if ref == REFS[0] else "end" for ref in claim["evidence_refs"]]
    payload["lessons"][0]["evidence_refs"] = ["clip", "end"]
    contract.validate_result(asdict(request), payload)
    assert payload == expected
    assert payload["novelty_evidence_refs"] == list(REFS)
    assert payload["transitions"][0]["transition_id"] == "t1"
    assert payload["summary"] == (understanding().summary if retained else "clip and end remain prose")
    frozen = evidence_json(parse_evidence(DemonstrationUnderstanding, payload))
    contract.validate_result(asdict(request), payload)
    assert evidence_json(parse_evidence(DemonstrationUnderstanding, payload)) == frozen


def test_detail_regions_bind_only_inspected_full_images_and_valid_unit_windows():
    from copy import deepcopy
    from leapflow.domain.demonstration import EvidenceRegion
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract

    contract = DemonstrationUnderstandingContract()
    request = replace(novelty_request(), prior_understanding=()).with_instruction()
    region = EvidenceRegion(("end",), (.2, .3, .4, .5))
    payload = asdict(replace(understanding(), roles=(replace(understanding().roles[0],
        image_regions=(region,)),)))
    contract.validate_result(asdict(request), payload)
    assert payload["roles"][0]["image_regions"][0]["evidence_refs"] == [REFS[1]]
    frozen = parse_evidence(DemonstrationUnderstanding, payload)
    assert parse_evidence(DemonstrationUnderstanding, evidence_json(frozen)) == frozen
    for citation in ("clip", "foreign"):
        invalid = deepcopy(payload)
        invalid["roles"][0]["image_regions"][0]["evidence_refs"] = [citation]
        with pytest.raises(ValueError):
            contract.validate_result(asdict(request), invalid)
    composite = replace(request, views=(request.views[0], replace(request.views[1],
        display_window=region.window))).with_instruction()
    contract.validate_input(asdict(composite))
    with pytest.raises(ValueError, match="full source image"):
        contract.validate_result(asdict(composite), payload)
    for window in ((-.1, .3, .4, .5), (.4, .3, .2, .5), (.2, .3, float("nan"), .5),
                   (True, .3, .4, .5), (.2, .3, .4)):
        with pytest.raises(ValueError):
            parse_evidence(EvidenceRegion, {"evidence_refs": [REFS[1]], "window": window})
    with pytest.raises(ValueError):
        contract.validate_input(asdict(replace(request, views=(replace(request.views[0],
            display_window=region.window), request.views[1])).with_instruction()))


@pytest.mark.parametrize("citation", ["foreign-label", {}, [], None, 1, True])
def test_invalid_request_local_citations_fail_without_mutating_the_result(citation):
    from copy import deepcopy
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract

    request = replace(novelty_request(), prior_understanding=()).with_instruction()
    payload = asdict(understanding())
    payload["transitions"][0]["evidence_refs"] = [citation]
    original = deepcopy(payload)
    with pytest.raises(ValueError):
        DemonstrationUnderstandingContract().validate_result(asdict(request), payload)
    assert payload == original


@pytest.mark.parametrize("kind", ["learning_only", "unspecified"])
def test_empty_learning_goal_preserves_understanding_without_execution_intent(kind):
    from leapflow.domain.demonstration import IntentSubtask, TaskIntent, validate_intent
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract

    request = replace(novelty_request(), goal="", prior_understanding=()).with_instruction()
    intent = TaskIntent(kind, "unassessed", "", subtasks=(
        IntentSubtask("observe", "", (), "procedure", "Observe readiness", ("lesson1",)),))
    expected = replace(understanding(), task_intent=(intent,))
    payload = asdict(expected)
    contract = DemonstrationUnderstandingContract()
    contract.validate_input(asdict(request))
    contract.validate_result(asdict(request), payload)
    retained = parse_evidence(DemonstrationUnderstanding, payload)
    assert retained.task_intent == (intent,)
    assert retained.transitions == expected.transitions and retained.lessons == expected.lessons
    frozen = evidence_json(retained)
    contract.validate_result(asdict(request), payload)
    assert evidence_json(parse_evidence(DemonstrationUnderstanding, payload)) == frozen
    with pytest.raises(ValueError, match="requires a goal"):
        validate_intent(replace(intent, input_kind="task"), "", REFS)
    with pytest.raises(ValueError, match="classification"):
        validate_intent(replace(intent, task_type="Not a classification"), "", REFS)


def test_temporal_reinspection_can_reassess_support_without_losing_the_stage():
    import json
    from leapflow.domain.demonstration import GoalClause, IntentSubtask, TaskIntent
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract, HistoricalMediaView, ReinspectionContext, inspected_coverage

    goal = "Wait for readiness, then continue with the demonstrated repetitions"
    clauses = (GoalClause("ready", "Wait for readiness", "supported", understanding().transitions[0].effect),
               GoalClause("repeat", "then continue with the demonstrated repetitions", "supported",
                          understanding().transitions[0].effect))
    intent = TaskIntent("task", "readiness-sequence", goal, clauses, subtasks=(
        IntentSubtask("ready", "", (), "procedure", "Observe readiness", ("lesson1",), goal_clause_ids=("ready",)),
        IntentSubtask("repeat", "", ("ready",), "observation", "Retain the requested repetition stage",
                      goal_clause_ids=("repeat",))))
    overview = replace(understanding(), task_intent=(intent,))
    context = ReinspectionContext.from_understanding(overview, goal)
    request = replace(novelty_request(), goal=goal, prior_understanding=(), overview=(context,)).with_instruction()
    assert context.supported_goal_clauses == tuple(clause.text for clause in clauses)
    assert set(asdict(context)) == {"source_digest", "source_interval", "revision", "supported_goal_clauses"}
    assert len(evidence_json(context)) < len(evidence_json(overview))
    with pytest.raises(ValueError, match="exact historical source"):
        contract_request = replace(request, overview=(replace(context, source_digest="b" * 64),)).with_instruction()
        DemonstrationUnderstandingContract().validate_input(asdict(contract_request))
    with pytest.raises(ValueError, match="exact nonempty segments"):
        contract_request = replace(request, overview=(replace(context, supported_goal_clauses=("Invented goal",)),)).with_instruction()
        DemonstrationUnderstandingContract().validate_input(asdict(contract_request))
    refined = replace(overview, task_intent=(replace(intent, clauses=(clauses[0], replace(clauses[1],
        support="partial", claim=EvidenceClaim("Repetition order remains unresolved", "unknown")))),))
    payload = asdict(refined)
    contract = DemonstrationUnderstandingContract()
    contract.validate_input(asdict(request))
    contract.validate_result(asdict(request), payload)
    retained = parse_evidence(DemonstrationUnderstanding, payload)
    assert retained.task_intent[0].clauses[1].support == "partial"
    assert retained.task_intent[0].subtasks == intent.subtasks
    assert retained.lessons == overview.lessons
    dropped = replace(refined, task_intent=(replace(intent, clauses=clauses[:1], subtasks=intent.subtasks[:1]),))
    with pytest.raises(ValueError, match="dropped supported goal clauses"):
        contract.validate_result(asdict(request), asdict(dropped))

    # Requested-time digits and input ordering cannot substitute for actual PTS.
    views = tuple(HistoricalMediaView(label, ref, "image", SourceInterval(stamp, stamp), stamp)
                  for label, ref, stamp in (("dense_999", REFS[1], 12.8),
                                           ("frame_20", REFS[0], 12.0),
                                           ("dense_001", "owned-interior", 12.4)))
    coverage, omitted = inspected_coverage(views, INTERVAL)
    image_request = replace(request, goal="", views=views, inspected_intervals=coverage,
                            omitted_intervals=omitted,
                            overview=(ReinspectionContext.from_understanding(overview, ""),)).with_instruction()
    contract.validate_input(asdict(image_request))
    agenda = json.loads(image_request.instruction.split(
        "Adjacent-pair comparison agenda (exact source times, data): ", 1)[1])
    assert agenda == [{"before": "frame_20", "after": "dense_001",
                       "interval": {"start_s": 12.0, "end_s": 12.4}},
                      {"before": "dense_001", "after": "dense_999",
                       "interval": {"start_s": 12.4, "end_s": 12.8}}]
    overview_request = replace(image_request, overview=()).with_instruction()
    assert "Understand candidate tasks" not in image_request.instruction
    assert len(image_request.instruction) < len(overview_request.instruction)
    for guidance in (
        "First inspect the SUBJECT at each view independently",
        "Receiving an instruction does not make the actor the manipulated subject",
        "Actor posture is not subject orientation", "visible face geometry",
        "support/contact and location separately",
        "one image has one state", "FIRST return view_states", "omit those fields",
        "exact cited endpoint PTS, never a nearby image", "omit claim.evidence_refs",
        "transition.evidence_refs", "Use labels, NEVER sha256 hashes", "single {text,basis} claims",
        "an asymmetric marking's directed orientation",
        "unknown, not unchanged", "LEFT is the complete source", "SAME PTS",
        "consult RIGHT for visible detail", "a crop boundary is not an object edge",
        "source coordinates and scale stable", "not two objects or a shared coordinate system",
        "name the visible support surface and the gap or contact at that instant",
        "actor-subject connection or separation in that same full view",
        "Do not carry an assumed placement or release forward",
        "compare EVERY adjacent pair", "change in action.text",
        "Translation alone is not rotation", "A hold requires matching orientation, outline and foreshortening",
        "restorations and repetitions without imposing a pose pattern or rotation axis",
        "Placement needs support contact and release needs agent separation",
        "Preserve unknown contact as unknown", "negative_scope_complete MUST be false",
        "BOTH exact endpoint view.labels ONCE in transition.evidence_refs",
        "Holds/waits are procedures, not observation substitutes",
        "lesson_ids and transition_ids in source order", "temporal order uses acyclic depends_on",
        "task_intent is an ARRAY with one intent and historical subtasks, not execution authority",
        "task_type is lowercase kebab-case or unassessed", 'task_goal="", clauses=[]',
        "summary covers the WHOLE procedure", "attribute every clause to a leaf and preserve unresolved stages",
        "Assess evidence_sufficient for the claimed conditional lesson, not an unseen control program",
        "Keep execution unknowns distinct", "no measurements, permissions or further inference calls",
    ):
        assert guidance in image_request.instruction
    assert "origin at top-left, x increases rightward and y downward" in overview_request.instruction
    assert "Localize the manipulated subject, not its actuator" in overview_request.instruction
    assert "not its travel path or the actor's outline" in overview_request.instruction
    assert "keep the actor's regions empty even during approach and withdrawal" in overview_request.instruction
    assert "Only when the entire demonstration has no manipulated subject" in overview_request.instruction
    assert "those actions remain in transitions" in overview_request.instruction
    assert "in each inspected view where it is discernible" in overview_request.instruction
    assert "one fixed union of these cited regions" in overview_request.instruction
    assert "never an interpolated subject position" in overview_request.instruction
    # Fresh pixels receive no provisional narrative, even when the source carries no caller goal.
    assert image_request.overview[0].supported_goal_clauses == ()
    assert image_request.overview[0].source_digest == overview.source_digest
    assert "Temporal reinspection:" not in replace(image_request, overview=()).with_instruction().instruction


def test_temporal_reinspection_reuses_only_exact_cited_endpoint_states():
    from copy import deepcopy
    from leapflow.learning.media_contract import (
        DemonstrationUnderstandingContract, HistoricalMediaView, ReinspectionContext, inspected_coverage,
    )

    middle = "owned-middle"
    views = tuple(HistoricalMediaView(label, ref, "image", SourceInterval(stamp, stamp), stamp)
                  for label, ref, stamp in (("begin", REFS[0], 12.0), ("unused", "owned-quarter", 12.2),
                                           ("middle", middle, 12.4), ("end", REFS[1], 12.8)))
    coverage, omitted = inspected_coverage(views, INTERVAL)
    request = replace(novelty_request(), views=views, inspected_intervals=coverage, omitted_intervals=omitted,
        prior_understanding=(), overview=(ReinspectionContext.from_understanding(understanding(), ""),)).with_instruction()
    state = EvidenceClaim("The indicator is lit", "observed", (middle,))
    first = replace(understanding().transitions[0], interval=SourceInterval(12.0, 12.4), after=(state,),
        effect=state, action=EvidenceClaim("Wait until the indicator lights", "inferred", (REFS[0], middle)),
        evidence_refs=(REFS[0], middle))
    second = replace(first, transition_id="t2", interval=SourceInterval(12.4, 12.8), before=(),
        after=(understanding().transitions[0].after[0],), ordering_after=("t1",),
        action=EvidenceClaim("Maintain the observed state", "inferred", (middle, REFS[1])),
        evidence_refs=(middle, REFS[1]))
    lesson = replace(understanding().lessons[0], transition_ids=("t1", "t2"), evidence_refs=(*REFS, middle))
    current = replace(understanding(), inspected_intervals=coverage, omitted_intervals=omitted,
        transitions=(first, second), lessons=(lesson,))
    contract = DemonstrationUnderstandingContract()
    contract.validate_input(asdict(request))
    payload = asdict(current)
    original = deepcopy(payload)
    contract.validate_result(asdict(request), payload)
    result = parse_evidence(DemonstrationUnderstanding, payload)
    assert original["transitions"][1]["before"] == ()
    assert result.transitions[1].before == first.after
    assert result.transitions[1].action == second.action and result.transitions[1].after == second.after
    frozen = evidence_json(result)
    contract.validate_result(asdict(request), payload)
    assert evidence_json(parse_evidence(DemonstrationUnderstanding, payload)) == frozen

    # No nearby-time, different-role, mixed-time-citation, or conflicting-state guesses.
    for previous in (
        replace(first, interval=SourceInterval(12.0, 12.2)),
        replace(first, roles=()),
        replace(first, after=(replace(state, evidence_refs=REFS),)),
    ):
        changed = asdict(replace(current, transitions=(previous, second)))
        contract.validate_result(asdict(request), changed)
        assert changed["transitions"][1]["before"] == []
    conflicting = replace(first, transition_id="other", after=(replace(state, text="State remains unclear"),))
    changed = asdict(replace(current, transitions=(first, conflicting, second)))
    contract.validate_result(asdict(request), changed)
    assert changed["transitions"][2]["before"] == []
    explicit = replace(second, before=(replace(state, text="A separately supplied description"),))
    changed = asdict(replace(current, transitions=(first, explicit)))
    contract.validate_result(asdict(request), changed)
    assert parse_evidence(DemonstrationUnderstanding, changed).transitions[1].before == explicit.before
    unknown = replace(first, after=(EvidenceClaim("Orientation is unknown", "unknown"),))
    changed = asdict(replace(current, transitions=(unknown, second)))
    contract.validate_result(asdict(request), changed)
    assert parse_evidence(DemonstrationUnderstanding, changed).transitions[1].before == unknown.after
    retained = asdict(current)
    overview_request = replace(request, overview=()).with_instruction()
    contract.validate_result(asdict(overview_request), retained)
    assert retained["transitions"][1]["before"] == []


def test_image_state_table_expands_exact_endpoints_without_rewriting_actions():
    from copy import deepcopy
    from leapflow.learning.media_contract import (
        DemonstrationUnderstandingContract, HistoricalMediaView, ReinspectionContext, inspected_coverage,
    )

    # The same bytes can occur at distinct times. Labels/PTS, not hashes, own states.
    views = tuple(HistoricalMediaView(label, ref, "image", SourceInterval(stamp, stamp), stamp)
                  for label, ref, stamp in (("begin", REFS[0], 12.0), ("end", REFS[1], 12.8)))
    coverage, omitted = inspected_coverage(views, INTERVAL)
    request = replace(novelty_request(), views=views, inspected_intervals=coverage, omitted_intervals=omitted,
        prior_understanding=(), overview=(ReinspectionContext.from_understanding(understanding(), ""),)).with_instruction()
    contract = DemonstrationUnderstandingContract()
    contract.validate_input(asdict(request))
    payload = asdict(replace(understanding(), inspected_intervals=coverage, omitted_intervals=omitted))
    payload["view_states"] = [{"label": view.label, "claims": [
        {"text": claim.text, "basis": claim.basis, "evidence_refs": [view.label]}]}
        for view, claim in zip(views, (understanding().transitions[0].before[0], understanding().transitions[0].after[0]))]
    del payload["transitions"][0]["before"]
    del payload["transitions"][0]["after"]
    original = deepcopy(payload)
    contract.validate_result(asdict(request), payload)
    result = parse_evidence(DemonstrationUnderstanding, payload)
    assert result.transitions[0].before == understanding().transitions[0].before
    assert result.transitions[0].after == understanding().transitions[0].after
    assert result.transitions[0].action == understanding().transitions[0].action
    assert "view_states" not in payload and "before" not in original["transitions"][0]
    frozen = evidence_json(result)
    contract.validate_result(asdict(request), payload)
    assert evidence_json(parse_evidence(DemonstrationUnderstanding, payload)) == frozen

    # Compact claims inherit only their explicitly bound parent citations.
    for empty in (None, []):
        compact = deepcopy(original)
        compact["transitions"][0]["evidence_refs"] = [view.label for view in views]
        claims = [entry["claims"][0] for entry in compact["view_states"]]
        claims.extend(compact["transitions"][0][field] for field in ("action", "effect"))
        for claim in claims:
            if empty is None:
                claim.pop("evidence_refs")
            else:
                claim["evidence_refs"] = empty
        contract.validate_result(asdict(request), compact)
        expanded = parse_evidence(DemonstrationUnderstanding, compact).transitions[0]
        assert expanded.before == result.transitions[0].before
        assert expanded.after == result.transitions[0].after
        for field in ("action", "effect"):
            actual, prior = getattr(expanded, field), getattr(result.transitions[0], field)
            assert (actual.text, actual.basis) == (prior.text, prior.basis)
            assert actual.evidence_refs == REFS
        frozen_compact = evidence_json(parse_evidence(DemonstrationUnderstanding, compact))
        contract.validate_result(asdict(request), compact)
        assert evidence_json(parse_evidence(DemonstrationUnderstanding, compact)) == frozen_compact

    # An identical digest does not collapse distinct declared image instants.
    same_pixels = replace(request, views=(views[0], replace(views[1], evidence_ref=REFS[0]))).with_instruction()
    shared = deepcopy(original)
    shared["transitions"][0]["evidence_refs"] = ["begin", "end"]
    shared["transitions"][0]["action"]["evidence_refs"] = ["begin", "end"]
    shared["transitions"][0]["effect"]["evidence_refs"] = ["end"]
    shared["lessons"][0]["evidence_refs"] = ["begin", "end"]
    contract.validate_input(asdict(same_pixels))
    contract.validate_result(asdict(same_pixels), shared)
    endpoints = parse_evidence(DemonstrationUnderstanding, shared).transitions[0]
    assert endpoints.before[0].text != endpoints.after[0].text
    assert endpoints.before[0].evidence_refs == endpoints.after[0].evidence_refs == (REFS[0],)

    # Invalid tables fail before mutating the supplied response.
    invalid = deepcopy(original)
    invalid["view_states"][1]["claims"][0]["evidence_refs"] = ["begin"]
    with pytest.raises(ValueError, match="only its own exact image"):
        contract.validate_result(asdict(request), invalid)
    assert "view_states" in invalid and "before" not in invalid["transitions"][0]
    invalid = deepcopy(original)
    invalid["view_states"][1]["label"] = "begin"
    with pytest.raises(ValueError, match="unique inspected image"):
        contract.validate_result(asdict(request), invalid)
    invalid = deepcopy(original)
    invalid["transitions"][0]["interval"]["end_s"] = 12.7
    # An endpoint that cites no inspected image stays a semantic refusal; no state is bound.
    with pytest.raises(ValueError, match="inspected"):
        contract.validate_result(asdict(request), invalid)
    # A transition may restate an endpoint inconsistently. The exact-image state table owns
    # the observation, so the analysis is repaired and disclosed rather than refused.
    restated = deepcopy(original)
    restated["transitions"][0]["after"] = [asdict(EvidenceClaim("Conflicting state", "unknown"))]
    contract.validate_result(asdict(request), restated)
    repaired = parse_evidence(DemonstrationUnderstanding, restated)
    assert repaired.transitions[0].after == result.transitions[0].after
    assert any("restated inconsistently" in item for item in repaired.unknowns)
    # A cited endpoint with no declared state, in the table or in the transition, is left
    # undeclared and disclosed: the action and its citations stay, the analysis is not lost.
    unbound = deepcopy(original)
    unbound["view_states"] = unbound["view_states"][:1]
    contract.validate_result(asdict(request), unbound)
    disclosed = parse_evidence(DemonstrationUnderstanding, unbound).transitions[0]
    assert disclosed.before == result.transitions[0].before and disclosed.after == ()
    assert disclosed.action == result.transitions[0].action
    assert any("declares no state at 12.800 s" in item for item in parse_evidence(DemonstrationUnderstanding, unbound).unknowns)
    # Neither representation at all: still a usable analysis, with the gap named.
    bare = deepcopy(original)
    del bare["view_states"]
    contract.validate_result(asdict(request), bare)
    naked = parse_evidence(DemonstrationUnderstanding, bare)
    assert naked.transitions[0].before == naked.transitions[0].after == ()
    assert any("declares no state at 12.000 s or 12.800 s" in item for item in naked.unknowns)
    invalid = deepcopy(original)
    invalid["transitions"][0]["action"]["evidence_refs"] = ["foreign-image"]
    with pytest.raises(ValueError, match="not inspected"):
        contract.validate_result(asdict(request), invalid)
    invalid = deepcopy(original)
    with pytest.raises(ValueError, match="cannot supply newly inspected"):
        contract.validate_result(asdict(novelty_request()), invalid)


def test_a_decode_refusal_names_the_missing_fields_and_the_item():
    # A repair pass is told which item lacks which fields, never a bare refusal.
    payload = asdict(understanding())
    for field in ("before", "after"):
        del payload["transitions"][0][field]
    with pytest.raises(ValueError, match=r"transitions: \[0\]: Missing required evidence fields: after, before"):
        parse_evidence(DemonstrationUnderstanding, payload)
    payload["transitions"] = [asdict(understanding())["transitions"][0], *payload["transitions"]]
    with pytest.raises(ValueError, match=r"transitions: \[1\]: Missing required evidence fields: after, before"):
        parse_evidence(DemonstrationUnderstanding, payload)


def test_request_local_label_cannot_shadow_another_owned_reference():
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract

    request = novelty_request()
    request = replace(request, views=(replace(request.views[0], label=REFS[1]), request.views[1])).with_instruction()
    with pytest.raises(ValueError, match="alias a different owned evidence reference"):
        DemonstrationUnderstandingContract().validate_input(asdict(request))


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
    payload = asdict(changed)
    contract = DemonstrationUnderstandingContract()
    if field == "missing-lesson":
        with pytest.raises(ValueError, match="Novelty refinement"):
            contract.validate_result(asdict(request), payload)
    else:
        contract.validate_result(asdict(request), payload)
        assert parse_evidence(DemonstrationUnderstanding, payload) == prior
        frozen = evidence_json(parse_evidence(DemonstrationUnderstanding, payload))
        contract.validate_result(asdict(request), payload)
        assert evidence_json(parse_evidence(DemonstrationUnderstanding, payload)) == frozen


def test_retained_goal_clarification_preserves_conditions_stages_and_is_idempotent():
    from leapflow.domain.demonstration import GoalClause, IntentCondition, IntentSubtask, TaskIntent
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract

    request = novelty_request()
    prior = request.prior_understanding[0]
    condition = IntentCondition("ready", "Observe readiness before proceeding", "indicator", "checkpoint")
    node = IntentSubtask("observe", "", (), "procedure", "Observe readiness", ("lesson1",), ("ready",))
    baseline = TaskIntent("unspecified", "observe", "Observe readiness", subtasks=(node,),
                          conditions=(condition,), required_runtime_inputs=("current_indicator",))
    prior = replace(prior, task_intent=(baseline,))
    goal = "Learn readiness and retain the original order"
    request = replace(request, goal=goal, prior_understanding=(prior,), goal_clarification=True).with_instruction()
    proposed = replace(baseline, input_kind="task", task_goal=goal,
        clauses=(GoalClause("goal", goal, "partial", EvidenceClaim("Goal is advisory", "unknown")),),
        subtasks=(replace(node, intent="Unsupported replacement", checkpoint_ids=(), goal_clause_ids=("goal",)),),
        conditions=(), required_runtime_inputs=())
    payload = asdict(replace(prior, task_intent=(proposed,)))
    contract = DemonstrationUnderstandingContract()
    contract.validate_input(asdict(request))
    contract.validate_result(asdict(request), payload)
    result = parse_evidence(DemonstrationUnderstanding, payload)
    clarified = result.task_intent[0]
    assert clarified.conditions == baseline.conditions
    assert clarified.required_runtime_inputs == baseline.required_runtime_inputs
    assert clarified.subtasks[0] == replace(node, goal_clause_ids=("goal",))
    assert result.lessons == prior.lessons and result.transitions == prior.transitions
    frozen = evidence_json(result)
    contract.validate_result(asdict(request), payload)
    assert evidence_json(parse_evidence(DemonstrationUnderstanding, payload)) == frozen
    foreign = asdict(replace(prior, task_intent=(proposed,), lessons=(replace(prior.lessons[0],
        evidence_refs=("foreign-frame",)),)))
    with pytest.raises(ValueError, match="not inspected"):
        contract.validate_result(asdict(request), foreign)
    assert foreign["lessons"][0]["evidence_refs"] == ("foreign-frame",)


def test_novelty_refinement_rejects_changed_source_basis():
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract

    request = replace(novelty_request(), source_digest="b" * 64).with_instruction()
    contract = DemonstrationUnderstandingContract()
    with pytest.raises(ValueError, match="historical source"):
        contract.validate_input(asdict(request))
    request = novelty_request()
    changed = asdict(replace(request.prior_understanding[0], source_digest="b" * 64))
    with pytest.raises(ValueError, match="pinned source"):
        contract.validate_result(asdict(request), changed)
    assert changed["source_digest"] == "b" * 64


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
    prompt = prompts.build_understanding_prompt(goal="Reproduce the demonstrated sequence")
    assert "action and effect is ONE claim object" in prompt
    assert "Without such attribution, boundaries remain unresolved" in prompt
    assert "transition_ids to name each leaf's supported actions" in prompt
    assert "do not offer a simpler sequence or continuous motion as a new fidelity choice" in prompt
    assert "Distinguish the supported visible sequence from possible extra unseen actions" in prompt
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


def test_shared_stage_evidence_is_advisory_but_unknown_lesson_references_are_refused():
    from leapflow.domain.demonstration import IntentSubtask, TaskIntent, validate_understanding

    base = understanding()
    leaf = IntentSubtask("s1", "", (), "procedure", "Approach", ("lesson1",))
    shared = replace(base, task_intent=(TaskIntent("task", "pick", "Pick box", subtasks=(leaf,
        IntentSubtask("s2", "", (), "procedure", "Lift", ("lesson1",)))),))
    validate_understanding(shared, source_digest=SOURCE, source_interval=INTERVAL, evidence_refs=REFS)
    unknown = replace(shared, task_intent=(replace(shared.task_intent[0], subtasks=(
        replace(leaf, lesson_ids=("foreign-lesson",)),)),))
    with pytest.raises(ValueError, match="unknown historical lesson"):
        validate_understanding(unknown, source_digest=SOURCE, source_interval=INTERVAL, evidence_refs=REFS)
    disjoint = replace(base, lessons=(*base.lessons, replace(base.lessons[0], lesson_id="lesson2",
        transition_ids=(), evidence_sufficient=False)),
        task_intent=(replace(shared.task_intent[0], subtasks=(leaf, replace(leaf, subtask_id="s2", lesson_ids=("lesson2",)))),))
    validate_understanding(disjoint, source_digest=SOURCE, source_interval=INTERVAL, evidence_refs=REFS)
