# Copyright (c) Alibaba, Inc. and its affiliates.
"""Bounded descriptive contracts, exact intent, and deterministic artifact pairs."""
from dataclasses import asdict, replace
import hashlib
import json

import pytest

from leapflow.domain.demonstration import (
    EvidenceClaim, EvidenceLimits, GoalClause, IntentCondition, IntentSubtask, SourceInterval,
    TaskIntent, parse_evidence, project_goal_clauses, validate_intent,
)
from leapflow.domain.task import (
    TASK_SCHEMA, GoalSource, GoalValidation, TaskReference, TaskSource, TaskSpec,
    TaskSubtask, task_dependencies,
)
from leapflow.learning.document import SkillDocument, SkillDocParser, SkillDocRenderer
from leapflow.learning.task_artifact import project_task, validate_pair
from leapflow.learning.media_contract import HistoricalMediaView

pytestmark = pytest.mark.component


def example_task() -> TaskSpec:
    texts = (
        GoalClause("pick", "Pick up the box,", support="supported", claim=EvidenceClaim("Held box", "observed", ("frame",))),
        GoalClause("display", "display it in the air,", support="unassessed", claim=EvidenceClaim("Presentation unobserved", "unknown")),
        GoalClause("return", "and return it to its initial location.", support="unassessed", claim=EvidenceClaim("Initial-location equality unknown", "unknown")),
    )
    goal = " ".join(clause.text for clause in texts)
    # Clause texts/spans are projected onto the goal's own words; nobody counts offsets.
    clauses = project_goal_clauses(texts, goal)
    assert [(clause.source_start, clause.source_end) for clause in clauses] == [(0, 15), (17, 38), (40, 77)]
    assert [clause.text for clause in clauses] == ["Pick up the box", "display it in the air", "and return it to its initial location"]
    return TaskSpec(TASK_SCHEMA, "task-example", "skill-example", 1, "pick-and-place", goal,
        GoalSource("cli", "intent-1", "task", False), GoalValidation("partial", clauses),
        tuple(TaskSubtask(stage, "task-example", () if index == 0 else (("pick", "display")[index - 1],),
            "procedure", clause.text, checkpoint_ids=(stage + "-verified",), goal_clause_ids=(clause.clause_id,))
            for index, (stage, clause) in enumerate(zip(("pick", "display", "return"), clauses))),
        conditions=tuple(IntentCondition(stage + "-verified", stage + " achieved", "", "checkpoint")
            for stage in ("pick", "display", "return")) + (IntentCondition("terminal", "Returned and released", "", "terminal"),),
        sources=(TaskSource("source-1", hashlib.sha256(b"source").hexdigest(), SourceInterval(0, 2), (SourceInterval(1, 1),), ()),),
        references=(TaskReference("frame", "source-1", hashlib.sha256(b"frame").hexdigest(), "image", SourceInterval(1, 1)),))


def test_canonical_pair_preserves_every_clause_and_separates_stage_checks():
    task = example_task()
    assert TaskSpec.parse(task.canonical_bytes()) == task
    doc = project_task(SkillDocument("box-task", "Wrong title-derived goal"), task)
    parsed = SkillDocParser().parse(SkillDocRenderer().render(doc))
    assert validate_pair(parsed, task.canonical_bytes()) == task
    assert parsed.goal == task.task_goal == parsed.description
    assert "display it in the air" in parsed.goal and "initial location" in parsed.goal
    assert len(parsed.instructions) == 3 and len(parsed.checkpoints) == 3
    assert parsed.postconditions == ["Returned and released"]
    assert "sha256" in parsed.metadata["leapflow"]["task_contract"]


@pytest.mark.parametrize("change", [
    lambda task: replace(task, schema_version="unsupported"),
    lambda task: replace(task, subtasks=(*task.subtasks, task.subtasks[0])),
    lambda task: replace(task, subtasks=(replace(task.subtasks[0], depends_on=("return",)), *task.subtasks[1:])),
    lambda task: replace(task, subtasks=(replace(task.subtasks[0], parent_id="return"), *task.subtasks[1:])),
    lambda task: replace(task, references=(replace(task.references[0], interval=SourceInterval(0, 2)),)),
    lambda task: replace(task, goal_validation=replace(task.goal_validation, status="supported")),
    lambda task: replace(task, subtasks=(replace(task.subtasks[0], evidence_refs=("missing",)), *task.subtasks[1:])),
])
def test_malformed_contracts_fail_closed(change):
    with pytest.raises(ValueError):
        change(example_task()).canonical_bytes()


@pytest.mark.parametrize("change", [
    lambda task: replace(task, subtasks=list(task.subtasks)),
    lambda task: replace(task, sources=(replace(task.sources[0], inspected=list(task.sources[0].inspected)),)),
    lambda task: replace(task, goal_validation=replace(task.goal_validation,
        clauses=(replace(task.goal_validation.clauses[0],
                         claim=replace(task.goal_validation.clauses[0].claim, evidence_refs=["frame"])),
                 *task.goal_validation.clauses[1:]))),
])
def test_constructed_contracts_cannot_retain_mutable_nested_collections(change):
    with pytest.raises(ValueError, match="immutable"):
        change(example_task()).canonical_bytes()


def test_aggregate_budget_counts_nested_records_not_only_collections():
    task = example_task()
    # Nested goal clauses/claims count too, not just top-level collections.
    with pytest.raises(ValueError, match="aggregate"):
        task.canonical_bytes(limits=replace(EvidenceLimits(), max_nodes=21))
    assert task.canonical_bytes(limits=replace(EvidenceLimits(), max_nodes=22)) == task.canonical_bytes()


@pytest.mark.parametrize("change", [
    lambda task: replace(task, task_goal="Pick up the box and return it."),
    lambda task: replace(task, goal_validation=replace(task.goal_validation,
        clauses=(task.goal_validation.clauses[1], task.goal_validation.clauses[0], task.goal_validation.clauses[2]))),
    lambda task: replace(task, goal_validation=replace(task.goal_validation,
        clauses=(replace(task.goal_validation.clauses[0], source_end=14), *task.goal_validation.clauses[1:]))),
    lambda task: replace(task, conditions=(replace(task.conditions[0], text=""), *task.conditions[1:])),
    lambda task: replace(task, conditions=(replace(task.conditions[0], text=task.conditions[1].text), *task.conditions[1:])),
])
def test_task_projection_rejects_narrowing_gaps_and_ambiguous_condition_meaning(change):
    with pytest.raises(ValueError):
        change(example_task()).canonical_bytes()


def test_declared_digest_cannot_admit_noncanonical_task_bytes():
    task = example_task()
    doc = project_task(SkillDocument("task", "Task"), task)
    noncanonical = json.dumps(json.loads(task.canonical_bytes()), indent=2).encode()
    doc.metadata["leapflow"]["task_contract"]["sha256"] = hashlib.sha256(noncanonical).hexdigest()
    with pytest.raises(ValueError, match="canonical"):
        validate_pair(doc, noncanonical)


def test_invocation_requires_exact_canonical_frozen_companion_bytes():
    from leapflow.domain.events import RecordScope
    from leapflow.domain.skill_types import SkillInvocation

    task = example_task()
    active = SkillInvocation("inv", "turn", RecordScope("p", "w", "s"), task.skill_id, "box", task.revision,
        "markdown-digest", task_contract_json=task.canonical_bytes().decode(), task_digest=task.content_digest())
    assert SkillInvocation.from_mapping({**active.__dict__, "scope": active.scope.__dict__}) == active
    with pytest.raises(ValueError, match="companion mismatch"):
        replace(active, task_contract_json=json.dumps(json.loads(task.canonical_bytes()), indent=2))


def test_parent_groups_expand_dependencies_without_execution_graph():
    task = example_task()
    group = TaskSubtask("group", task.task_id, (), "group", "Pick and display")
    task = replace(task, subtasks=(group, replace(task.subtasks[0], parent_id="group"),
        replace(task.subtasks[1], parent_id="group"), replace(task.subtasks[2], depends_on=("group",))))
    assert TaskSpec.parse(task.canonical_bytes()) == task
    assert task_dependencies(task, "return") == ("display", "pick")
    invalid = replace(task, subtasks=(replace(group, depends_on=("return",)), *task.subtasks[1:]))
    with pytest.raises(ValueError, match="Cyclic"):
        invalid.canonical_bytes()


def test_missing_or_tampered_companion_never_falls_back_to_markdown():
    task = example_task()
    doc = project_task(SkillDocument("task", "Task"), task)
    for companion in (None, task.canonical_bytes() + b" "):
        with pytest.raises(ValueError, match="companion"):
            validate_pair(doc, companion)
    legacy = SkillDocument("legacy", "Legacy")
    assert validate_pair(legacy, None) is None


def test_primary_clause_projection_rejects_dropped_ordered_input():
    task = example_task()
    original = task.task_goal
    intent = TaskIntent("task", task.task_type, task.task_goal, task.goal_validation.clauses,
        subtasks=tuple(IntentSubtask(node.subtask_id, "", node.depends_on, node.kind, node.intent,
            goal_clause_ids=node.goal_clause_ids) for node in task.subtasks))
    validate_intent(intent, original, ("frame",))
    narrowed = replace(intent, clauses=intent.clauses[:1], task_goal=intent.clauses[0].text)
    with pytest.raises(ValueError, match="complete goal"):
        validate_intent(narrowed, original, ("frame",))
    # A clause that does not quote the goal in order is named, never silently re-offset.
    with pytest.raises(ValueError, match="'display' does not quote the goal"):
        validate_intent(replace(intent, clauses=(intent.clauses[0], replace(intent.clauses[1], text="show it"),
            intent.clauses[2])), original, ("frame",))
    learning = replace(intent, input_kind="learning_only", clauses=(), subtasks=())
    validate_intent(learning, "Learn only. Do not execute actions.", ())
    with pytest.raises(ValueError, match="explicit subtask"):
        validate_intent(replace(intent, subtasks=intent.subtasks[:1]), original, ("frame",))


def test_checkpoint_condition_no_stage_verifies_is_named_for_repair():
    task = example_task()
    intent = TaskIntent("task", task.task_type, task.task_goal, task.goal_validation.clauses,
        subtasks=tuple(replace(IntentSubtask(node.subtask_id, "", node.depends_on, node.kind, node.intent,
            goal_clause_ids=node.goal_clause_ids), checkpoint_ids=node.checkpoint_ids) for node in task.subtasks),
        conditions=task.conditions)
    validate_intent(intent, task.task_goal, ("frame",))
    # The run-24 shape: every leaf left checkpoint_ids empty, so no milestone could ever be checked.
    unmapped = replace(intent, subtasks=tuple(replace(node, checkpoint_ids=()) for node in intent.subtasks))
    with pytest.raises(ValueError, match="display-verified"):
        validate_intent(unmapped, task.task_goal, ("frame",))


def test_clause_projection_keeps_the_goals_own_words_from_a_loose_quote():
    task = example_task()
    # A model's quote may differ in case and punctuation; the goal's words are what persist.
    quoted = tuple(replace(clause, text=clause.text.upper().replace(",", "")) for clause in task.goal_validation.clauses)
    assert project_goal_clauses(quoted, task.task_goal) == task.goal_validation.clauses
    with pytest.raises(ValueError, match="does not quote the goal"):
        project_goal_clauses((replace(quoted[0], text="Pick the box up"), *quoted[1:]), task.task_goal)
    # Connector words between clauses (", and") are not goal text a clause must quote ...
    connected = (quoted[0], quoted[1], replace(quoted[2], text="return it to its initial location"))
    assert [clause.text for clause in project_goal_clauses(connected, task.task_goal)[2:]] == ["return it to its initial location"]
    # ... but a clause dropped from the middle leaves goal text no clause attributes.
    with pytest.raises(ValueError, match="not a verbatim segment"):
        project_goal_clauses((quoted[0], quoted[2]), task.task_goal)


def test_unattributed_goal_lead_in_is_kept_as_framing():
    task = example_task()
    goal = "Learn the demonstrated task: " + task.task_goal
    # A model that attributes only the task steps is not asked to also quote the learning instruction.
    clauses = project_goal_clauses(task.goal_validation.clauses, goal)
    assert [(clause.clause_id, clause.kind, clause.text) for clause in clauses[:1]] == [
        ("lead-in", "framing", "Learn the demonstrated task")]
    assert [clause.text for clause in clauses[1:]] == [clause.text for clause in task.goal_validation.clauses]
    assert all(goal[clause.source_start:clause.source_end] == clause.text for clause in clauses)
    intent = TaskIntent("task", task.task_type, goal, clauses,
        subtasks=tuple(IntentSubtask(node.subtask_id, "", node.depends_on, node.kind, node.intent,
            goal_clause_ids=node.goal_clause_ids) for node in task.subtasks))
    validate_intent(intent, goal, ("frame",))
    framed = replace(task, task_goal=goal, goal_validation=replace(task.goal_validation, clauses=clauses))
    assert TaskSpec.parse(framed.canonical_bytes()) == framed


def test_literal_spelling_variants_name_the_declared_value():
    clause = {"clause_id": "c", "text": "t", "support": "Supported", "kind": "FRAMING",
              "claim": {"text": "x", "basis": "unknown"}}
    assert parse_evidence(GoalClause, clause).support == "supported"
    assert parse_evidence(GoalClause, clause).kind == "framing"
    with pytest.raises(ValueError, match="got 'unsupported'"):
        parse_evidence(GoalClause, {**clause, "support": "unsupported"})


def test_learning_only_task_keeps_its_steps_without_dangling_clause_references():
    from types import SimpleNamespace
    from leapflow.domain.demonstration import DemonstrationLesson, DemonstrationUnderstanding, evidence_json
    from leapflow.learning.task_artifact import task_from_media

    interval = SourceInterval(0, 4)
    lesson = DemonstrationLesson("L1", "Grasp, lift and return the box", SourceInterval(1, 1), (), ("Close the gripper",), ("frame",))
    # A learning goal ("Learn the demonstrated task: ...") decomposes into steps that still
    # name the model's clause ids, although a learning intent carries no goal clauses.
    intent = TaskIntent("learning_only", "unassessed", "Learn the demonstrated task: return the box",
        subtasks=(IntentSubtask("s1", "", (), "procedure", "Grasp the box", ("L1",), goal_clause_ids=("c1",)),))
    understanding = DemonstrationUnderstanding("a" * 64, interval, "r1", "A box is returned", (interval,), (), (), (), (lesson,),
        "learn", "Clear", ("L1",), task_candidates=(EvidenceClaim("Return the box", "observed", ("frame",)),), task_intent=(intent,))
    frame = HistoricalMediaView("frame_0", "frame", "image", SourceInterval(1, 1), 1)
    retained = SimpleNamespace(artifact=SimpleNamespace(artifact_id="frame", digest="b" * 64), transformations=(),
                               source_interval=frame.interval, kind="image")
    record = SimpleNamespace(trajectory_id="media-1", manifest=SimpleNamespace(
        understanding_json=evidence_json(understanding), model_provenance_json=json.dumps({"inspected_views": [asdict(frame)]}),
        goal="", artifacts=(retained,), limitations=(), source_digest="a" * 64))
    request = SimpleNamespace(views=(frame,), topology=SimpleNamespace(capabilities=()))
    task = task_from_media(record, request, SimpleNamespace(matches=(), remaining_questions=()),
                           lesson_ids=("L1",), portable=lambda text: text, skill_id="skill" * 8)
    assert task.goal_source.input_kind == "learning_only" and task.task_goal == "Return the box"
    assert [node.goal_clause_ids for node in task.subtasks] == [()]
    assert any(item.requirement_id == "confirm-intent" for item in task.requirements)
    assert TaskSpec.parse(task.canonical_bytes()) == task


def test_framing_clause_is_attributed_without_an_artificial_subtask():
    task = example_task()
    goal = "Learn the demonstrated task: " + task.task_goal
    framing = GoalClause("framing", "Learn the demonstrated task:", kind="framing", support="unassessed",
        claim=EvidenceClaim("Learning instruction, not a physical step", "unknown"))
    clauses = project_goal_clauses((framing, *task.goal_validation.clauses), goal)
    intent = TaskIntent("task", task.task_type, " ".join(clause.text for clause in clauses), clauses,
        subtasks=tuple(IntentSubtask(node.subtask_id, "", node.depends_on, node.kind, node.intent,
            goal_clause_ids=node.goal_clause_ids) for node in task.subtasks))
    validate_intent(intent, goal, ("frame",))
    # The same text claimed as a task clause is an intended step and needs its subtask.
    with pytest.raises(ValueError, match="explicit subtask"):
        validate_intent(replace(intent, clauses=(replace(framing, kind="task"), *clauses[1:])), goal, ("frame",))
    framed = replace(task, task_goal=goal,
        goal_validation=replace(task.goal_validation, clauses=clauses))
    assert TaskSpec.parse(framed.canonical_bytes()) == framed


@pytest.mark.parametrize("invalid", ["observed_bridge", "missing_endpoint", "overlap"])
def test_task_history_retains_sparse_coverage_without_observed_unseen_actions(invalid):
    from leapflow.domain.demonstration import DemonstrationTransition
    from leapflow.domain.task import ReferenceTrajectory, ReferenceTransition

    task = example_task()
    refs = (replace(task.references[0], interval=SourceInterval(0, 0)),
            replace(task.references[0], ref_id="last", interval=SourceInterval(2, 2)))
    transition = DemonstrationTransition("change", SourceInterval(0, 2), (),
        (EvidenceClaim("On support", "observed", ("frame",)),),
        (EvidenceClaim("Held", "observed", ("last",)),),
        EvidenceClaim("Acquisition mechanics unseen", "inferred", ("frame", "last")),
        EvidenceClaim("Relation changed", "inferred", ("frame", "last")),
        uncertainties=("Intervening observation is missing",), evidence_refs=("frame", "last"))
    task = replace(task, references=refs,
        sources=(replace(task.sources[0], inspected=(SourceInterval(0, 0), SourceInterval(2, 2)),
                         omitted=(SourceInterval(0, 2),)),),
        reference_trajectory=ReferenceTrajectory(transitions=(ReferenceTransition("source-1", transition),)))
    assert TaskSpec.parse(task.canonical_bytes()) == task
    if invalid == "observed_bridge":
        changed = replace(transition, action=replace(transition.action, basis="observed"))
        task = replace(task, reference_trajectory=ReferenceTrajectory(transitions=(ReferenceTransition("source-1", changed),)))
    elif invalid == "missing_endpoint":
        task = replace(task, references=(refs[0], replace(refs[1], interval=SourceInterval(0, 0))))
    else:
        task = replace(task, sources=(replace(task.sources[0], inspected=(SourceInterval(0, 2),)),))
    with pytest.raises(ValueError, match="coverage|endpoints"):
        task.canonical_bytes()


def test_composition_retains_each_source_clause_support_without_inventing_joint_order():
    from leapflow.learning.task_artifact import compose_tasks

    first = example_task()
    second = replace(first, sources=(replace(first.sources[0], alias="source-2"),),
        references=(replace(first.references[0], ref_id="frame-2", source_alias="source-2"),),
        goal_validation=replace(first.goal_validation, status="unassessed", clauses=tuple(
            replace(clause, support="unassessed", claim=EvidenceClaim("Not established by source two", "unknown"))
            for clause in first.goal_validation.clauses)))
    combined = compose_tasks((first, second), skill_id="joint-skill")
    assert combined.task_goal == first.task_goal and combined.goal_validation.status == "partial"
    pick = combined.goal_validation.clauses[0]
    assert pick.support == "partial" and pick.claim.evidence_refs == ("frame",)
    assert "source-1:" in pick.claim.text and "source-2:" in pick.claim.text
    assert any(item.requirement_id == "composition-review" and item.blocking_scope == combined.task_id
               for item in combined.requirements)
    assert [source.alias for source in combined.sources] == ["source-1", "source-2"]
    assert combined.subtasks[1].depends_on == ("source-1-pick",)
    assert combined.subtasks[4].depends_on == ("source-2-pick",)
    assert all(node.goal_clause_ids for node in combined.subtasks)
    narrowed = replace(second, task_goal="Pick up the box", goal_validation=replace(second.goal_validation,
        clauses=(replace(second.goal_validation.clauses[0], text="Pick up the box"),)))
    with pytest.raises(ValueError):
        compose_tasks((first, narrowed), skill_id="joint-skill")


def _media_task(lessons_by_stage):
    """A learning-only task whose stages cite the given lessons, over one demonstrated timeline."""
    from types import SimpleNamespace
    from leapflow.domain.demonstration import DemonstrationLesson, DemonstrationTransition, DemonstrationUnderstanding, evidence_json
    from leapflow.learning.task_artifact import task_from_media

    whole = SourceInterval(0, 40)
    claim = EvidenceClaim("Box moves", "observed", ("frame",))
    transitions = tuple(DemonstrationTransition(name, span, (), (claim,), (claim,), claim, claim)
                        for name, span in (("t1", SourceInterval(8.3, 12.4)), ("t2", SourceInterval(12.4, 20.7)),
                                           ("t3", SourceInterval(20.7, 33.1))))
    lessons = {name: DemonstrationLesson(name, description, whole, refs, ("Close the gripper",), ("frame",))
               for name, description, refs in (("L1", "Grasp and raise the box", ("t1", "t2")),
                                               ("L2", "Hold the box in the air", ("t3",)))}
    intent = TaskIntent("learning_only", "unassessed", "Learn the demonstrated task: show the box",
        subtasks=tuple(IntentSubtask(f"s{index}", "", (), "procedure", f"Stage {index}", (lesson,))
                       for index, lesson in enumerate(lessons_by_stage, 1)))
    understanding = DemonstrationUnderstanding("a" * 64, whole, "r1", "A box is shown", (whole,), (), (), transitions,
        tuple(lessons[name] for name in dict.fromkeys(lessons_by_stage)), "learn", "Clear", tuple(lessons),
        task_candidates=(EvidenceClaim("Show the box", "observed", ("frame",)),), task_intent=(intent,))
    frame = HistoricalMediaView("frame_0", "frame", "image", SourceInterval(1, 1), 1)
    retained = SimpleNamespace(artifact=SimpleNamespace(artifact_id="frame", digest="b" * 64), transformations=(),
                               source_interval=frame.interval, kind="image")
    record = SimpleNamespace(trajectory_id="media-1", manifest=SimpleNamespace(
        understanding_json=evidence_json(understanding), model_provenance_json=json.dumps({"inspected_views": [asdict(frame)]}),
        goal="", artifacts=(retained,), limitations=(), source_digest="a" * 64))
    request = SimpleNamespace(views=(frame,), topology=SimpleNamespace(capabilities=()))
    return task_from_media(record, request, SimpleNamespace(matches=(), remaining_questions=()),
                           lesson_ids=tuple(lessons), portable=lambda text: text, skill_id="skill" * 8)


def test_each_stage_renders_its_demonstrated_window_and_the_timing_guidance():
    task = _media_task(("L1", "L2"))
    doc = project_task(SkillDocument("box-task", "Wrong title-derived goal"), task)
    assert doc.instructions[0].startswith("[s1] Stage 1") and "Demonstrated: 8.3 s–20.7 s (12.4 s)" in doc.instructions[0]
    assert doc.instructions[1].startswith("[s2] Stage 2") and "Demonstrated: 20.7 s–33.1 s (12.4 s)" in doc.instructions[1]
    assert all("keep this stage's duration, any hold or presentation included" in item for item in doc.instructions)
    assert len(doc.capability_guidance) == 1
    assert validate_pair(SkillDocParser().parse(SkillDocRenderer().render(doc)), task.canonical_bytes()) == task
    # A stage built without a source timeline renders no window rather than an invented one.
    assert "Demonstrated:" not in "\n".join(project_task(SkillDocument("box-task", "goal"), example_task()).instructions)


def test_one_lesson_reused_by_stages_is_disclosed_as_a_gap_not_three_complete_procedures():
    task = _media_task(("L1", "L1"))
    gap = next(item for item in task.requirements if item.requirement_id == "gap-shared-stages")
    assert gap.category == "historical_gap" and gap.blocking_scope == "none"
    assert "s1, s2 share one demonstrated lesson" in gap.text
    assert "gap-shared-stages" not in {item.requirement_id for item in _media_task(("L1", "L2")).requirements}


def test_a_markdown_that_lags_its_companion_is_rerendered_from_the_reviewed_contract(tmp_path):
    from leapflow.learning.document import SkillDocRenderer
    from leapflow.storage.skill_docs import SkillDocStore

    documents = SkillDocStore(tmp_path / "tasks")
    task = example_task()
    doc = project_task(SkillDocument("box-task", "Box task"), task)
    documents.save(doc, task_content=task.canonical_bytes(), overwrite=False)
    exact = documents.read_pair(doc.name)
    # An older renderer, or an edit no review accepted: the digest-verified companion decides what loads.
    folder = documents.skills_dir / doc.name
    (folder / "SKILL.md").write_text(SkillDocRenderer().render(replace(doc, instructions=["Do anything"])))
    assert documents.read_pair(doc.name) == exact and documents.read_content(doc.name) == exact[0]
    # A companion that no longer matches its declared digest is still refused.
    (folder / "task.json").write_bytes(task.canonical_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        documents.read_pair(doc.name)
