# Copyright (c) Alibaba, Inc. and its affiliates.
"""Accepted prose revisions, exact immutable archives, and restart reconciliation."""
import hashlib
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

from leapflow.cli.commands.registry import resolve_command
from leapflow.cli.commands.skills import document_detail, revision_payload, skill_inventory
from leapflow.cli.commands.slash_handlers import _execute_skill
from leapflow.domain.events import RecordScope
from leapflow.domain.skill_types import DistillationCandidate, PostconditionEvidence, SkillInvocation, SkillOutcomeEvidence
from leapflow.evolution.artifact_store import ContentAddressedArtifactStore
from leapflow.learning.active_learning import SkillMerger
from leapflow.learning.document import SkillDocument, canonical_metadata
from leapflow.skills.discovery import configure, skill_view, skills_list
from leapflow.skills.index import SkillIndex
from leapflow.skills.injector import SkillInjector
from leapflow.storage.skill_docs import SkillDocStore
from leapflow.storage.skill_library import SkillLibraryStore, SkillUpdateSuggestion, serialize_candidate

pytestmark = pytest.mark.component


@pytest.mark.parametrize("crash", ["companion", "markdown", "projection"])
def test_task_pair_crash_recovery_and_exact_rollback(tmp_path, monkeypatch, crash):
    from tests.test_task_contract import example_task
    from leapflow.learning.task_artifact import project_task
    from leapflow.learning.document import SkillDocRenderer

    documents = SkillDocStore(tmp_path / "tasks")
    library = SkillLibraryStore(tmp_path / "task-library.duckdb")
    artifacts = ContentAddressedArtifactStore(tmp_path / "task-artifacts")
    documents.bind_revisions(library, artifacts)
    task = example_task()
    doc = project_task(SkillDocument("box-task", "Box task"), task)
    documents.save(doc, task_content=task.canonical_bytes(), overwrite=False)
    original = documents.read_pair(doc.name)
    updated = replace(task, revision=2)
    proposed = project_task(doc, updated)
    item = SkillUpdateSuggestion("paired-update", task.skill_id, doc.name, "feedback_improvement",
        proposed_changes={"base_document_digest": hashlib.sha256(original[0].encode()).hexdigest(),
                          "proposed_task": updated.canonical_bytes().decode()})
    library.save_suggestion(item)
    publish = documents._publish_content
    def fail(name, content, **kwargs):
        if kwargs.get("filename", "SKILL.md") == ("task.json" if crash == "companion" else "SKILL.md"):
            raise OSError("Interrupted canonical publication")
        return publish(name, content, **kwargs)
    try:
        with monkeypatch.context() as patch:
            if crash == "projection":
                patch.setattr(library, "save_skill", lambda *args: (_ for _ in ()).throw(OSError("Projection failed")))
            else:
                patch.setattr(documents, "_publish_content", fail)
            with pytest.raises(OSError):
                documents.revisions.accept(item, proposed)
        if crash == "markdown":
            with pytest.raises(ValueError, match="companion"):
                documents.read_pair(doc.name)
        assert documents.revisions.reconcile() == []
        after = documents.read_pair(doc.name)
        assert after == (SkillDocRenderer().render(proposed), updated.canonical_bytes())
        frozen = SkillInjector(documents.skills_dir).resolve(doc.name)
        assert frozen.task_content.encode() == updated.canonical_bytes()
        documents.revisions.rollback(doc.name, 1)
        assert documents.read_pair(doc.name) == original
        assert frozen.task_content.encode() == updated.canonical_bytes()  # retained invocation is immutable
        receipt = library.load_suggestion(item.suggestion_id).proposed_changes["document_revision"]
        assert artifacts.get_bytes(receipt["before_task_digest"]) == task.canonical_bytes()
        assert artifacts.get_bytes(receipt["after_task_digest"]) == updated.canonical_bytes()
        history = documents.revisions.history(task.skill_id)[0]
        assert history["before_task_digest"] == task.content_digest()
        assert history["after_task_digest"] == updated.content_digest()
        assert "owner" not in history and "proposed_task" not in history
        foreign = SkillDocStore(tmp_path / "foreign-tasks")
        foreign.bind_revisions(library, artifacts)
        assert foreign.revisions.history(task.skill_id) == []
    finally:
        library.close()


@pytest.mark.parametrize("historical", [True, False])
def test_unversioned_pair_survives_renderer_upgrade_recovery_and_rollback(tmp_path, monkeypatch, historical):
    from tests.test_task_contract import _media_task
    from leapflow.learning.task_artifact import project_task
    from leapflow.learning.document import SkillDocRenderer

    documents = SkillDocStore(tmp_path / "tasks")
    library = SkillLibraryStore(tmp_path / "library.duckdb")
    artifacts = ContentAddressedArtifactStore(tmp_path / "artifacts")
    documents.bind_revisions(library, artifacts)
    task = _media_task(("L1", "L2"))
    doc = project_task(SkillDocument("box-task", "Box task"), task)
    doc.metadata["leapflow"].pop("task_projection_revision")
    if historical:
        # Original renderer's complete fields, independently constructed.
        doc.capability_guidance = ["Resolve current capabilities and scene bindings before execution; historical learning grants no motion permission."]
        doc.unresolved_requirements = [item.text for item in task.requirements if item.category != "constraint"]
        windows = {item.transition.transition_id: item.transition.interval for item in task.reference_trajectory.transitions}
        doc.instructions = []
        for node in task.subtasks:
            spans = [windows[ref] for ref in node.transition_ids]
            start, end = min(item.start_s for item in spans), max(item.end_s for item in spans)
            doc.instructions.append(f"[{node.subtask_id}] {node.intent}\nParent: {node.parent_id}; after: {', '.join(node.depends_on) or 'none'}; kind: {node.kind}."
                + f"\nDemonstrated: {start:.1f} s–{end:.1f} s ({end - start:.1f} s) in the demonstration; keep this stage's duration, any hold or presentation included."
                + "\n" + "\n".join(node.procedure))
    before = SkillDocRenderer().render(doc)
    try:
        documents.save(doc, task_content=task.canonical_bytes(), overwrite=False)
        assert documents.read_pair(doc.name) == (before, task.canonical_bytes())
        updated = replace(task, revision=2)
        proposed = project_task(doc, updated)
        item = SkillUpdateSuggestion("upgrade", task.skill_id, doc.name, "feedback_improvement",
            proposed_changes={"base_document_digest": hashlib.sha256(before.encode()).hexdigest(),
                              "proposed_task": updated.canonical_bytes().decode()})
        library.save_suggestion(item)
        with monkeypatch.context() as patch:
            patch.setattr(library, "save_skill", lambda *args: (_ for _ in ()).throw(OSError("Interrupted projection")))
            with pytest.raises(OSError):
                documents.revisions.accept(item, proposed)
        restarted = SkillDocStore(documents.skills_dir)
        restarted.bind_revisions(library, artifacts)
        assert restarted.revisions.reconcile() == []
        after = restarted.read_pair(doc.name)
        receipt = library.load_suggestion(item.suggestion_id).proposed_changes["document_revision"]
        assert hashlib.sha256(after[0].encode()).hexdigest() == receipt["after_digest"]
        assert artifacts.get_bytes(receipt["before_digest"]).decode() == before
        restarted.revisions.rollback(doc.name, 1)
        assert restarted.read_pair(doc.name) == (before, task.canonical_bytes())
        assert restarted.revisions.resume(item.suggestion_id).version == 1
        assert restarted.read_pair(doc.name) == (before, task.canonical_bytes())
    finally:
        library.close()


@pytest.mark.parametrize("crash", ["auxiliary", "companion", "markdown"])
def test_create_only_bundle_publication_recovers_exact_pair(tmp_path, monkeypatch, crash):
    from tests.test_task_contract import example_task
    from leapflow.learning.task_artifact import project_task
    from leapflow.storage.bundle_writer import BundleFiles

    documents = SkillDocStore(tmp_path / "tasks")
    task = example_task()
    doc = project_task(SkillDocument("box-task", "Box task"), task)
    bundle = BundleFiles(anchors={"object": "box"}, meta={"version": 1},
        recovery_scripts={"recover_check.sh": "Observe before recovery"},
        changelog_entries=["Retain exact task semantics"], trajectory_summaries={"source": "Historical evidence"})
    publish_bundle = documents._bundle_writer._publish
    publish = documents._publish_content

    def interrupt_bundle(folder, relative, content, **kwargs):
        if relative.name == "meta.yaml":
            raise OSError("Interrupted auxiliary publication")
        return publish_bundle(folder, relative, content, **kwargs)

    def interrupt_pair(name, content, **kwargs):
        if kwargs.get("filename", "SKILL.md") == ("task.json" if crash == "companion" else "SKILL.md"):
            raise OSError("Interrupted canonical publication")
        return publish(name, content, **kwargs)

    with monkeypatch.context() as patch:
        if crash == "auxiliary":
            patch.setattr(documents._bundle_writer, "_publish", interrupt_bundle)
        else:
            patch.setattr(documents, "_publish_content", interrupt_pair)
        with pytest.raises(OSError, match="Interrupted"):
            documents.save(doc, bundle=bundle, overwrite=False, task_content=task.canonical_bytes())
    assert not documents.exists(doc.name)
    folder = documents.save(doc, bundle=bundle, overwrite=False, task_content=task.canonical_bytes())
    original = documents.read_pair(doc.name)
    auxiliary = {path.relative_to(folder): path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    documents.save(doc, bundle=bundle, overwrite=False, task_content=task.canonical_bytes())
    assert documents.read_pair(doc.name) == original
    assert auxiliary == {path.relative_to(folder): path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    assert not list(folder.rglob("*.tmp"))
    assert (folder / "scripts/recover_check.sh").stat().st_mode & 0o777 == 0o755
    with pytest.raises(FileExistsError, match="bundle differs"):
        documents.save(doc, bundle=replace(bundle, meta={"version": 2}), overwrite=False,
            task_content=task.canonical_bytes())
    assert documents.read_pair(doc.name) == original


@pytest.mark.parametrize("name", ["../SKILL.md", "task.json/other", ".", "..", "", "a\\\\b"])
def test_bundle_names_fail_before_any_publication(tmp_path, name):
    from leapflow.storage.bundle_writer import BundleFiles, BundleWriter

    folder = tmp_path / "not-created"
    with pytest.raises(ValueError, match="single path"):
        BundleWriter().write_bundle(folder, BundleFiles(meta={"version": 1}, recovery_scripts={name: "text"}),
            create_only=True)
    assert not folder.exists()


def test_refused_first_publication_leaves_no_empty_skill_folder(tmp_path):
    documents = SkillDocStore(tmp_path / "skills")

    with pytest.raises(ValueError, match="refused pair"), documents.revision_lock("box-task"):
        raise ValueError("refused pair")

    assert not (tmp_path / "skills" / "box-task").exists()
    # A skill that already existed keeps its folder through a refused later publication.
    (tmp_path / "skills" / "box-task").mkdir()
    with pytest.raises(ValueError, match="refused pair"), documents.revision_lock("box-task"):
        raise ValueError("refused pair")
    assert (tmp_path / "skills" / "box-task").is_dir()


@pytest.mark.parametrize("symlink", ["root", "directory", "file", "changelog"])
def test_bundle_does_not_follow_symlinks(tmp_path, symlink):
    from leapflow.storage.bundle_writer import BundleFiles, BundleWriter

    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "target"
    target.write_text("Private original")
    folder = tmp_path / "bundle"
    if symlink == "root":
        folder.symlink_to(outside, target_is_directory=True)
    else:
        folder.mkdir()
        if symlink == "directory":
            (folder / "scripts").symlink_to(outside, target_is_directory=True)
        elif symlink == "file":
            (folder / "scripts").mkdir()
            (folder / "scripts/check.sh").symlink_to(target)
        else:
            (folder / "CHANGELOG.md").symlink_to(target)
    bundle = BundleFiles(changelog_entries=["Change"]) if symlink == "changelog" else BundleFiles(
        recovery_scripts={"check.sh": "Changed bytes"})
    with pytest.raises(OSError):
        BundleWriter().write_bundle(folder, bundle, create_only=symlink != "changelog")
    assert target.read_text() == "Private original"
    assert sorted(path.name for path in outside.iterdir()) == ["target"]


def test_standalone_bundle_creates_missing_folder_and_retries(tmp_path):
    from leapflow.storage.bundle_writer import BundleFiles, BundleWriter

    folder = tmp_path / "nested" / "bundle"
    writer, bundle = BundleWriter(), BundleFiles(meta={"version": 1})
    writer.write_bundle(folder, bundle, create_only=True)
    original = (folder / "meta.yaml").read_bytes()
    writer.write_bundle(folder, bundle, create_only=True)
    assert (folder / "meta.yaml").read_bytes() == original
    assert (folder / "meta.yaml").stat().st_mode & 0o777 == 0o600


@pytest.fixture
def owned(tmp_path):
    documents = SkillDocStore(tmp_path / "skills")
    library = SkillLibraryStore(tmp_path / "library.duckdb")
    artifacts = ContentAddressedArtifactStore(tmp_path / "artifacts")
    documents.bind_revisions(library, artifacts)
    documents.save(SkillDocument("inspect-support", "Observe a support relation",
        instructions=["Observe the object and its support"], postconditions=["The support relation is known"],
        allowed_tools="observe", metadata=canonical_metadata({}, skill_id="skill-1", source="learned",
            revision=1, confidence=0.99, requires_tools=["observe"], dependencies_assessed=True)))
    index = SkillIndex(documents.skills_dir)
    context = SimpleNamespace(doc_store=documents, skill_lib=library, registry=None, skill_index=index)
    yield context, artifacts
    library.close()
    configure(None, None)


def suggestion(context, *, steps=None, digest=None):
    item = SkillUpdateSuggestion(suggestion_id=uuid.uuid4().hex, existing_skill_id="skill-1",
        existing_skill_title="inspect-support", suggestion_type="feedback_improvement",
        new_candidate_json=serialize_candidate(DistillationCandidate(title="Support observation", trigger_phrases=[],
            steps=steps or ["Observe the object and its support", "Check for occlusion before concluding"],
            post_conditions=["The support relation is known"], confidence=0.8)),
        proposed_changes={"base_document_digest": digest or hashlib.sha256(
            context.doc_store.read_content("inspect-support").encode()).hexdigest()})
    context.skill_lib.save_suggestion(item)
    return item


def test_imported_document_merges_without_prior_library_row_and_rolls_back_exact_bytes(owned):
    context, artifacts = owned
    assert context.skill_lib.load_skill("skill-1") is None
    original = context.doc_store.read_content("inspect-support")
    item = suggestion(context)
    merger = SkillMerger(doc_store=context.doc_store)
    merged = merger.apply(item, context.skill_lib)
    assert merged.version == 2 and merged.post_conditions == ["The support relation is known"]
    after = context.doc_store.read_content("inspect-support")
    receipt = context.skill_lib.load_suggestion(item.suggestion_id).proposed_changes["document_revision"]
    assert artifacts.get_bytes(receipt["before_digest"]).decode() == original
    assert artifacts.get_bytes(receipt["after_digest"]).decode() == after
    history = context.doc_store.revisions.history("skill-1")[0]
    assert history["before_task_digest"] is None and history["after_task_digest"] is None
    assert context.skill_lib.load_suggestion(item.suggestion_id).status == "approved"
    assert merger.apply(item, context.skill_lib).version == 2
    assert context.doc_store.read_content("inspect-support") == after
    result = _execute_skill(context, "skill rollback", "inspect-support 1")
    assert result["ok"], result
    assert context.doc_store.read_content("inspect-support") == original
    assert context.skill_lib.load_skill("skill-1").version == 1
    assert merger.apply(item, context.skill_lib).version == 1
    assert context.doc_store.read_content("inspect-support") == original
    assert len(context.doc_store.revisions.history("skill-1")) == 2
    assert context.doc_store.revisions.next_revision(context.doc_store.load("inspect-support")) == 3


@pytest.mark.parametrize("failure_stage", ["publication", "projection"])
def test_interrupted_accepted_replacement_reconciles_once_across_restart(owned, monkeypatch, failure_stage):
    context, artifacts = owned
    item = suggestion(context)
    documents = context.doc_store
    # Fail only a local IO boundary, after the durable acceptance receipt exists.
    def fail(*args, **kwargs):
        raise OSError("Interrupted local publication")
    with monkeypatch.context() as patch:
        if failure_stage == "publication":
            patch.setattr(documents, "_publish_content", fail)
        else:
            patch.setattr(context.skill_lib, "save_skill", fail)
        with pytest.raises(OSError):
            SkillMerger(doc_store=documents).apply(item, context.skill_lib)
    receipt = context.skill_lib.load_suggestion(item.suggestion_id).proposed_changes["document_revision"]
    assert context.skill_lib.load_suggestion(item.suggestion_id).status == "accepted"
    accepted_history = documents.revisions.history("skill-1")
    assert len(accepted_history) == 1 and accepted_history[0]["status"] == "accepted"
    assert accepted_history[0]["before_revision"] == 1 and accepted_history[0]["after_revision"] == 2
    assert accepted_history[0]["before_digest"] == receipt["before_digest"]
    assert accepted_history[0]["after_digest"] == receipt["after_digest"]
    assert accepted_history[0]["accepted_at"] == receipt["accepted_at"]
    assert "owner" not in accepted_history[0] and "runtime_evidence" not in accepted_history[0]
    context.skill_lib.close()
    library = SkillLibraryStore(documents.skills_dir.parent / "library.duckdb")
    try:
        restarted = SkillDocStore(documents.skills_dir)
        restarted.bind_revisions(library, artifacts)
        assert restarted.revisions.reconcile() == []
        assert restarted.revisions.reconcile() == []
        assert library.load_suggestion(item.suggestion_id).status == "approved"
        assert hashlib.sha256(restarted.read_content("inspect-support").encode()).hexdigest() == receipt["after_digest"]
        assert library.load_skill("skill-1").version == 2
        assert len(library.document_revisions("skill-1")) == 1
        assert restarted.revisions.history("skill-1") == [{**accepted_history[0], "status": "approved"}]
        foreign = SkillDocStore(documents.skills_dir.parent / "foreign-profile" / "skills")
        foreign.bind_revisions(library, artifacts)
        assert foreign.revisions.history("skill-1") == []
    finally:
        library.close()


def test_rejected_stale_and_concurrent_proposals_cannot_overwrite_a_revision(owned):
    context, _ = owned
    first, second = suggestion(context), suggestion(context, steps=["A distinct proposed observation"])
    merger = SkillMerger(doc_store=context.doc_store)
    def accept(item):
        try:
            return merger.apply(item, context.skill_lib).version
        except ValueError as exc:
            return str(exc)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(accept, (first, second)))
    assert sum(result == 2 for result in results) == 1, results
    assert any("changed since" in str(result) for result in results), results
    rejected = suggestion(context)
    context.skill_lib.resolve_suggestion(rejected.suggestion_id, "rejected")
    before = context.doc_store.read_content("inspect-support")
    with pytest.raises(ValueError, match="pending"):
        merger.apply(rejected, context.skill_lib)
    assert context.doc_store.read_content("inspect-support") == before
    assert len(context.doc_store.revisions.history("skill-1")) == 1


def test_owned_receipt_required_and_suggestion_replay_cannot_erase_acceptance(owned, tmp_path):
    context, artifacts = owned
    item = suggestion(context)
    SkillMerger(doc_store=context.doc_store).apply(item, context.skill_lib)
    context.skill_lib.save_suggestion(item)  # A stale publisher cannot reset status or receipt.
    assert context.skill_lib.load_suggestion(item.suggestion_id).status == "approved"
    foreign = SkillDocStore(tmp_path / "other-profile" / "skills")
    foreign.bind_revisions(context.skill_lib, artifacts)
    with pytest.raises(ValueError, match="belong"):
        foreign.revisions.resume(item.suggestion_id)
    assert foreign.list_names() == []


def test_noop_evidence_and_unaccepted_direct_save_do_not_revise_prose(owned):
    context, _ = owned
    original = context.doc_store.read_content("inspect-support")
    item = suggestion(context, steps=["Observe the object and its support"])
    assert SkillMerger(doc_store=context.doc_store).apply(item, context.skill_lib).version == 1
    assert context.doc_store.read_content("inspect-support") == original
    assert context.doc_store.revisions.history("skill-1") == []
    doc = context.doc_store.load("inspect-support")
    doc.instructions.append("Unaccepted change")
    with pytest.raises(ValueError, match="explicitly accepted"):
        context.doc_store.save(doc)
    assert context.doc_store.read_content("inspect-support") == original


def test_prose_revision_cannot_expand_dependency_policy(owned):
    context, _ = owned
    item = suggestion(context)
    doc = context.doc_store.load("inspect-support")
    doc.metadata = canonical_metadata(doc.metadata, revision=2, requires_tools=["observe", "shell"])
    with pytest.raises(ValueError, match="tool policy"):
        context.doc_store.revisions.accept(item, doc)
    assert context.skill_lib.load_suggestion(item.suggestion_id).status == "pending"


@pytest.mark.asyncio
async def test_list_show_and_review_use_exact_digest_maturity_not_frontmatter(owned):
    context, _ = owned
    document = SkillInjector(context.doc_store.skills_dir, index=context.skill_index).resolve("inspect-support")
    assert document.revision == 1
    active = SkillInvocation("inv-1", "task-1", RecordScope("p", "w", "s"), "skill-1",
        document.name, 1, document.document_digest, postconditions=document.postconditions, started_at=100)
    observation = PostconditionEvidence(active.invocation_id, active.scope, active.postconditions[0],
        "object/support", "satisfied", "native_measured", ("owned-live-ref",), 102, 110)
    for number in range(5):
        invocation = replace(active, invocation_id=f"inv-{number}")
        context.skill_lib.save_runtime_outcome(SkillOutcomeEvidence(invocation, "completed",
            (replace(observation, invocation_id=invocation.invocation_id),), completed_at=104))
    detail = document_detail(context, document.name)
    assert detail["maturity"]["verified_successes"] == 5
    assert detail["maturity"]["tier"] != "DRAFT"
    assert not detail["maturity"]["approval_exemption"]
    assert next(item for item in skill_inventory(context) if item["name"] == document.name)["maturity"] == detail["maturity"]
    configure(context.skill_index, SkillInjector(context.doc_store.skills_dir), library=context.skill_lib)
    listing = await skills_list({"query": "inspect-support"})
    assert listing["skills"][0]["maturity"] == detail["maturity"]
    assert (await skill_view({"name": document.name}))["maturity"] == detail["maturity"]
    item = suggestion(context)
    assert revision_payload(context, "review")["suggestion_ids"] == [item.suggestion_id]
    assert _execute_skill(context, "skill approve", item.suggestion_id)["ok"]
    assert document_detail(context, document.name)["maturity"]["tier"] == "DRAFT"
    assert resolve_command("skill rollback inspect-support 1").name == "skill rollback"


def runtime_feedback(context, *, status="violated", basis="user_observed", scope=None):
    from dataclasses import asdict

    document = SkillInjector(context.doc_store.skills_dir, index=context.skill_index).resolve("inspect-support")
    invocation = SkillInvocation("runtime-invocation", "runtime-task", scope or RecordScope("p", "w", "s"),
        document.skill_id, document.name, document.revision, document.document_digest,
        parameters_json='{"subject":"private parameter"}', evidence_refs=("historical-manifest",),
        postconditions=document.postconditions, started_at=100)
    observation = PostconditionEvidence(invocation.invocation_id, invocation.scope, invocation.postconditions[0],
        "current object/support", status, basis, ("current-observation",), 102, 110,
        ("transition-support",), "The support was occluded")
    outcome = SkillOutcomeEvidence(invocation, "completed", (observation,), completed_at=104)
    context.skill_lib.save_runtime_outcome(outcome)
    job = {**asdict(invocation.scope), "job_id": "feedback-job", "episode_id": "feedback-episode"}
    trajectory = [{"scope": asdict(invocation.scope), "skill_outcome_ref": {
        "invocation_id": invocation.invocation_id, "skill_id": invocation.skill_id,
        "revision": invocation.revision, "document_digest": invocation.document_digest}}]
    proposal = {"invocation_id": invocation.invocation_id, "condition": invocation.postconditions[0],
        "layer": "postcondition", "change_kind": "portable_procedure",
        "explanation": "Occlusion prevented observing the intended relation; review a coverage check",
        "instruction": "Check for occlusion before concluding the relation is known",
        "evidence_refs": ["current-observation"], "transition_refs": ["transition-support"]}
    return outcome, job, trajectory, proposal


@pytest.mark.parametrize("status,basis", [("violated", "user_observed"), ("unknown", "user_observed"),
                                          ("satisfied", "model_assessed")])
def test_exact_runtime_hypothesis_requires_acceptance_and_resets_revision_maturity(owned, status, basis):
    context, artifacts = owned
    outcome, job, trajectory, proposal = runtime_feedback(context, status=status, basis=basis)
    revisions = context.doc_store.revisions
    original = context.doc_store.read_content("inspect-support")
    enriched = revisions.enrich_trajectory(trajectory, job)
    assert "parameters_json" not in enriched[0]["skill_outcome"]["invocation"]
    assert enriched[0]["skill_outcome"]["verified_success"] is False
    assert enriched[0]["document_context"]["instructions"] == ["Observe the object and its support"]
    ids = revisions.propose_runtime_refinements({"skill_refinements": [proposal]}, enriched, job)
    assert len(ids) == 1 and context.doc_store.read_content("inspect-support") == original
    assert revisions.propose_runtime_refinements({"skill_refinements": [proposal]}, enriched, job) == ids
    item = context.skill_lib.load_suggestion(ids[0])
    assert item.status == "pending" and item.proposed_changes["base_document_digest"] == outcome.invocation.document_digest
    assert item.proposed_changes["runtime_evidence"]["transition_refs"] == ["transition-support"]
    assert "historical-manifest" not in item.proposed_changes["proposed_document"]
    result = SkillMerger(doc_store=context.doc_store).apply(item, context.skill_lib)
    assert result.version == 2 and proposal["instruction"] in result.steps
    assert context.skill_lib.document_maturity(result.skill_id, outcome.invocation.document_digest)["verified_successes"] == 0
    assert document_detail(context, result.title)["maturity"]["tier"] == "DRAFT"
    assert SkillMerger(doc_store=context.doc_store).apply(item, context.skill_lib).version == 2
    assert revisions.rollback("inspect-support", 1).version == 1
    assert context.doc_store.read_content("inspect-support") == original
    assert revisions.history(result.skill_id)[0]["kind"] == "runtime_refinement"


@pytest.mark.parametrize("malformation", [
    {"invocation_id": []}, {"condition": "foreign condition"}, {"evidence_refs": ["historical-manifest"]},
    {"evidence_refs": ["foreign-live-observation"]}, {"transition_refs": ["invented-transition"]},
    {"layer": "calibration"}, {"layer": "binding"}, {"change_kind": "workcell_binding"},
    {"instruction": "Use transition-support and historical-manifest"}, {"evidence_refs": []},
    {"evidence_refs": ["current-observation"] * 65}, {"instruction": "Observe the object and its support"},
])
def test_malformed_foreign_and_topology_only_feedback_never_rewrites(owned, malformation):
    context, _ = owned
    _, job, trajectory, proposal = runtime_feedback(context)
    original = context.doc_store.read_content("inspect-support")
    assert context.doc_store.revisions.propose_runtime_refinements(
        {"skill_refinements": [{**proposal, **malformation}]}, trajectory, job) == []
    assert context.skill_lib.count_pending() == 0
    assert context.doc_store.read_content("inspect-support") == original


def test_outcome_lookup_and_projection_are_caller_scoped(owned):
    context, _ = owned
    outcome, job, trajectory, proposal = runtime_feedback(context)
    assert context.skill_lib.load_runtime_outcome(outcome.invocation.invocation_id, scope=outcome.invocation.scope) == outcome
    with pytest.raises(ValueError, match="caller"):
        context.skill_lib.load_runtime_outcome(outcome.invocation.invocation_id, scope=RecordScope("p", "other", "s"))
    revisions = context.doc_store.revisions
    forged = [{**trajectory[0], "skill_outcome": outcome.to_dict(), "document_context": {"instructions": ["forged"]}}]
    assert revisions.propose_runtime_refinements({"skill_refinements": [proposal]}, forged,
        {**job, "workspace_id": "other"}) == []
    assert "skill_outcome" not in revisions.enrich_trajectory(forged, {**job, "workspace_id": "other"})[0]


@pytest.mark.parametrize("changed_before_proposal", [False, True])
def test_feedback_remains_linked_to_old_invocation_after_document_change(owned, changed_before_proposal):
    context, _ = owned
    outcome, job, trajectory, proposal = runtime_feedback(context)
    revisions = context.doc_store.revisions
    if not changed_before_proposal:
        ids = revisions.propose_runtime_refinements({"skill_refinements": [proposal]}, trajectory, job)
    SkillMerger(doc_store=context.doc_store).apply(suggestion(context), context.skill_lib)
    current = context.doc_store.read_content("inspect-support")
    if changed_before_proposal:
        ids = revisions.propose_runtime_refinements({"skill_refinements": [proposal]}, trajectory, job)
    item = context.skill_lib.load_suggestion(ids[0])
    assert item.proposed_changes["base_document_digest"] == outcome.invocation.document_digest
    assert "document_context" not in revisions.enrich_trajectory(trajectory, job)[0]
    with pytest.raises(ValueError, match="changed|no longer current"):
        SkillMerger(doc_store=context.doc_store).apply(item, context.skill_lib)
    assert context.doc_store.read_content("inspect-support") == current


def test_runtime_acceptance_cannot_bypass_saved_proposal_or_owned_evidence(owned):
    from leapflow.learning.document import SkillDocParser

    context, _ = owned
    _, job, trajectory, proposal = runtime_feedback(context)
    revisions = context.doc_store.revisions
    ids = revisions.propose_runtime_refinements({"skill_refinements": [proposal]}, trajectory, job)
    item = context.skill_lib.load_suggestion(ids[0])
    doc = SkillDocParser().parse(item.proposed_changes["proposed_document"])
    doc.instructions.append("Unreviewed replacement")
    with pytest.raises(ValueError, match="frozen"):
        revisions.accept(item, doc)
    item.proposed_changes["runtime_evidence"]["evidence_refs"] = ["foreign-observation"]
    context.skill_lib.save_suggestion(item)
    with pytest.raises(ValueError, match="owned outcome receipt"):
        revisions.accept_runtime_refinement(item)
    assert context.skill_lib.load_suggestion(ids[0]).status == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("interrupted", ["none", "suggestion", "completion"])
async def test_real_document_workflow_finalizes_into_one_teacher_refinement(owned, tmp_path, streaming, interrupted, monkeypatch):
    from dataclasses import asdict
    from test_agent_execution import _OwnedCaptureLLM, _owned_engine
    from leapflow.domain.skill_types import UserObservationResponse
    from leapflow.engine.tools.action_executor import RecordedActionExecutor
    from leapflow.evolution.action_recorder import ActionRecorder
    from leapflow.evolution.outbox import EvolutionEventOutbox
    from leapflow.evolution.session_finalizer import SessionFinalizer
    from leapflow.evolution.teacher_worker import DurableTeacherWorker
    from leapflow.storage.evolution_event_store import DuckDBEvolutionEventStore
    from leapflow.llm.base import LLMChatResponse
    from leapflow.world_model.budget import LearningBudgetController
    from leapflow.world_model.experience_store import ExperienceStore
    from leapflow.world_model.trajectory_grader import TrajectoryGrader
    import json

    context, artifacts = owned
    events = DuckDBEvolutionEventStore(tmp_path / "events.duckdb")
    outbox = EvolutionEventOutbox(events, flush_interval_s=0.001)
    class HumanSurface:
        async def observe_outcome(self, request):
            return UserObservationResponse(request.request_id, request.invocation.invocation_id,
                request.invocation.scope, request.condition, "current object/support", "unknown")
    class TeacherModel:
        def __init__(self):
            self.calls = []
        async def achat(self, messages, **kwargs):
            prompt = messages[-1]["content"]
            assert "Never upgrade unknown or model-assessed" in prompt
            assert "same JSON response" in prompt and kwargs["stream"] is False
            data = json.loads(next(line.split("Host-owned skill_outcome: ", 1)[1]
                                  for line in prompt.splitlines() if "Host-owned skill_outcome: " in line))
            self.calls.append(data)
            observation = data["postconditions"][0]
            return LLMChatResponse(content=json.dumps({"grades": [], "adaptation_verdicts": [], "skill_refinements": [{
                "invocation_id": data["invocation"]["invocation_id"],
                "condition": observation["condition"], "layer": "postcondition", "change_kind": "portable_procedure",
                "explanation": "The human could not establish the relation; check visibility",
                "instruction": "Confirm visibility before judging the support relation",
                "evidence_refs": list(observation["evidence_refs"]), "transition_refs": []}]}))
    engine, semantic = _owned_engine(tmp_path, _OwnedCaptureLLM(["Inspection finished"]),
        skill_index=context.skill_index, skill_library=context.skill_lib,
        skill_injector=SkillInjector(context.doc_store.skills_dir, index=context.skill_index),
        action_executor=RecordedActionExecutor(ActionRecorder(outbox)))
    engine._current_session_id = "caller-session"
    engine.set_user_outcome_observer(HumanSurface())
    model = TeacherModel()
    budget = LearningBudgetController(grading_budget=1)
    teacher = TrajectoryGrader(model, ExperienceStore(semantic), budget)
    context.doc_store.save(SkillDocument("workflow-support", "Observe the current support relation",
        instructions=["Observe the object and support"], postconditions=["The support relation is known"],
        metadata=canonical_metadata({}, skill_id="workflow-skill", source="learned", revision=1)))
    try:
        if streaming:
            assert [event async for event in engine.run_stream("/workflow-support")]
        else:
            assert "Skill outcome" in await engine.run("/workflow-support")
        await engine.drain_background()
        outcome = engine._last_turn_outcome.skill_outcome
        finalization = await SessionFinalizer(events, outbox).finalize(**asdict(outcome.invocation.scope))
        assert finalization.queued
        worker = DurableTeacherWorker(store=events, artifact_store=artifacts, teacher=teacher,
            profile_id=outcome.invocation.scope.profile_id, skill_feedback=context.doc_store.revisions,
            retry_backoff_s=0)
        if interrupted != "none":
            with monkeypatch.context() as patch:
                if interrupted == "suggestion":
                    save = context.skill_lib.save_suggestion
                    def persist_then_interrupt(item):
                        save(item)
                        raise OSError("Interrupted after local suggestion publication")
                    patch.setattr(context.skill_lib, "save_suggestion", persist_then_interrupt)
                else:
                    def interrupt_completion(*args, **kwargs):
                        raise OSError("Interrupted before terminal teacher write")
                    patch.setattr(events, "complete_teacher_job", interrupt_completion)
                attempt = await worker.run_once()
            assert attempt.status == "FAILED_RETRYABLE" and len(model.calls) == 1
            checkpoint = events.teacher_job(finalization.job_id)
            assert checkpoint["result_artifact_id"] and checkpoint["prompt_hash"]
            assert context.skill_lib.count_pending() == 1
            await outbox.close()
            events.close()
            events = DuckDBEvolutionEventStore(tmp_path / "events.duckdb")
            worker = DurableTeacherWorker(store=events, artifact_store=artifacts, teacher=teacher,
                profile_id=outcome.invocation.scope.profile_id, skill_feedback=context.doc_store.revisions,
                retry_backoff_s=0)
        result = await worker.run_once()
        assert result.status == "COMPLETED"
        assert len(model.calls) == 1 and not budget.has_tokens("grading")
        captured = model.calls[0]["invocation"]
        assert captured["document_digest"] == outcome.invocation.document_digest
        assert captured["scope"] == asdict(outcome.invocation.scope)
        assert not outcome.verified_success and context.skill_lib.count_pending() == 1
        assert await worker.run_once() is None
        assert engine._skill_dispatcher._document_actions == {}
        item = context.skill_lib.load_pending_suggestions()[0]
        assert item.suggestion_type == "runtime_refinement"
        assert result.skill_suggestion_ids == (item.suggestion_id,)
        payload = json.loads(artifacts.get_bytes(result.artifact_id))
        assert payload["skill_suggestion_ids"] == [item.suggestion_id]
        from leapflow.domain.event_types import EvolutionEventType
        graded = events.read(profile_id=outcome.invocation.scope.profile_id,
                             event_type=EvolutionEventType.TEACHER_GRADED)[0].event
        assert graded.payload["skill_suggestion_ids"] == (item.suggestion_id,)
        assert SkillMerger(doc_store=context.doc_store).apply(item, context.skill_lib).version == 2
    finally:
        await engine.drain_background()
        await outbox.close()
        semantic.close()
        events.close()


@pytest.mark.asyncio
async def test_private_review_and_acceptance_require_originating_caller_scope(owned, tmp_path):
    from dataclasses import asdict
    from test_agent_execution import _OwnedCaptureLLM, _owned_engine
    from leapflow.cli.commands.slash_handlers import command_execute
    from leapflow.layout import workspace_id_for_path

    context, _ = owned
    context.settings = SimpleNamespace(profile="p", workspace_root=tmp_path)
    context.session_id = "s"
    scope = RecordScope("p", workspace_id_for_path(tmp_path), "s")
    _, job, trajectory, proposal = runtime_feedback(context, scope=scope)
    ids = context.doc_store.revisions.propose_runtime_refinements({"skill_refinements": [proposal]}, trajectory, job)
    library = context.skill_lib
    foreign = RecordScope("p", "other-workspace", "other-session")
    # A large foreign queue cannot hide owned entries by consuming LIMIT first.
    for number in range(25):
        library.save_suggestion(SkillUpdateSuggestion(suggestion_id=f"foreign-{number}",
            existing_skill_id="skill-1", suggestion_type="media_contribution",
            proposed_changes={"media_evidence": {"scope": asdict(foreign)}}))
    assert library.load_pending_suggestions(limit=1, scope=scope)[0].suggestion_id == ids[0]
    assert library.count_pending(scope=scope) == 1
    assert library.count_pending(scope=RecordScope("p", "", "")) == 0
    assert library.load_suggestion(ids[0], scope=foreign) is None
    with pytest.raises(ValueError, match="caller"):
        library.resolve_suggestion(ids[0], "rejected", scope=foreign)
    review = revision_payload(context, "review", scope=scope)
    assert review["suggestion_ids"] == ids
    assert proposal["instruction"] in review["message"]
    assert "historical-manifest" not in review["message"] and "current-observation" not in review["message"]
    assert revision_payload(context, "review", ids[0], scope=foreign)["suggestion_ids"] == []
    assert not revision_payload(context, "approve", ids[0], scope=foreign)["ok"]
    assert not revision_payload(context, "reject", ids[0], scope=foreign)["ok"]
    a = await command_execute(context, "skill review", session_id="s", workspace_root=str(tmp_path))
    b = await command_execute(context, "skill review", ids[0], session_id="other-session", workspace_root=str(tmp_path / "other"))
    unnamed = await command_execute(context, "skill review", session_id="", workspace_root="")
    assert a["suggestion_ids"] == ids and b["suggestion_ids"] == unnamed["suggestion_ids"] == []
    engine, semantic = _owned_engine(tmp_path, _OwnedCaptureLLM([]), skill_library=library)
    try:
        own_scope = engine._skill_dispatcher._suggestion_scope()
        # The engine has its own profile/session and cannot see this caller's hypothesis.
        assert own_scope != scope and "No pending" in engine._skill_dispatcher._handle_skill_review()
        assert revision_payload(context, "approve", ids[0], scope=scope)["ok"]
    finally:
        await engine.drain_background()
        semantic.close()


@pytest.mark.parametrize("kind,receipts", [
    ("runtime_refinement", {}),
    ("media_contribution", {}),
    ("runtime_refinement", {"media_evidence": "own"}),
    ("media_contribution", {"runtime_evidence": "own"}),
    ("runtime_refinement", {"runtime_evidence": "own", "media_evidence": "foreign"}),
    ("media_contribution", {"runtime_evidence": "foreign", "media_evidence": "own"}),
    ("update_existing", {"runtime_evidence": "own", "media_evidence": "foreign"}),
    ("runtime_refinement", {"runtime_evidence": "own", "media_evidence": "malformed"}),
])
def test_every_private_receipt_requires_matching_ownership(owned, kind, receipts):
    from dataclasses import asdict

    context, _ = owned
    owner = RecordScope("p", "w", "s")
    scopes = {"own": {"scope": asdict(owner)}, "foreign": {"scope": asdict(RecordScope("p", "other", "s"))},
              "malformed": {"scope": {"profile_id": "p"}}}
    item = SkillUpdateSuggestion(suggestion_id="malformed-ownership", existing_skill_id="skill-1",
        suggestion_type=kind, proposed_changes={family: scopes[value] for family, value in receipts.items()})
    library = context.skill_lib
    library.save_suggestion(item)
    assert library.load_suggestion(item.suggestion_id, scope=owner) is None
    assert library.load_pending_suggestions(scope=owner) == []
    assert library.query_suggestions(scope=owner) == []
    assert library.count_pending(scope=owner) == 0
    with pytest.raises(ValueError, match="caller"):
        library.resolve_suggestion(item.suggestion_id, "approved", scope=owner)
    assert library.load_suggestion(item.suggestion_id).status == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["start_cancel", "start_repeat_cancel", "complete_cancel",
                                          "complete_repeat_cancel", "complete_failure"])
async def test_workflow_evidence_survives_concurrency_and_interrupted_writes(tmp_path, interruption):
    import asyncio
    from test_agent_execution import _OwnedCaptureLLM, _owned_engine
    from leapflow.domain.event_types import EvolutionEventType
    from leapflow.engine.tools.action_executor import RecordedActionExecutor
    from leapflow.evolution.action_recorder import ActionRecorder
    from leapflow.evolution.outbox import EvolutionEventOutbox
    from leapflow.storage.evolution_event_store import DuckDBEvolutionEventStore

    events = DuckDBEvolutionEventStore(tmp_path / "events.duckdb")
    outbox = EvolutionEventOutbox(events, flush_interval_s=0.001)
    entered, release = asyncio.Event(), asyncio.Event()
    start_cancel = interruption in {"start_cancel", "start_repeat_cancel"}
    target = EvolutionEventType.ACTION_STARTED if start_cancel else EvolutionEventType.ACTION_FAILED
    class DiskBoundary:
        calls = 0
        async def publish(self, event, *, critical=False):
            if event.event_type == target:
                self.calls += 1
                if self.calls == 1:
                    entered.set()
                    await release.wait()
                    if interruption == "complete_failure":
                        raise OSError("Temporary local completion write failure")
            return await outbox.publish(event, critical=critical)
    disk = DiskBoundary()
    engine, semantic = _owned_engine(tmp_path, _OwnedCaptureLLM([]),
        action_executor=RecordedActionExecutor(ActionRecorder(disk)))
    invocation = SkillInvocation("one-invocation", "one-task", RecordScope("p", "w", "s"),
        "one-skill", "procedure", 1, "a" * 64, started_at=100)
    outcome = SkillOutcomeEvidence(invocation, "cancelled", completed_at=102)
    dispatcher = engine._skill_dispatcher
    tasks = []
    try:
        if start_cancel:
            first = asyncio.create_task(dispatcher._begin_document_action(invocation))
            tasks.append(first)
            await asyncio.wait_for(entered.wait(), 2)
            tasks.extend(asyncio.create_task(dispatcher._begin_document_action(invocation)) for _ in range(5))
            first.cancel()
            await asyncio.sleep(0)
            if interruption == "start_repeat_cancel":
                first.cancel()
                await asyncio.sleep(0)
            release.set()
            results = await asyncio.gather(*tasks, return_exceptions=True)
            assert isinstance(results[0], asyncio.CancelledError)
            assert disk.calls == 1 and invocation.invocation_id in dispatcher._document_actions
            await dispatcher.finish_document_action(outcome)
        else:
            await asyncio.gather(*(dispatcher._begin_document_action(invocation) for _ in range(5)))
            first = asyncio.create_task(dispatcher.finish_document_action(outcome))
            tasks.append(first)
            await asyncio.wait_for(entered.wait(), 2)
            if interruption in {"complete_cancel", "complete_repeat_cancel"}:
                first.cancel()
                await asyncio.sleep(0)
                if interruption == "complete_repeat_cancel":
                    first.cancel()
                    await asyncio.sleep(0)
            release.set()
            results = await asyncio.gather(first, return_exceptions=True)
            if interruption == "complete_failure":
                assert invocation.invocation_id in dispatcher._document_actions
            else:
                assert isinstance(results[0], asyncio.CancelledError)
                assert disk.calls == 1 and dispatcher._document_actions == {}
            await asyncio.gather(*(dispatcher.finish_document_action(outcome) for _ in range(5)))
        await outbox.flush()
        recorded = events.read(profile_id="p", session_id="s")
        assert [row.event.event_type for row in recorded] == [EvolutionEventType.ACTION_STARTED, EvolutionEventType.ACTION_FAILED]
        assert recorded[-1].event.payload["result"]["skill_outcome_ref"]["document_digest"] == invocation.document_digest
        assert dispatcher._document_actions == {}
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await engine.drain_background()
        await outbox.close()
        semantic.close()
        events.close()
