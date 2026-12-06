# Copyright (c) Alibaba, Inc. and its affiliates.
"""Real artifact/trajectory/admission/approval composition, without providers."""
from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from leapflow.domain.demonstration import SourceInterval
from leapflow.domain.events import RecordScope
from leapflow.evolution.artifact_store import ArtifactIntegrityError, ContentAddressedArtifactStore
from leapflow.layout import workspace_id_for_path
from leapflow.learning.media_evidence import MediaEvidenceRepository, OwnedMediaEvidence, _settle_io
from leapflow.learning.media_source import AcquiredMedia, MediaSourceError
from leapflow.memory import EpisodicMemoryProvider, WorkingMemoryProvider
from leapflow.perception.video.media import MediaMetadata
from leapflow.platform.event_bus import EventBus
from leapflow.security.approval import ApprovalDecision
from leapflow.security.orchestrator import ApprovalOrchestrator
from leapflow.storage.trajectory_store import TrajectoryStore
from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context

pytestmark = pytest.mark.component
METADATA = MediaMetadata(8, 320, 200, "h264", "mov", "video/mp4")


class Human:
    def __init__(self, decision=ApprovalDecision.ALLOW_SESSION):
        self.decision = decision
        self.requests = []

    async def request_approval(self, request):
        self.requests.append(request)
        return self.decision


@contextmanager
def caller(workspace, *, session="session-a", human=None):
    token = set_tool_context(ToolExecutionContext.from_strings(workspace_root=str(workspace),
        session_id=session, task_id="task-a", orchestrator=ApprovalOrchestrator(human) if human else None))
    try:
        yield RecordScope("profile", workspace_id_for_path(workspace), session)
    finally:
        reset_tool_context(token)


def media(scope, content=b"admitted-input", kind="local"):
    return AcquiredMedia(scope, kind, hashlib.sha256(content).hexdigest(), "video/mp4", content)


@pytest.fixture
async def repository(tmp_path):
    artifacts = ContentAddressedArtifactStore(tmp_path / "artifacts" / "sha256")
    trajectories = TrajectoryStore(tmp_path / "learning.duckdb")
    immediate = EpisodicMemoryProvider()
    bus = EventBus(immediate, WorkingMemoryProvider(max_tokens=16000))
    received = []
    bus.subscribe(received.append)
    repository = OwnedMediaEvidence(artifacts, trajectories, bus, SimpleNamespace(profile="profile"))
    assert isinstance(repository, MediaEvidenceRepository)
    yield repository, immediate, received
    trajectories.close()
    await bus.shutdown()


@pytest.mark.asyncio
async def test_retention_checkpoint_restart_and_durable_no_skill(repository, tmp_path):
    repo, immediate, received = repository
    human = Human()
    with caller(tmp_path, human=human) as scope:
        record = await repo.retain(media(scope), METADATA, goal="", analysis_revision="model/prompt-v1")
        assert record.stage == "admitted"
        assert record.manifest.admission.scope == scope
        assert received == [] and immediate.recent() == []
        assert await repo.read(record, "source", max_bytes=100) == b"admitted-input"
        traj = repo.trajectories.load_trajectory(record.trajectory_id)
        assert traj.step_count == 0 and traj.steps == []
        completed = await repo.checkpoint(record,
            replace(record.manifest, result_json=json.dumps({"ok": True, "branch": "no_skill"})), stage="completed")
        again = await repo.retain(media(scope, kind="http"), METADATA, goal="", analysis_revision="model/prompt-v1")
        assert again == completed
        assert len(repo.trajectories.list_trajectories()) == 1
        # Retaining the requested evidence in the caller's own profile is policy-allowed, audited,
        # and never prompts.
        assert human.requests == []
        restarted = OwnedMediaEvidence(repo.artifacts, repo.trajectories, repo.signals, repo.settings)
        assert await restarted.load(record.trajectory_id, scope=scope) == completed
        assert json.loads(completed.manifest.result_json)["branch"] == "no_skill"
        with pytest.raises(MediaSourceError, match="changed"):
            await repo.read(record, "source", max_bytes=100)
        assert "admitted-input" not in record.manifest.admission.payload_json


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["denying", "missing"])
async def test_requested_retention_needs_no_human_choice_but_needs_the_policy_route(repository, tmp_path, route):
    repo, _, _ = repository
    human = Human(ApprovalDecision.DENY) if route == "denying" else None
    with caller(tmp_path, human=human) as scope:
        if route == "missing":
            # Without a policy route there is no audit of the allow decision; fail closed.
            with pytest.raises(MediaSourceError) as error:
                await repo.retain(media(scope), METADATA, goal="", analysis_revision="v1")
            assert error.value.failure.category == "security"
            assert repo.trajectories.list_trajectories() == []
            assert not repo.artifacts.root.exists()
            return
        record = await repo.retain(media(scope), METADATA, goal="", analysis_revision="v1")
        assert record.stage == "admitted"
        assert len(repo.trajectories.list_trajectories()) == 1
        assert human.requests == []


@pytest.mark.asyncio
async def test_digest_is_not_permission_and_concurrent_callers_are_isolated(repository, tmp_path):
    repo, _, _ = repository
    workspace_a, workspace_b = tmp_path / "a", tmp_path / "b"
    workspace_a.mkdir()
    workspace_b.mkdir()

    async def retain(workspace, session):
        with caller(workspace, session=session, human=Human()) as scope:
            return await repo.retain(media(scope), METADATA, goal="", analysis_revision="v1")

    first, second = await asyncio.gather(retain(workspace_a, "one"), retain(workspace_b, "two"))
    assert first.trajectory_id != second.trajectory_id
    assert first.manifest.artifacts[0].artifact == second.manifest.artifacts[0].artifact
    with caller(workspace_b, session="two", human=Human()) as scope:
        with pytest.raises(MediaSourceError):
            await repo.load(first.trajectory_id, scope=scope)
        with pytest.raises(MediaSourceError):
            await repo.read(first, "source", max_bytes=100)
        assert await repo.read(second, "source", max_bytes=100) == b"admitted-input"


@pytest.mark.asyncio
async def test_cas_late_checkpoint_and_source_identity(repository, tmp_path):
    repo, _, _ = repository
    with caller(tmp_path, human=Human()) as scope:
        first = await repo.retain(media(scope), METADATA, goal="", analysis_revision="v1")
        next_record = await repo.checkpoint(first, replace(first.manifest, limitations=("Offline model",)), stage="unassessed")
        with pytest.raises(MediaSourceError, match="concurrent"):
            await repo.checkpoint(first, first.manifest, stage="completed")
        await repo.interrupt(first)  # stale cancel cannot erase a newer checkpoint
        assert await repo.load(first.trajectory_id, scope=scope) == next_record
        with pytest.raises(MediaSourceError, match="identity"):
            await repo.checkpoint(next_record, replace(next_record.manifest, goal="different"), stage="admitted")
        with pytest.raises(MediaSourceError):
            await repo.read(next_record, "source", max_bytes=1)
        await repo.interrupt(next_record)
        assert (await repo.load(first.trajectory_id, scope=scope)).stage == "interrupted"


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", [
    "{}",
    '{"novelty_basis": {"trajectory_id": "foreign"}, "prior_understanding_digest": "pinned"}',
    '{"novelty_basis": {"trajectory_id": "prior"}, "prior_understanding_digest": "changed"}',
    '{"novelty_basis": {"trajectory_id": "prior"}}',
    "[]",
    "null",
    "not-json",
])
async def test_checkpoint_refuses_removed_changed_or_malformed_lineage(repository, tmp_path, replacement):
    repo, _, _ = repository
    with caller(tmp_path, human=Human()) as scope:
        record = await repo.retain(media(scope), METADATA, goal="", analysis_revision="v1")
        lineage = {"novelty_basis": {"trajectory_id": "prior"}, "prior_understanding_digest": "pinned"}
        pinned = await repo.checkpoint(record, replace(record.manifest,
            model_provenance_json=json.dumps(lineage)), stage="materialized")
        with pytest.raises(MediaSourceError, match="lineage") as error:
            await repo.checkpoint(pinned, replace(pinned.manifest,
                model_provenance_json=replacement), stage="completed")
        assert error.value.failure.failure_code == "evidence_changed"
        assert await repo.load(record.trajectory_id, scope=scope) == pinned
        assert await repo.read(pinned, "source", max_bytes=100) == b"admitted-input"


@pytest.mark.asyncio
async def test_checkpoint_preserves_lineage_through_new_model_and_restart(repository, tmp_path):
    repo, _, _ = repository
    with caller(tmp_path, human=Human()) as scope:
        record = await repo.retain(media(scope), METADATA, goal="", analysis_revision="v1")
        lineage = {"novelty_basis": {"trajectory_id": "prior"}, "prior_understanding_digest": "pinned"}
        pinned = await repo.checkpoint(record, replace(record.manifest,
            model_provenance_json=json.dumps(lineage)), stage="materialized")
        provenance = {**lineage, "model": "declared-alignment-model"}
        completed = await repo.checkpoint(pinned, replace(pinned.manifest,
            model_provenance_json=json.dumps(provenance), result_json='{"branch": "no_skill"}'), stage="completed")
        restarted = OwnedMediaEvidence(repo.artifacts, repo.trajectories, repo.signals, repo.settings)
        loaded = await restarted.load(record.trajectory_id, scope=scope)
        assert loaded == completed
        assert json.loads(loaded.manifest.model_provenance_json) == provenance


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["source", "manifest", "trajectory"])
async def test_cancelled_retention_has_owned_restart_checkpoint(repository, tmp_path, monkeypatch, phase):
    repo, _, _ = repository
    entered, release = threading.Event(), threading.Event()
    put_bytes, reserve = repo.artifacts.put_bytes, repo.trajectories.reserve_media_trajectory

    def put(content, **kwargs):
        if phase == "source" and content == b"admitted-input" or phase == "manifest" and kwargs.get("media_type") == "application/json":
            entered.set()
            assert release.wait(5)
        return put_bytes(content, **kwargs)

    def reserve_trajectory(trajectory):
        if phase == "trajectory":
            entered.set()
            assert release.wait(5)
        return reserve(trajectory)

    monkeypatch.setattr(repo.artifacts, "put_bytes", put)
    monkeypatch.setattr(repo.trajectories, "reserve_media_trajectory", reserve_trajectory)
    human = Human()
    with caller(tmp_path, human=human) as scope:
        source = media(scope)
        identity = repo.identity(source, SourceInterval(0, 8), "", "v1", "", ())
        running = asyncio.create_task(repo.retain(source, METADATA, goal="", analysis_revision="v1"))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            running.cancel()
            await asyncio.sleep(0.01)
            running.cancel()
            await asyncio.sleep(0.01)
            assert not running.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(running, 2)
            restarted = OwnedMediaEvidence(repo.artifacts, repo.trajectories, repo.signals, repo.settings)
            record = await restarted.load(identity, scope=scope)
            assert record.stage == "interrupted" and record.manifest.result_json == ""
            assert record.manifest.understanding_json == record.manifest.assessment_json == ""
            assert await restarted.read(record, "source", max_bytes=100) == source.content
            again = await restarted.retain(source, METADATA, goal="", analysis_revision="v1")
            assert again == record and len(repo.trajectories.list_trajectories()) == 1
            assert human.requests == []
        finally:
            release.set()
            await asyncio.gather(running, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_during_persist", [False, True])
async def test_cancelled_retention_settles_post_write_ownership_lookup(
    repository, tmp_path, monkeypatch, cancel_during_persist,
):
    repo, _, _ = repository
    persisted, release_persist = threading.Event(), threading.Event()
    lookup, release_lookup = threading.Event(), threading.Event()
    reserve = repo.trajectories.reserve_media_trajectory
    load = repo.trajectories.load_trajectory

    def reserve_trajectory(trajectory):
        result = reserve(trajectory)
        persisted.set()
        if cancel_during_persist:
            assert release_persist.wait(5)
        return result

    def load_trajectory(identity):
        if persisted.is_set():
            lookup.set()
            assert release_lookup.wait(5)
        return load(identity)

    monkeypatch.setattr(repo.trajectories, "reserve_media_trajectory", reserve_trajectory)
    monkeypatch.setattr(repo.trajectories, "load_trajectory", load_trajectory)
    with caller(tmp_path, human=Human()) as scope:
        source = media(scope)
        identity = repo.identity(source, SourceInterval(0, 8), "", "v1", "", ())
        running = asyncio.create_task(repo.retain(source, METADATA, goal="", analysis_revision="v1"))
        try:
            assert await asyncio.to_thread(persisted.wait, 2)
            if cancel_during_persist:
                running.cancel()
                await asyncio.sleep(0.01)
                release_persist.set()
            assert await asyncio.to_thread(lookup.wait, 2)
            running.cancel()
            await asyncio.sleep(0.01)
            running.cancel()
            await asyncio.sleep(0.01)
            assert not running.done(), "Ownership lookup must settle before cancellation returns"
            release_lookup.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(running, 2)
            restarted = OwnedMediaEvidence(repo.artifacts, repo.trajectories, repo.signals, repo.settings)
            record = await restarted.load(identity, scope=scope)
            assert record.stage == "interrupted"
            assert record.manifest.result_json == ""
            assert await restarted.read(record, "source", max_bytes=100) == source.content
            assert len(repo.trajectories.list_trajectories()) == 1
        finally:
            release_persist.set()
            release_lookup.set()
            await asyncio.gather(running, return_exceptions=True)


@pytest.mark.asyncio
async def test_repeated_cancel_waits_for_owned_disk_mutation():
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def mutate():
        entered.set()
        assert release.wait(5)
        finished.set()

    running = asyncio.create_task(_settle_io(mutate))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        running.cancel()
        await asyncio.sleep(0.01)
        running.cancel()
        await asyncio.sleep(0.01)
        assert not running.done(), "Cancellation returned while the disk mutation was still running"
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 2)
        assert finished.is_set()
    finally:
        release.set()
        await asyncio.gather(running, return_exceptions=True)
        assert await asyncio.to_thread(finished.wait, 2)


def test_artifact_reader_bounds_regular_files_and_integrity(tmp_path):
    store = ContentAddressedArtifactStore(tmp_path / "sha256")
    ref = store.put_bytes(b"private-data", privacy_class="private")
    assert store.resolve(ref).stat().st_mode & 0o777 == 0o600
    assert store.get_bytes(ref, max_bytes=100) == b"private-data"
    with pytest.raises(ValueError):
        store.get_bytes(ref, max_bytes=1)
    store.resolve(ref).write_bytes(b"changed-data")
    with pytest.raises(ArtifactIntegrityError):
        store.get_bytes(ref, max_bytes=100)
