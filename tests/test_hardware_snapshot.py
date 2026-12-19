# Copyright (c) Alibaba, Inc. and its affiliates.
"""Governed snapshot, private publication and shared-camera ownership contracts."""
from __future__ import annotations

import asyncio
import hashlib
import io
import os

import pytest
from PIL import Image

from test_daemon_realtime import Human
from test_hardware_media import _FakeFrameSource, _camera_context
from leapflow.cache.manager import CacheManager
from leapflow.hardware.plugin import HardwareContextPlugin
from leapflow.hardware.registry import HardwareRegistry, HardwareSettings
from leapflow.hardware.snapshot import HardwareSnapshot
from leapflow.hardware.transport import FrameReading
from leapflow.layout import build_layout, workspace_id_for_path
from leapflow.plugins.registry import ToolPluginRegistry
from leapflow.security.approval import ApprovalDecision
from leapflow.security.grants import JsonApprovalGrantStore
from leapflow.security.orchestrator import ApprovalOrchestrator
from leapflow.tools.binary_export import BinaryExportError, authorize_destination, publish_binary, resolve_destination
from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context


class Camera(_FakeFrameSource):
    def __init__(self):
        super().__init__()
        output = io.BytesIO()
        with Image.new("RGB", (4, 2), "red") as image:
            image.save(output, "JPEG")
        self.content = output.getvalue()

    async def read_frame(self, channel_id, *, max_width=0, quality=0):
        self.grabs += 1
        return FrameReading(device_id="cam", channel_id=channel_id, data=self.content,
                            width=4, height=2, sequence=self.grabs)


@pytest.fixture
def snapshot_runtime(tmp_path):
    layout = build_layout(tmp_path / "profile").ensure(profile_id="default")
    cache = CacheManager(layout.cache, profile_id="default")
    camera = Camera()
    registry = HardwareRegistry(HardwareSettings(enabled=True), providers=(),
                                transport_factories={"mock": lambda config: camera})
    registry.register_external_contexts("test-camera", (_camera_context(),))
    registry.load()
    registry.bind_persistence(cache_manager=cache)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    human = Human(ApprovalDecision.ALLOW_SESSION)
    gate = ApprovalOrchestrator(human, grants=JsonApprovalGrantStore(tmp_path / "grants.json"))
    token = set_tool_context(ToolExecutionContext.from_strings(
        workspace_root=str(workspace), session_id="s", orchestrator=gate))
    yield registry, cache, camera, workspace, human, gate
    reset_tool_context(token)


@pytest.mark.asyncio
async def test_registered_snapshot_saves_decodable_scoped_image_and_keeps_other_viewer(snapshot_runtime):
    registry, cache, camera, workspace, human, gate = snapshot_runtime
    tools = ToolPluginRegistry()
    tools.register(HardwareContextPlugin())
    tools.bind_runtime(hardware_registry=registry, hardware_approval_gate=gate)
    await registry.preview_broker.frame("cam", "frame", viewer_id="other-client")
    try:
        result = await tools.tool_handlers["hw_snapshot"](
            device_id="cam", channel_id="frame", path="照片.jpg")
        assert result["ok"] and result["captured"] and result["side_effect_state"] == "committed"
        destination = workspace / "照片.jpg"
        assert result["path"] == str(destination)
        assert destination.read_bytes() == camera.content
        assert os.stat(destination).st_mode & 0o777 == 0o600
        with Image.open(destination) as image:
            image.load()
            assert image.size == (result["width"], result["height"]) == (4, 2)
        assert result["sha256"] == hashlib.sha256(camera.content).hexdigest()
        entry = cache.resolve_session_entry(result["artifact_id"],
            workspace_id=workspace_id_for_path(workspace), session_id="s", max_bytes=10000)
        assert entry.sensitive and not entry.syncable and cache.read_session_entry(entry, max_bytes=10000) == camera.content
        with pytest.raises(ValueError, match="unavailable"):
            cache.resolve_session_entry(result["artifact_id"], workspace_id="other", session_id="s", max_bytes=10000)
        assert camera.closes == 0
        assert "base64" not in str(result) and "data" not in result
        assert {r.action.kind for r in human.requests} == {"device.read"}
        assert len(human.requests) == 1
    finally:
        await registry.preview_broker.release("cam", "frame", viewer_id="other-client")
    assert camera.closes == 1


@pytest.mark.asyncio
async def test_existing_filename_refuses_before_camera_or_consent(snapshot_runtime):
    registry, _, camera, workspace, human, gate = snapshot_runtime
    destination = workspace / "existing.jpg"
    destination.write_bytes(b"original")
    result = await HardwareSnapshot(registry, lambda: gate).capture("cam", "frame", str(destination))
    assert not result["ok"] and result["failure_code"] == "file_exists"
    assert not result["captured"] and not camera.grabs and not human.requests
    assert destination.read_bytes() == b"original"


@pytest.mark.asyncio
async def test_denied_observation_never_captures(snapshot_runtime):
    registry, _, camera, _, human, gate = snapshot_runtime
    human.decision = ApprovalDecision.DENY
    result = await HardwareSnapshot(registry, lambda: gate).capture("cam", "frame", "denied.jpg")
    assert not result["ok"] and result["failure_code"] == "approval_denied"
    assert not result["captured"] and not camera.grabs


@pytest.mark.asyncio
async def test_invalid_encoded_frame_releases_owned_viewer(snapshot_runtime):
    registry, cache, camera, workspace, _, gate = snapshot_runtime
    camera.content = b"not an image"
    result = await HardwareSnapshot(registry, lambda: gate).capture("cam", "frame", "bad.jpg")
    assert not result["ok"] and result["captured"] and result["side_effect_state"] == "none"
    assert not (workspace / "bad.jpg").exists() and not cache.list_entries()
    assert camera.closes == 1


@pytest.mark.asyncio
async def test_publication_rechecks_parent_and_refuses_overwrite(snapshot_runtime):
    _, _, _, workspace, _, gate = snapshot_runtime
    parent = workspace / "images"
    parent.mkdir()
    destination = resolve_destination(str(parent / "photo.jpg"))
    await authorize_destination(destination, gate)
    parent.rename(workspace / "moved")
    parent.mkdir()
    with pytest.raises(BinaryExportError) as error:
        await publish_binary(destination, b"image")
    assert error.value.code == "path_changed" and error.value.side_effect_state == "none"
    assert not (parent / "photo.jpg").exists()


@pytest.mark.asyncio
async def test_publication_target_race_preserves_original(snapshot_runtime):
    _, _, _, workspace, _, gate = snapshot_runtime
    destination = resolve_destination("race.jpg")
    await authorize_destination(destination, gate)
    target = workspace / "race.jpg"
    target.write_bytes(b"original")
    with pytest.raises(BinaryExportError) as error:
        await publish_binary(destination, b"new")
    assert error.value.code == "file_exists" and target.read_bytes() == b"original"
    assert not list(workspace.glob(".leapflow-export-*"))


@pytest.mark.asyncio
async def test_export_gate_exception_fails_closed(snapshot_runtime):
    _, _, _, workspace, _, _ = snapshot_runtime
    class Broken:
        async def evaluate(self, descriptor):
            raise RuntimeError("broken")
    token = set_tool_context(ToolExecutionContext.from_strings(
        workspace_root=str(workspace), session_id="s", orchestrator=Broken()))
    try:
        with pytest.raises(BinaryExportError) as error:
            await authorize_destination(resolve_destination("broken.jpg"), Broken())
        assert error.value.code == "approval_unavailable"
        assert not (workspace / "broken.jpg").exists()
    finally:
        reset_tool_context(token)


@pytest.mark.asyncio
async def test_cleanup_failure_preserves_published_file(snapshot_runtime, monkeypatch):
    from leapflow.tools import binary_export
    _, _, _, workspace, _, gate = snapshot_runtime
    destination = resolve_destination("saved.jpg")
    await authorize_destination(destination, gate)
    original = os.unlink
    def refuse_temporary(path, *args, **kwargs):
        if str(path).startswith(".leapflow-export-"):
            raise PermissionError("cannot remove staging file")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(binary_export.os, "unlink", refuse_temporary)
    result = await publish_binary(destination, b"saved")
    assert result["side_effect_state"] == "committed" and result["cleanup_failed"]
    assert (workspace / "saved.jpg").read_bytes() == b"saved"


@pytest.mark.asyncio
async def test_export_cancellation_settles_worker_and_reports_saved_state(snapshot_runtime, monkeypatch):
    import threading
    from leapflow.tools import binary_export
    from leapflow.tools.execution_context import take_cancellation_notes
    _, _, _, workspace, _, gate = snapshot_runtime
    destination = resolve_destination("cancel.jpg")
    await authorize_destination(destination, gate)
    entered, release = threading.Event(), threading.Event()
    original = binary_export._publish
    def delayed(target, content):
        entered.set()
        release.wait(2)
        return original(target, content)
    monkeypatch.setattr(binary_export, "_publish", delayed)
    notes = []
    async def execute():
        try:
            await publish_binary(destination, b"saved")
        except asyncio.CancelledError:
            notes.extend(take_cancellation_notes())
            raise
    task = asyncio.create_task(execute())
    await asyncio.to_thread(entered.wait, 2)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done(), "Repeated cancellation must not abandon a live publication worker"
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (workspace / "cancel.jpg").read_bytes() == b"saved"
    assert any("committed" in note for note in notes)


@pytest.mark.asyncio
async def test_post_publication_sync_failure_reports_saved_path(snapshot_runtime, monkeypatch):
    import stat
    from leapflow.tools import binary_export
    registry, _, _, workspace, _, gate = snapshot_runtime
    original = os.fsync
    def refuse_directory(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("directory durability unavailable")
        return original(fd)
    monkeypatch.setattr(binary_export.os, "fsync", refuse_directory)
    result = await HardwareSnapshot(registry, lambda: gate).capture("cam", "frame", "retained.jpg")
    assert not result["ok"] and result["side_effect_state"] == "committed"
    assert result["path"] == str(workspace / "retained.jpg")
    with Image.open(result["path"]) as image:
        image.load()
        assert image.size == (4, 2)
    assert not result["retryable"]


@pytest.mark.asyncio
async def test_export_denial_before_capture_uses_real_orchestrator(snapshot_runtime, tmp_path):
    registry, _, camera, workspace, human, gate = snapshot_runtime
    human.decision = ApprovalDecision.DENY
    outside = tmp_path / "outside.jpg"
    result = await HardwareSnapshot(registry, lambda: gate).capture("cam", "frame", str(outside))
    assert not result["ok"] and result["side_effect_state"] == "none"
    assert result["failure_code"] in {"workspace_access_denied", "approval_denied"}
    assert human.requests and human.requests[0].action.kind in {"workspace.escape", "file.write"}
    assert not camera.grabs and not outside.exists() and not (workspace / "outside.jpg").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_cancelled_retention_settles_worker_and_keeps_cancellation(snapshot_runtime, monkeypatch, failed):
    import threading
    from leapflow.hardware.snapshot import _retain_frame
    from leapflow.learning.media_source import MediaImportLimits
    from leapflow.config import get_settings
    from leapflow.tools.execution_context import current_tool_context
    _, cache, camera, _, _, _ = snapshot_runtime
    entered, release = threading.Event(), threading.Event()
    original = cache.persist_session_content
    def delayed(*args, **kwargs):
        entered.set()
        release.wait(2)
        if failed:
            raise OSError("retention disk failed")
        return original(*args, **kwargs)
    monkeypatch.setattr(cache, "persist_session_content", delayed)
    frame = await camera.read_frame("frame")
    task = asyncio.create_task(_retain_frame(cache, frame, current_tool_context(),
        MediaImportLimits.from_settings(get_settings()), ".jpg"))
    assert await asyncio.to_thread(entered.wait, 2)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not cache.list_entries()
