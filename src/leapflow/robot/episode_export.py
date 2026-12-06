# Copyright (c) Alibaba, Inc. and its affiliates.
"""Episode export: physical trajectories to standard training formats.

Exports recorded PhysicalTrajectory / PhysicalEpisode data to the standard
Parquet + MP4 layout used by offline imitation learning pipelines (the same
layout LeapRobot's absorbed policy loader expects).  Training itself is out
of scope — LeapFlow records and exports; a separate offline pipeline trains.

pyarrow and opencv are *optional* dependencies.  When unavailable, export
falls back to JSON + individual frame files and logs a degradation warning.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from leapflow.hardware.skills.episode_dataset import EpisodeQuality, RecordedEpisode

from leapflow.domain.events import RecordScope
from leapflow.domain.skill_types import SkillInvocation, SkillOutcomeEvidence
from leapflow.domain.task import TaskSpec
from leapflow.security.actions import ActionDescriptor, ActionEffect, ActionKind
from leapflow.security.orchestrator import ApprovalResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency probing
# ---------------------------------------------------------------------------

_PYARROW_AVAILABLE = False
try:
    import pyarrow as pa  # noqa: F401
    import pyarrow.parquet as pq  # noqa: F401

    _PYARROW_AVAILABLE = True
except ImportError:
    pa = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]

_CV2_AVAILABLE = False
try:
    import cv2  # noqa: F401

    _CV2_AVAILABLE = True
except ImportError:
    cv2 = None  # type: ignore[assignment]

_NUMPY_AVAILABLE = False
try:
    import numpy as np  # noqa: F401

    _NUMPY_AVAILABLE = True
except ImportError:
    np = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# EpisodeExporter
# ---------------------------------------------------------------------------


@runtime_checkable
class ExportApproval(Protocol):
    async def evaluate(self, action: ActionDescriptor) -> ApprovalResult: ...


class EpisodeExporter:
    """Exports physical episodes to Parquet (state/action) + MP4 (frames).

    Directory layout::

        export_dir/
            meta/info.json              # schema, fps, features
            meta/episodes.parquet       # per-episode metadata (or .json)
            data/episode_NNN.parquet    # per-step state/action rows (or .json)
            videos/episode_NNN/{cam}.mp4 # camera frames (or raw frames/)

    When ``pyarrow`` is not installed, ``.parquet`` files are replaced with
    ``.json`` and a warning is logged.  When ``opencv-python`` is not
    installed, MP4 encoding is skipped and raw frame references are
    preserved.
    """

    def __init__(self, export_dir: str | Path, *, fps: float = 30.0) -> None:
        self._export_dir = Path(export_dir)
        self._fps = max(1.0, float(fps))
        self._episodes_exported = 0

    @property
    def export_dir(self) -> Path:
        return self._export_dir

    @property
    def episodes_exported(self) -> int:
        return self._episodes_exported

    # -- Public API -----------------------------------------------------------

    async def export_episode(self, episode: Any) -> dict[str, Any]:
        """Export one :class:`PhysicalEpisode`.

        Returns a summary dict: ``{episode_id, files_written, format, ...}``.
        """
        episode_id: str = getattr(episode, "episode_id", "unknown")
        trajectory = getattr(episode, "trajectory", None)
        task: str = getattr(episode, "task", "")
        success: bool = getattr(episode, "success", False)
        started_at: float = getattr(episode, "started_at", 0.0)
        ended_at: float = getattr(episode, "ended_at", 0.0)

        steps: tuple[Any, ...] = ()
        if trajectory is not None:
            steps = getattr(trajectory, "steps", ())

        files_written: list[str] = []

        # 1. State/action Parquet (or JSON).
        data_dir = self._export_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        if _PYARROW_AVAILABLE:
            parquet_path = data_dir / f"episode_{episode_id}.parquet"
            self._write_state_action_parquet(steps, parquet_path)
            files_written.append(str(parquet_path))
        else:
            json_path = data_dir / f"episode_{episode_id}.json"
            self._write_state_action_json(steps, json_path)
            files_written.append(str(json_path))
            logger.warning(
                "pyarrow not available; exported episode %s as JSON instead of Parquet.",
                episode_id,
            )

        # 2. Camera frames → MP4 (or raw frame references).
        camera_ids = self._collect_camera_ids(steps)
        for camera_id in camera_ids:
            video_dir = self._export_dir / "videos" / f"episode_{episode_id}"
            video_dir.mkdir(parents=True, exist_ok=True)
            if _CV2_AVAILABLE and _NUMPY_AVAILABLE:
                mp4_path = video_dir / f"{camera_id}.mp4"
                self._write_frames_mp4(steps, camera_id, mp4_path)
                files_written.append(str(mp4_path))
            else:
                refs_path = video_dir / f"{camera_id}_refs.json"
                self._write_frame_refs_json(steps, camera_id, refs_path)
                files_written.append(str(refs_path))
                logger.warning(
                    "opencv/numpy not available; wrote frame references for %s/%s.",
                    episode_id, camera_id,
                )

        # 3. Episode metadata → episodes manifest.
        meta_dir = self._export_dir / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        ep_meta = {
            "episode_id": episode_id,
            "task": task,
            "success": success,
            "started_at": started_at,
            "ended_at": ended_at,
            "step_count": len(steps),
            "fps": self._fps,
        }
        self._append_episode_manifest(meta_dir, ep_meta)

        # 4. Info JSON.
        self._write_info_json(
            meta_dir,
            episode_id=episode_id,
            step_count=len(steps),
            camera_ids=camera_ids,
        )

        self._episodes_exported += 1
        return {
            "episode_id": episode_id,
            "files_written": files_written,
            "format": "parquet" if _PYARROW_AVAILABLE else "json",
            "step_count": len(steps),
        }

    async def export_trajectory(
        self,
        trajectory: Any,
        *,
        task: str = "",
    ) -> dict[str, Any]:
        """Export a raw :class:`PhysicalTrajectory` (demonstration without outcome).

        Wraps the trajectory in a minimal episode-like structure and delegates
        to :meth:`export_episode`.
        """
        trajectory_id: str = getattr(trajectory, "trajectory_id", "unknown")

        class _MinimalEpisode:
            """Lightweight shim so export_episode can consume a raw trajectory."""

            def __init__(self, traj: Any, task_: str) -> None:
                self.episode_id = trajectory_id
                self.trajectory = traj
                self.task = task_
                self.success = False
                self.started_at = getattr(traj, "started_at", 0.0)
                self.ended_at = getattr(traj, "ended_at", 0.0)

        shim = _MinimalEpisode(trajectory, task)
        return await self.export_episode(shim)

    async def export_task_sample(self, invocation: SkillInvocation, *, scope: RecordScope,
                                 approval: ExportApproval | None, max_bytes: int = 16777216) -> dict[str, Any]:
        """Explicit local semantic export; media handles remain logical, not copied."""
        if scope != invocation.scope or not invocation.task_contract_json:
            return self._export_failure("ownership", "Export requires this caller's frozen task contract")
        task = TaskSpec.parse(invocation.task_contract_json)
        payload = {"schema_version": "leapflow.dataset.v1", "sample_family": "semantic_teaching_sample",
            "task": json.loads(task.canonical_bytes()), "task_digest": invocation.task_digest,
            "document_digest": invocation.document_digest,
            "source_hashes": [source.sha256 for source in task.sources],
            "split_groups": ["source:" + source.sha256 for source in task.sources],
            "observation_time_basis": "source_pts_seconds", "action_labels": None, "reward": None,
            "outcome": "unassessed", "reference_media": "logical_handles_only",
            "usage": "local_review_only; no publication or training permission implied",
            "target_conformance": {"lerobot_v3": "unassessed", "rlds": "unassessed"}}
        return await self._export_neutral(payload, scope=scope, approval=approval, max_bytes=max_bytes)

    async def export_recorded_episode(self, episode: RecordedEpisode, *, invocation: SkillInvocation,
                                      outcome: SkillOutcomeEvidence | None, scope: RecordScope,
                                      quality: EpisodeQuality, approval: ExportApproval | None,
                                      max_bytes: int = 16777216) -> dict[str, Any]:
        """Join existing native episode/run IDs offline, without node or recorder changes."""
        from leapflow.hardware.skills.episode_dataset import neutral_episode

        if scope != invocation.scope or not invocation.task_contract_json:
            return self._export_failure("ownership", "Export requires this caller's frozen task contract")
        if outcome is not None and outcome.invocation != invocation:
            return self._export_failure("ownership", "Outcome does not belong to the exported invocation")
        try:
            payload = neutral_episode(episode, quality=quality)
        except (ValueError, TypeError, KeyError):
            return self._export_failure("invalid_episode", "Recorded data is malformed; inspect its native source without export")
        associations = tuple(item for item in outcome.task_runs if item.run_id == episode.episode_id) if outcome else ()
        if not associations:
            return self._export_failure("missing_task_join", "No host-owned task/run association for this episode")
        task = TaskSpec.parse(invocation.task_contract_json)
        payload.update({"task": json.loads(task.canonical_bytes()), "task_digest": invocation.task_digest,
            "document_digest": invocation.document_digest, "invocation_id": invocation.invocation_id,
            "subtask_ids": sorted({item.subtask_id for item in associations}),
            "execution_ids": sorted({item.execution_id for item in associations}),
            "outcome": {"terminal_status": outcome.terminal_status, "task_status": outcome.task_status,
                        "verified_success": outcome.verified_success,
                        "verification": ["native_measured" if item.basis == "native_measured" else item.basis
                                         for item in outcome.postconditions]},
            "outcome_digest": hashlib.sha256(json.dumps(outcome.to_dict(), sort_keys=True).encode()).hexdigest(),
            "positive_control_training_eligible": False,
            "qualification": {"run_join": "host_identity_join_not_native_byte_attestation",
                "control_training": "requires native data integrity, channel declarations, action timing and task proof review"},
            "usage": "local_review_only; eligibility does not grant training or publication permission"})
        return await self._export_neutral(payload, scope=scope, approval=approval, max_bytes=max_bytes)

    @staticmethod
    def _export_failure(code: str, message: str) -> dict[str, Any]:
        return {"ok": False, "failure_code": code, "error": message, "side_effect_state": "none"}

    async def _export_neutral(self, payload: dict[str, Any], *, scope: RecordScope,
                              approval: ExportApproval | None, max_bytes: int) -> dict[str, Any]:
        if not all((scope.profile_id, scope.workspace_id, scope.session_id)):
            return self._export_failure("ownership", "Export requires an explicit caller scope")
        try:
            content = (json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()
        except (ValueError, TypeError):
            return self._export_failure("invalid_sample", "Sample contains invalid values; no data was written")
        if max_bytes <= 0 or len(content) > max_bytes:
            return self._export_failure("export_budget", "Export exceeds its byte budget")
        if not isinstance(approval, ExportApproval):
            return self._export_failure("approval_unavailable", "Local export requires the ordinary approval orchestrator")
        digest = hashlib.sha256(content).hexdigest()
        destination = self._export_dir.resolve() / (digest + ".json")
        action = ActionDescriptor(kind=ActionKind.FILE_WRITE.value, effect=ActionEffect.WRITE.value,
            summary="Export a private neutral task sample locally",
            detail="Write task semantics and quality/provenance metadata locally. No private media is copied; "
                   "retention does not authorize publication, model egress or training.",
            resource=str(destination), session_id=scope.session_id,
            metadata={"platform": "task_dataset_export", "sensitivity_category": "cache_sensitive",
                      "scope": {"profile_id": scope.profile_id, "workspace_id": scope.workspace_id,
                                "session_id": scope.session_id}, "sha256": digest, "bytes": len(content), "syncable": False,
                      "retention_only": True})
        try:
            result = await approval.evaluate(action)
        except (ValueError, RuntimeError, OSError, TypeError):
            return self._export_failure("approval_unavailable", "Export approval failed; no data was written")
        if not isinstance(result, ApprovalResult) or result.action != action or not result.approved:
            return self._export_failure("approval_denied", getattr(result, "denial_message", "Export was not approved"))
        try:
            write = asyncio.create_task(asyncio.to_thread(self._write_neutral, destination, content))
            try:
                await asyncio.shield(write)
            except asyncio.CancelledError:
                while not write.done():
                    try:
                        await asyncio.shield(write)
                    except asyncio.CancelledError:
                        continue
                write.result()
                raise
        except OSError:
            return {"ok": False, "failure_code": "export_write", "error": "Local export write failed; inspect the destination",
                    "side_effect_state": "unknown"}
        self._episodes_exported += 1
        return {"ok": True, "format": "neutral_json", "sha256": digest, "files_written": [str(destination)],
                "sample_family": payload["sample_family"], "side_effect_state": "committed",
                "target_conformance": payload["target_conformance"]}

    @staticmethod
    def _write_neutral(path: Path, content: bytes) -> None:
        import os

        import uuid

        directory = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
        temporary = ".export-" + uuid.uuid4().hex + ".tmp"
        try:
            for component in path.parent.parts[1:]:
                try:
                    child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                except FileNotFoundError:
                    os.mkdir(component, 0o700, dir_fd=directory)
                    os.fsync(directory)
                    child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                os.close(directory)
                directory = child
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
            try:
                with os.fdopen(fd, "wb") as handle:
                    os.fchmod(handle.fileno(), 0o600)
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
                try:
                    os.link(temporary, path.name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
                except FileExistsError:
                    fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
                    with os.fdopen(fd, "rb") as handle:
                        if handle.read(len(content) + 1) != content:
                            raise OSError("Existing export differs from digest-bound bytes")
            finally:
                os.unlink(temporary, dir_fd=directory)
                os.fsync(directory)
        finally:
            os.close(directory)

    # -- Internal: Parquet / JSON writers -------------------------------------

    def _write_state_action_parquet(
        self,
        steps: tuple[Any, ...] | list[Any],
        path: Path,
    ) -> None:
        """Write per-step joint positions/velocities/gripper/actions to Parquet."""
        if not _PYARROW_AVAILABLE or not steps:
            return

        timestamps: list[float] = []
        sequences: list[int] = []
        action_sources: list[str] = []
        gripper_states: list[float | None] = []
        joint_positions_list: list[str] = []
        joint_velocities_list: list[str] = []

        for step in steps:
            timestamps.append(float(getattr(step, "timestamp", 0.0)))
            sequences.append(int(getattr(step, "sequence", 0)))
            action_sources.append(str(getattr(step, "action_source", "")))
            gripper_states.append(getattr(step, "gripper_state", None))
            positions = dict(getattr(step, "joint_positions", {}))
            velocities = dict(getattr(step, "joint_velocities", {}))
            joint_positions_list.append(json.dumps(positions, ensure_ascii=False))
            joint_velocities_list.append(json.dumps(velocities, ensure_ascii=False))

        table = pa.table({
            "timestamp": pa.array(timestamps, type=pa.float64()),
            "sequence": pa.array(sequences, type=pa.int32()),
            "action_source": pa.array(action_sources, type=pa.string()),
            "gripper_state": pa.array(
                [g if g is not None else float("nan") for g in gripper_states],
                type=pa.float64(),
            ),
            "joint_positions": pa.array(joint_positions_list, type=pa.string()),
            "joint_velocities": pa.array(joint_velocities_list, type=pa.string()),
        })
        pq.write_table(table, str(path))

    def _write_state_action_json(
        self,
        steps: tuple[Any, ...] | list[Any],
        path: Path,
    ) -> None:
        """Fallback: write step data as JSON when pyarrow is unavailable."""
        rows: list[dict[str, Any]] = []
        for step in steps:
            to_dict_fn = getattr(step, "to_dict", None)
            rows.append(to_dict_fn() if callable(to_dict_fn) else {"raw": str(step)})
        path.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

    def _write_frames_mp4(
        self,
        steps: tuple[Any, ...] | list[Any],
        camera_id: str,
        path: Path,
    ) -> None:
        """Encode a camera's frame sequence to MP4 (best-effort).

        Frames are expected to be file paths (as per PhysicalTrajectoryStep
        convention: camera_frames stores references, not inline bytes).
        Reads each frame from disk, encodes to MP4.
        """
        if not _CV2_AVAILABLE or not _NUMPY_AVAILABLE:
            return

        writer = None
        try:
            for step in steps:
                camera_frames = dict(getattr(step, "camera_frames", {}))
                frame_ref = camera_frames.get(camera_id)
                if not frame_ref:
                    continue
                frame_path = Path(frame_ref)
                if not frame_path.exists():
                    continue

                img = cv2.imread(str(frame_path))
                if img is None:
                    continue

                if writer is None:
                    h, w = img.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(path), fourcc, self._fps, (w, h))

                writer.write(img)
        except Exception as exc:  # noqa: BLE001
            logger.warning("MP4 encoding failed for %s: %s", camera_id, exc)
        finally:
            if writer is not None:
                writer.release()

    def _write_frame_refs_json(
        self,
        steps: tuple[Any, ...] | list[Any],
        camera_id: str,
        path: Path,
    ) -> None:
        """Fallback: write frame references as JSON."""
        refs: list[dict[str, Any]] = []
        for idx, step in enumerate(steps):
            camera_frames = dict(getattr(step, "camera_frames", {}))
            frame_ref = camera_frames.get(camera_id)
            if frame_ref:
                refs.append({
                    "sequence": idx,
                    "timestamp": float(getattr(step, "timestamp", 0.0)),
                    "frame_ref": str(frame_ref),
                })
        path.write_text(
            json.dumps(refs, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _write_info_json(
        self,
        meta_dir: Path,
        *,
        episode_id: str,
        step_count: int,
        camera_ids: list[str],
    ) -> None:
        """Write the info.json schema descriptor."""
        info = {
            "fps": self._fps,
            "format_version": 1,
            "last_episode_id": episode_id,
            "last_step_count": step_count,
            "camera_ids": camera_ids,
            "features": {
                "timestamp": "float64",
                "sequence": "int32",
                "action_source": "string",
                "gripper_state": "float64",
                "joint_positions": "json_string",
                "joint_velocities": "json_string",
            },
            "data_format": "parquet" if _PYARROW_AVAILABLE else "json",
            "video_format": "mp4" if _CV2_AVAILABLE else "frame_refs",
        }
        info_path = meta_dir / "info.json"
        info_path.write_text(
            json.dumps(info, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _append_episode_manifest(
        self,
        meta_dir: Path,
        ep_meta: dict[str, Any],
    ) -> None:
        """Append an episode entry to the manifest file.

        Uses JSON lines for simplicity and append-friendliness.  A Parquet
        manifest can be built as a post-processing step.
        """
        manifest_path = meta_dir / "episodes.jsonl"
        with manifest_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ep_meta, ensure_ascii=False) + "\n")

    # -- Helpers --------------------------------------------------------------

    @staticmethod
    def _collect_camera_ids(steps: tuple[Any, ...] | list[Any]) -> list[str]:
        """Collect unique camera ids across all steps."""
        seen: set[str] = set()
        ordered: list[str] = []
        for step in steps:
            camera_frames = getattr(step, "camera_frames", {})
            for cam_id in camera_frames:
                if cam_id not in seen:
                    seen.add(cam_id)
                    ordered.append(cam_id)
        return ordered


__all__ = [
    "EpisodeExporter",
]
