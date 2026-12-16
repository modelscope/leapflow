# Copyright (c) Alibaba, Inc. and its affiliates.
"""The concrete ``SkillContext``: the only surface a node skill can reach.

``SkillRuntime`` builds one ``RunContext`` per plan or run. Motion is built
eagerly (every skill reads the arm); perception, the grasp planner, target
vision, and policy streaming are built on first use, so a skill that never
looks at the camera never fails on a camera problem, and the failure a skill
that does look sees is a typed ``SkillError`` naming what the workcell lacks.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Sequence

from leapflow.hardware.model_contract import ModelService
from leapflow.hardware.skills.admission import RunAdmission
from leapflow.hardware.skills.frames import FrameGraph
from leapflow.hardware.skills.motion import GovernedMotion
from leapflow.hardware.skills.perception import PerceptionSettings, WorkcellScene
from leapflow.hardware.skills.ports import GraspPlanner
from leapflow.hardware.skills.planning import CalculationPort, PlanningSettings
from leapflow.hardware.skills.protocol import (
    FAILURE_DEVICE_FAULT,
    FAILURE_SKILL_UNAVAILABLE,
    FAILURE_WRITE_REFUSED,
    SkillError,
    SkillPlan,
)
from leapflow.hardware.skills.policy_binding import PolicySettings
from leapflow.hardware.skills.policy_stream import WorkcellPolicies
from leapflow.hardware.skills.scene_memory import SceneCapture, SceneMemory
from leapflow.hardware.skills.vision import WorkcellVision
from leapflow.hardware.skills.workcell import WorkcellSpec


class _SceneSensing:
    """``GraspSensing`` over a context's scene, built only when a planner looks."""

    def __init__(self, scene: Callable[[], WorkcellScene]) -> None:
        self._scene = scene

    async def capture(self, role: str = "camera") -> SceneCapture:
        return await self._scene().capture(role)

    async def model(self, name: str, task: str) -> ModelService:
        return await self._scene().model(name, task)


class RunContext:
    """One plan's or run's view of its workcell. Satisfies ``SkillContext``."""

    def __init__(
        self,
        *,
        registry: Any,
        spec: WorkcellSpec,
        frames: FrameGraph,
        motion: GovernedMotion,
        limits: Mapping[str, float],
        cancel: asyncio.Event,
        memory: SceneMemory,
        planner: Callable[[Any], GraspPlanner],
        recording: Callable[[], bool] = lambda: False,
        admission: RunAdmission | None = None,
        run_id: str = "",
        node_session_id: str = "",
        plan: SkillPlan | None = None,
        calculations: CalculationPort | None = None,
        planning_settings: PlanningSettings | None = None,
        planning_deadline: float = float("inf"),
        planning_basis: Callable[[], Awaitable[Mapping[str, Any]]] | None = None,
        episode_directory: Path | None = None,
    ) -> None:
        self._episode_directory = episode_directory
        self._clips: Any = None
        self._calculations = calculations
        self._planning_basis = planning_basis
        self._planning_settings = planning_settings or PlanningSettings()
        self._planning_deadline = planning_deadline
        self._registry = registry
        self._spec = spec
        self._frames = frames
        self._motion = motion
        self._limits = dict(limits)
        self._cancel = cancel
        self._memory = memory
        self._planner = planner
        self._recording = recording
        self._admission = admission
        self._run_id = run_id
        self._node_session_id = node_session_id
        self._plan = plan
        self._acquisition_sources: list[Any] = []
        self._effect_tasks: list[asyncio.Task[Any]] = []
        self._grasp_planner: GraspPlanner | None = None
        self._scene: WorkcellScene | None = None
        self._visions: dict[str, WorkcellVision] = {}
        self._policies: WorkcellPolicies | None = None
        self._grasp_verification: Any = None
        self._survey: Any = None
        self._calibration: Any = None
        self._bridge: Any = None
        self._frame_lifecycle: Any = None
        self._committed = False
        self.evidence: dict[str, Any] = {}

    @property
    def workcell(self) -> WorkcellSpec:
        return self._spec

    @property
    def frames(self) -> FrameGraph:
        return self._frames

    @property
    def motion(self) -> GovernedMotion:
        return self._motion

    @property
    def calculations(self) -> CalculationPort:
        if self._calculations is None:
            raise SkillError(FAILURE_SKILL_UNAVAILABLE, "bounded planning workers are not installed")
        return self._calculations

    async def planning_basis(self) -> Mapping[str, Any]:
        if self._planning_basis is None:
            raise SkillError(FAILURE_SKILL_UNAVAILABLE, "owner planning basis is not installed")
        return await self._planning_basis()

    @property
    def planning_settings(self) -> PlanningSettings:
        return self._planning_settings

    @property
    def planning_deadline(self) -> float:
        return self._planning_deadline

    @property
    def limits(self) -> Mapping[str, float]:
        return dict(self._limits)

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def recording(self) -> bool:
        return self._recording()

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def committed(self) -> bool:
        """Whether the run persisted a lasting effect that is not a motion (a calibration)."""
        return self._committed

    @property
    def scene(self) -> WorkcellScene:
        if self._scene is None:
            try:
                settings = PerceptionSettings.from_mapping(self._spec.perception)
            except ValueError as exc:
                raise SkillError(FAILURE_SKILL_UNAVAILABLE, f"perception: {exc}") from exc
            self._scene = WorkcellScene(
                registry=self._registry,
                spec=self._spec,
                frames=self._frames,
                motion=self._motion,
                memory=self._memory,
                settings=settings,
                note=self.note,
            )
        return self._scene

    @property
    def clips(self) -> Any:
        if self._clips is None:
            from leapflow.hardware.skills.clips import WorkcellClips

            async def capture(role: str, bound: float) -> Any:
                return await self.camera_vision(role).capture_metric(after_monotonic=bound)

            self._clips = WorkcellClips(
                self._spec, capture, directory=self._episode_directory,
                deadline=self._planning_deadline,
            )
        return self._clips

    @property
    def grasp_planner(self) -> GraspPlanner:
        if self._grasp_planner is None:
            self._grasp_planner = self._planner(_SceneSensing(lambda: self.scene))
        return self._grasp_planner

    @property
    def vision(self) -> WorkcellVision:
        return self.camera_vision()

    def camera_vision(self, role: str = "camera") -> WorkcellVision:
        """Lazily resolve the exact camera role without borrowing another mount."""
        if role not in self._visions:
            self._visions[role] = WorkcellVision.for_workcell(self._registry, self._spec, role=role)
        return self._visions[role]

    @property
    def survey(self) -> Any:
        if self._survey is None:
            from leapflow.hardware.skills.survey import WorkcellSurvey
            self._survey = WorkcellSurvey(self)
        return self._survey

    @property
    def grasp_verification(self) -> Any:
        if self._grasp_verification is None:
            from leapflow.hardware.skills.grasp_verification import WorkcellGraspVerification
            self._grasp_verification = WorkcellGraspVerification(self, self._registry)
        return self._grasp_verification

    @property
    def calibration(self) -> Any:
        if self._calibration is None:
            from leapflow.hardware.calibration.collection import WorkcellCalibration
            self._calibration = WorkcellCalibration(self, self._registry, node_session_id=self._node_session_id)
        return self._calibration

    @property
    def bridge(self) -> Any:
        if self._bridge is None:
            from leapflow.hardware.calibration.bridge_port import WorkcellBridge
            self._bridge = WorkcellBridge(self.calibration)
        return self._bridge

    @property
    def frame_lifecycle(self) -> Any:
        if self._frame_lifecycle is None:
            from leapflow.hardware.calibration.frame_lifecycle import WorkcellFrameLifecycle
            self._frame_lifecycle = WorkcellFrameLifecycle(self, self._registry)
        return self._frame_lifecycle

    @property
    def policies(self) -> WorkcellPolicies:
        if self._policies is None:
            try:
                settings = PolicySettings.from_mapping(self._spec.policy)
            except ValueError as exc:
                raise SkillError(FAILURE_SKILL_UNAVAILABLE, f"policy: {exc}") from exc
            self._policies = WorkcellPolicies(
                registry=self._registry,
                spec=self._spec,
                frames=self._frames,
                motion=self._motion,
                settings=settings,
                note=self.note,
            )
        return self._policies

    async def read(self, role: str, channel_ids: Sequence[str]) -> Mapping[str, Any]:
        device_id = self._spec.role(role)
        if not device_id:
            raise SkillError(FAILURE_SKILL_UNAVAILABLE, f"this workcell binds no {role}")
        batch = await self._registry.read_batch(device_id, tuple(channel_ids))
        try:
            for reading in batch.readings:
                self.note("runtime_observations", reading.to_dict())
        except Exception:  # noqa: BLE001 - optional feedback cannot fail a read
            pass
        return {reading.channel_id: reading.value for reading in batch.readings}

    def recorded_observations(
        self, source: Any, *, profile: Any, ttl_s: float, quota_bytes: int,
    ) -> Any:
        """Owner-only acquisition binding; plan/read contexts cannot persist raw captures."""
        from leapflow.hardware.calibration.evidence import AcquisitionBinding, RecordedObservationSource
        from leapflow.hardware.calibration.generations import _json

        if self._admission is None or self._plan is None or not self._run_id or not self._node_session_id:
            raise SkillError(FAILURE_WRITE_REFUSED, "private acquisition requires an admitted exact skill run")
        store = getattr(self._registry, "calibration_evidence", None)
        if store is None:
            raise SkillError(FAILURE_SKILL_UNAVAILABLE, "private acquisition requires the instrument database and evidence cache")
        binding = AcquisitionBinding(self._spec.workcell_id, self._run_id, self._node_session_id,
                                     _json(self._plan.to_dict()), self._admission)

        def committed(summary: dict[str, Any]) -> None:
            self._committed = True
            self.evidence.setdefault("acquisitions", []).append(summary)

        recorded = RecordedObservationSource(source, store, profile=profile, binding=binding,
                                             ttl_s=ttl_s, quota_bytes=quota_bytes, on_commit=committed)
        self._acquisition_sources.append(recorded)
        return recorded

    async def record_reference(self, evidence_ids: Sequence[str], results: Sequence[Mapping[str, Any]], *, profile: Any) -> Mapping[str, Any]:
        """Persist a task-local reference only under this exact admitted run."""
        from leapflow.hardware.calibration.evidence import AcquisitionBinding, _settle_tasks
        from leapflow.hardware.calibration.generations import _json
        from leapflow.hardware.skills.protocol import SIDE_EFFECT_UNKNOWN

        if self._admission is None or self._plan is None or not self._run_id or not self._node_session_id:
            raise SkillError(FAILURE_WRITE_REFUSED, "reference persistence requires an admitted exact skill run")
        store = self._registry.calibration_evidence
        if store is None:
            raise SkillError(FAILURE_SKILL_UNAVAILABLE, "reference persistence requires the instrument evidence store")
        binding = AcquisitionBinding(self._spec.workcell_id, self._run_id, self._node_session_id,
                                     _json(self._plan.to_dict()), self._admission)

        def committed(summary: dict[str, Any]) -> None:
            self._committed = True
            self.evidence.setdefault("references", []).append(summary)

        task = store.start_reference(evidence_ids, results, profile=profile, binding=binding, on_commit=committed)
        self._effect_tasks.append(task)
        cancelled = False
        try:
            await _settle_tasks((task,))
        except asyncio.CancelledError:
            cancelled = True
        try:
            summary = task.result()
        except Exception as exc:
            raise SkillError(FAILURE_DEVICE_FAULT, "reference persistence failed; inspect committed digests before a new run",
                             side_effect_state=SIDE_EFFECT_UNKNOWN) from exc
        if cancelled:
            raise asyncio.CancelledError
        return summary

    async def model_transaction(self, operation: Callable[[], Any], *, publish: Callable[[Any], None],
                                preflight: Callable[[], Awaitable[None]] | None = None) -> Any:
        """Settle an exact admitted non-motion effect while retaining all owner resources."""
        from leapflow.hardware.calibration.evidence import AcquisitionBinding
        from leapflow.hardware.calibration.generations import _json
        from leapflow.hardware.skills.protocol import FAILURE_STOPPED, SIDE_EFFECT_UNKNOWN

        if self._admission is None or self._plan is None or not self._run_id or not self._node_session_id:
            raise SkillError(FAILURE_WRITE_REFUSED, "model transaction requires an admitted exact skill run")
        if self.cancelled:
            raise SkillError(FAILURE_STOPPED, "model transaction stopped before reservation")
        sessions = getattr(self._registry, "node_sessions", None)
        if sessions is None:
            raise SkillError(FAILURE_SKILL_UNAVAILABLE, "model transaction requires the existing node session owner")
        binding = AcquisitionBinding(self._spec.workcell_id, self._run_id, self._node_session_id,
                                     _json(self._plan.to_dict()), self._admission)
        started = False

        def dispatch() -> Any:
            nonlocal started
            started = True
            return operation()

        def settled(result: Any) -> None:
            # Mark persistence before projection. If projection fails, the shared
            # reservation coordinator latches uncertain consumers before release.
            self._committed = True
            self.note("model_transaction", {"plan_digest": self._plan.digest,
                "action_digest": binding.admission.action_digest,
                "generation": getattr(result, "generation", None)})
            publish(result)

        try:
            return await sessions.run_reserved(self._spec.device_ids, owner_id=self._run_id,
                run_id=self._run_id, operation=dispatch, on_settle=settled, preflight=preflight)
        except SkillError as exc:
            if not started:
                raise
            raise SkillError(FAILURE_DEVICE_FAULT, "model transaction settlement failed; owner reconciliation required",
                             side_effect_state=SIDE_EFFECT_UNKNOWN) from exc
        except ValueError as exc:
            if not started:
                raise SkillError(FAILURE_WRITE_REFUSED, f"model transaction refused: {exc}") from exc
            raise SkillError(FAILURE_DEVICE_FAULT, "model transaction dispatched but settlement failed; owner reconciliation required",
                             side_effect_state=SIDE_EFFECT_UNKNOWN) from exc
        except Exception as exc:  # noqa: BLE001 - an uncertain DB effect must not escape unclassified
            raise SkillError(FAILURE_DEVICE_FAULT, "model transaction failed; inspect committed generation before another request",
                             side_effect_state=SIDE_EFFECT_UNKNOWN) from exc

    async def settle_effects(self) -> None:
        """Keep the existing run hold until every started private effect settles."""
        for source in self._acquisition_sources:
            try:
                await source.settle()
            except asyncio.CancelledError:
                # Settlement already completed before this delayed cancellation.
                self._cancel.set()
        from leapflow.hardware.calibration.evidence import _settle_tasks
        try:
            await _settle_tasks(tuple(self._effect_tasks))
        except asyncio.CancelledError:
            self._cancel.set()

    def record_calibration(
        self,
        procedure_id: str,
        *,
        role: str = "",
        parameters: Mapping[str, Any] | None = None,
        matrix: Sequence[Sequence[float]] | None = None,
        pose: Mapping[str, Any] | None = None,
        notes: str = "",
    ) -> float:
        from leapflow.hardware.calibration_store import CalibrationRecord

        store = getattr(self._registry, "calibration_store", None)
        if store is None:
            raise SkillError(
                FAILURE_SKILL_UNAVAILABLE,
                "this node has no calibration store (set the instrument database path)",
            )
        device_id = self._spec.role(role) if role else self._spec.workcell_id
        if not device_id:
            raise SkillError(FAILURE_SKILL_UNAVAILABLE, f"this workcell binds no {role}")
        recorded_at = time.time()
        record = CalibrationRecord(
            device_id=device_id,
            procedure_id=procedure_id,
            recorded_at=recorded_at,
            parameters=dict(parameters or {}),
            matrix=None if matrix is None else [list(map(float, row)) for row in matrix],
            pose=None if pose is None else dict(pose),
            notes=notes,
        )
        if not store.record(record):
            raise SkillError(
                FAILURE_DEVICE_FAULT, f"calibration {procedure_id!r} was not persisted"
            )
        self._committed = True
        self.evidence.setdefault("calibrations", {})[procedure_id] = recorded_at
        return recorded_at

    def runtime_feedback(self) -> dict[str, Any]:
        """Bounded metadata from this run's existing acquisitions, never sensor I/O."""
        try:
            observations = list(self.evidence.get("runtime_observations", {}).values())[-64:]
            remaining = 64 - len(observations)
            readings = list(self._motion.runtime_readings.values())[-remaining:] if remaining else []
            return {"progress": self.evidence.get("progress", {}),
                    "observations": observations + readings}
        except Exception:  # noqa: BLE001 - optional metadata cannot change an outcome
            return {}

    def note(self, key: str, value: Any) -> None:
        if key == "runtime_observations" and isinstance(value, Mapping):
            rows = self.evidence.setdefault(key, {})
            source = str(value.get("device_id") or "")
            if value.get("channel_id"):
                source += f".{value['channel_id']}"
            rows.pop(source, None)
            rows[source] = dict(value)
            if len(rows) > 64:
                rows.pop(next(iter(rows)))
            return
        self.evidence[str(key)] = value


__all__ = ["RunContext"]
