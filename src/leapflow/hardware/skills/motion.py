# Copyright (c) Alibaba, Inc. and its affiliates.
"""Governed discrete motion: the only way a node skill moves anything.

``GovernedMotion`` implements ``MotionFacade`` on top of ``NodeWriteGate``. A
skill states *where* (a TCP pose in the base frame, joint targets, a gripper
width); this module owns *how*, in one place:

- **Frames.** A TCP target becomes a flange target through the calibrated
  ``T_flange_tcp``: ``T_base_flange = T_base_tcp · inv(T_flange_tcp)``.
- **Region.** Every TCP target must lie inside the box the skill declares it
  plans in: the calibrated workspace, or -- for the skills that have to move
  before that box exists -- the human-declared bootstrap box standing in for it.
  The tool also has to stay inside the declared cone around straight down, and
  the flange target inside the arm's own declared envelopes.
- **Speed.** The commanded speed rides in the same batch as the target when the
  arm declares ``arm.speed_pct``, capped by the run's effective limit and
  quantized *down* to the channel's declared step, so it never exceeds the cap.
  A cap below the arm's declared minimum is a refusal, never a silent raise.
- **Path.** A pose target's path shape (``linear`` / ``point``) rides in the
  same batch when the arm declares ``arm.pose_path``; a move that names none
  uses the first declared value, so the shape never depends on the last run.
- **Rate.** A command the gate's slew check would refuse is waited out (within
  the run deadline) rather than turned into a failure.
- **Arrival.** A move ends when the arm reports arrival *and* the observed pose
  is within the declared tolerances -- position by distance, orientation by
  geodesic angle, because a vendor may report an equivalent Euler triple. A
  gripper has settled at its target, or once its width made no progress
  toward it for the declared settling time (closed on an object).
  No threshold is a constant here: admission refuses an arm or gripper that
  does not declare them.
- **Verdicts.** A refusal before anything was sent is ``write_refused`` (NONE);
  anything after the first send is at least PARTIAL. ``sent_any`` lets the
  runtime merge a skill's own verdict with what physically happened.
- **Dispatch.** A batch is registered as in flight *before* it enters the
  transport and runs shielded from the skill's cancellation, so a stop that
  lands mid-write still sees "something may have moved" and halts. A dispatch
  that ends without a verdict (cancelled, raised) makes the run ``uncertain``
  (side effect UNKNOWN); ``settle`` lets the runtime wait for stragglers before
  it releases the devices.
- **Record.** Every batch that reached a transport is reported to the run's
  ``EpisodeTap``, so the recorded actions are exactly what was commanded.
- **Reach.** ``reach_tracker`` hands a planner the declared kinematics and
  joint bounds; the IK walk itself lives in ``reach``.

**Why this file exceeds 800 lines**: every check above guards the same write
path and shares its state (frames, limits, gate, deadline, in-flight batches);
splitting them would hand that state across modules and let one command be
checked against a different snapshot than the one it is sent with. Pure
computations (``grasp_path``, ``reach``, ``reach_envelope``) already live outside;
the envelope method below only resolves this run's declaration snapshot.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any, Awaitable, Callable, Mapping, Sequence

from leapflow.hardware.arm_status import ARM_FAULTS, TARGET_REFUSALS
from leapflow.hardware.context import as_numeric
from leapflow.hardware.node_gate import NodeWriteGate, merged_batch_state, rate_delta
from leapflow.hardware.skills.episodes import NULL_TAP, EpisodeTap
from leapflow.hardware.skills.frames import FrameGraph
from leapflow.hardware.skills.geometry import (
    Pose,
    Transform,
    WorkspaceBox,
)
from leapflow.hardware.skills.kinematics import DhChain
from leapflow.hardware.skills.motion_geometry import MotionGeometry
from leapflow.hardware.skills.ports import PATH_DEFAULT
from leapflow.hardware.skills.protocol import (
    FAILURE_ARM_NOT_READY,
    FAILURE_CALIBRATION_MISSING,
    FAILURE_DEVICE_FAULT,
    FAILURE_INTERNAL_DEFECT,
    FAILURE_INVALID_ARGS,
    FAILURE_SKILL_UNAVAILABLE,
    FAILURE_STOPPED,
    FAILURE_TIMEOUT,
    FAILURE_UNREACHABLE,
    FAILURE_WRITE_REFUSED,
    REGION_BOOTSTRAP,
    REGION_BOOTSTRAP_UNTIL_MEASURED,
    REGION_WORKSPACE,
    SIDE_EFFECT_NONE,
    SIDE_EFFECT_PARTIAL,
    SIDE_EFFECT_UNKNOWN,
    STATUS_FAILED,
    STATUS_HALTED,
    ArmState,
    GripperResult,
    MotionResult,
    SkillError,
)
from leapflow.hardware.skills.reach import ReachSettings, ReachTracker, joint_bounds
from leapflow.hardware.skills.reach_envelope import envelope_view
from leapflow.hardware.skills.tuning import DEFAULT_LIMITS
from leapflow.hardware.skills.workcell import (
    ARM_STATUS_CHANNEL,
    ARRIVED_CHANNEL,
    CTRL_MODE_CHANNEL,
    ENABLED_CHANNEL,
    GRIPPER_EFFORT,
    GRIPPER_POSITION,
    POSE_CHANNELS,
    POSE_PATH_CHANNEL,
    ROLE_ARM,
    ROLE_GRIPPER,
    SPEED_CHANNEL,
    WorkcellSpec,
    joint_channels,
)
from leapflow.hardware.transport import TransportError

POLL_S = 0.05

# The firmware's answer to a target, read while a move is in flight: a refusal
# leaves the arm where the command found it, a fault stops it on the way. Both
# have to end the move before the arrival timeout does -- the timeout path halts
# the run, which holds the arm in place and latches it until an operator clears
# it, a heavier verdict than either answer deserves. The codes themselves live in
# ``hardware.arm_status`` so the transport reads the same answer the same way
# when a write is reported.
#
# A refusing code can also be left over from an earlier target, so it only ends
# the move once the arm is demonstrably still where the command found it for
# long enough that a real move would have left the tolerance band.
_REFUSAL_DWELL_S = 1.5
# A move ends when the arm is inside the channels' tolerance *and* was already
# there one poll earlier: the firmware's "arrived" and the tolerance band both
# open while the last millimetres of the trajectory are still running (a 3 mm
# shift on the Piper went on moving for 0.3 s past it, 2026-12-01), and the first
# thing a hover does is read a camera that refuses a flange moving more than
# 0.5 mm under it. One poll is what stillness costs.
_ARRIVAL_STILL_MM = 0.5
_ARRIVAL_STILL_DEG = 0.5
# The control mode a move is commanded in; leaving it means the controller is no
# longer executing the target, whatever its status word says.
_CAN_CONTROL = "can"

# Slack on the tilt ceiling, in degrees.  A move that holds a posture computes
# the same tilt twice through two FK paths, and float noise must not turn
# "unchanged" into "worse" and refuse a recovery.
_CONE_EPSILON_DEG = 1e-6

# Progress toward a gripper target smaller than this share of the declared
# position tolerance counts as no progress (``gripper_spec.stall_band_mm``
# overrides it). Small enough that jaws creeping toward the target still count
# as moving, large enough to sit above a width sensor's quantization noise.
_STALL_BAND_FRACTION = 0.2

Sleep = Callable[[float], Awaitable[None]]


def _within_gripper_tolerance(actual: float, target: float, tolerance: float) -> bool:
    """Honor the declared tolerance, accounting only for binary arithmetic roundoff."""
    if not all(math.isfinite(v) for v in (actual, target, tolerance)) or tolerance < 0:
        return False
    if tolerance == 0:
        return actual == target
    # SI conversion/subtraction can put a boundary sample a few ULPs outside.
    # This is a floating-point error budget, not sensor uncertainty or extra mm.
    roundoff = math.ulp(actual) + math.ulp(target) + math.ulp(tolerance)
    return abs(actual - target) <= tolerance + roundoff


class GovernedMotion:
    """``MotionFacade`` for one run in one workcell."""

    def __init__(
        self,
        *,
        registry: Any,
        gate: NodeWriteGate,
        spec: WorkcellSpec,
        frames: FrameGraph,
        limits: Mapping[str, float],
        cancel: asyncio.Event,
        deadline: float,
        region: str = REGION_WORKSPACE,
        allow_writes: bool = True,
        clock: Callable[[], float] = time.monotonic,
        sleep: Sleep = asyncio.sleep,
        poll_s: float = POLL_S,
        tap: EpisodeTap = NULL_TAP,
    ) -> None:
        self._registry = registry
        self._gate = gate
        self._spec = spec
        self._frames = frames
        self._limits = dict(limits)
        self._cancel = cancel
        self._deadline = float(deadline)
        self._region_mode = region
        self._allow_writes = allow_writes
        self._clock = clock
        self._sleep = sleep
        self._poll_s = poll_s
        self._tap = tap
        self._landed = 0  # batches that provably reached a transport
        self._uncertain = False  # a dispatch ended without a verdict
        self._inflight: set[asyncio.Future[Any]] = set()
        self._arm_id = spec.role(ROLE_ARM)
        self._arm = registry.context(self._arm_id)
        self._joints = joint_channels(self._arm)
        self._dh_chain: DhChain | None = None
        self._chain_loaded = False
        self._geometry: MotionGeometry | None = None
        tcp = frames.transform("tcp")
        self._flange_tcp = tcp if tcp is not None else Transform()

    @property
    def sent_any(self) -> bool:
        """Whether anything may have reached a transport: landed, unresolved, or in flight."""
        return self._landed > 0 or self.uncertain

    @property
    def uncertain(self) -> bool:
        """Whether some dispatch is still in flight or ended without a verdict."""
        return self._uncertain or bool(self._inflight)

    @property
    def landed(self) -> int:
        """How many batches provably reached a transport (grows on late landings)."""
        return self._landed

    async def settle(self, timeout_s: float) -> bool:
        """Wait up to *timeout_s* for in-flight dispatches; True when none is left."""
        if self._inflight:
            await asyncio.wait(set(self._inflight), timeout=max(0.0, timeout_s))
        return not self._inflight

    def when_settled(self, callback: Callable[[], None]) -> None:
        """Call *callback* once no dispatch is in flight (at once when none is)."""
        pending = set(self._inflight)
        if not pending:
            callback()
            return

        def _done(future: asyncio.Future[Any]) -> None:
            pending.discard(future)
            if not pending:
                callback()

        for future in pending:
            future.add_done_callback(_done)

    @property
    def deadline(self) -> float:
        """The run clock time at which every motion call raises ``timeout``."""
        return self._deadline

    @property
    def tap(self) -> EpisodeTap:
        """The run's episode recorder (a no-op outside recorded runs)."""
        return self._tap

    def now(self) -> float:
        """The run clock the deadline is measured on."""
        return self._clock()

    async def command(self, device_id: str, commands: Sequence[tuple[str, Any]]) -> None:
        """Send one governed batch and return without awaiting arrival (streaming).

        Same gate, slew spacing, checkpoint and verdicts as every other motion;
        the caller owns the targets' safety (``SafetyShield``) and the cadence.
        """
        await self._send(device_id, commands)

    async def pause(self, seconds: float) -> None:
        """Sleep up to *seconds*, raising at once when the run is stopped or out of time."""
        await self._pause(max(0.0, seconds))

    # ── State ──

    async def state(self) -> ArmState:
        readable = [ARRIVED_CHANNEL]
        if self._arm.channel(ENABLED_CHANNEL) is not None:
            readable.append(ENABLED_CHANNEL)
        if self._arm.channel(CTRL_MODE_CHANNEL) is not None:
            readable.append(CTRL_MODE_CHANNEL)
        if self._arm.channel(ARM_STATUS_CHANNEL) is not None:
            readable.append(ARM_STATUS_CHANNEL)
        gripper_id = self._spec.role(ROLE_GRIPPER)
        if gripper_id == self._arm_id:
            readable.append(GRIPPER_POSITION)
        values = await self._read(self._arm_id, (*POSE_CHANNELS, *self._joints, *readable))
        nonfinite = [cid for cid in (*POSE_CHANNELS, *self._joints)
                     if isinstance(values.get(cid), (int, float)) and not math.isfinite(values[cid])]
        if nonfinite:
            raise SkillError(
                FAILURE_DEVICE_FAULT,
                f"arm {self._arm_id!r} reported nonfinite telemetry: {', '.join(nonfinite)}",
                side_effect_state=self._failure_state(),
            )
        pose = [as_numeric(values.get(cid)) for cid in POSE_CHANNELS]
        if any(value is None for value in pose):
            raise SkillError(
                FAILURE_DEVICE_FAULT,
                f"arm {self._arm_id!r} did not report a complete end-effector pose",
                side_effect_state=self._failure_state(),
            )
        flange = Pose(*pose)  # type: ignore[arg-type]
        gripper_mm = as_numeric(values.get(GRIPPER_POSITION))
        if gripper_id and gripper_id != self._arm_id:
            gripper_mm = await self._gripper_width()
        enabled = values.get(ENABLED_CHANNEL)
        arrived = values.get(ARRIVED_CHANNEL)
        ctrl_mode = values.get(CTRL_MODE_CHANNEL)
        reported = values.get(ARM_STATUS_CHANNEL)
        arm_status = (
            as_numeric(reported.get("arm_status")) if isinstance(reported, Mapping) else None
        )
        comm_errors = (
            reported.get("joint_communication_errors") if isinstance(reported, Mapping) else None
        )
        return ArmState(
            flange=flange,
            tcp=self.flange_to_tcp(flange),
            joints={
                cid: value
                for cid in self._joints
                if (value := as_numeric(values.get(cid))) is not None
            },
            gripper_mm=gripper_mm,
            enabled=None if enabled is None else bool(enabled),
            arrived=None if arrived is None else bool(arrived),
            observed_at=time.time(),
            ctrl_mode=None if ctrl_mode in (None, "") else str(ctrl_mode),
            arm_status=None if arm_status is None else int(arm_status),
            joint_communication_errors=tuple(int(j) for j in comm_errors or ()),
        )

    def flange_to_tcp(self, flange: Pose) -> Pose:
        return Transform.from_pose(flange).compose(self._flange_tcp).to_pose()

    def tcp_to_flange(self, tcp: Pose) -> Pose:
        return Transform.from_pose(tcp).compose(self._flange_tcp.inverse()).to_pose()

    def reached(self, pose: Pose, state: ArmState) -> bool:
        return self._within((), self.tcp_to_flange(pose), state)

    # ── Region ──

    def check_target(self, pose: Pose) -> None:
        """Refuse a pose the arm may not hold: outside the cell, or aimed off-cone."""
        self.geometry_snapshot().check_target(pose)

    def check_reach(self, pose: Pose) -> None:
        """Refuse a tool position outside the cell or a flange outside its envelope.

        Position is a property of where the tool is, so it applies to every
        instant of a move -- a transit sample included.
        """
        self.geometry_snapshot().check_reach(pose)

    def check_orientation(self, pose: Pose) -> None:
        """Refuse a tool attitude tilted further than the workcell allows.

        This is the rule for a *commanded* attitude: a cartesian target says
        where the tool must point, so it has to point within the cone.  It is
        applied to the destination of a move, never to every sample of the path
        that reaches it -- see ``check_joints`` for the joint-space case, which
        has to be able to leave a posture this rule would forbid.
        """
        self._require_cone(pose, self._spec.tool_cone_deg)

    def _require_cone(self, pose: Pose, ceiling_deg: float) -> None:
        self.geometry_snapshot().require_cone(pose, ceiling_deg)

    def _region(self) -> WorkspaceBox:
        """The box this skill's tool positions must stay inside.

        The measured workspace is the geometry the cell is run in, so it is what
        a skill plans against whenever it exists. Calibration is the exception it
        has to be: a skill that has to move before that box is known plans in the
        cell's conservative bootstrap box instead (``bootstrap_until_measured``),
        and the skill that measures the workspace plans in it always, because the
        box it is about to write is not evidence it may move inside yet.
        """
        measured = self._frames.workspace
        bootstrap = self._spec.bootstrap_box
        box = measured
        if self._region_mode == REGION_BOOTSTRAP or (
            self._region_mode == REGION_BOOTSTRAP_UNTIL_MEASURED and measured is None
        ):
            box = bootstrap
        if box is None:
            if self._region_mode == REGION_BOOTSTRAP:
                detail = (
                    f"workcell {self._spec.workcell_id!r} declares no bootstrap_box, so this "
                    "skill has no region to plan in before the workspace is measured"
                )
            else:
                detail = "the workspace is not calibrated (run calib.workspace)"
            raise SkillError(FAILURE_CALIBRATION_MISSING, detail)
        return box

    def _chain(self) -> DhChain:
        if not self._chain_loaded:
            raw = getattr(getattr(self._arm, "kinematics", None), "dh", None) or {}
            try:
                chain = DhChain.from_mapping(raw) if raw else None
            except ValueError as exc:
                raise SkillError(
                    FAILURE_SKILL_UNAVAILABLE, f"the arm's kinematics.dh is invalid: {exc}"
                ) from exc
            if chain is not None and chain.dof != len(self._joints):
                raise SkillError(
                    FAILURE_SKILL_UNAVAILABLE,
                    f"kinematics.dh has {chain.dof} links for {len(self._joints)} joints",
                )
            self._dh_chain = chain
            self._chain_loaded = True
        if self._dh_chain is None:
            raise SkillError(
                FAILURE_SKILL_UNAVAILABLE,
                "the arm declares no kinematics.dh, so where the tool goes cannot be predicted",
            )
        return self._dh_chain

    def check_kinematics(self, state: ArmState) -> None:
        """Refuse a joint move unless declared FK agrees with the reported flange."""
        self.geometry_snapshot().check_kinematics(state)

    def check_joints(
        self, targets: Mapping[str, float], current: Mapping[str, float] | None
    ) -> Pose:
        """Check every sampled FK pose of a joint-space move and return its endpoint TCP.

        Each sample is judged by ``check_joint_target``, so the move as a whole may
        hold or reduce the tilt it started from but never add to it.
        """
        return self.geometry_snapshot().check_joints(targets, current)

    def check_joint_target(self, pose: Pose, *, start: Pose | None) -> None:
        """Check one sample of a joint-space move, from the tilt the move started at.

        Position applies to every instant of a move: that is where the arm
        physically is.  The tilt ceiling is different.  A joint-space move starts
        from wherever the arm already is, and an arm a halt or a hand left tilted
        sits outside the cone before the first command.  Requiring the sample to
        be inside the cone would make that posture impossible to leave -- no skill
        could recover the cell without a write outside the skill path -- while
        requiring nothing would let a joint move introduce the very tilt the cone
        exists to prevent.  So the ceiling is the cone, raised to the tilt the
        move started from: a joint move may hold or reduce the tilt, never add.

        The streamed-policy shield judges a joint-space row by this same rule,
        because a policy's joint action is the same kind of command.
        """
        self.geometry_snapshot().check_joint_target(pose, start=start)

    def check_carried_target(self, pose: Pose, start: Pose) -> None:
        """Check a cartesian target that keeps its attitude instead of commanding one.

        A translation states where the tool goes, not where it points, so the cone
        cannot be an admission test here either.  By the same argument as a
        joint-space move, the target may hold or reduce the tilt it is carried from
        and never add to it -- otherwise a posture the cell would never choose
        could never be left through a cartesian move either.
        """
        self.geometry_snapshot().check_carried_target(pose, start)

    def joint_tilt_slack_deg(self) -> float:
        """How much tilt the declared joint tolerance alone can add.

        A joint vector held within its declared tolerance describes a slightly
        different attitude than the one intended, so a move that really holds a
        posture measures a little more tilt than it started with.  The sum of the
        per-joint tolerances bounds that error.  It widens only the *starting*
        tilt a joint move may keep, never the workcell's cone, which is a rule
        about intent rather than about precision.
        """
        return self.geometry_snapshot().joint_tilt_slack_deg()

    def reach_envelope(self) -> Mapping[str, Any]:
        """Posture-specific guidance from the same calibrated frames and declaration."""
        return envelope_view(self._arm, self._spec, self._frames)

    def reach_tracker(self, state: ArmState) -> ReachTracker:
        """Plan-time IK from *state*; unverified when the declared FK cannot predict."""
        return self.geometry_snapshot().reach_tracker(state)

    def geometry_snapshot(self) -> MotionGeometry:
        """Owner-only capture of scalar declarations; no registry or transport escapes."""
        if self._geometry is None:
            chain_error = region_error = ""
            try:
                chain = self._chain()
            except SkillError as error:
                chain, chain_error = None, error.message
            try:
                box = self._region()
            except SkillError as error:
                box, region_error = None, error.message
            settings = ReachSettings.from_limits(self._limits)
            self._geometry = MotionGeometry(
                arm_id=self._arm_id, box=box, region_error=region_error,
                flange_tcp=self._flange_tcp,
                pose_envelopes=tuple((n, self._arm.channel(n).envelope) for n in POSE_CHANNELS),
                joint_envelopes=tuple((n, self._arm.channel(n).envelope) for n in self._joints),
                bounds=joint_bounds(self._arm, self._joints, settings.margin_deg),
                metric_bounds=joint_bounds(self._arm, self._joints, 0.0),
                chain=chain, chain_error=chain_error, cone_deg=self._spec.tool_cone_deg,
                fk_mm=float(self._limits["fk_tolerance_mm"]),
                fk_deg=float(self._limits["fk_tolerance_deg"]),
                joint_step_deg=float(self._limits["joint_path_step_deg"]),
                reach_settings=settings, paths=self.paths,
                gripper_tolerance=(self.gripper_tolerance_mm
                                   if self._spec.role(ROLE_GRIPPER) else None),
            )
        return self._geometry

    def check_cartesian_path(self, state: ArmState, targets: Sequence[Pose]) -> tuple[Mapping[str, Any], ...]:
        from leapflow.hardware.skills.grasp_path import check_path
        return check_path(self, state, targets)

    # ── Motion ──

    @property
    def paths(self) -> tuple[str, ...]:
        channel = self._arm.channel(POSE_PATH_CHANNEL)
        return () if channel is None else tuple(map(str, channel.envelope.allowed_values))

    async def move_tcp(
        self, pose: Pose, *, speed_pct: float | None = None, path: str = PATH_DEFAULT,
        carried_from: Pose | None = None,
    ) -> MotionResult:
        """Move to *pose*; *carried_from* marks a step that keeps its attitude.

        The caller that resolves a program knows whether the step states an attitude
        or inherits the previous one.  An inherited attitude is judged by what it
        keeps, not by the cone, so a posture the cell would never command can still
        be left -- the same rule that governs a joint-space move.
        """
        if carried_from is None:
            self.check_target(pose)
        else:
            self.check_carried_target(pose, carried_from)
        settings = self._path_command(path)
        flange = self.tcp_to_flange(pose)
        commands = tuple(zip(POSE_CHANNELS, flange.as_tuple()))
        return await self._move(commands, speed_pct, flange_target=flange, settings=settings)

    def _path_command(self, path: str) -> tuple[tuple[str, Any], ...]:
        paths = self.paths
        if path and path not in paths:
            declared = ", ".join(paths) if paths else "none"
            raise SkillError(
                FAILURE_INVALID_ARGS,
                f"arm {self._arm_id!r} cannot move along a {path!r} path (declared: {declared})",
            )
        return ((POSE_PATH_CHANNEL, path or paths[0]),) if paths else ()

    async def move_joints(
        self, targets: Mapping[str, float], *, speed_pct: float | None = None,
        validate: Callable[[ArmState], None] | None = None,
    ) -> MotionResult:
        self._checkpoint()
        before = await self.state()
        self.check_kinematics(before)
        self.check_joints(targets, before.joints)
        if validate is not None:
            validate(before)
        commands = tuple((cid, float(value)) for cid, value in targets.items())
        return await self._move(commands, speed_pct, flange_target=None, before=before)

    async def _move(
        self,
        commands: Sequence[tuple[str, float]],
        speed_pct: float | None,
        *,
        flange_target: Pose | None,
        settings: Sequence[tuple[str, Any]] = (),
        before: ArmState | None = None,
    ) -> MotionResult:
        started = self._clock()
        self._checkpoint()
        before = before or await self.state()
        if before.enabled is False:
            raise SkillError(
                FAILURE_ARM_NOT_READY,
                f"arm {self._arm_id!r} is not enabled; energize it (arm.enable=1) first",
            )
        batch = [*settings, *commands]
        if self._arm.channel(SPEED_CHANNEL) is not None:
            batch.insert(0, (SPEED_CHANNEL, self.speed_for(speed_pct)))
        await self._send(self._arm_id, batch)
        state = await self._await_arrival(commands, flange_target, before=before)
        return MotionResult(state=state, elapsed_s=self._clock() - started)

    def speed_for(self, requested: float | None) -> float:
        """The speed value a move commands: requested or the run default, capped, quantized.

        Quantization rounds *down* to the channel's declared step so the command
        never exceeds the cap; a value that ends below the channel's declared
        minimum is refused rather than raised to it.
        """
        cap = float(self._limits["speed_pct_max"])
        value = float(self._limits.get("speed_pct", cap) if requested is None else requested)
        value = min(cap, value)
        channel = self._arm.channel(SPEED_CHANNEL)
        envelope = channel.envelope if channel is not None else None
        step = envelope.quantization if envelope is not None else None
        if step:
            value = math.floor(value / step + 1e-9) * step
        low = envelope.min_value if envelope is not None else None
        if value <= 0.0 or (low is not None and value < low):
            raise SkillError(
                FAILURE_INVALID_ARGS,
                f"speed {value:g} is below what {self._arm_id!r} accepts "
                f"(minimum {low if low is not None else 0:g}); raise the speed or the cap",
                side_effect_state=self._failure_state(),
            )
        return value

    async def _send(self, device_id: str, commands: Sequence[tuple[str, Any]]) -> None:
        if not self._allow_writes:
            raise SkillError(
                FAILURE_INTERNAL_DEFECT, "a skill tried to move during plan(), which is read-only"
            )
        await self._wait_rate(device_id, commands)
        self._checkpoint()
        batch = tuple(commands)
        # Registered before the transport sees it and shielded from the skill's
        # cancellation: a stop racing this write must still halt, and the write's
        # real verdict is reconciled when it lands (``_resolved``).
        dispatch = asyncio.ensure_future(self._gate.write_batch(device_id, batch))
        self._inflight.add(dispatch)
        dispatch.add_done_callback(lambda done: self._resolved(done, device_id, batch))
        try:
            ok, outcomes = await asyncio.shield(dispatch)
        except asyncio.CancelledError:
            raise
        except TransportError as exc:  # "could not attempt": nothing left the node
            raise SkillError(
                FAILURE_WRITE_REFUSED, str(exc), side_effect_state=self._failure_state()
            ) from exc
        except Exception as exc:  # noqa: BLE001 - a dispatch without a verdict is UNKNOWN
            raise SkillError(
                FAILURE_DEVICE_FAULT,
                f"dispatch to {device_id!r} ended without a verdict: {type(exc).__name__}: {exc}",
                side_effect_state=SIDE_EFFECT_UNKNOWN,
                status=STATUS_HALTED,
            ) from exc
        if ok:
            return
        state = merged_batch_state(ok, outcomes)
        error = next((o.error for o in outcomes if not o.ok and o.error), "write failed")
        if state == SIDE_EFFECT_NONE:
            raise SkillError(FAILURE_WRITE_REFUSED, error, side_effect_state=self._failure_state())
        raise SkillError(FAILURE_DEVICE_FAULT, error, side_effect_state=state)

    def _resolved(
        self, dispatch: asyncio.Future[Any], device_id: str, commands: Sequence[tuple[str, Any]]
    ) -> None:
        """Account for one finished dispatch, whether or not anyone still awaits it."""
        self._inflight.discard(dispatch)
        if dispatch.cancelled():
            self._uncertain = True
            return
        error = dispatch.exception()
        if error is not None:
            if not isinstance(error, TransportError):
                self._uncertain = True
            return
        ok, outcomes = dispatch.result()
        state = merged_batch_state(ok, outcomes)
        if state == SIDE_EFFECT_UNKNOWN:
            self._uncertain = True
        if state != SIDE_EFFECT_NONE:
            self._landed += 1
            self._tap.command(device_id, commands)

    async def _wait_rate(self, device_id: str, commands: Sequence[tuple[str, Any]]) -> None:
        context = self._registry.context(device_id)
        wait_s = 0.0
        for channel_id, value in commands:
            channel = context.channel(channel_id) if context is not None else None
            if channel is not None:
                wait_s = max(wait_s, self._gate.rate_wait_s(device_id, channel, value))
        if wait_s <= 0.0:
            return
        if self._clock() + wait_s > self._deadline:
            raise SkillError(
                FAILURE_TIMEOUT,
                f"the move needs {wait_s:.1f}s of slew-rate spacing, beyond the run deadline",
                side_effect_state=self._failure_state(),
            )
        await self._pause(wait_s)

    async def _await_arrival(
        self,
        commands: Sequence[tuple[str, float]],
        flange_target: Pose | None,
        before: ArmState | None = None,
    ) -> ArmState:
        expires = self._expiry()
        state = await self.state()
        refused_since: float | None = None
        still = False  # the arm was where it is now one poll ago
        while not (still and state.arrived is not False and self._within(commands, flange_target, state)):
            # A stop is the run's own verdict and outranks what the arm reports:
            # an emergency stop the caller asked for must not read as a fault.
            self._checkpoint()
            self._raise_if_faulted(state)
            refusal = TARGET_REFUSALS.get(state.arm_status or 0)
            if refusal is None or not self._still_at(before, state):
                refused_since = None
            else:
                refused_since = refused_since if refused_since is not None else self._clock()
                if self._clock() - refused_since >= _REFUSAL_DWELL_S:
                    raise self._target_refused(refusal, state)
            if self._clock() >= expires:
                raise SkillError(
                    FAILURE_TIMEOUT,
                    "the arm did not settle at the target in time" if self._within(commands, flange_target, state)
                    else "the arm did not reach the target in time",
                    side_effect_state=SIDE_EFFECT_PARTIAL,
                    status=STATUS_HALTED,
                    result={"state": state.to_dict()},
                )
            previous = state
            await self._pause(self._poll_s)
            state = await self.state()
            still = (state.arrived is not False and state.flange.distance_mm(previous.flange) <= _ARRIVAL_STILL_MM
                     and state.flange.rotation_to_deg(previous.flange) <= _ARRIVAL_STILL_DEG)
        return state

    def _raise_if_faulted(self, state: ArmState) -> None:
        """Fail at once when the arm has stopped executing the command.

        A fault is the opposite of a late arrival: the controller has already
        dropped out of CAN control, so no amount of waiting produces progress --
        the remaining poll budget only defers the halt that holds the arm where
        it is. The status word is read first because it names the cause and
        the joints; leaving CAN control without a code is still a fault, just an
        unnamed one.
        """
        fault = ARM_FAULTS.get(state.arm_status or 0)
        if fault is None and state.ctrl_mode not in (None, _CAN_CONTROL):
            fault = f"it left CAN control ({state.ctrl_mode})"
        if fault is None:
            return
        joints = state.joint_communication_errors
        affected = f" (joints {', '.join(str(j) for j in joints)})" if joints else ""
        raise SkillError(
            FAILURE_DEVICE_FAULT,
            f"the arm stopped executing the command: {fault}{affected}; "
            "it has to be re-enabled and inspected before it can move again",
            side_effect_state=self._failure_state(),
            status=STATUS_HALTED,
            result={"state": state.to_dict(), "fault": fault},
        )

    def _still_at(self, before: ArmState | None, state: ArmState) -> bool:
        """Whether *state* is still where *before* found the arm, within tolerance."""
        if before is None:
            return False
        return state.flange.distance_mm(before.flange) <= self._tolerance(
            POSE_CHANNELS[:3]
        ) and state.flange.rotation_to_deg(before.flange) <= self._tolerance(POSE_CHANNELS[3:])

    def _target_refused(self, refusal: str, state: ArmState) -> SkillError:
        """The arm's own kinematics refused the target without executing anything.

        A refusal is a planning verdict, not a late arrival: the arm is where the
        command found it and nothing was commanded. The status is what matters --
        a timeout halts the run and latches the arm until an operator clears it,
        while a refusal only fails the step. The side effect stays conservative:
        the frame did reach the transport, so reconciliation lifts the skill's
        NONE to PARTIAL on its own.
        """
        return SkillError(
            FAILURE_UNREACHABLE,
            f"the arm refused the target before moving ({refusal}); "
            "choose a target inside its reachable set",
            side_effect_state=SIDE_EFFECT_NONE,
            status=STATUS_FAILED,
            result={"state": state.to_dict(), "refusal": refusal},
        )

    def _within(
        self, commands: Sequence[tuple[str, float]], flange_target: Pose | None, state: ArmState
    ) -> bool:
        if flange_target is not None:
            position_ok = state.flange.distance_mm(flange_target) <= self._tolerance(
                POSE_CHANNELS[:3]
            )
            rotation_ok = state.flange.rotation_to_deg(flange_target) <= self._tolerance(
                POSE_CHANNELS[3:]
            )
            return position_ok and rotation_ok
        for channel_id, target in commands:
            observed = state.joints.get(channel_id)
            if observed is None:
                return False
            delta = rate_delta(self._arm.channel(channel_id), observed, target)
            if abs(delta) > self._tolerance((channel_id,)):
                return False
        return True

    def _tolerance(self, channel_ids: Sequence[str]) -> float:
        """The widest declared tolerance among *channel_ids* (admission requires one)."""
        return max(self._arm.channel(cid).envelope.tolerance for cid in channel_ids)

    # ── Gripper ──

    async def gripper(self, width_mm: float, *, effort: float | None = None) -> GripperResult:
        gripper_id = self._spec.role(ROLE_GRIPPER)
        if not gripper_id:
            raise SkillError(FAILURE_SKILL_UNAVAILABLE, "this workcell binds no gripper")
        max_width = self._spec.gripper_spec.get("max_width_mm")
        if width_mm < 0.0 or (max_width is not None and width_mm > max_width):
            raise SkillError(
                FAILURE_INVALID_ARGS,
                f"gripper width {width_mm:.1f} mm is outside [0, {max_width}]",
            )
        started = self._clock()
        self._checkpoint()
        commands: list[tuple[str, Any]] = [(GRIPPER_POSITION, float(width_mm))]
        context = self._registry.context(gripper_id)
        if effort is not None and context.channel(GRIPPER_EFFORT) is not None:
            commands.append((GRIPPER_EFFORT, float(effort)))
        await self._send(gripper_id, commands)
        width = await self._await_gripper(width_mm, context)
        tolerance = context.channel(GRIPPER_POSITION).envelope.tolerance
        return GripperResult(
            width_mm=width,
            target_mm=float(width_mm),
            blocked=not _within_gripper_tolerance(width, width_mm, tolerance),
            elapsed_s=self._clock() - started,
        )

    @property
    def gripper_tolerance_mm(self) -> float:
        gripper_id = self._spec.role(ROLE_GRIPPER)
        if not gripper_id:
            raise SkillError(FAILURE_SKILL_UNAVAILABLE, "this workcell binds no gripper")
        context = self._registry.context(gripper_id)
        return float(context.channel(GRIPPER_POSITION).envelope.tolerance)

    def _stall_band_mm(self, tolerance: float) -> float:
        declared = self._spec.gripper_spec.get("stall_band_mm")
        return float(declared) if declared is not None else tolerance * _STALL_BAND_FRACTION

    async def _await_gripper(self, target: float, context: Any) -> float:
        envelope = context.channel(GRIPPER_POSITION).envelope
        tolerance = envelope.tolerance
        settle_s = envelope.effective_settling_s
        band = self._stall_band_mm(tolerance)
        expires = self._expiry()
        # Settled: at the target, or no progress toward it for the declared
        # settling time -- fingers closed on an object stop short. Progress is
        # measured against the closest the jaws have come, not against a band as
        # wide as the tolerance: jaws creeping the last millimetre move less than
        # the tolerance per settling window and would otherwise read as stopped
        # short, which a release guard then reads as still holding. A gripper that
        # has not started moving yet makes no progress either, which is why the
        # window is the declared settling time and not one poll.
        best: float | None = None
        progressed_at = self._clock()
        while True:
            width = await self._gripper_width()
            now = self._clock()
            if _within_gripper_tolerance(width, target, tolerance):
                return width
            gap = abs(target - width)
            if best is None or best - gap > band:
                best, progressed_at = gap, now
            elif now - progressed_at >= settle_s:
                return width
            if now >= expires:
                raise SkillError(
                    FAILURE_TIMEOUT,
                    "the gripper did not settle in time",
                    side_effect_state=SIDE_EFFECT_PARTIAL,
                    status=STATUS_HALTED,
                    result={"width_mm": width},
                )
            await self._pause(self._poll_s)

    async def _gripper_width(self) -> float:
        gripper_id = self._spec.role(ROLE_GRIPPER)
        values = await self._read(gripper_id, (GRIPPER_POSITION,))
        width = as_numeric(values.get(GRIPPER_POSITION))
        if width is None:
            raise SkillError(
                FAILURE_DEVICE_FAULT,
                f"gripper {gripper_id!r} did not report its width",
                side_effect_state=self._failure_state(),
            )
        return width

    # ── Plumbing ──

    async def _read(self, device_id: str, channel_ids: Sequence[str]) -> dict[str, Any]:
        """Read a complete, trustworthy cohort, waiting out a reception dip.

        One read can come back short for a reason that is not the arm: the Piper
        ledger marks a channel stale when the CAN group carrying it was not
        received inside the driver's freshness window, and a depth capture
        decoded in the same interpreter starves the SDK read thread long enough
        to cause exactly that. The driver requalifies a *write* for the same
        reason; treating the first short read as a fault turned one such dip into
        a non-retryable ``device_fault`` that halted the arm mid-swing and
        aborted a multi-minute calibration (``calib.screws``, right after a
        still, 2026-11-26).

        A short cohort is a dip, not a verdict, so it is retried inside the
        declared ``feedback_requalify_s`` budget. What is accepted is unchanged
        -- every requested channel present and trustworthy -- so this never
        reports a stale value as an observation. When the budget is spent the
        short cohort is returned as it came back, and the caller raises its own
        fault naming exactly what the arm did not report.
        """
        wanted = tuple(channel_ids)
        budget = max(0.0, float(self._limits.get(
            "feedback_requalify_s", DEFAULT_LIMITS["feedback_requalify_s"])))
        poll_s = max(1e-3, self._poll_s)
        attempts = max(1, int(budget / poll_s) + 1)
        deadline = self._clock() + budget
        while True:
            batch = await self._registry.read_batch(device_id, wanted)
            values = {
                reading.channel_id: reading.value
                for reading in batch.readings
                if getattr(reading, "is_trustworthy", True)
            }
            if all(channel_id in values for channel_id in wanted):
                return values
            attempts -= 1
            remaining = deadline - self._clock()
            if attempts <= 0 or remaining <= 0.0:
                return values
            self._checkpoint()
            await self._sleep(min(poll_s, remaining))

    def _checkpoint(self) -> None:
        """Raise when the run was stopped or ran out of time."""
        if self._cancel.is_set():
            raise SkillError(
                FAILURE_STOPPED,
                "the run was stopped",
                side_effect_state=self._failure_state(),
                status=STATUS_HALTED,
            )
        if self._clock() >= self._deadline:
            raise SkillError(
                FAILURE_TIMEOUT,
                "the run exceeded its maximum duration",
                side_effect_state=self._failure_state(),
                status=STATUS_HALTED,
            )

    async def _pause(self, seconds: float) -> None:
        """Sleep, waking early for a stop; re-checks the run after waking."""
        end = self._clock() + seconds
        while (remaining := end - self._clock()) > 0:
            self._checkpoint()
            await self._sleep(min(remaining, self._poll_s))
        self._checkpoint()

    def _expiry(self) -> float:
        timeout = float(self._limits.get("move_timeout_s", DEFAULT_LIMITS["move_timeout_s"]))
        return min(self._clock() + timeout, self._deadline)

    def _failure_state(self) -> str:
        if self.uncertain:
            return SIDE_EFFECT_UNKNOWN
        return SIDE_EFFECT_PARTIAL if self._landed else SIDE_EFFECT_NONE


__all__ = ["GovernedMotion"]
