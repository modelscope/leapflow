# Copyright (c) Alibaba, Inc. and its affiliates.
"""The node-skill contract: specs, plans, outcomes, and the values ports carry.

A node skill is the S1.5 layer: a parameterised behaviour that runs entirely on
the hardware node, close to the devices, under the node's write gate. The host
(S2, the LLM) chooses a skill and its arguments; the node plans, the host approves
the plan, and the node executes exactly that plan.

Dependency rule (enforced by a contract test): skill implementations import only
this module, ``ports``, ``geometry``, and the standard library. They reach
devices solely through ``ports.SkillContext`` -- never a driver, a vendor SDK, a
registry, or a model library -- so swapping an arm, a camera, or a model never
touches a skill.

Two-phase execution:

- ``plan(ctx, args)`` is read-only and repeatable. It returns a ``SkillPlan``
  whose ``digest`` the approval and the execution permit bind, or a terminal
  ``SkillOutcome`` (side effect NONE) when no plan exists.
- ``execute(ctx, plan)`` runs only an approved plan and re-validates its
  ``basis`` first; a basis that no longer holds is ``plan_stale`` (NONE).

READ-effect skills fold both phases into one call and need no approval. The
digests that bind an approval to one plan live in ``digest``.

Size note (over 800 lines): these frozen wire values form the shared import boundary
for independent skill plugins. Keeping plans, outcomes and their geometry values
together avoids split contract versions; behavior and I/O remain in port adapters.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, fields, replace
from typing import Any, Mapping

from leapflow.hardware.context import HardwareEffect
from leapflow.hardware.skills.frame_status import FRAME_STATUSES
from leapflow.hardware.skills.geometry import Pose, Transform, Vec3
from leapflow.hardware.transport import (
    SIDE_EFFECT_COMMITTED,
    SIDE_EFFECT_NONE,
    SIDE_EFFECT_PARTIAL,
    SIDE_EFFECT_UNKNOWN,
)

# ── Vocabulary ───────────────────────────────────────────────────────────────

EFFECT_READ = HardwareEffect.READ.value
EFFECT_ACTUATE = HardwareEffect.ACTUATE.value
SKILL_EFFECTS = frozenset({EFFECT_READ, EFFECT_ACTUATE})

STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"
STATUS_HALTED = "halted"
STATUS_ESCALATED = "escalated"

# Planning-time verdicts: nothing moved (side effect NONE).
FAILURE_INVALID_ARGS = "invalid_args"
FAILURE_UNKNOWN_SKILL = "unknown_skill"
FAILURE_UNKNOWN_WORKCELL = "unknown_workcell"
FAILURE_SKILL_UNAVAILABLE = "skill_unavailable"
FAILURE_CALIBRATION_MISSING = "calibration_missing"
FAILURE_CALIBRATION_STALE = "calibration_stale"
FAILURE_TARGET_NOT_FOUND = "target_not_found"
FAILURE_OBSERVATION_INSUFFICIENT = "observation_insufficient"
FAILURE_UNREACHABLE = "unreachable"
FAILURE_GRASP_INFEASIBLE = "grasp_infeasible"  # geometry/opening, not arm reach
FAILURE_OUT_OF_WORKSPACE = "out_of_workspace"
FAILURE_PLAN_STALE = "plan_stale"
FAILURE_PLAN_UNKNOWN = "plan_unknown"
FAILURE_ARM_NOT_READY = "arm_not_ready"
FAILURE_DEVICE_BUSY = "device_busy"
FAILURE_WRITE_REFUSED = "write_refused"
# Execution-time verdicts: something may have moved.
# A declared step expectation (``held``, ``released``, ``reached``...) did not hold.
FAILURE_GUARD_FAILED = "guard_failed"
FAILURE_SHIELD_VIOLATION = "shield_violation"
FAILURE_TIMEOUT = "timeout"
FAILURE_MODEL_UNAVAILABLE = "model_unavailable"
FAILURE_STOPPED = "stopped"
FAILURE_LEASE_LOST = "lease_lost"
FAILURE_ESTOPPED = "estopped"
FAILURE_DEVICE_FAULT = "device_fault"
FAILURE_INTERNAL_DEFECT = "internal_defect"
# Either phase: a calibration or bring-up check measured out of tolerance. The
# side effect state tells whether the measurement moved the arm.
FAILURE_CHECK_FAILED = "check_failed"

REQUIRE_ROLE = "role:"
REQUIRE_CALIBRATION = "calib:"
REQUIRE_MODEL = "model:"
# Something the workcell discloses beyond geometry: ``share:frames`` needs the
# workcell's ``share_frames`` and, per request, the host's consent.
REQUIRE_SHARE = "share:"
SHARE_FRAMES = "frames"
# A record a skill reads besides frame geometry, by procedure: ``record:grasp.qualification``
# holds once the workcell's calibration store has one, so a listing marks the skill
# unavailable instead of letting it fail on the first run.
REQUIRE_RECORD = "record:"
# A measured-but-uninstalled estimate of a frame (``candidate:camera``): holds once
# some calibration produced one that is still admissible, so promoting it is listed.
REQUIRE_CANDIDATE = "candidate:"
# A workcell (or device) declaration a skill cannot plan without, beyond geometry:
# ``declare:home`` holds once the workcell or the arm's kinematics names a home
# posture, so a listing refuses the skill instead of advertising one that can only
# ever refuse. ``mode`` takes the declaration's name.
REQUIRE_DECLARATION = "declare:"
DECLARE_HOME = "home"
REQUIRE_PREFIXES = (
    REQUIRE_ROLE,
    REQUIRE_CALIBRATION,
    REQUIRE_MODEL,
    REQUIRE_SHARE,
    REQUIRE_RECORD,
    REQUIRE_CANDIDATE,
    REQUIRE_DECLARATION,
)

# How a camera mount was measured. A calibration record names its method, and the
# frame graph checks the evidence that method produces -- a board's measured mount
# for the board path, per-joint screw agreement for the board-free one, and the
# held-out residual of a carried ball for the one that needs no board and no TCP
# -- so a record cannot borrow the standing of a method it was not measured by.
METHOD_MARKERLESS_SCREW = "markerless_screw"
METHOD_CARRIED_BALL = "carried_ball"

# Who grounded a ``LocatedObject``: the workcell's locator model, or S2 itself
# pointing into a shared frame (``perceive.lift``).
SOURCE_LOCATOR = "locator"
SOURCE_LIFT = "lift"

# How ``perceive.lift`` reads S2's coordinates: pixels of the shared snapshot,
# fractions of its sides, or thousandths of them (as many VLMs point).
COORDS_PIXEL = "pixel"
COORDS_UNIT = "unit"
COORDS_PER_MILLE = "per_mille"
COORDS = (COORDS_PIXEL, COORDS_UNIT, COORDS_PER_MILLE)

# What one ``perceive.snapshot`` can show: the planes of each camera's row (in
# that order), how much resolution each tile gets, and how many cameras one
# image may combine.
PLANE_COLOR = "color"
PLANE_DEPTH = "depth"
PLANE_INFRARED = "infrared"
PLANES = (PLANE_COLOR, PLANE_DEPTH, PLANE_INFRARED)
VIEW_DETAILS = ("auto", "overview", "standard", "full")
MAX_VIEW_CAMERAS = 4

# How far one human approval of an actuating skill reaches. ``session`` lets a
# consent cover later plans of the same skill on the same workcell in this
# session; ``each_run`` (calibration, anything that sweeps the arm through poses
# nobody reviewed one by one) binds consent to a single plan digest.
CONSENT_SESSION = "session"
CONSENT_EACH_RUN = "each_run"
CONSENT_SCOPES = frozenset({CONSENT_SESSION, CONSENT_EACH_RUN})

# Which box a skill's tool positions have to stay inside. ``workspace`` is the
# measured workspace -- the geometry the cell is run in. The other two exist
# because calibration has to move before the box it is about to measure is
# known: ``bootstrap_until_measured`` is that same box standing on the cell's
# conservative ``bootstrap_box`` only while no workspace record exists, and
# ``bootstrap`` is that conservative box alone, for the one skill that measures
# the workspace and so must not trust it beforehand.
REGION_WORKSPACE = "workspace"
REGION_BOOTSTRAP_UNTIL_MEASURED = "bootstrap_until_measured"
REGION_BOOTSTRAP = "bootstrap"
SKILL_REGIONS = frozenset({REGION_WORKSPACE, REGION_BOOTSTRAP_UNTIL_MEASURED, REGION_BOOTSTRAP})

SIDE_EFFECT_STATES = (
    SIDE_EFFECT_NONE,
    SIDE_EFFECT_COMMITTED,
    SIDE_EFFECT_PARTIAL,
    SIDE_EFFECT_UNKNOWN,
)


class SkillError(Exception):
    """A typed, terminal skill verdict raised from inside ``plan``/``execute``.

    Deliberately not a frozen dataclass: Python assigns ``__traceback__`` on every
    re-raise. The runtime converts it into a ``SkillOutcome``.
    """

    def __init__(
        self,
        failure_code: str,
        message: str,
        *,
        side_effect_state: str = SIDE_EFFECT_NONE,
        status: str = STATUS_FAILED,
        result: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.failure_code = failure_code
        self.message = message
        self.side_effect_state = side_effect_state
        self.status = status
        self.result = dict(result or {})


def _plain(value: Any) -> dict[str, Any]:
    """A flat dataclass as JSON-ready fields: tuples become lists, mappings dicts."""
    out: dict[str, Any] = {}
    for item in fields(value):
        raw = getattr(value, item.name)
        out[item.name] = (
            list(raw) if isinstance(raw, tuple) else dict(raw) if isinstance(raw, Mapping) else raw
        )
    return out


# ── Value types ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SkillSpec:
    """What a skill is, as the LLM and the approval layer see it.

    ``requires`` tokens: ``role:<name>`` (``arm``, ``camera.wrist``...); ``calib:<frame>`` where
    ``<frame>`` is a workcell frame name (``tcp``, ``camera``) or ``workspace``;
    ``model:<name>`` for a model the workcell binds under ``models``;
    ``share:frames`` for a workcell that shares camera frames; and
    ``record:<procedure>`` for an installed non-frame record (e.g. a grasp
    qualification). A name in braces (``calib:{camera}``) is the value of that
    skill argument, so a skill can serve whichever role its caller picks.

    ``leased`` marks a READ skill that still runs as a leased run holding the
    workcell's devices (a recording) instead of answering from ``plan``: it is
    planned and approved like an actuating skill, and its run can command nothing.

    ``bounded_planning`` opts a non-batch planner into the node's end-to-end
    calculation budget, including admission and owner-loop preparation.

    ``region`` names the box the skill's motions must stay inside (see the
    ``REGION_*`` values): a skill declares it rather than being recognised by its
    id, so the exception for calibration is visible where the skill is defined.

    ``provides`` names the requirement tokens a successful run establishes, in
    the same vocabulary as ``requires`` (``calib:{camera}``, ``record:...``,
    ``candidate:...``). It is what lets the node answer "what would unblock this
    skill?" from declarations instead of a table of skill names. ``provides_when``
    narrows a ``calib:`` provision to frames in those ``FrameStatus`` values (a
    skill that vouches for an existing measurement cannot create a missing one);
    empty means any status.
    """

    skill_id: str
    version: str
    card: str
    args_schema: Mapping[str, Any]
    effect: str = EFFECT_ACTUATE
    requires: tuple[str, ...] = ()
    consent: str = CONSENT_SESSION
    leased: bool = False
    region: str = REGION_WORKSPACE
    motion_allowed: bool = True
    provides: tuple[str, ...] = ()
    provides_when: tuple[str, ...] = ()
    bounded_planning: bool = False
    evidence_media: str = ""

    def __post_init__(self) -> None:
        if self.evidence_media not in {"", "image", "video"}:
            raise ValueError("evidence_media must be empty, image, or video")
        if self.evidence_media and (self.effect != EFFECT_READ or self.leased):
            raise ValueError("evidence export requires a non-leased read skill")
        if type(self.bounded_planning) is not bool:
            raise ValueError("bounded planning must be an explicit boolean")
        if type(self.motion_allowed) is not bool:
            raise ValueError("motion permission must be an explicit boolean")
        for token in self.provides:
            if not isinstance(token, str) or not token.startswith(REQUIRE_PREFIXES):
                raise ValueError(f"skill {self.skill_id!r} provides unknown token {token!r}")
        unknown = sorted(set(self.provides_when) - FRAME_STATUSES)
        if unknown:
            raise ValueError(
                f"skill {self.skill_id!r} provides_when names unknown frame statuses {unknown}"
            )
        if self.effect not in SKILL_EFFECTS:
            raise ValueError(
                f"skill {self.skill_id!r} effect must be one of {sorted(SKILL_EFFECTS)}"
            )
        if self.consent not in CONSENT_SCOPES:
            raise ValueError(
                f"skill {self.skill_id!r} consent must be one of {sorted(CONSENT_SCOPES)}"
            )
        if self.region not in SKILL_REGIONS:
            raise ValueError(
                f"skill {self.skill_id!r} region must be one of {sorted(SKILL_REGIONS)}"
            )
        if not self.card.strip():
            raise ValueError(f"skill {self.skill_id!r} needs a card")

    @property
    def is_actuating(self) -> bool:
        return self.effect == EFFECT_ACTUATE

    @property
    def uses_motion(self) -> bool:
        """Effectful persistence still needs a permit, but cannot command an actuator."""
        return self.is_actuating and self.motion_allowed

    @property
    def runs_leased(self) -> bool:
        """Whether executing the skill starts a leased run (versus answering from plan)."""
        return self.is_actuating or self.leased

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class SkillPlan:
    """One concrete, approvable intention. The runtime fills identity and digest."""

    skill_id: str
    args: Mapping[str, Any]
    summary: str
    targets: tuple[Pose, ...] = ()
    limits: Mapping[str, float] = field(default_factory=dict)
    basis: Mapping[str, Any] = field(default_factory=dict)
    workcell: str = ""
    version: str = ""
    digest: str = ""
    created_at: float = field(default_factory=time.time)

    def digest_payload(self) -> dict[str, Any]:
        return {
            "workcell": self.workcell,
            "skill_id": self.skill_id,
            "version": self.version,
            "args": dict(self.args),
            "summary": self.summary,
            "targets": [target.to_dict() for target in self.targets],
            "limits": dict(self.limits),
            "basis": dict(self.basis),
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.digest_payload(), "digest": self.digest, "created_at": self.created_at}


@dataclass(frozen=True)
class SkillOutcome:
    """The terminal, typed result of a skill run (or of a plan that could not form).

    ``effect`` is set to ``EFFECT_READ`` on a READ skill's answer -- success or
    failure -- so the host can tell an observation from a refused actuation, both
    of which arrive from planning with nothing moved.
    """

    status: str
    failure_code: str | None = None
    side_effect_state: str = SIDE_EFFECT_NONE
    result: Mapping[str, Any] = field(default_factory=dict)
    evidence: Mapping[str, Any] = field(default_factory=dict)
    message: str = ""
    effect: str = ""

    @property
    def ok(self) -> bool:
        return self.status == STATUS_SUCCEEDED

    @classmethod
    def succeeded(
        cls,
        result: Mapping[str, Any] | None = None,
        *,
        side_effect_state: str = SIDE_EFFECT_COMMITTED,
        message: str = "",
    ) -> "SkillOutcome":
        return cls(
            status=STATUS_SUCCEEDED,
            side_effect_state=side_effect_state,
            result=dict(result or {}),
            message=message,
        )

    @classmethod
    def failed(
        cls,
        failure_code: str,
        message: str,
        *,
        side_effect_state: str = SIDE_EFFECT_NONE,
        status: str = STATUS_FAILED,
        result: Mapping[str, Any] | None = None,
    ) -> "SkillOutcome":
        return cls(
            status=status,
            failure_code=failure_code,
            side_effect_state=side_effect_state,
            result=dict(result or {}),
            message=message,
        )

    @classmethod
    def from_error(cls, error: SkillError) -> "SkillOutcome":
        return cls.failed(
            error.failure_code,
            error.message,
            side_effect_state=error.side_effect_state,
            status=error.status,
            result=error.result,
        )

    def answered_by(self, spec: "SkillSpec") -> "SkillOutcome":
        """This outcome as answered from planning by *spec*: tagged when it only read."""
        return self if spec.runs_leased else replace(self, effect=spec.effect)

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class ArmState:
    """One coherent snapshot of the arm, read in a single batch."""

    flange: Pose
    tcp: Pose
    joints: Mapping[str, float] = field(default_factory=dict)
    gripper_mm: float | None = None
    enabled: bool | None = None
    arrived: bool | None = None
    observed_at: float = 0.0
    ctrl_mode: str | None = None
    # The vendor's verdict on the last commanded target (0 = normal). A refusing
    # code means its inverse kinematics rejected the pose before moving: the arm
    # is not late, it is never going to arrive. A faulting code means the arm
    # stopped carrying the command out.
    arm_status: int | None = None
    # Joints the firmware's fault word implicates as having lost communication
    # with the controller; empty when the status word implicates none.
    joint_communication_errors: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tcp": self.tcp.to_dict(),
            "flange": self.flange.to_dict(),
            "joints": {k: round(v, 3) for k, v in self.joints.items()},
            "gripper_mm": self.gripper_mm,
            "enabled": self.enabled,
            "arrived": self.arrived,
            "observed_at": self.observed_at,
            "observation_timebase": "node_wall_clock",
            "ctrl_mode": self.ctrl_mode,
            "arm_status": self.arm_status,
            "joint_communication_errors": list(self.joint_communication_errors),
        }


@dataclass(frozen=True)
class MotionResult:
    """Where a governed move ended and how long it took."""

    state: ArmState
    elapsed_s: float
    commanded: bool = True


@dataclass(frozen=True)
class GripperResult:
    """Where the gripper settled; ``blocked`` means it stopped short of the target."""

    width_mm: float
    target_mm: float
    blocked: bool
    elapsed_s: float


@dataclass(frozen=True)
class LocatedObject:
    """One object a perception pass found, in the arm base frame (mm, deg).

    ``center`` is the middle of the object's oriented box: the footprint centre
    seen from above, half way between the support surface and the object's top.
    ``yaw_deg`` is the footprint's major axis, wrapped to [-90, 90).
    ``geometry`` says what the box was lifted from: a ``mask`` or a ``box`` of
    pixels, or a single ``point`` -- a surface point with no extent, which
    ``center`` then is. ``source`` says who grounded it: the workcell's locator
    model (``locator``), or S2 pointing into a shared frame (``lift``) -- which
    is how a relocation knows whether the label can find it again. ``camera``
    is the camera role it was seen with, which a relocation measures it with again.
    ``table_offset_mm`` is how far the table around it sat from the calibrated
    plane in that camera's view (``None`` when not measured): its height is taken
    against the table the camera saw, so a shared z offset between the camera and
    arm chains cannot shrink or grow the object.
    """

    object_id: str
    label: str
    score: float
    center: Vec3
    length: float
    width: float
    height: float
    yaw_deg: float
    observed_at: float
    points: int = 0
    geometry: str = "mask"
    source: str = SOURCE_LOCATOR
    camera: str = "camera"
    table_offset_mm: float | None = None

    @property
    def top_z(self) -> float:
        return self.center[2] + self.height / 2.0

    @property
    def bottom_z(self) -> float:
        return self.center[2] - self.height / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "label": self.label,
            "score": round(self.score, 3),
            "center": [round(v, 1) for v in self.center],
            "size": {
                "length": round(self.length, 1),
                "width": round(self.width, 1),
                "height": round(self.height, 1),
            },
            "yaw_deg": round(self.yaw_deg, 1),
            "observed_at": self.observed_at,
            "points": self.points,
            "geometry": self.geometry,
            "source": self.source,
            "camera": self.camera,
            "table_offset_mm": (
                None if self.table_offset_mm is None else round(self.table_offset_mm, 1)
            ),
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "LocatedObject":
        """Parse ``to_dict`` output (e.g. from a plan basis); raises on a bad value."""
        size = data["size"]
        center = tuple(float(v) for v in data["center"])
        if len(center) != 3:
            raise ValueError("an object centre needs three coordinates")
        return cls(
            object_id=str(data["object_id"]),
            label=str(data["label"]),
            score=float(data["score"]),
            center=center,  # type: ignore[arg-type]
            length=float(size["length"]),
            width=float(size["width"]),
            height=float(size["height"]),
            yaw_deg=float(data["yaw_deg"]),
            observed_at=float(data.get("observed_at") or 0.0),
            points=int(data.get("points") or 0),
            geometry=str(data.get("geometry") or "mask"),
            source=str(data.get("source") or SOURCE_LOCATOR),
            camera=str(data.get("camera") or "camera"),
            table_offset_mm=(
                None if data.get("table_offset_mm") is None else float(data["table_offset_mm"])
            ),
        )


@dataclass(frozen=True)
class PixelTarget:
    """Where S2 points in a shared frame: a ``point`` ``(u, v)`` or a ``box``
    ``(x0, y0, x1, y1)``, in the coordinates the ``lift`` call names."""

    label: str
    point: tuple[float, float] | None = None
    box: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if (self.point is None) == (self.box is None):
            raise ValueError("a target is exactly one of a point or a box")


@dataclass(frozen=True)
class GraspCandidate:
    """A TCP pose to close the gripper at, with the straight approach and retreat.

    ``pregrasp`` lies *approach_mm* and ``retreat`` *retreat_mm* back along the
    tool axis from the grasp. ``grasp_id``/``object_id`` are filled when the
    scene remembers the candidate; a planner leaves them empty.
    """

    grasp: Pose
    width_mm: float
    open_mm: float
    approach_mm: float
    score: float
    planner: str
    retreat_mm: float = 0.0
    grasp_id: str = ""
    object_id: str = ""
    # A requested operating assumption; only the host's motion review grants consent.
    measurement_assumption: str = ""

    @property
    def pregrasp(self) -> Pose:
        return self._back(self.approach_mm)

    @property
    def retreat(self) -> Pose:
        return self._back(self.retreat_mm or self.approach_mm)

    def waypoint(self, name: str) -> Pose:
        """``pregrasp``, ``grasp`` or ``retreat``; raises ``KeyError`` on anything else."""
        if name == "grasp":
            return self.grasp
        if name == "pregrasp":
            return self.pregrasp
        if name == "retreat":
            return self.retreat
        raise KeyError(name)

    def _back(self, distance: float) -> Pose:
        ax, ay, az = self.grasp.tool_axis
        return self.grasp.translated(-ax * distance, -ay * distance, -az * distance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "grasp_id": self.grasp_id,
            "object_id": self.object_id,
            "grasp": self.grasp.to_dict(),
            "pregrasp": self.pregrasp.to_dict(),
            "retreat": self.retreat.to_dict(),
            "width_mm": round(self.width_mm, 1),
            "open_mm": round(self.open_mm, 1),
            "approach_mm": round(self.approach_mm, 1),
            "retreat_mm": round(self.retreat_mm or self.approach_mm, 1),
            "score": round(self.score, 3),
            "planner": self.planner,
            **({"measurement_assumption": self.measurement_assumption} if self.measurement_assumption else {}),
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "GraspCandidate":
        """Parse ``to_dict`` output (e.g. from a plan basis); raises on a bad value."""
        return cls(
            grasp=Pose.from_mapping(data["grasp"]),
            width_mm=float(data["width_mm"]),
            open_mm=float(data["open_mm"]),
            approach_mm=float(data["approach_mm"]),
            score=float(data["score"]),
            planner=str(data["planner"]),
            retreat_mm=float(data.get("retreat_mm") or 0.0),
            grasp_id=str(data.get("grasp_id") or ""),
            object_id=str(data.get("object_id") or ""),
            measurement_assumption=str(data.get("measurement_assumption") or ""),
        )


@dataclass(frozen=True)
class GripperEvidence:
    """Native contact continuity, not object identity or qualified grasp proof.

    The originating observation identity survives later width checks. Invalidating
    a claim retains its measurements and reason; it never establishes emptiness.
    Times belong to the node wall clock, not the receiving host's clock.
    """

    observation_id: str
    observed_at: float
    width_mm: float | None
    command_mm: float | None = None
    blocked: bool | None = None
    status: str = "unknown"
    valid: bool = False
    reason: str = "No contact evidence"
    object_id: str = ""
    ctrl_mode: str | None = None
    evidence_refs: tuple[str, ...] = ()
    checked_at: float = 0.0
    timebase: str = "node_wall_clock"

    @property
    def contact_mm(self) -> float | None:
        return self.width_mm if (self.valid and self.width_mm is not None
            and math.isfinite(self.width_mm) and self.width_mm >= 0 and self.status in (
                "contact_candidate", "identified_contact", "verified_hold")) else None

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class HeldObject:
    """What the gripper holds, and (when known) the grasp that took it."""

    obj: LocatedObject
    width_mm: float
    since: float
    grasp: GraspCandidate | None = None

    @property
    def hold_offset_mm(self) -> float | None:
        """Height of the grasp TCP above the object's bottom, when the grasp is known."""
        return None if self.grasp is None else self.grasp.grasp.z - self.obj.bottom_z

    def to_dict(self) -> dict[str, Any]:
        offset = self.hold_offset_mm
        return {
            "object": self.obj.to_dict(),
            "grasp_id": "" if self.grasp is None else self.grasp.grasp_id,
            "width_mm": round(self.width_mm, 1),
            "hold_offset_mm": None if offset is None else round(offset, 1),
            "since": self.since,
        }


@dataclass(frozen=True)
class TargetObservation:
    """The workcell's calibration target, measured in one fresh camera frame.

    ``transform`` is ``T_camera_target`` (mm). ``center`` is the target's middle
    in its own frame; ``depth_point`` is where the depth image puts the pixel the
    centre is seen at (camera frame, mm) -- the same deprojection perception uses
    -- or None when that pixel has no depth. ``intrinsics`` is the live stream's
    ``CameraIntrinsics.to_dict()``, recorded with any calibration measured from it.
    """

    transform: Transform
    center: Vec3
    corners: int
    reprojection_px: float
    intrinsics: Mapping[str, Any]
    observed_at: float
    depth_point: Vec3 | None = None

    @property
    def center_in_camera(self) -> Vec3:
        return self.transform.apply(self.center)

    @property
    def depth_scale(self) -> float | None:
        """Depth/PnP distance ratio: a coarse scale check, not accuracy certification."""
        if self.depth_point is None:
            return None
        predicted, measured = math.hypot(*self.center_in_camera), math.hypot(*self.depth_point)
        if not all(math.isfinite(v) and v > 0 for v in (predicted, measured)):
            return None
        return measured / predicted

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_in_camera": self.transform.to_pose().to_dict(),
            "corners": self.corners,
            "reprojection_px": round(self.reprojection_px, 3),
            "depth_point": None
            if self.depth_point is None
            else [round(v, 1) for v in self.depth_point],
        }


@dataclass(frozen=True)
class CloudObservation:
    """The camera's measured surface in one fresh frame, in the camera frame (mm).

    ``points`` is the deprojected depth image, every valid pixel represented where
    the node sampled it -- evenly strided, so the cloud keeps the image's coverage
    at a bounded size. It is the arm and whatever else is in the cell: segmenting
    it is the calibration's job, not the camera's, because what counts as the arm
    depends on where the mount turns out to be.
    """

    points: tuple[Vec3, ...]
    intrinsics: Mapping[str, Any]
    observed_at: float

    def to_dict(self) -> dict[str, Any]:
        return {"points": len(self.points), "observed_at": round(self.observed_at, 3)}


@dataclass(frozen=True)
class PolicyCard:
    """A served policy bound to this workcell: identity, motion space, channel per action.

    ``space`` is what the commanded channels move (``joint``, ``ee`` or
    ``gripper``); ``adapter`` the declared steps that turn the model's native
    vectors into those channels, pinned by ``adapter_digest``.
    """

    name: str
    model: Mapping[str, str]  # served name, version, checksum
    space: str  # "joint", "ee" or "gripper"
    channels: tuple[str, ...]
    fps: float
    tasks: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    instruction_policy: str = "open"
    adapter: tuple[str, ...] = ()
    adapter_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _plain(self)


@dataclass(frozen=True)
class PolicyReport:
    """A preview (``ticks == 0``, ``end`` predicted) or a streamed run (``end`` observed).

    ``ended`` says why a run stopped streaming: ``duration`` (the cap elapsed)
    or ``done`` (the model said the instruction is complete); ``progress`` is
    the model's last estimate in [0, 1] when it reports one.
    """

    card: PolicyCard
    ticks: int = 0
    chunks: int = 0
    horizon: int = 0
    interventions: int = 0
    elapsed_s: float = 0.0
    infer_ms: float = 0.0
    end: Pose | None = None
    violation: str = ""
    ended: str = ""
    progress: float | None = None

    def to_dict(self) -> dict[str, Any]:
        counts = ("ticks", "chunks", "horizon", "interventions", "violation", "ended")
        return {
            **{name: getattr(self, name) for name in counts},
            "policy": self.card.to_dict(),
            "elapsed_s": round(self.elapsed_s, 3),
            "infer_ms": round(self.infer_ms, 1),
            "progress": None if self.progress is None else round(self.progress, 3),
            "end": None if self.end is None else self.end.to_dict(1),
        }


__all__ = [
    "CONSENT_EACH_RUN",
    "CONSENT_SCOPES",
    "CONSENT_SESSION",
    "COORDS",
    "COORDS_PER_MILLE",
    "COORDS_PIXEL",
    "COORDS_UNIT",
    "DECLARE_HOME",
    "EFFECT_ACTUATE",
    "EFFECT_READ",
    "FAILURE_ARM_NOT_READY",
    "FAILURE_CALIBRATION_MISSING",
    "FAILURE_CALIBRATION_STALE",
    "FAILURE_CHECK_FAILED",
    "FAILURE_DEVICE_BUSY",
    "FAILURE_DEVICE_FAULT",
    "FAILURE_ESTOPPED",
    "FAILURE_GUARD_FAILED",
    "FAILURE_GRASP_INFEASIBLE",
    "FAILURE_INTERNAL_DEFECT",
    "FAILURE_INVALID_ARGS",
    "FAILURE_LEASE_LOST",
    "FAILURE_MODEL_UNAVAILABLE",
    "FAILURE_OUT_OF_WORKSPACE",
    "FAILURE_PLAN_STALE",
    "FAILURE_PLAN_UNKNOWN",
    "FAILURE_SHIELD_VIOLATION",
    "FAILURE_SKILL_UNAVAILABLE",
    "FAILURE_STOPPED",
    "FAILURE_TARGET_NOT_FOUND",
    "FAILURE_TIMEOUT",
    "FAILURE_UNKNOWN_SKILL",
    "FAILURE_UNKNOWN_WORKCELL",
    "FAILURE_UNREACHABLE",
    "FAILURE_WRITE_REFUSED",
    "REQUIRE_CALIBRATION",
    "REQUIRE_DECLARATION",
    "REQUIRE_MODEL",
    "REQUIRE_RECORD",
    "REQUIRE_ROLE",
    "REQUIRE_SHARE",
    "SHARE_FRAMES",
    "SIDE_EFFECT_COMMITTED",
    "SIDE_EFFECT_NONE",
    "SIDE_EFFECT_PARTIAL",
    "SIDE_EFFECT_STATES",
    "SIDE_EFFECT_UNKNOWN",
    "SKILL_EFFECTS",
    "SOURCE_LIFT",
    "SOURCE_LOCATOR",
    "STATUS_ESCALATED",
    "STATUS_FAILED",
    "STATUS_HALTED",
    "STATUS_SUCCEEDED",
    "ArmState",
    "GraspCandidate",
    "GripperResult",
    "HeldObject",
    "LocatedObject",
    "MotionResult",
    "PixelTarget",
    "PolicyCard",
    "PolicyReport",
    "SkillError",
    "SkillOutcome",
    "SkillPlan",
    "SkillSpec",
    "TargetObservation",
]
