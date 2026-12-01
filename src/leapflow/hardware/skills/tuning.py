# Copyright (c) Alibaba, Inc. and its affiliates.
"""Declared tuning tables of a workcell, each with safe defaults.

Every threshold a skill acts on lives in a declaration, never in skill code:
``limits`` (motion caps), ``freshness`` (how far the world may drift between a
plan and its execution) and ``calibration`` (acceptance thresholds of the
``calib.*`` skills). A workcell overrides any default; a key the table does not
know, or a value that is not a positive finite number, refuses the workcell at
admission rather than surfacing at the first run.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

DEFAULT_LIMITS: Mapping[str, float] = {
    "speed_pct_max": 30.0,
    "default_speed_pct": 20.0,
    "move_timeout_s": 20.0,
    "fk_tolerance_mm": 5.0,
    "fk_tolerance_deg": 2.0,
    "joint_path_step_deg": 2.0,
    # Plan-time reach (``skills.reach``): IK sample spacing along a linear move,
    # the largest joint change between samples before the line is taken to
    # switch arm configuration, and the margin kept inside every joint limit.
    "reach_step_mm": 10.0,
    "reach_joint_step_deg": 10.0,
    "reach_joint_margin_deg": 1.0,
    "reach_continuity_rounds": 4.0,
    "reach_refine_rounds": 6.0,
    "reach_envelope_step_mm": 20.0,
    "reach_envelope_yaw_samples": 8.0,
    # Measured on the reference cell (Jetson Orin NX): 0.2 s with an idle node and
    # 5.1 s when the same sweep ran right after an aborted calibration, whose
    # worker thread was still holding the CPU. A 5 s default therefore answered
    # "reach remains unknown" for a slice the node can compute -- an advisory
    # that never appears is worse than no advisory -- and the budget has to
    # absorb a loaded host, not only an idle one.
    "reach_envelope_timeout_s": 8.0,
    "reach_envelope_ik_iterations": 16.0,  # guidance only; missed samples remain unknown
    # Steps one motion.sequence may carry: the schema's own ceiling
    # (``motion.sequence`` ``steps.maxItems``), so the two never disagree. A
    # run is bounded by what can actually go wrong -- its ``timeout_s`` and
    # each move's ``move_timeout_s`` -- not by a count; an earlier 16 forced a
    # 17-step pick-and-place cycle into two separately approved runs.
    "max_steps": 64.0,
    "max_wait_s": 10.0,  # longest single ``wait`` step
    # How long a read may keep retrying for a complete, trustworthy cohort of the
    # channels it is about to judge (the pose and joints a joint move is checked
    # against, the width a gripper settle is scored by). One read can come back
    # short for a reason that is not the arm: the Piper ledger marks a channel
    # stale when the CAN group carrying it was not received inside the driver's
    # freshness window, and a depth capture decoded in the same interpreter
    # starves the SDK read thread for long enough to do exactly that -- which is
    # why the driver itself requalifies a write for up to
    # ``receive_requalify_s`` (default 1.0 s). A short window is a reception
    # *dip*, so it is retried within this budget; the accepted cohort is still
    # every requested channel present and trustworthy, so nothing stale is ever
    # reported as an observation.
    "feedback_requalify_s": 1.0,
}

REACH_ENVELOPE_MAX_TIMEOUT_S = 9.0
"""Ceiling for the advisory compute budget a workcell may declare.

The slice is computed inside an ordinary LHP request, whose client ceiling is
10 s (``lhp.client.DEFAULT_REQUEST_TIMEOUT_S``). A larger budget would turn
every catalog and ``arm.state`` read into a transport timeout -- the failure
this ceiling prevents. It bounds *compute patience*, never motion: every move
still passes workspace, orientation, path IK, approval and firmware checks.
The default above is the patience a loaded host needs for the reference cell's
sweep (5.1 s under load, 0.2 s idle); this ceiling is for a slower host, not a
way to buy accuracy.
"""

DEFAULT_FRESHNESS: Mapping[str, float] = {
    "start_mm": 2.0,  # the TCP may sit this far from where the plan started
    "start_deg": 1.0,
    "drift_planar_mm": 8.0,  # a referenced object may move this far before plan_stale
    "drift_height_mm": 10.0,
    "drift_yaw_deg": 10.0,
    "yaw_defined_mm": 10.0,  # footprints squarer than this have no meaningful yaw
    "hold_tolerance_mm": 5.0,  # a held width may change this much before "dropped"
}

DEFAULT_CALIBRATION: Mapping[str, float] = {
    "max_zero_error_deg": 0.5,
    "max_tool_length_mm": 400.0,
    "min_pivot_spread_deg": 20.0,
    "max_pivot_residual_mm": 1.0,
    "max_table_residual_mm": 3.0,
    "start_drift_mm": 5.0,
    "start_drift_deg": 2.0,
    "min_hand_eye_poses": 6.0,
    "min_tilt_deg": 5.0,
    # Coarse print-scale screening and bounded, planning-only feasibility search.
    "max_target_scale_error": 0.05,
    "min_ring_scale": 0.5,
    "ring_attempts": 3.0,
    "max_hand_eye_translation_rms_mm": 3.0,
    "max_hand_eye_rotation_rms_deg": 0.5,
    "min_verify_points": 5.0,
    "max_verify_p95_mm": 5.0,
    "max_verify_rms_mm": 5.0,
    # calib.screws: three joints are the minimum that fixes the camera's height as
    # well as its heading, so fewer cannot produce a mount at all. The gap is what
    # each joint's own screw shift disagrees with the mount's prediction by; the
    # agreement is the fraction of moved points that land on the measured surface.
    #
    # Both limits come from the archived P-B capture, replayed through the skill's
    # own code path: an honest capture of that cell scores 0.48-0.51 with a worst
    # gap of 11.6-13.3 mm (always the wrist, whose 25 deg motion carries the least
    # surface). A 20 mm ceiling leaves that measured case a third of its value in
    # handroom while still refusing a mount that explains no joint at all. It is
    # not a fine discriminator -- a mis-paired sample scores *lower* on it, which
    # is why the joint-by-joint drift check, not this number, is what refuses one.
    #
    # The vertical is measured from the base joint, whose axis *is* the base's +z:
    # a pair turning about a line 2 deg off z reports a direction 2 deg off, and
    # the mount inherits it. So the pair that supplies the vertical has to be that
    # joint, within this bound; a run that names three horizontal joints is refused
    # with a message naming the base joint rather than measured from a tilted line.
    "min_screw_pairs": 3.0,
    "max_screw_shift_gap_mm": 20.0,
    "min_screw_agreement": 0.35,
    "max_vertical_axis_deg": 1.0,
    # calib.ball: the mount from a ball the arm carries. The radius is measured
    # with the jaws, so the solve only has to trust the *centre* of the surface it
    # fits. A still whose spheres are not spherical is not a still: the residual of
    # the declared-radius fit and the radius it prefers when left free both have to
    # land inside these bands before the pose is allowed into the fit.
    #
    # ``max_ball_residual_mm`` is the ceiling on what may be *installed*. It is not
    # the acceptance limit -- the frame's own required accuracy is, and the record
    # carries the measured number for the frame graph to judge -- it is the point
    # past which the sweep did not measure a mount at all and installing it would
    # only trade a known error for an unknown one.
    "min_ball_poses": 6.0,
    "min_ball_held_out": 3.0,
    "max_ball_fit_rms_mm": 2.0,
    "max_ball_radius_error_mm": 4.0,
    "max_ball_residual_mm": 15.0,
    # How far either side of the predicted distance the depth window reaches, past
    # the ball's own radius. It only has to absorb a stale mount and a wrong guess
    # at where the ball sits in the gripper; the sphere search inside the window is
    # what rejects everything else.
    "ball_depth_margin_mm": 250.0,
    "ball_window_extra_mm": 90.0,
}

DEFAULT_GRASP_VERIFY: Mapping[str, float] = {
    "alignment_mm": 3.0,
    "max_age_s": 1.0,
    "min_frames": 3.0,
    "min_proof_lift_mm": 5.0,
    "max_proof_lift_mm": 10.0,
    "max_relative_error_mm": 2.0,
    "max_slip_mm": 1.0,
    "max_uncertainty_mm": 1.0,
    "capture_drift_mm": 0.5,
    "capture_drift_deg": 0.5,
    "poll_s": 0.05,
    "clearance_mm": 3.0,
    "jaw_stroke_error_mm": 1.5,
    "max_sync_skew_s": 0.1,
    "pad_midpoint_mm": 2.0,
    "empty_gap_mm": 1.0,
    "contact_geometry_mm": 1.5,
    "contact_contour_px": 2.0,
    "contact_axis_deg": 2.0,
    "support_mm": 1.0,
    "effort_uncertainty_n": 0.2,
    "effort_error_n": 0.5,
    "effort_width_scope_mm": 1.0,
    "effort_pose_scope_mm": 10.0,
    "effort_pose_scope_deg": 1.0,
    "cycle_path_step_mm": 5.0,
    "cycle_max_waypoints": 128.0,
    "placement_mm": 3.0,
    "warmup_timeout_s": 5.0,
}

# How a multi-camera observation is soft-synchronised (see ``vision.group``): the
# widest spread of capture stamps one observation may carry, and how many capture
# rounds may pull a lagging camera back into it. Without a trigger cable this is
# the only synchronisation the cell has, so it is declared, not assumed.
DEFAULT_VISION: Mapping[str, float] = {
    "sync_tolerance_ms": 50.0,
    "sync_attempts": 3.0,
}

GRIPPER_SPEC_KEYS = frozenset(
    {"max_width_mm", "min_hold_width_mm", "release_margin_mm", "stall_band_mm",
     "center_deadband_mm", "center_max_mm"}
)
DEFAULT_MIN_HOLD_WIDTH_MM = 3.0


def tuned(raw: Any, name: str, defaults: Mapping[str, float]) -> dict[str, float]:
    """*defaults* overridden by *raw*; raises ``ValueError`` on anything unusable."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name!r} must be a mapping")
    unknown = sorted(str(key) for key in raw if key not in defaults)
    if unknown:
        raise ValueError(f"{name} does not understand {', '.join(unknown)}")
    values = dict(defaults)
    for key, value in raw.items():
        values[str(key)] = positive(value, f"{name}.{key}")
        if key in {"reach_continuity_rounds", "reach_refine_rounds", "reach_envelope_yaw_samples"}:
            if not values[str(key)].is_integer() or values[str(key)] > 16:
                raise ValueError(f"{name}.{key} must be an integer from 1 to 16")
        if key in {"max_target_scale_error", "min_ring_scale"} and values[str(key)] > 1:
            raise ValueError(f"{name}.{key} must be at most 1")
        if key == "ring_attempts" and (not values[str(key)].is_integer() or values[str(key)] > 16):
            raise ValueError(f"{name}.{key} must be an integer from 1 to 16")
        if key == "reach_envelope_timeout_s" and values[str(key)] > REACH_ENVELOPE_MAX_TIMEOUT_S:
            raise ValueError(
                f"{name}.{key} must be at most {REACH_ENVELOPE_MAX_TIMEOUT_S:g} seconds; "
                "the advisory is computed inside one 10 s request"
            )
        if key == "reach_envelope_ik_iterations":
            if not values[str(key)].is_integer() or values[str(key)] > 50:
                raise ValueError(f"{name}.{key} must be an integer from 1 to 50")
    return values


def positive(value: Any, name: str) -> float:
    """A positive finite number; raises ``ValueError`` otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def gripper_spec(raw: Any) -> dict[str, float]:
    """The declared gripper spec; ``max_width_mm`` may be left to the device envelope.

    - ``max_width_mm``: the widest commandable opening (default: the envelope max).
    - ``min_hold_width_mm``: narrower than this, closed jaws hold nothing.
    - ``release_margin_mm``: how far past the held width an opening must be
      observed before a ``released`` guard passes (default: the workcell's
      ``freshness.hold_tolerance_mm``).
    - ``stall_band_mm``: progress toward a target smaller than this counts as
      the jaws having stopped (default: a fraction of the position tolerance).
    - ``center_deadband_mm`` / ``center_max_mm``: eye-in-hand centring before a
      close (``motion.sequence`` step ``center``) stops within this far from the
      jaws' midpoint and never shifts the TCP further than this along the jaws.
    """
    if not isinstance(raw, Mapping):
        raise ValueError("'gripper_spec' must be a mapping")
    unknown = sorted(str(key) for key in raw if key not in GRIPPER_SPEC_KEYS)
    if unknown:
        raise ValueError(f"gripper_spec does not understand {', '.join(unknown)}")
    spec = {"min_hold_width_mm": DEFAULT_MIN_HOLD_WIDTH_MM}
    for key, value in raw.items():
        spec[str(key)] = positive(value, f"gripper_spec.{key}")
    return spec


__all__ = [
    "DEFAULT_CALIBRATION",
    "DEFAULT_FRESHNESS",
    "DEFAULT_GRASP_VERIFY",
    "DEFAULT_LIMITS",
    "DEFAULT_MIN_HOLD_WIDTH_MM",
    "DEFAULT_VISION",
    "GRIPPER_SPEC_KEYS",
    "REACH_ENVELOPE_MAX_TIMEOUT_S",
    "gripper_spec",
    "positive",
    "tuned",
]
