# Copyright (c) Alibaba, Inc. and its affiliates.
"""Declared position targets adopted at tick boundaries under existing node authority."""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any, Mapping

from leapflow.hardware.context import DegradationPolicy, HardwareEffect, as_numeric
from leapflow.hardware.control_bus import POSITION_QUANTITIES, ControlCommand, ControlState
from leapflow.hardware.transport import SIDE_EFFECT_COMMITTED, SIDE_EFFECT_NONE, SIDE_EFFECT_UNKNOWN
from leapflow.hardware.skills.shield import SafetyShield, ShieldChannel, contact_limits, contact_violation


@dataclass(frozen=True)
class TargetSnapshot:
    sequence: int
    epoch: int
    points: tuple[tuple[float, tuple[float, ...]], ...]
    proposal_id: str = ""
    observation_ids: tuple[str, ...] = ()
    admit_until: float | None = None


class PositionTargetPolicy:
    """Position interpolation plus the existing shield; no model/network work in a tick.

    Receipts distinguish a queued proposal from driver dispatch and observed settling.
    New targets do not reset the last command/rate, so amendments cannot bypass slew.
    """

    def __init__(self, context: Any, channels: tuple[str, ...], *, mode: str) -> None:
        if mode not in {"pid", "trajectory"}:
            raise ValueError("position channels support pid targets or trajectory, not effort output")
        by_id = {channel.channel_id: channel for channel in context.channels}
        self.channels = tuple(by_id[name] for name in channels)
        if not self.channels:
            raise ValueError("explicit nonempty actuator channels required")
        self._feedback: tuple[str, ...] = tuple(c.verification_channel_id or c.channel_id for c in self.channels)
        for channel, feedback_id in zip(self.channels, self._feedback):
            feedback = by_id.get(feedback_id)
            if (not channel.is_writable or channel.effect != HardwareEffect.ACTUATE.value
                    or channel.quantity not in POSITION_QUANTITIES or not channel.unit
                    or not channel.envelope.declared):
                raise ValueError("control output requires declared position actuator channels and units")
            if (feedback is None or not feedback.is_readable or feedback.unit != channel.unit
                    or feedback.quantity not in POSITION_QUANTITIES):
                raise ValueError("control requires declared readable same-unit position feedback")
        self._device_id = context.device_id
        self._max_feedback_age_s = (context.degradation or DegradationPolicy()).max_comm_loss_s
        if not math.isfinite(self._max_feedback_age_s) or self._max_feedback_age_s <= 0:
            raise ValueError("Control requires a positive declared feedback-loss budget")
        self._contact = contact_limits(((context.device_id, context),))
        self._reading_contracts = {name: (by_id[name].quantity, by_id[name].unit)
                                           for name in (*self._feedback, *(limit.channel_id for limit in self._contact))}
        self._shield = SafetyShield(tuple(ShieldChannel.from_channel(context.device_id, c) for c in self.channels))
        self._lock = threading.Lock()
        self._pending: TargetSnapshot | None = None
        self._active: TargetSnapshot | None = None
        self._last: tuple[float, ...] | None = None
        self._rates: tuple[float, ...] | None = None
        self._active_at = 0.0
        self._settle_at: float | None = None
        self._dispatched = -1
        self._settled = -1
        self._failure = ""
        self.mode = mode

    @property
    def policy_id(self) -> str:
        return "declared_position_target"

    def prepare(self, params: Mapping[str, Any], *, sequence: int, epoch: int,
                received_at: float | None = None) -> TargetSnapshot:
        if any(type(value) is not int or value < 0 for value in (sequence, epoch)):
            raise ValueError("target sequence and epoch must be nonnegative integers")
        names = tuple(c.channel_id for c in self.channels)
        units = params.get("units")
        if units is not None and units != {c.channel_id: c.unit for c in self.channels}:
            raise ValueError("target units must match the admitted channel declarations")
        mode = params.get("mode", self.mode)
        if mode != self.mode:
            raise ValueError("an update cannot change the admitted control mode")
        if self.mode == "trajectory":
            raw = params.get("waypoints")
            if not isinstance(raw, (list, tuple)) or not raw or len(raw) > 4096:
                raise ValueError("a bounded nonempty waypoint list is required")
            pairs = []
            for point in raw:
                if isinstance(point, Mapping):
                    pairs.append((point.get("t"), point.get("positions")))
                elif isinstance(point, (list, tuple)) and len(point) == 2:
                    pairs.append((point[0], point[1]))
                else:
                    raise ValueError("each waypoint requires time and positions")
        else:
            pairs = [(0.0, params.get("targets"))]
        points = []
        last_time = -1.0
        last_values: tuple[float, ...] | None = None
        for point_time, values in pairs:
            t = as_numeric(point_time)
            if t is None or t < 0 or t <= last_time:
                raise ValueError("waypoint times must be finite, nonnegative and strictly increasing")
            if not isinstance(values, Mapping) or set(values) != set(names):
                raise ValueError("each target must contain exactly the admitted channel set")
            normalized = []
            for channel in self.channels:
                value = as_numeric(values[channel.channel_id])
                if value is None or not channel.envelope.contains(value):
                    raise ValueError("target is not finite or outside its declared envelope")
                normalized.append(value)
            vector = tuple(normalized)
            if last_values is not None:
                for channel, value, prior in zip(self.channels, vector, last_values):
                    if channel.envelope.rate_exceeded(delta=value - prior, elapsed_s=t - last_time):
                        raise ValueError("trajectory exceeds a declared channel rate")
            points.append((t, vector))
            last_time, last_values = t, vector
        proposal = params.get("proposal_id", "")
        observations = params.get("observation_ids", ())
        valid_for = as_numeric(params.get("valid_for_s"))
        if (not isinstance(proposal, str) or len(proposal) > 256
                or not isinstance(observations, (list, tuple)) or len(observations) > 64
                or any(not isinstance(v, str) or not v or len(v) > 256 for v in observations)):
            raise ValueError("Control lineage requires bounded proposal and observation identities")
        deadline = None
        if received_at is not None:
            if not proposal or valid_for is None or valid_for <= 0 or not math.isfinite(received_at):
                raise ValueError("Updates require a proposal identity and positive remaining validity")
            deadline = received_at + valid_for
        return TargetSnapshot(sequence, epoch, tuple(points), proposal, tuple(observations), deadline)

    def publish(self, snapshot: TargetSnapshot) -> None:
        with self._lock:
            self._pending = snapshot

    def receipt(self) -> dict[str, Any]:
        with self._lock:
            latest = self._pending or self._active
            if latest is None:
                return {"status": "idle", "side_effect_state": SIDE_EFFECT_NONE}
            status = "halted" if self._failure else "settled" if self._settled == latest.sequence else "applied" if self._dispatched == latest.sequence else "accepted"
            return {"status": status, "sequence": latest.sequence, "action_epoch": latest.epoch,
                    "applied_sequence": self._dispatched, "settled_sequence": self._settled,
                    "side_effect_state": SIDE_EFFECT_UNKNOWN if self._failure else SIDE_EFFECT_COMMITTED if self._dispatched == latest.sequence else SIDE_EFFECT_NONE,
                    "failure": self._failure, "proposal_id": latest.proposal_id,
                    "observation_ids": list(latest.observation_ids)}

    def compute(self, state: ControlState) -> ControlCommand:
        with self._lock:
            return self._compute(state)

    def _compute(self, state: ControlState) -> ControlCommand:
        if self._pending is not None:
            if self._pending.admit_until is not None and state.timestamp >= self._pending.admit_until:
                self._failure = "target expired before tick-boundary adoption; controlled hold required"
                return ControlCommand({}, halt=True)
            self._active, self._pending = self._pending, None
            self._active_at = state.timestamp
            self._settle_at = None
        active = self._active
        if self._failure:
            return ControlCommand({}, halt=True)
        if active is None:
            return ControlCommand({})
        required = (*self._feedback, *(limit.channel_id for limit in self._contact))
        for name in required:
            row = state.readings.get(name)
            if (row is None or row.device_id != self._device_id or not row.is_trustworthy
                    or not math.isfinite(row.monotonic_at)
                    or not 0 <= state.timestamp - row.monotonic_at <= self._max_feedback_age_s
                    or (row.quantity, row.unit) != self._reading_contracts[name]):
                self._failure = "feedback is missing, stale, unqualified or misbound; controlled hold required"
                return ControlCommand({}, halt=True)
        if problem := contact_violation(self._contact, {self._device_id: state.sensor_readings}):
            self._failure = problem
            return ControlCommand({}, halt=True)
        observed = tuple(state.joint_positions.get(name) for name in self._feedback)
        if any(v is None or not math.isfinite(v) for v in observed):
            self._failure = "position feedback unavailable; controlled hold required"
            return ControlCommand({}, halt=True)
        if self._last is None:
            self._last = tuple(float(v) for v in observed)
        elapsed = max(0.0, state.timestamp - self._active_at)
        target = self._interpolate(active, elapsed)
        verdict = self._shield.filter(target, self._last, state.cycle_dt_s, self._rates)
        if not verdict.ok:
            self._failure = verdict.violation
            return ControlCommand({}, halt=True)
        self._last, self._rates = verdict.values, verdict.rates
        final = active.points[-1][1]
        observed_final = elapsed >= active.points[-1][0] and all(
            abs(float(value) - wanted) <= channel.envelope.tolerance
            for channel, value, wanted in zip(self.channels, observed, final)
        )
        if observed_final and self._dispatched == active.sequence:
            if self._settle_at is None:
                self._settle_at = state.timestamp
            if state.timestamp - self._settle_at >= max(c.envelope.effective_settling_s for c in self.channels):
                self._settled = active.sequence
        else:
            self._settle_at = None
        return ControlCommand(dict(zip((c.channel_id for c in self.channels), verdict.values)))

    @staticmethod
    def _interpolate(snapshot: TargetSnapshot, elapsed: float) -> tuple[float, ...]:
        points = snapshot.points
        if elapsed <= points[0][0]:
            return points[0][1]
        for (left_t, left), (right_t, right) in zip(points, points[1:]):
            if elapsed <= right_t:
                alpha = (elapsed - left_t) / (right_t - left_t)
                return tuple(a + alpha * (b - a) for a, b in zip(left, right))
        return points[-1][1]

    def on_dispatched(self, command: ControlCommand, accepted: tuple[tuple[str, Any], ...]) -> None:
        """Called only after the driver returns; partial/unknown effects cannot replay."""
        with self._lock:
            if set(name for name, _ in accepted) != set(command.joint_commands):
                self._failure = "driver did not acknowledge every channel; verify hold before resuming"
            elif self._active is not None:
                self._dispatched = self._active.sequence

    def reset(self) -> None:
        with self._lock:
            self._last = None
            self._rates = None
            self._settle_at = None


def prepare_position_policy(context: Any, params: Mapping[str, Any]) -> PositionTargetPolicy:
    names = params.get("channels")
    if not names:
        targets = params.get("targets")
        if isinstance(targets, Mapping):
            names = tuple(targets)
        else:
            names = tuple(c.channel_id for c in context.channels if c.is_writable and c.effect == HardwareEffect.ACTUATE.value)
    if not isinstance(names, (list, tuple)) or len(set(names)) != len(names):
        raise ValueError("unique explicit control channels required")
    policy = PositionTargetPolicy(context, tuple(names), mode=str(params.get("mode", "pid")))
    policy.publish(policy.prepare(params, sequence=0, epoch=params.get("action_epoch", 0)))
    return policy
