# Copyright (c) Alibaba, Inc. and its affiliates.
"""Hardware transport: the executable half of the Hardware Context Protocol.

Six methods, nothing more. Deliberately narrower than ``ExecutionBackend``: a
device has channels rather than named actions, a physical open/close lifecycle,
and a halt path that must exist independently of any command queue.

This is the volatile half of the protocol. An in-process driver, a vendor CLI,
an MCP server, and a future standardized driver are all implementations of these
six methods, and swapping one for another must not reach any other module.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol, runtime_checkable

from leapflow.hardware.context import HardwareContext, Quality


SIDE_EFFECT_NONE = "none"
SIDE_EFFECT_COMMITTED = "committed"
SIDE_EFFECT_PARTIAL = "partial"
SIDE_EFFECT_UNKNOWN = "unknown"
"""Side-effect verdicts, mirroring ``engine.failure_envelope.SideEffectState``.

Expressed as strings rather than imported, because ``leapflow.hardware`` must not
depend on ``leapflow.engine``: the dependency runs the other way, and a cycle
here would make the domain model unimportable standalone. The values are
converted at the boundary where a tool result is built.
"""

STOP_EFFECT_HOLD = "hold"
STOP_EFFECT_OUTPUT_OFF = "output_off"
STOP_EFFECT_DEVICE_LATCHED = "device_latched"
STOP_EFFECT_NONE = "none"
STOP_EFFECTS: tuple[str, ...] = (
    STOP_EFFECT_HOLD,
    STOP_EFFECT_OUTPUT_OFF,
    STOP_EFFECT_DEVICE_LATCHED,
    STOP_EFFECT_NONE,
)
"""What a halt physically left the device doing, as reported in ``TransportStatus``.

- ``hold``: an actuator was commanded to stay where it stands, under power.
- ``output_off``: an output device (a heater, a pump, a camera) stopped producing.
- ``device_latched``: the device had already stopped itself (its own stop is
  engaged), so the halt had nothing to add and sent nothing.
- ``none``: nothing was sent, because nothing driven from here was active.

There is deliberately no value for "released torque": a halt may never make a
load fall, so no driver can report having done it.
"""


@dataclass(frozen=True)
class Reading:
    """One sampled value from a channel.

    Kept inside ``leapflow.hardware`` on purpose. Raw readings must not enter
    ``SignalBuffer`` or the causal graph: a 10 Hz channel would flush a 50-slot
    buffer in five seconds and drive causal fusion at sampling rate. Only derived
    events cross that boundary.

    ``sequence`` exists so that dropped samples become detectable rather than
    silent -- a gap in the sequence is the only evidence that a bounded queue
    discarded something.

    Timebase convention, identical to ``domain.events.SystemEvent``:

    - ``observed_at``: wall-clock (``time.time()`` epoch seconds). The only clock
      that may be persisted, rendered, or correlated with anything outside this
      process -- audit entries, approval records, findings and session events are
      all wall-clock.
    - ``monotonic_at``: ``time.monotonic()``. The only clock that may be used for
      intervals, slew rates and staleness, because wall-clock jumps (NTP, suspend,
      manual adjustment) would fabricate rates that no device produced.

    Both are populated by default so an out-of-tree driver that omits them still
    gets a usable pair rather than epoch zero. Carrying one field for both roles
    is what made downsampled history unorderable across a restart: a monotonic
    origin resets on reboot, so ``ORDER BY ended_at DESC`` silently returned the
    oldest rows as the newest.
    """

    device_id: str
    channel_id: str
    value: Any
    quantity: str = ""
    unit: str = ""
    observed_at: float = field(default_factory=time.time)
    monotonic_at: float = field(default_factory=time.monotonic)
    sequence: int = 0
    quality: str = Quality.OK.value
    sequence_scope: str = "channel"
    """Only contiguous channel acquisition sequences certify dropped samples.

    Poll/read counters and device-wide counters must declare another scope.
    """
    acquisition_at: float | None = None
    acquisition_epoch: str = ""
    """Source-local interval evidence, compared only within one source epoch.

    This counter is never compared with the host clock or used for wall time.
    """
    rate_timebase: str = "local"
    """Local intervals are usable; remote arrival timing alone is unavailable."""

    @property
    def is_trustworthy(self) -> bool:
        return self.quality == Quality.OK.value

    def to_dict(self) -> dict[str, Any]:
        """Return the raw-evidence form. Wall-clock only.

        ``monotonic_at`` is deliberately absent: these records are read by humans
        and by later analysis, for whom a per-boot counter is noise that invites
        exactly the confusion this pair exists to prevent.
        """
        return {
            "device_id": self.device_id,
            "channel_id": self.channel_id,
            "value": self.value,
            "quantity": self.quantity,
            "unit": self.unit,
            "observed_at": self.observed_at,
            "sequence": self.sequence,
            "quality": self.quality,
            "sequence_scope": self.sequence_scope,
            "acquisition_at": self.acquisition_at,
            "acquisition_epoch": self.acquisition_epoch,
        }


@dataclass(frozen=True)
class WriteOutcome:
    """Result of a channel write, carrying an explicit side-effect verdict.

    The transport is the only component close enough to the device to know
    whether a failed write landed, so it reports that verdict here rather than
    raising a bare exception. An error is not proof that nothing happened, and a
    caller that assumes otherwise is the mechanism by which a failed physical
    operation gets blindly repeated.

    A failing outcome must never report ``SIDE_EFFECT_NONE`` unless the transport
    can genuinely prove the command never reached the device; ``UNKNOWN`` is the
    correct answer when it cannot, and it blocks replay exactly like
    ``COMMITTED`` does.

    ``preview`` is the dry-run contract flag. ``preview=True`` means the call was
    a dry run (the tool was invoked with ``parameters.dry_run=true``): the write
    path ran every feasibility check and built the approval descriptor, but never
    reached ``transport.write``, so it carries no physical effect and always
    pairs with ``SIDE_EFFECT_NONE``. The accompanying ``plan`` describes the
    command that *would* have been issued had this not been a dry run, so intent
    can be confirmed before committing an irreversible effect. It is a pure
    additive field defaulting to ``False``: when unset the outcome carries
    ordinary write semantics -- a committed (or attempted) physical command --
    so every existing construction site (real transports, the mock, and any
    out-of-tree driver) keeps its current meaning untouched.
    """

    ok: bool
    side_effect_state: str = SIDE_EFFECT_UNKNOWN
    readback: Reading | None = None
    settled: bool = False
    error: str = ""
    failure_code: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict)
    preview: bool = False

    @property
    def effect_may_have_landed(self) -> bool:
        """Return True when the physical effect is not known to be absent."""
        return self.side_effect_state != SIDE_EFFECT_NONE

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "side_effect_state": self.side_effect_state,
            "settled": self.settled,
        }
        if self.readback is not None:
            payload["readback"] = self.readback.to_dict()
        if self.error:
            payload["error"] = self.error
        if self.failure_code:
            payload["failure_code"] = self.failure_code
        # Emitted only when set, so an ordinary write's result shape is unchanged.
        if self.preview:
            payload["preview"] = True
        return payload


@dataclass(frozen=True)
class FrameReading:
    """One frame sampled from a ``representation=frame`` channel.

    Deliberately *not* a ``Reading``. Readings are appended to NDJSON segments and
    downsampled into DuckDB windows, and a frame has neither a mean nor a bound; a
    few hundred kilobytes per sample would also turn the raw segment writer into a
    disk filler with a schedule. So frames travel on their own type, are never
    persisted by the sampling loop, and never enter a finding payload.

    ``data`` is already encoded in ``media_type`` -- encoding happens inside the
    transport, because only the driver knows the native pixel format and doing it
    later would mean carrying raw buffers across a process boundary.

    Timebase follows ``Reading``: ``observed_at`` is wall-clock and the only clock
    that may be rendered or correlated; ``monotonic_at`` is for intervals only.
    """

    device_id: str
    channel_id: str
    data: bytes
    media_type: str = "image/jpeg"
    width: int = 0
    height: int = 0
    observed_at: float = field(default_factory=time.time)
    monotonic_at: float = field(default_factory=time.monotonic)
    sequence: int = 0
    quality: str = Quality.OK.value
    # Driver-defined, JSON-safe metadata about the encoded frame. It describes
    # interpretation (for example depth scale and alignment), never raw buffers.
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def frame_id(self) -> str:
        """Stable acquisition identity, independent of JPEG profile or viewer."""
        explicit = self.metadata.get("frame_id") or self.metadata.get("observation_id")
        if explicit:
            return str(explicit)[:160]
        epoch = self.metadata.get("acquisition_epoch") or self.metadata.get("session_id") or ""
        identity = f"{self.device_id}\0{self.channel_id}\0{epoch}\0{self.sequence}\0{self.observed_at!r}"
        return hashlib.sha256(identity.encode()).hexdigest()[:32]

    @property
    def size_bytes(self) -> int:
        return len(self.data)

    def to_metadata(self) -> dict[str, Any]:
        """Return the frame's description *without* its bytes.

        The only form that may reach a tool result, a log line, or a JSON-RPC
        reply. Inlining the bytes -- even base64 -- is what makes one camera read
        cost more context than an entire conversation.
        """
        return {
            "device_id": self.device_id,
            "channel_id": self.channel_id,
            "media_type": self.media_type,
            "width": self.width,
            "height": self.height,
            "observed_at": self.observed_at,
            "sequence": self.sequence,
            "quality": self.quality,
            "size_bytes": self.size_bytes,
            "frame_id": self.frame_id,
            "acquisition_epoch": str(self.metadata.get("acquisition_epoch") or self.metadata.get("session_id") or ""),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class TransportStatus:
    """Transport health, declared capabilities, and the outcome of the last verb.

    ``connected`` and ``halt_supported`` are *declarations* about the device: is
    the link up, and can this device be stopped at all. Neither answers "did the
    stop I just asked for reach it", and inferring that from them produces false
    verdicts in both directions: a passive camera releases its capture and
    answers ``connected=False, halt_supported=False`` -- a successful stop that
    reads exactly like a dead link -- while a closed link to an arm that may
    still be travelling reads like an idle device.

    ``halt_delivered`` therefore states the delivery verdict explicitly: the stop
    command reached the device, so "it may still be moving" is not a question the
    caller has to guess at. A driver that returns a status at all has attempted
    the stop, so the default is ``True``; only a transport that could not put the
    command on the wire answers ``False``.

    Delivery still does not say what the device is doing now. ``stop_effect``
    names it (one of ``STOP_EFFECTS``; ``""`` when the transport does not say)
    and ``stop_verified`` reports whether the transport *observed* that state
    after the stop: ``True`` confirmed, ``False`` contradicted or unobservable
    within the driver's window, ``None`` not checked. An unverified hold is the
    one answer an operator must hear about, because a stop that was sent but not
    seen to hold is indistinguishable from one that did not land.
    """

    connected: bool = False
    halt_supported: bool = False
    halt_delivered: bool = True
    detail: str = ""
    latency_ms: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)
    stop_effect: str = ""
    stop_verified: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "connected": self.connected,
            "halt_supported": self.halt_supported,
            "halt_delivered": self.halt_delivered,
            "detail": self.detail,
            "latency_ms": self.latency_ms,
        }
        # Emitted only when a halt reported them, so probe/open shapes are unchanged.
        if self.stop_effect:
            payload["stop_effect"] = self.stop_effect
        if self.stop_verified is not None:
            payload["stop_verified"] = self.stop_verified
        return payload

    @classmethod
    def stop_fields(cls, payload: Mapping[str, Any]) -> dict[str, Any]:
        """The stop-effect fields of a serialized status, for rebuilding it remotely."""
        effect = payload.get("stop_effect")
        verified = payload.get("stop_verified")
        return {
            "stop_effect": effect if isinstance(effect, str) and effect in STOP_EFFECTS else "",
            "stop_verified": verified if isinstance(verified, bool) else None,
        }


class TransportError(RuntimeError):
    """Raised by a transport when an operation cannot be attempted at all.

    Intentionally a plain exception subclass and never frozen: CPython assigns
    ``__traceback__`` on every re-raise, and a frozen exception type would
    replace the real failure with a ``FrozenInstanceError`` about that
    assignment.

    A transport raises this only for "could not attempt" (channel unknown, not
    open). Anything that may have reached the device must come back as a
    ``WriteOutcome`` carrying a side-effect verdict instead, because an exception
    cannot express "it might have landed".
    """

    def __init__(self, message: str, *, failure_code: str = "transport_error") -> None:
        super().__init__(message)
        self.failure_code = failure_code


@runtime_checkable
class HardwareTransport(Protocol):
    """Southbound contract for one device."""

    kind: str

    async def open(self, context: HardwareContext) -> TransportStatus:
        """Establish the connection. Must be idempotent."""
        ...

    async def close(self) -> TransportStatus:
        """Release the connection. Must be idempotent and must never raise."""
        ...

    async def read(self, channel_id: str) -> Reading:
        """Read one channel. Side-effect free."""
        ...

    async def write(self, channel_id: str, value: Any) -> WriteOutcome:
        """Write one channel, reporting whether the effect may have landed."""
        ...

    async def probe(self) -> TransportStatus:
        """Liveness and health check. Side-effect free.

        Deliberately **not** serialised by the registry's per-device I/O lock, unlike
        ``read`` and ``write``. A diagnostic that queues behind the operation being
        diagnosed cannot answer the question it exists for: "is this device responding
        *right now*, while that read appears to be stuck?"

        The cost is that this may run concurrently with a read on the same device, so a
        transport whose probe touches a shared bus must make that safe itself -- by
        answering from cached state, or by taking its own lock. A probe that issues an
        unguarded bus transaction can interleave with a read's response frames, and the
        reading that comes back will look plausible while carrying the wrong value.
        """
        ...

    async def halt(self) -> TransportStatus:
        """Stop all motion and output as fast as the device allows, *in place*.

        A halt is a controlled stop: an actuator is commanded to hold where it
        stands, under power, and an output device turns its output off. It never
        releases torque, cuts drive power, or engages a stop that lets a load
        sag or fall -- a stopped arm that drops what it carries, or drops onto
        what is below it, has turned a recoverable stop into a collision. A
        device whose only stop primitive does that must not map it here; the
        physical emergency-stop button stays the operator's tool for it. The
        transport reports what it left the device doing in ``stop_effect`` and
        whether it saw that state hold in ``stop_verified``.

        A transport that cannot halt returns ``halt_supported=False`` rather than
        raising, and the registry then refuses to expose any writable channel for
        that device while keeping its readable channels available. "Cannot stop"
        becomes a discoverable capability degradation instead of a silent
        assumption.

        A transport that could not send the stop -- no link, or the send failed --
        answers ``halt_delivered=False``. That flag is the only honest way to say
        "this device may still be moving": ``connected`` describes the link after
        the call, which a stop that released the device sets to ``False``, and
        ``halt_supported`` describes the device, not this attempt.

        Lock-free for a stronger reason than ``probe``: waiting for a lock in order to
        stop a moving machine is physically wrong. Whatever holds the device's I/O lock is
        very often the thing that needs stopping, so acquiring it first would delay the
        halt for exactly as long as the runaway operation takes.
        """
        ...


@runtime_checkable
class FrameTransport(Protocol):
    """Optional capability: this transport can produce frames from a channel.

    A *side* protocol, not a seventh core method. ``HardwareTransport`` is six
    methods on purpose, and most devices will never have an image; widening the
    core contract would force every existing driver -- in-tree and out -- to grow
    a method it cannot implement.

    Capability is therefore discovered with ``isinstance(transport,
    FrameTransport)``, exactly as ``halt_supported=False`` makes "cannot stop" a
    discoverable degradation rather than a silent assumption: a device declaring a
    frame channel whose transport does not satisfy this Protocol has that channel
    refused at admission, with a reason, instead of failing on first preview.

    Two optional extensions are discovered the same way, never required:

    - ``min_sequence`` / ``after_monotonic`` keywords on ``read_frame`` -- freshness
      bounds: wait for a capture newer than the given sequence or monotonic instant,
      raising ``TransportError(failure_code="frame_timeout")`` when none arrives. A
      caller asking for freshness from a transport without them is refused, not
      served a stale frame.
    - ``frame_reads_concurrent = True`` -- the transport serves concurrent readers
      from one producer, so a node may read frames outside the device's I/O lock.
    - ``frame_observe_supported = True`` plus optional ``cache_only=True`` on the
      same method -- return an already-acquired frame without opening, waiting for
      capture, changing profiles or taking device-I/O locks. Missing capability is
      unavailable; callers must never fall back to active acquisition.
    """

    async def read_frame(
        self, channel_id: str, *, max_width: int = 0, quality: int = 0, fps: float = 0.0
    ) -> FrameReading:
        """Capture one frame. Side-effect free.

        ``max_width``, ``quality`` and ``fps`` are requests, not guarantees: a driver that
        cannot scale, re-encode or choose a cadence returns its native frame, and the
        caller reads actual dimensions from the result. The broker clamps every request
        against the declaration and runtime ceilings before it reaches this method, so a
        page's economy/balanced/detail setting changes real encoder work without allowing
        it to demand an arbitrary capture rate.
        """
        ...


@dataclass(frozen=True)
class BatchReading:
    """Atomic vector read of multiple channels at one physical instant.

    A single bus transaction that samples every requested channel at one
    coordinated instant, rather than N sequential ``read()`` calls whose
    timestamps drift by the inter-read latency.  The contract is that all
    ``readings`` share the same physical sampling moment, so the pair
    (``observed_at``, ``monotonic_at``) is per-batch, not per-reading.

    Returned by ``BatchTransport.read_batch``.  Each ``Reading`` inside
    carries the per-channel quantity, unit and quality; the batch adds
    only the device scope and the shared timebase.
    """

    device_id: str
    readings: tuple[Reading, ...]
    observed_at: float = field(default_factory=time.time)
    monotonic_at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class BatchWriteOutcome:
    """Result of an atomic vector write to multiple channels.

    Mirrors ``WriteOutcome`` for the batch case.  ``ok`` is True only when
    every individual outcome succeeded.  ``side_effect_state`` is the
    worst-case across all outcomes: if any channel reports ``UNKNOWN``,
    the batch reports ``UNKNOWN``; if any reports ``PARTIAL``, the batch
    reports ``PARTIAL``.  A caller must never assume that a partially
    successful batch can be meaningfully retried as a whole.
    """

    ok: bool
    outcomes: tuple[WriteOutcome, ...]
    side_effect_state: str = SIDE_EFFECT_UNKNOWN


SIDE_EFFECT_SEVERITY: dict[str, int] = {
    SIDE_EFFECT_NONE: 0,
    SIDE_EFFECT_COMMITTED: 1,
    SIDE_EFFECT_PARTIAL: 2,
    SIDE_EFFECT_UNKNOWN: 3,
}
"""Ranking used by :func:`worst_side_effect_state`. UNKNOWN dominates: an
unproven verdict must outweigh every proven one, because it is the only state
that forbids replay."""


def worst_side_effect_state(states: Iterable[str]) -> str:
    """Return the most severe verdict among *states*.

    The merge rule for batch operations, kept here beside ``BatchWriteOutcome``
    because it is transport-domain semantics rather than any one caller's policy.
    An unrecognized state ranks as ``UNKNOWN`` -- a verdict this code cannot
    interpret must not be treated as a mild one. An empty input is ``NONE``:
    with no outcomes at all, no effect is provable.
    """
    worst = SIDE_EFFECT_NONE
    worst_rank = -1
    for state in states:
        text = str(state)
        rank = SIDE_EFFECT_SEVERITY.get(text)
        if rank is None:
            rank = SIDE_EFFECT_SEVERITY[SIDE_EFFECT_UNKNOWN]
        if rank > worst_rank:
            worst = text
            worst_rank = rank
    return worst


@runtime_checkable
class BatchTransport(Protocol):
    """Optional side-protocol for vectorized read/write.

    Discovered via ``isinstance(transport, BatchTransport)``, exactly like
    ``FrameTransport``.  A transport that does not satisfy this Protocol
    falls back to sequential single-channel ``read``/``write`` calls
    automatically -- the registry and the streaming engine both check
    before attempting batch operations.

    The motivation is physical: a six-joint robot arm reads all joint
    positions in one bus transaction (``sync_read`` on Dynamixel/Feetech,
    ``read_input_registers`` on Modbus, one ``get_observation()`` in
    LeapRobot).  Expressing that as six sequential ``read()`` calls pays
    six lock acquisitions and produces timestamps that drift by the
    inter-read latency, which at 100 Hz is the period itself.

    ``read_batch`` must return readings whose ``observed_at`` /
    ``monotonic_at`` reflect the *physical* sampling instant, not the
    moment each value was unpacked.  ``write_batch`` must be atomic at
    the bus level: either all channels receive their commanded values in
    one transaction, or the outcome reports which ones landed.
    """

    async def read_batch(self, channel_ids: tuple[str, ...]) -> BatchReading:
        """Read multiple channels in one atomic bus transaction."""
        ...

    async def write_batch(self, commands: tuple[tuple[str, Any], ...]) -> BatchWriteOutcome:
        """Write multiple channels in one atomic bus transaction.

        ``commands`` is a tuple of ``(channel_id, value)`` pairs.  Order
        is preserved but the transport may reorder for bus efficiency.
        """
        ...


@runtime_checkable
class RemoteControlTransport(Protocol):
    """Optional side-protocol for node-local control sessions (control.v1).

    Discovered via ``isinstance(transport, RemoteControlTransport)``. A
    transport that satisfies this protocol can delegate control loop
    execution to the remote node, with the host maintaining the session
    via lease renewals.

    The host opens a session, the node runs the ControlBus locally, and
    the host renews the lease at ``lease_s / 3`` intervals.  If renewal
    fails, the node executes its ``comm_loss_policy``.
    """

    async def open_control(
        self,
        *,
        device_id: str,
        mode: str,
        frequency_hz: float,
        channels: list[str],
        targets: Any = None,
        waypoints: Any = None,
        lease_s: float = 1.0,
        comm_loss_policy: str = "halt",
    ) -> dict[str, Any]:
        """Open a control session on the remote node.

        Returns ``{control_id, lease_s, expires_in_s}``.
        """
        ...

    async def renew_control(self, control_id: str) -> dict[str, Any]:
        """Renew the lease on a remote control session."""
        ...

    async def update_control(
        self, control_id: str, *, targets: Any = None, waypoints: Any = None,
        sequence: int | None = None, action_epoch: int | None = None,
        units: Mapping[str, str] | None = None,
        proposal_id: str = "", observation_ids: tuple[str, ...] = (),
        valid_for_s: float | None = None,
    ) -> dict[str, Any]:
        """Update exact targets under control.targets.v1 with a fresh payload permit."""
        ...

    async def close_control(self, control_id: str) -> dict[str, Any]:
        """Close a remote control session and return stats."""
        ...


@runtime_checkable
class RemoteControlRenewalTransport(Protocol):
    """Suspend liveness during amendment admission; only acceptance resumes it."""

    async def suspend_control_renewal(self, control_id: str) -> None: ...


@runtime_checkable
class RemoteControlStatusTransport(Protocol):
    """Optional owner-filtered status, separate from legacy control.v1 factories."""

    async def status_control(self, control_id: str) -> dict[str, Any]: ...


__all__ = [
    "RemoteControlStatusTransport",
    "RemoteControlRenewalTransport",
    "BatchReading",
    "BatchTransport",
    "BatchWriteOutcome",
    "RemoteControlTransport",
    "SIDE_EFFECT_COMMITTED",
    "SIDE_EFFECT_NONE",
    "SIDE_EFFECT_PARTIAL",
    "SIDE_EFFECT_UNKNOWN",
    "STOP_EFFECTS",
    "STOP_EFFECT_DEVICE_LATCHED",
    "STOP_EFFECT_HOLD",
    "STOP_EFFECT_NONE",
    "STOP_EFFECT_OUTPUT_OFF",
    "FrameReading",
    "FrameTransport",
    "HardwareTransport",
    "Reading",
    "TransportError",
    "TransportStatus",
    "WriteOutcome",
    "worst_side_effect_state",
]
