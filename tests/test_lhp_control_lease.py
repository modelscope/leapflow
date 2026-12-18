# Copyright (c) Alibaba, Inc. and its affiliates.
"""Tests for control.v1 lease/deadman and session management (P0-D / plan §Test).

Covers: open/renew/update/close; lease expiry triggering halt; TCP disconnect
triggering comm_loss_policy; hold-not-halt; cross-connection rejection; registry
guard for LHP transports.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from leapflow.hardware.lhp.control_sessions import (
    MAX_LEASE_S,
    MIN_LEASE_S,
    NodeSessions,
)

# ── Stubs ──────────────────────────────────────────────────────────────────


class _StubTransport:
    """Minimal transport that tracks halt calls."""

    halt_count: int = 0

    async def halt(self) -> None:
        self.halt_count += 1

    async def probe(self):
        from leapflow.hardware.transport import TransportStatus

        return TransportStatus(connected=True)


class _StubChannel:
    channel_id = "ch"
    is_writable = True
    is_readable = True
    direction = "readwrite"
    quantity = "test"
    unit = "unit"
    effect = "configure"
    envelope = SimpleNamespace(
        declared=False, min_value=0.0, max_value=100.0,
        requires_interlocks=(), reversible=True,
    )

    @property
    def interlock_channels(self) -> tuple:
        return ()


@dataclass
class _StubContext:
    device_id: str = "arm"
    channels: tuple = field(default_factory=lambda: (_StubChannel(),))
    transport: Any = field(default_factory=lambda: SimpleNamespace(kind="mock", config={}))


class _StubRegistry:
    """Minimal registry for control session tests."""

    def __init__(self, *, degraded: bool = False):
        self._contexts = {"arm": _StubContext()}
        self._transport = _StubTransport()
        self._degraded = degraded
        self._loop_running = False

    def context(self, device_id: str):
        return self._contexts.get(device_id)

    def contexts(self):
        return tuple(self._contexts.values())

    async def transport(self, device_id: str):
        return self._transport

    def is_device_degraded(self, device_id: str) -> bool:
        return self._degraded

    def start_control_loop(self, device_id, policy, *, config=None):
        self._loop_running = True

    def stop_control_loop(self, device_id) -> dict:
        self._loop_running = False
        result = {"stats": {"cycle_count": 42}}
        if getattr(self, "verified_stop", False):
            result.update(stop_effect="hold", stop_verified=True)
        return result


def _make_sessions(*, degraded: bool = False) -> tuple[NodeSessions, _StubRegistry]:
    reg = _StubRegistry(degraded=degraded)
    sessions = NodeSessions(reg)
    return sessions, reg


CONN_A = "conn-a-0001"
CONN_B = "conn-b-0002"


# ── Open / close lifecycle ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_open_and_close_lifecycle():
    sessions, reg = _make_sessions()
    result = await sessions.open(
        {"device_id": "arm", "mode": "pid", "frequency_hz": 100.0,
         "channels": ["ch"], "lease_s": 2.0, "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )
    assert result["ok"] is True
    assert "control_id" in result
    assert result["lease_s"] == 2.0
    cid = result["control_id"]

    # Close it
    close = await sessions.close({"control_id": cid}, connection_id=CONN_A)
    assert close["ok"] is True
    assert close["status"] == "stopped"
    assert close["reason"] == "close"
    assert "uptime_s" in close


@pytest.mark.asyncio
async def test_renew_extends_lease():
    sessions, _ = _make_sessions()
    result = await sessions.open(
        {"device_id": "arm", "mode": "pid", "lease_s": 1.0, "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )
    cid = result["control_id"]

    renew = await sessions.renew({"control_id": cid}, connection_id=CONN_A)
    assert renew["ok"] is True
    assert renew["expires_in_s"] > 0.5  # Just renewed, should have > 0.5s


@pytest.mark.asyncio
async def test_idle_update_is_refused_without_renewing_lease():
    sessions, _ = _make_sessions()
    result = await sessions.open(
        {"device_id": "arm", "mode": "pid", "lease_s": 2.0, "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )
    cid = result["control_id"]

    before = sessions._sessions[cid].last_renewed_at
    update = await sessions.update(
        {"control_id": cid, "targets": {"level": 50.0}},
        connection_id=CONN_A,
    )
    assert update["ok"] is False
    assert update["failure_code"] == "control_update_unsupported"
    assert sessions._sessions[cid].last_renewed_at == before
    await sessions.shutdown()


@pytest.mark.asyncio
async def test_status_reports_active_session():
    sessions, _ = _make_sessions()
    await sessions.open(
        {"device_id": "arm", "mode": "pid", "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )
    status = await sessions.status({"device_id": "arm"})
    assert status["ok"] is True
    assert len(status["sessions"]) == 1
    assert status["sessions"][0]["mode"] == "pid"


def _position_context():
    from leapflow.hardware.context import Channel, Envelope, HardwareContext

    return HardwareContext(device_id="arm", channels=(Channel(
        channel_id="joint", direction="readwrite", quantity="position", unit="rad", effect="actuate",
        envelope=Envelope(declared=True, min_value=-1.0, max_value=1.0, max_rate=10.0,
                          tolerance=.001, settling_time_s=.02)),))


@pytest.mark.parametrize("quantity,unit", [("angular_position", "rad"), ("angular_position", "deg"),
                                          ("linear_position", "mm"), ("linear_position", "m")])
def test_declared_position_is_embodied_without_unit_conversion(quantity, unit):
    from dataclasses import replace
    from leapflow.hardware.control_bus import ControlState
    from leapflow.hardware.target_policy import prepare_position_policy
    from leapflow.hardware.transport import BatchReading, Reading

    context = _position_context()
    context = replace(context, channels=(replace(context.channels[0], quantity=quantity, unit=unit),))
    policy = prepare_position_policy(context, {"targets": {"joint": .1}})
    state = ControlState.from_batch(BatchReading("arm", (Reading("arm", "joint", 0,
        quantity=quantity, unit=unit, monotonic_at=1),)), timestamp=1,
        cycle_number=0, cycle_dt_s=.1)
    command = policy.compute(state)
    assert state.joint_positions == {"joint": 0}
    assert not command.halt and command.joint_commands == {"joint": .1}


@pytest.mark.asyncio
async def test_local_control_tools_filter_status_and_stop_by_owner(tmp_path):
    from dataclasses import replace
    from leapflow.hardware.context import ContextProvenance, TransportRef
    from leapflow.hardware.registry import HardwareRegistry, HardwareSettings
    from leapflow.hardware.tools import HardwareTools
    from leapflow.security.approval import ApprovalDecision
    from leapflow.security.orchestrator import ApprovalOrchestrator
    from leapflow.tools.execution_context import ToolExecutionContext, set_tool_context, reset_tool_context

    context = replace(_position_context(), halt_supported=True,
        transport=TransportRef("simulated", {"values": {"joint": 0}}),
        provenance=ContextProvenance(verified_by="simulated declaration owner"))
    registry = HardwareRegistry(HardwareSettings(enabled=True, require_describe_before_write=False), providers=())
    registry.register_external_contexts("simulation", (context,))
    assert registry.load().admitted == ("arm",)
    async def human(request):
        return ApprovalDecision.ALLOW_ONCE
    tools = HardwareTools(registry, gate=ApprovalOrchestrator(SimpleNamespace(request_approval=human)))
    async def call(sid, method, **params):
        token = set_tool_context(ToolExecutionContext.from_strings(
            workspace_root=str(tmp_path / sid), session_id=sid))
        try:
            return await method(**params)
        finally:
            reset_tool_context(token)
    try:
        opened = await call("a", tools.control_start, device_id="arm", mode="pid",
                            frequency_hz=10, targets={"joint": .1})
        assert opened["ok"], opened
        assert (await call("b", tools.control_status, device_id="arm"))["status"] == "no_owned_loop"
        other = HardwareTools(registry, gate=tools._governor._gate)
        busy = await call("b", other.control_start, device_id="arm", mode="pid",
                          frequency_hz=10, targets={"joint": .2})
        assert busy["failure_code"] == "control_busy" and not other._local_controls
        assert (await call("b", other.control_stop, device_id="arm"))["failure_code"] == "not_session_owner"
        refused = await call("b", tools.control_stop, device_id="arm")
        assert not refused["ok"] and refused["failure_code"] == "not_session_owner"
        assert registry.control_loop_status("arm") is not None
        assert (await call("a", tools.control_status, device_id="arm"))["ok"]
        stopped = await call("a", tools.control_stop, device_id="arm")
        assert stopped["stop_verified"] is None
        assert tools._local_controls["arm"] == ("a", str(tmp_path / "a"))  # uncertainty cannot release ownership
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_declared_targets_update_apply_settle_and_rejections_do_not_renew():
    sessions, reg = _make_sessions()
    reg._contexts["arm"] = _position_context()
    result = await sessions.open({"device_id": "arm", "mode": "pid", "channels": ["joint"],
        "targets": {"joint": .1}, "units": {"joint": "rad"}, "lease_s": 2.0}, connection_id=CONN_A)
    assert result["ok"] and result["status"] == "accepted" and result["side_effect_state"] == "none"
    cid = result["control_id"]
    session = sessions._sessions[cid]
    policy = session.body._policy
    update = {"control_id": cid, "targets": {"joint": .2}, "units": {"joint": "rad"},
              "sequence": 1, "action_epoch": 0, "proposal_id": "target-1",
              "valid_for_s": 1.0, "observation_ids": ["observation-1"]}
    authorized = []
    accepted = await sessions.update(update, connection_id=CONN_A, authorize=lambda: authorized.append(1))
    assert accepted["ok"] and authorized == [1] and policy.receipt()["status"] == "accepted"
    command = policy.compute(_position_state(1.0, 0.0))
    assert command.joint_commands == {"joint": .2} and not command.halt
    assert policy.receipt()["status"] == "accepted"
    policy.on_dispatched(command, (("joint", .2),))
    assert policy.receipt()["status"] == "applied"
    policy.compute(_position_state(1.1, .2))
    policy.compute(_position_state(1.2, .2))
    assert policy.receipt()["status"] == "settled"
    renewed = session.last_renewed_at
    for mutation in ({}, {"sequence": 2, "action_epoch": 1}, {"sequence": 2, "units": {"joint": "deg"}},
                     {"sequence": 2, "targets": {"joint": 2.0}}):
        refused = await sessions.update({**update, **mutation}, connection_id=CONN_A,
                                       authorize=lambda: authorized.append(2))
        assert not refused["ok"] and session.last_renewed_at == renewed and authorized == [1]
    assert (await sessions.status({"control_id": cid}, connection_id=CONN_B))["sessions"] == []
    assert len((await sessions.status({"control_id": cid}, connection_id=CONN_A))["sessions"]) == 1
    await sessions.shutdown()


@pytest.mark.asyncio
async def test_position_policy_rejects_velocity_quantity_and_missing_feedback():
    from dataclasses import replace
    from leapflow.hardware.control_bus import ControlState
    from leapflow.hardware.target_policy import prepare_position_policy

    context = _position_context()
    params = {"channels": ["joint"], "mode": "pid", "targets": {"joint": .1}}
    with pytest.raises(ValueError):
        prepare_position_policy(replace(context, channels=(replace(context.channels[0], quantity="velocity"),)), params)
    policy = prepare_position_policy(context, params)
    assert policy.compute(ControlState(1.0, {}, {}, {}, 1, .1)).halt
    assert policy.receipt()["side_effect_state"] == "unknown"


def _position_state(now, value, *, quality="ok", age=0.0, contact=None):
    from leapflow.hardware.control_bus import ControlState
    from leapflow.hardware.transport import BatchReading, Reading

    rows = [Reading("arm", "joint", value, quantity="position", unit="rad",
                    quality=quality, monotonic_at=now - age)]
    if contact is not None:
        rows.append(Reading("arm", "force", contact, quantity="force", unit="N", monotonic_at=now))
    return ControlState.from_batch(BatchReading("arm", tuple(rows)), timestamp=now,
                                   cycle_number=1, cycle_dt_s=.1)


@pytest.mark.parametrize("quality,age", [("stale", 0), ("ok", 2), ("ok", -.1)])
def test_position_policy_requires_fresh_qualified_local_readings(quality, age):
    from leapflow.hardware.target_policy import prepare_position_policy

    policy = prepare_position_policy(_position_context(), {"targets": {"joint": .1}})
    state = _position_state(10, 0, quality=quality, age=age)
    assert state.readings["joint"].monotonic_at == 10 - age
    assert policy.compute(state).halt
    assert policy.receipt()["status"] == "halted"
    assert policy.receipt()["side_effect_state"] == "unknown"


def test_position_policy_enforces_declared_contact_and_partial_dispatch():
    from dataclasses import replace
    from leapflow.hardware.context import Channel, Envelope
    from leapflow.hardware.target_policy import prepare_position_policy

    context = _position_context()
    force = Channel("force", quantity="force", unit="N",
                    envelope=Envelope(declared=True, min_value=-2, max_value=2))
    context = replace(context, channels=(*context.channels, force))
    for contact in (None, 3):
        policy = prepare_position_policy(context, {"targets": {"joint": .1}})
        assert policy.compute(_position_state(10, 0, contact=contact)).halt
    policy = prepare_position_policy(context, {"targets": {"joint": .1}})
    command = policy.compute(_position_state(10, 0, contact=1))
    assert not command.halt
    policy.on_dispatched(command, ())
    assert policy.compute(_position_state(10.1, .1, contact=1)).halt
    assert policy.receipt()["status"] == "halted"


@pytest.mark.asyncio
async def test_initial_epoch_and_failed_policy_renewal():
    sessions, reg = _make_sessions()
    reg._contexts["arm"] = _position_context()
    opened = await sessions.open({"device_id": "arm", "targets": {"joint": .1},
                                  "action_epoch": 7}, connection_id=CONN_A)
    assert opened["ok"] and opened["action_epoch"] == 7
    cid = opened["control_id"]
    session = sessions._sessions[cid]
    accepted = await sessions.update({"control_id": cid, "targets": {"joint": .2},
                                     "sequence": 1, "action_epoch": 7,
                                     "proposal_id": "target-7", "valid_for_s": .5}, connection_id=CONN_A)
    assert accepted["ok"]
    session.body._policy.compute(_position_state(10, 0, quality="stale"))
    before = session.last_renewed_at
    assert not (await sessions.renew({"control_id": cid}, connection_id=CONN_A))["ok"]
    assert session.last_renewed_at == before
    closed = await sessions.close({"control_id": cid}, connection_id=CONN_A)
    assert closed["stop_verified"] is None and closed["side_effect_state"] == "unknown"
    await sessions.shutdown()


@pytest.mark.asyncio
async def test_update_expiry_before_authority_and_at_tick_adoption():
    from dataclasses import replace
    from leapflow.hardware.context import Interlock
    from leapflow.hardware.transport import Reading

    sessions, reg = _make_sessions()
    context = _position_context()
    context = replace(context, channels=(replace(context.channels[0], envelope=replace(
        context.channels[0].envelope, requires_interlocks=("ready",))),),
        interlocks=(Interlock("ready", "ready"),))
    reg._contexts["arm"] = context

    class DelayedInterlock(_StubTransport):
        delay = 0.0

        async def read(self, channel):
            await asyncio.sleep(self.delay)
            return Reading("arm", channel, True)

    reg._transport = DelayedInterlock()
    opened = await sessions.open({"device_id": "arm", "targets": {"joint": .1}}, connection_id=CONN_A)
    cid = opened["control_id"]
    session = sessions._sessions[cid]
    before = session.last_renewed_at
    authorized = []
    update = {"control_id": cid, "targets": {"joint": .2}, "sequence": 1,
              "action_epoch": 0, "proposal_id": "fresh-target", "valid_for_s": .01}
    try:
        reg._transport.delay = .02
        refused = await sessions.update(update, connection_id=CONN_A, authorize=lambda: authorized.append(1))
        assert refused["failure_code"] == "stale_control_update"
        assert authorized == [] and session.last_renewed_at == before
        reg._transport.delay = 0
        accepted = await sessions.update(update, connection_id=CONN_A, authorize=lambda: authorized.append(1))
        assert accepted["ok"] and authorized == [1]
        policy = session.body._policy
        deadline = policy._pending.admit_until
        command = policy.compute(_position_state(deadline + .01, 0))
        assert command.halt and command.joint_commands == {}
        assert policy.receipt()["status"] == "halted"
    finally:
        await sessions.shutdown()


@pytest.mark.asyncio
async def test_real_lhp_signed_updates_owner_binding_and_renewal_lifecycle():
    from leapflow.hardware.context import HardwareContext
    from leapflow.hardware.execution_authorization import ExecutionAuthorization, execution_authorization
    from leapflow.hardware.lhp.permit import PermitIssuer, PermitVerifier, generate_keypair, request_digest
    from leapflow.hardware.lhp.server import LhpNodeServer
    from leapflow.hardware.transports.lhp import LhpTransport

    _, reg = _make_sessions()
    reg._contexts["arm"] = _position_context()
    private, _ = generate_keypair()
    issuer = PermitIssuer(private)
    server = LhpNodeServer(reg, node_id="node", write_mode="permit_required",
        permit_verifier=PermitVerifier({issuer.key_id: issuer.public_key}, node_id="node"))
    transport = LhpTransport({"server": server, "remote_device_id": "arm", "permit_issuer": issuer})
    auth = ExecutionAuthorization(session_id="one", workspace="/workspace", approval_id="approved",
                                  effect="reversible", envelope_band="safe")
    try:
        await transport.open(HardwareContext(device_id="host-arm"))
        with execution_authorization(auth):
            opened = await transport.open_control(device_id="host-arm", mode="pid", frequency_hz=10,
                channels=["joint"], targets={"joint": .1}, lease_s=2)
        assert opened["ok"]
        cid = opened["control_id"]
        assert transport._renewal_task is not None
        update = {"control_id": cid, "sequence": 1, "action_epoch": 0, "targets": {"joint": .2},
                  "proposal_id": "target", "observation_ids": ["scene"], "valid_for_s": 1}
        permit = issuer.issue(audience="node", session_id="one", workspace="/workspace",
            approval_id="approved", digest=request_digest("control.update", update))
        before = server.sessions._sessions[cid].last_renewed_at
        tampered = await transport._client.request("control.update", {
            **update, "targets": {"joint": .3}, "permit": permit.to_dict()})
        assert not tampered["ok"] and tampered["failure_code"] == "permit_digest_mismatch"
        assert server.sessions._sessions[cid].last_renewed_at == before
        # A valid permit for a different logical caller on the same connection is not authority.
        other = issuer.issue(audience="node", session_id="other", workspace="/workspace",
            approval_id="approved", digest=request_digest("control.update", update))
        refused = await transport._client.request("control.update", {**update, "permit": other.to_dict()})
        assert refused["failure_code"] == "not_session_owner"
        with execution_authorization(auth):
            accepted = await transport.update_control(cid, targets={"joint": .2}, sequence=1,
                action_epoch=0, proposal_id="target", observation_ids=("scene",), valid_for_s=1)
        assert accepted["ok"] and accepted["observation_ids"] == ["scene"], accepted
        assert transport._renewal_task is not None
        before = server.sessions._sessions[cid].last_renewed_at
        with execution_authorization(auth):
            duplicate = await transport.update_control(cid, targets={"joint": .2}, sequence=1,
                action_epoch=0, proposal_id="target", valid_for_s=1)
        assert duplicate["failure_code"] == "stale_control_update"
        assert transport._renewal_task is None
        assert server.sessions._sessions[cid].last_renewed_at == before
        await transport.suspend_control_renewal(cid)
    finally:
        await transport.close()
        await server.sessions.shutdown()


# ── Cross-connection rejection ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_cross_connection_renew_rejected():
    sessions, _ = _make_sessions()
    result = await sessions.open(
        {"device_id": "arm", "mode": "pid", "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )
    cid = result["control_id"]

    renew = await sessions.renew({"control_id": cid}, connection_id=CONN_B)
    assert renew["ok"] is False
    assert renew["failure_code"] == "not_session_owner"


@pytest.mark.asyncio
async def test_cross_connection_update_rejected():
    sessions, _ = _make_sessions()
    result = await sessions.open(
        {"device_id": "arm", "mode": "pid", "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )
    cid = result["control_id"]

    update = await sessions.update({"control_id": cid}, connection_id=CONN_B)
    assert update["ok"] is False
    assert update["failure_code"] == "not_session_owner"


@pytest.mark.asyncio
async def test_cross_connection_close_rejected():
    sessions, _ = _make_sessions()
    result = await sessions.open(
        {"device_id": "arm", "mode": "pid", "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )
    cid = result["control_id"]

    close = await sessions.close({"control_id": cid}, connection_id=CONN_B)
    assert close["ok"] is False
    assert close["failure_code"] == "not_session_owner"


# ── Lease expiry / comm_loss_policy ───────────────────────────────────────


@pytest.mark.asyncio
async def test_lease_expiry_triggers_halt():
    sessions, reg = _make_sessions()
    result = await sessions.open(
        {"device_id": "arm", "mode": "pid", "lease_s": 0.2,
         "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )
    cid = result["control_id"]

    # Wait for the lease to expire + watchdog to fire
    await asyncio.sleep(0.5)

    # Device should have been halted exactly once
    assert reg._transport.halt_count == 1
    # Session should be halted
    session = sessions._sessions[cid]
    assert session.ended is True


@pytest.mark.asyncio
async def test_hold_policy_does_not_halt():
    sessions, reg = _make_sessions()
    result = await sessions.open(
        {"device_id": "arm", "mode": "pid", "lease_s": 0.2,
         "comm_loss_policy": "hold"},
        connection_id=CONN_A,
    )
    cid = result["control_id"]

    await asyncio.sleep(0.5)

    # Hold policy: loop stopped, but device NOT halted
    assert reg._transport.halt_count == 0
    session = sessions._sessions[cid]
    assert session.ended is True


@pytest.mark.asyncio
async def test_disconnect_triggers_comm_loss():
    sessions, reg = _make_sessions()
    await sessions.open(
        {"device_id": "arm", "mode": "pid", "lease_s": 5.0,
         "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )

    # Simulate connection drop
    await sessions.on_disconnect(CONN_A)

    assert reg._transport.halt_count == 1


@pytest.mark.asyncio
async def test_disconnect_other_connection_does_not_affect_session():
    sessions, reg = _make_sessions()
    await sessions.open(
        {"device_id": "arm", "mode": "pid", "lease_s": 5.0,
         "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )

    # Different connection disconnects
    await sessions.on_disconnect(CONN_B)

    assert reg._transport.halt_count == 0


# ── Precheck: degradation ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_degraded_device_rejected():
    sessions, _ = _make_sessions(degraded=True)
    result = await sessions.open(
        {"device_id": "arm", "mode": "pid", "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )
    assert result["ok"] is False
    assert result["failure_code"] == "device_degraded"


# ── Duplicate session rejection ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_duplicate_session_rejected():
    sessions, _ = _make_sessions()
    await sessions.open(
        {"device_id": "arm", "mode": "pid", "lease_s": 5.0,
         "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )

    result = await sessions.open(
        {"device_id": "arm", "mode": "pid", "lease_s": 5.0,
         "comm_loss_policy": "halt"},
        connection_id=CONN_B,
    )
    assert result["ok"] is False
    assert result["failure_code"] == "device_busy"


# ── Lease clamping ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_lease_clamped_to_bounds():
    sessions, _ = _make_sessions()

    # Too small → clamp to MIN
    r1 = await sessions.open(
        {"device_id": "arm", "mode": "pid", "lease_s": 0.01,
         "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )
    assert r1["ok"] is True
    assert r1["lease_s"] == MIN_LEASE_S

    # Clean up for next test
    await sessions.close({"control_id": r1["control_id"]}, connection_id=CONN_A)

    # Too large → clamp to MAX
    r2 = await sessions.open(
        {"device_id": "arm", "mode": "pid", "lease_s": 999.0,
         "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )
    assert r2["ok"] is True
    assert r2["lease_s"] == MAX_LEASE_S


# ── Unknown device / session ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_unknown_device_rejected():
    sessions, _ = _make_sessions()
    result = await sessions.open(
        {"device_id": "nonexistent", "mode": "pid", "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )
    assert result["ok"] is False
    assert result["failure_code"] == "unknown_device"


@pytest.mark.asyncio
async def test_renew_unknown_session_rejected():
    sessions, _ = _make_sessions()
    result = await sessions.renew(
        {"control_id": "not-real"},
        connection_id=CONN_A,
    )
    assert result["ok"] is False
    assert result["failure_code"] == "unknown_control_session"


# ── Registry guard: LHP transports must not run ControlBus locally ─────


def test_registry_refuses_lhp_control_bus():
    """Host registry raises RuntimeError if start_control_loop is called for LHP transport."""
    from leapflow.hardware.context import (
        HC_VERSION,
        Channel,
        Direction,
        HardwareContext,
        TransportRef,
    )
    from leapflow.hardware.registry import HardwareRegistry, HardwareSettings

    ctx = HardwareContext(
        device_id="remote",
        hc_version=HC_VERSION,
        display_name="Remote",
        transport=TransportRef(kind="lhp", config={"endpoint": "tcp://node:8767"}),
        channels=(
            Channel(
                channel_id="ch",
                direction=Direction.READWRITE.value,
                quantity="test",
                unit="unit",
            ),
        ),
    )

    class _StaticProvider:
        kind = "static"

        def discover(self):
            return (ctx,)

    registry = HardwareRegistry(
        HardwareSettings(enabled=True),
        providers=[_StaticProvider()],
    )
    registry.load()

    with pytest.raises(RuntimeError, match="LHP"):
        registry.start_control_loop("remote", object())


@pytest.mark.parametrize("kind", ["dispatch", "control"])
def test_verified_halt_settlement_is_device_scoped_and_keeps_active_claims(kind: str) -> None:
    sessions, _ = _make_sessions()
    if kind == "control":
        token = sessions.begin_control("arm", stop=lambda: None)
        sessions.finish_control(token, settled=False)
    else:
        token = sessions.begin_dispatch("arm")
        sessions.finish_dispatch(token, settled=False)
    other = sessions.begin_dispatch("other")
    sessions.finish_dispatch(other, settled=False)
    active = sessions.begin_dispatch("active")
    before = time.monotonic()
    assert sessions.busy_device(("arm",)) == "arm"
    assert sessions.settle_halt("arm", before=before, evidence="verified hold")
    assert sessions.busy_device(("arm",)) == ""
    assert sessions.busy_device(("other",)) == "other"
    assert not sessions.settle_halt("active", before=before, evidence="verified hold")
    assert sessions.busy_device(("active",)) == "active"
    sessions.finish_dispatch(active, settled=True)


class _ControlBench:
    """Production host governance and signed LHP; only the node device is a stub."""

    async def open(self):
        from dataclasses import replace
        from leapflow.hardware.context import ContextProvenance, TransportRef
        from leapflow.hardware.lhp.permit import PermitIssuer, PermitVerifier, generate_keypair
        from leapflow.hardware.lhp.server import LhpNodeServer
        from leapflow.hardware.registry import HardwareRegistry, HardwareSettings
        from leapflow.hardware.risk import build_risk_classifier
        from leapflow.hardware.tools import HardwareTools
        from leapflow.hardware.transports.lhp import LhpTransport
        from leapflow.security.approval import ApprovalDecision
        from leapflow.security.orchestrator import ApprovalOrchestrator
        from tests.test_hardware_governance import _StaticProvider

        _, self.node = _make_sessions()
        self.node.verified_stop = True
        self.node._contexts["arm"] = _position_context()
        private, _ = generate_keypair()
        issuer = PermitIssuer(private)
        self.server = LhpNodeServer(self.node, node_id="node", write_mode="permit_required",
            permit_verifier=PermitVerifier({issuer.key_id: issuer.public_key}, node_id="node"))
        context = replace(_position_context(), transport=TransportRef("lhp", {"remote_device_id": "arm"}),
                          provenance=ContextProvenance(verified_by="test declaration owner"), halt_supported=True)
        self.provider = _StaticProvider(context)
        self.host = HardwareRegistry(HardwareSettings(require_describe_before_write=False),
            providers=[self.provider], transport_factories={"lhp": lambda config: LhpTransport(
                {**config, "server": self.server, "permit_issuer": issuer})})
        self.host.load()
        self.requests = []
        self.on_prompt = None

        async def request_approval(request):
            self.requests.append(request)
            if self.on_prompt is not None:
                await self.on_prompt()
            return ApprovalDecision.ALLOW_SESSION

        self.gate = ApprovalOrchestrator(SimpleNamespace(request_approval=request_approval),
                                         risk_classifier=build_risk_classifier(self.host))
        self.tools = HardwareTools(self.host, gate=self.gate, session_id="owner")
        self.transport = await self.host.transport("arm")
        return self

    async def close(self):
        await self.transport.close()
        await self.server.sessions.shutdown()


@pytest.mark.asyncio
async def test_host_control_exact_consent_signed_open_and_amendment():
    from leapflow.tools.execution_context import ToolExecutionContext, set_tool_context, reset_tool_context

    bench = await _ControlBench().open()
    token = set_tool_context(ToolExecutionContext.from_strings(workspace_root="/workspace", session_id="owner"))
    try:
        plan = {"device_id": "arm", "mode": "trajectory", "frequency_hz": 10,
                "trajectory": [{"t": 0, "positions": {"joint": .1}},
                               {"t": 1, "positions": {"joint": .2}}]}
        opened = await bench.tools.control_start(**plan)
        assert opened["ok"] and opened["status"] == "accepted", opened
        cid = opened["control_id"]
        session = bench.server.sessions._sessions[cid]
        assert session.body._authority_scope[1:] == ("owner", "/workspace")
        policy = session.body._policy
        assert policy._pending.points == ((0.0, (.1,)), (1.0, (.2,)))
        assert len(bench.requests) == 1
        updated = await bench.tools.control_update(device_id="arm", control_id=cid,
            trajectory=[{"t": 0, "positions": {"joint": .3}}], units={"joint": "rad"},
            sequence=1, action_epoch=opened["action_epoch"], valid_for_s=.5, observation_ids=["scene"])
        assert updated["ok"] and updated["side_effect_state"] == "none", updated
        assert updated["observation_ids"] == ["scene"] and len(bench.requests) == 2
        assert policy._pending.points == ((0.0, (.3,)),)
        before = session.last_renewed_at
        refused = await bench.tools.control_update(device_id="arm", control_id=cid,
            trajectory=[{"t": 0, "positions": {"joint": .4}}], units={"joint": "rad"},
            sequence=1, action_epoch=opened["action_epoch"], valid_for_s=.5)
        assert refused["failure_code"] == "stale_control_update"
        assert session.last_renewed_at == before and bench.transport._renewal_task is None
        await bench.tools.control_stop(device_id="arm")
        # Exact same normalized plan can reuse its existing consent, never new targets.
        assert (await bench.tools.control_start(**plan))["ok"]
        assert len(bench.requests) == 2
        await bench.tools.control_stop(device_id="arm")
        changed = {**plan, "trajectory": [{"t": 0, "positions": {"joint": .5}}]}
        assert (await bench.tools.control_start(**changed))["ok"]
        assert len(bench.requests) == 3
    finally:
        reset_tool_context(token)
        await bench.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["declaration", "degraded", "expired", "closed"])
async def test_host_amendment_rechecks_after_real_consent(failure):
    from dataclasses import replace

    bench = await _ControlBench().open()
    try:
        opened = await bench.tools.control_start(device_id="arm", mode="pid", targets={"joint": .1})
        assert opened["ok"], opened
        cid = opened["control_id"]
        session = bench.server.sessions._sessions[cid]
        before = session.last_renewed_at

        async def during_consent():
            if failure == "declaration":
                context = bench.provider._contexts[0]
                bench.provider._contexts = (replace(context, model="updated"),)
                bench.host.load()
            elif failure == "degraded":
                bench.node._degraded = True
            elif failure == "expired":
                await asyncio.sleep(.03)
            else:
                await bench.tools.control_stop(device_id="arm")

        bench.on_prompt = during_consent
        result = await bench.tools.control_update(device_id="arm", control_id=cid, targets={"joint": .2},
            units={"joint": "rad"}, sequence=1, action_epoch=0, valid_for_s=.01 if failure == "expired" else .5)
        assert not result["ok"], result
        assert session.last_renewed_at == before
        assert bench.transport._renewal_task is None
        assert result["side_effect_state"] == "none"
        assert session.body._policy.receipt()["sequence"] == 0
    finally:
        await bench.close()


@pytest.mark.asyncio
async def test_host_start_changed_declaration_during_consent_never_opens():
    from dataclasses import replace

    bench = await _ControlBench().open()
    try:
        async def changed():
            bench.provider._contexts = (replace(bench.provider._contexts[0], model="updated"),)
            bench.host.load()

        bench.on_prompt = changed
        result = await bench.tools.control_start(device_id="arm", mode="pid", targets={"joint": .1})
        assert result["failure_code"] == "declaration_changed", result
        assert result["side_effect_state"] == "none" and not bench.server.sessions._sessions
    finally:
        await bench.close()


class _ControlReceiptBoundary:
    """Delay or lose only the wire reply, after the production node accepts."""

    def __init__(self, inner, *, lose=False):
        self.inner, self.lose = inner, lose
        self.accepted, self.release = asyncio.Event(), asyncio.Event()
        self.calls = []

    async def request(self, method, params=None, **kwargs):
        self.calls.append((method, dict(params or {})))
        result = await self.inner.request(method, params, **kwargs)
        if method == "control.open":
            self.accepted.set()
            if self.lose:
                raise OSError("reply lost after acceptance")
            await self.release.wait()
        return result

    async def close(self):
        await self.inner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["lost", "cancelled", "delayed"])
async def test_control_takeover_retains_unknown_start_and_stops_late_receipt(failure):
    from leapflow.tools.execution_context import ToolExecutionContext, set_tool_context, reset_tool_context

    bench = await _ControlBench().open()
    boundary = _ControlReceiptBoundary(bench.transport._client, lose=failure == "lost")
    bench.transport._client = boundary
    token = set_tool_context(ToolExecutionContext.from_strings(workspace_root="/workspace", session_id="owner"))
    task = asyncio.create_task(bench.tools.control_start(device_id="arm", mode="pid", targets={"joint": .1}))
    try:
        await asyncio.wait_for(boundary.accepted.wait(), 1)
        if failure == "cancelled":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        if failure == "lost":
            result = await task
            assert not result["ok"] and result["side_effect_state"] == "unknown"
        state = await bench.tools.control_status(device_id="arm")
        assert state["status"] == "startup_unconfirmed"
        refused = await bench.tools.control_stop(device_id="arm")
        assert refused["failure_code"] == "control_start_unconfirmed"
        assert (await bench.tools.control_start(device_id="arm", mode="pid", targets={"joint": .1}))["failure_code"] == "control_busy"
        assert not any(method == "control.close" for method, _ in boundary.calls)
        if failure == "delayed":
            boundary.release.set()
            interrupted = await task
            assert interrupted["failure_code"] == "control_start_interrupted"
            assert interrupted["stop"]["stop_verified"] is True
            cid = interrupted["stop"]["control_id"]
            assert [params for method, params in boundary.calls if method == "control.close"] == [{"control_id": cid}]
            assert "arm" not in bench.tools._remote_controls
        else:
            assert bench.tools._remote_controls["arm"][1]["interrupted"]
            assert bench.transport._renewal_task is None
    finally:
        boundary.release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        reset_tool_context(token)
        await bench.close()


@pytest.mark.asyncio
async def test_control_ownership_includes_workspace_and_unverified_stop_survives_empty_status():
    from leapflow.tools.execution_context import ToolExecutionContext, set_tool_context, reset_tool_context

    bench = await _ControlBench().open()
    owner = ToolExecutionContext.from_strings(workspace_root="/workspace", session_id="owner")
    token = set_tool_context(owner)
    try:
        opened = await bench.tools.control_start(device_id="arm", mode="pid", targets={"joint": .1})
        assert opened["ok"]
        other = set_tool_context(ToolExecutionContext.from_strings(workspace_root="/other", session_id="owner"))
        try:
            assert (await bench.tools.control_status(device_id="arm"))["status"] == "no_owned_loop"
            assert (await bench.tools.control_stop(device_id="arm"))["failure_code"] == "not_session_owner"
            assert (await bench.tools.control_update(device_id="arm"))["failure_code"] == "not_session_owner"
        finally:
            reset_tool_context(other)
        bench.node.verified_stop = False
        stopped = await bench.tools.control_stop(device_id="arm")
        assert stopped["stop_verified"] is None and "arm" in bench.tools._remote_controls
        status = await bench.tools.control_status(device_id="arm")
        assert status["sessions"] == []
        assert "arm" in bench.tools._remote_controls
        assert (await bench.tools.control_start(device_id="arm", mode="pid", targets={"joint": .1}))["failure_code"] == "control_busy"
    finally:
        reset_tool_context(token)
        await bench.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["start", "update"])
async def test_obsolete_control_proposal_rechecked_after_real_approval(operation):
    from leapflow.llm.services.protocol import ServiceError
    from leapflow.tools.execution_context import ToolExecutionContext, set_tool_context, reset_tool_context

    bench = await _ControlBench().open()
    invalid = False
    def check():
        if invalid:
            raise ServiceError("obsolete proposal", code="model_capability_removed")
    token = set_tool_context(ToolExecutionContext.from_strings(workspace_root="/workspace", session_id="owner", execution_check=check))
    try:
        if operation == "update":
            opened = await bench.tools.control_start(device_id="arm", mode="pid", targets={"joint": .1})
            assert opened["ok"]
        async def invalidate():
            nonlocal invalid
            invalid = True
        bench.on_prompt = invalidate
        with pytest.raises(ServiceError, match="obsolete proposal"):
            if operation == "start":
                await bench.tools.control_start(device_id="arm", mode="pid", targets={"joint": .1})
            else:
                await bench.tools.control_update(device_id="arm", control_id=opened["control_id"],
                    targets={"joint": .2}, units={"joint": "rad"}, sequence=1, action_epoch=0, valid_for_s=.5)
        if operation == "start":
            assert not bench.server.sessions._sessions and not bench.tools._remote_controls
        else:
            session = bench.server.sessions._sessions[opened["control_id"]]
            assert session.body._policy.receipt()["sequence"] == 0
            await bench.tools.control_stop(device_id="arm")
    finally:
        reset_tool_context(token)
        await bench.close()


# ── Shutdown ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_shutdown_stops_all_sessions():
    sessions, reg = _make_sessions()
    await sessions.open(
        {"device_id": "arm", "mode": "pid", "lease_s": 10.0,
         "comm_loss_policy": "halt"},
        connection_id=CONN_A,
    )
    assert len(sessions._sessions) == 1

    await sessions.shutdown()
    assert len(sessions._sessions) == 0
