# Copyright (c) Alibaba, Inc. and its affiliates.
"""Governed amendments of caller-owned remote loops through the existing tool gate."""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import replace
from typing import Any, Mapping

from leapflow.hardware.execution_authorization import execution_authorization
from leapflow.hardware.target_policy import prepare_position_policy
from leapflow.hardware.transport import (
    SIDE_EFFECT_NONE, SIDE_EFFECT_UNKNOWN, RemoteControlRenewalTransport,
    RemoteControlStatusTransport, RemoteControlTransport,
)


def control_plan_digest(context: Any, mode: str, frequency_hz: float,
                        targets: Mapping[str, float], waypoints: Any,
                        params: Mapping[str, Any]) -> str:
    """Bind consent to the plan, device declaration and declared execution options.

    Only the digest enters approval metadata; transport secrets and media never do.
    """
    payload = {"declaration": context.to_dict(), "mode": mode,
               "frequency_hz": frequency_hz, "targets": targets, "waypoints": waypoints,
               "gains": params.get("gains", {}), "lease_s": params.get("lease_s", 1.0),
               "comm_loss_policy": params.get("comm_loss_policy", "halt")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


async def update_remote_control(tools: Any, params: Mapping[str, Any]) -> dict[str, Any]:
    started_at = time.monotonic()
    device = str(params.get("device_id") or "")
    owned = tools._remote_controls.get(device)
    identity = tools._session_identity()
    if owned is None or owned[0] != tools._control_owner() or not identity:
        return tools._refusal(device, "", "not_session_owner", "Open this device's control session from the same caller first.")
    original = owned[1]
    if not original.get("control_id") or original.get("interrupted"):
        return tools._refusal(device, "", "control_start_unconfirmed",
            "Reconcile the interrupted or unconfirmed start before proposing an amendment.",
            side_effect_state=SIDE_EFFECT_UNKNOWN)
    control_id = str(params.get("control_id") or "")
    if control_id != original["control_id"]:
        return tools._refusal(device, "", "not_session_owner", "The control id does not belong to this caller and device.")
    sequence, epoch = params.get("sequence"), params.get("action_epoch")
    try:
        transport = tools._registry.get_open_transport(device)
        if (not isinstance(transport, RemoteControlTransport) or not isinstance(transport, RemoteControlStatusTransport)
                or not getattr(transport, "control_targets_supported", False)):
            return tools._refusal(device, "", "control_update_unsupported", "Node must advertise control.targets.v1 and owner-filtered status.")
        if not params.get("dry_run"):
            if not isinstance(transport, RemoteControlRenewalTransport):
                return tools._refusal(device, "", "control_update_unsupported", "Transport must support suspension during amendment admission.")
            await transport.suspend_control_renewal(control_id)
        status = await transport.status_control(control_id)
    except Exception as exc:
        return tools._refusal(device, "", "control_status_failed", str(exc))
    if type(sequence) is not int or sequence <= 0 or type(epoch) is not int or epoch != original["action_epoch"]:
        return tools._refusal(device, "", "stale_control_update", "Supply an increasing integer sequence and the admitted action epoch.")
    valid_for = params.get("valid_for_s")
    if (type(valid_for) not in (float, int) or not math.isfinite(valid_for)
            or not 0 < valid_for <= original["lease_s"]):
        return tools._refusal(device, "", "invalid_control_target", "Supply positive finite validity no longer than the admitted lease.")
    sessions = status.get("sessions", [])
    if not status.get("ok") or len(sessions) != 1 or not sessions[0].get("running"):
        return tools._refusal(device, "", "session_halted", "Verify node state and open a fresh control session.")
    receipt = sessions[0].get("receipt", {})
    if receipt.get("failure") or sequence <= receipt.get("sequence", 0):
        return tools._refusal(device, "", "stale_control_update", "A newer target or uncertain effect exists; verify node state before resuming.")
    plan = dict(params, mode=original["mode"], frequency_hz=original["frequency_hz"])
    feasibility = await tools._check_control_feasibility(plan)
    if not feasibility.ok:
        return feasibility.error
    if tuple(ch.channel_id for ch, _ in feasibility.resolved) != tuple(original["channels"]):
        return tools._refusal(device, "", "invalid_control_target", "An amendment must preserve the admitted channel set.")
    units = {ch.channel_id: ch.unit for ch, _ in feasibility.resolved}
    if params.get("units") != units:
        return tools._refusal(device, "", "invalid_control_target", "Supply the exact declared channel units.")
    payload = {"channels": original["channels"], "mode": original["mode"], "units": units,
               "targets": dict(feasibility.targets),
               "waypoints": tuple((t, dict(values)) for t, values in feasibility.waypoints),
               "proposal_id": feasibility.descriptor.action_id,
               "observation_ids": params.get("observation_ids", []), "valid_for_s": valid_for}
    try:
        prepare_position_policy(feasibility.context, payload)
    except (ValueError, KeyError, TypeError) as exc:
        return tools._refusal(device, "", "invalid_control_target", str(exc))
    if feasibility.interlocks_failed:
        return tools._not_ready(feasibility.context, feasibility.resolved[0][0], feasibility.interlocks_failed)
    digest = hashlib.sha256(json.dumps({**payload, "control_id": control_id, "sequence": sequence,
        "action_epoch": epoch, "plan_digest": feasibility.descriptor.metadata["target_digest"]},
        sort_keys=True).encode()).hexdigest()
    descriptor = replace(feasibility.descriptor, metadata={**feasibility.descriptor.metadata,
                         "grant_identity": "control.update:" + digest, "target_digest": digest})
    if feasibility.dry_run:
        return {"ok": True, "preview": True, "side_effect_state": SIDE_EFFECT_NONE, "target_digest": digest}
    allowed, denial, _ = await tools._evaluate(descriptor)
    if not allowed:
        return tools._refusal(device, "", "approval_denied", denial)
    # A changed declaration during a human wait cannot inherit the old approval.
    if (tools._registry.context(device) is not feasibility.context
            or tools._remote_controls.get(device) is not owned or original.get("interrupted")
            or tools._registry.get_open_transport(device) is not transport):
        return tools._refusal(device, "", "declaration_changed", "Describe and re-admit the current declaration and control session.")
    current = await tools._check_control_feasibility(plan)
    if not current.ok:
        return current.error
    if (current.context is not feasibility.context
            or current.descriptor.metadata["target_digest"] != feasibility.descriptor.metadata["target_digest"]):
        return tools._refusal(device, "", "declaration_changed", "Describe and re-admit the current declaration.")
    if current.interlocks_failed:
        return tools._not_ready(current.context, current.resolved[0][0], current.interlocks_failed)
    remaining = valid_for - (time.monotonic() - started_at)
    if remaining <= 0:
        return tools._refusal(device, "", "stale_control_update", "Target expired while awaiting admission; propose a fresh target.")
    from leapflow.tools.execution_context import check_current_execution

    check_current_execution()
    try:
        with execution_authorization(tools._authorization(descriptor)):
            result = await transport.update_control(control_id, targets=payload["targets"],
                waypoints=payload["waypoints"] if original["mode"] == "trajectory" else None,
                sequence=sequence, action_epoch=epoch, units=units,
                proposal_id=payload["proposal_id"], observation_ids=tuple(payload["observation_ids"]),
                valid_for_s=remaining)
    except Exception as exc:
        return tools._refusal(device, "", "control_update_failed", str(exc), side_effect_state=SIDE_EFFECT_UNKNOWN)
    tools._audit.record(action="control_update", device=device, value=digest,
                        outcome="accepted" if result.get("ok") else "refused", identity=identity)
    return {**result, "device_id": device}
