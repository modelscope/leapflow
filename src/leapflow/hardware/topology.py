# Copyright (c) Alibaba, Inc. and its affiliates.
"""Read-only topology projection from existing declaration and fleet owners."""
from __future__ import annotations

import json
import math
import time
from typing import Any, Iterable, Mapping

TOPOLOGY_GUIDANCE = (
    "Declared existence, delivered observations, measurement suitability, and permission are distinct. "
    "Missing streaming inventory does not disprove a fresh capture. Host raw-channel writability does not "
    "grant or deny node-native skill permits. Compare complete task-equivalent capability chains using "
    "declared requires/provides and bindings, including snapshot plus lift when supported. One missing "
    "locator or qualified grasp skill is not a whole-task prohibition. Native admission, calibration, "
    "consent and permits still apply; inventory is not task success. Expand hw_skill_list for current "
    "argument-specific declarations; prompt projection performs no sensor I/O."
)


def topology_view(registry: Any, *, fleet: Any = None, skill_catalog: Iterable[Mapping[str, Any]] = (),
                  resource_ids: tuple[str, ...] = (), workcells: tuple[str, ...] = (),
                  max_devices: int = 8) -> dict[str, Any]:
    """Project authoritative identities without copying connection secrets or session grants."""
    contexts = tuple(registry.contexts())
    nodes = tuple(fleet.topology().nodes) if fleet is not None else ()
    now = time.monotonic()
    ownership = {node.host_device_id(device): node.node_id for node in nodes for device in node.device_ids}
    catalog = list(skill_catalog)
    cells = [dict(cell) for cell in catalog if not workcells or cell.get("workcell") in workcells]
    wanted = set(resource_ids)
    for cell in cells:
        if not workcells:
            continue
        node_id = str(cell.get("workcell", "")).split("/", 1)[0]
        roles = cell.get("roles", {})
        if isinstance(roles, Mapping):
            for binding in roles.values():
                local = binding if isinstance(binding, str) else binding.get("device_id", "") if isinstance(binding, Mapping) else ""
                node = next((node for node in nodes if node.node_id == node_id), None)
                if local:
                    wanted.add(node.host_device_id(local) if node else str(local))
    # Deterministic selection follows task resources, never registry insertion order.
    selected = sorted(contexts, key=lambda ctx: (ctx.device_id not in wanted, ctx.device_id))[:max_devices]
    devices = []
    for ctx in selected:
        channels = []
        for channel in getattr(ctx, "channels", ())[:16]:
            summary = registry.channel_summary(ctx.device_id, channel.channel_id)
            sample = registry.latest_sample(ctx.device_id, channel.channel_id)
            metadata = {key: summary[key] for key in ("samples", "dropped", "quality", "stale")
                        if isinstance(summary, Mapping) and key in summary}
            channels.append({"channel": channel.channel_id, "direction": channel.direction,
                "effect": channel.effect, "quantity": channel.quantity, "unit": channel.unit,
                "representation": channel.representation, "privacy": channel.privacy,
                "schema": channel.envelope.to_dict(), "declared_streaming": channel.is_streaming,
                "delivery": "sample_present" if sample is not None else "not_observed_in_local_ring",
                "source_time": getattr(sample, "observed_at", None), "timebase": "host_wall_clock",
                "source_identity": {"device": ctx.device_id, "channel": channel.channel_id,
                    "sequence": getattr(sample, "sequence", None),
                    "acquisition_epoch": getattr(sample, "acquisition_epoch", "")},
                "summary": metadata, "calibration": "not declared on this channel projection",
                "uncertainty": "not established by delivery", "validity": "source/declared freshness dependent",
                "measurement_suitability": "task/frame/calibration dependent; not inferred",
                "permission": "ordinary read/privacy or governed host write admission"})
        devices.append({"device": ctx.device_id, "node": ownership.get(ctx.device_id, ""),
            "declared": True, "degraded": registry.is_device_degraded(ctx.device_id),
            "raw_writable_channels": len(ctx.writable_channels), "channels": channels,
            "omitted_channels": max(0, len(getattr(ctx, "channels", ())) - len(channels)),
            "control": registry.control_loop_status(ctx.device_id),
            "provenance": ctx.provenance.to_dict() if getattr(ctx, "provenance", None) else {}})
    return {"guidance": TOPOLOGY_GUIDANCE,
        "nodes": [{"node": node.node_id, "status": node.status,
                   "heartbeat_age_s": max(0.0, now - node.last_heartbeat)
                       if math.isfinite(node.last_heartbeat) and 0 < node.last_heartbeat <= now else None,
                   "heartbeat_timebase": "host_monotonic_interval_not_observation_time",
                   "declarations": node.declarations} for node in nodes[:32]],
        "omitted_nodes": max(0, len(nodes) - 32),
        "devices": devices, "workcells": cells[:16],
        "omitted_devices": max(0, len(contexts) - len(devices)), "omitted_workcells": max(0, len(cells) - 16),
        "unresolved_resources": sorted(wanted - {ctx.device_id for ctx in contexts}),
        "omitted_requested_resources": sorted(wanted & {ctx.device_id for ctx in contexts} -
            {row["device"] for row in devices}),
        "unresolved_workcells": sorted(set(workcells) - {str(cell.get("workcell")) for cell in cells}),
        "catalog_status": "previously_observed_declarations" if catalog else "not_observed; use hw_skill_list",
        "source": "registry/fleet/native_skill_catalog", "sensor_io": False}


def compact_topology(view: Mapping[str, Any], *, max_chars: int = 6000) -> dict[str, Any]:
    """Bound whole declarations, preserving delivery evidence and expansion references."""
    result = {**view, "devices": [], "workcells": [], "nodes": list(view.get("nodes", ()))[:8]}
    result.pop("guidance", None)
    result["detail"] = "hw_context_snapshot; hw_skill_list(node, skill) for omitted declarations"
    result["omitted_nodes"] = view.get("omitted_nodes", 0) + len(view.get("nodes", ())) - len(result["nodes"])
    for device in view.get("devices", ()):
        row = {**device, "channels": []}
        for channel in device.get("channels", ()):
            schema = channel.get("schema", {})
            row["channels"].append({**channel, "schema": {key: value for key, value in schema.items()
                if key != "notes" and value is not None and value != [] and value != ""}})
        result["devices"].append(row)
    for cell in view.get("workcells", ()):
        result["workcells"].append({key: value for key, value in cell.items() if key in {
            "workcell", "roles", "calibration_status", "calibration_stale", "native_write_mode",
            "catalog_observed_at", "catalog_timebase", "catalog_current", "permission", "skills",
            "omitted_skills", "catalog_omitted_workcells"}})
    while len(json.dumps(result, ensure_ascii=False)) > max_chars:
        # Preserve the first (task-prioritized) chain; retire excess detail before whole devices.
        device = next((row for row in reversed(result["devices"]) if row["channels"]), None)
        cell = next((row for row in reversed(result["workcells"]) if row.get("skills")), None)
        if cell is not None:
            cell["skills"] = list(cell["skills"])[:-1]
            cell["omitted_skills"] = cell.get("omitted_skills", 0) + 1
        elif device is not None:
            device["channels"].pop()
            device["omitted_channels"] = device.get("omitted_channels", 0) + 1
        elif result["workcells"]:
            result["workcells"].pop()
            result["omitted_workcells"] = result.get("omitted_workcells", 0) + 1
        elif result["devices"]:
            retired = result["devices"].pop()
            result["omitted_devices"] = result.get("omitted_devices", 0) + 1
            result.setdefault("omitted_device_refs", []).append(retired["device"])
            if len(result["omitted_device_refs"]) > 8:
                result["omitted_device_refs"] = result["omitted_device_refs"][:8]
        elif result["nodes"]:
            result["nodes"].pop()
            result["omitted_nodes"] += 1
        else:
            return {"omitted": "topology exceeds projection budget", "detail": result["detail"], "sensor_io": False}
    return result
