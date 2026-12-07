# Copyright (c) Alibaba, Inc. and its affiliates.
"""`leap hw` — inspect hardware and intervene in it directly (Phase 1.4).

Two planes share one command group:

* **Read / estop** (``list``/``describe``/``read``/``status``/``estop``) reuse the
  production ``HardwareTools`` handlers against a registry built in this process.
  That registry deliberately runs with persistence and streaming *off*: leapd is
  the single writer of the session DuckDB reading store (Phase 0.5), so a one-shot
  CLI command must never open it for writing, and it must not start a sampling
  loop of its own. Live reads still work — they open a transport on demand — while
  sampled history stays with leapd.

* **pause / resume** control the sampling lifecycle, which only ever runs inside
  leapd. When a healthy daemon is present the command routes through the
  ``hardware.pause`` / ``hardware.resume`` RPCs; without one it fails closed with an
  actionable hint rather than pretending to pause a loop that an in-process command
  never starts.

Every subcommand accepts ``--json`` for machine-readable output and returns a
non-zero exit code whenever the structured result reports ``ok`` is false.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from leapflow.config import load_config
from leapflow.daemon.client import DaemonClient, DaemonUnavailableError

logger = logging.getLogger(__name__)

# ── ANSI colors (mirrors the palette used by `leap host`) ────────────────────

_RESET = "\033[0m"
_DIM = "\033[2m"
_BOLD = "\033[1m"
_GREEN = "\033[32m"
_RED = "\033[31m"
_YELLOW = "\033[33m"
_CYAN = "\033[1;36m"

# Subcommands that read the device on demand or halt it, served in-process.
_LOCAL_ACTIONS = frozenset({"list", "describe", "read", "status", "estop"})
# Subcommands that steer the daemon-owned sampling loop.
_SAMPLING_ACTIONS = frozenset({"pause", "resume"})
# Subcommands that operate on recorded data, no registry required.
_OFFLINE_ACTIONS = frozenset({"replay"})
# Verification subcommands (in-process, write verified.json).
_VERIFICATION_ACTIONS = frozenset({"verify", "validate"})
# Onboarding subcommands (in-process, template/probe/commission).
_ONBOARDING_ACTIONS = frozenset({"init", "probe", "commission"})


def _ok(msg: str) -> None:
    print(f"  {_GREEN}\u2713{_RESET} {msg}")


def _fail(msg: str) -> None:
    print(f"  {_RED}\u2717{_RESET} {msg}")


def _warn(msg: str) -> None:
    print(f"  {_YELLOW}!{_RESET} {msg}")


def _info(msg: str) -> None:
    print(f"  {_DIM}{msg}{_RESET}")


# ── Registry / daemon discovery (module-level so tests can substitute them) ──


def _build_local_registry(settings: Any, *, owner_store: bool = True) -> Any:
    """Return a loaded registry for in-process reads, or None when hardware is off.

    Persistence and streaming are forced off: this process is not leapd, so it must
    neither open the single-writer reading store nor start a sampling loop (Phase
    0.5). On-demand reads and estop do not depend on either. A read plane
    (``owner_store=False``) also leaves the instrument store to leapd: restart
    reconciliation of persisted physical models reads it, and while the owner holds
    it that read can only fail against the lock it has no right to lift.
    """
    from leapflow.hardware.registry import HardwareRegistry, HardwareSettings

    policy = HardwareSettings.from_settings(settings)
    if not policy.enabled:
        return None
    from leapflow.llm.services.composition import model_transport_factories
    from leapflow.llm.services.runtime import ModelServiceRuntime

    owner = ModelServiceRuntime.from_settings(settings)
    policy = replace(policy, persist_readings=False, stream_enabled=False)
    if not owner_store:
        policy = replace(policy, instrument_db_path="")
    registry = HardwareRegistry(policy, transport_factories=model_transport_factories(
        owner, settings, lambda: registry.evidence_store))
    registry.scope.async_effect(owner.aclose)
    registry.load()
    return registry


def _discover_daemon(settings: Any) -> Any:
    """Return healthy leapd discovery info with a usable socket, else None."""
    from leapflow.daemon.lifecycle import DaemonInfo

    info = DaemonInfo.discover(settings.runtime_dir)
    if getattr(info, "is_healthy", False) and getattr(info, "sock_path", None) is not None:
        return info
    return None


# ── Entry point ──────────────────────────────────────────────────────────────


def cmd_hardware(args: argparse.Namespace) -> int:
    """Route ``leap hw`` subcommands. Synchronous shell around an async worker."""
    action = getattr(args, "hw_action", None)
    if action is None:
        _print_usage()
        return 1
    try:
        return asyncio.run(_dispatch(args, action))
    except KeyboardInterrupt:  # pragma: no cover - interactive interrupt
        sys.stderr.write("\n\033[2m\u2192 Interrupted\033[0m\n")
        return 130


async def _dispatch(args: argparse.Namespace, action: str) -> int:
    json_mode = bool(getattr(args, "json", False))
    if action == "board":
        from leapflow.cli.commands.hardware_board import run_board

        return run_board(args, load_config(), json_mode)
    if action in _LOCAL_ACTIONS:
        return await _run_local(action, args, json_mode)
    if action in _SAMPLING_ACTIONS:
        return await _run_sampling_control(action, args, json_mode)
    if action in _OFFLINE_ACTIONS:
        return _run_offline(action, args, json_mode)
    if action == "serve":
        return await _run_serve(args)
    if action == "stop":
        return await _run_stop(args, json_mode)
    if action == "validate" and getattr(args, "workcells", None) is not None:
        from leapflow.cli.commands.hardware_workcells import run_workcell_validation

        return run_workcell_validation(args, load_config(), json_mode)
    if action in _VERIFICATION_ACTIONS:
        return await _run_verification(action, args, json_mode)
    if action == "permit-key":
        return _run_permit_key(args, json_mode)
    if action == "fleet":
        return await _run_fleet(args, json_mode)
    if action in _ONBOARDING_ACTIONS:
        return await _run_onboarding(action, args, json_mode)
    _fail(f"Unknown hw action: {action}")
    return 1


# ── Edge runtime (node side) ─────────────────────────────────────────────


async def _run_serve(args: argparse.Namespace) -> int:
    """Serve this machine's devices as an LHP node, until interrupted."""
    from leapflow.hardware.lhp.protocol import is_valid_device_id
    from leapflow.hardware.lhp.runtime import resolve_endpoint_args, serve_node

    node_id, token = resolve_endpoint_args(
        str(getattr(args, "node_id", "") or ""), str(getattr(args, "token", "") or "")
    )
    if not is_valid_device_id(node_id):
        _fail(
            "serve requires a node id matching [a-z0-9_]+ "
            "(--node-id, or LEAPFLOW_LHP_NODE_ID)"
        )
        return 1
    from leapflow.logging_setup import init_node_logging

    log_path = init_node_logging(
        load_config(),
        log_file=str(getattr(args, "log_file", "") or ""),
        verbose=bool(getattr(args, "verbose", False)),
    )
    if log_path is not None:
        # stderr, not stdout: stdout carries the machine-readable ready line.
        sys.stderr.write(f"node log: {log_path}\n")
    try:
        return await serve_node(
            node_id=node_id,
            host=str(getattr(args, "host", "") or "127.0.0.1"),
            port=int(getattr(args, "port", 0)),
            unix_path=str(getattr(args, "unix_path", "") or ""),
            token=token,
        )
    except Exception:
        # The node's own log is where a field failure is read afterwards, so the
        # reason it died belongs there, not only on a console nobody kept.
        logger.critical("LHP node %r exited on an unhandled error", node_id, exc_info=True)
        raise


async def _run_stop(args: argparse.Namespace, json_mode: bool) -> int:
    """Stop only the selected local node; never initialize a second hardware owner."""
    import math
    import os

    from leapflow.hardware.lhp.node_lifecycle import (
        DEFAULT_STOP_TIMEOUT_S, NODE_ID_ENV, StopResult, discover_nodes, stop_node,
    )
    from leapflow.hardware.lhp.protocol import is_valid_device_id

    node_id = str(getattr(args, "node_id", "") or os.environ.get(NODE_ID_ENV, "")).strip()
    timeout_s = float(getattr(args, "timeout", DEFAULT_STOP_TIMEOUT_S))
    if sys.platform == "win32":
        return _emit_result("stop", StopResult(
            ok=False, status="unsupported_platform", detail="Graceful node stop is supported on POSIX systems only.",
        ).to_dict(), json_mode)
    if (node_id and not is_valid_device_id(node_id)) or not math.isfinite(timeout_s) or timeout_s <= 0:
        return _emit_result("stop", StopResult(
            ok=False, status="invalid_args", detail="Use a valid --node-id and a positive, finite --timeout.",
        ).to_dict(), json_mode)
    try:
        settings = load_config()
        nodes = await asyncio.to_thread(discover_nodes, settings.runtime_dir, node_id)
    except (OSError, ValueError) as exc:
        logger.error("Local node discovery failed", exc_info=True)
        return _emit_result("stop", StopResult(
            ok=False, status="discovery_failed", detail=f"Cannot discover local nodes: {type(exc).__name__}; no stop requested.",
        ).to_dict(), json_mode)
    if not nodes:
        return _emit_result("stop", StopResult(
            ok=True, status="not_running", detail="No matching local node is running in this profile; no service action taken.",
        ).to_dict(), json_mode)
    if len(nodes) != 1:
        candidates = ", ".join(f"{node.node_id or '(unknown id)'} (pid {node.pid})" for node in nodes)
        return _emit_result("stop", StopResult(
            ok=False, status="ambiguous_node",
            detail=f"Multiple local nodes match: {candidates}. Select one with --node-id or the correct profile; no stop requested.",
        ).to_dict(), json_mode)
    if not json_mode:
        print("Warning: stopping the node cancels work and disconnects hardware. This is NOT power-off; physical arm/grip state is unverified afterward.", flush=True)
        print(f"Waiting up to {timeout_s:g}s for {nodes[0].node_id} and its workers to stop...", flush=True)
    result = await asyncio.to_thread(stop_node, nodes[0], timeout_s=timeout_s)
    return _emit_result("stop", result.to_dict(), json_mode)


# ── Read / estop plane ─────────────────────────────────────────────────────


async def _register_fleet_read_plane(registry: Any) -> None:
    """Reconcile configured fleet nodes into the in-process read registry.

    ``leap hw list/read`` serves from a registry built in this process rather
    than leapd's, so the configured nodes have to be registered here for
    ``<node>__<device>`` ids to resolve.  Best-effort: an unreachable board
    leaves the host's own devices fully usable.  No heartbeat -- the process
    is short-lived and reads are on-demand.
    """
    from leapflow.hardware.fleet import FleetManager
    from leapflow.hardware.fleet_config import (
        configured_nodes_from_settings,
        register_nodes_safely,
    )

    # Same source the daemon plugin reads: typed Settings (``hardware.fleet_nodes``)
    # as carried on the registry, with the legacy env fallback handled inside
    # fleet_config.  Reading the env directly here left the settings-configured
    # nodes invisible to ``leap hw list`` while leapd saw them.
    fleet_nodes_raw = str(getattr(getattr(registry, "settings", None), "fleet_nodes", "") or "")
    nodes = configured_nodes_from_settings(fleet_nodes_raw)
    if not nodes:
        return
    registered = await register_nodes_safely(FleetManager(registry), nodes)
    if registered:
        logger.info(
            "Fleet: %d configured node(s) registered for in-process reads",
            len(registered),
        )


async def _run_local(action: str, args: argparse.Namespace, json_mode: bool) -> int:
    settings = load_config()
    if action == "list":
        from leapflow.daemon.lifecycle import DaemonInfo

        info = DaemonInfo.discover(settings.runtime_dir)
        if info.is_running:
            return _emit_result(action, {
                "ok": False, "code": "hardware_store_owned_by_daemon",
                "failure_code": "hardware_store_owned_by_daemon",
                "failure_class": "resource_busy", "side_effect_state": "none",
                "error": f"leapd (pid={info.pid}) owns the hardware database; local reconciliation is unavailable.",
                "next_step": "Use hw_list in the TUI or `leap daemon status`; do not restart leapd inside a turn.",
            }, json_mode)
    registry = _build_local_registry(settings, owner_store=False)
    if registry is None:
        return _emit_result(
            action,
            {
                "ok": False,
                "code": "hardware_disabled",
                "error": (
                    "Hardware is disabled for this profile. Enable it "
                    "(`leap config set hardware.enabled true`) and declare a device, "
                    "then retry."
                ),
            },
            json_mode,
        )

    # Reconcile configured fleet nodes before any action runs: reads are served
    # in this process, so ``<node>__<device>`` ids must be admitted here too.
    await _register_fleet_read_plane(registry)

    from leapflow.hardware.tools import HardwareTools

    # session_id is intentionally empty: reads need no identity and hw_estop is
    # ungated and identity-agnostic, so nothing here should adopt a session that
    # belongs to another client.
    tools = HardwareTools(registry)
    try:
        if action == "list":
            result = await tools.hw_list()
        elif action == "describe":
            result = await tools.hw_describe(device_id=str(args.device))
        elif action == "read":
            result = await tools.hw_read(
                device_id=str(args.device), channel_id=str(args.channel)
            )
        elif action == "status":
            result = await _collect_status(tools, registry, str(getattr(args, "device", "") or ""))
        elif action == "estop":
            result = await tools.hw_estop(device_id=str(args.device))
        else:  # pragma: no cover - guarded by _dispatch
            result = {"ok": False, "code": "unknown_action", "error": action}
    finally:
        # This process owns the registry it just built, and answering a read claims the
        # device -- a camera or microphone included. Nothing else will release it: the
        # plugin path registers ``close_all`` on its EffectScope, but this registry has no
        # scope, so without this the command could exit leaving a capture process holding
        # the device and its indicator light on. ``close_all`` never raises.
        await registry.close_all()
    return _emit_result(action, result, json_mode)


async def _collect_status(tools: Any, registry: Any, device: str) -> dict[str, Any]:
    """Return one device's status, or a roll-up across every admitted device."""
    if device:
        return await tools.hw_status(device_id=device)
    reports = [await tools.hw_status(device_id=c.device_id) for c in registry.contexts()]
    return {"ok": True, "devices": reports, "count": len(reports)}


# ── Sampling-control plane (pause / resume) ─────────────────────────────────


async def _run_sampling_control(
    action: str, args: argparse.Namespace, json_mode: bool
) -> int:
    settings = load_config()
    device = str(args.device)
    info = _discover_daemon(settings)
    if info is None:
        # In-process mode never samples (Phase 0.5), so there is no loop to steer
        # here. Fail closed with a concrete next step rather than a silent no-op.
        return _emit_result(
            action,
            {
                "ok": False,
                "code": "daemon_required",
                "device": device,
                "error": (
                    "Hardware sampling runs only inside leapd: an in-process command "
                    "never samples, so there is nothing to pause or resume here. Start "
                    "the daemon with `leap daemon start`, then re-run "
                    f"`leap hw {action} {device}`."
                ),
            },
            json_mode,
        )

    client = DaemonClient(info.sock_path)
    try:
        if action == "pause":
            result = await client.hardware_pause(device)
        else:
            result = await client.hardware_resume(device)
    except DaemonUnavailableError as exc:
        result = {
            "ok": False,
            "code": "daemon_error",
            "device": device,
            "error": f"leapd request failed: {exc}",
        }
    return _emit_result(action, result, json_mode)


async def _run_fleet(args: argparse.Namespace, json_mode: bool) -> int:
    """``leap hw fleet reconnect [node]`` -- retry node registration inside leapd.

    Fleet supervision lives only in leapd, so this always routes through its RPC;
    retrying in this process would register the node into a throwaway registry.
    """
    fleet_action = getattr(args, "fleet_action", None)
    if fleet_action != "reconnect":
        _fail("Usage: leap hw fleet reconnect [node]")
        return 1
    node = str(getattr(args, "node", "") or "").strip()
    action = "fleet reconnect"
    info = _discover_daemon(load_config())
    if info is None:
        return _emit_result(
            action,
            {
                "ok": False,
                "code": "daemon_required",
                "error": (
                    "Fleet nodes are supervised by leapd, which is not running. Start it with "
                    "`leap daemon start`; configured nodes register on startup and are "
                    "retried automatically while unreachable."
                ),
            },
            json_mode,
        )
    client = DaemonClient(info.sock_path)
    try:
        result = await client.hardware_fleet_reconnect(node)
    except DaemonUnavailableError as exc:
        result = {"ok": False, "code": "daemon_error", "error": f"leapd request failed: {exc}"}
    return _emit_result(action, result, json_mode)


# ── Output ─────────────────────────────────────────────────────────────────


def _emit_result(action: str, result: dict[str, Any], json_mode: bool) -> int:
    if action == "stop":
        # FailureEnvelope belongs at the application boundary, not in hardware.
        from leapflow.engine.recovery.failure_envelope import (
            FailureEnvelope, FailureSource, Recoverability, SideEffectState,
        )

        failure = None
        if not result.get("ok"):
            envelope = FailureEnvelope.create(
                source=FailureSource.SYSTEM, category="node_lifecycle",
                failure_class="NodeStopFailure", failure_code=result["status"],
                message=result["detail"], recoverability=Recoverability.USER_FIXABLE,
                side_effect_state=SideEffectState.UNKNOWN if result.get("via") else SideEffectState.NONE,
            )
            failure = {
                **asdict(envelope), "source": envelope.source.value,
                "recoverability": envelope.recoverability.value,
                "side_effect_state": envelope.side_effect_state.value,
            }
        result = {**result, "failure": failure}
    if json_mode:
        print(json.dumps(result, indent=2, default=str, ensure_ascii=False))
    else:
        _render(action, result)
    return 0 if result.get("ok") else 1


def _render(action: str, result: dict[str, Any]) -> None:
    if action == "stop":
        print("LEAP Hardware — stop")
        print(f"  {result.get('status')}: {result.get('detail', '')}")
        for consequence in result.get("consequences", ()):
            print(f"  Warning: {consequence}")
        if result.get("survivors"):
            print(f"  Worker processes still running: {result['survivors']}")
        return
    print(f"{_CYAN}LEAP Hardware \u2014 {action}{_RESET}")
    if not result.get("ok"):
        _fail(str(result.get("error") or result.get("code") or "command failed"))
        if result.get("next_step"):
            _info(str(result["next_step"]))
        return
    renderer = {
        "list": _render_list,
        "describe": _render_describe,
        "read": _render_read,
        "status": _render_status,
        "estop": _render_estop,
        "pause": _render_sampling,
        "resume": _render_sampling,
        "replay": _render_replay,
        "fleet reconnect": _render_fleet_reconnect,
    }.get(action)
    if renderer is not None:
        renderer(result)


def _render_fleet_reconnect(result: dict[str, Any]) -> None:
    nodes = result.get("nodes") or {}
    if not nodes:
        _info("No unregistered fleet nodes; every configured node is registered.")
        return
    for node_id, outcome in nodes.items():
        status = str(outcome.get("status") or "")
        if status == "online":
            devices = ", ".join(outcome.get("device_ids") or []) or "(none)"
            _ok(f"{node_id} online — devices: {devices}")
        elif outcome.get("retry_in_flight"):
            _info(f"{node_id}: a retry is already in progress")
        elif status == "unregistered":
            _warn(
                f"{node_id} still unreachable: {outcome.get('last_error')} "
                f"(attempt {outcome.get('attempts')}, next automatic retry in "
                f"{outcome.get('next_retry_in_s')}s)"
            )
        else:
            _info(f"{node_id}: {status or outcome}")


def _render_list(result: dict[str, Any]) -> None:
    devices = result.get("devices") or []
    if not devices:
        _info("No hardware devices admitted.")
        return
    for dev in devices:
        quantities = ", ".join(dev.get("quantities") or []) or "-"
        _ok(f"{dev.get('device_id')} \u2014 {dev.get('display_name') or ''}".rstrip())
        _info(
            f"channels={dev.get('channels', 0)} writable={dev.get('writable', 0)} "
            f"streaming={dev.get('streaming', 0)} verified={dev.get('verified')} "
            f"quantities=[{quantities}]"
        )


def _render_describe(result: dict[str, Any]) -> None:
    _ok(f"{result.get('device_id')} \u2014 {result.get('display_name') or ''}".rstrip())
    _info(f"location={result.get('location')} halt_supported={result.get('halt_supported')}")
    _info(f"writable={result.get('writable_channels')} streaming={result.get('streaming_channels')}")
    for channel in result.get("channels") or []:
        _info(
            f"  \u2022 {channel.get('channel_id')} "
            f"[{channel.get('direction')}] {channel.get('quantity')} "
            f"{channel.get('unit') or ''}".rstrip()
        )


def _render_read(result: dict[str, Any]) -> None:
    reading = result.get("reading") or {}
    _ok(
        f"{reading.get('channel_id', '')}={reading.get('value')} "
        f"{reading.get('unit') or ''}".rstrip()
    )
    if result.get("history"):
        _info(f"history: {result['history']}")


def _render_status(result: dict[str, Any]) -> None:
    if "devices" in result:
        for report in result.get("devices") or []:
            _render_one_status(report)
        return
    _render_one_status(result)


def _render_one_status(report: dict[str, Any]) -> None:
    device = report.get("device_id", "")
    if not report.get("ok"):
        _fail(f"{device}: {report.get('error') or 'status unavailable'}")
        return
    status = report.get("status") or {}
    _ok(f"{device}: connected={status.get('connected')} detail={status.get('detail') or ''}".rstrip())
    for event in report.get("recent_events") or []:
        _info(f"  \u2022 {event.get('kind')} {event.get('channel_id') or ''} {event.get('detail') or ''}".rstrip())


def _render_estop(result: dict[str, Any]) -> None:
    effect = result.get("stop_effect") or "unreported"
    _ok(f"{result.get('device_id')}: halted={result.get('halted')} effect={effect} "
        f"verified={result.get('stop_verified')}")
    if result.get("warning"):
        _warn(str(result["warning"]))


def _render_sampling(result: dict[str, Any]) -> None:
    device = result.get("device", "")
    verb = "paused" if result.get("paused") else "resumed"
    channels = result.get("channels") or []
    _ok(f"{device}: {verb} {len(channels)} channel(s) [scope={result.get('scope', 'daemon')}]")
    for channel in channels:
        _info(f"  \u2022 {channel}")
    for channel in result.get("failed") or []:
        _warn(f"  \u2022 {channel} (failed to resume)")


def _render_replay(result: dict[str, Any]) -> None:
    events = result.get("events") or []
    _ok(f"Replayed {result.get('readings', 0)} readings, produced {len(events)} event(s)")
    for event in events:
        _info(f"  \u2022 {event}")


# ── Offline (recorded-data) plane ─────────────────────────────────────────


def _run_offline(action: str, args: argparse.Namespace, json_mode: bool) -> int:
    if action == "replay":
        return _run_replay(args, json_mode)
    _fail(f"Unknown offline action: {action}")
    return 1


def _run_replay(args: argparse.Namespace, json_mode: bool) -> int:
    from pathlib import Path

    from leapflow.hardware.replay import replay_report

    segment_path = Path(str(args.segment_path))
    if not segment_path.exists():
        return _emit_result(
            "replay",
            {
                "ok": False,
                "code": "file_not_found",
                "error": f"Segment file not found: {segment_path}",
            },
            json_mode,
        )
    report = replay_report(segment_path)
    result: dict[str, Any] = {
        "ok": True,
        "segment": str(segment_path),
        "readings": report.readings,
        "events": [event.to_detail() for event in report.events],
    }
    return _emit_result("replay", result, json_mode)


# ── Verification commands ──────────────────────────────────────────────────────────


def _load_raw_yaml_context(devices_dir: Path, device_id: str) -> Any:
    """Load a raw HardwareContext from YAML *without* admission processing.

    The digest must be computed on the same representation that the YAML
    provider will later load, so we must bypass the registry (which applies
    V5/V7 demotions, provenance changes, etc.).
    """
    import yaml as _yaml

    from leapflow.hardware.context import HardwareContext

    if not devices_dir.is_dir():
        return None
    for path in sorted(devices_dir.iterdir()):
        if path.suffix.lower() not in (".yaml", ".yml") or not path.is_file():
            continue
        try:
            raw = _yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("device_id") == device_id:
                return HardwareContext.from_mapping(raw)
        except Exception:  # noqa: BLE001
            continue
    return None


def _fleet_node_for(device_id: str, settings: Any) -> tuple[Any, str] | None:
    """Resolve ``<node>__<device>`` to its configured node and node-local id.

    Returns ``None`` for a local device.  Only a *configured* node matches: a
    prefix that merely looks like one must not turn a typo into a network
    exchange.
    """
    from leapflow.hardware.fleet_config import configured_nodes_from_settings

    raw = str(getattr(settings, "hardware_fleet_nodes", "") or "")
    for node in configured_nodes_from_settings(raw):
        prefix = f"{node.node_id}__"
        if device_id.startswith(prefix) and len(device_id) > len(prefix):
            return node, device_id[len(prefix) :]
    return None


async def _run_verification(action: str, args: argparse.Namespace, json_mode: bool) -> int:
    """Handle verify/validate subcommands."""
    import getpass

    from leapflow.hardware.attestation import (
        bound_digest,
        declaration_digest,
        read_verified,
        store_verification,
    )

    settings = load_config()
    registry = _build_local_registry(settings)
    if registry is None:
        return _emit_result(action, {"ok": False, "error": "hardware is not enabled"}, json_mode)

    from leapflow.layout import HardwareLayout

    layout = HardwareLayout(settings.profile_dir / "hardware")
    verified_path = layout.verified_path
    device_id = str(getattr(args, "device_id", "") or getattr(args, "device", "") or getattr(args, "file_or_device", "") or "")

    if action == "verify":
        if not device_id:
            return _emit_result("verify", {"ok": False, "error": "device_id is required"}, json_mode)
        verifier = str(getattr(args, "verifier", "") or "") or getpass.getuser()
        remote = _fleet_node_for(device_id, settings)
        if remote is not None:
            # A fleet device is declared by its node, and only the node's own
            # words are available here: read the declaration as it stands now
            # and bind the review to that digest.
            from leapflow.hardware.fleet_config import confirm_node_device

            node, local_device_id = remote
            try:
                entry = await confirm_node_device(
                    node, local_device_id, verifier=verifier, verified_path=verified_path
                )
            except Exception as exc:  # noqa: BLE001 - the operator sees why
                return _emit_result(
                    "verify",
                    {"ok": False, "device_id": device_id, "error": f"{type(exc).__name__}: {exc}"},
                    json_mode,
                )
            result = {
                "ok": True,
                "device_id": device_id,
                "node_id": entry["node_id"],
                "verifier": verifier,
                "declaration_digest": entry["declaration_digest"],
                "verified_path": str(verified_path),
            }
            if not json_mode:
                _ok(
                    f"Verified {device_id} (digest={entry['declaration_digest'][:12]}...) "
                    f"by {verifier}"
                )
                _info(f"Written to {verified_path}")
            return _emit_result("verify", result, json_mode) if json_mode else 0

        # Load the raw (pre-admission) context from the YAML file so the
        # digest matches what the YAML provider will compute on next load.
        # registry.context() returns the post-admission copy whose channels
        # and provenance may have been modified by V5/V7 rules, producing a
        # different digest.
        raw_context = _load_raw_yaml_context(layout.devices_dir, device_id)
        if raw_context is None:
            return _emit_result("verify", {"ok": False, "error": f"unknown device {device_id!r}"}, json_mode)

        digest = declaration_digest(raw_context)
        store_verification(verified_path, device_id, verifier=verifier, digest=digest)
        result = {
            "ok": True,
            "device_id": device_id,
            "verifier": verifier,
            "declaration_digest": digest,
            "verified_path": str(verified_path),
        }
        if not json_mode:
            _ok(f"Verified {device_id} (digest={digest[:12]}...) by {verifier}")
            _info(f"Written to {verified_path}")
        return _emit_result("verify", result, json_mode) if json_mode else 0

    if action == "validate":
        from leapflow.hardware.context import ContextSource

        report = registry.report
        verified = read_verified(verified_path)

        results: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        for ctx in registry.contexts():
            if device_id and ctx.device_id != device_id:
                continue
            if ctx.provenance.source != ContextSource.DECLARED.value:
                # Host resources and media streams are enumerated at startup: there
                # is no declaration for a human to review, and their digest follows
                # the machine rather than a file.  Counting them as unverified kept
                # this command permanently red on any host with a camera, which
                # buried the real question -- whether an edited declaration drifted
                # from the one an operator signed off on.
                skipped.append({"device_id": ctx.device_id, "source": ctx.provenance.source})
                continue
            entry = verified.get(ctx.device_id)
            status = "unverified"
            if entry is not None:
                stored = bound_digest(verified, ctx.device_id)
                if not stored:
                    status = "unbound"
                else:
                    current = declaration_digest(
                        _load_raw_yaml_context(layout.devices_dir, ctx.device_id) or ctx
                    )
                    status = "valid" if current == stored else "digest_mismatch"

            item = {
                "device_id": ctx.device_id,
                "status": status,
                "is_verified": ctx.provenance.is_verified,
            }
            results.append(item)
            if not json_mode:
                icon = _ok if status == "valid" else (_warn if status == "unbound" else _fail)
                icon(f"{ctx.device_id}: {status}")

        # A refused declaration never becomes a context, so walking the admitted set
        # alone reports a file the operator just wrote as simply missing. The load
        # report knows why: name the rule, the detail and the step that lifts it.
        refused = [
            note for note in report.notes
            if note.outcome == "rejected" and (not device_id or note.device_id == device_id)
        ]
        for note in refused:
            item = {
                "device_id": note.device_id or "<unnamed>",
                "status": "rejected",
                "rule": note.rule,
                "detail": note.detail,
            }
            if note.remedy:
                item["remedy"] = note.remedy
            if note.remedy_command:
                item["remedy_command"] = note.remedy_command
            results.append(item)
            if not json_mode:
                _fail(f"{item['device_id']}: rejected ({note.rule}) {note.detail}")
                if note.remedy:
                    _info(f"  fix: {note.remedy}")

        all_ok = all(r["status"] == "valid" for r in results)
        if skipped and not json_mode:
            _info(f"skipped {len(skipped)} discovered context(s) with no declaration to review")
        rejected_ids = [note.device_id for note in refused]
        return _emit_result(
            "validate",
            {
                "ok": all_ok,
                "devices": results,
                "rejected": rejected_ids,
                "skipped": skipped,
            },
            json_mode,
        )

    return 1


def _run_permit_key(args: argparse.Namespace, json_mode: bool) -> int:
    """Show the permit issuer's public key and key_id, generating the key on first use.

    The issuer key is the host's own: the host mints permits with it, and the
    operator installs the public half on each node started ``permit_required``.
    """
    settings = load_config()
    from leapflow.layout import HardwareLayout

    key_path = HardwareLayout(settings.profile_dir / "hardware").permit_issuer_key_path
    try:
        from leapflow.hardware.lhp.permit import PermitIssuer, public_key_pem

        issuer = PermitIssuer.from_key_file(key_path)
        kid = issuer.key_id
        pem = public_key_pem(issuer.public_key).decode("ascii")
        result = {
            "ok": True,
            "key_id": kid,
            "public_key_pem": pem,
            "key_path": str(key_path),
        }
    except Exception as exc:  # noqa: BLE001
        if json_mode:
            return _emit_result("permit-key", {"ok": False, "error": str(exc)}, True)
        _fail(f"Could not load permit key: {exc}")
        return 1
    if json_mode:
        return _emit_result("permit-key", result, True)
    _ok(f"key_id: {kid}")
    print(pem)
    _info(f"Key file: {key_path}")
    _info("Install the public key on each node: --permit-issuer-key <file with this PEM>")
    return 0


# ── Onboarding commands (init / probe / commission) ───────────────────────────────


_DEVICE_TEMPLATE = """\
# LeapFlow hardware device declaration (hc.v1)
# Documentation: https://leapflow.dev/hardware/declarations
#
# The keys below are the ones admission reads; a declaration using other
# spellings is refused with its rule id, not silently reinterpreted.
hc_version: "hc.v1"

device_id: "{device_id}"   # non-empty, [a-z0-9_]+ (V2): no dots, spaces or dashes
display_name: "{display_name}"
device_class: sensor           # sensor | camera | robot_arm | mobile_robot | actuator
vendor: ""                     # optional
model: ""                      # optional
location: "lab bench"          # physical placement description
# true only when the transport can stop this device in place; false demotes every
# writable channel to read-only (V5).
halt_supported: false

transport:
  # kind names a registered transport kind, never a product name (V4).
  # Built in: mock | simulated | python | mcp | host | media | robot_arm | ros2 | lhp | model_service
  kind: mock
  # Transport-specific settings, e.g. a serial port for the robot_arm transport.
  config: {{}}

channels:
  - channel_id: sensor.temperature
    direction: read
    quantity: temperature
    unit: degC
    representation: scalar

  # A writable channel needs an envelope (V3) and a stoppable device (V5);
  # uncomment both this block and ``halt_supported: true`` above.
  # - channel_id: actuator.motor
  #   direction: readwrite
  #   quantity: angular_position
  #   unit: rad
  #   representation: scalar
  #   effect: actuate
  #   verify_after_write: true
  #   envelope:
  #     declared: true
  #     min_value: -3.14
  #     max_value: 3.14
  #     max_rate: 1.0
  #     settling_time_s: 0.5
  #     tolerance: 0.01
  #     reversible: true

# interlocks:
#   - name: emergency_stop
#     condition: "sensor.estop == 1"

# degradation:
#   timeout_s: 5.0
#   policy: halt
"""


async def _run_onboarding(action: str, args: argparse.Namespace, json_mode: bool) -> int:
    """Handle init/probe/commission subcommands."""
    if action == "init":
        return _run_init(args, json_mode)
    if action == "probe":
        return await _run_probe(args, json_mode)
    if action == "commission":
        return await _run_commission(args, json_mode)
    return 1


def _declaration_admission(devices_dir: Any, device_id: str) -> dict[str, Any]:
    """What admission says about a declaration as it now sits on disk.

    ``init`` is the first command a new device meets, so it must not hand back a
    file the very next load refuses: an unusable template fails here, with its
    rule id, instead of becoming a device that silently does not exist.
    """
    from leapflow.hardware.providers.yaml_provider import YamlContextProvider
    from leapflow.hardware.registry import HardwareRegistry, HardwareSettings

    report = HardwareRegistry(
        HardwareSettings(enabled=True),
        providers=(YamlContextProvider({"devices_dir": str(devices_dir)}),),
    ).load()
    if device_id in report.admitted:
        return {"admitted": True}
    refusal = next(
        (note for note in report.notes
         if note.device_id == device_id and note.outcome == "rejected"),
        None,
    )
    result: dict[str, Any] = {
        "admitted": False,
        "rule": "" if refusal is None else refusal.rule,
        "detail": "" if refusal is None else refusal.detail,
    }
    if refusal is not None and refusal.remedy:
        result["remedy"] = refusal.remedy
    return result


def _run_init(args: argparse.Namespace, json_mode: bool) -> int:
    """Generate an annotated hc.v1 device declaration template."""
    from pathlib import Path

    device_id = str(getattr(args, "device_id", "") or "my_device")
    display_name = device_id.replace("_", " ").replace(".", " ").title()

    from leapflow.hardware.registry import DEVICE_ID_ALLOWED

    if any(ch not in DEVICE_ID_ALLOWED for ch in device_id):
        problem = (
            f"device id {device_id!r} cannot be admitted: it must match [a-z0-9_]+ "
            "(V2), because the id is a stable key and a file name"
        )
        if not json_mode:
            _fail(problem)
        return _emit_result(
            "init", {"ok": False, "device_id": device_id, "error": problem}, json_mode
        )

    template = _DEVICE_TEMPLATE.format(
        device_id=device_id,
        display_name=display_name,
    )

    settings = load_config()
    profile_layout = getattr(settings, "profile_layout", None)
    if profile_layout is not None:
        devices_dir = profile_layout.hardware.devices_dir
    else:
        devices_dir = Path(".") / "devices"

    out_path = devices_dir / f"{device_id}.yaml"
    if out_path.exists():
        if json_mode:
            return _emit_result("init", {"ok": False, "error": f"{out_path} already exists"}, True)
        _fail(f"{out_path} already exists; edit it directly or remove it first")
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(template, encoding="utf-8")

    admission = _declaration_admission(devices_dir, device_id)
    if not admission["admitted"]:
        problem = (
            f"Generated template would be refused by admission "
            f"({admission['rule'] or 'unknown rule'}): {admission['detail']}"
        )
        if not json_mode:
            _fail(problem)
        return _emit_result(
            "init",
            {"ok": False, "device_id": device_id, "path": str(out_path),
             "error": problem, "admission": admission},
            json_mode,
        )

    result = {
        "ok": True,
        "device_id": device_id,
        "path": str(out_path),
        "admission": admission,
        "hint": "Edit the template, then run `leap hw probe <device>` to verify connectivity.",
    }
    if not json_mode:
        _ok(f"Generated declaration template: {out_path}")
        _info(f"Edit it, then: leap hw probe {device_id}")
        return 0
    return _emit_result("init", result, True)


async def _run_probe(args: argparse.Namespace, json_mode: bool) -> int:
    """Read-only connectivity and channel readability check."""
    settings = load_config()
    registry = _build_local_registry(settings, owner_store=False)
    if registry is None:
        return _emit_result("probe", {"ok": False, "error": "hardware is not enabled"}, json_mode)

    await _register_fleet_read_plane(registry)

    device_id = str(getattr(args, "device_id", "") or getattr(args, "device", "") or "")
    if not device_id:
        await registry.close_all()
        return _emit_result("probe", {"ok": False, "error": "device_id is required"}, json_mode)

    context = registry.context(device_id)
    if context is None:
        await registry.close_all()
        return _emit_result(
            "probe", {"ok": False, "error": f"unknown device {device_id!r}"}, json_mode
        )

    # Try to open the transport.
    probe_results: list[dict[str, Any]] = []
    transport_ok = False
    try:
        transport = await registry.transport(device_id)
        status = await transport.probe()
        transport_ok = getattr(status, "connected", False)
    except Exception as exc:  # noqa: BLE001
        probe_results.append({"check": "transport", "ok": False, "error": str(exc)})
    else:
        probe_results.append({
            "check": "transport",
            "ok": transport_ok,
            "detail": getattr(status, "detail", ""),
            "halt_supported": getattr(status, "halt_supported", False),
        })

    # Try reading each readable channel.
    for ch in context.channels:
        if not ch.is_readable:
            continue
        try:
            reading = await registry.read(device_id, ch.channel_id)
            probe_results.append({
                "check": f"read:{ch.channel_id}",
                "ok": True,
                "value": getattr(reading, "value", None),
                "unit": ch.unit,
            })
        except Exception as exc:  # noqa: BLE001
            probe_results.append({
                "check": f"read:{ch.channel_id}",
                "ok": False,
                "error": str(exc),
            })

    # Check halt availability.
    if transport_ok:
        try:
            transport = await registry.transport(device_id)
            halt_status = await transport.probe()
            probe_results.append({
                "check": "halt_available",
                "ok": getattr(halt_status, "halt_supported", False),
            })
        except Exception:  # noqa: BLE001
            probe_results.append({"check": "halt_available", "ok": False})

    await registry.close_all()

    all_ok = all(r.get("ok") for r in probe_results)
    result = {
        "ok": all_ok,
        "device_id": device_id,
        "checks": probe_results,
        "hint": "Read checks passed. Review the declaration, then record verification with "
        "`leap hw verify <device>`; physical commissioning needs a separately approved bounded target."
        if all_ok else "Fix the failing checks and re-run `leap hw probe`.",
    }
    if not json_mode:
        for check in probe_results:
            icon = _ok if check.get("ok") else _fail
            detail = check.get("detail") or check.get("value") or check.get("error") or ""
            icon(f"{check['check']}: {detail}")
    return _emit_result("probe", result, json_mode)


async def _run_commission(args: argparse.Namespace, json_mode: bool) -> int:
    """Controlled first-write: dry-run → real write → verify → restore."""
    settings = load_config()
    registry = _build_local_registry(settings)
    if registry is None:
        return _emit_result("commission", {"ok": False, "error": "hardware is not enabled"}, json_mode)

    await _register_fleet_read_plane(registry)

    device_id = str(getattr(args, "device_id", "") or getattr(args, "device", "") or "")
    if not device_id:
        await registry.close_all()
        return _emit_result("commission", {"ok": False, "error": "device_id is required"}, json_mode)

    context = registry.context(device_id)
    if context is None:
        await registry.close_all()
        return _emit_result(
            "commission", {"ok": False, "error": f"unknown device {device_id!r}"}, json_mode
        )

    # Find the first writable actuate channel for the commissioning write.
    target_ch = None
    for ch in context.channels:
        if ch.is_writable and getattr(ch, "effect", "") == "actuate":
            target_ch = ch
            break
    if target_ch is None:
        await registry.close_all()
        return _emit_result(
            "commission",
            {"ok": False, "error": f"device {device_id!r} has no writable actuate channel"},
            json_mode,
        )

    # Use the channel's min_value as a safe commissioning target.
    envelope = getattr(target_ch, "envelope", None)
    safe_value = getattr(envelope, "min_value", None)
    if safe_value is None:
        safe_value = 0.0

    steps: list[dict[str, Any]] = []
    from leapflow.hardware.tools import HardwareTools

    tools = HardwareTools(registry)

    # Step 1: Read baseline.
    try:
        baseline = await registry.read(device_id, target_ch.channel_id)
        baseline_value = getattr(baseline, "value", None)
        steps.append({"step": "baseline_read", "ok": True, "value": baseline_value})
    except Exception as exc:  # noqa: BLE001
        baseline_value = None
        steps.append({"step": "baseline_read", "ok": False, "error": str(exc)})

    # Step 2: Dry-run write.
    dry_result = await tools.hw_write(
        device_id=device_id,
        channel_id=target_ch.channel_id,
        value=safe_value,
        dry_run=True,
    )
    steps.append({"step": "dry_run", "ok": dry_result.get("ok", False), "detail": dry_result})

    if not dry_result.get("ok"):
        await registry.close_all()
        return _emit_result(
            "commission",
            {"ok": False, "device_id": device_id, "steps": steps,
             "error": "Dry-run failed; aborting commissioning."},
            json_mode,
        )

    # Step 3: Real write (minimum-step command).
    write_result = await tools.hw_write(
        device_id=device_id,
        channel_id=target_ch.channel_id,
        value=safe_value,
    )
    steps.append({"step": "write", "ok": write_result.get("ok", False), "detail": write_result})

    # Step 4: Read-back verification.
    try:
        readback = await registry.read(device_id, target_ch.channel_id)
        readback_value = getattr(readback, "value", None)
        steps.append({"step": "readback", "ok": True, "value": readback_value})
    except Exception as exc:  # noqa: BLE001
        readback_value = None
        steps.append({"step": "readback", "ok": False, "error": str(exc)})

    # Step 5: Restore baseline if we have one.
    if baseline_value is not None and write_result.get("ok"):
        restore_result = await tools.hw_write(
            device_id=device_id,
            channel_id=target_ch.channel_id,
            value=baseline_value,
        )
        steps.append({"step": "restore", "ok": restore_result.get("ok", False)})

    await registry.close_all()

    all_ok = write_result.get("ok", False)
    result = {
        "ok": all_ok,
        "device_id": device_id,
        "channel_id": target_ch.channel_id,
        "steps": steps,
        "hint": (
            f"Commission complete. Run `leap hw verify {device_id}` to record trust evidence."
            if all_ok else "Commission failed. Review the steps above."
        ),
    }
    if not json_mode:
        for step in steps:
            icon = _ok if step.get("ok") else _fail
            icon(f"{step['step']}: {step.get('value') or step.get('error') or 'done'}")
    return _emit_result("commission", result, json_mode)


def _print_usage() -> None:
    print("Usage: leap hw {list|describe|read|status|estop|pause|resume|replay|serve|stop|verify|validate|permit-key|init|probe|commission} [--json]")
    print()
    print("Inspect hardware and intervene in it directly.")
    print()
    print("Commands:")
    print("  list                 List admitted hardware devices")
    print("  describe <device>    Show the full reference for one device")
    print("  read <device> <ch>   Read one channel")
    print("  status [device]      Show transport health and recent events")
    print("  estop <device>       Emergency-stop a device (no approval required)")
    print("  pause <device>       Pause daemon sampling for a device")
    print("  resume <device>      Resume daemon sampling for a device")
    print("  replay <path>        Replay a raw NDJSON segment through the event detector")
    print("  serve                Serve this machine as an LHP fabric node (edge runtime)")
    print("  stop [--node-id ID]  Stop the local node and workers; not hardware power-off")
    print("  verify <device>      Write a digest-bound verification entry for a device")
    print("  validate [device]    Validate declarations against their verification entries")
    print("  permit-key           Show the permit issuer public key and key_id")
    print("  init [device]        Generate an annotated device declaration template")
    print("  probe <device>       Read-only connectivity and channel check")
    print("  commission <device>  Controlled first-write with dry-run, verify, and restore")
