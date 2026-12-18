# Copyright (c) Alibaba, Inc. and its affiliates.
"""Runtime-backed LeapService implementation for leapd.

This module is the lightweight orchestrator: it assembles coordinators, manages
lifecycle, and delegates domain work.  Pure utility logic lives in
``_service_helpers``. Size note (over 800 lines): domain coordinators remain
separate; these public RPC delegations share one named-session, approval and
request lifetime. Runtime additions retain that owner for cached media and
bearer validation, with encoding and bounded observation delegated to hardware.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import os
import sys
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from typing import Any

from leapflow.daemon._service_helpers import (
    ProducerServices as _ProducerServices,
)
from leapflow.daemon._service_helpers import (
    checkpoint_open_connection,
    engine_context_metadata,
    engine_runtime_extras,
    host_backend_status,
    install_learn_notifications,
    memory_entry_to_dict,
    normalize_stream_event,
    persisted_session_workspace,
    runtime_installation_error,
    runtime_source,
    runtime_version,
)
from leapflow.daemon.approval_coordinator import ApprovalCoordinator
from leapflow.daemon.approval_route import approval_route as _approval_route
from leapflow.daemon.lease import ClientLeaseSnapshot
from leapflow.daemon.monitor_coordinator import MonitorCoordinator
from leapflow.daemon.protocol import StreamChunk
from leapflow.daemon.reentry_coordinator import ReentryCoordinator
from leapflow.daemon.session_coordinator import SessionCoordinator
from leapflow.daemon.turn_admission import TurnAdmission
from leapflow.daemon.user_observation import (
    DaemonUserOutcomeObserver,
    cancel_observer_for_queue,
    cancel_observer_for_request,
    outcome_response_enabled,
)
from leapflow.engine import StreamEvent
from leapflow.memory.protocol import MemoryQuery
from leapflow.utils.build_info import StalenessMonitor, capture_build_info, is_stale

logger = logging.getLogger(__name__)

# Per-turn approval routing ContextVar — imported from shared module to avoid
# circular dependency with approval_coordinator.  See approval_route.py.


# ── Hardware sampling control (module-level so unit tests can exercise the
# pause/resume core against a lightweight registry without a full service) ──


_WRITE_TOOL_BY_EFFECT: dict[str, str] = {
    "configure": "hw_configure",
    "actuate": "hw_actuate",
    "dispense": "hw_dispense",
}
"""Declared effect class -> the command tool that owns it.

The caller never chooses. Letting a board name the tool would let it route a motion
command on an ``actuate`` channel through ``hw_configure`` and get the gentler risk
classification -- and the tool's own effect-class check would then refuse it with a
mismatch error that blames the declaration. ``emit`` is deliberately absent: it has no
command tool, so a channel declaring it is reported as not commandable rather than
silently mapped onto a neighbouring class.
"""


async def request_hardware_frame(
    ctx: Any,
    registry: Any,
    device: str,
    channel: str,
    *,
    max_width: int = 0,
    quality: int = 0,
    fps: float = 0.0,
    viewer_id: str = "",
    session_id: str = "",
) -> dict[str, Any]:
    """Acquire one frame through the approval chain. The single gated frame path.

    Module-level, and shared by the ``hardware.frame`` RPC and by ``/board preview``,
    because those two callers differ only in *where the consent prompt can appear* --
    not in what is being consented to. A second implementation for the slash command
    would be a second gate free to disagree with the one that protects the device.

    The callers differ in where the prompt appears. The daemon installs an approval
    route for ``command.execute`` and for the hardware observation RPCs
    (``_APPROVAL_ROUTED_METHODS`` in ``daemon/server.py``), so the prompt travels
    either to the TUI or as an interleaved stream event on the requesting socket --
    which means an RPC caller that cannot answer it waits until it disconnects (the
    route then denies). A caller with no route at all is denied immediately
    (``ApprovalCoordinator.request_approval`` returns ``deny`` when ``route is None``).
    Either way, the grant a prompt mints is what later requests are covered by, keyed to
    the *session_id* the caller names: a caller that names none is asking as no one in
    particular, so its "allow for this session" is honored once rather than stored.

    Returns the JSON-safe reply -- ``{ok, ...metadata, data_b64}`` or
    ``{ok: False, code, error}`` -- never raising, because both callers report rather
    than propagate.
    """
    consent = await _consent_for_observation(ctx, registry, device, channel, session_id=session_id)
    if consent is not None:
        return consent

    from leapflow.hardware.transport import TransportError

    try:
        frame = await registry.preview_broker.frame(
            device,
            channel,
            max_width=int(max_width or 0),
            quality=int(quality or 0),
            fps=float(fps or 0.0),
            viewer_id=viewer_id,
        )
    except TransportError as exc:
        return {
            "ok": False,
            "code": exc.failure_code,
            "device": device,
            "channel": channel,
            "error": str(exc),
        }
    except Exception as exc:  # noqa: BLE001 - a failed preview must not fail the daemon
        logger.warning("daemon: preview frame failed: %s", exc, exc_info=True)
        return {
            "ok": False, "code": "preview_failed", "device": device,
            "channel": channel, "error": str(exc),
        }

    import base64

    return {
        "ok": True,
        **frame.to_metadata(),
        "data_b64": base64.b64encode(frame.data).decode("ascii"),
    }


def _preview_stream_error(payload: dict[str, Any]) -> StreamChunk:
    """Encode a preview refusal as one structured stream event, never a traceback."""
    return StreamChunk(
        request_id="",
        content=str(payload.get("error") or "The preview stream could not start."),
        event_type="error",
        metadata={
            "code": str(payload.get("code") or "preview_stream_failed"),
            "error": str(payload.get("error") or "The preview stream could not start."),
            "device": str(payload.get("device") or ""),
            "channel": str(payload.get("channel") or ""),
        },
    )


async def request_hardware_reading(
    ctx: Any, registry: Any, device: str, channel: str, *, viewer_id: str = "", session_id: str = ""
) -> dict[str, Any]:
    """Read one channel through the approval chain. The single gated scalar-read path.

    The counterpart to ``request_hardware_frame`` for channels that carry a value rather
    than bytes -- a microphone's input level being the case that motivated it, since a
    live level meter is a poll of a privacy-gated scalar.

    Shares ``_consent_for_observation`` with the frame path, so a camera and a microphone
    are gated by one rule reading one declared tier. Serialised on the device's own I/O
    lock: a shared bus is a single conversation, and two coroutines reading different
    channels of one instrument interleave request and response frames -- which yields a
    plausible reading carrying the wrong channel's value.
    """
    consent = await _consent_for_observation(ctx, registry, device, channel, session_id=session_id)
    if consent is not None:
        return consent

    from leapflow.hardware.transport import TransportError

    observed = False
    if viewer_id:
        try:
            await registry.preview_broker.observe(device, channel, viewer_id=viewer_id)
            observed = True
        except TransportError as exc:
            return {
                "ok": False, "code": exc.failure_code, "device": device,
                "channel": channel, "error": str(exc),
            }
    try:
        async with registry.device_io(device):
            transport = await registry.transport(device)
            reading = await transport.read(channel)
    except TransportError as exc:
        if observed:
            await registry.preview_broker.release(device, channel, viewer_id=viewer_id, reason="read_failed")
        return {
            "ok": False, "code": exc.failure_code, "device": device,
            "channel": channel, "error": str(exc),
        }
    except Exception as exc:  # noqa: BLE001 - a failed read must not fail the daemon
        if observed:
            await registry.preview_broker.release(device, channel, viewer_id=viewer_id, reason="read_failed")
        logger.warning("daemon: hardware read failed: %s", exc, exc_info=True)
        return {
            "ok": False, "code": "read_failed", "device": device,
            "channel": channel, "error": str(exc),
        }
    return {"ok": True, **reading.to_dict()}


async def _consent_for_observation(
    ctx: Any, registry: Any, device: str, channel: str, *, session_id: str = "", existing_only: bool = False,
    approval_binding: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Gate an observation of one channel; None means it may proceed.

    Shared by every read that might disclose the surroundings -- a frame, a level, any
    future privacy-gated quantity -- because the decision is about the channel's declared
    tier and nothing else. A second copy per representation would be a second gate free to
    disagree.

    *session_id* is who is asking. Session consent is stored under it, so a caller that
    wants "allow for this session" to cover its later requests must name one; a preview
    surface that has no LeapFlow session names its own sitting instead (the Board passes
    its process identity).

    Fails closed on absence and on exception. The refusal names where consent can be
    given: with no approval route installed there is nowhere to ask, so the caller is told
    to use a surface that has one.
    """
    context = registry.context(device)
    target = context.channel(channel) if context is not None else None
    if target is None:
        return {
            "ok": False, "code": "unknown_channel", "device": device, "channel": channel,
            "error": f"No declared channel {device}.{channel}.",
        }
    if not target.is_privacy_gated:
        return None

    from leapflow.security.actions import ActionDescriptor, ActionKind

    gate = getattr(ctx, "_approval_orchestrator", None)
    if gate is None:
        return {
            "ok": False, "code": "consent_required", "device": device, "channel": channel,
            "error": (
                "No approval gate is installed, so this preview was refused. This is a "
                "configuration fault, not a decision you made."
            ),
        }
    descriptor = ActionDescriptor.device(
        kind=ActionKind.DEVICE_READ.value,
        device_id=device,
        channel_id=channel,
        quantity=target.quantity,
        unit=target.unit,
        location=getattr(context, "location", ""),
        reversible=True,
        metadata={"privacy": target.privacy, "representation": target.representation,
                  **({"approval_binding": approval_binding} if approval_binding is not None else {})},
    )
    descriptor = replace(descriptor, session_id=session_id)
    consent_scope = _observation_consent_scope(context, target)
    # A camera preview is a *session* of many frame reads: its probe, every MJPEG part,
    # and a second local camera looking at the same environment are not independent acts
    # a person meaningfully understands as separate approvals. The descriptor keeps the
    # actual device/channel in its summary and metadata (risk, audit and diagnostics stay
    # precise), while only the reusable-grant resource is grouped by declared disclosure
    # scope. Camera and microphone stay separate; personal tiers stay separate; anything
    # non-local or without a known media class remains per-device.
    if consent_scope:
        metadata = dict(descriptor.metadata)
        metadata["consent_scope"] = consent_scope
        descriptor = replace(
            descriptor,
            resource=f"observation:{consent_scope}",
            metadata=metadata,
        )
    try:
        if existing_only:
            check = getattr(gate, "has_existing_grant", None)
            if callable(check) and check(descriptor):
                return None
            return {"ok": False, "code": "consent_required", "device": device, "channel": channel,
                    "error": "No existing consent for this task. Request preview through the existing approval path."}
        result = await gate.evaluate(descriptor)
    except Exception as exc:  # noqa: BLE001 - a broken gate must deny, not open
        logger.error("daemon: preview approval gate raised: %s", exc, exc_info=True)
        return {
            "ok": False, "code": "consent_required", "device": device, "channel": channel,
            "error": "The approval gate failed while assessing this preview, so it was refused.",
        }
    if getattr(result, "approved", False):
        return None
    message = getattr(result, "denial_message", "") or getattr(result, "reason", "")
    return {
        "ok": False, "code": "consent_required", "device": device, "channel": channel,
        "error": str(
            message
            or (
                f"Observing {device}.{channel} needs consent, and it was not given."
            )
        ),
    }


def _observation_consent_scope(context: Any, channel: Any) -> str:
    """Return a reusable consent family for a local media observation, or an empty scope.

    The declaration, not a device-name heuristic, says what an observation discloses.
    Group only the naturally shared case: local environment cameras observe the same
    physical space, so prompting once per camera and then again for the MJPEG stream is
    prompt fatigue without a distinct decision. Microphones remain a separate family;
    personal observations remain per device; a vendor or remote transport never inherits
    this local grouping.

    This value shapes a *session grant* only. The ActionDescriptor summary, detail and
    metadata still name the actual camera, so the human prompt, risk classifier and audit
    never lose the fact that the desk-view camera was the one opened.
    """
    if str(getattr(context, "location", "") or "") != "local":
        return ""
    if str(getattr(channel, "privacy", "") or "") != "environment":
        return ""
    device_class = str(getattr(context, "device_class", "") or "")
    if device_class not in {"camera", "microphone"}:
        return ""
    return f"local-environment:{device_class}"


def _hardware_device_sources(registry: Any, device: str) -> list[Any]:
    """Return the streaming sources that belong to one device.

    Sources are named ``hw:{device}:{channel}`` (see ``HardwareStreamSource``),
    so an exact device prefix isolates a single bench and never touches the
    sampling loops of its neighbours.
    """
    prefix = f"hw:{device}:"
    return [
        source
        for source in registry.stream_sources()
        if str(getattr(source, "source_id", "")).startswith(prefix)
    ]


def _unknown_device_result(registry: Any, device: str, verb: str) -> dict[str, Any]:
    """Fail-closed payload naming the admitted devices when *device* is unknown."""
    admitted = [ctx.device_id for ctx in registry.contexts()]
    return {
        "ok": False,
        "code": "unknown_device",
        "device": device,
        "admitted": admitted,
        "error": (
            f"Cannot {verb} unknown device '{device}'. "
            f"Admitted devices: {', '.join(admitted) or 'none'}."
        ),
    }


async def pause_hardware_sampling(registry: Any, device: str) -> dict[str, Any]:
    """Stop the sampling loops for one device without closing its transport.

    Fails closed: an empty or unknown device is refused with an actionable
    message rather than silently pausing nothing.  ``source.stop()`` is
    idempotent, so re-pausing an already-paused device is safe.
    """
    device = str(device or "").strip()
    if not device:
        return {
            "ok": False,
            "code": "missing_device",
            "error": "Name a device to pause, e.g. `leap hw pause <device>`.",
        }
    if registry.context(device) is None:
        return _unknown_device_result(registry, device, "pause")
    paused: list[str] = []
    for source in _hardware_device_sources(registry, device):
        await source.stop()
        paused.append(source.source_id)
    return {
        "ok": True,
        "device": device,
        "paused": True,
        "channels": paused,
        "count": len(paused),
        "scope": "daemon",
    }


async def resume_hardware_sampling(registry: Any, device: str, *, emit: Any) -> dict[str, Any]:
    """Restart the sampling loops for one device using the shared event sink.

    Uses the same emitter the daemon installed at startup so resumed channels
    reach the identical signal path as the original sampling loop.  A single
    source that fails to restart is isolated and reported, never aborting the
    rest.
    """
    device = str(device or "").strip()
    if not device:
        return {
            "ok": False,
            "code": "missing_device",
            "error": "Name a device to resume, e.g. `leap hw resume <device>`.",
        }
    if registry.context(device) is None:
        return _unknown_device_result(registry, device, "resume")
    resumed: list[str] = []
    failed: list[str] = []
    for source in _hardware_device_sources(registry, device):
        try:
            await source.start(emit)
            resumed.append(source.source_id)
        except Exception as exc:  # noqa: BLE001 - one source must not stop the rest
            logger.warning(
                "Hardware stream %s failed to resume: %s",
                source.source_id, exc, exc_info=True,
            )
            failed.append(source.source_id)
    return {
        "ok": True,
        "device": device,
        "paused": False,
        "channels": resumed,
        "failed": failed,
        "count": len(resumed),
        "scope": "daemon",
    }


class RuntimeLeapService:
    """LeapService implementation backed by a single initialized Context."""

    # Max time a turn waits for deferred init before degrading to
    # critical-only mode (the background init keeps running).
    _DEFERRED_WAIT_TIMEOUT_S: float = 15.0

    # ── Construction ─────────────────────────────────────────────────

    def __init__(self, settings: Any, *, mock_host: bool = False, auto_start_deferred: bool = True,
                 context: Any | None = None, outcome_observer: Any | None = None) -> None:
        self._settings = settings
        self._mock_host = mock_host
        self._auto_start_deferred = auto_start_deferred
        # An in-process TUI may borrow its already initialized Context. It must
        # drain its session connections, not call stop() on these shared resources.
        self._ctx: Any | None = context
        self._monitor_coordinator = MonitorCoordinator()
        self._reentry_coordinator = ReentryCoordinator()
        self._deferred_init_task: "asyncio.Task[Any] | None" = None
        self._turn_admission = TurnAdmission(
            int(getattr(settings, "daemon_max_concurrent_turns", 3) or 3)
        )
        self._session_coordinator = SessionCoordinator()
        self._started_at = time.time()
        # Captured once at daemon startup so status() can tell a developer
        # this process is stale (source changed since it started) instead of
        # a fixed behavior change looking like a code defect. The staleness
        # check itself shells out to git, so it is wrapped in a non-blocking
        # cache: status() must return promptly even while other background
        # work (e.g. a deferred DB worker) is busy (see
        # test_daemon_event_loop_blocking.py).
        self._build_info = capture_build_info()
        self._build_staleness = StalenessMonitor(self._build_info)
        self._client_count: Callable[[], int] = lambda: 0
        self._client_leases: Callable[[], list[ClientLeaseSnapshot]] = lambda: []
        # Pending approvals have no TTL: they are released when their owning
        # turn/command ends, not after an elapsed deadline.
        self._approval_coordinator = ApprovalCoordinator()
        self._user_outcome_observer = outcome_observer if outcome_observer is not None else DaemonUserOutcomeObserver()
        self._active_engine_request_id: str = ""
        self._active_engines: dict[str, Any] = {}
        self._observation: Any | None = None
        self._environment_source_manager: Any | None = None
        self._engine_request_ledger: dict[str, dict[str, Any]] = {}
        self._request_ledger_ttl_s = max(1.0, float(getattr(settings, "daemon_request_ledger_ttl_s", 600.0) or 600.0))
        self._request_ledger_max_entries = max(1, int(getattr(settings, "daemon_request_ledger_max_entries", 128) or 128))

        from leapflow.daemon.notifications import NotificationBus
        self.notification_bus = NotificationBus()

    def set_shutdown_notifier(self, notifier: Callable[..., Any]) -> None:
        """Bind the transport-owned shutdown announcement before teardown."""
        self._shutdown_notifier = notifier

    def set_client_count_provider(self, provider: Callable[[], int]) -> None:
        self._client_count = provider

    def set_client_lease_provider(self, provider: Callable[[], list[ClientLeaseSnapshot]]) -> None:
        self._client_leases = provider

    # ── Lifecycle ────────────────────────────────────────────────────

    async def start(self) -> None:
        """Initialize the daemon-owned runtime once."""
        if self._ctx is not None:
            return
        from leapflow.cli.context import Context

        ctx = Context(self._settings, self._mock_host)
        await ctx.initialize_critical()
        self._approval_coordinator.install_gate(ctx, self)
        if ctx.engine is not None:
            ctx.engine.set_user_outcome_observer(self._user_outcome_observer)
        install_learn_notifications(ctx, self.notification_bus)
        self._ctx = ctx
        ctx._runtime_config_reload_callback = self._on_runtime_config_reloaded
        self._reentry_reload_task: asyncio.Task[Any] | None = None
        # Wire the session-scoped status snapshot into the self-awareness surface
        # so self_describe/runtime_snapshot answer from live evidence rather than
        # source code. bind_runtime reaches only plugins declaring
        # 'runtime_status_provider' (self_awareness); status(session_id) resolves
        # the caller's own session engine, so concurrent clients never cross-report.
        try:
            from leapflow.plugins import get_registry as _get_tool_registry

            _get_tool_registry().bind_runtime(runtime_status_provider=self.status)
        except Exception:  # noqa: BLE001 - introspection wiring must never block boot
            logger.debug("self_awareness status provider wiring failed", exc_info=True)
        await self._start_environment_sources(ctx)
        if self._auto_start_deferred:
            self.start_deferred_init()
        # Monitor: start only when scheduler is enabled (coordinator checks internally)
        settings = getattr(ctx, "settings", self._settings)
        self._monitor_coordinator._build_services_proxy = lambda c, s: _ProducerServices(self)
        if getattr(settings, "scheduler_enabled", True):
            await self._monitor_coordinator.start(ctx, self.notification_bus, settings)

        # Reentry: start only when explicitly enabled
        if getattr(settings, "agent_reentry_enabled", False):
            await self._reentry_coordinator.start(
                ctx, self._settings, self._turn_admission, self.notification_bus,
                request_approval=self._request_approval,
            )

        # Platform observers: start FS/clipboard/focus signal collection
        if getattr(settings, "observation_enabled", True):
            event_bus = getattr(ctx, "event_bus", None)
            if event_bus is not None:
                try:
                    from leapflow.platform.observers import ObserverConfig
                    from leapflow.platform.observers.daemon import ObservationDaemon
                    self._observation = ObservationDaemon(
                        bus=event_bus, config=ObserverConfig.from_settings(settings),
                    )
                    await self._observation.start()
                except Exception:
                    logger.debug("daemon: observation subsystem start failed", exc_info=True)
                    self._observation = None

    async def _start_environment_sources(self, ctx: Any) -> None:
        """Start environment sources inside the daemon lifecycle.

        Two independent sources are considered:
        - LeapSpaceEnvironmentSource: experiment-only, requires explicit config.
        - PhysicalEnvironmentSource: available whenever hardware is admitted,
          regardless of environment_mode.  Observes device topology, health,
          and affordance changes through HCP.
        """
        from leapflow.perception.environment_source import EnvironmentSourceManager

        settings = getattr(ctx, "settings", self._settings)
        manager = EnvironmentSourceManager(ctx.record_environment_observation)
        registered_any = False

        # ── LeapSpace source (experiment-only) ──
        if (
            str(getattr(settings, "environment_mode", "production")) == "experiment"
            and bool(getattr(settings, "environment_leapspace_enabled", False))
        ):
            state_root = str(getattr(settings, "environment_leapspace_state_root", "") or "")
            session_id = str(getattr(settings, "environment_leapspace_session_id", "") or "")
            if state_root and session_id:
                try:
                    from leapflow.layout import workspace_id_for_path
                    from leapflow.perception.leapspace_source import LeapSpaceEnvironmentSource

                    manager.register(
                        LeapSpaceEnvironmentSource(
                            state_root,
                            workspace_id=workspace_id_for_path(self._workspace_root()),
                            session_id=session_id,
                            poll_interval_s=float(
                                getattr(settings, "environment_leapspace_poll_interval_s", 0.5)
                            ),
                        )
                    )
                    registered_any = True
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not register LeapSpaceEnvironmentSource: %s", exc, exc_info=True)
            else:
                logger.warning(
                    "LeapSpace environment source requires both state_root and session_id"
                )

        # ── Physical hardware source (available whenever hardware is admitted) ──
        hardware_registry = getattr(ctx, "_hardware_registry", None)
        if hardware_registry is not None:
            try:
                from leapflow.hardware.environment_source import PhysicalEnvironmentSource

                physical_source = PhysicalEnvironmentSource(
                    hardware_registry,
                    evidence_store=getattr(hardware_registry, "evidence_store", None),
                )
                manager.register(physical_source)
                registered_any = True
                logger.info("Registered PhysicalEnvironmentSource for hardware observation")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not register PhysicalEnvironmentSource: %s", exc, exc_info=True)

        if not registered_any:
            return

        await manager.start()
        self._environment_source_manager = manager

    def start_deferred_init(self) -> None:
        """Start background non-critical initialization once."""
        if self._ctx is None:
            raise RuntimeError("leapd runtime is not initialized")
        if self._deferred_init_task is None or self._deferred_init_task.done():
            self._deferred_init_task = asyncio.create_task(self._run_deferred_init(self._ctx))

    async def shutdown(
        self, *, reason: str = "leapd stopping", requested_by: dict[str, Any] | None = None
    ) -> None:
        notifier = getattr(self, "_shutdown_notifier", None)
        if notifier is not None:
            await notifier(reason, requested_by)
        self._build_staleness.cancel_pending()
        if self._ctx is None:
            return
        ctx = self._ctx
        self._ctx = None
        ctx._runtime_config_reload_callback = None
        reload_task = getattr(self, "_reentry_reload_task", None)
        if reload_task is not None and not reload_task.done():
            reload_task.cancel()
            await asyncio.gather(reload_task, return_exceptions=True)
        environment_sources = self._environment_source_manager
        self._environment_source_manager = None
        if environment_sources is not None:
            await environment_sources.close()
        # Stop background deferred init first: its yield points allow cleanup
        # to interleave with a half-initialized context otherwise.
        task = self._deferred_init_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._deferred_init_task = None
        # The service-level task above only *waits* (shielded) on the
        # context's runner task; cancel the runner itself so deferred init
        # actually stops before cleanup proceeds.
        runner = getattr(ctx, "_deferred_task", None)
        if runner is not None and not runner.done():
            runner.cancel()
            try:
                await runner
            except (asyncio.CancelledError, Exception):
                pass
        await self._reentry_coordinator.stop()
        if self._observation is not None:
            try:
                await self._observation.stop()
            except Exception:
                logger.debug("daemon: observation stop failed", exc_info=True)
            self._observation = None
        await self._monitor_coordinator.stop()
        registry = self._session_coordinator.registry
        if registry is not None:
            await registry.drain_background()
        checkpoint_open_connection(ctx)
        await ctx.cleanup()

    async def _run_deferred_init(self, ctx: Any) -> None:
        """Background non-critical initialization."""
        try:
            # This task is created before the RPC server task in serve_daemon().
            # Yield once so the control-plane socket can start accepting status
            # and recovery RPCs before the heavier deferred phases begin.
            await asyncio.sleep(0)
            await ctx._ensure_deferred()
        except Exception:
            logger.warning("Deferred initialization failed; components will init on first use", exc_info=True)

    @property
    def context(self) -> Any:
        """Return the initialized Context or raise a clear lifecycle error."""
        if self._ctx is None:
            raise RuntimeError("leapd runtime is not initialized")
        return self._ctx

    # ── Backward-compat properties ───────────────────────────────────

    @property
    def _monitors(self) -> Any | None:
        """Backward-compat: used by test fixtures that inject MonitorManager directly.

        Prefer MonitorCoordinator API for new code.
        """
        return self._monitor_coordinator._monitors

    @_monitors.setter
    def _monitors(self, value: Any) -> None:
        self._monitor_coordinator._monitors = value

    @property
    def _session_registry(self) -> Any:
        """Backward-compat: used by test fixtures that inject SessionRegistry directly.

        Prefer SessionCoordinator API for new code.
        """
        return self._session_coordinator._session_registry

    @_session_registry.setter
    def _session_registry(self, value: Any) -> None:
        self._session_coordinator._session_registry = value

    async def attach_realtime(self, **kwargs: Any) -> Any:
        """Attach an admitted local plugin data plane to its exact caller session.

        Media is not serialized through RPC; source plugins supply playback,
        noise admission and caller-owned protective hold through injected ports.
        """
        from leapflow.daemon.realtime import attach_realtime

        return await attach_realtime(self, **kwargs)

    async def realtime_attach(self, *, session_id: str, workspace_root: str, source: str,
                              channel: str, format: dict[str, Any],
                              sources: list[dict[str, Any]] | None = None) -> AsyncIterator[StreamChunk]:
        """Attach declared daemon-local media over the existing routed stream lifecycle."""
        from leapflow.daemon.realtime import realtime_attach

        async with aclosing(realtime_attach(self, session_id=session_id, workspace_root=workspace_root,
                source=source, channel=channel, format=format, sources=sources)) as stream:
            async for chunk in stream:
                yield chunk

    async def realtime_control(self, session_id: str = "", workspace_root: str = "",
                               action: str = "status") -> dict[str, Any]:
        """Metadata-only attachment control bound to the client's named workspace."""
        from leapflow.daemon.realtime import control_realtime

        return await control_realtime(self, session_id=session_id, workspace_root=workspace_root, action=action)

    # ── Core execution: engine_chat ──────────────────────────────────

    async def engine_chat(self, message: str, **kwargs: Any) -> AsyncIterator[StreamChunk]:
        request_id = str(kwargs.get("request_id") or uuid.uuid4().hex[:12])
        workspace_arg = str(kwargs.get("workspace_root") or "").strip()
        installation_error = await asyncio.to_thread(runtime_installation_error)
        if installation_error:
            # Refuse before warming, admission, session construction, or engine I/O.
            # A reinstall changes future imports, not this process's package path.
            raise RuntimeError(installation_error)

        # Ensure deferred init completed. Emit a status chunk first so the
        # server dispatch loop receives an immediate first chunk (keepalive
        # heartbeats start right away) before the potentially long wait.
        ctx = self._ctx
        if ctx is not None and not getattr(ctx, '_deferred_initialized', True):
            yield StreamChunk(
                event_type="status",
                content="Warming up runtime components...",
                request_id=request_id,
            )
            try:
                # Bounded wait: _ensure_deferred() shields the background
                # runner task, so a timeout here cancels only this wait —
                # deferred init keeps running in the background.
                await asyncio.wait_for(
                    ctx._ensure_deferred(), timeout=self._DEFERRED_WAIT_TIMEOUT_S,
                )
            except asyncio.TimeoutError:
                logger.info(
                    "Deferred init still in progress after %.0fs; serving turn "
                    "in critical-only mode", self._DEFERRED_WAIT_TIMEOUT_S,
                )
                yield StreamChunk(
                    event_type="status",
                    content=(
                        "Runtime is still warming up; answering with core "
                        "capabilities only. Full capabilities return shortly."
                    ),
                    request_id=request_id,
                    metadata={"degraded": "warmup"},
                )
            except Exception:
                logger.warning(
                    "Deferred init failed; serving turn in critical-only mode",
                    exc_info=True,
                )
                yield StreamChunk(
                    event_type="status",
                    content=(
                        "Some runtime components failed to initialize; answering "
                        "with core capabilities only. See daemon logs for details."
                    ),
                    request_id=request_id,
                    metadata={"degraded": "deferred_init_failed"},
                )

        # Busy-feedback for clients when all slots occupied
        if self._turn_admission.locked():
            admission = self._turn_admission_status(queued_delta=1)
            active = int(admission.get("active", 0) or 0)
            cap = int(admission.get("max_concurrent", 1) or 1)
            waiting = int(admission.get("waiting", 0) or 0)
            yield StreamChunk(
                request_id=request_id,
                content=(
                    f"leapd turn capacity is full ({active}/{cap}); "
                    f"your request is waiting for a daemon slot (waiting:{waiting}). "
                    "To raise the cap, run `leap config set daemon.max_concurrent_turns N` "
                    "then `leap daemon restart`. Use `/cancel` to interrupt running work."
                ),
                event_type="status",
                metadata={
                    "request_id": request_id, "queued": True,
                    "active_request_id": self._active_engine_request_id or "",
                    "turn_admission": admission,
                },
            )

        async with self._turn_admission.turn_slot():
            self._prune_engine_request_ledger()
            existing = self._engine_request_ledger.get(request_id)
            if existing and existing.get("status") == "completed":
                for chunk in existing.get("chunks", []):
                    if isinstance(chunk, StreamChunk):
                        metadata = dict(chunk.metadata or {})
                        metadata["replayed_request"] = True
                        yield StreamChunk(
                            request_id=request_id, content=chunk.content,
                            done=chunk.done, event_type=chunk.event_type,
                            metadata=metadata,
                        )
                return
            if existing and existing.get("status") == "running":
                yield StreamChunk(
                    request_id=request_id,
                    content="Duplicate engine request is already running.",
                    event_type="status",
                    metadata={"request_id": request_id, "duplicate_request": True},
                )
                return

            request_record: dict[str, Any] = {"status": "running", "chunks": [], "created_at": time.time()}
            self._engine_request_ledger[request_id] = request_record
            ctx = self.context
            try:
                if ctx.reload_runtime_config_if_changed():
                    chunk = StreamChunk(
                        request_id=request_id,
                        content="Configuration reloaded in leapd.",
                        event_type="status",
                        metadata={
                            **engine_context_metadata(self._active_engine(), ctx.settings),
                            "llm_model": getattr(ctx.settings, "llm_model", ""),
                            "request_id": request_id,
                        },
                    )
                    request_record["chunks"].append(chunk)
                    yield chunk

                engine = getattr(ctx, "engine", None)
                if engine is None:
                    raise RuntimeError("leapd engine is not initialized")

                # Route turn to session engine (isolated per-session engines prevent
                # cross-contamination; primary session reuses base engine).
                session_id = str(kwargs.get("session_id") or "")
                workspace_root = workspace_arg or str(self._workspace_root())
                if workspace_arg and not session_id:
                    session_id = request_id

                session_lock: asyncio.Lock | None = None
                if session_id:
                    from leapflow.daemon.session_registry import WorkspaceMismatchError
                    try:
                        if workspace_arg:
                            persisted_root = persisted_session_workspace(engine, session_id)
                            if persisted_root:
                                expected = Path(persisted_root).expanduser().resolve()
                                requested = Path(workspace_arg).expanduser().resolve()
                                if expected != requested:
                                    raise WorkspaceMismatchError(session_id, expected, requested)
                        exec_ctx = await self._ensure_session_registry(engine).acquire(
                            session_id, workspace_root=workspace_root,
                        )
                    except WorkspaceMismatchError as exc:
                        chunk = StreamChunk(
                            request_id=request_id, content=str(exc), event_type="error",
                            metadata={
                                "request_id": request_id, "workspace_mismatch": True,
                                "session_id": exc.session_id,
                                "expected_workspace_root": str(exc.expected),
                                "requested_workspace_root": str(exc.requested),
                            },
                        )
                        request_record["chunks"].append(chunk)
                        request_record["status"] = "failed"
                        request_record["completed_at"] = time.time()
                        yield chunk
                        return
                    engine = exec_ctx.engine
                    session_lock = exec_ctx.lock
                    if getattr(engine, "_current_session_id", None) != session_id:
                        engine._current_session_id = session_id

                # Serialize turns within one session. Say so when a previous turn
                # (typically one still unwinding after /cancel) holds the lock,
                # rather than leaving the client on a bare "Thinking…".
                if session_lock is not None:
                    if session_lock.locked():
                        yield StreamChunk(
                            request_id=request_id,
                            content="Waiting for the previous turn in this session to finish…",
                            event_type="status",
                            metadata={"request_id": request_id, "session_busy": True},
                        )
                    await session_lock.acquire()

                enable_thinking = bool(kwargs.get("enable_thinking", False))
                approval_queue: asyncio.Queue[StreamChunk] = asyncio.Queue()
                previous_request_id = self._active_engine_request_id
                route_token: Any = None
                outcome_token = outcome_response_enabled.set(kwargs.get("observe_outcomes") is True)
                try:
                    route_token = _approval_route.set((approval_queue, request_id))
                    self._approval_coordinator.register_route(request_id)
                    self._active_engine_request_id = request_id
                    self._active_engines[request_id] = engine
                    if hasattr(engine, "set_user_outcome_observer"):
                        engine.set_user_outcome_observer(self._user_outcome_observer)
                    sig = inspect.signature(engine.run_stream)
                    if "request_id" in sig.parameters:
                        stream = engine.run_stream(message, enable_thinking=enable_thinking, request_id=request_id)
                    else:
                        stream = engine.run_stream(message, enable_thinking=enable_thinking)
                    async with aclosing(self._stream_engine_events(
                        stream, approval_queue, request_id=request_id, engine=engine,
                    )) as events:
                        async for chunk in events:
                            request_record["chunks"].append(chunk)
                            yield chunk
                    request_record["status"] = "completed"
                    request_record["completed_at"] = time.time()
                    self._prune_engine_request_ledger()
                finally:
                    # Ownership first: the lock and the engine registration must be
                    # released even if a later bookkeeping step raises.
                    if session_lock is not None:
                        session_lock.release()
                    self._active_engines.pop(request_id, None)
                    self._active_engine_request_id = previous_request_id
                    self._end_engine_turn_route(request_id, route_token)
                    try:
                        outcome_response_enabled.reset(outcome_token)
                    except ValueError:
                        # A foreign finalizer cannot reset the turn's token. Leave
                        # its own caller capability intact and finish cancellation.
                        logger.warning(
                            "daemon: turn %s finalized outside its Context; outcome capability not reset",
                            request_id,
                        )
            except (asyncio.CancelledError, GeneratorExit):
                # The daemon ended the turn itself (detach grace over, grace off, or
                # leapd stopping; GeneratorExit is the generator being closed at a
                # yield, CancelledError is a step being cancelled at an await). Record
                # it so a re-attach replays what it did and then says it was
                # cancelled, instead of reporting it as still running.
                request_record["status"] = "cancelled"
                request_record["completed_at"] = time.time()
                self._prune_engine_request_ledger()
                raise
            except Exception:
                request_record["status"] = "failed"
                request_record["completed_at"] = time.time()
                self._prune_engine_request_ledger()
                raise

    def _end_engine_turn_route(self, request_id: str, route_token: Any) -> None:
        """Tear down a finished turn's approval route, tolerating a foreign Context."""
        try:
            if route_token is not None:
                _approval_route.reset(route_token)
        except ValueError:
            logger.warning(
                "daemon: turn %s finalized outside its Context; approval route not reset",
                request_id,
            )
        try:
            cancel_observer_for_request(self._user_outcome_observer, request_id)
        except Exception:
            logger.warning("daemon: outcome cancellation failed for turn %s", request_id, exc_info=True)
        try:
            self._approval_coordinator.unregister_route(request_id)
            self._approval_coordinator.deny_for_request(request_id, reason="turn_ended")
        except Exception:
            logger.warning("daemon: approval cleanup failed for turn %s", request_id, exc_info=True)

    async def engine_cancel(self, request_id: str = "") -> bool:
        targets: list[Any] = []
        if request_id:
            # A named turn cancels only that turn: never another client's work.
            eng = self._active_engines.get(request_id)
            if eng is None:
                return False
            targets = [eng]
        else:
            targets = list(self._active_engines.values())
        if not targets:
            ctx = self.context
            eng = getattr(ctx, "engine", None)
            if eng is not None:
                targets = [eng]
        cancelled = False
        for eng in targets:
            if eng is not None and hasattr(eng, "cancel"):
                result = eng.cancel()
                if hasattr(result, "__await__"):
                    await result
                cancelled = True
        return cancelled

    async def engine_attach(self, request_id: str = "", after: int = 0) -> AsyncIterator[StreamChunk]:
        """Replay what an ended turn produced, from event ``after`` onwards.

        Only the ledger answers here. A live turn is served by the server's pump, so
        reaching the service means the turn has ended; one this leapd never saw --
        or lost with a restart -- is refused, so a client re-attaching to it never
        re-runs a turn that may already have had side effects.
        """
        self._prune_engine_request_ledger()
        record = self._engine_request_ledger.get(request_id)
        if record is None:
            raise ValueError(
                f"Turn {request_id} is not on this leapd: it ended with an earlier "
                "daemon process or never arrived."
            )
        for chunk in record.get("chunks", [])[max(0, int(after)):]:
            if isinstance(chunk, StreamChunk):
                metadata = dict(chunk.metadata or {})
                metadata["replayed_request"] = True
                yield StreamChunk(
                    request_id=request_id, content=chunk.content,
                    done=chunk.done, event_type=chunk.event_type,
                    metadata=metadata,
                )
        if record.get("status") != "completed":
            yield StreamChunk(
                request_id=request_id,
                content=(
                    f"Turn {request_id} is no longer running on leapd (status: "
                    f"{record.get('status')}). Check what it changed before continuing."
                ),
                event_type="status",
                metadata={"request_id": request_id, "turn_ended": record.get("status")},
            )
        return

    # ── Stream event fusion ──────────────────────────────────────────

    async def _stream_engine_events(
        self,
        stream: AsyncIterator[object],
        approval_queue: asyncio.Queue[StreamChunk],
        *,
        request_id: str = "",
        engine: Any = None,
    ) -> AsyncIterator[StreamChunk]:
        engine_task: asyncio.Task[Any] | None = asyncio.create_task(anext(stream))
        approval_task: asyncio.Task[StreamChunk] | None = asyncio.create_task(approval_queue.get())
        try:
            while engine_task is not None:
                wait_set = {task for task in (engine_task, approval_task) if task is not None}
                done, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                if approval_task is not None and approval_task in done:
                    yield approval_task.result()
                    approval_task = asyncio.create_task(approval_queue.get())
                    continue
                if engine_task in done:
                    try:
                        event = engine_task.result()
                    except StopAsyncIteration:
                        engine_task = None
                        break
                    stream_event = normalize_stream_event(event)
                    yield self._chunk_from_event(
                        stream_event, request_id=request_id, engine=engine,
                    )
                    engine_task = asyncio.create_task(anext(stream))
        finally:
            # Await cancelled children before closing: ``aclose()`` on a stream whose
            # ``anext`` is still in flight raises "already running" and leaves the
            # engine loop alive with nobody consuming it.
            children = [
                task for task in (engine_task, approval_task)
                if task is not None and not task.done()
            ]
            for task in children:
                task.cancel()
            if children:
                await asyncio.gather(*children, return_exceptions=True)
            try:
                cancel_observer_for_queue(self._user_outcome_observer, approval_queue)
            except Exception:
                logger.warning("daemon: outcome cancellation failed for stream", exc_info=True)
            try:
                self._approval_coordinator.deny_for_queue(approval_queue, reason="stream_closed")
            except Exception:
                logger.warning("daemon: approval queue cleanup failed", exc_info=True)
            if hasattr(stream, "aclose"):
                try:
                    await stream.aclose()
                except Exception:
                    logger.warning("daemon: failed to close engine stream", exc_info=True)

    def _active_engine(self, session_id: str = "") -> Any:
        """Return the engine holding a caller's live conversation state.

        ``ctx.engine`` is only a template used to build per-session engines and
        never accumulates a conversation, so reading it yields zero turns and zero
        context — which has surfaced repeatedly as an empty LeapBoard and a status
        bar stuck at ``0/<limit>``. Anything assembling runtime metadata must come
        through here rather than reaching for ``ctx.engine`` directly.

        Pass the caller's ``session_id``. Omitting it resolves "whichever session
        was most recently active", which on a daemon serving several workspaces is
        somebody else's — acceptable only for genuinely cross-session views.
        """
        ctx = self._ctx
        if ctx is None:
            return None
        engine, _ = self._session_coordinator.resolve_session_engine(ctx, session_id)
        return engine

    def _chunk_from_event(
        self, event: StreamEvent, *, request_id: str = "", engine: Any,
    ) -> StreamChunk:
        """Wrap an engine stream event as an RPC chunk with runtime metadata.

        ``engine`` is required and must be the engine that produced the event —
        the per-session one. There is deliberately no fallback: resolving "some
        active engine" would report the base engine (no conversation, so context
        reads 0) or, on a daemon serving several TUIs, another client's session —
        whose id the client would then adopt as its own.
        """
        ctx = self.context
        metadata = dict(event.metadata or {})
        session_id = getattr(engine, "_current_session_id", "") if engine is not None else ""
        if request_id:
            metadata.setdefault("request_id", request_id)
        if session_id:
            metadata.setdefault("session_id", str(session_id))
        if engine is not None:
            metadata.update(engine_context_metadata(engine, getattr(ctx, "settings", self._settings)))
            outcome = getattr(engine, "_last_turn_outcome", None)
            if event.type == "final" and outcome is not None and outcome.turn_id == engine._current_turn_id:
                metadata["terminal_status"] = outcome.status
                if outcome.skill_outcome is not None:
                    metadata["task_status"] = outcome.skill_outcome.task_status
                    metadata["verified_success"] = outcome.skill_outcome.verified_success
        return StreamChunk(
            request_id=request_id, content=event.content,
            done=False, event_type=event.type, metadata=metadata,
        )

    # ── Delegate: session ────────────────────────────────────────────

    async def session_create(self, **kwargs: Any) -> dict[str, Any]:
        return await self._session_coordinator.create(self.context, **kwargs)

    async def session_resume(self, session_id: str) -> dict[str, Any]:
        return await self._session_coordinator.resume(self.context, session_id)

    async def session_history(self, limit: int = 200, session_id: str = "") -> dict[str, Any]:
        return await self._session_coordinator.get_history(
            self._ctx, self._settings, limit=limit, session_id=session_id,
        )

    async def session_execution_detail(
        self, session_id: str, idempotency_key: str, *, workspace_root: str = "",
    ) -> dict[str, Any]:
        return await self._session_coordinator.get_execution_detail(
            self._ctx, self._settings, session_id, idempotency_key,
            workspace_root=workspace_root,
        )

    async def session_detail(
        self,
        session_id: str,
        limit: int = 200,
        offset: int = 0,
        include_inactive: bool = True,
        workspace_root: str = "",
        message_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        return await self._session_coordinator.get_detail(
            self._ctx,
            self._settings,
            session_id,
            limit=limit,
            offset=offset,
            include_inactive=include_inactive,
            workspace_root=workspace_root,
            message_ids=message_ids,
        )

    async def session_analyze(self) -> dict[str, Any]:
        return await self._session_coordinator.analyze(self._monitors, self._ctx, self._settings)

    async def evolution_run(
        self,
        *,
        session_id: str,
        reason: str = "manual",
        wait: bool = False,
        timeout_s: float = 180.0,
    ) -> dict[str, Any]:
        """Finalize one explicitly named session in the daemon-owned event stream."""
        ctx = self._ctx
        if ctx is None:
            return {"ok": False, "error": "daemon context unavailable"}
        normalized_session_id = str(session_id or "").strip()
        if not normalized_session_id:
            return {"ok": False, "error": "session_id is required"}
        session_registry = self._session_coordinator.registry
        session_context = (
            session_registry.get(normalized_session_id)
            if session_registry is not None
            else None
        )
        workspace_root = (
            str(session_context.workspace_root) if session_context is not None else ""
        )
        if wait:
            try:
                await asyncio.wait_for(
                    ctx._ensure_deferred(),
                    timeout=self._DEFERRED_WAIT_TIMEOUT_S,
                )
            except asyncio.TimeoutError:
                logger.info("Deferred init still running; teacher job will remain queued")
        try:
            return await ctx.run_learning_boundary(
                reason=str(reason or "manual"),
                session_id=normalized_session_id,
                workspace_root=workspace_root,
                wait=bool(wait),
                timeout_s=min(max(0.1, float(timeout_s)), 600.0),
            )
        except Exception as exc:  # noqa: BLE001 - reported to the caller, never fatal
            logger.warning("daemon: learning boundary failed: %s", exc, exc_info=True)
            return {
                "ok": False,
                "error": str(exc),
                "reason": str(reason or "manual"),
                "session_id": normalized_session_id,
            }

    async def evolution_projection(
        self,
        *,
        session_id: str,
        rebuild: bool = False,
    ) -> dict[str, Any]:
        ctx = self._ctx
        if ctx is None:
            return {"ok": False, "error": "daemon context unavailable"}
        normalized_session_id = str(session_id or "").strip()
        if not normalized_session_id:
            return {"ok": False, "error": "session_id is required"}
        return await ctx.evolution_projection(
            session_id=normalized_session_id,
            rebuild=bool(rebuild),
        )

    async def evolution_projection_aggregate(
        self,
        *,
        rebuild: bool = False,
    ) -> dict[str, Any]:
        ctx = self._ctx
        if ctx is None:
            return {"ok": False, "error": "daemon context unavailable"}
        return await ctx.evolution_projection(aggregate=True, rebuild=bool(rebuild))

    def _ensure_session_registry(self, base_engine: Any) -> Any:
        return self._session_coordinator.ensure_registry(base_engine, self._settings)

    def _on_runtime_config_reloaded(self, ctx: Any) -> None:
        """Apply config to every live session before config_set returns."""
        self._settings = ctx.settings
        self._propagate_config_to_sessions(ctx)
        self._monitor_coordinator.update_settings(ctx.settings)
        task = getattr(self, "_reentry_reload_task", None)
        if task is None or task.done():
            self._reentry_reload_task = asyncio.create_task(self._sync_reentry_runtime(ctx))

    async def _sync_reentry_runtime(self, ctx: Any) -> None:
        """Converge lifecycle to the latest setting; rapid toggles cannot spawn twice."""
        try:
            while self._ctx is ctx:
                enabled = bool(getattr(self._settings, "agent_reentry_enabled", False))
                if enabled and not self._reentry_coordinator.is_running():
                    await self._reentry_coordinator.start(
                        ctx, self._settings, self._turn_admission, self.notification_bus,
                        request_approval=self._request_approval,
                    )
                elif not enabled and self._reentry_coordinator.is_running():
                    await self._reentry_coordinator.stop()
                if enabled == bool(getattr(self._settings, "agent_reentry_enabled", False)):
                    return
        except Exception:
            logger.warning("Reentry runtime config reload failed", exc_info=True)

    def _propagate_config_to_sessions(self, ctx: Any) -> None:
        """Propagate updated LLM/config to all active session engines."""
        registry = self._session_coordinator.registry
        if registry is None:
            return
        settings = ctx.settings
        llm = ctx.llm
        vlm = getattr(ctx, "vlm", None)
        classifier = getattr(ctx, "intent_classifier", None)
        from leapflow.engine.session.session_factory import _settings_for_workspace
        from leapflow.memory.providers.working import resolve_working_memory_max_tokens

        for sid in registry.session_ids():
            session_ctx = registry.get(sid)
            if session_ctx is None:
                continue
            engine = session_ctx.engine
            if engine is None or engine is getattr(ctx, "engine", None):
                # Base engine is already reconfigured by reload_runtime_config_if_changed.
                continue
            try:
                session_settings = _settings_for_workspace(settings, session_ctx.workspace_root)
                engine.reconfigure_runtime(
                    settings=session_settings,
                    llm=llm,
                    vlm=vlm,
                    classifier=classifier,
                )
                memory = getattr(engine, "_wm", None)
                reconfigure_memory = getattr(memory, "reconfigure_max_tokens", None)
                if callable(reconfigure_memory):
                    reconfigure_memory(resolve_working_memory_max_tokens(
                        int(getattr(settings, "memory_working_max_tokens", 0) or 0),
                        int(getattr(engine, "active_context_length", 0) or settings.llm_context_length),
                    ))
            except Exception:
                logger.debug(
                    "Failed to propagate config to session %s", sid, exc_info=True,
                )

    # ── Delegate: watch (monitor subsystem) ──────────────────────────

    def has_active_watches(self) -> bool:
        return self._monitor_coordinator.has_active_watches()

    async def _watch_runtime_summary(self) -> dict[str, Any]:  # backward-compat
        return await self._monitor_coordinator.get_summary()

    async def watch_arm(self, spec: dict[str, Any]) -> dict[str, Any]:
        return await self._monitor_coordinator.arm(spec)

    async def watch_list(self) -> list[dict[str, Any]]:
        return await self._monitor_coordinator.list_watches()

    async def watch_get(self, watch_id: str) -> dict[str, Any]:
        return await self._monitor_coordinator.get_watch(watch_id)

    async def watch_pause(self, watch_id: str) -> dict[str, Any]:
        return await self._monitor_coordinator.pause(watch_id)

    async def watch_resume(self, watch_id: str) -> dict[str, Any]:
        return await self._monitor_coordinator.resume(watch_id)

    async def watch_stop(self, watch_id: str) -> dict[str, Any]:
        return await self._monitor_coordinator.stop_watch(watch_id)

    async def watch_mute(self, watch_id: str, muted: bool = True) -> dict[str, Any]:
        return await self._monitor_coordinator.mute(watch_id, muted)

    async def watch_refresh(self, watch_id: str) -> dict[str, Any]:
        return await self._monitor_coordinator.refresh(watch_id)

    async def watch_findings(self, watch_id: str = "", limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        return await self._monitor_coordinator.findings(watch_id, limit, offset)

    # ── Delegate: approval ───────────────────────────────────────────

    async def outcome_respond(self, request_id: str, response: dict[str, Any]) -> dict[str, Any]:
        """Accept a human's exact pending response, never an approval decision."""
        return await self._user_outcome_observer.resolve(request_id, response)

    async def approval_status(self) -> dict[str, Any]:
        return self._approval_coordinator.get_status()

    async def approval_resolve(self, pending_id: str, decision: str, reason: str = "") -> dict[str, Any]:
        return await self._approval_coordinator.resolve(pending_id, decision, reason)

    async def approval_cancel(self, pending_id: str, reason: str = "cancelled") -> dict[str, Any]:
        return await self._approval_coordinator.cancel(pending_id, reason)

    async def _request_approval(self, request: Any) -> str:
        """Route approval through the ContextVar-based turn routing."""
        route = _approval_route.get()
        return await self._approval_coordinator.request_approval(request, route)

    def _deny_pending_for_request(self, request_id: str, reason: str = "turn_ended") -> None:
        """Backward-compat delegate (used by tests)."""
        self._approval_coordinator.deny_for_request(request_id, reason)

    def _release_orphaned_approvals(self) -> int:
        """Release pendings whose owning turn/command is gone (used by tests).

        Named for what it does: pending approvals have no TTL, so this is a
        liveness sweep, not a staleness sweep.
        """
        return self._approval_coordinator.prune_orphaned()

    # ── Delegate: host backend ───────────────────────────────────────

    async def host_status(self) -> dict[str, Any]:
        ctx = self.context
        status_fn = getattr(ctx, "host_backend_status", None)
        if callable(status_fn):
            return dict(await status_fn())
        return host_backend_status(ctx)

    async def host_start(self) -> dict[str, Any]:
        async with self._turn_admission.exclusive():
            ctx = self.context
            start = getattr(ctx, "host_backend_start", None)
            if not callable(start):
                return {"ok": False, "started": False, "last_error": "host lifecycle is unavailable"}
            return dict(await start())

    async def host_stop(self) -> dict[str, Any]:
        async with self._turn_admission.exclusive():
            ctx = self.context
            stop = getattr(ctx, "host_backend_stop", None)
            if not callable(stop):
                return {"ok": False, "started": False, "last_error": "host lifecycle is unavailable"}
            return dict(await stop())

    async def host_restart(self) -> dict[str, Any]:
        async with self._turn_admission.exclusive():
            ctx = self.context
            restart = getattr(ctx, "host_backend_restart", None)
            if not callable(restart):
                return {"ok": False, "started": False, "last_error": "host lifecycle is unavailable"}
            return dict(await restart())

    # ── Delegate: hardware sampling control ────────────────────────────
    #
    # Daemon-global like ``host_*``: hardware sampling is not session-scoped, so
    # these take no ``session_id`` and a caller with no session gets no session
    # identity by construction. Unlike engine turns they do NOT take the turn
    # admission slot: a direct human intervention (pause a runaway bench, resume
    # after a fix) must take effect at once rather than queue behind engine work,
    # matching the immediacy of ``hw estop``.

    async def hardware_pause(self, device: str = "") -> dict[str, Any]:
        """Pause the daemon-owned sampling loop for one device (fail-closed).

        Daemon-global: hardware sampling is shared daemon state, not session
        state, so this accepts no ``session_id`` and returns none. It does not
        occupy a turn-admission slot -- it is a direct control action rather than
        a turn -- so it is safe to invoke from concurrent TUIs; the effect is
        shared and visible to every connected client.
        """
        ctx = self._ctx
        if ctx is None:
            return {
                "ok": False, "code": "runtime_unavailable", "device": device,
                "error": "leapd runtime is not initialized yet; retry once it is ready.",
            }
        registry = getattr(ctx, "_hardware_registry", None)
        if registry is None:
            return {
                "ok": False, "code": "hardware_disabled", "device": device,
                "error": "Hardware is disabled for this profile; there is nothing to pause.",
            }
        return await pause_hardware_sampling(registry, device)

    async def hardware_resume(self, device: str = "") -> dict[str, Any]:
        """Resume the daemon-owned sampling loop for one device (fail-closed).

        Daemon-global: hardware sampling is shared daemon state, not session
        state, so this accepts no ``session_id`` and returns none. It does not
        occupy a turn-admission slot -- it is a direct control action rather than
        a turn -- so it is safe to invoke from concurrent TUIs; the resumed
        sampling is shared and visible to every connected client.
        """
        ctx = self._ctx
        if ctx is None:
            return {
                "ok": False, "code": "runtime_unavailable", "device": device,
                "error": "leapd runtime is not initialized yet; retry once it is ready.",
            }
        registry = getattr(ctx, "_hardware_registry", None)
        if registry is None:
            return {
                "ok": False, "code": "hardware_disabled", "device": device,
                "error": "Hardware is disabled for this profile; there is nothing to resume.",
            }
        # Reuse the emitter installed at daemon startup so resumed channels reach
        # the same signal path as the original loop; fall back to rebuilding it
        # from the context if it was never set.
        emit = getattr(registry, "_event_emitter", None)
        if emit is None:
            getter = getattr(ctx, "_hardware_event_emitter", None)
            emit = getter() if callable(getter) else None
        return await resume_hardware_sampling(registry, device, emit=emit)

    # ── Delegate: hardware inventory (read-only) ───────────────────────
    #
    # Daemon-global for the same reason sampling control is: the admitted device set
    # is shared daemon state, so these take no ``session_id`` and return none. Both
    # are pure reads off the registry and the reading store -- no transport is opened
    # and nothing is probed -- which is what makes them safe to expose to the board.

    def _hardware_registry_or_error(self, action: str) -> tuple[Any, dict[str, Any] | None]:
        """Resolve the registry, or the structured refusal to return instead.

        Shared by every hardware read so the two "not available yet" cases keep one
        wording and one code. They are genuinely different situations -- a daemon
        still starting up will work shortly, a profile with hardware off never will --
        and a caller that cannot tell them apart cannot advise anyone.
        """
        ctx = self._ctx
        if ctx is None:
            return None, {
                "ok": False,
                "code": "runtime_unavailable",
                "error": f"leapd runtime is not initialized yet; retry {action} once it is ready.",
            }
        registry = getattr(ctx, "_hardware_registry", None)
        if registry is None:
            return None, {
                "ok": False,
                "code": "hardware_disabled",
                "error": (
                    "Hardware is disabled for this profile. Enable it "
                    "(`leap config set hardware.enabled true`) and restart the daemon."
                ),
            }
        return registry, None

    async def hardware_inventory(self) -> dict[str, Any]:
        """List every admitted device grouped by declared class. Read-only."""
        registry, refusal = self._hardware_registry_or_error("the inventory")
        if refusal is not None:
            return refusal
        from leapflow.hardware.observability import build_inventory

        return build_inventory(registry)

    async def hardware_device(self, device: str = "") -> dict[str, Any]:
        """Describe one device: channels, latest sampled values, controls, previews.

        Values come from the sampling ring and the reading store, never from a fresh
        transport read: opening a device page must not be the reason a bus is busy.
        """
        registry, refusal = self._hardware_registry_or_error("the device view")
        if refusal is not None:
            return {**refusal, "device": device}
        from leapflow.hardware.observability import build_device_view

        return build_device_view(registry, device)

    async def hardware_runtime_snapshot(
        self, session_id: str = "", run_id: str = "", sources: list[str] | None = None,
        after: int = 0, workspace_root: str = "", runtime_key: str = "",
    ) -> dict[str, Any]:
        """Observe a named workspace-bound session without materializing it.

        Direct daemon clients already own the full RPC surface. Board requests also
        carry a session-bound bearer minted by the owning /board runtime command;
        the shared Board token and editable query parameters cannot mint one.
        """
        from leapflow.hardware.observability.runtime import build_runtime_snapshot, fit_runtime_snapshot

        session_id = str(session_id or "").strip()
        engine, denial = self._runtime_scope_engine(session_id, workspace_root, runtime_key)
        if denial is not None:
            return denial
        if sources is not None and (not isinstance(sources, list) or any(not isinstance(s, str) for s in sources)):
            return {"ok": False, "code": "invalid_sources", "schema_version": 1}
        hardware, _ = self._hardware_registry_or_error("the Runtime view")
        try:
            registry = self._session_coordinator.registry
            owned = registry.get(session_id)
            attachment = owned.realtime
            refresh = getattr(getattr(attachment, "turns", None), "refresh_model_status", None)
            if callable(refresh) and not attachment.status()["closed"]:
                await refresh()  # Exact admitted owner, bounded and independent of the execution lock.
                current, denial = self._runtime_scope_engine(session_id, workspace_root, runtime_key)
                if denial is not None or current is not engine or owned.realtime is not attachment:
                    return denial or {"ok": False, "code": "realtime_changed"}
            snapshot = build_runtime_snapshot(hardware, engine, session_id=session_id,
                run_id=str(run_id or ""), sources=sources or (), after=max(0, int(after)),
                realtime=self._realtime_status(session_id))
            bound_run = str(getattr(engine, "_current_turn_id", ""))
            denied_sources = set()
            for row in snapshot.get("sources", ()):
                consent = await _consent_for_observation(self.context, hardware, row["device_id"], row["channel_id"],
                                                        session_id=session_id, existing_only=True)
                if consent is not None:
                    denied_sources.add(row["source"])
                    row.update(value=None, reading={}, cached_points=[], age_s=None, acquired_hz=None,
                               consumed_hz=None, availability="consent_required", last_consumed=None,
                               counts={}, state="available", task_state="unknown", attribution="unknown",
                               device_capture={}, device_capture_age_s=None)
                if row.get("media_status") != "not_media":
                    try:
                        transport = hardware.get_open_transport(row["device_id"])
                        supported = bool(getattr(transport, "frame_observe_supported", False))
                    except Exception:  # noqa: BLE001 - absent optional cache is a panel status
                        supported = False
                    row["media"] = {"observe_supported": supported,
                                    "status": "consent_required" if consent else "cached" if supported else "unsupported"}
            # Retained references may be outside the twelve visible channels. Check
            # their declarations too, using existing grants only, never a new prompt.
            checked = {r["source"] for r in snapshot.get("sources", ())}
            denied_devices = {r["device_id"] for r in snapshot.get("sources", ())
                              if r["source"] in denied_sources}
            for reference in snapshot.get("references", ()):
                if reference.get("image_reference") or reference["source"] in checked:
                    continue  # exact task attachments already passed session-owned sharing
                checked.add(reference["source"])
                device, channel = reference["device_id"], reference["channel_id"]
                context = hardware.context(device) if hardware is not None else None
                channels = [channel] if channel else [c.channel_id for c in context.channels[:64]
                                                     if c.is_media] if context else []
                for channel_id in channels:
                    consent = await _consent_for_observation(self.context, hardware, device, channel_id,
                                                            session_id=session_id, existing_only=True) if hardware is not None else None
                    if consent is not None:
                        denied_sources.add(reference["source"])
                        if not reference["channel_id"]:
                            denied_devices.add(device)
                        break
            snapshot["references"] = [r for r in snapshot.get("references", ())
                if r.get("image_reference") or (r["source"] not in denied_sources
                    and (r.get("channel_id") or r.get("device_id") not in denied_devices))]
            snapshot["consumed_images"] = [r for r in snapshot.get("consumed_images", ())
                                         if r.get("image_reference")]
            if snapshot.get("statistics"):
                snapshot["statistics"]["source_phases"] = [r for r in snapshot["statistics"].get("source_phases", ())
                    if r["source"] not in denied_sources and r["source"] not in denied_devices]
            current, denial = self._runtime_scope_engine(session_id, workspace_root, runtime_key)
            if denial is not None or current is not engine or str(getattr(engine, "_current_turn_id", "")) != bound_run:
                return denial or {"ok": False, "code": "run_changed"}
            broker = getattr(hardware, "_preview_broker", None)
            if broker is not None:
                snapshot["node_observer"] = broker.observer_status()
            return fit_runtime_snapshot(snapshot)
        except Exception:  # noqa: BLE001 - observer failures cannot affect execution
            logger.debug("daemon: runtime snapshot unavailable", exc_info=True)
            return {"ok": False, "code": "runtime_unavailable", "schema_version": 1}

    def _runtime_scope_engine(self, session_id: str, workspace_root: str, runtime_key: str,
                              *, require_key: bool = False) -> tuple[Any, dict[str, Any] | None]:
        """Resolve an existing named session and its Board bearer, never an execution slot."""
        import secrets
        import time

        registry = self._session_coordinator.registry
        owned = registry.get(session_id) if registry is not None and session_id else None
        if owned is None:
            return None, {"ok": False, "code": "session_not_found", "schema_version": 1}
        if not workspace_root or Path(workspace_root).expanduser().resolve() != owned.workspace_root:
            return None, {"ok": False, "code": "scope_mismatch", "schema_version": 1}
        engine = self._active_engine(session_id)
        if engine is not owned.engine or str(getattr(engine, "_current_session_id", "")) != session_id:
            return None, {"ok": False, "code": "session_not_found", "schema_version": 1}
        if runtime_key or require_key:
            grant = getattr(engine, "_runtime_view_key", None)
            if (not runtime_key or not isinstance(grant, tuple) or len(grant) != 2
                    or time.monotonic() >= grant[1]
                    or not secrets.compare_digest(str(runtime_key), grant[0])):
                return None, {"ok": False, "code": "scope_denied", "schema_version": 1}
        return engine, None

    async def _cached_runtime_frame(self, registry: Any, device: str, channel: str, *,
                                    session_id: str, workspace_root: str, runtime_key: str,
                                    run_id: str, max_width: int, frame_id: str = "",
                                    image_reference: str = "") -> dict[str, Any]:
        """Authorize cached media using the task's existing scope and consent only."""
        import base64

        engine, denial = self._runtime_scope_engine(session_id, workspace_root, runtime_key, require_key=True)
        if denial is not None:
            return denial
        if run_id and str(getattr(engine, "_current_turn_id", "")) != run_id:
            return {"ok": False, "code": "run_changed"}
        bound_run = str(getattr(engine, "_current_turn_id", ""))
        try:
            if image_reference:
                from leapflow.hardware.observability.runtime import projection_for

                projection = projection_for(engine)
                if projection is not None:
                    projection.expire(time.time())
                retained = projection.images.get(image_reference) if projection is not None else None
                if retained is None:
                    return {"ok": False, "code": "frame_reference_unavailable",
                            "error": "The exact presented image is unavailable; no newer frame was substituted."}
                # These bytes already passed task-owned frame sharing at the attachment seam.
                # The bearer authorizes only that same session/run, not a hardware grant.
                projection.image_cleanup = registry.preview_broker.discard_observed_attachments
                frame = await registry.preview_broker.observed_attachment(image_reference, retained[1], retained[2], retained[3])
            else:
                consent = await _consent_for_observation(self.context, registry, device, channel,
                                                        session_id=session_id, existing_only=True)
                if consent is not None:
                    return consent
                frame = await registry.preview_broker.observed_frame(device, channel, max_width=max_width or 640)
            current, denial = self._runtime_scope_engine(session_id, workspace_root, runtime_key, require_key=True)
            if denial is not None or current is not engine or str(getattr(engine, "_current_turn_id", "")) != bound_run:
                return denial or {"ok": False, "code": "run_changed"}
            if frame_id and frame.frame_id != frame_id:
                return {"ok": False, "code": "frame_reference_unavailable",
                        "error": "The exact task-consumed frame is no longer cached; no newer image was substituted."}
            return {"ok": True, **frame.to_metadata(), "session_id": session_id,
                    "run_id": str(getattr(engine, "_current_turn_id", "")), "image_reference": image_reference,
                    "data_b64": base64.b64encode(frame.data).decode("ascii")}
        except Exception as exc:  # noqa: BLE001 - cached observation cannot fail execution
            return {"ok": False, "code": getattr(exc, "failure_code", "frame_cache_unavailable"),
                    "error": str(exc) or "No task-owned image cache is available."}

    async def hardware_rescan(self) -> dict[str, Any]:
        """Re-run discovery and converge on the new device set.

        Goes through ``reconcile()`` rather than ``load()`` so a device that did not
        change keeps the sampling loop it already has; reloading outright would orphan
        one asyncio task per streaming channel while leaving them running.

        Daemon-global and shared: a rescan changes the capability set for every
        connected client at its next turn, exactly as a plugin install does.
        """
        registry, refusal = self._hardware_registry_or_error("a rescan")
        if refusal is not None:
            return refusal
        try:
            report = await registry.reconcile()
        except Exception as exc:  # noqa: BLE001 - a failed scan must leave the fleet running
            logger.warning("daemon: hardware rescan failed: %s", exc, exc_info=True)
            return {
                "ok": False,
                "code": "rescan_failed",
                "error": f"Rediscovery failed and the previous device set is unchanged: {exc}",
            }
        return {"ok": True, **report.to_dict()}

    async def hardware_fleet_reconnect(self, node: str = "") -> dict[str, Any]:
        """Retry registering configured fleet nodes that are not registered yet.

        The supported recovery for a node that was unreachable when leapd started:
        unlike a daemon restart it interrupts no turn. Connects and reads
        declarations only, so it takes no turn-admission slot and no approval.
        """
        _, refusal = self._hardware_registry_or_error("a fleet reconnect")
        if refusal is not None:
            return refusal
        from leapflow.plugins import get_registry as _get_tool_registry

        plugin = _get_tool_registry().get_plugin("hardware_context")
        reconnect = getattr(plugin, "fleet_reconnect", None)
        if not callable(reconnect):
            return {"ok": False, "code": "fleet_unavailable", "error": "The hardware plugin is not loaded."}
        return await reconnect(str(node or "").strip() or None)

    async def hardware_frame(
        self,
        device: str = "",
        channel: str = "",
        max_width: int = 0,
        quality: int = 0,
        fps: float = 0.0,
        viewer_id: str = "",
        session_id: str = "",
        cache_only: bool = False,
        workspace_root: str = "",
        runtime_key: str = "",
        run_id: str = "",
        frame_id: str = "",
        image_reference: str = "",
    ) -> dict[str, Any]:
        """Return one frame from a previewable channel, base64-encoded.

        A thin wrapper over ``request_hardware_frame``, which is the single gated frame
        path and is shared with ``/board preview``.

        One caveat is structural and worth naming here, where callers look: this RPC has
        an approval route, so a privacy-gated channel without a grant *waits for a
        human*. The prompt arrives as a stream event on the caller's own socket; an
        unattended client must answer it (``approval.resolve``) or bound the call with a
        timeout, because heartbeats keep the request alive indefinitely. A caller that
        answers "allow for this session" should name the session it means in *session_id*
        -- otherwise the answer is honored once and the next request asks again.

        Base64 over JSON-RPC rather than a binary channel: the transport is line-based,
        and a preview frame at the default ceiling is tens of kilobytes -- the 33%
        encoding overhead is worth not introducing a second wire format for one caller.
        The dashboard re-encodes it as ``image/jpeg`` on its own HTTP hop.
        """
        registry, refusal = self._hardware_registry_or_error("a preview")
        if refusal is not None:
            return {**refusal, "device": device, "channel": channel}
        if cache_only:
            return await self._cached_runtime_frame(registry, device, channel, session_id=session_id,
                workspace_root=workspace_root, runtime_key=runtime_key, run_id=run_id,
                max_width=max_width, frame_id=frame_id, image_reference=image_reference)
        return await request_hardware_frame(
            self.context,
            registry,
            device,
            channel,
            max_width=max_width,
            quality=quality,
            fps=fps,
            viewer_id=viewer_id,
            session_id=session_id,
        )

    async def hardware_preview_stream(
        self,
        device: str = "",
        channel: str = "",
        max_width: int = 0,
        quality: int = 0,
        fps: float = 0.0,
        viewer_id: str = "",
        session_id: str = "",
        cache_only: bool = False,
        workspace_root: str = "",
        runtime_key: str = "",
        run_id: str = "",
    ) -> AsyncIterator[StreamChunk]:
        """Relay a daemon-owned latest-frame stream without reopening the device per frame."""
        registry, refusal = self._hardware_registry_or_error("a preview stream")
        if refusal is not None:
            yield _preview_stream_error({**refusal, "device": device, "channel": channel})
            return
        if cache_only:
            async with aclosing(self._runtime_preview_stream(registry, device, channel, session_id=session_id,
                    workspace_root=workspace_root, runtime_key=runtime_key, run_id=run_id,
                    max_width=max_width, fps=fps, viewer_id=viewer_id)) as stream:
                async for chunk in stream:
                    yield chunk
            return
        consent = await _consent_for_observation(
            self.context, registry, device, channel, session_id=session_id
        )
        if consent is not None:
            yield _preview_stream_error(consent)
            return

        import base64

        owner = viewer_id or uuid.uuid4().hex
        try:
            # The relay owns the nested generator: closing at a yield must release now,
            # not when async-generator finalization or the idle sweeper eventually runs.
            async with aclosing(registry.preview_broker.stream(
                device,
                channel,
                max_width=int(max_width or 0),
                quality=int(quality or 0),
                fps=float(fps or 0.0),
                viewer_id=owner,
            )) as stream:
                async for frame in stream:
                    yield StreamChunk(
                        request_id="",
                        content="",
                        event_type="frame",
                        metadata={
                            **frame.to_metadata(),
                            "data_b64": base64.b64encode(frame.data).decode("ascii"),
                            "viewer_id": owner,
                        },
                    )
        except Exception as exc:  # noqa: BLE001 - a broken preview must become a structured stream error
            logger.warning("daemon: preview stream failed: %s", exc, exc_info=True)
            yield _preview_stream_error({
                "ok": False,
                "code": getattr(exc, "failure_code", "preview_stream_failed"),
                "device": device,
                "channel": channel,
                "error": str(exc) or "The preview stream stopped unexpectedly.",
            })

    async def _runtime_preview_stream(self, registry: Any, device: str, channel: str, *,
                                      session_id: str, workspace_root: str, runtime_key: str, run_id: str,
                                      max_width: int, fps: float, viewer_id: str) -> AsyncIterator[StreamChunk]:
        """Scope is rechecked per delivered frame; disconnect releases no capture hold."""
        import base64

        engine, denial = self._runtime_scope_engine(session_id, workspace_root, runtime_key, require_key=True)
        if denial is not None:
            yield _preview_stream_error(denial)
            return
        bound_run = str(getattr(engine, "_current_turn_id", ""))
        if run_id and bound_run != run_id:
            yield _preview_stream_error({"ok": False, "code": "run_changed"})
            return
        consent = await _consent_for_observation(self.context, registry, device, channel,
                                                session_id=session_id, existing_only=True)
        if consent is not None:
            yield _preview_stream_error(consent)
            return
        def scope_check() -> None:
            from leapflow.hardware.transport import TransportError

            current, denied = self._runtime_scope_engine(session_id, workspace_root, runtime_key, require_key=True)
            if denied is not None or current is not engine or str(getattr(engine, "_current_turn_id", "")) != bound_run:
                raise TransportError("Runtime scope ended; only observer work was released",
                                     failure_code=denied["code"] if denied else "run_changed")

        try:
            async with aclosing(registry.preview_broker.observed_stream(device, channel,
                    viewer_id=viewer_id or uuid.uuid4().hex, max_width=max_width or 640, fps=fps or 5.0,
                    scope_check=scope_check)) as stream:
                async for frame in stream:
                    current, denial = self._runtime_scope_engine(session_id, workspace_root, runtime_key, require_key=True)
                    if denial is not None or current is not engine or str(getattr(engine, "_current_turn_id", "")) != bound_run:
                        yield _preview_stream_error(denial or {"ok": False, "code": "run_changed"})
                        return
                    consent = await _consent_for_observation(self.context, registry, device, channel,
                                                            session_id=session_id, existing_only=True)
                    if consent is not None:
                        yield _preview_stream_error(consent)
                        return
                    yield StreamChunk(request_id="", content="", event_type="frame", metadata={
                        **frame.to_metadata(), "session_id": session_id, "run_id": bound_run,
                        "viewer_id": viewer_id, "data_b64": base64.b64encode(frame.data).decode("ascii")})
        except Exception as exc:  # noqa: BLE001 - a cache failure affects only the panel
            yield _preview_stream_error({"ok": False, "code": getattr(exc, "failure_code", "frame_cache_unavailable"),
                                         "error": str(exc) or "Cached media unavailable"})

    async def hardware_preview_release(
        self, device: str = "", channel: str = "", viewer_id: str = ""
    ) -> dict[str, Any]:
        """Release a browser-owned preview immediately, without opening hardware."""
        registry, refusal = self._hardware_registry_or_error("releasing a preview")
        if refusal is not None:
            return {**refusal, "device": device, "channel": channel}
        return {
            "ok": True,
            "device": device,
            "channel": channel,
            **await registry.preview_broker.release(device, channel, viewer_id=viewer_id),
        }

    async def hardware_preview_status(self) -> dict[str, Any]:
        """Return in-memory preview lease metrics without image data."""
        registry, refusal = self._hardware_registry_or_error("preview status")
        if refusal is not None:
            return refusal
        return {"ok": True, "active": list(registry.preview_broker.active())}

    async def hardware_read(
        self, device: str = "", channel: str = "", viewer_id: str = "", session_id: str = ""
    ) -> dict[str, Any]:
        """Read one channel's current value, through the approval chain.

        What a live level meter polls. A thin wrapper over
        ``request_hardware_reading`` so the gated read has one implementation.

        Unlike the sampled value on the device page -- which comes from the ring and costs
        nothing -- this is a fresh transport read, so it is deliberately a separate,
        explicitly-requested call rather than something a board refresh performs.
        """
        registry, refusal = self._hardware_registry_or_error("a device read")
        if refusal is not None:
            return {**refusal, "device": device, "channel": channel}
        return await request_hardware_reading(
            self.context, registry, device, channel, viewer_id=viewer_id, session_id=session_id
        )

    async def hardware_write_request(
        self,
        device: str = "",
        channel: str = "",
        value: Any = None,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Preview or request a channel write, through the ordinary tool handler.

        Deliberately *not* a second write path. The handler this delegates to owns every
        feasibility check, the approval descriptor, the audit record and the side-effect
        verdict; a parallel implementation here would be a second gate free to disagree
        with the one that actually protects the device -- which is exactly how
        ``config_set`` shipped with a call nobody could make.

        ``dry_run=True`` (the default, and what the board's "preview change" button
        sends) runs every check and builds the descriptor without touching the device.
        ``dry_run=False`` submits the real thing, which means it goes through
        ``ApprovalOrchestrator`` per invocation: the browser cannot consent to it, so the
        prompt appears where the caller's session is authenticated. Defaulting to a dry
        run matters -- a malformed call previews rather than actuates.

        The effect class comes from the declaration, never from the caller: asking the
        board which tool to use would let it pick ``hw_configure`` for a channel declared
        ``actuate`` and route a motion command through the gentler classification.
        """
        registry, refusal = self._hardware_registry_or_error("a device write")
        if refusal is not None:
            return {**refusal, "device": device, "channel": channel}

        context = registry.context(device)
        target = context.channel(channel) if context is not None else None
        if target is None:
            return {
                "ok": False, "code": "unknown_channel", "device": device, "channel": channel,
                "error": f"No declared channel {device}.{channel}.",
            }
        if not target.is_writable:
            return {
                "ok": False, "code": "channel_not_writable", "device": device, "channel": channel,
                "error": (
                    f"Channel {device}.{channel} is not writable in the admitted "
                    "declaration. Check `leap hw list` for the admission rule that "
                    "demoted it -- an unverified declaration loses its writable channels."
                ),
            }

        tool_name = _WRITE_TOOL_BY_EFFECT.get(target.effect, "")
        if not tool_name:
            return {
                "ok": False, "code": "effect_not_commandable", "device": device, "channel": channel,
                "error": (
                    f"Channel {device}.{channel} declares effect {target.effect!r}, which "
                    "has no command tool."
                ),
            }

        from leapflow.plugins import get_registry as _get_tool_registry

        handler = _get_tool_registry().snapshot_handlers().get(tool_name)
        if handler is None:
            return {
                "ok": False, "code": "tool_unavailable", "device": device, "channel": channel,
                "error": (
                    f"The {tool_name} handler is not registered, so this change was "
                    "refused. Hardware may be disabled for this profile."
                ),
            }
        try:
            result = await handler(
                device_id=device,
                channel_id=channel,
                value=value,
                dry_run=bool(dry_run),
            )
        except Exception as exc:  # noqa: BLE001 - a failed write must not fail the daemon
            logger.warning("daemon: hardware write request failed: %s", exc, exc_info=True)
            return {
                "ok": False, "code": "write_failed", "device": device, "channel": channel,
                "error": str(exc),
            }
        return dict(result or {})

    # ── Delegate: signal metrics ──────────────────────────────────────

    async def monitor_signal_metrics(self) -> dict[str, Any]:
        """Collect real-time signal flow metrics from runtime components."""
        from leapflow.monitor.signal_metrics import SignalMetricsCollector

        ctx = self._ctx
        collector = SignalMetricsCollector()
        snapshot = collector.collect(
            event_bus=getattr(ctx, "event_bus", None) if ctx else None,
            monitor_manager=self._monitor_coordinator._monitors,
            signal_noise_gate=self._monitor_coordinator.signal_noise_stats,
        )
        stream = self._monitor_coordinator.get_signal_stream()
        return {"ok": True, "metrics": snapshot.to_dict(), "signal_stream": stream}

    # ── Delegate: subagent state ─────────────────────────────────────

    async def subagent_state(self) -> dict[str, Any]:
        """Return the SubagentManager's active state snapshot for the dashboard."""
        ctx = self._ctx
        if ctx is None:
            return {}
        manager = getattr(ctx, "_subagent_manager", None)
        if manager is None or not hasattr(manager, "get_active_state"):
            return {}
        try:
            return manager.get_active_state()
        except Exception:  # noqa: BLE001 - dashboard read must not fail the daemon
            logger.debug("daemon: subagent state read failed", exc_info=True)
            return {}

    # ── Delegate: memory / signal ────────────────────────────────────

    async def signal_record(self, signal_data: dict[str, Any]) -> dict[str, Any]:
        ctx = self.context
        event_type = str(signal_data.get("type") or "daemon.signal")
        payload = dict(signal_data.get("payload") or {})
        await ctx.event_bus.handle_event(event_type, payload)
        return {"ok": True}

    async def memory_search(self, query: str, *, limit: int = 10, workspace_root: str = "") -> list[dict[str, Any]]:
        ctx = self.context
        # Derive session_scope from active engine if available
        engine = getattr(ctx, "engine", None)
        session_scope = str(getattr(engine, "_current_session_id", "") or "")
        memory_query = MemoryQuery(
            keywords=query.split()[:8],
            limit=limit,
            workspace_root=workspace_root,
            session_scope=session_scope,
        )
        results = await ctx.memory.search(memory_query)
        return [memory_entry_to_dict(item) for item in results]

    async def memory_insert(self, content: str, kind: str = "fact", *, workspace_root: str = "", **kwargs: Any) -> str:
        ctx = self.context
        metadata = dict(kwargs.get("metadata") or {})
        if workspace_root and "workspace_root" not in metadata:
            try:
                metadata["workspace_root"] = str(Path(workspace_root).expanduser().resolve())
            except (OSError, RuntimeError, ValueError):
                metadata["workspace_root"] = workspace_root
        entry_id = ctx.lt.ingest(kind, content, metadata=metadata)
        return str(entry_id)

    # ── Delegate: tools / commands ───────────────────────────────────

    async def tools_list(self) -> dict[str, Any]:
        from leapflow.cli.commands.slash_handlers import build_tool_payload
        return build_tool_payload(self.context)

    async def usage_summary(self) -> dict[str, Any]:
        from leapflow.cli.commands.slash_handlers import build_usage_payload
        return build_usage_payload(self.context)

    async def app_command(self, args: str = "") -> dict[str, Any]:
        from leapflow.cli.commands.slash_handlers import build_app_payload
        return await build_app_payload(self.context, args)

    async def command_execute(
        self, name: str, args: str = "", session_id: str = "", workspace_root: str = "",
    ) -> dict[str, Any]:
        from leapflow.cli.commands.slash_handlers import build_status_payload, command_execute
        if f"{name} {args}".strip() == "board runtime":
            return await self._open_runtime_board(session_id, workspace_root)
        if name == "status":
            engine = self._active_engine(session_id) if session_id else None
            if engine is not None and str(getattr(engine, "_current_session_id", "") or "") != session_id:
                engine = None
            registry = self._session_registry
            owned = registry.get(session_id) if registry is not None and session_id else None
            root = str(owned.workspace_root) if owned is not None else ""
            session = getattr(engine, "_session", None) if engine is not None else None
            if str(getattr(session, "session_id", "") or "") != session_id:
                session = None
            payload = build_status_payload(self.context, engine=engine, session=session, workspace_root=root)
            metadata = engine_context_metadata(engine, self.context.settings)
            return {**payload, **metadata, "context_length": metadata["llm_context_length"]}
        if name == "config" or name == "skill" or name.startswith("skill "):
            # Relative fixtures and private suggestions belong to the named
            # caller, never the daemon template or the most recently active client.
            registry = self._session_registry
            session = registry.get(session_id) if registry is not None and session_id else None
            if session_id and workspace_root:
                base = self.context.engine
                owned_root = (str(session.workspace_root) if session is not None
                              else persisted_session_workspace(base, session_id))
                if not owned_root or Path(owned_root).resolve() != Path(workspace_root).resolve():
                    return {"ok": False, "error": "Resume this session from its original workspace; "
                            "no skill state was read or changed."}
                if session is None:
                    resumed = await self.session_resume(session_id)
                    if not resumed.get("found"):
                        return {"ok": False, "error": "The named session could not be resumed."}
                    session = self._session_registry.get(session_id)
            root = str(session.workspace_root) if session is not None else ""
            return await command_execute(self.context, name, args, session_id=session_id, workspace_root=root)
        return await command_execute(self.context, name, args, session_id=session_id)

    async def _open_runtime_board(self, session_id: str, workspace_root: str) -> dict[str, Any]:
        """Bind the owning client's session and mint its Board observation scope.

        Fresh clients have no engine until their first task. This trusted command
        may initialize their idle session or restore persisted history after unload;
        snapshot/media requests remain read-only. Live turns never acquire an
        execution slot or session lock. Reopening preserves existing tabs' bearer.
        """
        import secrets
        import time

        from leapflow.daemon.session_registry import WorkspaceMismatchError

        session_id = str(session_id or "").strip()
        if not session_id or not workspace_root:
            return {"ok": False, "code": "scope_required",
                    "error": "The TUI must supply its own session and workspace to open Runtime."}
        requested = Path(workspace_root).expanduser().resolve()
        ctx = self.context
        base = getattr(ctx, "engine", None)
        if base is None:
            return {"ok": False, "code": "runtime_unavailable",
                    "error": "leapd is still initializing; retry /board runtime once it is ready."}
        registry = self._session_coordinator.registry
        owned = registry.get(session_id) if registry is not None else None
        persisted_root = persisted_session_workspace(base, session_id) if owned is None else ""
        expected = owned.workspace_root if owned is not None else (
            Path(persisted_root).expanduser().resolve() if persisted_root else requested)
        if requested != expected:
            return {"ok": False, "code": "workspace_mismatch",
                    "error": str(WorkspaceMismatchError(session_id, expected, requested))}
        try:
            if owned is None:
                if persisted_root:
                    restored = await self.session_resume(session_id)
                    if not restored.get("found"):
                        return {"ok": False, "code": "session_unavailable",
                                "error": "The named session's history could not be restored. "
                                         "Check leapd's log and retry /board runtime."}
                    owned = self._session_coordinator.registry.get(session_id)
                else:
                    owned = await self._ensure_session_registry(base).acquire(session_id, requested)
            else:
                owned.touch()
        except WorkspaceMismatchError as exc:
            return {"ok": False, "code": "workspace_mismatch", "error": str(exc)}
        except RuntimeError as exc:
            logger.warning("daemon: Runtime session initialization failed", exc_info=True)
            return {"ok": False, "code": "session_unavailable", "error": str(exc)}
        if owned is None:
            return {"ok": False, "code": "session_unavailable",
                    "error": "The named session could not be restored; retry /board runtime."}
        engine = self._active_engine(session_id)
        if engine is not owned.engine or str(getattr(engine, "_current_session_id", "")) != session_id:
            return {"ok": False, "error": "The named task session is no longer active."}
        grant = getattr(engine, "_runtime_view_key", None)
        key = grant[0] if isinstance(grant, tuple) and time.monotonic() < grant[1] else secrets.token_urlsafe(32)
        engine._runtime_view_key = (key, time.monotonic() + 3600.0)
        return {"ok": True, "view": "dashboard", "mode": "open", "template": "runtime",
                "session_id": session_id, "workspace_root": str(owned.workspace_root), "runtime_key": key}

    # ── Delegate: gateway (stubs) ────────────────────────────────────

    async def gateway_connect(self, platform: str, credentials: dict[str, str], options: dict[str, Any] | None = None) -> dict[str, Any]:
        raise NotImplementedError("gateway.connect is not available in this daemon phase")

    async def gateway_disconnect(self, platform: str) -> dict[str, Any]:
        raise NotImplementedError("gateway.disconnect is not available in this daemon phase")

    async def gateway_status(self) -> list[dict[str, Any]]:
        raise NotImplementedError("gateway.status is not available in this daemon phase")

    async def gateway_send(self, platform: str, chat_id: str, text: str, thread_id: str = "") -> dict[str, Any]:
        raise NotImplementedError("gateway.send is not available in this daemon phase")

    # ── Delegate: skill / scheduler (stubs) ──────────────────────────

    async def skill_execute(self, skill_name: str, params: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError("skill.execute is not available in this daemon phase")

    async def scheduler_arm(self, task_config: dict[str, Any]) -> str:
        raise NotImplementedError("scheduler.arm is not available in this daemon phase")

    # ── Notifications ────────────────────────────────────────────────

    async def subscribe_notifications(self) -> AsyncIterator[StreamChunk]:
        """Long-lived streaming RPC: yield notifications until client disconnects."""
        subscriber_id = str(uuid.uuid4())
        queue = self.notification_bus.subscribe(subscriber_id)
        try:
            while True:
                notification = await queue.get()
                if notification is None:
                    break
                yield StreamChunk(
                    request_id="", content="", event_type="status",
                    metadata=notification.to_dict(),
                )
        finally:
            self.notification_bus.unsubscribe(subscriber_id, queue)

    def _realtime_status(self, session_id: str) -> dict[str, Any] | None:
        registry = self._session_coordinator.registry
        session = registry.get(session_id) if registry is not None and session_id else None
        return session.realtime.status() if session is not None and session.realtime is not None else None

    # ── Status ───────────────────────────────────────────────────────

    async def status(self, session_id: str = "") -> dict[str, Any]:
        ctx = self._ctx
        settings = getattr(ctx, "settings", self._settings) if ctx is not None else self._settings
        # Report on the caller's session engine, not the base template (which has
        # no conversation, so context usage would read zero) and not on whichever
        # session happened to run last (which on a multi-workspace daemon belongs
        # to another client, and whose id that client would then adopt).
        engine = self._active_engine(session_id) if session_id else None
        db_holder = getattr(ctx, "_db_holder", None) if ctx is not None else None
        layout = settings.layout
        profile_layout = settings.profile_layout
        workspace_root = Path(str(getattr(settings, "workspace_root", os.getcwd())))
        context_metadata = engine_context_metadata(engine, settings)
        self._approval_coordinator.prune_orphaned()
        clients = await asyncio.to_thread(self._safe_client_lease_summaries)
        host = await asyncio.to_thread(host_backend_status, ctx)
        # Non-blocking: returns the last cached verdict (None on the very
        # first call) and refreshes it in the background, never awaiting the
        # git subprocess on this hot path. `is_stale` is looked up here (not
        # bound at __init__ time) so tests can still
        # `monkeypatch.setattr(service_module, "is_stale", ...)`.
        build_stale = self._build_staleness.current(is_stale)
        return {
            "pid": os.getpid(),
            "profile": getattr(settings, "profile", "default"),
            "profile_dir": str(settings.profile_dir),
            "profile_manifest_path": str(profile_layout.manifest_path),
            "profile_config_dir": str(profile_layout.config_dir),
            "user_config_path": str(layout.user_config_path),
            "mcp_servers_path": str(layout.mcp_servers_path),
            "workspace_config_path": str(layout.workspace_config_path(workspace_root)),
            "config_sources": list(getattr(settings, "config_sources", ())),
            "config_warnings": list(getattr(settings, "config_warnings", ())),
            "watched_config_paths": [str(p) for p in getattr(settings, "watched_config_paths", ())],
            "runtime_dir": str(getattr(settings, "runtime_dir", "")),
            "tui_history_path": str(profile_layout.tui_history_path),
            "cache_index_path": str(profile_layout.cache.index_path),
            "secrets_scope": str(getattr(getattr(settings, "profile_manifest", None), "secrets_scope", "profile")),
            "db_path": str(getattr(db_holder, "db_path", settings.duckdb_path)),
            "volatile": bool(getattr(ctx, "storage_volatile", False)) if ctx is not None else False,
            "uptime_s": max(0.0, time.time() - self._started_at),
            "active_clients": max(0, self._client_count()),
            "active_connections": max(0, self._client_count()),
            "connected_clients": len(clients),
            "clients": clients,
            "model": getattr(settings, "llm_model", ""),
            "llm_context_length": context_metadata.get("llm_context_length", getattr(settings, "llm_context_length", 0)),
            "context_used": context_metadata.get("context_used", 0),
            "context_posture": context_metadata.get("context_posture", "baseline"),
            "context_signal": context_metadata.get("context_signal", ""),
            "context_guidance": context_metadata.get("context_guidance", ""),
            "compression_reason": context_metadata.get("compression_reason", ""),
            "compression_savings_ratio": context_metadata.get("compression_savings_ratio", 0.0),
            "context_budget_snapshot": context_metadata.get("context_budget_snapshot", {}),
            "session_id": str(getattr(engine, "_current_session_id", "") or "") if engine is not None else "",
            "runtime_source": runtime_source(),
            "runtime_installation_error": await asyncio.to_thread(runtime_installation_error),
            "runtime_executable": sys.executable,
            "runtime_version": runtime_version(),
            "pending_approvals": self._approval_coordinator.pending_count(),
            "turn_admission": self._turn_admission_status(),
            "deferred_init": self._deferred_init_status(ctx),
            "watch_summary": await self._monitor_coordinator.get_summary(),
            "notification_delivery": self.notification_bus.stats,
            "realtime": self._realtime_status(session_id),
            "host_backend": host,
            "environment_sources": {
                "active": list(self._environment_source_manager.source_ids)
                if self._environment_source_manager is not None
                else [],
                "dropped": self._environment_source_manager.dropped_count
                if self._environment_source_manager is not None
                else 0,
            },
            "evolution_performance": self._evolution_performance_status(ctx),
            # Session turn count + cache hit rate for the self-awareness runtime
            # facet (empty when no session engine is resolved for this caller).
            **engine_runtime_extras(engine),
            # Whether *this* daemon process still matches the source tree on
            # disk (None when outside a git checkout, e.g. a packaged install).
            "build": {**self._build_info.to_dict(), "stale": build_stale},
        }

    # ── Internal helpers ─────────────────────────────────────────────

    def _workspace_root(self) -> Path:
        ctx = self._ctx
        settings = getattr(ctx, "settings", self._settings) if ctx is not None else self._settings
        return Path(str(getattr(settings, "workspace_root", os.getcwd()))).expanduser().resolve()

    @staticmethod
    def _evolution_performance_status(ctx: Any) -> dict[str, Any]:
        """Expose bounded p50/p95/p99 snapshots without adding hot-path I/O."""
        from dataclasses import asdict, is_dataclass

        from leapflow.plugins import get_registry

        result: dict[str, Any] = {}
        components = {
            "action_recorder": getattr(ctx, "_action_recorder", None),
            "outbox": getattr(ctx, "_evolution_outbox", None),
            "projection": getattr(ctx, "_evolution_projection_runner", None),
            "teacher": getattr(ctx, "_teacher_worker", None),
        }
        for name, component in components.items():
            metrics = getattr(component, "metrics", None)
            if metrics is not None:
                result[name] = asdict(metrics) if is_dataclass(metrics) else metrics
        result["registry_snapshot"] = get_registry().snapshot_latency.to_dict()
        return result

    def _turn_admission_status(self, *, queued_delta: int = 0) -> dict[str, Any]:
        snapshot = dict(self._turn_admission.snapshot())
        if queued_delta:
            snapshot["waiting"] = max(0, int(snapshot.get("waiting", 0) or 0) + queued_delta)
        snapshot["active_request_ids"] = sorted(self._active_engines)
        return snapshot

    def _deferred_init_status(self, ctx: Any | None) -> dict[str, Any]:
        """Return a non-blocking diagnostic snapshot of deferred init state."""
        if ctx is None:
            return {"initialized": False, "running": False, "attempts": 0, "max_attempts": 0}
        runner = getattr(ctx, "_deferred_task", None)
        service_task = self._deferred_init_task
        attempts = int(getattr(ctx, "_deferred_attempts", 0) or 0)
        max_attempts = int(getattr(ctx, "_DEFERRED_MAX_ATTEMPTS", 0) or 0)
        running = bool(
            (runner is not None and not runner.done())
            or (service_task is not None and not service_task.done())
        )
        snapshot: dict[str, Any] = {
            "initialized": bool(getattr(ctx, "_deferred_initialized", False)),
            "running": running,
            "attempts": attempts,
            "max_attempts": max_attempts,
            "done": bool(runner.done()) if runner is not None else False,
            "cancelled": bool(runner.cancelled()) if runner is not None else False,
        }
        if runner is not None and runner.done() and not runner.cancelled():
            exc = runner.exception()
            if exc is not None:
                snapshot["error"] = str(exc)
        if max_attempts and attempts >= max_attempts and not snapshot["initialized"]:
            snapshot["degraded"] = True
        return snapshot

    def _safe_client_lease_summaries(self) -> list[dict[str, Any]]:
        try:
            return self._client_lease_summaries()
        except Exception:
            logger.debug("daemon: client lease status unavailable", exc_info=True)
            return []

    def _client_lease_summaries(self) -> list[dict[str, Any]]:
        """Per-client lease view for status observability."""
        return [
            {
                "client_id": snap.client_id, "pid": snap.pid,
                "kind": snap.kind, "state": snap.state,
                "session_id": snap.session_id, "workspace_root": snap.cwd,
            }
            for snap in self._client_leases()
        ]

    def _prune_engine_request_ledger(self) -> None:
        """Bound completed/failed engine request replay records by TTL and size."""
        now = time.time()
        for rid, record in list(self._engine_request_ledger.items()):
            if str(record.get("status") or "") == "running":
                continue
            completed_at = float(record.get("completed_at") or record.get("created_at") or 0.0)
            if now - completed_at > self._request_ledger_ttl_s:
                self._engine_request_ledger.pop(rid, None)
        overflow = len(self._engine_request_ledger) - self._request_ledger_max_entries
        if overflow <= 0:
            return
        evictable = sorted(
            (
                (float(r.get("completed_at") or r.get("created_at") or 0.0), rid)
                for rid, r in self._engine_request_ledger.items()
                if str(r.get("status") or "") != "running"
            ),
            key=lambda item: item[0],
        )
        for _ts, rid in evictable[:overflow]:
            self._engine_request_ledger.pop(rid, None)
