# Copyright (c) Alibaba, Inc. and its affiliates.
"""Thin client for connecting LeapFlow CLI processes to leapd."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from leapflow.daemon._transport import RPC_STREAM_LIMIT, get_transport
from leapflow.daemon.lifecycle import (
    DaemonInfo,
    DaemonLock,
    cleanup_stale,
    spawn_daemon,
    stop_daemon,
    wait_ready,
)
from leapflow.daemon.protocol import ErrorCode, RpcError, RpcRequest
from leapflow.engine import StreamEvent
from leapflow.engine.recovery.failure_envelope import (
    FailureContext,
    FailureEnvelope,
    FailureSource,
    Recoverability,
    SideEffectState,
)

logger = logging.getLogger(__name__)

StatusCallback = Callable[[str], None]


class DaemonUnavailableError(RuntimeError):
    """Raised when a usable leapd daemon cannot be reached."""


class DaemonUnreachable(DaemonUnavailableError):
    """The request could not be handed to leapd at all, so it provably never ran.

    Raised only when connecting or writing the request failed. A failure *after*
    the request was written (EOF, reset, read timeout) is not this class: leapd
    may have received the request and started acting on it.
    """


class DaemonReadTimeout(DaemonUnavailableError):
    """No frame arrived within one read window; the daemon may only be slow."""


def _default_stream_patience_s() -> float:
    """How long a chat stream keeps waiting through silent read windows."""
    try:
        return max(0.0, float(os.getenv("LEAPFLOW_DAEMON_STREAM_PATIENCE_S", "300")))
    except ValueError:
        return 300.0


class DaemonRpcError(RuntimeError):
    """A reachable daemon rejected or failed an RPC; reconnecting cannot fix it.

    Keep the wire code/data and a non-replayable failure envelope. A backend
    response does not prove that no side effects occurred, even before output.
    """

    def __init__(self, error: object, *, method: str = "", request_id: str = "") -> None:
        payload = error if isinstance(error, dict) else {}
        code = payload.get("code")
        self.error = RpcError(
            code=code if isinstance(code, int) else ErrorCode.INTERNAL_ERROR,
            message=str(payload.get("message") or "Daemon request failed"),
            data=payload.get("data") if payload else error,
        )
        self.code = self.error.code
        self.data = self.error.data
        message = _format_rpc_error(error)
        self.failure = FailureEnvelope.create(
            source=FailureSource.SYSTEM,
            category="internal_defect" if self.code == ErrorCode.INTERNAL_ERROR else "daemon_rpc",
            failure_class="daemon_rpc_error",
            failure_code=str(self.code),
            message=message,
            recoverability=Recoverability.NON_RECOVERABLE,
            side_effect_state=SideEffectState.UNKNOWN,
            context=FailureContext(tool_name=method, execution_id=request_id),
        )
        raw = self.data.get("failure") if isinstance(self.data, dict) else None
        if (isinstance(raw, dict) and all(isinstance(raw.get(key), str)
                for key in ("source", "code", "category", "side_effect_state"))
                and type(raw.get("recoverable")) is bool):
            from leapflow.llm.services.protocol import ServiceFailure

            self.failure = FailureEnvelope.from_service_failure(
                ServiceFailure(**{key: raw[key] for key in (
                    "source", "code", "category", "recoverable", "side_effect_state")}),
                message=message, context=FailureContext(tool_name=method, execution_id=request_id),
            )
        super().__init__(message)


class DaemonShutdownError(DaemonUnavailableError):
    """leapd announced a deliberate shutdown before closing this connection.

    Carries who stopped it and why, so a client can say "leapd was stopped by
    `leap daemon restart` (pid X)" instead of an unexplained dropped connection.
    """

    def __init__(
        self,
        reason: str,
        *,
        requested_by_pid: int | None = None,
        requested_by_command: str = "",
        active_turns: int = 0,
    ) -> None:
        self.reason = reason or "unknown"
        self.requested_by_pid = requested_by_pid
        self.requested_by_command = requested_by_command
        self.active_turns = active_turns
        super().__init__(self.describe())

    def describe(self) -> str:
        """Return a one-line account of the shutdown."""
        if not self.requested_by_command:
            return f"leapd shut down ({self.reason})"
        pid = f" (pid {self.requested_by_pid})" if self.requested_by_pid else ""
        return f"leapd was stopped by `{self.requested_by_command}`{pid}"

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any]) -> "DaemonShutdownError":
        pid = metadata.get("requested_by_pid")
        try:
            pid = int(pid) if pid is not None else None
        except (TypeError, ValueError):
            pid = None
        return cls(
            str(metadata.get("reason") or ""),
            requested_by_pid=pid,
            requested_by_command=str(metadata.get("requested_by_command") or ""),
            active_turns=int(metadata.get("active_turns") or 0),
        )


def _raise_if_shutdown(payload: dict[str, Any]) -> None:
    """Raise :class:`DaemonShutdownError` for a ``daemon_shutdown`` notification."""
    if payload.get("method") != "stream.chunk":
        return
    params = payload.get("params") or {}
    if params.get("event_type") != "daemon_shutdown":
        return
    metadata = params.get("metadata")
    raise DaemonShutdownError.from_metadata(metadata if isinstance(metadata, dict) else {})


class DaemonClient:
    """Small JSON-RPC client that opens one Unix socket per request."""

    def __init__(self, sock_path: Path, *, timeout_s: float = 30.0, stream_patience_s: float | None = None) -> None:
        self._sock_path = sock_path
        self._timeout_s = timeout_s
        self._stream_patience_s = (
            _default_stream_patience_s() if stream_patience_s is None else max(0.0, stream_patience_s)
        )

    @property
    def sock_path(self) -> Path:
        """Return the Unix socket path used by this client."""
        return self._sock_path

    async def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        on_stream_event: Callable[[StreamEvent], Any] | None = None,
    ) -> Any:
        """Send one non-streaming JSON-RPC request and return its result.

        Handles server-sent heartbeat notifications transparently: each
        heartbeat resets the read timeout, keeping the connection alive for
        long-running handlers without raising ``DaemonUnavailableError``.
        """
        request = RpcRequest(method=method, params=params or {})
        reader, writer = await self._open()
        try:
            await _send(writer, request.to_json())
            while True:
                payload = await self._read_payload(reader)
                _raise_if_shutdown(payload)
                # Skip heartbeat notifications sent by the server for
                # long-running handlers — they carry no result.
                if payload.get("method") == "stream.chunk":
                    p = payload.get("params") or {}
                    if isinstance(p.get("metadata"), dict) and p["metadata"].get("heartbeat"):
                        continue
                    if p.get("id") == request.id and on_stream_event is not None:
                        event = _event_from_params(dict(p))
                        result = on_stream_event(event)
                        if hasattr(result, "__await__"):
                            await result
                        continue
                if payload.get("id") != request.id:
                    continue
                if "error" in payload:
                    raise DaemonRpcError(payload["error"], method=request.method, request_id=request.id)
                return payload.get("result")
        finally:
            await _close_writer(writer)

    async def engine_chat(
        self,
        message: str,
        *,
        enable_thinking: bool = False,
        session_id: str = "",
        workspace_root: str = "",
        request_id: str = "",
        observe_outcomes: bool = False,
    ) -> AsyncIterator[StreamEvent]:
        """Stream chat events from the daemon-owned AgentEngine.

        ``session_id`` routes the turn to that session's engine, so distinct
        sessions (e.g. two TUI clients) run concurrently and isolated when the
        daemon admits concurrency (daemon.max_concurrent_turns > 1). Empty means
        the daemon's current session (single-session behavior unchanged).
        ``workspace_root`` is the client process' active workspace/cwd. It is
        routed to the daemon so each TUI session gets its own project context
        instead of inheriting the shared daemon process cwd.
        ``request_id`` names the turn so the caller can later cancel exactly it
        (``engine_cancel(request_id)``) without touching other clients' turns.

        A silent read window does not close the socket: the stream keeps reading
        for up to ``stream_patience_s`` and tells the caller it is waiting, so a
        stalled daemon loop costs a delay rather than the turn and its side
        effects. If the connection is lost anyway, the daemon keeps the turn
        running for a grace period; :meth:`engine_attach` resumes it.
        """
        params: dict[str, Any] = {"message": message, "enable_thinking": enable_thinking}
        if observe_outcomes:
            params["observe_outcomes"] = True
        if session_id:
            params["session_id"] = session_id
        if workspace_root:
            params["workspace_root"] = workspace_root
        request = RpcRequest(
            method="engine.chat",
            params=params,
            **({"id": request_id} if request_id else {}),
        )
        async for event in self._stream_turn(request):
            yield event

    async def engine_attach(self, request_id: str, *, after: int = 0) -> AsyncIterator[StreamEvent]:
        """Resume receiving a turn that kept running on the daemon after a disconnect.

        ``after`` is how many events of this turn the caller already consumed; the
        daemon replays the rest and then streams on. A turn that already ended is
        replayed from its ledger, and one this daemon never saw is refused rather
        than re-run, so a caller cannot repeat a side effect by re-attaching.
        """
        request = RpcRequest(method="engine.attach", params={"request_id": request_id, "after": after})
        async for event in self._stream_turn(request):
            yield event

    async def _stream_turn(self, request: RpcRequest) -> AsyncIterator[StreamEvent]:
        """Read one turn stream (``engine.chat`` or ``engine.attach``) to its end."""
        reader, writer = await self._open()
        patience_deadline: float | None = None
        last_notice: float | None = None
        try:
            await _send(writer, request.to_json())
            while True:
                try:
                    payload = await self._read_payload(reader)
                except DaemonReadTimeout:
                    now = time.monotonic()
                    if patience_deadline is None:
                        patience_deadline = now + self._stream_patience_s
                    if now >= patience_deadline:
                        raise
                    if last_notice is None or now - last_notice >= 60.0:
                        last_notice = now
                        waited = int(self._timeout_s + now - (patience_deadline - self._stream_patience_s))
                        yield StreamEvent(
                            type="status",
                            content=(
                                f"leapd has been silent for {waited}s; the turn keeps running "
                                "on the daemon, waiting for it to answer"
                            ),
                            metadata={"stalled": True, "waited_s": waited},
                        )
                    continue
                _raise_if_shutdown(payload)
                method = payload.get("method")
                params = dict(payload.get("params") or {})
                if method == "stream.chunk" and params.get("id") == request.id:
                    if params.get("done"):
                        continue
                    yield _event_from_params(params)
                    continue
                if payload.get("id") == request.id:
                    if "error" in payload:
                        raise DaemonRpcError(payload["error"], method=request.method, request_id=request.id)
                    break
        finally:
            await _close_writer(writer)

    async def subscribe_notifications(self) -> AsyncIterator[dict[str, Any]]:
        """Long-lived subscription stream for daemon push notifications.

        Yields notification dicts with keys: event_type, payload, timestamp.
        Runs until the server closes the stream or connection is lost.
        """
        request = RpcRequest(method="events.subscribe", params={})
        reader, writer = await self._open()
        try:
            await _send(writer, request.to_json())
            while True:
                payload = await self._read_payload(reader)
                _raise_if_shutdown(payload)
                method = payload.get("method")
                params = dict(payload.get("params") or {})
                if method == "stream.chunk" and params.get("id") == request.id:
                    if params.get("done"):
                        break
                    metadata = params.get("metadata") or {}
                    if metadata.get("event_type"):
                        yield metadata
                    continue
                if payload.get("id") == request.id:
                    if "error" in payload:
                        raise DaemonRpcError(payload["error"], method=request.method, request_id=request.id)
                    break
        finally:
            await _close_writer(writer)

    async def engine_cancel(self, request_id: str = "") -> bool:
        """Request cancellation of the daemon-owned active engine turn.

        With ``request_id`` the daemon targets that specific turn; without one it
        cancels the active turn(s) (at N=1 the single running turn).
        """
        result = await self.request("engine.cancel", {"request_id": request_id} if request_id else None)
        return bool(result)

    async def realtime_attach(self, *, session_id: str, workspace_root: str, source: str,
                              channel: str, format: dict[str, Any],
                              sources: list[dict[str, Any]] | None = None) -> AsyncIterator[StreamEvent]:
        """Attach daemon-local capture; present yielded approvals with approval_resolve.

        No raw media or remote microphone is sent on this socket. Closing this
        generator ends the attachment; reopening never automatically replays motion.
        """
        request = RpcRequest(method="realtime.attach", params={"session_id": session_id,
            "workspace_root": workspace_root, "source": source, "channel": channel,
            "format": format, "sources": sources if sources is not None else []})
        reader, writer = await self._open()
        try:
            await _send(writer, request.to_json())
            while True:
                payload = await self._read_payload(reader)
                _raise_if_shutdown(payload)
                params = dict(payload.get("params") or {})
                if payload.get("method") == "stream.chunk" and params.get("id") == request.id:
                    if (params.get("metadata") or {}).get("heartbeat") or params.get("done"):
                        continue
                    event = _event_from_params(params)
                    if (event.metadata or {}).get("session_id") not in (None, "", session_id):
                        raise DaemonRpcError({"code": ErrorCode.INTERNAL_ERROR,
                            "message": "Realtime response belongs to another session"},
                            method=request.method, request_id=request.id)
                    yield event
                elif payload.get("id") == request.id:
                    if "error" in payload:
                        raise DaemonRpcError(payload["error"], method=request.method, request_id=request.id)
                    return
        finally:
            await _close_writer(writer)

    async def realtime_control(self, session_id: str = "", workspace_root: str = "",
                               action: str = "status") -> dict[str, Any]:
        """Control a named attachment; no media bytes or acquisition travel on RPC."""
        result = await self.request("realtime.control", {
            "session_id": session_id, "workspace_root": workspace_root, "action": action})
        return dict(result or {})

    async def session_resume(self, session_id: str) -> dict[str, Any]:
        """Ask the daemon to load an existing conversation session."""
        result = await self.request("session.resume", {"session_id": session_id})
        return dict(result or {})

    async def status(self, session_id: str = "") -> dict[str, Any]:
        """Return daemon status, scoped to ``session_id`` when the caller has one.

        Passing the caller's own session is what makes the reply describe *this*
        client: without it the daemon has no way to know which of several live
        sessions to report, and any session identity it returned would belong to
        somebody else.

        ``daemon.status`` is read-only and idempotent, so it tolerates the short
        startup/restart window where a socket is not yet accepting, or accepts
        and closes before the control-plane request is handled.
        """
        params = {"session_id": session_id} if session_id else {}
        last_error: DaemonUnavailableError | None = None
        retry_budget_s = 30.0 if self._timeout_s > 60.0 else 5.0
        deadline = asyncio.get_running_loop().time() + min(max(self._timeout_s, 1.0), retry_budget_s)
        attempt = 0
        while True:
            try:
                result = await self.request("daemon.status", params)
                return dict(result or {})
            except DaemonUnavailableError as exc:
                last_error = exc
                message = str(exc)
                transient_startup = (
                    "closed the connection unexpectedly" in message
                    or "Cannot connect to leapd" in message
                )
                if not transient_startup or asyncio.get_running_loop().time() >= deadline:
                    raise
                attempt += 1
                await asyncio.sleep(min(0.5, 0.05 * attempt))
        assert last_error is not None
        raise last_error

    async def host_status(self) -> dict[str, Any]:
        """Return daemon-owned host backend status."""
        result = await self.request("host.status")
        return dict(result or {})

    async def host_start(self) -> dict[str, Any]:
        """Start the daemon-owned host backend."""
        result = await self.request("host.start")
        return dict(result or {})

    async def host_stop(self) -> dict[str, Any]:
        """Stop the daemon-owned host backend."""
        result = await self.request("host.stop")
        return dict(result or {})

    async def host_restart(self) -> dict[str, Any]:
        """Restart the daemon-owned host backend."""
        result = await self.request("host.restart")
        return dict(result or {})

    async def hardware_pause(self, device: str) -> dict[str, Any]:
        """Pause the daemon-owned hardware sampling loop for one device."""
        result = await self.request("hardware.pause", {"device": device})
        return dict(result or {})

    async def hardware_resume(self, device: str) -> dict[str, Any]:
        """Resume the daemon-owned hardware sampling loop for one device."""
        result = await self.request("hardware.resume", {"device": device})
        return dict(result or {})

    async def hardware_fleet_reconnect(self, node: str = "") -> dict[str, Any]:
        """Retry registering unregistered fleet nodes inside leapd."""
        result = await self.request("hardware.fleet_reconnect", {"node": node})
        return dict(result or {})

    async def hardware_inventory(self) -> dict[str, Any]:
        """Return the admitted device fleet grouped by declared class."""
        result = await self.request("hardware.inventory")
        return dict(result or {})

    async def hardware_device(self, device: str) -> dict[str, Any]:
        """Return one device's channels, sampled values, controls and previews."""
        result = await self.request("hardware.device", {"device": device})
        return dict(result or {})

    async def hardware_runtime_snapshot(
        self, session_id: str = "", run_id: str = "", sources: list[str] | None = None,
        after: int = 0, workspace_root: str = "", runtime_key: str = "",
    ) -> dict[str, Any]:
        """Read one bounded cached task snapshot on the existing RPC stack."""
        params = {"session_id": session_id, "run_id": run_id, "sources": sources or [],
                  "after": after, "workspace_root": workspace_root}
        if runtime_key:
            params["runtime_key"] = runtime_key
        return dict(await self.request("hardware.runtime_snapshot", params) or {})

    async def hardware_rescan(self) -> dict[str, Any]:
        """Re-run device discovery and converge on the new set."""
        result = await self.request("hardware.rescan")
        return dict(result or {})

    async def hardware_frame(
        self,
        device: str,
        channel: str,
        *,
        max_width: int = 0,
        quality: int = 0,
        fps: float = 0.0,
        viewer_id: str = "",
        session_id: str = "",
        on_stream_event: Callable[[StreamEvent], Any] | None = None,
        cache_only: bool = False, workspace_root: str = "", runtime_key: str = "",
        run_id: str = "", frame_id: str = "", image_reference: str = "",
    ) -> dict[str, Any]:
        """Return one base64 preview frame, or a structured refusal.

        ``on_stream_event`` receives the approval prompt when the channel is
        privacy-gated: the daemon installs a route for this method, so the request waits
        while the caller presents the prompt and answers it through ``approval.resolve``.
        Omitting the callback is what makes an unattended caller fail closed -- the prompt
        is raised, nobody sees it, and the request is denied when the connection ends.
        ``session_id`` names who is asking, so a "session" consent covers this caller's
        later frame, read and stream requests instead of being honored once.
        """
        result = await self.request(
            "hardware.frame",
            {
                "device": device,
                "channel": channel,
                "max_width": max_width,
                "quality": quality,
                "fps": fps,
                "viewer_id": viewer_id,
                "session_id": session_id,
                **({"cache_only": True, "workspace_root": workspace_root, "runtime_key": runtime_key,
                    "run_id": run_id, "frame_id": frame_id, "image_reference": image_reference} if cache_only else {}),
            },
            on_stream_event=on_stream_event,
        )
        return dict(result or {})

    async def hardware_preview_stream(
        self,
        device: str,
        channel: str,
        *,
        max_width: int = 0,
        quality: int = 0,
        fps: float = 0.0,
        viewer_id: str = "",
        session_id: str = "",
        on_stream_event: Callable[[StreamEvent], Any] | None = None,
        cache_only: bool = False, workspace_root: str = "", runtime_key: str = "", run_id: str = "",
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield daemon preview-frame metadata over one socket until cancelled.

        Preview consent is routed on this same stream. Approval notifications are forwarded
        before the first frame, so a Board panel can render the daemon's real prompt in
        place while the stream waits for the user's decision.
        """
        request = RpcRequest(
            method="hardware.preview.stream",
            params={
                "device": device,
                "channel": channel,
                "max_width": max_width,
                "quality": quality,
                "fps": fps,
                "viewer_id": viewer_id,
                "session_id": session_id,
                **({"cache_only": True, "workspace_root": workspace_root, "runtime_key": runtime_key,
                    "run_id": run_id} if cache_only else {}),
            },
        )
        reader, writer = await self._open()
        try:
            await _send(writer, request.to_json())
            while True:
                payload = await self._read_payload(reader)
                _raise_if_shutdown(payload)
                params = dict(payload.get("params") or {})
                if payload.get("method") == "stream.chunk" and params.get("id") == request.id:
                    metadata = params.get("metadata") or {}
                    if metadata.get("heartbeat"):
                        continue
                    event_type = str(params.get("event_type") or "")
                    if event_type == "approval_request" and on_stream_event is not None:
                        event = _event_from_params(params)
                        result = on_stream_event(event)
                        if hasattr(result, "__await__"):
                            await result
                        continue
                    if event_type == "error":
                        raise DaemonRpcError({
                            "code": ErrorCode.INTERNAL_ERROR,
                            "message": str(metadata.get("error") or params.get("content") or "preview stream failed"),
                        }, method=request.method, request_id=request.id)
                    if params.get("done"):
                        continue
                    if event_type == "frame":
                        yield dict(metadata)
                    continue
                if payload.get("id") == request.id:
                    if "error" in payload:
                        raise DaemonRpcError(payload["error"], method=request.method, request_id=request.id)
                    return
        finally:
            await _close_writer(writer)

    async def hardware_preview_release(
        self, device: str, channel: str, *, viewer_id: str = ""
    ) -> dict[str, Any]:
        """Release one preview viewer immediately and idempotently."""
        result = await self.request(
            "hardware.preview.release",
            {"device": device, "channel": channel, "viewer_id": viewer_id},
        )
        return dict(result or {})

    async def hardware_preview_status(self) -> dict[str, Any]:
        """Return active preview metrics without bytes."""
        result = await self.request("hardware.preview.status")
        return dict(result or {})

    async def hardware_read(
        self,
        device: str,
        channel: str,
        *,
        viewer_id: str = "",
        session_id: str = "",
        on_stream_event: Callable[[StreamEvent], Any] | None = None,
    ) -> dict[str, Any]:
        """Read one channel's current value, or return a structured refusal.

        Same approval routing and same ``session_id`` meaning as ``hardware_frame``.
        """
        result = await self.request(
            "hardware.read",
            {"device": device, "channel": channel, "viewer_id": viewer_id, "session_id": session_id},
            on_stream_event=on_stream_event,
        )
        return dict(result or {})

    async def hardware_write_request(
        self, device: str, channel: str, value: Any, *, dry_run: bool = True
    ) -> dict[str, Any]:
        """Preview or submit a channel write. Defaults to a dry run."""
        result = await self.request(
            "hardware.write_request",
            {"device": device, "channel": channel, "value": value, "dry_run": dry_run},
        )
        return dict(result or {})

    async def tools_list(self) -> dict[str, Any]:
        """Return daemon-owned tool summary for slash-command rendering."""
        result = await self.request("tools.list")
        return dict(result or {})

    async def usage_summary(self) -> dict[str, Any]:
        """Return token usage for the daemon-owned session."""
        result = await self.request("usage.summary")
        return dict(result or {})

    async def app_command(self, args: str = "") -> dict[str, Any]:
        """Return daemon-owned App Connector command payload."""
        result = await self.request("app.command", {"args": args})
        return dict(result or {})

    async def command_execute(
        self,
        name: str,
        args: str = "",
        session_id: str = "",
        *,
        on_stream_event: Callable[[StreamEvent], Any] | None = None,
        observe_outcomes: bool = False,
        workspace_root: str = "",
    ) -> dict[str, Any]:
        """Execute any engine-routed slash command via daemon.

        ``session_id`` tells the daemon which client session the command belongs
        to, so session-scoped commands (e.g. ``/board``) observe the caller's
        conversation instead of whichever session was last active.
        """
        result = await self.request(
            "command.execute",
            {"name": name, "args": args, "session_id": session_id,
             "observe_outcomes": observe_outcomes and on_stream_event is not None,
             **({"workspace_root": workspace_root} if workspace_root else {})},
            on_stream_event=on_stream_event,
        )
        return dict(result or {})

    async def outcome_respond(self, request_id: str, response: dict[str, Any]) -> dict[str, Any]:
        """Send an actual human answer, bound to its caller and observation request."""
        return dict(await self.request("outcome.respond", {"request_id": request_id, "response": response}) or {})

    async def approval_status(self) -> dict[str, Any]:
        """Return pending daemon approval requests."""
        result = await self.request("approval.status")
        return dict(result or {})

    async def approval_resolve(
        self,
        pending_id: str,
        decision: str,
        *,
        reason: str = "",
    ) -> dict[str, Any]:
        """Resolve a pending daemon approval request."""
        result = await self.request(
            "approval.resolve",
            {"pending_id": pending_id, "decision": decision, "reason": reason},
        )
        return dict(result or {})

    async def approval_cancel(self, pending_id: str, *, reason: str = "cancelled") -> dict[str, Any]:
        """Cancel a pending daemon approval request."""
        result = await self.request(
            "approval.cancel",
            {"pending_id": pending_id, "reason": reason},
        )
        return dict(result or {})

    # ── Watch runtime (monitor subsystem) ──

    async def watch_arm(self, spec: dict[str, Any]) -> dict[str, Any]:
        """Arm a monitor watch on the daemon. Returns its runtime view."""
        return dict(await self.request("watch.arm", {"spec": spec}) or {})

    async def watch_list(self) -> list[dict[str, Any]]:
        """List daemon-hosted watches."""
        return list(await self.request("watch.list") or [])

    async def watch_get(self, watch_id: str) -> dict[str, Any]:
        """Return a single watch view."""
        return dict(await self.request("watch.get", {"watch_id": watch_id}) or {})

    async def watch_pause(self, watch_id: str) -> dict[str, Any]:
        """Suspend a watch until resumed."""
        return dict(await self.request("watch.pause", {"watch_id": watch_id}) or {})

    async def watch_resume(self, watch_id: str) -> dict[str, Any]:
        """Re-arm a suspended watch."""
        return dict(await self.request("watch.resume", {"watch_id": watch_id}) or {})

    async def watch_stop(self, watch_id: str) -> dict[str, Any]:
        """Terminally stop a watch."""
        return dict(await self.request("watch.stop", {"watch_id": watch_id}) or {})

    async def watch_mute(self, watch_id: str, *, muted: bool = True) -> dict[str, Any]:
        """Toggle whether a watch's findings are pushed."""
        return dict(await self.request("watch.mute", {"watch_id": watch_id, "muted": muted}) or {})

    async def watch_refresh(self, watch_id: str) -> dict[str, Any]:
        """Run one observation cycle immediately."""
        return dict(await self.request("watch.refresh", {"watch_id": watch_id}) or {})

    async def watch_findings(
        self, *, watch_id: str = "", limit: int = 50, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Return persisted findings, newest first."""
        return list(await self.request(
            "watch.findings", {"watch_id": watch_id, "limit": limit, "offset": offset}
        ) or [])

    async def session_history(self, *, limit: int = 200, session_id: str = "") -> dict[str, Any]:
        """Return a session's transcript and counts (empty id = current session)."""
        return dict(await self.request(
            "session.history", {"limit": limit, "session_id": session_id},
        ) or {})

    async def session_execution_detail(
        self, session_id: str, idempotency_key: str, *, workspace_root: str = "",
    ) -> dict[str, Any]:
        """Read one durable execution; never ask the engine to run it again."""
        return dict(await self.request("session.execution_detail", {
            "session_id": session_id, "idempotency_key": idempotency_key,
            "workspace_root": workspace_root,
        }) or {})

    async def session_detail(
        self,
        session_id: str,
        *,
        limit: int = 200,
        offset: int = 0,
        include_inactive: bool = True,
        workspace_root: str = "",
        message_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Return a persisted transcript or exact evidence messages by id."""
        return dict(await self.request(
            "session.detail",
            {
                "session_id": session_id,
                "limit": limit,
                "offset": offset,
                "include_inactive": include_inactive,
                "workspace_root": workspace_root,
                "message_ids": message_ids,
            },
        ) or {})

    async def session_analyze(self) -> dict[str, Any]:
        """Ensure a session-analysis watch and run one analysis cycle now."""
        return dict(await self.request("session.analyze") or {})

    async def evolution_run(
        self,
        *,
        session_id: str,
        reason: str = "manual",
        wait: bool = False,
        timeout_s: float = 180.0,
    ) -> dict[str, Any]:
        """Finalize one named session and optionally await its teacher job."""
        return dict(
            await self.request(
                "evolution.run",
                {
                    "session_id": session_id,
                    "reason": reason,
                    "wait": wait,
                    "timeout_s": timeout_s,
                },
            )
            or {}
        )

    async def evolution_projection(
        self,
        *,
        session_id: str,
        rebuild: bool = False,
    ) -> dict[str, Any]:
        """Return the event projection for one explicitly named session."""
        return dict(
            await self.request(
                "evolution.projection",
                {"session_id": session_id, "rebuild": rebuild},
            )
            or {}
        )

    async def evolution_projection_aggregate(
        self,
        *,
        rebuild: bool = False,
    ) -> dict[str, Any]:
        """Return the explicitly cross-session profile projection."""
        return dict(
            await self.request(
                "evolution.projection.aggregate",
                {"rebuild": rebuild},
            )
            or {}
        )

    async def signal_record(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Inject a signal event into the daemon's EventBus."""
        return dict(await self.request(
            "signal.record", {"signal_data": {"type": event_type, "payload": payload}},
        ) or {})

    async def monitor_signal_metrics(self) -> dict[str, Any]:
        """Fetch signal flow metrics from daemon."""
        return dict(await self.request("monitor.signal_metrics") or {})

    async def subagent_state(self) -> dict[str, Any]:
        """Fetch subagent delegation state from daemon."""
        return dict(await self.request("subagent.state") or {})

    async def shutdown(self, *, reason: str = "", requested_by: dict[str, Any] | None = None) -> None:
        """Request graceful daemon shutdown, naming who asked and why.

        leapd forwards both to every client with an open stream before closing
        it, so their users see why the connection ended.
        """
        params: dict[str, Any] = {}
        if reason:
            params["reason"] = reason
        if requested_by:
            params["requested_by"] = dict(requested_by)
        await self.request("daemon.shutdown", params)

    async def _open(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        try:
            # _timeout_s is the per-request read budget (heartbeat tests set it
            # to 0.1s); connection establishment needs its own, larger floor or
            # every RPC flakes under load when the handshake exceeds it.
            return await asyncio.wait_for(
                get_transport().connect(self._sock_path.parent),
                timeout=max(self._timeout_s, 5.0),
            )
        except (TimeoutError, OSError) as exc:
            raise DaemonUnreachable(
                f"Cannot connect to leapd at {self._sock_path}: {exc}"
            ) from exc

    async def _read_payload(self, reader: asyncio.StreamReader) -> dict[str, Any]:
        try:
            raw = await asyncio.wait_for(reader.readline(), timeout=self._timeout_s)
        except TimeoutError as exc:
            raise DaemonReadTimeout("Timed out waiting for leapd response") from exc
        except ValueError as exc:
            # A frame larger than the stream limit. ``readline`` reports this as a bare
            # ValueError ("Separator is not found, and chunk exceed the limit"), which
            # is indistinguishable from a parse bug at the call site -- so every caller
            # up the stack saw an unclassified crash instead of a transport refusal.
            # That is how one oversized watch finding took down the entire Board with
            # "could not be assembled" and no clue which RPC or which limit was hit.
            # The connection's buffer still holds the partial frame, so it is not
            # reusable; the caller closes it and this reports what to do about it.
            raise DaemonUnavailableError(
                f"leapd sent a response larger than the {RPC_STREAM_LIMIT} byte RPC frame "
                "limit and it could not be read. This is a defect in the responding "
                "handler, which must bound its payload rather than a limit to raise."
            ) from exc
        if not raw:
            raise DaemonUnavailableError("leapd closed the connection unexpectedly")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DaemonUnavailableError("Received invalid JSON from leapd") from exc
        if not isinstance(payload, dict):
            raise DaemonUnavailableError("Received invalid JSON-RPC payload from leapd")
        return payload


async def ensure_daemon_client(
    settings: Any,
    *,
    mock_host: bool = False,
    status_callback: StatusCallback | None = None,
) -> DaemonClient:
    """Return a client connected to a healthy daemon, starting one if needed."""
    runtime_dir = settings.runtime_dir
    sock_path = get_transport().readiness_path(runtime_dir)
    info = DaemonInfo.discover(runtime_dir)
    if info.is_healthy:
        _emit(status_callback, f"Connected to leapd (pid={info.pid}).")
        return DaemonClient(sock_path)

    if info.pid is not None and not info.is_running:
        cleanup_stale(runtime_dir)
    elif info.is_running and not info.is_healthy:
        raise DaemonUnavailableError(
            f"leapd is running but unhealthy (pid={info.pid}). "
            "Run 'leap daemon stop' and retry."
        )

    lock = DaemonLock(runtime_dir / "leapd.lock")
    if lock.acquire():
        try:
            _emit(status_callback, "Starting leapd daemon...")
            spawn_daemon(settings, mock_host=mock_host)
        finally:
            lock.release()
    else:
        _emit(status_callback, "Waiting for leapd daemon...")

    ready = wait_ready(runtime_dir, timeout_s=_daemon_start_timeout())
    if not ready.is_healthy:
        raise DaemonUnavailableError(
            "leapd did not become ready. Run 'leap daemon status' for details."
        )
    _emit(status_callback, f"Connected to leapd (pid={ready.pid}).")
    return DaemonClient(sock_path)


async def recover_daemon_client(
    settings: Any,
    *,
    mock_host: bool = False,
    status_callback: StatusCallback | None = None,
) -> DaemonClient:
    """Return a usable daemon client, restarting an unresponsive daemon once."""
    runtime_dir = settings.runtime_dir
    try:
        client = await ensure_daemon_client(
            settings,
            mock_host=mock_host,
            status_callback=status_callback,
        )
        await _probe_daemon_status(client, timeout_s=_daemon_recovery_probe_timeout())
        return client
    except DaemonUnavailableError as exc:
        info = DaemonInfo.discover(runtime_dir)
        if not info.is_running:
            raise
        _emit(status_callback, f"Restarting unresponsive leapd (pid={info.pid})...")
        result = await asyncio.to_thread(
            stop_daemon,
            runtime_dir,
            timeout_s=10.0,
            force=True,
            force_timeout_s=5.0,
            on_progress=status_callback,
        )
        if not result.stopped:
            raise exc
        client = await ensure_daemon_client(
            settings,
            mock_host=mock_host,
            status_callback=status_callback,
        )
        await _probe_daemon_status(client, timeout_s=_daemon_recovery_probe_timeout())
        return client


async def _probe_daemon_status(client: DaemonClient, *, timeout_s: float) -> None:
    """Verify that the daemon RPC loop responds, not just that its socket accepts."""
    await DaemonClient(client.sock_path, timeout_s=timeout_s).status()


def _event_from_params(params: dict[str, Any]) -> StreamEvent:
    event_type = str(params.get("event_type") or "chunk")
    if event_type not in {
        "chunk",
        "final",
        "tool_start",
        "tool_complete",
        "thinking",
        "status",
        "error",
        "approval_request",
        "approval_response",
        "outcome_request",
    }:
        event_type = "chunk"
    metadata = params.get("metadata")
    return StreamEvent(
        type=event_type,  # type: ignore[arg-type]
        content=str(params.get("content") or ""),
        metadata=dict(metadata) if isinstance(metadata, dict) else None,
    )


def _format_rpc_error(error: object) -> str:
    if isinstance(error, dict):
        message = str(error.get("message") or "Daemon request failed")
        data = error.get("data")
        return f"{message}: {data}" if data else message
    return str(error)


def _emit(callback: StatusCallback | None, message: str) -> None:
    if callback is not None:
        callback(message)


def _daemon_start_timeout() -> float:
    raw = os.getenv("LEAPFLOW_DAEMON_START_TIMEOUT", "30").strip()
    try:
        return max(1.0, float(raw))
    except ValueError:
        return 30.0


def _daemon_recovery_probe_timeout() -> float:
    raw = os.getenv("LEAPFLOW_DAEMON_RECOVERY_PROBE_TIMEOUT", "3").strip()
    try:
        return max(0.5, float(raw))
    except ValueError:
        return 3.0


async def _send(writer: asyncio.StreamWriter, text: str) -> None:
    try:
        writer.write(text.encode("utf-8") + b"\n")
        await writer.drain()
    except (ConnectionResetError, BrokenPipeError, OSError) as exc:
        # Nothing was written: a caller may safely send this request again.
        raise DaemonUnreachable(f"Could not hand the request to leapd: {exc}") from exc


async def _close_writer(writer: asyncio.StreamWriter) -> None:
    writer.close()
    try:
        await writer.wait_closed()
    except (BrokenPipeError, ConnectionError, OSError):
        logger.debug("daemon client: socket closed with transport error", exc_info=True)
