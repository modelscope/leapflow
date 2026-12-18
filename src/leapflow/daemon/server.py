# Copyright (c) Alibaba, Inc. and its affiliates.
"""Unix socket JSON-RPC server for leapd."""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import signal
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from leapflow.daemon._transport import get_transport
from leapflow.daemon.lease import default_lease_ttl_s, read_active_client_leases
from leapflow.daemon.lifecycle import cleanup_runtime_dir, write_pid_file
from leapflow.daemon.protocol import (
    ErrorCode,
    METHOD_REGISTRY,
    RpcNotification,
    RpcRequest,
    RpcResponse,
    StreamChunk,
)
from leapflow.daemon.user_observation import cancel_observer_for_request

logger = logging.getLogger(__name__)

_DEFAULT_STREAM_HEARTBEAT_S = 10.0
_DEFAULT_IDLE_TIMEOUT_S = 600.0
_DEFAULT_TURN_DETACH_GRACE_S = 120.0
# The heartbeat and every reply are written from the one event loop, so a handler
# that blocks it freezes all clients at once and they only see simultaneous read
# timeouts. A lag warning naming the RPCs in flight is the evidence that points
# at the handler.
_LOOP_LAG_CHECK_S = 1.0
_LOOP_LAG_WARN_S = 5.0

_APPROVAL_ROUTED_METHODS = frozenset({
    "command.execute",
    # A device observation that discloses the surroundings needs consent, and consent
    # needs somewhere to ask. Without a route the coordinator denies immediately
    # (``request_approval`` returns "deny" when ``route is None``), which is fail-closed
    # but leaves a caller that *can* present a prompt -- the board -- unable to obtain
    # one. The prompt travels as an interleaved ``stream.chunk`` notification on this
    # request's own socket, which ``DaemonClient.request(on_stream_event=...)`` already
    # forwards to whoever asked.
    "hardware.frame",
    "hardware.preview.stream",
    "hardware.read",
    "realtime.attach",
})
"""RPCs that may raise an approval prompt, and therefore get a route installed.

Deliberately a small allow-list rather than "every awaitable method". A route makes the
handler wait for a human, so a method that acquires one must be a call somebody is
watching. The lifecycle -- register, deny-on-exit, unregister -- is identical for all of
them, so a routed request cannot leak a pending approval when its caller disconnects.
"""


class _ClientDisconnected(ConnectionResetError):
    """The caller hung up before a reply could be written to its socket.

    Raised only by ``_write_json``, so a hang-up is told apart from a connection error
    the *handler* hit on its own (a device link reset, say), which is a real request
    failure the caller must hear about. A ``ConnectionResetError`` so the stream loop's
    existing disconnect handling still applies. Routine -- a board closing a preview
    tab -- so it ends the connection quietly instead of logging a request failure and
    then writing that failure to the same dead socket.
    """


# Log entries that carry the turn's final reply; nothing after them is delivered.
_TURN_TERMINAL = frozenset({"ok", "error", "cancelled"})


class _TurnPump:
    """One ``engine.chat`` turn, pumped independently of the connection that asked.

    A long turn may be moving an arm, so a TUI read timeout or a dropped socket
    must not cancel it. The pump owns the generator; a connection is only a
    subscriber receiving what the turn produced. When the subscriber goes away
    the turn is *detached*: it keeps running, its output is kept in a log, and
    ``engine.attach`` resumes delivery from any position. After ``grace_s`` with
    no subscriber the turn is cancelled exactly as a disconnect used to cancel
    it at once.
    """

    def __init__(
        self,
        server: "UnixRpcServer",
        method: Callable[..., Any],
        params: dict[str, Any],
        request_id: str,
        *,
        grace_s: float,
    ) -> None:
        self._server = server
        self._method = method
        self._params = params
        self.request_id = request_id
        self._grace_s = max(0.0, float(grace_s))
        # Every step of the generator and its close run in this one Context, so a
        # ContextVar set inside the turn can be reset by a later step of it.
        self._ctx = contextvars.copy_context()
        self._lock = asyncio.Lock()
        # (kind, payload) of everything the turn produced, in order. A subscriber
        # that names how many events it already saw resumes right after them.
        self._log: list[tuple[str, Any]] = []
        self._delivered = 0
        self._subscriber: asyncio.StreamWriter | None = None
        self._rpc_id = ""
        self._detached_at: float | None = None
        self._released = asyncio.Event()
        self._pending: asyncio.Task[Any] | None = None
        self._closing = False
        self.finished = False
        self._task: asyncio.Task[None] | None = None

    @property
    def detached(self) -> bool:
        """Whether the turn is running with nobody receiving it."""
        return self._subscriber is None and not self.finished

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), context=self._ctx)

    async def wait(self) -> None:
        if self._task is not None:
            await self._task

    def shutdown(self) -> None:
        """End the turn through the ordinary cancellation path (leapd is stopping)."""
        self._closing = True
        if self._pending is not None and not self._pending.done():
            self._pending.cancel()

    async def subscribe(self, writer: asyncio.StreamWriter, rpc_id: str, *, after: int = 0) -> None:
        """Deliver this turn to ``writer`` from event ``after`` until it detaches or ends."""
        self._server._streams[writer] = (rpc_id, "engine.chat")
        try:
            async with self._lock:
                self._released.clear()
                self._subscriber = writer
                self._rpc_id = rpc_id
                self._detached_at = None
                self._delivered = min(max(0, int(after)), len(self._log))
                await self._flush_locked()
            if self._subscriber is writer:
                await self._released.wait()
        finally:
            self._server._streams.pop(writer, None)
            async with self._lock:
                if self._subscriber is writer:
                    self._detach_locked()

    async def _run(self) -> None:
        stream: Any = None
        completed = False
        cancelled = False
        try:
            stream = self._method(**self._params)
            self._pending = asyncio.create_task(anext(stream), context=self._ctx)
            while True:
                done, _ = await asyncio.wait(
                    {self._pending},
                    timeout=self._wake_s(),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if self._pending not in done:
                    if not await self._idle():
                        cancelled = True  # ran its whole detach grace without a client
                        break
                    continue
                try:
                    chunk = self._pending.result()
                except StopAsyncIteration:
                    completed = True
                    break
                except asyncio.CancelledError:
                    # engine.cancel() ends a turn by cancelling the task stepping its
                    # generator; shutdown() and an expired grace do the same.
                    cancelled = not self._closing
                    break
                await self._emit("chunk", {
                    "content": chunk.content,
                    "done": chunk.done,
                    "event_type": chunk.event_type,
                    "metadata": dict(chunk.metadata) if chunk.metadata else None,
                })
                if self._closing:
                    # shutdown() landed while this chunk was being delivered; the
                    # generator must not take one more step after that.
                    cancelled = True
                    break
                self._pending = asyncio.create_task(anext(stream), context=self._ctx)
        except asyncio.CancelledError:
            self._closing = True
            raise
        except Exception as exc:
            logger.exception("daemon: stream failed method=engine.chat")
            await self._emit("error", {
                "code": int(ErrorCode.INTERNAL_ERROR),
                "message": "Daemon stream failed",
                "data": str(exc),
            })
        finally:
            self._closing = True
            pending = self._pending
            if pending is not None and not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            if stream is not None and hasattr(stream, "aclose"):
                await self._server._close_stream_in_context(stream, self._ctx, "engine.chat")
        if completed:
            await self._emit("done", None)
            await self._emit("ok", None)
        elif cancelled:
            await self._emit("cancelled", None)
        async with self._lock:
            self.finished = True
            self._released.set()
        if self._server._turns.get(self.request_id) is self:
            self._server._turns.pop(self.request_id, None)

    def _wake_s(self) -> float:
        """When the loop must look at the turn even though no chunk arrived.

        An attached turn needs a heartbeat; a detached one must also be looked at
        when its grace runs out, even if the turn itself is streaming chunks and
        so would otherwise never reach the check.
        """
        if self._subscriber is not None or self._detached_at is None:
            return self._server._stream_heartbeat_s
        remaining = self._grace_s - (time.monotonic() - self._detached_at)
        return max(0.0, min(self._server._stream_heartbeat_s, remaining))

    async def _idle(self) -> bool:
        """No chunk arrived in one heartbeat window; False once the detach grace is over."""
        async with self._lock:
            if self._subscriber is None:
                if self._detached_at is None:
                    return True
                if time.monotonic() - self._detached_at < self._grace_s:
                    return True
                logger.warning(
                    "daemon: turn %s ran %.0fs without a client; cancelling it",
                    self.request_id, self._grace_s,
                )
                return False
            try:
                await self._server._write_stream_heartbeat(self._rpc_id, self._subscriber)
            except _ClientDisconnected:
                self._detach_locked()
            return True

    async def _emit(self, kind: str, payload: Any) -> None:
        async with self._lock:
            self._log.append((kind, payload))
            await self._flush_locked()

    async def _flush_locked(self) -> None:
        """Deliver what the subscriber has not seen; a dead socket detaches the turn."""
        if self._subscriber is None:
            return
        try:
            for entry in self._log[self._delivered:]:
                await _write_json(self._subscriber, self._render(entry))
        except _ClientDisconnected:
            self._detach_locked()
            return
        self._delivered = len(self._log)
        if self._log and self._log[-1][0] in _TURN_TERMINAL:
            # The reply ends the request; the connection is free to send the next one.
            self._subscriber = None
            self._released.set()

    def _detach_locked(self) -> None:
        self._subscriber = None
        self._detached_at = time.monotonic()
        self._released.set()
        if self._grace_s <= 0:
            self.shutdown()  # no grace configured: a disconnect still ends the turn at once

    def _render(self, entry: tuple[str, Any]) -> str:
        kind, payload = entry
        if kind == "chunk":
            return RpcNotification(method="stream.chunk", params={"id": self._rpc_id, **payload}).to_json()
        if kind == "done":
            return StreamChunk(request_id=self._rpc_id, content="", done=True).to_notification().to_json()
        if kind == "ok":
            return RpcResponse.success(self._rpc_id, {"ok": True}).to_json()
        if kind == "cancelled":
            return RpcResponse.fail(self._rpc_id, ErrorCode.CANCELLED, "Turn cancelled").to_json()
        return RpcResponse.fail(
            self._rpc_id, payload["code"], payload["message"], payload.get("data"),
        ).to_json()


def _turn_detach_grace() -> float:
    raw = os.getenv("LEAPFLOW_DAEMON_TURN_DETACH_GRACE_S", str(_DEFAULT_TURN_DETACH_GRACE_S)).strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return _DEFAULT_TURN_DETACH_GRACE_S


def _stream_heartbeat_interval() -> float:
    raw = os.getenv("LEAPFLOW_DAEMON_STREAM_HEARTBEAT", str(_DEFAULT_STREAM_HEARTBEAT_S)).strip()
    try:
        return max(1.0, float(raw))
    except ValueError:
        return _DEFAULT_STREAM_HEARTBEAT_S


def _daemon_idle_timeout() -> float:
    raw = os.getenv("LEAPFLOW_DAEMON_IDLE_TIMEOUT_S", str(_DEFAULT_IDLE_TIMEOUT_S)).strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return _DEFAULT_IDLE_TIMEOUT_S


class UnixRpcServer:
    """Newline-delimited JSON-RPC server bound to one Unix socket."""

    def __init__(
        self,
        service: Any,
        *,
        sock_path: Path,
        runtime_dir: Path,
        stream_heartbeat_s: float | None = None,
        turn_detach_grace_s: float | None = None,
        on_shutdown: Callable[[], None] | None = None,
    ) -> None:
        self._service = service
        self._sock_path = sock_path
        self._runtime_dir = runtime_dir
        self._stream_heartbeat_s = stream_heartbeat_s or _stream_heartbeat_interval()
        self._turn_detach_grace_s = (
            _turn_detach_grace() if turn_detach_grace_s is None else max(0.0, float(turn_detach_grace_s))
        )
        self._on_shutdown = on_shutdown
        self._server: asyncio.AbstractServer | None = None
        self._active_connections = 0
        self._connections: dict[asyncio.Task[Any], asyncio.StreamWriter] = {}
        # Strong refs for stream finalizers that outlive a cancelled connection.
        self._stream_closers: set[asyncio.Task[Any]] = set()
        self._stopping = False
        # RPC ids are connection-local; key by writer to preserve every client.
        self._streams: dict[asyncio.StreamWriter, tuple[str, str]] = {}
        self._shutdown_announced = False
        # rpc method -> number of requests currently being served
        self._inflight: dict[str, int] = {}
        # (method, started, finished) of the most recently served requests: the
        # handler that stalled the loop has usually returned by the time the
        # watcher is scheduled, so its exit time is what names it.
        self._recent: deque[tuple[str, float, float]] = deque(maxlen=32)
        self._lag_watcher: asyncio.Task[None] | None = None
        # Live engine.chat turns by request id, attached or detached (see _TurnPump).
        self._turns: dict[str, _TurnPump] = {}
        if hasattr(service, "set_shutdown_notifier"):
            service.set_shutdown_notifier(self.announce_shutdown)
        if hasattr(service, "set_client_count_provider"):
            service.set_client_count_provider(lambda: self._active_connections)
        if hasattr(service, "set_client_lease_provider"):
            service.set_client_lease_provider(lambda: read_active_client_leases(self._runtime_dir))

    @property
    def runtime_dir(self) -> Path:
        """Return the daemon runtime directory."""
        return self._runtime_dir

    @property
    def active_connections(self) -> int:
        """Return the current number of connected clients."""
        return self._active_connections

    def has_keepalive_work(self) -> bool:
        """Return True when the service has work that must keep the daemon alive.

        Persistent monitor watches must survive client disconnects, so an armed
        watch counts as activity for the idle-shutdown watchdog; so does a turn
        running detached while its client is away, for as long as its grace lasts.
        """
        if self._turns:
            return True
        checker = getattr(self._service, "has_active_watches", None)
        if not callable(checker):
            return False
        try:
            return bool(checker())
        except Exception:
            return False

    async def start(self) -> None:
        """Publish listening readiness before a composing owner reports ready."""
        if self._server is not None:
            return
        self._runtime_dir.mkdir(parents=True, exist_ok=True)
        transport = get_transport()
        transport.cleanup(self._runtime_dir)
        self._server = await transport.start_server(self._handle_client, self._runtime_dir)
        write_pid_file(self._runtime_dir)
        self._lag_watcher = asyncio.create_task(self._watch_loop_lag())

    async def serve_forever(self) -> None:
        """Start listening and serve until cancelled."""
        await self.start()
        transport = get_transport()
        try:
            await self._server.serve_forever()
        except asyncio.CancelledError:
            raise
        finally:
            if self._lag_watcher is not None:
                self._lag_watcher.cancel()
                self._lag_watcher = None
            transport.cleanup(self._runtime_dir)

    async def _watch_loop_lag(self) -> None:
        """Log event-loop stalls longer than the warning threshold.

        This task wakes on the same loop it measures: a stall delays its own
        ``sleep``, and the delay *is* the lag. The RPCs served across the stall
        window are the ones that blocked everything else.
        """
        while True:
            before = time.monotonic()
            await asyncio.sleep(_LOOP_LAG_CHECK_S)
            lag = time.monotonic() - before - _LOOP_LAG_CHECK_S
            if lag < _LOOP_LAG_WARN_S:
                continue
            suspects = sorted(set(self._inflight) | {
                method for method, _started, finished in self._recent if finished >= before
            })
            logger.warning(
                "daemon: event loop stalled for %.1fs; rpcs in flight: %s",
                lag,
                ", ".join(suspects) or "none",
            )

    async def announce_shutdown(
        self, reason: str, requested_by: dict[str, Any] | None = None
    ) -> int:
        """Tell every open stream why leapd is about to close it; return how many.

        Without this a client only sees EOF and reports "leapd closed the
        connection unexpectedly", indistinguishable from a crash. Sent once,
        before the service is torn down, so it reaches streams whose turn is
        still running. Best effort per stream: a client that already hung up
        or stopped reading must not delay the shutdown.
        """
        if self._shutdown_announced:
            return 0
        self._shutdown_announced = True
        by = dict(requested_by or {})
        streams = list(self._streams.items())
        active_turns = sum(1 for _, (_, method) in streams if method == "engine.chat")
        detached_turns = sum(1 for pump in self._turns.values() if pump.detached)
        logger.info(
            "daemon: shutting down reason=%s requested_by=%s open_streams=%d active_turns=%d detached_turns=%d",
            reason, by or "-", len(streams), active_turns, detached_turns,
        )
        sent = 0
        for writer, (request_id, method) in streams:
            notification = StreamChunk(
                request_id=request_id,
                content=f"leapd is shutting down: {reason}",
                event_type="daemon_shutdown",
                metadata={
                    "reason": reason,
                    "requested_by_pid": by.get("pid"),
                    "requested_by_command": str(by.get("command") or ""),
                    "active_turns": active_turns,
                    "interrupted_turn": method == "engine.chat",
                },
            ).to_notification()
            try:
                await asyncio.wait_for(_write_json(writer, notification.to_json()), timeout=1.0)
                sent += 1
            except (_ClientDisconnected, TimeoutError, OSError, RuntimeError):
                logger.debug("daemon: shutdown notice not delivered request_id=%s", request_id)
        return sent

    async def stop(self) -> None:
        """Close client lifetimes before waiting for the listening server to drain."""
        self._stopping = True
        if self._server is not None:
            self._server.close()
        # Python 3.12+ wait_closed also waits for accepted connections. Closing
        # only the listener leaves an idle TUI subscription holding shutdown open.
        current = asyncio.current_task()
        tasks = []
        for task, writer in list(self._connections.items()):
            writer.close()
            if task is not current:
                task.cancel()
                tasks.append(task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # A turn detached from its client is ended like every other: leapd is going away.
        pumps = list(self._turns.values())
        for pump in pumps:
            pump.shutdown()
        if pumps:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*(pump.wait() for pump in pumps)), timeout=5.0,
                )
            except (TimeoutError, asyncio.TimeoutError):
                logger.warning("daemon: %d turn(s) did not finish closing", len(pumps))
        if self._server is not None:
            await self._server.wait_closed()
        get_transport().cleanup(self._runtime_dir)

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._connections[task] = writer
        self._active_connections += 1
        try:
            if self._stopping:
                return
            while not reader.at_eof():
                raw = await reader.readline()
                if not raw:
                    break
                await self._handle_line(raw, writer)
        except (ConnectionResetError, BrokenPipeError) as exc:
            # ``_handle_line`` reports every handler failure itself, so what reaches
            # here is the caller's socket going away, on read or on reply.
            logger.debug("daemon: client disconnected (%s: %s)", type(exc).__name__, exc)
        finally:
            self._active_connections -= 1
            self._connections.pop(task, None)
            await _close_writer(writer)

    async def _handle_line(self, raw: bytes, writer: asyncio.StreamWriter) -> None:
        try:
            payload = json.loads(raw.decode("utf-8"))
            request = RpcRequest.from_dict(payload)
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            response = RpcResponse.fail(
                "",
                ErrorCode.PARSE_ERROR,
                "Invalid JSON-RPC request",
                data=str(exc),
            )
            await _write_json(writer, response.to_json())
            return

        try:
            await self._dispatch(request, writer)
        except NotImplementedError as exc:
            response = RpcResponse.fail(
                request.id,
                ErrorCode.METHOD_NOT_FOUND,
                str(exc),
            )
            await _write_json(writer, response.to_json())
        except _ClientDisconnected:
            raise
        except Exception as exc:
            logger.exception("daemon: request failed method=%s", request.method)
            response = RpcResponse.fail(
                request.id,
                ErrorCode.INTERNAL_ERROR,
                "Daemon request failed",
                data=str(exc),
            )
            await _write_json(writer, response.to_json())

    @staticmethod
    def _label(request: RpcRequest) -> str:
        """Name what a request is serving, not only its method.

        Every long turn enters as ``engine.chat``; the session it names is what
        tells one hardware task from another in a stall report.
        """
        session = str((request.params or {}).get("session_id") or "")
        if not session:
            return request.method
        return f"{request.method}[session={session[:32]}]"

    async def _dispatch(self, request: RpcRequest, writer: asyncio.StreamWriter) -> None:
        started = time.monotonic()
        label = self._label(request)
        self._inflight[label] = self._inflight.get(label, 0) + 1
        try:
            await self._dispatch_request(request, writer)
        finally:
            remaining = self._inflight[label] - 1
            if remaining > 0:
                self._inflight[label] = remaining
            else:
                self._inflight.pop(label, None)
            self._recent.append((label, started, time.monotonic()))

    async def _dispatch_request(self, request: RpcRequest, writer: asyncio.StreamWriter) -> None:
        attr = METHOD_REGISTRY.get(request.method)
        if attr is None or (request.method != "engine.attach" and not callable(getattr(self._service, attr, None))):
            response = RpcResponse.fail(
                request.id,
                ErrorCode.METHOD_NOT_FOUND,
                f"Unknown method: {request.method}",
            )
            await _write_json(writer, response.to_json())
            return

        params = dict(request.params or {})
        if request.method == "engine.chat":
            method = getattr(self._service, attr)
            params.setdefault("request_id", request.id)
            await self._dispatch_turn(request, method, params, writer)
            return
        if request.method == "engine.attach":
            await self._dispatch_attach(request, writer)
            return
        if request.method in ("events.subscribe", "hardware.preview.stream", "realtime.attach"):
            method = getattr(self._service, attr)
            await self._dispatch_stream(request, method, params, writer)
            return

        method = getattr(self._service, attr)
        observe_outcomes = params.pop("observe_outcomes", False) is True

        result = method(**params)
        if hasattr(result, "__await__"):
            approval_queue: asyncio.Queue[StreamChunk] | None = None
            route_token: contextvars.Token[Any] | None = None
            from leapflow.daemon.user_observation import outcome_response_enabled

            outcome_token = outcome_response_enabled.set(observe_outcomes)
            if request.method in _APPROVAL_ROUTED_METHODS:
                from leapflow.daemon.approval_route import approval_route as _approval_route

                approval_queue = asyncio.Queue()
                route_token = _approval_route.set((approval_queue, request.id))
                try:
                    self._service._approval_coordinator.register_route(request.id)
                except AttributeError:
                    pass
            try:
                result = await self._await_with_heartbeat(
                    request.id,
                    result,
                    writer,
                    approval_queue=approval_queue,
                )
            finally:
                outcome_response_enabled.reset(outcome_token)
                if route_token is not None:
                    _approval_route.reset(route_token)
                    observer = getattr(self._service, "_user_outcome_observer", None)
                    if observer is not None:
                        try:
                            cancel_observer_for_request(observer, request.id)
                        except Exception:
                            logger.warning("daemon: outcome cancellation failed for command %s", request.id, exc_info=True)
                    try:
                        self._service._approval_coordinator.unregister_route(request.id)
                        self._service._approval_coordinator.deny_for_request(request.id, reason="command_ended")
                    except AttributeError:
                        pass
        response = RpcResponse.success(request.id, result)
        try:
            await _write_json(writer, response.to_json())
        finally:
            # The services are already torn down; a caller that hung up before the
            # reply must not leave the process listening without them.
            if request.method == "daemon.shutdown" and self._on_shutdown is not None:
                self._on_shutdown()

    async def _await_with_heartbeat(
        self,
        request_id: str,
        coro: Any,
        writer: asyncio.StreamWriter,
        *,
        approval_queue: "asyncio.Queue[StreamChunk] | None" = None,
    ) -> Any:
        """Await a coroutine while sending periodic heartbeats to keep the client alive.

        Long-running RPC handlers (e.g. /plugin generate with LLM calls) can
        exceed the client read timeout. Sending heartbeat notifications at a
        regular interval resets the client's per-read deadline, preventing
        spurious timeout disconnections.
        """
        task = asyncio.ensure_future(coro)
        approval_get: asyncio.Task[Any] | None = None
        try:
            while True:
                wait_set: set[asyncio.Task[Any]] = {task}
                if approval_queue is not None:
                    if approval_get is None or approval_get.done():
                        approval_get = asyncio.create_task(approval_queue.get())
                    wait_set.add(approval_get)
                done, _ = await asyncio.wait(
                    wait_set,
                    timeout=self._stream_heartbeat_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if approval_get is not None and approval_get in done:
                    chunk = approval_get.result()
                    approval_get = None
                    await _write_json(writer, chunk.to_notification().to_json())
                    continue
                if task in done:
                    return task.result()
                # Send heartbeat to keep client connection alive
                heartbeat = StreamChunk(
                    request_id=request_id,
                    content="",
                    event_type="status",
                    metadata={"heartbeat": True},
                ).to_notification()
                await _write_json(writer, heartbeat.to_json())
        finally:
            # The request owns both children, including when shutdown cancels
            # the connection while a handler is awaiting consent or external I/O.
            children = [child for child in (task, approval_get) if child is not None]
            for child in children:
                if not child.done():
                    child.cancel()
            await asyncio.gather(*children, return_exceptions=True)

    async def _dispatch_turn(
        self,
        request: RpcRequest,
        method: Callable[..., Any],
        params: dict[str, Any],
        writer: asyncio.StreamWriter,
    ) -> None:
        """Serve ``engine.chat`` through a :class:`_TurnPump`, so the turn outlives this socket.

        A request id already running is a client retry: the service answers it from
        its ledger (duplicate), and the live turn keeps its pump.
        """
        if request.id in self._turns:
            await self._dispatch_stream(request, method, params, writer)
            return
        pump = _TurnPump(self, method, params, request.id, grace_s=self._turn_detach_grace_s)
        self._turns[request.id] = pump
        pump.start()
        await pump.subscribe(writer, request.id)

    async def _dispatch_attach(self, request: RpcRequest, writer: asyncio.StreamWriter) -> None:
        """Serve ``engine.attach``: resume a live turn, or replay one that already ended."""
        params = dict(request.params or {})
        pump = self._turns.get(str(params.get("request_id") or ""))
        if pump is not None:
            await pump.subscribe(writer, request.id, after=int(params.get("after") or 0))
            return
        replay = getattr(self._service, "engine_attach", None)
        if replay is None:
            response = RpcResponse.fail(
                request.id, ErrorCode.INVALID_PARAMS, "No such turn on this leapd",
            )
            await _write_json(writer, response.to_json())
            return
        await self._dispatch_stream(request, replay, params, writer)

    async def _dispatch_stream(
        self,
        request: RpcRequest,
        method: Callable[..., Any],
        params: dict[str, Any],
        writer: asyncio.StreamWriter,
    ) -> None:
        """Forward one async generator while preserving its approval route and context.

        Used for the streams whose life *is* their connection (preview, event
        subscription, ledger replay); a live turn goes through :class:`_TurnPump`.
        """
        stream: Any = None
        pending: asyncio.Task[Any] | None = None
        approval_get: asyncio.Task[Any] | None = None
        approval_queue: asyncio.Queue[StreamChunk] | None = None
        route_token: contextvars.Token[Any] | None = None
        routed = request.method in _APPROVAL_ROUTED_METHODS
        if routed:
            from leapflow.daemon.approval_route import approval_route as _approval_route

            approval_queue = asyncio.Queue()
            route_token = _approval_route.set((approval_queue, request.id))
            try:
                self._service._approval_coordinator.register_route(request.id)
            except AttributeError:
                pass

        # Pin every per-chunk task to one shared Context. Recreating ``pending`` with a
        # copied Context makes ContextVar reset tokens invalid on the next generator step.
        ctx = contextvars.copy_context()
        completed = False
        self._streams[writer] = (request.id, request.method)
        try:
            stream = method(**params)
            pending = asyncio.create_task(anext(stream), context=ctx)
            while True:
                wait_set: set[asyncio.Task[Any]] = {pending}
                if approval_queue is not None:
                    if approval_get is None or approval_get.done():
                        approval_get = asyncio.create_task(approval_queue.get())
                    wait_set.add(approval_get)
                done, _ = await asyncio.wait(
                    wait_set,
                    timeout=self._stream_heartbeat_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if approval_get is not None and approval_get in done:
                    queued = approval_get.result()
                    approval_get = None
                    await _write_json(writer, queued.to_notification().to_json())
                    continue
                if pending not in done:
                    await self._write_stream_heartbeat(request.id, writer)
                    continue
                try:
                    chunk = pending.result()
                except StopAsyncIteration:
                    pending = None
                    completed = True
                    break
                notification = StreamChunk(
                    request_id=request.id,
                    content=chunk.content,
                    done=chunk.done,
                    event_type=chunk.event_type,
                    metadata=chunk.metadata,
                ).to_notification()
                await _write_json(writer, notification.to_json())
                pending = asyncio.create_task(anext(stream), context=ctx)
        except (ConnectionResetError, BrokenPipeError) as exc:
            # Browser/TUI disconnect is routine; closing the generator runs the preview
            # lease's ``finally`` and releases the physical device immediately.
            logger.debug(
                "daemon: client disconnected during stream method=%s (%s)",
                request.method, type(exc).__name__,
            )
        except Exception as exc:
            from leapflow.llm.services.protocol import ServiceError

            logger.exception("daemon: stream failed method=%s", request.method)
            expected = isinstance(exc, ServiceError)
            response = RpcResponse.fail(
                request.id,
                # A handler refusing its arguments (an unknown turn to replay) is
                # the caller's request, not a daemon fault.
                ErrorCode.INVALID_PARAMS if expected or isinstance(exc, ValueError) else ErrorCode.INTERNAL_ERROR,
                str(exc) if expected else "Daemon stream failed",
                data={"failure": exc.failure.to_dict()} if expected else str(exc),
            )
            try:
                await _write_json(writer, response.to_json())
            except (ConnectionResetError, BrokenPipeError):
                pass
        finally:
            self._streams.pop(writer, None)
            if approval_get is not None and not approval_get.done():
                approval_get.cancel()
            if pending is not None and not pending.done():
                pending.cancel()
                try:
                    await pending
                except (asyncio.CancelledError, Exception):
                    pass
            if stream is not None and hasattr(stream, "aclose"):
                await self._close_stream_in_context(stream, ctx, request.method)
            if route_token is not None:
                from leapflow.daemon.approval_route import approval_route as _approval_route

                _approval_route.reset(route_token)
                try:
                    self._service._approval_coordinator.unregister_route(request.id)
                    self._service._approval_coordinator.deny_for_request(request.id, reason="command_ended")
                except AttributeError:
                    pass

        if completed:
            done = StreamChunk(request_id=request.id, content="", done=True).to_notification()
            await _write_json(writer, done.to_json())
            response = RpcResponse.success(request.id, {"ok": True})
            await _write_json(writer, response.to_json())

    async def _close_stream_in_context(
        self, stream: Any, ctx: contextvars.Context, method: str,
    ) -> None:
        """Finalize *stream* inside the Context its steps ran in.

        The generator's ``finally`` resets ContextVars it set while running in
        ``ctx`` (approval route, turn slot). Closing it from the connection task's
        own Context makes every such ``reset`` raise "created in a different
        Context", which aborted the cleanup that releases the session lock and
        the turn slot: a client disconnecting mid-stream (TUI ``/cancel``) left
        the next turn in that session waiting forever. The close is shielded so
        a connection torn down during shutdown still finishes releasing them.
        """
        closer = asyncio.create_task(stream.aclose(), context=ctx)
        self._stream_closers.add(closer)
        closer.add_done_callback(self._stream_closers.discard)
        try:
            await asyncio.shield(closer)
        except Exception:
            logger.warning("daemon: failed to close stream method=%s", method, exc_info=True)

    async def _write_stream_heartbeat(
        self,
        request_id: str,
        writer: asyncio.StreamWriter,
    ) -> None:
        notification = StreamChunk(
            request_id=request_id,
            content="Still working...",
            event_type="status",
            metadata={"heartbeat": True},
        ).to_notification()
        await _write_json(writer, notification.to_json())


async def serve_daemon(settings: Any, *, mock_host: bool = False) -> int:
    """Run a daemon server for the provided settings until signalled."""
    from leapflow.daemon.service import RuntimeLeapService

    runtime_dir = settings.runtime_dir
    sock_path = get_transport().readiness_path(runtime_dir)
    service = RuntimeLeapService(settings, mock_host=mock_host, auto_start_deferred=False)
    await service.start()
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    stop_reason = [""]

    def _request_stop(reason: str = "") -> None:
        if reason and not stop_reason[0]:
            stop_reason[0] = reason
        stop_event.set()

    server = UnixRpcServer(
        service,
        sock_path=sock_path,
        runtime_dir=runtime_dir,
        turn_detach_grace_s=getattr(settings, "daemon_turn_detach_grace_s", None),
        on_shutdown=_request_stop,
    )

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop, f"signal {sig.name}")
        except NotImplementedError:
            logger.debug("daemon: signal handlers unsupported on this event loop")

    task = asyncio.create_task(server.serve_forever())
    await _wait_server_listening(server, task)
    service.start_deferred_init()
    idle_task = asyncio.create_task(
        _watch_idle_shutdown(
            server,
            stop_event,
            idle_timeout_s=_daemon_idle_timeout(),
        )
    )
    try:
        await stop_event.wait()
    finally:
        idle_task.cancel()
        try:
            await idle_task
        except asyncio.CancelledError:
            pass
        # A daemon.shutdown RPC has already announced itself (no-op here); a
        # signal still owes open streams an explanation before they close.
        await server.announce_shutdown(stop_reason[0] or "leapd stopping")
        # serve_forever itself awaits wait_closed when cancelled on Python
        # 3.12+, so accepted clients must be closed before cancelling that task.
        await server.stop()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        await service.shutdown()
        cleanup_runtime_dir(runtime_dir)
    return 0


async def _wait_server_listening(server: UnixRpcServer, task: asyncio.Task[None]) -> None:
    """Wait until the RPC server has bound its transport before background init."""
    while getattr(server, "_server", None) is None:
        if task.done():
            await task
        await asyncio.sleep(0.01)


async def _watch_idle_shutdown(
    server: UnixRpcServer,
    stop_event: asyncio.Event,
    *,
    idle_timeout_s: float,
    lease_ttl_s: float | None = None,
    poll_interval_s: float | None = None,
) -> None:
    if idle_timeout_s <= 0:
        return
    last_active = asyncio.get_running_loop().time()
    interval = poll_interval_s or min(30.0, max(1.0, idle_timeout_s / 10.0))
    max_lease_age = default_lease_ttl_s() if lease_ttl_s is None else lease_ttl_s
    while not stop_event.is_set():
        has_lease = await asyncio.to_thread(
            read_active_client_leases,
            server.runtime_dir,
            ttl_s=max_lease_age,
        )
        keepalive = getattr(server, "has_keepalive_work", None)
        if server.active_connections > 0 or has_lease or (callable(keepalive) and keepalive()):
            last_active = asyncio.get_running_loop().time()
        elif asyncio.get_running_loop().time() - last_active >= idle_timeout_s:
            logger.info("daemon: idle timeout reached; shutting down")
            await server.announce_shutdown("idle timeout")
            stop_event.set()
            return
        await asyncio.sleep(interval)


async def _write_json(writer: asyncio.StreamWriter, text: str) -> None:
    try:
        writer.write(text.encode("utf-8") + b"\n")
        await writer.drain()
    except (ConnectionResetError, BrokenPipeError) as exc:
        raise _ClientDisconnected(str(exc) or type(exc).__name__) from exc


async def _close_writer(writer: asyncio.StreamWriter) -> None:
    writer.close()
    try:
        await writer.wait_closed()
    except (BrokenPipeError, ConnectionError, OSError):
        logger.debug("daemon: client connection closed with transport error", exc_info=True)
