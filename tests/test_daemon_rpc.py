# Copyright (c) Alibaba, Inc. and its affiliates.
from __future__ import annotations

import asyncio
import contextvars
import sys
import tempfile
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import leapflow
from leapflow.daemon._transport import get_transport
from leapflow.daemon.client import DaemonClient, DaemonRpcError, DaemonUnavailableError, ensure_daemon_client
from leapflow.daemon.lifecycle import DaemonInfo
from leapflow.daemon.protocol import ErrorCode, RpcRequest, StreamChunk
from leapflow.daemon.server import UnixRpcServer


def _short_tempdir() -> str:
    """Base directory for temp runtime dirs holding ``leapd.sock`` or ``leapd.port``.

    AF_UNIX socket paths cap near 108 chars, and macOS's default TMPDIR
    (/var/folders/...) is too long, so POSIX keeps /tmp; Windows has no
    such constraint and no /tmp, so use the system temp dir.
    """
    if sys.platform == "win32":
        return tempfile.gettempdir()
    return "/tmp"


def test_settings_runtime_dir_defaults_to_profile_runtime(tmp_path) -> None:
    from conftest import make_settings

    settings = make_settings(str(tmp_path))
    assert settings.runtime_dir == tmp_path / "profiles" / "default" / "runtime"
    assert settings.daemon_max_concurrent_turns == 3
    assert settings.daemon_turn_detach_grace_s == 120.0

    override = tmp_path / "custom-runtime"
    overridden = replace(settings, runtime_dir=override)
    assert overridden.profile_dir == settings.profile_dir
    assert overridden.runtime_dir == override


class _FakeService:
    def __init__(self) -> None:
        self._client_count = lambda: 0
        self.cancelled = False

    def set_client_count_provider(self, provider) -> None:
        self._client_count = provider

    async def engine_chat(self, message: str, **kwargs: Any) -> AsyncIterator[StreamChunk]:
        yield StreamChunk(
            request_id="",
            content=f"hello {message}",
            event_type="chunk",
            metadata={"session_id": "sess-1"},
        )
        yield StreamChunk(request_id="", content="done", event_type="final")

    async def status(self) -> dict[str, Any]:
        return {"pid": 123, "active_clients": self._client_count(), "profile": "test"}

    async def engine_cancel(self) -> bool:
        self.cancelled = True
        return True


class _FailingStreamService(_FakeService):
    async def engine_chat(self, message: str, **kwargs: Any) -> AsyncIterator[StreamChunk]:
        yield StreamChunk(request_id="", content="partial", event_type="chunk")
        raise RuntimeError("stream exploded")


class _SlowFirstChunkService(_FakeService):
    def __init__(self, first_chunk_delay: float = 0.16) -> None:
        super().__init__()
        self._first_chunk_delay = first_chunk_delay

    async def engine_chat(self, message: str, **kwargs: Any) -> AsyncIterator[StreamChunk]:
        await asyncio.sleep(self._first_chunk_delay)
        yield StreamChunk(request_id="", content=f"slow {message}", event_type="chunk")
        yield StreamChunk(request_id="", content="done", event_type="final")


_TEST_ROUTE: "contextvars.ContextVar[str | None]" = contextvars.ContextVar("test_route", default=None)


class _PreviewStreamService(_FakeService):
    """A frame stream that also proves approval notifications share its socket."""

    async def hardware_preview_stream(
        self, device: str, channel: str, **kwargs: Any
    ) -> AsyncIterator[StreamChunk]:
        yield StreamChunk(
            request_id="",
            content="Approval required",
            event_type="approval_request",
            metadata={"approval": {"pending_id": "preview-approval"}},
        )
        yield StreamChunk(
            request_id="",
            content="",
            event_type="frame",
            metadata={
                "device_id": device,
                "channel_id": channel,
                "data_b64": "anBlZw==",
                "sequence": 1,
            },
        )


class _ContextVarStreamingService(_FakeService):
    """Mimics engine_chat's per-turn ContextVar routing across many yields.

    Regression fixture for the ``_dispatch_stream`` per-chunk asyncio.Task
    pattern invalidating a ContextVar set()/reset() pair spanning a
    multi-chunk stream ("was created in a different Context").
    """

    async def engine_chat(self, message: str, **kwargs: Any) -> AsyncIterator[StreamChunk]:
        token = _TEST_ROUTE.set("active")
        try:
            for i in range(5):
                # Must stay "active" on every chunk, not just the first, proving
                # the shared Context is visible across the whole stream.
                seen = _TEST_ROUTE.get()
                yield StreamChunk(request_id="", content=f"{i}:{seen}", event_type="chunk")
        finally:
            _TEST_ROUTE.reset(token)  # must not raise "different Context"


class _RequestIdCaptureService(_FakeService):
    def __init__(self) -> None:
        super().__init__()
        self.request_ids: list[str] = []

    async def engine_chat(self, message: str, **kwargs: Any) -> AsyncIterator[StreamChunk]:
        request_id = str(kwargs.get("request_id") or "")
        self.request_ids.append(request_id)
        yield StreamChunk(
            request_id=request_id,
            content=f"request {message}",
            event_type="chunk",
            metadata={"request_id": request_id},
        )
        yield StreamChunk(request_id=request_id, content="done", event_type="final")


@pytest.mark.asyncio
async def test_human_outcome_rpc_is_scoped_and_unattended_callers_do_not_wait(tmp_path):
    """Exercise real client/server/observer transport, not full daemon orchestration."""
    from leapflow.daemon.user_observation import DaemonUserOutcomeObserver
    from leapflow.domain.skill_types import UserObservationRequest, UserObservationResponse
    from test_skill_outcomes import invocation
    from leapflow.domain.events import RecordScope

    class ObservationService(_FakeService):
        def __init__(self):
            super().__init__()
            self._user_outcome_observer = DaemonUserOutcomeObserver()

        async def command_execute(self, name, args="", session_id=""):
            request = UserObservationRequest("question-" + session_id,
                invocation(invocation_id="inv-" + session_id,
                    scope=RecordScope("profile", args, session_id)), "Desired relation holds", "object-" + session_id)
            response = await self._user_outcome_observer.observe_outcome(request)
            return {"ok": True, "response": response.to_dict() if response else None}

        async def outcome_respond(self, request_id, response):
            return await self._user_outcome_observer.resolve(request_id, response)

    service = ObservationService()
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, server_task, runtime_dir = await _start_server(Path(root), service, stream_heartbeat_s=0.02)
        client = DaemonClient(get_transport().readiness_path(runtime_dir))
        captured = []

        async def answer(event):
            assert event.type == "outcome_request"
            request = UserObservationRequest.from_mapping(event.metadata["observation"])
            owner = event.metadata["request_id"]
            response = UserObservationResponse(request.request_id, request.invocation.invocation_id,
                request.invocation.scope, request.condition, request.subject, "satisfied")
            assert not (await client.outcome_respond("another-turn", response.to_dict()))["ok"]
            foreign = replace(response, scope=RecordScope("profile", "another-workspace", "other-session"))
            assert not (await client.outcome_respond(owner, foreign.to_dict()))["ok"]
            assert (await client.outcome_respond(owner, response.to_dict()))["ok"]
            assert not (await client.outcome_respond(owner, response.to_dict()))["ok"]
            captured.append(request)

        try:
            results = await asyncio.wait_for(asyncio.gather(*(
                client.command_execute("observe", str(tmp_path / workspace), session_id=session,
                    on_stream_event=answer, observe_outcomes=True)
                for workspace, session in (("work-a", "session-a"), ("work-b", "session-b"))
            )), timeout=5)
            assert {result["response"]["scope"]["session_id"] for result in results} == {"session-a", "session-b"}
            assert len({item.invocation.scope.workspace_id for item in captured}) == 2
            unattended = await asyncio.wait_for(client.command_execute("observe", "work-c", "session-c"), timeout=2)
            assert unattended["response"] is None and not service._user_outcome_observer._pending

            prompted = asyncio.Event()
            async def leave_pending(event):
                prompted.set()
                await asyncio.Event().wait()
            call = asyncio.create_task(client.command_execute("observe", "work-d", "session-d",
                on_stream_event=leave_pending, observe_outcomes=True))
            await asyncio.wait_for(prompted.wait(), timeout=2)
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)
            for _ in range(100):
                if not service._user_outcome_observer._pending:
                    break
                await asyncio.sleep(0.02)
            assert not service._user_outcome_observer._pending
        finally:
            await server.stop()
            server_task.cancel()
            await asyncio.gather(server_task, return_exceptions=True)


class _LargeCommandPayloadService(_FakeService):
    async def command_execute(self, name: str, args: str = "", session_id: str = "") -> dict[str, Any]:
        return {
            "ok": True,
            "view": "config",
            "mode": "list",
            "fields": [
                {
                    "key": f"large.config.{index}",
                    "value": "x" * 2048,
                    "type": "str",
                    "scopes": ["profile", "workspace"],
                    "hot_reload": "yes",
                    "description": "large field used to verify daemon RPC framing",
                }
                for index in range(80)
            ],
        }


async def _start_server(runtime_dir: Path, service=None, *, stream_heartbeat_s: float | None = None):
    server = UnixRpcServer(
        service or _FakeService(),
        sock_path=get_transport().readiness_path(runtime_dir),
        runtime_dir=runtime_dir,
        stream_heartbeat_s=stream_heartbeat_s,
    )
    task = asyncio.create_task(server.serve_forever())
    readiness = get_transport().readiness_path(runtime_dir)
    for _ in range(50):
        if readiness.exists():
            return server, task, runtime_dir
        await asyncio.sleep(0.02)
    task.cancel()
    raise AssertionError("server did not start")


@pytest.mark.asyncio
async def test_daemon_client_receives_stream_events() -> None:
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(Path(root) / "runtime")
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path)

        try:
            events = [event async for event in client.engine_chat("world")]
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert [(event.type, event.content) for event in events] == [
        ("chunk", "hello world"),
        ("final", "done"),
    ]
    assert events[0].metadata == {"session_id": "sess-1"}


@pytest.mark.asyncio
async def test_attach_without_a_turn_record_is_refused_not_rerun() -> None:
    """A service with no turn ledger cannot answer ``engine.attach``: refuse, never re-run."""
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(Path(root) / "runtime")
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path)

        try:
            with pytest.raises(DaemonRpcError) as info:
                _ = [event async for event in client.engine_attach("gone")]
            assert info.value.code == ErrorCode.INVALID_PARAMS
            assert not server._turns
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass


@pytest.mark.asyncio
async def test_loop_lag_watcher_names_the_rpc_that_stalled_the_loop(caplog, monkeypatch) -> None:
    """A handler that blocks the event loop freezes every client at once; the
    watcher records the stall and the RPC in flight so the culprit is named."""
    import logging

    import leapflow.daemon.server as server_module

    monkeypatch.setattr(server_module, "_LOOP_LAG_CHECK_S", 0.05)
    monkeypatch.setattr(server_module, "_LOOP_LAG_WARN_S", 0.1)

    class _LoopBlockingService(_FakeService):
        async def status(self, **kwargs: Any) -> dict[str, Any]:
            time.sleep(0.3)  # synchronous work inside an async handler
            return await super().status()

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(
            Path(root) / "runtime", service=_LoopBlockingService()
        )
        client = DaemonClient(get_transport().readiness_path(runtime_dir))
        try:
            with caplog.at_level(logging.WARNING, logger="leapflow.daemon.server"):
                # The session behind the request is what names the turn it serves.
                assert (await client.status(session_id="grasp-ablation"))["pid"] == 123
                await asyncio.sleep(0.2)
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    stalls = [record.getMessage() for record in caplog.records if "event loop stalled" in record.getMessage()]
    assert len(stalls) == 1 and "rpcs in flight: daemon.status[session=grasp-ablation]" in stalls[0]
    assert server._inflight == {}


@pytest.mark.asyncio
async def test_daemon_client_receives_preview_frames_and_approval_events() -> None:
    """Preview frames and the initial approval prompt use one persistent RPC connection."""
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(
            Path(root) / "runtime", service=_PreviewStreamService()
        )
        client = DaemonClient(get_transport().readiness_path(runtime_dir))
        approvals: list[str] = []

        try:
            frames = [
                frame
                async for frame in client.hardware_preview_stream(
                    "cam", "frame", on_stream_event=lambda event: approvals.append(event.type)
                )
            ]
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert approvals == ["approval_request"]
    assert frames == [{"device_id": "cam", "channel_id": "frame", "data_b64": "anBlZw==", "sequence": 1}]


@pytest.mark.asyncio
async def test_daemon_server_injects_rpc_request_id_into_engine_chat() -> None:
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        service = _RequestIdCaptureService()
        server, task, runtime_dir = await _start_server(Path(root) / "runtime", service=service)
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path)

        try:
            events = [event async for event in client.engine_chat("world")]
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert len(service.request_ids) == 1
    assert service.request_ids[0]
    assert events[0].metadata == {"request_id": service.request_ids[0]}


@pytest.mark.asyncio
async def test_daemon_client_receives_large_command_payload() -> None:
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(
            Path(root) / "runtime", service=_LargeCommandPayloadService()
        )
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path)

        try:
            payload = await client.command_execute("config", "list")
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert payload["ok"] is True
    assert payload["mode"] == "list"
    assert len(payload["fields"]) == 80
    assert len(payload["fields"][0]["value"]) == 2048


@pytest.mark.asyncio
async def test_runtime_service_replays_duplicate_engine_request_without_rerun() -> None:
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.engine import StreamEvent

    class FakeEngine:
        def __init__(self) -> None:
            self.calls = 0
            self._current_session_id = "session-1"

        async def run_stream(self, message: str, *, enable_thinking: bool = False, request_id: str = ""):
            self.calls += 1
            yield StreamEvent(
                type="chunk",
                content=f"{request_id}:{message}",
                metadata={"seen_request_id": request_id},
            )
            yield StreamEvent(type="final", content="done")

    class FakeContext:
        def __init__(self) -> None:
            self.settings = SimpleNamespace(llm_context_length=100)
            self.engine = FakeEngine()

        def reload_runtime_config_if_changed(self) -> bool:
            return False

    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100))
    ctx = FakeContext()
    service._ctx = ctx

    first = [chunk async for chunk in service.engine_chat("hello", request_id="req-1")]
    second = [chunk async for chunk in service.engine_chat("hello", request_id="req-1")]

    assert ctx.engine.calls == 1
    assert [chunk.content for chunk in first] == ["req-1:hello", "done"]
    assert [chunk.content for chunk in second] == ["req-1:hello", "done"]
    assert second[0].metadata["replayed_request"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", [False, True])
async def test_engine_chat_cleanup_accepts_observation_only_surface(failing: bool) -> None:
    """A UI observer without transport waiters must not mask the stream outcome."""
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.engine import StreamEvent

    class Observer:
        async def observe_outcome(self, request):
            return None

    class FakeEngine:
        _current_session_id = "session-1"

        async def run_stream(self, message: str, *, enable_thinking: bool = False, request_id: str = ""):
            yield StreamEvent(type="chunk", content="partial")
            if failing:
                raise RuntimeError("engine failed")
            yield StreamEvent(type="final", content="done")

    class FakeContext:
        def __init__(self) -> None:
            self.settings = SimpleNamespace(llm_context_length=100)
            self.engine = FakeEngine()

        def reload_runtime_config_if_changed(self) -> bool:
            return False

    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100), outcome_observer=Observer())
    service._ctx = FakeContext()

    if failing:
        with pytest.raises(RuntimeError, match="engine failed"):
            _ = [chunk async for chunk in service.engine_chat("hi", request_id="req")]
    else:
        chunks = [chunk async for chunk in service.engine_chat("hi", request_id="req")]
        assert [chunk.content for chunk in chunks] == ["partial", "done"]


@pytest.mark.asyncio
async def test_engine_chat_routes_turn_to_session_engine() -> None:
    """P3-2b: engine_chat runs the turn on the session's engine (registry route).

    A non-empty session_id is routed through the registry; an un-sessioned turn
    keeps using the base engine directly (single-session daemon unchanged).
    """
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.daemon.session_registry import SessionExecutionContext
    from leapflow.engine import StreamEvent

    class MarkEngine:
        def __init__(self, tag: str, session_id: str = "") -> None:
            self.tag = tag
            self._current_session_id = session_id

        async def run_stream(self, message: str, *, enable_thinking: bool = False, request_id: str = ""):
            yield StreamEvent(type="chunk", content=f"{self.tag}:{message}")
            yield StreamEvent(type="final", content="done")

    base = MarkEngine("BASE")
    session_engine = MarkEngine("SESSION", session_id="S1")

    class FakeContext:
        def __init__(self) -> None:
            self.settings = SimpleNamespace(llm_context_length=100)
            self.engine = base

        def reload_runtime_config_if_changed(self) -> bool:
            return False

    class FakeRegistry:
        def __init__(self) -> None:
            self.acquired: list[str] = []

        async def acquire(self, sid: str, workspace_root=None) -> SessionExecutionContext:
            self.acquired.append(sid)
            return SessionExecutionContext(sid, session_engine, Path(str(workspace_root or "/tmp")))

    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100))
    service._ctx = FakeContext()
    service._session_registry = FakeRegistry()  # pre-injected → _ensure returns it

    # Non-empty session_id → routed to the session engine.
    routed = [c async for c in service.engine_chat("hi", request_id="r1", session_id="S1")]
    assert service._session_registry.acquired == ["S1"]
    assert [c.content for c in routed if c.content] == ["SESSION:hi", "done"]

    # Un-sessioned turn (no session_id, base has none) → base engine, no route.
    unrouted = [c async for c in service.engine_chat("yo", request_id="r2")]
    assert service._session_registry.acquired == ["S1"]  # unchanged: registry not consulted
    assert [c.content for c in unrouted if c.content] == ["BASE:yo", "done"]


@pytest.mark.asyncio
async def test_engine_chat_binds_each_session_to_its_client_workspace(tmp_path) -> None:
    """A shared daemon must execute each TUI session inside that client's cwd."""
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.engine import StreamEvent

    base_workspace = tmp_path / "daemon-base"
    work_a = tmp_path / "work-a"
    work_b = tmp_path / "work-b"
    for path in (base_workspace, work_a, work_b):
        path.mkdir()

    class FakeWm:
        _max_tokens = 128

    class WorkspaceEngine:
        def __init__(self) -> None:
            from leapflow.engine.context.context_compressor import ContextCompressor

            self._settings = SimpleNamespace(workspace_root=base_workspace)
            self._wm = FakeWm()
            self._current_session_id = ""
            self._compressor = ContextCompressor()

        def _make_compression_summarize_fn(self):
            return None

        def _new_governance(self):
            return object()

        async def run_stream(self, message: str, *, enable_thinking: bool = False, request_id: str = ""):
            yield StreamEvent(type="final", content=str(self._settings.workspace_root))

    class FakeContext:
        def __init__(self) -> None:
            self.settings = SimpleNamespace(llm_context_length=100)
            self.engine = WorkspaceEngine()

        def reload_runtime_config_if_changed(self) -> bool:
            return False

    service = RuntimeLeapService(
        SimpleNamespace(
            llm_context_length=100,
            daemon_max_concurrent_turns=2,
            daemon_max_live_sessions=16,
            daemon_session_idle_ttl_s=1800.0,
        )
    )
    service._ctx = FakeContext()

    out_a = [
        c.content async for c in service.engine_chat(
            "hi", request_id="r-a", session_id="A", workspace_root=str(work_a),
        )
        if c.content
    ]
    out_b = [
        c.content async for c in service.engine_chat(
            "hi", request_id="r-b", session_id="B", workspace_root=str(work_b),
        )
        if c.content
    ]

    assert out_a == [str(work_a.resolve())]
    assert out_b == [str(work_b.resolve())]
    assert service._ctx.engine._settings.workspace_root == base_workspace
    assert service._session_registry.session_ids() == ["A", "B"]


@pytest.mark.asyncio
async def test_engine_chat_rejects_same_session_from_different_workspace(tmp_path) -> None:
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.engine import StreamEvent

    work_a = tmp_path / "work-a"
    work_b = tmp_path / "work-b"
    work_a.mkdir()
    work_b.mkdir()

    class FakeWm:
        _max_tokens = 128

    class WorkspaceEngine:
        def __init__(self) -> None:
            from leapflow.engine.context.context_compressor import ContextCompressor

            self._settings = SimpleNamespace(workspace_root=work_a)
            self._wm = FakeWm()
            self._current_session_id = ""
            self._compressor = ContextCompressor()

        def _make_compression_summarize_fn(self):
            return None

        def _new_governance(self):
            return object()

        async def run_stream(self, message: str, *, enable_thinking: bool = False, request_id: str = ""):
            yield StreamEvent(type="final", content="ok")

    class FakeContext:
        def __init__(self) -> None:
            self.settings = SimpleNamespace(llm_context_length=100)
            self.engine = WorkspaceEngine()

        def reload_runtime_config_if_changed(self) -> bool:
            return False

    service = RuntimeLeapService(
        SimpleNamespace(
            llm_context_length=100,
            daemon_max_concurrent_turns=2,
            daemon_max_live_sessions=16,
            daemon_session_idle_ttl_s=1800.0,
        )
    )
    service._ctx = FakeContext()

    first = [
        c async for c in service.engine_chat(
            "hi", request_id="r1", session_id="S", workspace_root=str(work_a),
        )
    ]
    second = [
        c async for c in service.engine_chat(
            "hi", request_id="r2", session_id="S", workspace_root=str(work_b),
        )
    ]

    assert [c.content for c in first if c.content] == ["ok"]
    assert len(second) == 1
    assert second[0].event_type == "error"
    assert second[0].metadata["workspace_mismatch"] is True
    assert second[0].metadata["expected_workspace_root"] == str(work_a.resolve())
    assert second[0].metadata["requested_workspace_root"] == str(work_b.resolve())


@pytest.mark.asyncio
async def test_engine_chat_rejects_resume_of_session_from_a_different_workspace(tmp_path) -> None:
    """P1-C: after a daemon restart the in-memory registry is empty, but a
    session's persisted origin workspace still blocks resuming it elsewhere."""
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.engine import StreamEvent

    work_a = tmp_path / "work-a"
    work_b = tmp_path / "work-b"
    work_a.mkdir()
    work_b.mkdir()

    class FakeWm:
        _max_tokens = 128

    class FakeStore:
        def get_session(self, session_id):
            # The session "S" was first created in work_a.
            if session_id == "S":
                return SimpleNamespace(cwd=str(work_a.resolve()))
            return None

    class WorkspaceEngine:
        def __init__(self) -> None:
            self._settings = SimpleNamespace(workspace_root=work_b)
            self._wm = FakeWm()
            self._current_session_id = ""
            self._conversation_store = FakeStore()

        def _new_governance(self):
            return object()

        async def run_stream(self, message: str, *, enable_thinking: bool = False, request_id: str = ""):
            yield StreamEvent(type="final", content="ok")

    class FakeContext:
        def __init__(self) -> None:
            self.settings = SimpleNamespace(llm_context_length=100)
            self.engine = WorkspaceEngine()

        def reload_runtime_config_if_changed(self) -> bool:
            return False

    service = RuntimeLeapService(
        SimpleNamespace(
            llm_context_length=100,
            daemon_max_concurrent_turns=2,
            daemon_max_live_sessions=16,
            daemon_session_idle_ttl_s=1800.0,
        )
    )
    service._ctx = FakeContext()

    # Fresh registry (as after a restart): resuming S in work_b must be rejected.
    out = [
        c async for c in service.engine_chat(
            "hi", request_id="r1", session_id="S", workspace_root=str(work_b),
        )
    ]
    assert len(out) == 1
    assert out[0].event_type == "error"
    assert out[0].metadata["workspace_mismatch"] is True
    assert out[0].metadata["expected_workspace_root"] == str(work_a.resolve())
    assert out[0].metadata["requested_workspace_root"] == str(work_b.resolve())


@pytest.mark.asyncio
async def test_runtime_service_prunes_completed_engine_request_replay_records() -> None:
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService

    settings = SimpleNamespace(
        llm_context_length=100,
        daemon_request_ledger_ttl_s=1_000_000_000_000.0,
        daemon_request_ledger_max_entries=2,
    )
    service = RuntimeLeapService(settings)
    service._engine_request_ledger = {
        "old-1": {"status": "completed", "chunks": [], "created_at": 1.0, "completed_at": 1.0},
        "old-2": {"status": "failed", "chunks": [], "created_at": 2.0, "completed_at": 2.0},
        "new-1": {"status": "completed", "chunks": [], "created_at": 3.0, "completed_at": 3.0},
        "running": {"status": "running", "chunks": [], "created_at": 0.0},
    }

    service._prune_engine_request_ledger()

    assert "running" in service._engine_request_ledger
    assert "new-1" in service._engine_request_ledger
    assert len(service._engine_request_ledger) <= 2


@pytest.mark.asyncio
async def test_runtime_service_default_admission_capacity_is_three(tmp_path) -> None:
    from conftest import make_settings
    from leapflow.daemon.service import RuntimeLeapService

    service = RuntimeLeapService(make_settings(str(tmp_path)), mock_host=True)
    status = await service.status()

    assert service._turn_admission.max_concurrent == 3
    assert status["turn_admission"]["max_concurrent"] == 3
    assert status["turn_admission"]["active"] == 0
    assert status["turn_admission"]["waiting"] == 0


@pytest.mark.asyncio
async def test_runtime_service_status_reports_own_build_staleness(tmp_path, monkeypatch) -> None:
    """status() must self-report whether this daemon process (captured once at
    __init__) still matches the source tree, so a stale long-lived leapd is
    diagnosable from 'leap daemon status' instead of looking like a bug.
    """
    from conftest import make_settings
    import leapflow.daemon.service as service_module

    service = service_module.RuntimeLeapService(make_settings(str(tmp_path)), mock_host=True)
    captured_pid = service._build_info.pid
    monkeypatch.setattr(service_module, "is_stale", lambda info: True)
    # status() itself is a non-blocking cache read (see
    # test_daemon_event_loop_blocking.py); force one deterministic refresh so
    # this assertion does not race the background task current() schedules.
    await service._build_staleness.refresh(service_module.is_stale)

    status = await service.status()

    assert status["build"]["pid"] == captured_pid
    assert status["build"]["version"]
    assert status["build"]["stale"] is True


@pytest.mark.asyncio
async def test_engine_chat_emits_queued_status_when_busy() -> None:
    """When the daemon is at capacity (all turn slots busy), a waiting client
    gets an immediate 'queued' status instead of a silent hang."""
    from types import SimpleNamespace
    from leapflow.daemon.service import RuntimeLeapService

    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100))
    service._active_engine_request_id = "busy-req"
    # Drain all turn-admission slots to simulate the daemon at capacity.
    async with service._turn_admission.exclusive():
        agen = service.engine_chat("who are you", request_id="req-2")
        first = await agen.__anext__()
        assert first.event_type == "status"
        assert first.metadata.get("queued") is True
        assert first.metadata.get("active_request_id") == "busy-req"
        assert first.metadata["turn_admission"]["max_concurrent"] == 3
        assert first.metadata["turn_admission"]["waiting"] == 1
        assert "daemon.max_concurrent_turns" in first.content
        assert "leap daemon restart" in first.content
        await agen.aclose()  # generator is paused awaiting a slot; clean it up


@pytest.mark.asyncio
async def test_engine_chat_explicit_n1_queues_second_turn() -> None:
    """Explicit serialized fallback (N=1) still produces visible daemon-slot queueing."""
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService

    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100, daemon_max_concurrent_turns=1))
    service._active_engine_request_id = "busy-req"
    async with service._turn_admission.exclusive():
        agen = service.engine_chat("queued", request_id="req-n1")
        first = await agen.__anext__()
        assert first.metadata.get("queued") is True
        assert first.metadata["turn_admission"]["max_concurrent"] == 1
        assert "(0/1)" in first.content
        await agen.aclose()


@pytest.mark.asyncio
async def test_engine_chat_no_queued_status_when_idle() -> None:
    from types import SimpleNamespace
    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.engine import StreamEvent

    class FakeEngine:
        _current_session_id = "s1"

        async def run_stream(self, message: str, *, enable_thinking: bool = False, request_id: str = ""):
            yield StreamEvent(type="final", content="ok")

    class FakeContext:
        def __init__(self) -> None:
            self.settings = SimpleNamespace(llm_context_length=100)
            self.engine = FakeEngine()

        def reload_runtime_config_if_changed(self) -> bool:
            return False

    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100))
    service._ctx = FakeContext()
    chunks = [chunk async for chunk in service.engine_chat("hi", request_id="req-idle")]
    assert chunks  # produced output
    assert not any(chunk.metadata.get("queued") for chunk in chunks)  # no queued status when idle


@pytest.mark.asyncio
async def test_daemon_client_can_cancel_engine_turn() -> None:
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        service = _FakeService()
        server, task, runtime_dir = await _start_server(Path(root) / "runtime", service=service)
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path)

        try:
            cancelled = await client.engine_cancel()
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert cancelled is True
    assert service.cancelled is True


@pytest.mark.asyncio
async def test_daemon_client_stream_heartbeat_prevents_idle_timeout() -> None:
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(
            Path(root) / "runtime",
            service=_SlowFirstChunkService(first_chunk_delay=0.6),
            stream_heartbeat_s=0.1,
        )
        socket_path = get_transport().readiness_path(runtime_dir)
        # The read timeout must stay smaller than the first-chunk delay (so an
        # idle stream would die) but large enough that slow CI dispatch latency
        # cannot starve the first heartbeat; 0.3s keeps both invariants.
        client = DaemonClient(socket_path, timeout_s=0.3)

        try:
            events = [event async for event in client.engine_chat("world")]
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    heartbeat_events = [event for event in events if event.metadata == {"heartbeat": True}]
    assert heartbeat_events
    assert [(event.type, event.content) for event in events[-2:]] == [
        ("chunk", "slow world"),
        ("final", "done"),
    ]


class _FrozenLoopService(_FakeService):
    """Blocks the daemon's event loop before the first chunk, so no heartbeat
    can go out either — what a synchronous handler inside the loop looks like."""

    def __init__(self, freeze_s: float = 0.8) -> None:
        super().__init__()
        self._freeze_s = freeze_s

    async def engine_chat(self, message: str, **kwargs: Any) -> AsyncIterator[StreamChunk]:
        time.sleep(self._freeze_s)
        yield StreamChunk(request_id="", content=f"late {message}", event_type="chunk")
        yield StreamChunk(request_id="", content="done", event_type="final")


@pytest.mark.asyncio
@pytest.mark.parametrize("patience_s, recovers", [(2.0, True), (0.0, False)])
async def test_chat_stream_waits_out_a_silent_daemon_instead_of_dropping_the_turn(patience_s, recovers) -> None:
    """Closing the socket on a read timeout cancels the turn on the daemon; the
    chat stream keeps the socket open for its patience window and says so."""
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(
            Path(root) / "runtime", service=_FrozenLoopService(0.8), stream_heartbeat_s=0.1,
        )
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path, timeout_s=0.3, stream_patience_s=patience_s)

        try:
            if recovers:
                events = [event async for event in client.engine_chat("world")]
            else:
                with pytest.raises(DaemonUnavailableError):
                    [event async for event in client.engine_chat("world")]
                events = []
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    if recovers:
        real = [event for event in events if event.metadata != {"heartbeat": True}]
        assert [event.content for event in real] == [real[0].content, "late world", "done"]
        assert real[0].type == "status" and real[0].metadata.get("stalled") is True
        assert "leapd has been silent" in real[0].content


class _SlowCommandService(_FakeService):
    """Simulates a long-running command handler exceeding client read timeout."""

    def __init__(self, delay: float = 0.6) -> None:
        super().__init__()
        self._delay = delay

    async def command_execute(self, name: str, args: str = "", session_id: str = "") -> dict[str, Any]:
        await asyncio.sleep(self._delay)
        return {"ok": True, "message": f"Executed {name} after delay", "plugin_id": "test"}


class _ApprovalCommandService(_FakeService):
    """Command service that requests approval through the daemon route."""

    def __init__(self) -> None:
        super().__init__()
        from leapflow.daemon.approval_coordinator import ApprovalCoordinator

        self._approval_coordinator = ApprovalCoordinator()

    async def command_execute(self, name: str, args: str = "", session_id: str = "") -> dict[str, Any]:
        from leapflow.daemon.approval_route import approval_route
        from leapflow.security.approval import ApprovalRequest

        decision = await self._approval_coordinator.request_approval(
            ApprovalRequest(
                category="plugin_management",
                detail=f"{name} {args}".strip(),
                display={"title": "Plugin approval", "summary": args},
            ),
            approval_route.get(),
        )
        return {"ok": decision.startswith("allow"), "decision": decision}

    async def approval_resolve(self, pending_id: str, decision: str, reason: str = "") -> dict[str, Any]:
        return await self._approval_coordinator.resolve(pending_id, decision, reason)


@pytest.mark.asyncio
async def test_daemon_rpc_heartbeat_keeps_long_running_command_alive() -> None:
    """Non-streaming RPC must survive when handler exceeds client read timeout.

    The server sends heartbeat notifications during the await, which the
    client's request() loop skips, resetting its per-read deadline each time.
    Without this, /plugin generate times out after 30s in daemon mode.
    """
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(
            Path(root) / "runtime",
            service=_SlowCommandService(delay=0.6),
            stream_heartbeat_s=0.1,
        )
        socket_path = get_transport().readiness_path(runtime_dir)
        # Client timeout (0.3s) is shorter than handler delay (0.6s) but
        # longer than heartbeat interval (0.1s). Without heartbeat support
        # in request(), this would raise DaemonUnavailableError.
        client = DaemonClient(socket_path, timeout_s=0.3)

        try:
            payload = await client.command_execute("plugin generate", "test desc")
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert payload["ok"] is True
    assert payload["message"] == "Executed plugin generate after delay"


@pytest.mark.asyncio
async def test_command_execute_fast_path_does_not_wait_for_approval_heartbeat() -> None:
    """A no-approval command must not wait for the heartbeat interval."""
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(
            Path(root) / "runtime",
            service=_SlowCommandService(delay=0.01),
            stream_heartbeat_s=5.0,
        )
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path, timeout_s=2.0)

        try:
            started = time.monotonic()
            payload = await client.command_execute("plugin status", "text_utils")
            elapsed = time.monotonic() - started
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert payload["ok"] is True
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_command_execute_routes_approval_request_to_client_callback() -> None:
    """Non-streaming command RPCs can still drive the native approval flow."""
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        service = _ApprovalCommandService()
        server, task, runtime_dir = await _start_server(Path(root) / "runtime", service=service)
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path)
        seen: list[str] = []

        async def on_event(event) -> None:
            if event.type != "approval_request":
                return
            approval = (event.metadata or {}).get("approval") or {}
            pending_id = str(approval.get("pending_id") or "")
            seen.append(pending_id)
            await client.approval_resolve(pending_id, "allow_once")

        try:
            payload = await client.command_execute(
                "plugin reload",
                "demo_plugin",
                on_stream_event=on_event,
            )
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert seen
    assert payload == {"ok": True, "decision": "allow_once"}


@pytest.mark.asyncio
async def test_dispatch_stream_keeps_contextvar_token_valid_across_chunks() -> None:
    """Regression: per-chunk asyncio.create_task() must not invalidate a
    ContextVar set()/reset() pair spanning a multi-chunk stream (previously
    raised ValueError: ... was created in a different Context).
    """
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(
            Path(root) / "runtime", service=_ContextVarStreamingService(),
        )
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path)
        events = []
        try:
            async for event in client.engine_chat("hi"):
                events.append(event)
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert [e.content for e in events] == [f"{i}:active" for i in range(5)]


@pytest.mark.asyncio
async def test_client_lease_blocks_daemon_idle_shutdown(tmp_path) -> None:
    from leapflow.daemon.lease import ClientLease, read_active_client_leases
    from leapflow.daemon.server import _watch_idle_shutdown

    class IdleServer:
        active_connections = 0

        def __init__(self, runtime_dir: Path) -> None:
            self.runtime_dir = runtime_dir
            self.reason = ""

        async def announce_shutdown(self, reason: str) -> int:
            self.reason = reason
            return 0

    runtime_dir = tmp_path / "runtime"
    lease = ClientLease(runtime_dir, kind="tui", session_id="sess-live", touch_interval_s=1.0)
    await lease.start()
    stop_event = asyncio.Event()
    server = IdleServer(runtime_dir)
    task = asyncio.create_task(
        _watch_idle_shutdown(
            server,
            stop_event,
            idle_timeout_s=0.03,
            lease_ttl_s=1.0,
            poll_interval_s=0.01,
        )
    )
    try:
        await asyncio.sleep(0.08)
        assert not stop_event.is_set()
        snapshots = read_active_client_leases(runtime_dir, ttl_s=1.0)
        assert [(item.kind, item.session_id, item.state) for item in snapshots] == [
            ("tui", "sess-live", "idle")
        ]

        await lease.stop()
        await asyncio.wait_for(stop_event.wait(), timeout=0.2)
        assert server.reason == "idle timeout"
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


def test_client_lease_snapshot_exposes_cwd(tmp_path) -> None:
    """P1-B: the lease records the client's cwd so status can show its workspace."""
    import os

    from leapflow.daemon.lease import ClientLease, read_active_client_leases

    async def scenario():
        runtime_dir = tmp_path / "runtime"
        lease = ClientLease(runtime_dir, kind="tui", session_id="sess-cwd")
        await lease.start()
        try:
            return read_active_client_leases(runtime_dir, ttl_s=60.0)
        finally:
            await lease.stop()

    snaps = asyncio.run(scenario())
    assert len(snaps) == 1
    assert snaps[0].cwd == os.getcwd()
    assert snaps[0].session_id == "sess-cwd"


def test_status_client_summaries_include_workspace(tmp_path) -> None:
    """P1-B: status exposes per-client workspace for shared-daemon observability."""
    from types import SimpleNamespace

    from leapflow.daemon.lease import ClientLeaseSnapshot
    from leapflow.daemon.service import RuntimeLeapService

    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100))
    service._client_leases = lambda: [
        ClientLeaseSnapshot(
            client_id="c1", pid=111, kind="tui", state="busy",
            session_id="sess-A", started_at=0.0, last_seen_at=0.0,
            path=tmp_path / "c1.json", cwd="/work/a",
        ),
        ClientLeaseSnapshot(
            client_id="c2", pid=222, kind="tui", state="idle",
            session_id="sess-B", started_at=0.0, last_seen_at=0.0,
            path=tmp_path / "c2.json", cwd="/work/b",
        ),
    ]
    summaries = service._client_lease_summaries()
    assert [(s["session_id"], s["workspace_root"], s["state"]) for s in summaries] == [
        ("sess-A", "/work/a", "busy"),
        ("sess-B", "/work/b", "idle"),
    ]


@pytest.mark.asyncio
async def test_runtime_service_streams_pending_approval_and_resolves(tmp_path) -> None:
    from conftest import make_settings
    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.engine import StreamEvent
    from leapflow.security.actions import ActionDescriptor
    from leapflow.security.approval import ApprovalRequest

    service = RuntimeLeapService(make_settings(str(tmp_path)), mock_host=True)

    class ApprovalEngine:
        context_token_count = 0
        _current_session_id = "sess-approval"

        async def run_stream(self, message: str, *, enable_thinking: bool = False):
            request = ApprovalRequest(
                category="shell.command",
                detail="python << 'EOF'\nprint('ok')\nEOF",
                action=ActionDescriptor.shell("python << 'EOF'\nprint('ok')\nEOF"),
            )
            decision = await service._request_approval(request)
            yield StreamEvent(type="final", content=f"decision={decision}")

    class FakeContext:
        def __init__(self) -> None:
            self.engine = ApprovalEngine()

        def reload_runtime_config_if_changed(self) -> bool:
            return False

    service._ctx = FakeContext()
    stream = service.engine_chat("needs approval")
    try:
        approval_event = await anext(stream)
        payload = (approval_event.metadata or {}).get("approval")

        assert approval_event.event_type == "approval_request"
        assert isinstance(payload, dict)
        assert payload["pending_id"]
        assert (approval_event.metadata or {}).get("request_id")
        assert payload.get("request_id") == (approval_event.metadata or {}).get("request_id")
        status = await service.approval_status()
        assert len(status["pending"]) == 1

        resolved = await service.approval_resolve(payload["pending_id"], "definitely_not_valid")
        final = await anext(stream)
    finally:
        await stream.aclose()

    assert resolved["ok"] is True
    assert resolved["pending_id"] == payload["pending_id"]
    assert resolved["decision"] == "deny"
    assert final.event_type == "final"
    assert final.content == "decision=deny"
    assert final.metadata["session_id"] == "sess-approval"
    assert await service.approval_status() == {"pending": []}


@pytest.mark.asyncio
async def test_concurrent_approvals_route_to_their_own_queues() -> None:
    """P3-3: two turns requesting approval concurrently each receive their prompt
    on their own queue (ContextVar isolation) and resolve independently."""
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService, _approval_route
    from leapflow.security.actions import ActionDescriptor
    from leapflow.security.approval import ApprovalRequest

    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100))

    async def turn(queue, rid):
        token = _approval_route.set((queue, rid))
        try:
            req = ApprovalRequest(
                category="shell.command", detail=rid, action=ActionDescriptor.shell(rid)
            )
            return await service._request_approval(req)
        finally:
            _approval_route.reset(token)

    qA: asyncio.Queue = asyncio.Queue()
    qB: asyncio.Queue = asyncio.Queue()
    tA = asyncio.create_task(turn(qA, "reqA"))
    tB = asyncio.create_task(turn(qB, "reqB"))

    promptA = await asyncio.wait_for(qA.get(), 1.0)
    promptB = await asyncio.wait_for(qB.get(), 1.0)
    # Each prompt landed on its own queue with its own request_id (no cross-delivery).
    assert promptA.metadata["request_id"] == "reqA"
    assert promptB.metadata["request_id"] == "reqB"
    assert qA.empty() and qB.empty()

    await service.approval_resolve(promptA.metadata["approval"]["pending_id"], "allow")
    await service.approval_resolve(promptB.metadata["approval"]["pending_id"], "deny")
    assert await asyncio.wait_for(tA, 1.0) == "allow"
    assert await asyncio.wait_for(tB, 1.0) == "deny"


@pytest.mark.asyncio
async def test_engine_cancel_targets_active_turn_engines() -> None:
    """P3-3: cancel targets the running turn's own engine, by request_id or all."""
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService

    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100))

    class CancelEngine:
        def __init__(self) -> None:
            self.cancelled = 0

        def cancel(self) -> None:
            self.cancelled += 1

    eng_a, eng_b = CancelEngine(), CancelEngine()
    service._active_engines = {"reqA": eng_a, "reqB": eng_b}

    # Targeted cancel hits only that request's engine.
    assert await service.engine_cancel("reqA") is True
    assert eng_a.cancelled == 1 and eng_b.cancelled == 0

    # Untargeted cancel hits all active turns.
    assert await service.engine_cancel() is True
    assert eng_a.cancelled == 2 and eng_b.cancelled == 1


@pytest.mark.asyncio
async def test_concurrent_sessions_run_in_parallel_when_admission_allows() -> None:
    """P3-4: with daemon.max_concurrent_turns=2, two sessions' turns run in
    parallel. Each engine only completes once the other turn has also started,
    so a serialized daemon (N=1) would time out — proving real concurrency."""
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.daemon.session_registry import SessionExecutionContext
    from leapflow.engine import StreamEvent

    started = {"A": asyncio.Event(), "B": asyncio.Event()}

    class ConcEngine:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self._current_session_id = tag

        async def run_stream(self, message: str, *, enable_thinking: bool = False, request_id: str = ""):
            started[self.tag].set()
            other = "B" if self.tag == "A" else "A"
            await asyncio.wait_for(started[other].wait(), 1.0)  # requires both to be running
            yield StreamEvent(type="final", content=f"{self.tag}:done")

    engines = {"A": ConcEngine("A"), "B": ConcEngine("B")}

    class FakeRegistry:
        async def acquire(self, sid: str, workspace_root=None) -> SessionExecutionContext:
            return SessionExecutionContext(sid, engines[sid], Path(str(workspace_root or "/tmp")))

    class FakeContext:
        def __init__(self) -> None:
            self.settings = SimpleNamespace(llm_context_length=100)
            self.engine = engines["A"]

        def reload_runtime_config_if_changed(self) -> bool:
            return False

    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100, daemon_max_concurrent_turns=2))
    service._ctx = FakeContext()
    service._session_registry = FakeRegistry()

    async def run(sid: str, rid: str) -> list[str]:
        return [c.content async for c in service.engine_chat("hi", request_id=rid, session_id=sid) if c.content]

    out_a, out_b = await asyncio.wait_for(asyncio.gather(run("A", "rA"), run("B", "rB")), 3.0)
    assert out_a == ["A:done"] and out_b == ["B:done"]


@pytest.mark.asyncio
async def test_two_daemon_clients_stream_concurrently_through_dispatch_stream() -> None:
    """End-to-end (real UnixRpcServer socket + real _dispatch_stream) proof that
    two concurrently-streaming sessions -- the exact path two live TUI instances
    take -- survive _dispatch_stream's per-chunk asyncio.create_task pattern:
    neither stream crashes with "was created in a different Context", each
    session's mid-stream approval request routes to its own client only, and
    the turns genuinely overlap (proving real concurrency, not serialization
    that happens to look fine).

    test_concurrent_approvals_route_to_their_own_queues and
    test_concurrent_sessions_run_in_parallel_when_admission_allows both
    exercise the service layer directly (engine_chat consumed by a plain
    ``async for``) and never drive it through _dispatch_stream's per-chunk
    asyncio.create_task(anext(stream)) recreation -- the exact mechanism that
    broke leapd_approval_route. This test closes that coverage gap.
    """
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.daemon.session_registry import SessionExecutionContext
    from leapflow.engine import StreamEvent
    from leapflow.security.actions import ActionDescriptor
    from leapflow.security.approval import ApprovalRequest

    started = {"A": asyncio.Event(), "B": asyncio.Event()}

    class ConcApprovalEngine:
        """Yields multiple chunks and raises a mid-stream approval request, so
        _dispatch_stream must recreate several per-chunk tasks while the
        approval route stays valid on every one of them."""

        def __init__(self, tag: str, service: RuntimeLeapService) -> None:
            self.tag = tag
            self._current_session_id = tag
            self._service = service

        async def run_stream(self, message: str, *, enable_thinking: bool = False, request_id: str = ""):
            yield StreamEvent(type="chunk", content=f"{self.tag}:start")
            started[self.tag].set()
            other = "B" if self.tag == "A" else "A"
            # Both turns must be in flight at once -- proves real overlap, not
            # accidental serialization that happens to dodge the bug.
            await asyncio.wait_for(started[other].wait(), 2.0)
            decision = await self._service._request_approval(
                ApprovalRequest(
                    category="shell.command", detail=self.tag,
                    action=ActionDescriptor.shell(f"echo {self.tag}"),
                )
            )
            yield StreamEvent(type="chunk", content=f"{self.tag}:approval={decision}")
            yield StreamEvent(type="final", content=f"{self.tag}:done")

    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100, daemon_max_concurrent_turns=2))
    engines = {"A": ConcApprovalEngine("A", service), "B": ConcApprovalEngine("B", service)}

    class FakeRegistry:
        async def acquire(self, sid: str, workspace_root=None) -> SessionExecutionContext:
            return SessionExecutionContext(sid, engines[sid], Path(str(workspace_root or "/tmp")))

    class FakeContext:
        def __init__(self) -> None:
            self.settings = SimpleNamespace(llm_context_length=100)
            self.engine = engines["A"]

        def reload_runtime_config_if_changed(self) -> bool:
            return False

    service._ctx = FakeContext()
    service._session_registry = FakeRegistry()

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(Path(root) / "runtime", service=service)

        async def consume(session_id: str, decision: str) -> list[str]:
            socket_path = get_transport().readiness_path(runtime_dir)
            client = DaemonClient(socket_path)
            contents: list[str] = []
            async for event in client.engine_chat("hi", session_id=session_id):
                if event.type == "approval_request":
                    pending_id = event.metadata["approval"]["pending_id"]
                    await service.approval_resolve(pending_id, decision)
                    continue
                contents.append(event.content)
            return contents

        try:
            out_a, out_b = await asyncio.wait_for(
                asyncio.gather(consume("A", "allow"), consume("B", "deny")), 5.0,
            )
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    # Each stream saw only its own chunks, in order, with its own approval
    # decision (no crash, no cross-session approval leakage); both are only
    # reachable at all if the mutual wait above succeeded, which requires true
    # concurrent overlap rather than accidental serialization.
    assert out_a == ["A:start", "A:approval=allow", "A:done"]
    assert out_b == ["B:start", "B:approval=deny", "B:done"]


@pytest.mark.asyncio
async def test_four_daemon_clients_run_and_fifth_queues_through_dispatch_stream() -> None:
    """N=4 advanced-capacity proof: four distinct sessions run concurrently
    through the real socket/_dispatch_stream path; a fifth receives a visible
    daemon-slot queued status with admission metrics, then starts once a slot
    frees. This covers the 4/5-TUI workflow without making 4/5 the default.
    """
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.daemon.session_registry import SessionExecutionContext
    from leapflow.engine import StreamEvent

    running_tags = {"A", "B", "C", "D"}
    started: set[str] = set()
    all_four_started = asyncio.Event()
    release = asyncio.Event()
    queued_seen = asyncio.Event()

    class HoldEngine:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self._current_session_id = tag

        async def run_stream(self, message: str, *, enable_thinking: bool = False, request_id: str = ""):
            yield StreamEvent(type="chunk", content=f"{self.tag}:start")
            if self.tag in running_tags:
                started.add(self.tag)
                if started == running_tags:
                    all_four_started.set()
                await release.wait()
            yield StreamEvent(type="final", content=f"{self.tag}:done")

    engines = {tag: HoldEngine(tag) for tag in ["A", "B", "C", "D", "E"]}

    class FakeRegistry:
        async def acquire(self, sid: str, workspace_root=None) -> SessionExecutionContext:
            return SessionExecutionContext(sid, engines[sid], Path(str(workspace_root or "/tmp")))

    class FakeContext:
        def __init__(self) -> None:
            self.settings = SimpleNamespace(llm_context_length=100)
            self.engine = engines["A"]

        def reload_runtime_config_if_changed(self) -> bool:
            return False

    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100, daemon_max_concurrent_turns=4))
    service._ctx = FakeContext()
    service._session_registry = FakeRegistry()

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(Path(root) / "runtime", service=service)

        async def consume(session_id: str) -> list[tuple[str, str, dict[str, Any]]]:
            socket_path = get_transport().readiness_path(runtime_dir)
            client = DaemonClient(socket_path)
            events: list[tuple[str, str, dict[str, Any]]] = []
            async for event in client.engine_chat("hi", session_id=session_id):
                metadata = dict(event.metadata or {})
                if metadata.get("queued"):
                    queued_seen.set()
                events.append((event.type, event.content, metadata))
            return events

        task_e: asyncio.Task[list[tuple[str, str, dict[str, Any]]]] | None = None
        tasks = [asyncio.create_task(consume(tag)) for tag in ["A", "B", "C", "D"]]
        try:
            await asyncio.wait_for(all_four_started.wait(), 2.0)
            task_e = asyncio.create_task(consume("E"))
            await asyncio.wait_for(queued_seen.wait(), 2.0)
            release.set()
            out_a, out_b, out_c, out_d, out_e = await asyncio.wait_for(
                asyncio.gather(*tasks, task_e), 5.0,
            )
        finally:
            for pending in [*tasks, *([task_e] if task_e is not None else [])]:
                if not pending.done():
                    pending.cancel()
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert [item[1] for item in out_a] == ["A:start", "A:done"]
    assert [item[1] for item in out_b] == ["B:start", "B:done"]
    assert [item[1] for item in out_c] == ["C:start", "C:done"]
    assert [item[1] for item in out_d] == ["D:start", "D:done"]
    queued_event = out_e[0]
    assert queued_event[0] == "status"
    assert queued_event[2]["queued"] is True
    assert queued_event[2]["turn_admission"]["max_concurrent"] == 4
    assert queued_event[2]["turn_admission"]["active"] == 4
    assert queued_event[2]["turn_admission"]["waiting"] == 1
    assert [item[1] for item in out_e[1:]] == ["E:start", "E:done"]


@pytest.mark.asyncio
async def test_client_engine_chat_forwards_session_id(monkeypatch) -> None:
    """P3-4 activation: the client forwards session_id in the RPC params when set,
    and omits it when empty (so the daemon routes the turn to the right session)."""
    import json as _json
    from pathlib import Path

    from leapflow.daemon import client as client_mod
    from leapflow.daemon.client import DaemonClient

    captured: dict = {}

    class _FakeWriter:
        pass

    async def fake_open(self):
        return (object(), _FakeWriter())

    async def fake_send(writer, text):
        captured["req"] = _json.loads(text)

    async def fake_read(self, reader):
        return {"id": captured["req"]["id"]}  # matches request id, no error → loop breaks

    async def fake_close(writer):
        return None

    monkeypatch.setattr(DaemonClient, "_open", fake_open)
    monkeypatch.setattr(DaemonClient, "_read_payload", fake_read)
    monkeypatch.setattr(client_mod, "_send", fake_send)
    monkeypatch.setattr(client_mod, "_close_writer", fake_close)

    client = DaemonClient(Path("/tmp/leapd-test.sock"))

    _ = [e async for e in client.engine_chat(
        "hi",
        session_id="sess-X",
        workspace_root="/tmp/work-X",
    )]
    assert captured["req"]["params"]["session_id"] == "sess-X"
    assert captured["req"]["params"]["workspace_root"] == "/tmp/work-X"
    assert captured["req"]["params"]["message"] == "hi"

    captured.clear()
    _ = [e async for e in client.engine_chat("hi")]
    assert "session_id" not in captured["req"]["params"]  # omitted when empty


@pytest.mark.asyncio
async def test_engine_chat_binds_engine_to_routed_session() -> None:
    """P3 activation: a routed turn binds its engine to the routed session_id so
    routing key, engine session, persistence and metadata stay consistent (e.g.
    a fresh client-owned id claiming the primary/base engine)."""
    from types import SimpleNamespace

    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.daemon.session_registry import SessionExecutionContext
    from leapflow.engine import StreamEvent

    class MarkEngine:
        def __init__(self) -> None:
            self._current_session_id = ""  # unbound

        async def run_stream(self, message: str, *, enable_thinking: bool = False, request_id: str = ""):
            yield StreamEvent(type="final", content="ok")

    session_engine = MarkEngine()

    class FakeContext:
        def __init__(self) -> None:
            self.settings = SimpleNamespace(llm_context_length=100)
            self.engine = MarkEngine()

        def reload_runtime_config_if_changed(self) -> bool:
            return False

    class FakeRegistry:
        async def acquire(self, sid: str, workspace_root=None) -> SessionExecutionContext:
            return SessionExecutionContext(sid, session_engine, Path(str(workspace_root or "/tmp")))

    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100))
    service._ctx = FakeContext()
    service._session_registry = FakeRegistry()

    _ = [c async for c in service.engine_chat("hi", request_id="r", session_id="S9")]
    assert session_engine._current_session_id == "S9"  # bound to the routed session


@pytest.mark.asyncio
async def test_daemon_shutdown_rpc_triggers_server_stop() -> None:
    class ShutdownService(_FakeService):
        def __init__(self) -> None:
            super().__init__()
            self.shutdown_called = False

        async def shutdown(self) -> None:
            self.shutdown_called = True

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        runtime_dir = Path(root) / "runtime"
        service = ShutdownService()
        shutdown_event = asyncio.Event()
        server = UnixRpcServer(
            service,
            sock_path=get_transport().readiness_path(runtime_dir),
            runtime_dir=runtime_dir,
            on_shutdown=shutdown_event.set,
        )
        task = asyncio.create_task(server.serve_forever())
        readiness = get_transport().readiness_path(runtime_dir)
        for _ in range(50):
            if readiness.exists():
                break
            await asyncio.sleep(0.02)
        else:
            task.cancel()
            raise AssertionError("server did not start")
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path)
        try:
            await client.shutdown()
            await asyncio.wait_for(shutdown_event.wait(), timeout=1.0)
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert service.shutdown_called is True


@pytest.mark.asyncio
async def test_shutdown_reason_reaches_two_workspaces_with_same_rpc_id() -> None:
    from leapflow.daemon.client import DaemonShutdownError
    from leapflow.daemon.service import RuntimeLeapService
    from types import SimpleNamespace

    class WaitingService(_FakeService):
        def set_shutdown_notifier(self, notifier) -> None:
            self.notifier = notifier

        async def shutdown(self, *, reason="leapd stopping", requested_by=None) -> None:
            # Exercise the real shutdown contract without starting hardware or storage.
            runtime = RuntimeLeapService(SimpleNamespace())
            runtime.set_shutdown_notifier(self.notifier)
            await runtime.shutdown(reason=reason, requested_by=requested_by)

        async def engine_chat(self, message: str, **kwargs: Any) -> AsyncIterator[StreamChunk]:
            yield StreamChunk(request_id="", content=kwargs["workspace_root"],
                              metadata={"session_id": kwargs["session_id"]})
            await asyncio.Event().wait()

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(Path(root) / "runtime", WaitingService())
        client = DaemonClient(get_transport().readiness_path(runtime_dir))
        streams = [client.engine_chat("wait", session_id=f"s{i}", workspace_root=f"/tmp/w{i}",
                                     request_id="same-id") for i in range(2)]
        try:
            first = await asyncio.gather(*(anext(stream) for stream in streams))
            assert [event.content for event in first] == ["/tmp/w0", "/tmp/w1"]
            assert [event.metadata["session_id"] for event in first] == ["s0", "s1"]
            with pytest.raises(DaemonRpcError):
                await client.request("daemon.shutdown", {"unknown_argument": True})
            assert not server._shutdown_announced
            assert len(server._streams) == 2
            await client.shutdown(reason="leap daemon restart", requested_by={"pid": 4242, "command": "leap daemon restart"})
            results = await asyncio.gather(*(anext(stream) for stream in streams), return_exceptions=True)
            for result in results:
                assert isinstance(result, DaemonShutdownError)
                assert result.reason == "leap daemon restart"
                assert result.requested_by_pid == 4242
                assert result.active_turns == 2
                assert "leap daemon restart" in result.describe()
            assert await server.announce_shutdown("repeat") == 0
        finally:
            await asyncio.gather(*(stream.aclose() for stream in streams))
            task.cancel()
            await server.stop()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_daemon_shutdown_stops_server_when_caller_hung_up_before_reply() -> None:
    """A restart client that timed out must not leave leapd serving with torn-down services."""

    class ShutdownService(_FakeService):
        async def shutdown(self) -> None:
            return None

    class GoneWriter:
        def write(self, data: bytes) -> None:
            pass

        async def drain(self) -> None:
            raise ConnectionResetError("Connection lost")

    stopped = asyncio.Event()
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        runtime_dir = Path(root) / "runtime"
        server = UnixRpcServer(
            ShutdownService(),
            sock_path=get_transport().readiness_path(runtime_dir),
            runtime_dir=runtime_dir,
            on_shutdown=stopped.set,
        )
        request = RpcRequest(id="r1", method="daemon.shutdown", params={})
        with pytest.raises(ConnectionResetError):
            await server._dispatch(request, GoneWriter())  # type: ignore[arg-type]

    assert stopped.is_set()


class _CountingGoneWriter:
    """A socket whose peer hung up: writes are buffered, the flush finds the reset."""

    def __init__(self) -> None:
        self.writes: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.writes.append(data)

    async def drain(self) -> None:
        raise ConnectionResetError("Connection lost")

    def close(self) -> None:
        pass

    async def wait_closed(self) -> None:
        raise BrokenPipeError(32, "Broken pipe")


@pytest.mark.asyncio
async def test_a_viewer_closing_a_finished_preview_ends_the_connection_quietly(caplog) -> None:
    """Closing a preview tab is routine, not a request failure.

    The completion notice used to be written outside the stream's disconnect handling,
    so each closed tab logged a request failure, wrote that failure to the same dead
    socket, and surfaced as an unhandled exception in the connection callback.
    """
    import logging

    class PreviewService(_FakeService):
        async def hardware_preview_stream(self, **kwargs: Any) -> AsyncIterator[StreamChunk]:
            return
            yield  # pragma: no cover - makes this an async generator

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        runtime_dir = Path(root) / "runtime"
        server = UnixRpcServer(
            PreviewService(),
            sock_path=get_transport().readiness_path(runtime_dir),
            runtime_dir=runtime_dir,
        )
        reader = asyncio.StreamReader()
        reader.feed_data(b'{"jsonrpc": "2.0", "id": "p1", "method": "hardware.preview.stream", "params": {}}\n')
        reader.feed_eof()
        writer = _CountingGoneWriter()
        with caplog.at_level(logging.DEBUG, logger="leapflow.daemon.server"):
            await server._handle_client(reader, writer)  # type: ignore[arg-type]

    assert len(writer.writes) == 1, "nothing may be written after the peer is known to be gone"
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
    assert server.active_connections == 0


@pytest.mark.asyncio
async def test_a_handler_connection_error_is_still_reported_to_the_caller() -> None:
    """Only the caller's own socket going away is quiet; a device link reset is a failure."""
    import json

    class LinkResetService(_FakeService):
        async def status(self) -> dict[str, Any]:
            raise ConnectionResetError("device link reset")

    class Writer:
        def __init__(self) -> None:
            self.lines: list[dict[str, Any]] = []

        def write(self, data: bytes) -> None:
            self.lines.append(json.loads(data))

        async def drain(self) -> None:
            return None

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        runtime_dir = Path(root) / "runtime"
        server = UnixRpcServer(
            LinkResetService(),
            sock_path=get_transport().readiness_path(runtime_dir),
            runtime_dir=runtime_dir,
        )
        writer = Writer()
        await server._handle_line(
            b'{"jsonrpc": "2.0", "id": "s1", "method": "daemon.status", "params": {}}\n',
            writer,  # type: ignore[arg-type]
        )

    assert writer.lines and writer.lines[-1]["id"] == "s1"
    assert "device link reset" in str(writer.lines[-1]["error"])


@pytest.mark.asyncio
async def test_runtime_service_status_reports_host_backend() -> None:
    from conftest import make_settings
    from leapflow.daemon.service import RuntimeLeapService

    class FakeRpc:
        def status_snapshot(self) -> dict[str, Any]:
            return {"backend": "cua-driver", "started": True, "tools_count": 2}

    class FakeContext:
        rpc = FakeRpc()
        engine = None
        storage_volatile = False

        def __init__(self, settings) -> None:
            self.settings = settings
            self._db_holder = None

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        settings = make_settings(root)
        service = RuntimeLeapService(settings, mock_host=True)
        service._ctx = FakeContext(settings)
        status = await service.status()

    assert status["host_backend"] == {
        "backend": "cua-driver",
        "started": True,
        "tools_count": 2,
    }


@pytest.mark.asyncio
async def test_daemon_client_host_lifecycle_rpc() -> None:
    class HostRpcService(_FakeService):
        async def host_status(self) -> dict[str, Any]:
            return {"backend": "mock", "started": False}

        async def host_start(self) -> dict[str, Any]:
            return {"ok": True, "backend": "cua-driver", "started": True}

        async def host_stop(self) -> dict[str, Any]:
            return {"ok": True, "backend": "mock", "started": False}

        async def host_restart(self) -> dict[str, Any]:
            return {"ok": True, "backend": "cua-driver", "started": True, "changed": True}

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(Path(root) / "runtime", service=HostRpcService())
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path)
        try:
            status = await client.host_status()
            started = await client.host_start()
            stopped = await client.host_stop()
            restarted = await client.host_restart()
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert status == {"backend": "mock", "started": False}
    assert started["started"] is True
    assert stopped["backend"] == "mock"
    assert restarted["changed"] is True


@pytest.mark.asyncio
async def test_daemon_client_slash_metadata_rpc() -> None:
    class SlashMetadataService(_FakeService):
        async def tools_list(self) -> dict[str, Any]:
            return {"ok": True, "groups": {"core": ["chat"]}, "total": 1, "mcp_count": 0}

        async def usage_summary(self) -> dict[str, Any]:
            return {
                "ok": True,
                "model": "test-model",
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "turn_count": 2,
                "context_used": 15,
                "context_length": 100,
            }

        async def command_execute(self, name: str, args: str = "", session_id: str = "") -> dict[str, Any]:
            return {
                "ok": True,
                "view": name,
                "model": "test-model",
                "context_length": 100,
                "requested_model": args,
                "seen_session_id": session_id,
            }

        async def app_command(self, args: str = "") -> dict[str, Any]:
            return {
                "ok": True,
                "view": "list",
                "args": args,
                "result": {"platforms": [{"id": "feishu", "name": "Feishu", "state": "available"}]},
            }

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(Path(root) / "runtime", service=SlashMetadataService())
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path)
        try:
            tools = await client.tools_list()
            usage = await client.usage_summary()
            model = await client.command_execute("model", "next-model", session_id="tui-1")
            app_payload = await client.app_command("list")
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert tools["groups"] == {"core": ["chat"]}
    assert usage["total_tokens"] == 15
    assert model["requested_model"] == "next-model"
    # session_id must reach the daemon: /board binds it to the session watch, so a
    # silently dropped id makes the board analyze the wrong conversation.
    assert model["seen_session_id"] == "tui-1"
    assert app_payload["view"] == "list"
    assert app_payload["args"] == "list"


@pytest.mark.asyncio
async def test_runtime_service_slash_metadata_payloads() -> None:
    from conftest import make_settings
    from leapflow.daemon.service import RuntimeLeapService

    class FakeSummary:
        prompt_tokens = 12
        completion_tokens = 8
        total_tokens = 20
        cached_tokens = 0
        model = "test-model"

    class FakeUsageTracker:
        def summary(self) -> FakeSummary:
            return FakeSummary()

    class FakeCapabilities:
        context_length = 4096

    class FakeCapabilityRegistry:
        def resolve(self, model: str) -> FakeCapabilities:
            return FakeCapabilities()

    class FakeEngine:
        usage_tracker = FakeUsageTracker()
        model_capabilities = FakeCapabilityRegistry()
        context_token_count = 20
        turn_count = 3

    class FakeRpc:
        connected = False

    class FakeContext:
        def __init__(self, settings) -> None:
            self.settings = settings
            self.engine = FakeEngine()
            self.rpc = FakeRpc()
            self.platform_tools: list[Any] = []

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        settings = make_settings(root)
        from leapflow.gateway.server import GatewayServer

        gateway_server = GatewayServer(settings.profile_dir)
        gateway_server.discover_manifests()
        service = RuntimeLeapService(settings, mock_host=True)
        service._ctx = FakeContext(settings)
        service._ctx.gateway_server = gateway_server
        try:
            tools = await service.tools_list()
            usage = await service.usage_summary()
            model = await service.command_execute("model", "")
            app_list = await service.app_command("list")
            app_status = await service.app_command("status feishu")
        finally:
            await gateway_server.stop()

    assert tools["ok"] is True
    assert tools["total"] > 0
    assert usage["total_tokens"] == 20
    assert usage["context_length"] == 4096
    assert model["model"] == settings.llm_model
    assert model["requested_model"] == ""
    assert app_list["ok"] is True
    assert app_list["view"] == "list"
    assert {entry["id"] for entry in app_list["result"]["platforms"]} >= {"feishu", "telegram", "dingtalk"}
    assert app_status["ok"] is True
    assert app_status["view"] == "status"
    assert app_status["result"]["platform"] == "feishu"


@pytest.mark.asyncio
async def test_runtime_service_host_lifecycle_delegates_to_context() -> None:
    from conftest import make_settings
    from leapflow.daemon.service import RuntimeLeapService

    class FakeContext:
        def __init__(self, settings) -> None:
            self.settings = settings
            self.calls: list[str] = []
            self.rpc = object()

        async def host_backend_status(self) -> dict[str, Any]:
            self.calls.append("status")
            return {"backend": "mock", "started": False}

        async def host_backend_start(self) -> dict[str, Any]:
            self.calls.append("start")
            return {"ok": True, "backend": "cua-driver", "started": True}

        async def host_backend_stop(self) -> dict[str, Any]:
            self.calls.append("stop")
            return {"ok": True, "backend": "mock", "started": False}

        async def host_backend_restart(self) -> dict[str, Any]:
            self.calls.append("restart")
            return {"ok": True, "backend": "cua-driver", "started": True}

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        settings = make_settings(root)
        service = RuntimeLeapService(settings, mock_host=True)
        ctx = FakeContext(settings)
        service._ctx = ctx
        status = await service.host_status()
        started = await service.host_start()
        stopped = await service.host_stop()
        restarted = await service.host_restart()

    assert status["backend"] == "mock"
    assert started["started"] is True
    assert stopped["started"] is False
    assert restarted["backend"] == "cua-driver"
    assert ctx.calls == ["status", "start", "stop", "restart"]


@pytest.mark.asyncio
async def test_daemon_client_approval_resolve_rpc() -> None:
    class ApprovalRpcService(_FakeService):
        async def approval_resolve(self, pending_id: str, decision: str, reason: str = "") -> dict[str, Any]:
            return {"ok": True, "pending_id": pending_id, "decision": decision, "reason": reason}

        async def approval_status(self) -> dict[str, Any]:
            return {"pending": []}

        async def approval_cancel(self, pending_id: str, reason: str = "cancelled") -> dict[str, Any]:
            return {"ok": True, "pending_id": pending_id, "decision": "deny", "reason": reason}

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(Path(root) / "runtime", service=ApprovalRpcService())
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path)
        try:
            result = await client.approval_resolve("p1", "allow_once", reason="user")
            status = await client.approval_status()
            cancelled = await client.approval_cancel("p2")
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert result == {"ok": True, "pending_id": "p1", "decision": "allow_once", "reason": "user"}
    assert status == {"pending": []}
    assert cancelled["decision"] == "deny"


@pytest.mark.asyncio
async def test_daemon_client_reports_unknown_method() -> None:
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(Path(root) / "runtime")
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path)

        try:
            with pytest.raises(DaemonRpcError, match="Unknown method") as caught:
                await client.request("missing.method")
            assert caught.value.code == ErrorCode.METHOD_NOT_FOUND
            assert not isinstance(caught.value, DaemonUnavailableError)
            assert (await client.status())["pid"] == 123
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass


@pytest.mark.asyncio
async def test_ensure_daemon_client_reuses_healthy_daemon() -> None:
    from conftest import make_settings

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        root_path = Path(root)
        settings = make_settings(str(root_path))
        server, task, runtime_dir = await _start_server(settings.runtime_dir)

        try:
            client = await ensure_daemon_client(settings)
            assert client.sock_path == get_transport().readiness_path(runtime_dir)
            status = await client.status()
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert status["profile"] == "test"


@pytest.mark.asyncio
async def test_daemon_client_surfaces_stream_errors() -> None:
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(
            Path(root) / "runtime",
            service=_FailingStreamService(),
        )
        socket_path = get_transport().readiness_path(runtime_dir)
        client = DaemonClient(socket_path)
        events = []

        try:
            with pytest.raises(DaemonRpcError, match="Daemon stream failed") as caught:
                async for event in client.engine_chat("world"):
                    events.append(event)
            assert caught.value.code == ErrorCode.INTERNAL_ERROR
            assert caught.value.data == "stream exploded"
            assert not isinstance(caught.value, DaemonUnavailableError)
            assert caught.value.failure.category == "internal_defect"
            assert caught.value.failure.side_effect_state.value == "unknown"
            assert caught.value.failure.recoverability.value == "non_recoverable"
            assert (await client.status())["pid"] == 123
        finally:
            task.cancel()
            await server.stop()
            try:
                await task
            except asyncio.CancelledError:
                pass

    assert [(event.type, event.content) for event in events] == [("chunk", "partial")]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["engine.chat", "events.subscribe", "hardware.preview.stream", "daemon.status"])
async def test_backend_errors_do_not_reconnect_or_replay_before_output(method: str) -> None:
    from leapflow.cli.commands.interactive import _DaemonRuntimeBridge

    class FailingService(_FakeService):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        async def engine_chat(self, **kwargs: Any) -> AsyncIterator[StreamChunk]:
            self.calls += 1
            raise ModuleNotFoundError("No module named 'leapflow.daemon.session_registry'")
            yield  # pragma: no cover - establishes the production streaming contract

        async def subscribe_notifications(self) -> AsyncIterator[StreamChunk]:
            async for chunk in self.engine_chat():
                yield chunk

        async def hardware_preview_stream(self, **kwargs: Any) -> AsyncIterator[StreamChunk]:
            async for chunk in self.engine_chat():
                yield chunk

        async def status(self) -> dict[str, Any]:
            self.calls += 1
            raise ModuleNotFoundError("No module named 'leapflow.daemon.session_registry'")

    class Console:
        def warning(self, message: str) -> None:
            pytest.fail(f"Backend failure entered connection recovery: {message}")

    async def unexpected_recovery(*args: Any, **kwargs: Any) -> None:
        pytest.fail("A backend failure must not restart or reconnect leapd")

    service = FailingService()
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        server, task, runtime_dir = await _start_server(Path(root) / "runtime", service=service)
        client = DaemonClient(get_transport().readiness_path(runtime_dir))
        bridge = _DaemonRuntimeBridge(
            client, object(), Console(), session_id_getter=lambda: "own-session",
            session_id_setter=lambda value: pytest.fail("Session identity changed"),
            metadata_applier=lambda value: None, client_factory=unexpected_recovery,
        )

        async def operation(current: DaemonClient) -> None:
            if method == "daemon.status":
                await current.status()
                return
            stream = (
                current.engine_chat("read-only test", session_id="own-session")
                if method == "engine.chat" else current.subscribe_notifications()
                if method == "events.subscribe" else current.hardware_preview_stream("device", "channel")
            )
            async for _ in stream:
                pytest.fail("Unexpected output before the failure")

        try:
            with pytest.raises(DaemonRpcError, match="session_registry") as caught:
                await bridge.call(operation, description=method)
            assert caught.value.code == ErrorCode.INTERNAL_ERROR
            assert caught.value.failure.context.tool_name == method
            assert service.calls == 1
            assert not task.done()
            assert server._server is not None and server._server.is_serving()
        finally:
            task.cancel()
            await server.stop()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_removed_runtime_package_refuses_chat_before_context_or_admission(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from conftest import make_settings
    from leapflow.daemon.service import RuntimeLeapService

    settings = make_settings(str(tmp_path))
    service = RuntimeLeapService(settings, mock_host=True, auto_start_deferred=False)
    monkeypatch.setattr(leapflow, "__file__", str(tmp_path / "removed-package" / "__init__.py"))
    before = await service.status()
    assert "installation changed" in before["runtime_installation_error"]
    with pytest.raises(RuntimeError, match="leap daemon restart"):
        await anext(service.engine_chat("do not execute", session_id="own-session"))
    assert service._ctx is None
    assert service._session_registry is None
    assert service._engine_request_ledger == {}
    after = await service.status()
    assert after["turn_admission"]["active"] == 0
    assert after["turn_admission"]["waiting"] == 0
    service._build_staleness.cancel_pending()


@pytest.mark.parametrize("available", [True, False])
def test_runtime_installation_check_uses_loaded_origin_without_lazy_imports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, available: bool,
) -> None:
    from leapflow.daemon._service_helpers import runtime_installation_error

    origin = tmp_path / "package" / "__init__.py"
    if available:
        origin.parent.mkdir()
        origin.write_text("", encoding="utf-8")
    monkeypatch.setattr(leapflow, "__file__", str(origin))
    error = runtime_installation_error()
    assert bool(error) is not available
    if error:
        assert "This request was not started" in error
        assert "own terminal" in error
    monkeypatch.setattr(leapflow, "__file__", "")
    assert runtime_installation_error() == ""


@pytest.mark.asyncio
async def test_runtime_service_hot_reloads_config_before_daemon_chat(
    monkeypatch,
    tmp_path,
) -> None:
    from conftest import make_settings
    from leapflow.daemon.service import RuntimeLeapService

    data_dir = tmp_path / "leap-home"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(data_dir))
    monkeypatch.delenv("LEAPFLOW_LLM_API_KEY", raising=False)
    monkeypatch.delenv("LEAPFLOW_LLM_CONTEXT_LENGTH", raising=False)

    settings = make_settings(str(data_dir))
    settings = settings.__class__(
        **{
            **settings.__dict__,
            "llm_api_key": "",
            "llm_context_length": 128_000,
            "vlm_api_key": "",
            "visual_track_enabled": False,
        }
    )
    service = RuntimeLeapService(settings, mock_host=True)
    await service.start()
    # Wait for background deferred init so the first chunk is the config
    # reload status (otherwise a "Warming up" status chunk precedes it).
    if service._deferred_init_task is not None:
        await service._deferred_init_task
    stream = None
    try:
        settings.profile_layout.llm_config_path.write_text(
            "llm:\n"
            "  api_key: sk-daemon-hot-reload\n"
            "  trust_env: false\n"
            "  context_length: 700000\n",
            encoding="utf-8",
        )
        stream = service.engine_chat("hello")
        first = await anext(stream)

        assert first.event_type == "status"
        assert "Configuration reloaded" in first.content
        metadata = dict(first.metadata or {})
        request_id = metadata.pop("request_id", "")
        assert request_id
        assert metadata == {
            "llm_model": service.context.settings.llm_model,
            "llm_context_length": 700_000,
            "context_used": 0,
        }
        assert service.context.settings.llm_api_key == "sk-daemon-hot-reload"
        assert service.context.settings.llm_context_length == 700_000
        assert service.context.settings.llm_trust_env is False
        assert service.context.llm._async._client._trust_env is False
        assert service.context.llm._sync._client._trust_env is False
        assert service.context.engine._settings.llm_api_key == "sk-daemon-hot-reload"
        assert service.context.engine._settings.llm_context_length == 700_000
        status = await service.status()
        assert status["profile_manifest_path"] == str(settings.profile_layout.manifest_path)
        assert status["profile_config_dir"] == str(settings.profile_layout.config_dir)
        assert status["user_config_path"] == str(settings.layout.user_config_path)
        assert status["workspace_config_path"] == str(tmp_path / ".leapflow" / "config.yaml")
        assert str(settings.profile_layout.llm_config_path) in status["config_sources"]
        assert status["runtime_dir"] == str(settings.runtime_dir)
        assert status["llm_context_length"] == 700_000
        assert status["context_used"] == 0
        assert status["runtime_source"] == str(leapflow.__file__)
        assert status["runtime_executable"]
        assert status["runtime_version"]
        # Transport-only edits must rebuild clients, not merely publish new Settings.
        previous_client = service.context.llm
        settings.profile_layout.llm_config_path.write_text(
            "llm:\n  api_key: sk-daemon-hot-reload\n  trust_env: true\n  context_length: 700000\n",
            encoding="utf-8")
        assert service.context.reload_runtime_config_if_changed(force=True)
        assert service.context.llm is not previous_client
        assert service.context.llm._async._client._trust_env is True
        assert service.context.engine._settings.llm_trust_env is True
    finally:
        if stream is not None:
            await stream.aclose()
        await service.shutdown()


@pytest.mark.asyncio
async def test_runtime_service_serializes_engine_chat_streams(tmp_path) -> None:
    from conftest import make_settings
    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.engine import StreamEvent

    class SlowEngine:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0
            self.context_token_count = 2_048
            self.context_budget_snapshot = {
                "message_tokens": 1_800,
                "tool_schema_tokens": 248,
                "total_tokens": 2_048,
                "context_length": 16_000,
                "ratio": 0.128,
                "compressed": False,
                "forced_final_answer": False,
                "context_posture": "research",
                "context_signal": "multi-source",
                "context_guidance": "maintain research ledger and synthesize findings",
                "compression_reason": "threshold-triggered",
                "compression_savings_ratio": 0.25,
            }
            self._current_session_id = "sess-daemon"

        async def run_stream(self, message: str, *, enable_thinking: bool = False):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                yield StreamEvent(type="chunk", content=f"start:{message}")
                await asyncio.sleep(0.05)
                yield StreamEvent(type="final", content=f"done:{message}")
            finally:
                self.active -= 1

    class FakeContext:
        def __init__(self) -> None:
            self.engine = SlowEngine()

        def reload_runtime_config_if_changed(self) -> bool:
            return False

    settings = replace(make_settings(str(tmp_path)), daemon_max_concurrent_turns=1)
    service = RuntimeLeapService(settings, mock_host=True)
    context = FakeContext()
    service._ctx = context

    async def collect(message: str) -> list:
        return [event async for event in service.engine_chat(message)]

    first, second = await asyncio.gather(collect("one"), collect("two"))
    # Status is scoped to the caller's session: a session-less call cannot know
    # which of several live sessions to describe, and reporting "the most recent"
    # would hand one client another's session id and context figures.
    status = await service.status("sess-daemon")
    anonymous_status = await service.status()

    # The blocked turn now receives an immediate 'queued' status chunk before it
    # acquires the engine lock; filter those out to assert on the engine stream.
    first_engine = [event for event in first if not event.metadata.get("queued")]
    second_engine = [event for event in second if not event.metadata.get("queued")]
    assert [event.content for event in first_engine] == ["start:one", "done:one"]
    assert [event.content for event in second_engine] == ["start:two", "done:two"]
    # Exactly one turn was queued behind the other (single engine, serialized).
    assert sum(1 for event in first + second if event.metadata.get("queued")) == 1
    assert first_engine[0].metadata["context_used"] == 2_048
    assert first_engine[0].metadata["context_budget_snapshot"]["total_tokens"] == 2_048
    assert first_engine[0].metadata["context_budget_snapshot"]["tool_schema_tokens"] == 248
    assert first_engine[0].metadata["llm_context_length"] == 16_000
    assert first_engine[0].metadata["context_posture"] == "research"
    assert first_engine[0].metadata["context_signal"] == "multi-source"
    assert first_engine[0].metadata["context_guidance"] == "maintain research ledger and synthesize findings"
    assert first_engine[0].metadata["compression_reason"] == "threshold-triggered"
    assert first_engine[0].metadata["compression_savings_ratio"] == 0.25
    assert first_engine[0].metadata["session_id"] == "sess-daemon"
    assert second_engine[0].metadata["context_used"] == 2_048
    assert status["context_used"] == 2_048
    assert status["session_id"] == "sess-daemon"
    # A caller that names no session gets no session identity and no per-session
    # figures, rather than somebody else's.
    assert anonymous_status["session_id"] == ""
    assert anonymous_status["context_used"] == 0
    assert status["context_budget_snapshot"]["total_tokens"] == 2_048
    assert status["context_posture"] == "research"
    assert status["turn_admission"]["max_concurrent"] == 1
    assert status["turn_admission"]["active"] == 0
    assert status["turn_admission"]["waiting"] == 0
    assert status["context_guidance"] == "maintain research ledger and synthesize findings"
    assert status["compression_reason"] == "threshold-triggered"
    assert context.engine.max_active == 1


@pytest.mark.asyncio
async def test_ensure_daemon_client_does_not_spawn_when_daemon_unhealthy(
    tmp_path,
    monkeypatch,
) -> None:
    from conftest import make_settings
    import leapflow.daemon.client as client_module

    settings = make_settings(str(tmp_path))
    unhealthy = DaemonInfo(
        pid=4321,
        sock_path=get_transport().readiness_path(settings.runtime_dir),
        start_time=1.0,
        is_running=True,
        is_healthy=False,
    )

    monkeypatch.setattr(client_module.DaemonInfo, "discover", lambda runtime_dir: unhealthy)

    def fail_spawn(*args, **kwargs):
        raise AssertionError("spawn_daemon must not be called for a running unhealthy daemon")

    monkeypatch.setattr(client_module, "spawn_daemon", fail_spawn)

    with pytest.raises(DaemonUnavailableError, match="running but unhealthy"):
        await ensure_daemon_client(settings)


@pytest.mark.asyncio
async def test_recover_daemon_client_probes_rpc_and_force_restarts(
    tmp_path,
    monkeypatch,
) -> None:
    from conftest import make_settings
    import leapflow.daemon.client as client_module
    from leapflow.daemon.lifecycle import StopDaemonResult

    settings = make_settings(str(tmp_path))
    sock_path = get_transport().readiness_path(settings.runtime_dir)
    attempts = 0

    async def fake_ensure(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        return DaemonClient(sock_path)

    async def fake_probe(client, *, timeout_s):
        if attempts == 1:
            raise DaemonUnavailableError("Timed out waiting for leapd response")

    running = DaemonInfo(
        pid=4321,
        sock_path=sock_path,
        start_time=1.0,
        is_running=True,
        is_healthy=True,
    )
    stop_kwargs: dict[str, Any] = {}

    def fake_stop(runtime_dir, **kwargs):
        stop_kwargs.update(kwargs)
        return StopDaemonResult(pid=4321, stopped=True, signal_sent=True, forced=bool(kwargs.get("force")))

    monkeypatch.setattr(client_module, "ensure_daemon_client", fake_ensure)
    monkeypatch.setattr(client_module, "_probe_daemon_status", fake_probe)
    monkeypatch.setattr(client_module.DaemonInfo, "discover", lambda runtime_dir: running)
    monkeypatch.setattr(client_module, "stop_daemon", fake_stop)

    client = await client_module.recover_daemon_client(settings)

    assert client.sock_path == sock_path
    assert attempts == 2
    assert stop_kwargs["force"] is True
    assert stop_kwargs["force_timeout_s"] >= 5.0


def test_daemon_runtime_status_prints_diagnostics(capsys) -> None:
    from leapflow.cli.commands.daemon import _print_runtime_status

    _print_runtime_status({
        "profile": "default",
        "active_clients": 1,
        "connected_clients": 2,
        "volatile": False,
        "model": "qwen3.7-plus",
        "context_used": 256,
        "llm_context_length": 1_000_000,
        "session_id": "sess-1",
        "runtime_version": "0.0.test",
        "runtime_source": "/repo/src/leapflow/__init__.py",
        "runtime_executable": "/venv/bin/python",
        "profile_manifest_path": "/home/.leapflow/profiles/default/profile.yaml",
        "profile_config_dir": "/home/.leapflow/profiles/default/config",
        "user_config_path": "/home/.leapflow/config/user.yaml",
        "workspace_config_path": "/repo/.leapflow/config.yaml",
        "runtime_dir": "/home/.leapflow/profiles/default/runtime",
        "db_path": "/home/.leapflow/profiles/default/db/leap.duckdb",
        "host_backend": {
            "backend": "cua-driver",
            "started": True,
            "pid": None,
            "command": "/tmp/cua-driver",
            "args": ["mcp"],
            "capability_version": "test-cap",
        },
        "turn_admission": {
            "max_concurrent": 3,
            "active": 2,
            "available": 1,
            "waiting": 0,
            "active_request_ids": ["req-a", "req-b"],
        },
        "deferred_init": {
            "initialized": False,
            "running": True,
            "attempts": 1,
            "max_attempts": 2,
        },
    })

    output = capsys.readouterr().out
    assert "runtime: profile=default clients=1 connected=2 volatile=False" in output
    assert "model: qwen3.7-plus context=256/1000000" in output
    assert "turns: active=2/3 available=1 waiting=0" in output
    assert "active_request_ids: req-a, req-b" in output
    assert "deferred_init: state=running attempts=1/2" in output
    assert "version: 0.0.test" in output
    assert "source: /repo/src/leapflow/__init__.py" in output
    assert "python: /venv/bin/python" in output
    assert "profile_config: /home/.leapflow/profiles/default/config" in output
    assert "user_config: /home/.leapflow/config/user.yaml" in output
    assert "workspace_config: /repo/.leapflow/config.yaml" in output
    assert "runtime_dir: /home/.leapflow/profiles/default/runtime" in output
    assert "host: backend=cua-driver started=True pid=None" in output
    assert "host_command: /tmp/cua-driver mcp" in output
    assert "host_capability: test-cap" in output


def test_stop_daemon_sends_sigterm_waits_and_cleans(monkeypatch, tmp_path) -> None:
    import leapflow.daemon.lifecycle as lifecycle_module

    running = lifecycle_module.DaemonInfo(
        pid=1234,
        sock_path=get_transport().readiness_path(tmp_path / "runtime"),
        start_time=None,
        is_running=True,
        is_healthy=True,
    )
    stopped = lifecycle_module.DaemonInfo(
        pid=1234,
        sock_path=None,
        start_time=None,
        is_running=False,
        is_healthy=False,
    )
    states = [running, stopped]
    signals: list = []

    def discover(runtime_dir):
        return states.pop(0) if states else stopped

    def send_signal(runtime_dir, sig):
        signals.append(sig)
        return True

    monkeypatch.setattr(lifecycle_module.DaemonInfo, "discover", staticmethod(discover))
    monkeypatch.setattr(lifecycle_module, "send_signal", send_signal)
    monkeypatch.setattr(lifecycle_module, "cleanup_stale", lambda runtime_dir: True)

    result = lifecycle_module.stop_daemon(tmp_path / "runtime", timeout_s=1.0)

    assert result.stopped is True
    assert result.signal_sent is True
    assert result.stale_cleaned is True
    assert signals == [lifecycle_module.DaemonSignal.SIGTERM]


def test_stop_daemon_force_escalates_after_timeout(monkeypatch, tmp_path) -> None:
    import leapflow.daemon.lifecycle as lifecycle_module

    running = lifecycle_module.DaemonInfo(
        pid=1234,
        sock_path=get_transport().readiness_path(tmp_path / "runtime"),
        start_time=None,
        is_running=True,
        is_healthy=False,
    )
    signals: list = []

    monkeypatch.setattr(lifecycle_module.DaemonInfo, "discover", staticmethod(lambda runtime_dir: running))
    monkeypatch.setattr(lifecycle_module, "send_signal", lambda runtime_dir, sig: signals.append(sig) or True)

    result = lifecycle_module.stop_daemon(
        tmp_path / "runtime",
        timeout_s=0.05,
        force=True,
        force_timeout_s=0.05,
        poll_interval_s=0.01,
    )

    assert result.stopped is False
    assert result.timed_out is True
    assert result.forced is True
    assert signals == [lifecycle_module.DaemonSignal.SIGTERM, lifecycle_module.DaemonSignal.SIGKILL]


def test_stop_daemon_narrates_progress(monkeypatch, tmp_path) -> None:
    import leapflow.daemon.lifecycle as lifecycle_module

    running = lifecycle_module.DaemonInfo(
        pid=4885,
        sock_path=get_transport().readiness_path(tmp_path / "runtime"),
        start_time=None,
        is_running=True,
        is_healthy=False,
    )
    monkeypatch.setattr(lifecycle_module.DaemonInfo, "discover", staticmethod(lambda runtime_dir: running))
    monkeypatch.setattr(lifecycle_module, "send_signal", lambda runtime_dir, sig: True)

    messages: list[str] = []
    result = lifecycle_module.stop_daemon(
        tmp_path / "runtime",
        timeout_s=0.05,
        force=True,
        grace_timeout_s=0.05,
        force_timeout_s=0.05,
        poll_interval_s=0.01,
        on_progress=messages.append,
    )

    assert result.timed_out is True
    # Every escalation step is narrated so the wait is transparent, not silent.
    assert any("graceful" in m.lower() for m in messages)
    assert any("SIGTERM" in m for m in messages)
    assert any("SIGKILL" in m for m in messages)


def test_process_alive_reaps_exited_child_as_dead() -> None:
    import subprocess
    import sys
    import time

    import leapflow.daemon.lifecycle as lifecycle_module

    # A child spawned by this process becomes an unreaped zombie once it exits;
    # os.kill(pid, 0) still succeeds for zombies. _process_alive must reap it and
    # report it as dead so a SIGKILL'd daemon is not seen as "still running".
    proc = subprocess.Popen([sys.executable, "-c", "pass"])  # noqa: S603 - trusted argv
    deadline = time.time() + 5.0
    alive = True
    while time.time() < deadline:
        alive = lifecycle_module._process_alive(proc.pid)
        if not alive:
            break
        time.sleep(0.05)
    proc.returncode = 0  # already reaped by _process_alive; silence Popen.__del__

    assert alive is False


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no zombie process state")
def test_process_alive_treats_nonchild_zombie_as_stale(monkeypatch) -> None:
    from types import SimpleNamespace

    import leapflow.daemon.lifecycle as lifecycle_module

    def not_our_child(pid, flags):
        del pid, flags
        raise ChildProcessError

    monkeypatch.setattr(lifecycle_module.os, "waitpid", not_our_child)
    monkeypatch.setattr(
        lifecycle_module.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="Z    <defunct>\n"),
    )
    monkeypatch.setattr(
        lifecycle_module.os,
        "kill",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("zombie must not be signalled")),
    )

    assert lifecycle_module._process_alive(424242) is False


def test_process_alive_false_for_reaped_pid() -> None:
    import subprocess
    import sys

    import leapflow.daemon.lifecycle as lifecycle_module

    proc = subprocess.Popen([sys.executable, "-c", "pass"])  # noqa: S603 - trusted argv
    proc.wait()  # fully reaped; pid no longer exists

    assert lifecycle_module._process_alive(proc.pid) is False


@pytest.mark.parametrize("action", ["stop", "restart"])
@pytest.mark.parametrize("force", [False, True])
def test_daemon_self_stop_marker_cannot_be_overridden(monkeypatch, tmp_path, action, force) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from leapflow.cli.commands import daemon as module
    from leapflow.daemon.lifecycle import DaemonInfo

    info = SimpleNamespace(pid=4242, is_running=True, is_healthy=True, sock_path=tmp_path / "sock")
    monkeypatch.setenv(module.HOST_DAEMON_PID_ENV, "4242")
    monkeypatch.setattr(DaemonInfo, "discover", lambda _: info)
    shutdown = Mock(side_effect=AssertionError("a protected turn must not stop itself"))
    monkeypatch.setattr(module, "_request_shutdown", shutdown)
    if action == "stop":
        result = module._stop(tmp_path, force=force)
    else:
        result = module._restart(SimpleNamespace(runtime_dir=tmp_path), False, force=force)
    assert result == 3
    shutdown.assert_not_called()


@pytest.mark.parametrize("tty,answer,force,expected", [
    (False, "", False, 1), (False, "", True, None),
    (True, "no", False, 1), (True, "yes", False, None),
])
def test_daemon_active_turn_stop_guard(monkeypatch, tty, answer, force, expected) -> None:
    from types import SimpleNamespace
    from leapflow.cli.commands import daemon as module

    monkeypatch.delenv(module.HOST_DAEMON_PID_ENV, raising=False)
    monkeypatch.setattr(module, "_active_turns", lambda _: ["a", "b"])
    monkeypatch.setattr(module.sys, "stdin", SimpleNamespace(isatty=lambda: tty))
    monkeypatch.setattr("builtins.input", lambda _: answer)
    assert module._stop_guard(SimpleNamespace(pid=4242), action="stop", force=force) == expected


@pytest.mark.asyncio
async def test_reentry_reload_converges_when_setting_changes_during_start() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from leapflow.daemon.service import RuntimeLeapService

    started, release = asyncio.Event(), asyncio.Event()

    class Coordinator:
        running = False
        starts = 0
        stops = 0

        def is_running(self):
            return self.running

        async def start(self, *args, **kwargs):
            self.starts += 1
            started.set()
            await release.wait()
            self.running = True

        async def stop(self):
            self.stops += 1
            self.running = False

    daemon = RuntimeLeapService(SimpleNamespace(agent_reentry_enabled=True))
    ctx = SimpleNamespace(settings=daemon._settings)
    daemon._ctx = ctx
    daemon._reentry_coordinator = Coordinator()
    daemon._propagate_config_to_sessions = Mock()
    daemon._monitor_coordinator.update_settings = Mock()
    daemon._on_runtime_config_reloaded(ctx)
    task = daemon._reentry_reload_task
    try:
        await asyncio.wait_for(started.wait(), timeout=1.0)
        ctx.settings = SimpleNamespace(agent_reentry_enabled=False)
        daemon._on_runtime_config_reloaded(ctx)
        assert daemon._reentry_reload_task is task
        release.set()
        await asyncio.wait_for(task, timeout=1.0)
        assert daemon._reentry_coordinator.starts == 1
        assert daemon._reentry_coordinator.stops == 1
        assert not daemon._reentry_coordinator.is_running()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


def test_daemon_restart_stops_and_starts(monkeypatch, tmp_path) -> None:
    from leapflow.cli.commands import daemon as daemon_module

    calls: list[str] = []

    class Settings:
        profile_dir = tmp_path
        runtime_dir = tmp_path / "runtime"

    monkeypatch.setattr(
        daemon_module,
        "_stop",
        lambda runtime_dir, **kwargs: calls.append(f"stop:{kwargs.get('force')}") or 0,
    )
    monkeypatch.setattr(daemon_module, "_start", lambda settings, mock_host: calls.append("start") or 0)

    assert daemon_module._restart(Settings(), mock_host=True, force=True) == 0
    assert calls == ["stop:True", "start"]


def test_daemon_restart_aborts_when_stop_fails(monkeypatch, tmp_path) -> None:
    from leapflow.cli.commands import daemon as daemon_module

    calls: list[str] = []

    class Settings:
        profile_dir = tmp_path
        runtime_dir = tmp_path / "runtime"

    monkeypatch.setattr(
        daemon_module,
        "_stop",
        lambda runtime_dir, **kwargs: calls.append("stop") or 1,
    )
    monkeypatch.setattr(daemon_module, "_start", lambda settings, mock_host: calls.append("start") or 0)

    assert daemon_module._restart(Settings(), mock_host=True) == 1
    assert calls == ["stop"]


def test_stream_chunk_notification_preserves_event_shape() -> None:
    notification = StreamChunk(
        request_id="req1",
        content="payload",
        event_type="thinking",
        metadata={"session_id": "s1"},
    ).to_notification()

    assert notification.method == "stream.chunk"
    assert notification.params == {
        "id": "req1",
        "content": "payload",
        "done": False,
        "event_type": "thinking",
        "metadata": {"session_id": "s1"},
    }


@pytest.mark.asyncio
async def test_oversized_frame_is_a_typed_actionable_error_not_a_bare_value_error() -> None:
    """A response larger than the RPC frame limit must classify as unavailability.

    ``asyncio.StreamReader.readline`` reports an over-limit frame as a bare
    ``ValueError`` ("Separator is not found, and chunk exceed the limit"), which is
    indistinguishable at the call site from a JSON parse bug. Left unclassified it
    surfaced as "the Board view could not be assembled" with no hint of which RPC or
    limit was hit, when the real cause was one oversized watch finding. The client
    must translate it into a ``DaemonUnavailableError`` that names the frame limit and
    points at the responding handler.
    """
    class _OverLimitReader:
        async def readline(self) -> bytes:
            raise ValueError("Separator is not found, and chunk exceed the limit")

    client = DaemonClient(Path(_short_tempdir()) / "leapd.sock")
    with pytest.raises(DaemonUnavailableError, match="larger than"):
        await client._read_payload(_OverLimitReader())


@pytest.mark.asyncio
@pytest.mark.parametrize("method", [None, "engine.chat", "daemon.status", "hardware.read"])
async def test_server_stop_drains_connected_clients(method: str | None) -> None:
    """Idle sockets and suspended generators must not keep wait_closed pending."""
    entered = asyncio.Event()
    closed = asyncio.Event()

    class Service(_FakeService):
        async def status(self) -> dict[str, Any]:
            try:
                entered.set()
                await asyncio.Event().wait()
                return {}
            finally:
                closed.set()

        async def hardware_read(self) -> dict[str, Any]:
            return await self.status()

        async def engine_chat(self, message: str, **kwargs: Any) -> AsyncIterator[StreamChunk]:
            try:
                entered.set()
                await asyncio.Event().wait()
                yield StreamChunk(request_id="", content="unreachable")
            finally:
                closed.set()

    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        runtime_dir = Path(root) / "runtime"
        server = UnixRpcServer(
            Service(), sock_path=get_transport().readiness_path(runtime_dir),
            runtime_dir=runtime_dir,
        )
        serving = asyncio.create_task(server.serve_forever())
        client = DaemonClient(get_transport().readiness_path(runtime_dir))
        writer = None
        try:
            while server._server is None:
                await asyncio.sleep(0.01)
            reader, writer = await client._open()
            if method is not None:
                params = {"message": "test"} if method == "engine.chat" else {}
                request = RpcRequest(method=method, params=params)
                writer.write((request.to_json() + "\n").encode())
                await writer.drain()
                await asyncio.wait_for(entered.wait(), timeout=1.0)
            while server.active_connections == 0:
                await asyncio.sleep(0)
            await asyncio.wait_for(server.stop(), timeout=1.0)
            assert server.active_connections == 0
            assert method is None or closed.is_set()
            assert not server._connections
            assert await asyncio.wait_for(reader.read(), timeout=1.0) == b""
            await server.stop()
        finally:
            if writer is not None:
                writer.close()
                await writer.wait_closed()
            serving.cancel()
            try:
                await serving
            except asyncio.CancelledError:
                pass


@pytest.mark.asyncio
async def test_serve_daemon_shutdown_with_an_idle_connected_client(monkeypatch) -> None:
    """The orchestrator must drain clients before cancelling serve_forever."""
    from types import SimpleNamespace

    from leapflow.daemon import server as server_module
    from leapflow.daemon import service as service_module

    class Service(_FakeService):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()

        async def start(self) -> None:
            pass

        def start_deferred_init(self) -> None:
            pass

        async def shutdown(self) -> None:
            pass

    monkeypatch.setattr(service_module, "RuntimeLeapService", Service)
    monkeypatch.setattr(server_module, "_daemon_idle_timeout", lambda: 0.0)
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        runtime_dir = Path(root) / "runtime"
        readiness = get_transport().readiness_path(runtime_dir)
        serving = asyncio.create_task(server_module.serve_daemon(SimpleNamespace(runtime_dir=runtime_dir)))
        writer = None
        try:
            while not readiness.exists():
                await asyncio.sleep(0.01)
            client = DaemonClient(readiness)
            reader, writer = await client._open()
            await client.shutdown()
            assert await asyncio.wait_for(asyncio.shield(serving), timeout=1.0) == 0
            assert await asyncio.wait_for(reader.read(), timeout=1.0) == b""
        finally:
            if writer is not None:
                writer.close()
                await writer.wait_closed()
            if not serving.done():
                serving.cancel()
            await asyncio.gather(serving, return_exceptions=True)
