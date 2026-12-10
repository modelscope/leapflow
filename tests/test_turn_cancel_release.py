# Copyright (c) Alibaba, Inc. and its affiliates.
"""A cancelled or abandoned turn must release everything it owns.

Regression suite for a TUI ``/cancel`` that left the next turn in the same
session on "Thinking…" for 45 minutes. The client closed its socket mid-stream;
``_dispatch_stream`` noticed on the next chunk write and closed ``engine_chat``
from the connection task's Context instead of the pinned Context the turn ran
in. Every ``ContextVar.reset`` in the turn's ``finally`` then raised "created in
a different Context", aborting the cleanup that releases the session lock, the
turn slot, and the ``_active_engines`` entry — and the failure was logged at
DEBUG. The next turn blocked on the session lock forever while heartbeats kept
its spinner alive.
"""
from __future__ import annotations

import asyncio
import contextvars
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from leapflow.daemon._transport import get_transport
from leapflow.daemon.client import DaemonClient, DaemonRpcError
from leapflow.daemon.server import UnixRpcServer
from leapflow.daemon.service import RuntimeLeapService
from leapflow.daemon.session_registry import SessionExecutionContext
from leapflow.engine import StreamEvent


def _short_tempdir() -> str:
    # AF_UNIX socket paths cap near 108 chars; macOS's default TMPDIR is too long.
    return tempfile.gettempdir() if sys.platform == "win32" else "/tmp"


async def _start_server(
    runtime_dir: Path, service: Any, *, turn_detach_grace_s: float | None = None,
) -> tuple[UnixRpcServer, asyncio.Task[Any]]:
    server = UnixRpcServer(
        service,
        sock_path=get_transport().readiness_path(runtime_dir),
        runtime_dir=runtime_dir,
        turn_detach_grace_s=turn_detach_grace_s,
    )
    task = asyncio.create_task(server.serve_forever())
    readiness = get_transport().readiness_path(runtime_dir)
    for _ in range(50):
        if readiness.exists():
            return server, task
        await asyncio.sleep(0.02)
    task.cancel()
    raise AssertionError("server did not start")


class _StreamingEngine:
    """First turn streams tokens until cancelled; later turns answer at once."""

    def __init__(self) -> None:
        self._current_session_id = "S"
        self.turns = 0
        self.first_turn_closed = asyncio.Event()
        self.cancel_calls = 0

    def cancel(self) -> None:
        self.cancel_calls += 1

    async def run_stream(self, message: str, *, enable_thinking: bool = False, request_id: str = ""):
        self.turns += 1
        if self.turns == 1:
            try:
                while self.cancel_calls == 0:
                    await asyncio.sleep(0.005)
                    yield StreamEvent(type="chunk", content="tok")
                yield StreamEvent(type="error", content="Cancelled by user.")
                return
            finally:
                self.first_turn_closed.set()
        yield StreamEvent(type="final", content=f"turn{self.turns}-done")


def _service_for(engine: Any, *, max_turns: int = 3) -> tuple[RuntimeLeapService, SessionExecutionContext]:
    session = SessionExecutionContext("S", engine, Path("/tmp"))

    class _Registry:
        async def acquire(self, sid: str, workspace_root: Any = None) -> SessionExecutionContext:
            return session

    class _Context:
        settings = SimpleNamespace(llm_context_length=100)

        def __init__(self) -> None:
            self.engine = engine

        def reload_runtime_config_if_changed(self) -> bool:
            return False

    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100, daemon_max_concurrent_turns=max_turns))
    service._ctx = _Context()
    service._session_registry = _Registry()
    return service, session


def _assert_released(service: RuntimeLeapService, session: SessionExecutionContext) -> None:
    assert not session.lock.locked(), "session lock leaked"
    assert service._active_engines == {}, "engine registration leaked"
    admission = service._turn_admission.snapshot()
    assert admission["active"] == 0 and admission["slots_in_use"] == 0, admission


@pytest.mark.asyncio
async def test_client_disconnect_detaches_the_turn_until_it_is_cancelled() -> None:
    """A dropped socket must not stop a turn that may be moving an arm.

    End to end over the real socket and ``_TurnPump``: the disconnect detaches the
    turn, ``engine.attach`` replays what the client missed and streams on, and an
    explicit ``engine.cancel`` -- the TUI's ``/cancel`` -- releases everything."""
    engine = _StreamingEngine()
    service, session = _service_for(engine)
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        runtime_dir = Path(root) / "runtime"
        server, serve_task = await _start_server(runtime_dir, service)
        client = DaemonClient(get_transport().readiness_path(runtime_dir))
        try:
            request_id = "turn-1"
            seen = 0

            async def first_turn() -> None:
                nonlocal seen
                async for event in client.engine_chat("one", session_id="S", request_id=request_id):
                    seen += 1
                    await asyncio.Event().wait()  # user is reading; then the socket drops

            first = asyncio.create_task(first_turn())
            await asyncio.sleep(0.2)
            first.cancel()  # TUI /cancel: dispatch task cancelled, socket closed
            with pytest.raises(asyncio.CancelledError):
                await first

            await asyncio.sleep(0.1)
            assert not engine.first_turn_closed.is_set(), "a lost socket cancelled the turn"
            assert server._turns[request_id].detached
            assert server.has_keepalive_work()
            assert session.lock.locked()

            # Re-attach from where the client got to: the backlog, then live chunks.
            attach = client.engine_attach(request_id, after=seen)
            replayed = [await asyncio.wait_for(anext(attach), 2.0) for _ in range(3)]
            assert [e.content for e in replayed] == ["tok"] * 3
            assert not engine.first_turn_closed.is_set()

            assert await client.engine_cancel(request_id) is True
            tail = [e async for e in attach]
            # Backlog first, then the cancellation notice the engine itself produced.
            assert [e.content for e in tail if e.type == "error"] == ["Cancelled by user."]
            assert all(e.type != "final" for e in tail)
            await asyncio.wait_for(engine.first_turn_closed.wait(), 2.0)
            for _ in range(50):
                if not session.lock.locked() and not service._active_engines:
                    break
                await asyncio.sleep(0.02)
            _assert_released(service, session)
            assert not server._turns

            async def second_turn() -> list[str]:
                return [e.content async for e in client.engine_chat("two", session_id="S") if e.type == "final"]

            assert await asyncio.wait_for(second_turn(), 3.0) == ["turn2-done"]
        finally:
            serve_task.cancel()
            await server.stop()
    _assert_released(service, session)


@pytest.mark.asyncio
async def test_detached_turn_is_cancelled_once_its_grace_runs_out() -> None:
    """Nobody came back: the turn ends through the cancellation path, not by leaking."""
    engine = _StreamingEngine()
    service, session = _service_for(engine)
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        runtime_dir = Path(root) / "runtime"
        server, serve_task = await _start_server(runtime_dir, service, turn_detach_grace_s=0.3)
        client = DaemonClient(get_transport().readiness_path(runtime_dir))
        try:
            request_id = "turn-grace"

            async def first_turn() -> None:
                async for event in client.engine_chat("one", session_id="S", request_id=request_id):
                    await asyncio.Event().wait()

            first = asyncio.create_task(first_turn())
            await asyncio.sleep(0.2)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first

            await asyncio.wait_for(engine.first_turn_closed.wait(), 5.0)
            for _ in range(50):
                if (not session.lock.locked() and not service._active_engines
                        and not server.has_keepalive_work()):
                    break
                await asyncio.sleep(0.02)
            _assert_released(service, session)
            assert not server.has_keepalive_work()

            # A late /attach replays the cancelled turn and says how it ended.
            tail = [e async for e in client.engine_attach(request_id)]
            assert tail[-1].type == "status" and tail[-1].metadata["turn_ended"] == "cancelled"

            async def second_turn() -> list[str]:
                return [e.content async for e in client.engine_chat("two", session_id="S") if e.type == "final"]

            assert await asyncio.wait_for(second_turn(), 3.0) == ["turn2-done"]
        finally:
            serve_task.cancel()
            await server.stop()
    _assert_released(service, session)


@pytest.mark.asyncio
async def test_duplicate_request_id_keeps_the_live_turn_attached() -> None:
    """A client retry with the same id gets the ledger's duplicate answer; the live turn keeps its pump."""
    engine = _StreamingEngine()
    service, session = _service_for(engine)
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        runtime_dir = Path(root) / "runtime"
        server, serve_task = await _start_server(runtime_dir, service)
        client = DaemonClient(get_transport().readiness_path(runtime_dir))
        request_id = "turn-dup"
        try:
            async def first_turn() -> None:
                async for event in client.engine_chat("one", session_id="S", request_id=request_id):
                    await asyncio.Event().wait()

            first = asyncio.create_task(first_turn())
            await asyncio.sleep(0.2)
            retry = [e async for e in client.engine_chat("one", session_id="S", request_id=request_id)]
            assert [e.type for e in retry] == ["status"]
            assert retry[0].metadata["duplicate_request"] is True
            assert request_id in server._turns, "the retry displaced the live turn's pump"

            attach = client.engine_attach(request_id)
            assert (await asyncio.wait_for(anext(attach), 2.0)).content == "tok"
            assert await client.engine_cancel(request_id) is True
            _ = [e async for e in attach]
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            for _ in range(50):
                if not session.lock.locked() and not service._active_engines:
                    break
                await asyncio.sleep(0.02)
            _assert_released(service, session)
        finally:
            serve_task.cancel()
            await server.stop()
    _assert_released(service, session)


@pytest.mark.asyncio
async def test_zero_grace_keeps_the_old_disconnect_behaviour() -> None:
    """With the grace configured off, a disconnect cancels the turn at once."""
    engine = _StreamingEngine()
    service, session = _service_for(engine)
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        runtime_dir = Path(root) / "runtime"
        server, serve_task = await _start_server(runtime_dir, service, turn_detach_grace_s=0.0)
        client = DaemonClient(get_transport().readiness_path(runtime_dir))
        request_id = "turn-nograce"
        try:
            async def first_turn() -> None:
                async for event in client.engine_chat("one", session_id="S", request_id=request_id):
                    await asyncio.Event().wait()

            first = asyncio.create_task(first_turn())
            await asyncio.sleep(0.2)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            await asyncio.wait_for(engine.first_turn_closed.wait(), 2.0)
            for _ in range(50):
                if not session.lock.locked() and not service._active_engines:
                    break
                await asyncio.sleep(0.02)
            _assert_released(service, session)
            tail = [e async for e in client.engine_attach(request_id)]
            assert tail[-1].metadata["turn_ended"] == "cancelled"
        finally:
            serve_task.cancel()
            await server.stop()
    _assert_released(service, session)


@pytest.mark.asyncio
async def test_attach_refuses_a_turn_this_daemon_never_ran() -> None:
    """Re-attaching must never re-run a turn with side effects; unknown is an error."""
    engine = _StreamingEngine()
    service, session = _service_for(engine)
    with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
        runtime_dir = Path(root) / "runtime"
        server, serve_task = await _start_server(runtime_dir, service)
        client = DaemonClient(get_transport().readiness_path(runtime_dir))
        try:
            with pytest.raises(DaemonRpcError) as info:
                _ = [e async for e in client.engine_attach("never-ran")]
            assert engine.turns == 0
            assert "never-ran" in str(info.value)
        finally:
            serve_task.cancel()
            await server.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_observes", [False, True])
async def test_turn_closed_from_a_foreign_context_still_releases_ownership(caller_observes) -> None:
    """Defense in depth: a foreign finalizer frees ownership without changing its caller."""
    from leapflow.daemon.user_observation import outcome_response_enabled

    engine = _StreamingEngine()
    service, session = _service_for(engine)
    stream = service.engine_chat("one", request_id="r1", session_id="S",
                                 observe_outcomes=not caller_observes)
    turn_ctx = contextvars.copy_context()
    token = outcome_response_enabled.set(caller_observes)
    try:
        for _ in range(3):
            await asyncio.create_task(anext(stream), context=turn_ctx)
        assert session.lock.locked() and "r1" in service._active_engines
        assert turn_ctx.get(outcome_response_enabled) is not caller_observes

        await stream.aclose()  # this task's Context, not ``turn_ctx``

        assert outcome_response_enabled.get() is caller_observes
        assert engine.first_turn_closed.is_set(), "engine stream must be closed, not abandoned"
        _assert_released(service, session)
        tail = [chunk async for chunk in service.engine_attach("r1")]
        assert tail[-1].metadata["turn_ended"] == "cancelled"
    finally:
        await stream.aclose()
        outcome_response_enabled.reset(token)


@pytest.mark.asyncio
async def test_completed_turn_restores_its_outcome_transport_capability() -> None:
    from leapflow.daemon.user_observation import outcome_response_enabled

    engine = _StreamingEngine()
    engine.turns = 1
    service, session = _service_for(engine)
    token = outcome_response_enabled.set(True)
    try:
        chunks = [chunk async for chunk in service.engine_chat(
            "two", request_id="r2", session_id="S", observe_outcomes=False)]
        assert any(chunk.content == "turn2-done" for chunk in chunks)
        assert outcome_response_enabled.get() is True
        assert service._engine_request_ledger["r2"]["status"] == "completed"
        _assert_released(service, session)
    finally:
        outcome_response_enabled.reset(token)


@pytest.mark.asyncio
async def test_turn_waiting_on_its_session_says_so() -> None:
    """A turn queued behind its own session's unwinding turn must not look like thinking."""
    engine = _StreamingEngine()
    service, session = _service_for(engine)
    await session.lock.acquire()
    stream = service.engine_chat("two", request_id="r2", session_id="S")
    first = await asyncio.wait_for(anext(stream), 1.0)
    assert first.event_type == "status" and first.metadata.get("session_busy") is True
    await stream.aclose()
    session.lock.release()
    _assert_released(service, session)


@pytest.mark.asyncio
async def test_engine_cancel_with_request_id_targets_only_that_turn() -> None:
    """Concurrent TUIs share leapd: one client's /cancel must not cancel another's turn."""
    mine, theirs, template = _StreamingEngine(), _StreamingEngine(), _StreamingEngine()
    service = RuntimeLeapService(SimpleNamespace(llm_context_length=100))
    service._ctx = SimpleNamespace(engine=template)
    service._active_engines = {"mine": mine, "theirs": theirs}

    assert await service.engine_cancel("mine") is True
    assert (mine.cancel_calls, theirs.cancel_calls) == (1, 0)

    # An already-finished turn is a no-op, never a fallback to someone else's engine.
    assert await service.engine_cancel("gone") is False
    assert (mine.cancel_calls, theirs.cancel_calls, template.cancel_calls) == (1, 0, 0)


@pytest.mark.asyncio
async def test_client_engine_chat_uses_caller_request_id(monkeypatch) -> None:
    """The TUI names its turn so ``engine_cancel(request_id)`` can target it."""
    import json

    from leapflow.daemon import client as client_mod

    sent: list[dict[str, Any]] = []

    async def fake_open(self: DaemonClient) -> tuple[object, object]:
        return object(), object()

    async def fake_send(writer: object, text: str) -> None:
        sent.append(json.loads(text))

    async def fake_read(self: DaemonClient, reader: object) -> dict[str, Any]:
        return {"id": sent[-1]["id"]}

    async def fake_close(writer: object) -> None:
        return None

    monkeypatch.setattr(DaemonClient, "_open", fake_open)
    monkeypatch.setattr(DaemonClient, "_read_payload", fake_read)
    monkeypatch.setattr(client_mod, "_send", fake_send)
    monkeypatch.setattr(client_mod, "_close_writer", fake_close)

    client = DaemonClient(Path("/tmp/leapd-test.sock"))
    _ = [e async for e in client.engine_chat("hi", request_id="turn-42")]
    _ = [e async for e in client.engine_chat("hi")]
    assert sent[0]["id"] == "turn-42"
    assert sent[1]["id"] and sent[1]["id"] != "turn-42"


@pytest.mark.asyncio
async def test_engine_cancel_interrupts_an_in_flight_loop_await() -> None:
    """``cancel()`` must reach the running loop task, not only set a flag it checks later."""
    from leapflow.engine.engine import AgentEngine

    entered = asyncio.Event()

    class _Stub:
        _active_task = None
        _cancel_requested = False
        _current_turn_id = ""
        _tool_execution_ledger = None

        def __init__(self) -> None:
            self._child_tasks = set()

        def _build_root_frame(self, user_text: str, *, enable_thinking: bool = False) -> object:
            return object()

        async def _run_agent_loop(self, frame: object, *, sink: Any) -> None:
            entered.set()
            await asyncio.Event().wait()  # a long LLM call or tool

    stub = _Stub()
    stream = AgentEngine._stream_via_sink(stub, "hi")  # type: ignore[arg-type]
    first = asyncio.create_task(anext(stream))
    await asyncio.wait_for(entered.wait(), 1.0)
    assert stub._active_task is not None

    AgentEngine.cancel(stub)  # type: ignore[arg-type]
    event = await asyncio.wait_for(first, 1.0)
    assert event.type == "error" and event.content == "Cancelled by user."
    with pytest.raises(StopAsyncIteration):
        await anext(stream)
    assert stub._active_task is None


def test_cancelled_turn_notice_says_what_the_interrupted_calls_left() -> None:
    """A cancellation is the last thing a stopped turn says: it carries the tools' own account."""
    from leapflow.engine._stream_helpers import cancelled_turn_notice

    def _ledger(*records: SimpleNamespace) -> SimpleNamespace:
        return SimpleNamespace(snapshot=lambda *, turn_id: records if turn_id else ())

    note = "yahboom/piper_cell motion.sequence run 58dbb49b halted (arm: holding). Re-check the scene."
    ledger = _ledger(
        SimpleNamespace(tool_name="hw_recipe_relocate", result={"cancellation_notes": [note]}),
        SimpleNamespace(tool_name="web_fetch", result={"side_effect_uncertain": True}),
        SimpleNamespace(tool_name="file_read", result={"ok": False}),
    )

    notice, metadata = cancelled_turn_notice(ledger, "turn-3")

    uncertain = "`web_fetch` may already have taken effect; check its state before repeating it."
    assert notice == "Cancelled by user. " + note + " " + uncertain
    assert metadata == {"cancelled": True, "cancellation_notes": [note, uncertain]}
    assert cancelled_turn_notice(_ledger(), "turn-3") == ("Cancelled by user.", None)
    assert cancelled_turn_notice(ledger, "") == ("Cancelled by user.", None)
