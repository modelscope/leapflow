# Copyright (c) Alibaba, Inc. and its affiliates.
"""Regression tests: LeapBoard must observe the session that opened it.

Root cause of "board opens, status bar shows watch, page stays empty":
conversation state lives on per-session engines from ``SessionRegistry``, but
``SessionCoordinator.get_history`` read ``ctx.engine`` — the *base* engine,
which is only a template and never carries a conversation. The session-analysis
watch therefore analyzed an empty transcript, produced no useful finding, and
the board had nothing to render.

Validates:
- the registry exposes read-only lookup (``get``) and a "current session"
  fallback (``most_recent``) without materializing engines
- history resolves the requested session's engine, then the most recently
  active one, and only falls back to the base engine (in-process mode)
- ``/board`` binds the caller's session id into the watch params
- the session producer forwards that bound id when reading history
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from leapflow.daemon.session_coordinator import SessionCoordinator
from leapflow.daemon.session_registry import SessionRegistry


class _Wm:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self._messages = messages

    def as_chat_messages(self) -> list[dict[str, Any]]:
        return list(self._messages)


class _Engine:
    def __init__(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        self._current_session_id = session_id
        self._wm = _Wm(messages)
        self.turn_count = len(messages)
        self.context_token_count = 100 * len(messages)


def _registry(base: Any) -> SessionRegistry:
    return SessionRegistry(
        base_engine=base,
        build_engine=lambda b, sid, wm, root: _Engine(sid, [{"role": "user", "content": f"hi from {sid}"}]),
        build_working_memory=lambda: None,
    )


# ── SessionRegistry read-only lookup ─────────────────────────────────


def test_registry_get_does_not_create_and_most_recent_tracks_activity() -> None:
    base = _Engine("", [])
    registry = _registry(base)

    assert registry.get("absent") is None
    assert registry.most_recent_any_client() is None
    assert registry.active_count() == 0  # lookups must not materialize engines

    first = asyncio.run(registry.acquire("s1", workspace_root="/tmp"))
    second = asyncio.run(registry.acquire("s2", workspace_root="/tmp"))

    assert registry.get("s1") is first
    # s2 was acquired last, so it is the most recent across all clients.
    assert registry.most_recent_any_client() is second
    first.touch()
    assert registry.most_recent_any_client() is first


# ── get_history resolves the right engine ────────────────────────────


def test_history_reads_requested_session_not_base_engine() -> None:
    """The regression: base engine carries no conversation."""
    base = _Engine("", [])  # base is a template: empty transcript
    coordinator = SessionCoordinator()
    registry = _registry(base)
    coordinator._session_registry = registry
    asyncio.run(registry.acquire("tui-a", workspace_root="/tmp"))
    asyncio.run(registry.acquire("tui-b", workspace_root="/tmp"))

    ctx = SimpleNamespace(engine=base, _conversation_store=None)
    history = asyncio.run(coordinator.get_history(ctx, None, session_id="tui-a"))

    assert history["session_id"] == "tui-a"
    assert [m["content"] for m in history["messages"]] == ["hi from tui-a"]


def test_history_falls_back_to_most_recent_session_when_id_absent() -> None:
    base = _Engine("", [])
    coordinator = SessionCoordinator()
    registry = _registry(base)
    coordinator._session_registry = registry
    asyncio.run(registry.acquire("older", workspace_root="/tmp"))
    asyncio.run(registry.acquire("newest", workspace_root="/tmp"))

    ctx = SimpleNamespace(engine=base, _conversation_store=None)
    history = asyncio.run(coordinator.get_history(ctx, None))

    assert history["session_id"] == "newest"


def test_history_uses_base_engine_without_registry() -> None:
    """In-process mode: ctx.engine *is* the conversation engine."""
    engine = _Engine("in-proc", [{"role": "user", "content": "local"}])
    coordinator = SessionCoordinator()
    ctx = SimpleNamespace(engine=engine, _conversation_store=None)

    history = asyncio.run(coordinator.get_history(ctx, None))

    assert history["session_id"] == "in-proc"
    assert [m["content"] for m in history["messages"]] == ["local"]


def test_resolve_session_engine_handles_missing_context() -> None:
    coordinator = SessionCoordinator()
    assert coordinator.resolve_session_engine(None) == (None, "")


# ── /board binds the caller's session into the watch ─────────────────


class _Monitors:
    def __init__(self) -> None:
        self.armed_params: dict[str, Any] = {}
        self.scheduled: list[tuple[str, bool]] = []

    def list_watches(self) -> list[Any]:
        return []

    async def arm_watch(self, spec: Any) -> Any:
        self.armed_params = dict(spec.params or {})
        return SimpleNamespace(watch_id="w-session", name="Session", domain="session")

    def schedule_watch_once(self, watch_id: str, *, force: bool = False) -> None:
        self.scheduled.append((watch_id, force))


@pytest.mark.asyncio
async def test_board_open_binds_caller_session_id_into_watch_params() -> None:
    from leapflow.cli.commands.slash_handlers import command_execute

    monitors = _Monitors()
    ctx = SimpleNamespace(monitors=monitors, settings=None, engine=None)

    payload = await command_execute(ctx, "board", "", session_id="tui-caller")

    assert payload["ok"] is True and payload["view"] == "dashboard"
    assert monitors.armed_params.get("session_id") == "tui-caller"
    assert monitors.scheduled == [("w-session", True)]


# ── producer forwards the bound session id ───────────────────────────


@pytest.mark.asyncio
async def test_session_producer_reads_the_bound_session() -> None:
    from leapflow.monitor.session_producer import SessionAnalysisProducer
    from leapflow.monitor.types import ProducerContext, WatchSpec

    requested: list[str] = []

    class _Services:
        async def session_history(self, session_id: str = "") -> dict[str, Any]:
            requested.append(session_id)
            return {
                "session_id": session_id,
                "turn_count": 3,
                "token_count": 10,
                "messages": [{"role": "user", "content": "q"}],
                "artifacts": [],
            }

        async def analyze_session(self, messages, *, prior=None, artifacts=None):
            return {"story": "analyzed"}

        async def should_refresh(self, messages) -> bool:
            return True

    producer = SessionAnalysisProducer()
    spec = WatchSpec(
        name="Session", domain="session", trigger_expr="2m",
        params={"session_id": "tui-bound"}, watch_id="w1",
    )
    findings = await producer.observe(
        ProducerContext(spec=spec, now=1000.0, run_count=0, last_run_at=0.0,
                        services=_Services(), force=True)
    )

    assert requested == ["tui-bound"]
    assert len(findings) == 1
    assert findings[0].payload["story"] == "analyzed"


@pytest.mark.asyncio
async def test_session_producer_tolerates_legacy_history_signature() -> None:
    """A host predating the session-scoped signature must still work."""
    from leapflow.monitor.session_producer import SessionAnalysisProducer
    from leapflow.monitor.types import ProducerContext, WatchSpec

    class _LegacyServices:
        async def session_history(self) -> dict[str, Any]:  # no session_id param
            return {
                "session_id": "legacy", "turn_count": 1, "token_count": 5,
                "messages": [{"role": "user", "content": "q"}], "artifacts": [],
            }

        async def analyze_session(self, messages, *, prior=None, artifacts=None):
            return {"story": "legacy ok"}

        async def should_refresh(self, messages) -> bool:
            return True

    producer = SessionAnalysisProducer()
    spec = WatchSpec(
        name="Session", domain="session", trigger_expr="2m",
        params={"session_id": "ignored-by-legacy-host"}, watch_id="w2",
    )
    findings = await producer.observe(
        ProducerContext(spec=spec, now=1000.0, run_count=0, last_run_at=0.0,
                        services=_LegacyServices(), force=True)
    )

    assert len(findings) == 1
    assert findings[0].payload["story"] == "legacy ok"


async def test_runtime_rpc_resolves_named_workspace_without_execution_slot(tmp_path: Any) -> None:
    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.hardware.observability.runtime import record_tool_observations

    base = _Engine("", [])
    registry = _registry(base)
    service = RuntimeLeapService(SimpleNamespace())
    service._ctx = SimpleNamespace(engine=base, _hardware_registry=None)
    service._session_coordinator._session_registry = registry
    a = await registry.acquire("client-a", workspace_root=tmp_path / "a")
    b = await registry.acquire("client-b", workspace_root=tmp_path / "b")
    for owned, run in ((a, "run-a"), (b, "run-b")):
        owned.engine._current_turn_id = run
        record_tool_observations(owned.engine, {"device_id": "arm", "channel_id": "position",
                                              "value": 1, "frame_id": run})
    # Busy task observation must not wait for, acquire, or cancel its execution lock.
    async with a.lock, b.lock:
        first, second = await asyncio.gather(
            service.hardware_runtime_snapshot(session_id="client-a", workspace_root=str(a.workspace_root)),
            service.hardware_runtime_snapshot(session_id="client-b", workspace_root=str(b.workspace_root)),
        )
        assert first["session_id"] == "client-a" and first["run_id"] == "run-a"
        assert second["session_id"] == "client-b" and second["run_id"] == "run-b"
        assert "run-b" not in repr(first) and "run-a" not in repr(second)
        assert a.lock.locked() and b.lock.locked()
    assert (await service.hardware_runtime_snapshot())["code"] == "session_not_found"
    assert (await service.hardware_runtime_snapshot(session_id="missing"))["code"] == "session_not_found"
    assert (await service.hardware_runtime_snapshot(session_id="client-b",
            workspace_root=str(a.workspace_root)))["code"] == "scope_mismatch"
    assert (await service.hardware_runtime_snapshot(session_id="client-a"))["code"] == "scope_mismatch"
    assert registry.active_count() == 2


async def test_runtime_rpc_uses_existing_method_registry_and_client_request(tmp_path: Any) -> None:
    from leapflow.daemon.client import DaemonClient
    from leapflow.daemon.protocol import METHOD_REGISTRY

    assert METHOD_REGISTRY["hardware.runtime_snapshot"] == "hardware_runtime_snapshot"

    class Client(DaemonClient):
        async def request(self, method: str, params: Any = None, **kwargs: Any) -> Any:
            assert method == "hardware.runtime_snapshot"
            assert params == {"session_id": "a", "run_id": "r", "sources": ["arm.joint"],
                              "after": 7, "workspace_root": str(tmp_path)}
            return {"ok": True, "schema_version": 1}

    client = Client(tmp_path / "leapd.sock")
    reply = await client.hardware_runtime_snapshot("a", "r", ["arm.joint"], 7, str(tmp_path))
    assert reply["ok"]


async def test_runtime_board_mints_only_named_workspace_scope_and_reuses_tabs(tmp_path: Any) -> None:
    from leapflow.daemon.service import RuntimeLeapService

    base = _Engine("", [])
    registry = _registry(base)
    service = RuntimeLeapService(SimpleNamespace())
    service._ctx = SimpleNamespace(engine=base, _hardware_registry=None)
    service._session_coordinator._session_registry = registry
    a = await registry.acquire("client-a", workspace_root=tmp_path / "a")
    b = await registry.acquire("client-b", workspace_root=tmp_path / "b")
    a.engine._current_turn_id, b.engine._current_turn_id = "run-a", "run-b"
    async with a.lock, b.lock:
        first, second = await asyncio.gather(
            service.command_execute("board", "runtime", "client-a", str(a.workspace_root)),
            service.command_execute("board runtime", "", "client-b", str(b.workspace_root)))
        assert first["runtime_key"] != second["runtime_key"]
        assert "watch_id" not in first and "watch_id" not in second
        again = await service.command_execute("board", "runtime", "client-a", str(a.workspace_root))
        assert again["runtime_key"] == first["runtime_key"]
        assert a.lock.locked() and b.lock.locked()
    assert not (await service.command_execute("board", "runtime", "client-a", str(b.workspace_root)))["ok"]
    assert not (await service.command_execute("board", "runtime"))["ok"]
    params = {"session_id": "client-a", "workspace_root": str(a.workspace_root)}
    assert (await service.hardware_runtime_snapshot(**params, runtime_key=first["runtime_key"]))["ok"]
    denial = await service.hardware_runtime_snapshot(**params, runtime_key=second["runtime_key"])
    assert denial == {"ok": False, "code": "scope_denied", "schema_version": 1}
    a.engine._runtime_view_key = (first["runtime_key"], 0.0)
    assert (await service.hardware_runtime_snapshot(**params, runtime_key=first["runtime_key"]))["code"] == "scope_denied"
    assert registry.active_count() == 2


@pytest.mark.parametrize("initialized", [False, True])
async def test_runtime_board_opens_two_fresh_clients_before_any_task(
    tmp_path: Any, monkeypatch: Any, initialized: bool,
) -> None:
    from leapflow.daemon.service import RuntimeLeapService

    settings = SimpleNamespace(llm_context_length=100, workspace_root=tmp_path)
    base = _Engine("", [])
    base._settings = settings
    monkeypatch.setattr("leapflow.engine.session.session_factory.build_session_engine",
                        lambda base, *, session_id, working_memory, workspace_root: _Engine(session_id, []))
    service = RuntimeLeapService(settings)
    service._ctx = SimpleNamespace(engine=base, settings=settings, _hardware_registry=None)
    if initialized:
        service._ensure_session_registry(base)
    # Browser observation cannot create either client's session or bearer.
    assert (await service.hardware_runtime_snapshot(session_id="fresh-a",
            workspace_root=str(tmp_path / "a")))["code"] == "session_not_found"
    first, second = await asyncio.gather(
        service.command_execute("board", "runtime", "fresh-a", str(tmp_path / "a")),
        service.command_execute("board runtime", "", "fresh-b", str(tmp_path / "b")))
    registry = service._session_coordinator.registry
    assert registry.active_count() == 2
    assert first["ok"] and second["ok"]
    assert first["runtime_key"] != second["runtime_key"]
    for reply, sid, workspace in ((first, "fresh-a", tmp_path / "a"),
                                  (second, "fresh-b", tmp_path / "b")):
        assert reply["session_id"] == sid
        assert reply["workspace_root"] == str(workspace.resolve())
        assert "watch_id" not in reply
        owned = registry.get(sid)
        assert owned.engine.turn_count == 0 and not owned.lock.locked()
        snapshot = await service.hardware_runtime_snapshot(session_id=sid,
            workspace_root=reply["workspace_root"], runtime_key=reply["runtime_key"])
        assert snapshot["ok"] and snapshot["status"] == "idle" and snapshot["run_id"] == ""
        assert snapshot["session_id"] == sid
        # The next task uses the same engine and workspace, not a Board-only session.
        assert await registry.acquire(sid, workspace) is owned
    assert base._current_session_id == "" and base.turn_count == 0
    assert (await service.hardware_runtime_snapshot(session_id="fresh-b",
            workspace_root=second["workspace_root"], runtime_key=first["runtime_key"]))["code"] == "scope_denied"


async def test_runtime_board_restores_named_history_after_daemon_restart(tmp_path: Any) -> None:
    from leapflow.daemon.service import RuntimeLeapService

    settings = SimpleNamespace(workspace_root=tmp_path)
    loads = []

    class Engine(_Engine):
        def load_session(self, sid: str) -> bool:
            loads.append(sid)
            self._wm = _Wm([{"role": "user", "content": "retained task"}])
            return True

    store = SimpleNamespace(get_session=lambda sid: SimpleNamespace(cwd=str(tmp_path))
                            if sid == "retained" else None)
    base = _Engine("", [])
    base._settings, base._conversation_store = settings, store
    service = RuntimeLeapService(settings)
    service._ctx = SimpleNamespace(engine=base, settings=settings, _conversation_store=store,
                                   _hardware_registry=None)
    # Replacing the registry models a daemon restart, with only persisted history left.
    keys = []
    for _ in range(2):
        registry = SessionRegistry(base_engine=base,
            build_engine=lambda b, sid, wm, root: Engine(sid, []), build_working_memory=lambda: None)
        service._session_coordinator._session_registry = registry
        reply = await service.command_execute("board", "runtime", "retained", str(tmp_path))
        assert reply["ok"] and reply["session_id"] == "retained"
        owned = registry.get("retained")
        assert owned.engine._wm.as_chat_messages()[0]["content"] == "retained task"
        assert not owned.lock.locked()
        again = await service.command_execute("board", "runtime", "retained", str(tmp_path))
        assert again["runtime_key"] == reply["runtime_key"]
        keys.append(reply["runtime_key"])
        snapshot = await service.hardware_runtime_snapshot(session_id="retained",
            workspace_root=str(tmp_path), runtime_key=reply["runtime_key"])
        assert snapshot["ok"] and snapshot["status"] == "idle"
        assert snapshot["run_id"] == ""  # Do not invent live task evidence after restart.
    assert loads == ["retained", "retained"] and keys[0] != keys[1]
    assert (await service.hardware_runtime_snapshot(session_id="retained",
            workspace_root=str(tmp_path), runtime_key=keys[0]))["code"] == "scope_denied"


async def test_runtime_board_rejects_persisted_cross_workspace_resume_before_loading(tmp_path: Any) -> None:
    from leapflow.daemon.service import RuntimeLeapService

    base = _Engine("", [])
    base._conversation_store = SimpleNamespace(get_session=lambda sid: SimpleNamespace(cwd=str(tmp_path / "a")))
    service = RuntimeLeapService(SimpleNamespace())
    service._ctx = SimpleNamespace(engine=base)
    reply = await service.command_execute("board", "runtime", "retained", str(tmp_path / "b"))
    assert not reply["ok"] and reply["code"] == "workspace_mismatch"
    assert "--resume" in reply["error"] and str(tmp_path / "a") in reply["error"]
    assert "runtime_key" not in reply
    assert service._session_coordinator.registry is None


async def test_runtime_board_reopens_its_unloaded_idle_session(tmp_path: Any) -> None:
    from leapflow.daemon.service import RuntimeLeapService

    base = _Engine("", [])
    registry = _registry(base)
    service = RuntimeLeapService(SimpleNamespace())
    service._ctx = SimpleNamespace(engine=base, _hardware_registry=None)
    service._session_coordinator._session_registry = registry
    await registry.acquire("other-client", tmp_path / "other")
    first = await service.command_execute("board", "runtime", "idle-client", str(tmp_path))
    previous = registry.get("idle-client")
    previous.last_active -= registry._idle_ttl_s + 1
    registry._evict_idle()
    assert registry.get("idle-client") is None
    assert (await service.hardware_runtime_snapshot(session_id="idle-client",
            workspace_root=str(tmp_path), runtime_key=first["runtime_key"]))["code"] == "session_not_found"
    second = await service.command_execute("board", "runtime", "idle-client", str(tmp_path))
    assert second["ok"] and second["session_id"] == first["session_id"]
    assert second["runtime_key"] != first["runtime_key"]
    assert registry.get("idle-client") is not previous
    assert registry.get("other-client").workspace_root == (tmp_path / "other").resolve()


async def _runtime_fixture_client(*, legacy: bool = False, cached_size: tuple[int, int] = (320, 180)) -> Any:
    """Hermetic production-server fixture for browser and scoped media contract checks."""
    import base64
    import io
    import math
    import time
    from PIL import Image
    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.engine.tools.tool_attachments import ToolAttachment
    from leapflow.hardware.context import Channel, HardwareContext, Representation
    from leapflow.hardware.observability.runtime import record_image_presentations, record_tool_observations
    from leapflow.hardware.preview import PreviewBroker
    from leapflow.hardware.transport import FrameReading, Reading
    from leapflow.hardware.risk import build_risk_classifier
    from leapflow.security.approval import ApprovalDecision
    from leapflow.security.orchestrator import ApprovalOrchestrator
    from leapflow.daemon.service import _consent_for_observation

    class CachedRegistry:
        frame_observe_supported = True
        started = time.monotonic()
        broker = None
        acquisitions = 0

        def __init__(self) -> None:
            self.devices = [HardwareContext(device_id="arm", display_name="Synthetic controller", device_class="robot",
                channels=tuple(Channel(f"joint.{i}", quantity="angle", unit="rad", sample_rate_hz=5) for i in range(3))
                    + (Channel("joints", quantity="angle", unit="rad", sample_rate_hz=5),)),
                HardwareContext(device_id="host", display_name="Synthetic node", device_class="host", channels=(
                    Channel("cpu", quantity="cpu", unit="%", sample_rate_hz=.2),
                    Channel("rss", quantity="rss", unit="MiB", sample_rate_hz=.2)))]
            for session in ("s1", "s2"):
                self.devices.append(HardwareContext(device_id=session + "_camera", display_name="Synthetic " + session,
                    device_class="camera", channels=tuple(Channel(channel, quantity="image_frame", sample_rate_hz=5,
                        representation=Representation.FRAME.value, privacy="environment",
                        media_type="image/jpeg") for channel in ("rgb", "depth"))))
            self.images, self.frame_metadata = {}, {}
            for session, color in (("s1", "#95704b"), ("s2", "#2c6fa5")):
                for channel in ("rgb", "depth"):
                    output = io.BytesIO()
                    image = Image.new("RGB", cached_size, color if channel == "rgb" else "#a24c62")
                    if cached_size != (320, 180):
                        # Deterministic textured cached input exercises real resizing
                        # without a camera producer, capture, or sampling change.
                        import random
                        texture = Image.frombytes("L", cached_size, random.Random(7).randbytes(cached_size[0] * cached_size[1])).convert("RGB")
                        image = Image.blend(image, texture, .25)
                    image.save(output, format="JPEG")
                    key = (session + "_camera", channel)
                    if channel == "depth":
                        from array import array
                        from leapflow.hardware.ros2_image import encode_depth_preview

                        # Synthetic measured depth, rendered by the production encoder.
                        width, height = cached_size
                        raw = array("H", [200 + int(1300 * x / max(1, width - 1))
                            for x in range(width)] * height)
                        preview = encode_depth_preview(SimpleNamespace(width=width, height=height,
                            encoding="16UC1", step=width * 2, is_bigendian=False, data=raw.tobytes()),
                            depth_scale_m=.001, max_width=width)
                        self.images[key], self.frame_metadata[key] = preview.data, dict(preview.metadata)
                    else:
                        self.images[key] = output.getvalue()

        def contexts(self) -> Any:
            return tuple(self.devices)

        def context(self, device: str) -> Any:
            return next((d for d in self.devices if d.device_id == device), None)

        def get_open_transport(self, device: str) -> Any:
            return self

        def opened_devices(self) -> Any:
            return tuple(d.device_id for d in self.devices)

        def active_previews(self) -> Any:
            return ()

        settings = SimpleNamespace()

        def channel_summary(self, device: str, channel: str) -> Any:
            sample = self.latest_sample(device, channel)
            return {"latest": sample.value, "quality": sample.quality, "samples": sample.sequence}

        def cached_samples(self, device: str, channel: str, *, limit: int = 128) -> Any:
            from dataclasses import replace
            sample = self.latest_sample(device, channel)
            return (replace(sample, monotonic_at=time.monotonic() - .1),)

        def latest_sample(self, device: str, channel: str) -> Any:
            elapsed = time.monotonic() - self.started
            value = ([math.sin(elapsed + i) for i in range(3)] if channel == "joints"
                else math.sin(elapsed + int(channel[-1]))) if device == "arm" else 3.2 if channel == "cpu" else 28.4
            return Reading(device, channel, value, sequence=int(elapsed * 5) + 1, sequence_scope="channel", rate_timebase="local")

        def device_io(self, device: str) -> Any:
            from contextlib import asynccontextmanager
            @asynccontextmanager
            async def lock() -> Any:
                yield
            return lock()

        async def transport(self, device: str) -> Any:
            return self

        async def read(self, channel: str) -> Any:
            self.acquisitions += 1
            await asyncio.sleep(.01)  # identical simulated task I/O in both arms
            return Reading("arm", channel, 1.0, sequence=self.acquisitions)

        async def read_frame(self, device: str, channel: str, **kwargs: Any) -> Any:
            assert kwargs.get("cache_only"), "The fixture must never exercise active acquisition"
            return FrameReading(device, channel, self.images[(device, channel)], width=cached_size[0], height=cached_size[1],
                sequence=int((time.monotonic() - self.started) * 5), metadata=self.frame_metadata.get((device, channel), {}))

    hardware = CachedRegistry()
    hardware.preview_broker = hardware._preview_broker = PreviewBroker(hardware)
    base = _Engine("", [])
    registry = _registry(base)
    service = RuntimeLeapService(SimpleNamespace())
    class FixtureHuman:
        async def request_approval(self, request: Any) -> Any:
            return ApprovalDecision.ALLOW_SESSION

    service._ctx = SimpleNamespace(engine=base, _hardware_registry=hardware,
        _approval_orchestrator=ApprovalOrchestrator(FixtureHuman(), risk_classifier=build_risk_classifier(hardware)))
    service._session_coordinator._session_registry = registry
    for session in ("s1", "s2"):
        # The synthetic human grants only this session's cameras at the production
        # consent seam. Runtime observation must reuse, never broaden these grants.
        for channel in ("rgb", "depth"):
            assert await _consent_for_observation(service.context, hardware, session + "_camera", channel,
                                                  session_id=session) is None
        owned = await registry.acquire(session, workspace_root="/tmp/runtime-" + session)
        owned.engine._current_turn_id = "r" + session[-1]
        owned.engine._runtime_view_key = ("fixture-" + session, time.monotonic() + 3600)
        image = ToolAttachment("snapshot-" + session, "hw_skill_run", "image/jpeg",
            base64.b64encode(hardware.images[(session + "_camera", "rgb")]).decode(), observation={
                "source": session + "_camera.rgb", "device_id": session + "_camera", "channel_id": "rgb",
                "frame_id": "consumed-" + session, "observed_at": time.time()})
        record_image_presentations(owned.engine, [(image, "included_in_context")])
        record_tool_observations(owned.engine, {"reading": hardware.latest_sample("arm", "joint.0").to_dict()}, phase="inspect")

    class Client:
        broker = hardware.preview_broker
        runtime_service = service
        unavailable = False

        async def hardware_runtime_snapshot(self, **params: Any) -> Any:
            if self.unavailable:
                raise ConnectionError("Synthetic daemon link loss at the client boundary")
            if legacy:
                return {"ok": False, "code": "rpc_unavailable"}
            return await service.hardware_runtime_snapshot(**params)

        async def hardware_inventory(self) -> Any:
            return await service.hardware_inventory()

        async def hardware_device(self, device: str) -> Any:
            return await service.hardware_device(device)

        async def hardware_frame(self, device: str, channel: str, **params: Any) -> Any:
            params.pop("on_stream_event", None)
            return await service.hardware_frame(device, channel, **params)

        async def hardware_preview_stream(self, device: str, channel: str, **params: Any) -> Any:
            from contextlib import aclosing
            params.pop("on_stream_event", None)
            async with aclosing(service.hardware_preview_stream(device, channel, **params)) as stream:
                async for chunk in stream:
                    yield chunk.metadata

    return Client()


async def test_runtime_node_pressure_limits_only_observer_and_recovers() -> None:
    import time
    from leapflow.hardware.preview import _ObserverPressure
    from leapflow.hardware.transport import TransportError

    pressure = _ObserverPressure(confirm_samples=2, recovery_s=1)
    for tick in range(4):
        pressure.observe(float(tick), .1)
        pressure.idle(float(tick) + .1)
        assert pressure.work_ms == 100  # status polls preserve measured cost
    assert pressure.fidelity == "last"
    pressure.observe(3.5, 0)
    pressure.observe(4.2, 0)
    assert pressure.fidelity == "economy"
    pressure.observe(5.2, 0)
    assert pressure.fidelity == "balanced"
    fixture = await _runtime_fixture_client()
    broker = fixture.broker
    try:
        first = await broker.observed_frame("s1_camera", "rgb")
        broker._observer_pressure.level = 2
        assert await broker.observed_frame("s1_camera", "rgb") is first
        with pytest.raises(TransportError):
            await broker.observed_frame("s1_camera", "depth")
        assert (await fixture.runtime_service.hardware_read("arm", "joint.0", session_id="s1"))["ok"]
        assert broker._registry.acquisitions == 1 and not broker._leases
        broker._observer_pressure.recovery_s = 1
        broker._observer_pressure.headroom_since = time.monotonic() - 2
        snapshot = await fixture.hardware_runtime_snapshot(session_id="s1", workspace_root="/tmp/runtime-s1",
            runtime_key="fixture-s1")
        assert snapshot["node_observer"]["fidelity"] == "economy"
        assert snapshot["node_observer"]["pending_codecs"] == 0
    finally:
        await broker.close()


async def test_runtime_private_cached_extrema_are_redacted_without_existing_consent() -> None:
    from dataclasses import replace
    from leapflow.hardware.observability.runtime import build_runtime_snapshot

    fixture = await _runtime_fixture_client()
    hardware = fixture.broker._registry
    arm = hardware.context("arm")
    hardware.devices[0] = replace(arm, channels=tuple(replace(c, privacy="personal") for c in arm.channels))
    owned = fixture.runtime_service._session_coordinator._session_registry.get("s1")
    # Prove that there are values/extrema to redact, using the actual projection.
    baseline = build_runtime_snapshot(hardware, owned.engine, session_id="s1", sources=["arm.joints"])
    assert baseline["sources"][0]["cached_points"] and baseline["sources"][0]["value"]
    try:
        snapshot = await fixture.hardware_runtime_snapshot(session_id="s1", workspace_root="/tmp/runtime-s1",
            runtime_key="fixture-s1", sources=["arm.joints", "arm.joint.0"])
        assert snapshot["ok"]
        for source in snapshot["sources"]:
            assert source["availability"] == "consent_required"
            assert source["value"] is None and not source["cached_points"] and not source["reading"]
            assert source["acquired_hz"] is None and source["consumed_hz"] is None
            assert not source["counts"] and source["last_consumed"] is None
        assert not snapshot["references"] and not snapshot["statistics"]["source_phases"]
    finally:
        await fixture.broker.close()


async def test_runtime_redacts_hidden_private_references_but_keeps_shared_attachment() -> None:
    from dataclasses import replace
    from leapflow.hardware.observability.runtime import record_runtime_update
    from leapflow.hardware.context import Channel

    fixture = await _runtime_fixture_client()
    hardware = fixture.broker._registry
    owned = fixture.runtime_service._session_coordinator._session_registry.get("s1")
    fixture.runtime_service.context._approval_orchestrator = None
    arm = hardware.context("arm")
    hardware.devices[hardware.devices.index(arm)] = replace(arm, channels=tuple(
        Channel(f"joint.{i}", privacy="personal" if i == 0 else "none") for i in range(15)))
    record_runtime_update(owned.engine, {"observations": [
        {"device_id": "arm", "channel_id": f"joint.{i}", "value": i, "observed_at": 123,
         "quality": "ok"} for i in range(15)]}, run_id="r1")
    camera = hardware.context("s1_camera")
    hardware.devices[hardware.devices.index(camera)] = replace(camera,
        channels=tuple(replace(c, privacy="personal") for c in camera.channels))
    record_runtime_update(owned.engine, {"skill_id": "perceive.survey", "observations": [
        {"device_id": "s1_camera", "frame_id": "private-capture", "observed_at": 123,
         "quality": "ok", "acquisition_kind": "rgbd"},
        {"device_id": "s1_camera", "channel_id": "depth", "value": 1, "observed_at": 123}]}, run_id="r1")
    try:
        # Explicit selection must preserve the existing consent redaction.
        snapshot = await fixture.hardware_runtime_snapshot(session_id="s1", workspace_root="/tmp/runtime-s1",
            runtime_key="fixture-s1", sources=["arm.joint.0"])
        assert snapshot["ok"] and all(r["device_id"] == "arm" for r in snapshot["sources"])
        full = await fixture.hardware_runtime_snapshot(session_id="s1", workspace_root="/tmp/runtime-s1",
            runtime_key="fixture-s1")
        assert not any(r["source"] == "arm.joint.0" for r in full["sources"])
        assert not any(r["source"] == "arm.joint.0" for r in full["references"])
        assert not any(r["frame_id"] == "private-capture" for r in full["references"])
        assert not any(r["channel_id"] == "depth" for r in full["references"])
        assert any(r["image_reference"] for r in full["references"] if r.get("image_reference"))
        assert full["consumed_images"][0]["frame_id"] == "consumed-s1"
    finally:
        await fixture.broker.close()


async def test_runtime_disposal_retires_only_its_exact_thumbnail_cache() -> None:
    from leapflow.hardware.observability.runtime import discard_runtime

    fixture = await _runtime_fixture_client()
    try:
        refs = {}
        for session in ("s1", "s2"):
            scope = {"session_id": session, "workspace_root": "/tmp/runtime-" + session,
                     "runtime_key": "fixture-" + session}
            snapshot = await fixture.hardware_runtime_snapshot(**scope)
            refs[session] = snapshot["consumed_images"][0]
            frame = await fixture.hardware_frame("", "", cache_only=True, image_reference=refs[session]["image_reference"], **scope)
            assert frame["ok"]
        owned = fixture.runtime_service._session_coordinator._session_registry.get("s1")
        discard_runtime(owned.engine)
        assert ("runtime_attachment", refs["s1"]["image_reference"]) not in fixture.broker._observer_frames
        assert ("runtime_attachment", refs["s2"]["image_reference"]) in fixture.broker._observer_frames
        assert not fixture.broker._leases and fixture.broker._registry.acquisitions == 0
    finally:
        await fixture.broker.close()


async def test_runtime_existing_http_and_binary_media_endpoints_preserve_exact_scope() -> None:
    import json
    import time
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from leapflow.dashboard.server import DashboardServer

    fixture = await _runtime_fixture_client()
    board = DashboardServer(client=fixture, token="fixture")
    browser = TestClient(TestServer(board.build_app()))
    await browser.start_server()
    params = {"token": "fixture", "session_id": "s1", "workspace_root": "/tmp/runtime-s1",
              "runtime_key": "fixture-s1", "run_id": "r1"}
    try:
        result = await fixture.hardware_runtime_snapshot(**{k: v for k, v in params.items() if k != "token"})
        ref = result["consumed_images"][0]
        exact = {**params, "cache_only": "1", "frame_id": ref["frame_id"], "image_reference": ref["image_reference"]}
        response = await browser.get("/api/media/frame", params=exact)
        assert response.status == 200 and response.content_type == "image/jpeg"
        assert len(await response.read()) <= 100 * 1024
        correlation = json.loads(response.headers["X-Leapflow-Frame-Metadata"])
        assert correlation["frame_id"] == ref["frame_id"] and correlation["image_reference"] == ref["image_reference"]
        board._runtime_media.credit = 0
        board._runtime_media.updated = time.monotonic() + 1
        limited = await browser.get("/api/media/frame", params=exact)
        assert limited.status == 429 and (await limited.json())["code"] == "observer_busy"
        board._runtime_media.credit = board._runtime_media.capacity
        board._runtime_media.updated = time.monotonic()
        wrong = await browser.get("/api/media/frame", params={**exact, "runtime_key": "fixture-s2"})
        assert wrong.status != 200
        other_camera = await browser.get("/api/media/frame", params={**params, "cache_only": "1",
            "device": "s2_camera", "channel": "rgb"})
        assert other_camera.status == 403 and (await other_camera.json())["code"] == "consent_required"
        cross_selection = await fixture.hardware_runtime_snapshot(session_id="s1", workspace_root="/tmp/runtime-s1",
            runtime_key="fixture-s1", sources=["s2_camera.rgb"])
        assert cross_selection["sources"][0]["media"]["status"] == "consent_required"
        view = await browser.get("/api/view", params={**params, "template": "runtime"})
        assert view.status == 200 and "consumed-s2" not in await view.text()
        board._runtime_media.credit = 0
        board._runtime_media.updated = time.monotonic() + 1
        socket = await browser.ws_connect("/api/media/ws", params={**params, "cache_only": "1",
                                                               "device": "s1_camera", "channel": "rgb"})
        assert (await socket.receive_json())["type"] == "opened"
        assert (await socket.receive_json())["type"] == "media.status"
        board._runtime_media.credit = board._runtime_media.capacity
        board._runtime_media.updated = time.monotonic()
        metadata = await socket.receive(timeout=2)
        assert metadata.type == WSMsgType.TEXT and json.loads(metadata.data)["type"] == "frame.metadata"
        binary = await socket.receive(timeout=2)
        assert binary.type == WSMsgType.BINARY and len(binary.data) <= 100 * 1024
        await socket.close()
        await asyncio.sleep(.02)
        assert not board._preview_viewers and not fixture.broker._leases
    finally:
        await browser.close()
        await fixture.broker.close()


async def test_runtime_tui_urls_stream_only_their_active_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    from urllib.parse import parse_qsl, urlsplit

    from aiohttp.test_utils import TestClient, TestServer
    from leapflow.cli.commands.interactive import _open_dashboard_view
    from leapflow.dashboard import launcher
    from leapflow.dashboard.server import DashboardServer
    from leapflow.hardware.observability.runtime import record_tool_observations

    fixture = await _runtime_fixture_client()
    service = fixture.runtime_service
    registry = service._session_coordinator.registry
    first, second = registry.get("s1"), registry.get("s2")
    board = DashboardServer(client=fixture, token="fixture")
    opened: list[str] = []
    try:
        async with TestClient(TestServer(board.build_app())) as browser, first.lock, second.lock:
            unscoped = {"token": "fixture", "template": "runtime"}
            response = await browser.get("/api/view", params=unscoped)
            assert response.status == 200
            shell = await response.text()
            assert "scope_required" in shell and "consumed-s" not in shell
            async with browser.get("/ws", params=unscoped) as refused:
                assert refused.status == 400
            assert not board._runtime._groups and board._hub.subscriber_count == 0

            root = browser.make_url("/")
            state = {"bind": root.host, "port": root.port, "token": "fixture"}
            monkeypatch.setattr(launcher, "ensure_server", lambda settings: state)
            monkeypatch.setattr(launcher, "open_in_browser", lambda url: opened.append(url) or True)
            console = SimpleNamespace(system=lambda message: None)
            scopes = []
            for owned, sid in ((first, "s1"), (second, "s2")):
                reply = await service.command_execute("board", "runtime", sid, str(owned.workspace_root))
                assert reply["ok"]
                await _open_dashboard_view(None, console, reply)
                scopes.append(dict(parse_qsl(urlsplit(opened[-1]).query)))

            sockets = []
            for scope, run, own_frame, other_frame in zip(scopes, ("r1", "r2"),
                    ("consumed-s1", "consumed-s2"), ("consumed-s2", "consumed-s1"), strict=True):
                response = await browser.get("/api/view", params=scope)
                assert response.status == 200
                view = await response.text()
                assert own_frame in view and other_frame not in view
                ws = await browser.ws_connect("/ws", params=scope)
                message = await ws.receive_json(timeout=2)
                assert message["type"] == "runtime.snapshot"
                snapshot = message["payload"]
                assert (snapshot["session_id"], snapshot["run_id"], snapshot["status"]) == (scope["session_id"], run, "running")
                sockets.append((ws, snapshot["sequence"]))

            for owned, frame in ((first, "live-a"), (second, "live-b")):
                record_tool_observations(owned.engine, {"device_id": "arm", "channel_id": "joint.0",
                                                      "frame_id": frame, "value": 1})

            async def next_observation(ws: Any, before: int) -> dict[str, Any]:
                async with asyncio.timeout(3):
                    while True:
                        message = await ws.receive_json()
                        assert message["type"] == "runtime.snapshot"
                        update = message["payload"]
                        if update["sequence"] > before:
                            return update

            updates = await asyncio.gather(*(next_observation(ws, before) for ws, before in sockets))
            for update, sid, own_frame, other_frame in zip(updates, ("s1", "s2"),
                    ("live-a", "live-b"), ("live-b", "live-a"), strict=True):
                assert update["session_id"] == sid
                assert own_frame in repr(update) and other_frame not in repr(update)
            for scope in ({**scopes[0], "workspace_root": scopes[1]["workspace_root"]},
                          {**scopes[0], "runtime_key": scopes[1]["runtime_key"]}):
                for endpoint in ("/api/view", "/ws"):
                    async with browser.get(endpoint, params=scope) as refused:
                        assert refused.status == 403
            assert first.lock.locked() and second.lock.locked()
            assert fixture.broker._registry.acquisitions == 0
    finally:
        await fixture.broker.close()


@pytest.mark.parametrize("code", ["rpc_unavailable", "scope_denied", "scope_mismatch", "session_not_found", "runtime_unavailable"])
async def test_runtime_view_falls_back_only_for_unsupported_rpc(code: str) -> None:
    from aiohttp.test_utils import TestClient, TestServer
    from leapflow.dashboard.server import DashboardServer

    class Client:
        inventory_calls = 0

        async def hardware_runtime_snapshot(self, **params: Any) -> Any:
            return {"ok": False, "code": code}

        async def hardware_inventory(self) -> Any:
            self.inventory_calls += 1
            return {"ok": True, "groups": [{"device_class": "host", "devices": [{"device_id": "node"}]}]}

    client = Client()
    browser = TestClient(TestServer(DashboardServer(client=client, token="fixture").build_app()))
    await browser.start_server()
    try:
        response = await browser.get("/api/view", params={"token": "fixture", "template": "runtime",
            "session_id": "s1", "workspace_root": "/workspace", "runtime_key": "key"})
        assert response.status == (403 if code in {"scope_denied", "scope_mismatch", "session_not_found"} else 200)
        if response.status == 403:
            assert "Reopen /board runtime from the owning task session" in (await response.json())["error"]
        assert client.inventory_calls == (1 if code == "rpc_unavailable" else 0)
        if code == "rpc_unavailable":
            spec = await response.json()
            assert spec["meta"]["runtime_fidelity"] == "reduced"
            assert "Attached devices" in repr(spec)
    finally:
        await browser.close()


async def test_runtime_expired_scope_has_actionable_refusal_without_observer_work() -> None:
    import time
    from aiohttp.test_utils import TestClient, TestServer
    from leapflow.dashboard.server import DashboardServer

    fixture = await _runtime_fixture_client()
    owned = fixture.runtime_service._session_coordinator._session_registry.get("s1")
    owned.engine._runtime_view_key = ("fixture-s1", time.monotonic() - 1)
    board = DashboardServer(client=fixture, token="fixture")
    browser = TestClient(TestServer(board.build_app()))
    await browser.start_server()
    params = {"token": "fixture", "template": "runtime", "session_id": "s1",
              "workspace_root": "/tmp/runtime-s1", "runtime_key": "fixture-s1"}
    try:
        for endpoint in ("/api/view", "/ws"):
            response = await browser.get(endpoint, params=params)
            assert response.status == 403
            assert "Reopen /board runtime from the owning task session" in await response.text()
        assert not board._runtime._groups and board._hub.subscriber_count == 0
        assert not fixture.broker._leases and not fixture.broker._observer_pending
        assert fixture.broker._registry.acquisitions == 0
        assert not owned.lock.locked()
    finally:
        await browser.close()
        await fixture.broker.close()


async def _soak_runtime_fixture(seconds: float = 1800, *, reconnect_every: float = 60,
                                cached_size: tuple[int, int] = (320, 180)) -> dict[str, Any]:
    """Opt-in burst/steady-state exercise of real Board endpoints with cached devices.

    This measures the synthetic node and Board in one process, not production
    hardware or browser CPU. No task motion, capture, provider calls or service
    restart is used. Invoke explicitly; normal unit tests use a short smoke run.
    """
    import json
    import os
    import subprocess
    import time
    import tracemalloc
    from aiohttp import ClientSession, WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from leapflow.dashboard.server import DashboardServer
    from leapflow.hardware.observability.runtime import projection_for, record_tool_observations

    fixture = await _runtime_fixture_client(cached_size=cached_size)
    board = DashboardServer(client=fixture, token="fixture")
    browser = TestClient(TestServer(board.build_app()))
    await browser.start_server()
    # TestClient intentionally retains every historical socket until close(). A
    # reconnect soak must use a normal client so fixture history is not reported
    # as production retained state; the TestClient owns only the test server.
    transport = ClientSession()
    tracing_owned = not tracemalloc.is_tracing()
    if tracing_owned:
        tracemalloc.start(1)
    started, cpu = time.monotonic(), time.process_time()
    totals = {"telemetry_bytes": 0, "media_bytes": 0, "snapshots": 0, "frames": 0, "reconnects": 0}
    measurements: list[dict[str, Any]] = []
    readers: list[asyncio.Task] = []
    sockets: list[Any] = []
    scopes = [{"token": "fixture", "template": "runtime", "session_id": session,
               "workspace_root": "/tmp/runtime-" + session, "runtime_key": "fixture-" + session,
               "run_id": "r" + session[-1],
               "sources": "arm.joint.0,host.cpu," + session + "_camera.rgb," + session + "_camera.depth"}
              for session in ("s1", "s2")]

    async def consume(ws: Any, session: str, media: bool) -> None:
        correlated = False
        async for message in ws:
            if message.type == WSMsgType.TEXT:
                totals["telemetry_bytes"] += len(message.data.encode())
                event = json.loads(message.data)
                if event["type"] == "runtime.snapshot":
                    payload = event["payload"]
                    assert payload.get("session_id") == session, payload
                    other = "s2" if session == "s1" else "s1"
                    assert "consumed-" + other not in message.data and other + "_camera" not in message.data
                    assert len(message.data.encode()) <= 32 * 1024
                    totals["snapshots"] += 1
                elif event["type"] == "frame.metadata":
                    assert event["source"].startswith(session + "_camera.") and not correlated
                    correlated = True
                elif event["type"] == "error":
                    raise AssertionError(event)
            elif message.type == WSMsgType.BINARY:
                assert media and correlated and len(message.data) <= 100 * 1024
                correlated = False
                totals["media_bytes"] += len(message.data)
                totals["frames"] += 1
            elif message.type == WSMsgType.ERROR:
                raise AssertionError(ws.exception())

    async def detach() -> None:
        for ws in sockets:
            await ws.close()
        sockets.clear()
        await asyncio.gather(*readers)
        readers.clear()
        # The close handshake acknowledges receipt, not completion of the server
        # handler's finally block. Wait for observer-only cleanup, with a deadline
        # that still makes a real retained owner fail visibly.
        async with asyncio.timeout(2):
            while board._runtime._groups or fixture.broker._observer_profiles:
                await asyncio.sleep(.01)

    async def attach() -> None:
        for scope in scopes:
            for _ in range(2):  # two tabs share the identical session/source sampler
                ws = await transport.ws_connect(browser.make_url("/ws"), params=scope)
                sockets.append(ws)
                readers.append(asyncio.create_task(consume(ws, scope["session_id"], False)))
            for channel in ("rgb", "depth"):
                ws = await transport.ws_connect(browser.make_url("/api/media/ws"), params={**scope, "cache_only": "1",
                    "device": scope["session_id"] + "_camera", "channel": channel, "max_width": "320", "fps": "2"})
                sockets.append(ws)
                readers.append(asyncio.create_task(consume(ws, scope["session_id"], True)))

    def measure() -> dict[str, Any]:
        import gc
        # Distinguish retained live state from collectable closed-socket cycles.
        # This is measurement-only work; its cost stays included in the report.
        gc.collect()
        elapsed = time.monotonic() - started
        rss_kib = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip())
        row = {"elapsed_s": round(elapsed, 2), "combined_cpu_core_percent": round(
            (time.process_time() - cpu) / max(.001, elapsed) * 100, 3),
            "combined_rss_mib": round(rss_kib / 1024, 3), "groups": len(board._runtime._groups),
            "pending_codecs": len(fixture.broker._observer_pending),
            "cached_frames": len(fixture.broker._observer_frames),
            "fixture_retained_websockets": len(browser._websockets),
            "traced_live_mib": round(tracemalloc.get_traced_memory()[0] / 1024 ** 2, 3),
            "references": sum(len(projection_for(fixture.runtime_service._session_coordinator._session_registry.get(s).engine).references) for s in ("s1", "s2")),
            "statistics_buckets": sum(len(projection_for(fixture.runtime_service._session_coordinator._session_registry.get(s).engine).statistics.buckets) for s in ("s1", "s2")), **totals}
        assert row["fixture_retained_websockets"] == 0
        assert row["references"] <= 128 and row["statistics_buckets"] <= 600
        assert row["groups"] <= 2 and row["pending_codecs"] <= 2 and row["cached_frames"] <= 12
        measurements.append(row)
        print(json.dumps(row), flush=True)
        return row

    try:
        await attach()
        measure()
        tick, next_measure = 0, reconnect_every
        while time.monotonic() - started < seconds:
            for session in ("s1", "s2"):
                engine = fixture.runtime_service._session_coordinator._session_registry.get(session).engine
                record_tool_observations(engine, {"device_id": "arm", "channel_id": "joint.0", "value": tick},
                                         phase="burst" if tick % 120 < 10 else "steady")
                projection = projection_for(engine)
                assert len(projection.references) <= 64 and len(projection.statistics.buckets) <= 300
            for task in readers:
                if task.done():
                    task.result()
            tick += 1
            if time.monotonic() - started >= next_measure:
                measure()
                await detach()
                assert not board._runtime._groups and not fixture.broker._observer_profiles
                await attach()
                totals["reconnects"] += 1
                next_measure += reconnect_every
            await asyncio.sleep(min(.5, max(0, seconds - (time.monotonic() - started))))
        last = measure()
        assert totals["snapshots"] > 0 and totals["frames"] > 0
        assert totals["media_bytes"] / max(1, time.monotonic() - started) <= 1024 * 1024
        assert last["combined_rss_mib"] - measurements[0]["combined_rss_mib"] <= 96
        # Admission/cardinality evidence is supplemented by live allocation evidence
        # after the ten-minute retention window has filled, not RSS alone.
        steady = [m for m in measurements if m["elapsed_s"] >= 900]
        if seconds >= 1800:
            assert len(steady) >= 10
            assert max(m["traced_live_mib"] for m in steady) - min(m["traced_live_mib"] for m in steady) <= 2
        report = {"measurements": measurements, "totals": totals,
                  "scope": "synthetic node + Board combined; tracing overhead included; browser unmeasured",
                  "cached_source_size": cached_size}
        print(json.dumps({"soak_complete": True, "elapsed_s": last["elapsed_s"], "totals": totals}), flush=True)
        return report
    finally:
        await detach()
        assert not browser._websockets
        await transport.close()
        await browser.close()
        await fixture.broker.close()
        if tracing_owned:
            tracemalloc.stop()
        assert not board._runtime._groups and not fixture.broker._observer_pending and not fixture.broker._leases


async def test_runtime_soak_harness_smoke() -> None:
    report = await _soak_runtime_fixture(1, reconnect_every=.2)
    assert report["totals"]["snapshots"] > 0 and report["totals"]["frames"] > 0
    assert report["totals"]["reconnects"] > 0


async def _runtime_measurement_process(role: str, root: str, port: int) -> None:
    """Owned synthetic processes on the production RPC/Board transports, opt-in only."""
    import sys
    from pathlib import Path
    from leapflow.daemon.client import DaemonClient
    from leapflow.daemon.server import UnixRpcServer
    from leapflow.dashboard.server import DashboardServer

    fixture = None
    if role == "node":
        fixture = await _runtime_fixture_client(cached_size=(1280, 720))
        service = fixture.runtime_service
        async def status(**kwargs: Any) -> Any:
            import gc
            import threading
            import tracemalloc

            return {"acquisitions": fixture.broker._registry.acquisitions,
                    "observer": fixture.broker.observer_status(),
                    "memory": {"allocated_blocks": sys.getallocatedblocks(),
                               "gc_counts": gc.get_count(), "threads": threading.active_count(),
                               "traced_live_mib": tracemalloc.get_traced_memory()[0] / 1024 ** 2
                                   if tracemalloc.is_tracing() else None}}
        service.status = status
        server = UnixRpcServer(service, sock_path=Path(root) / "leapd.sock", runtime_dir=Path(root))
        task = asyncio.create_task(server.serve_forever())
        async with asyncio.timeout(10):
            while server._server is None:
                if task.done():
                    await task
                await asyncio.sleep(.01)
    else:
        server = DashboardServer(client=DaemonClient(Path(root) / "leapd.sock"), token="fixture", port=port)
        task = asyncio.create_task(server.serve())
        # The parent verifies HTTP readiness after this process handshake.
        await asyncio.sleep(.05)
    print("ready", flush=True)
    try:
        await asyncio.to_thread(sys.stdin.readline)
    finally:
        if role == "node":
            await server.stop()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if fixture is not None:
            await fixture.broker.close()


async def _measure_runtime_processes(*, requests: int = 300, repeats: int = 3) -> dict[str, Any]:
    """Counterbalanced A/B through real RPC and separate Board/node processes.

    Main-path workload is identical consented simulated scalar I/O, not an LLM or
    physical robot benchmark. HTTP consumers are not browsers; browser cost must be
    measured separately. No production profile, provider, sampling or motion is used.
    """
    import json
    import os
    import socket
    import subprocess
    import sys
    import tempfile
    import time
    from pathlib import Path
    from aiohttp import ClientSession, WSMsgType
    from leapflow.daemon.client import DaemonClient

    def usage(process: Any) -> dict[str, float]:
        text = subprocess.check_output(["ps", "-o", "rss=,time=", "-p", str(process.pid)], text=True).strip()
        rss, cpu = text.split()
        parts = [float(part) for part in cpu.split(":")]
        seconds = sum(value * 60 ** index for index, value in enumerate(reversed(parts)))
        return {"rss_mib": int(rss) / 1024, "cpu_s": seconds}

    with tempfile.TemporaryDirectory(prefix="lf-runtime-", dir="/tmp") as root:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        env = {k: v for k, v in os.environ.items() if not k.startswith("LEAPFLOW_")}
        env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).parent), str(Path(__file__).parents[1] / "src")])
        processes = []
        try:
            for role in ("node", "board"):
                code = "import asyncio,sys; from test_board_session_binding import _runtime_measurement_process; asyncio.run(_runtime_measurement_process(sys.argv[1],sys.argv[2],int(sys.argv[3])))"
                process = subprocess.Popen([sys.executable, "-u", "-c", code, role, root, str(port)],
                    env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                processes.append(process)
                assert await asyncio.wait_for(asyncio.to_thread(process.stdout.readline), 15) == "ready\n"
            node, board = processes
            client = DaemonClient(Path(root) / "leapd.sock")
            totals = {"telemetry_bytes": 0, "media_bytes": 0, "snapshots": 0, "frames": 0}
            async with ClientSession() as http:
                async with asyncio.timeout(10):
                    while True:
                        try:
                            async with http.get(f"http://127.0.0.1:{port}/api/server-info?token=fixture") as reply:
                                if reply.status == 200:
                                    break
                        except OSError:
                            pass
                        await asyncio.sleep(.05)
                rows = []
                for _ in range(repeats):
                    for enabled in (False, True, True, False):
                        sockets, readers = [], []
                        async def consume(ws: Any, session: str) -> None:
                            correlated = False
                            async for message in ws:
                                if message.type == WSMsgType.TEXT:
                                    totals["telemetry_bytes"] += len(message.data.encode())
                                    event = json.loads(message.data)
                                    if event["type"] == "runtime.snapshot":
                                        assert event["payload"]["session_id"] == session
                                        assert len(message.data.encode()) <= 32 * 1024
                                        totals["snapshots"] += 1
                                    elif event["type"] == "frame.metadata":
                                        assert event["source"].startswith(session + "_camera.")
                                        correlated = True
                                    elif event["type"] == "error":
                                        raise AssertionError(event)
                                elif message.type == WSMsgType.BINARY:
                                    assert correlated
                                    correlated = False
                                    totals["media_bytes"] += len(message.data)
                                    totals["frames"] += 1
                        if enabled:
                            for session in ("s1", "s2"):
                                scope = {"token": "fixture", "template": "runtime", "session_id": session,
                                    "runtime_key": "fixture-" + session, "workspace_root": "/tmp/runtime-" + session,
                                    "run_id": "r" + session[-1], "sources": "arm.joints,host.cpu," + session + "_camera.rgb"}
                                for path, extra in (("/ws", {}), ("/ws", {}), ("/api/media/ws", {
                                    "cache_only": "1", "device": session + "_camera", "channel": "rgb",
                                    "max_width": "320", "fps": "2"})):
                                    ws = await http.ws_connect(f"http://127.0.0.1:{port}" + path, params={**scope, **extra})
                                    sockets.append(ws)
                                    readers.append(asyncio.create_task(consume(ws, session)))
                        await asyncio.sleep(.5)  # equal warm-up in both arms
                        before = [usage(p) for p in processes]
                        initial = (await client.request("daemon.status"))["acquisitions"]
                        started = time.monotonic()
                        latencies, outcomes, misses = [], [], 0
                        async def workload(session: str) -> None:
                            nonlocal misses
                            for _ in range(requests):
                                tick = time.monotonic()
                                result = await client.hardware_read("arm", "joint.0", session_id=session)
                                elapsed = time.monotonic() - tick
                                latencies.append(elapsed * 1000)
                                outcomes.append((result.get("ok"), result.get("value")))
                                misses += elapsed > .1
                        await asyncio.gather(workload("s1"), workload("s2"))
                        duration = time.monotonic() - started
                        after = [usage(p) for p in processes]
                        status = await client.request("daemon.status")
                        acquired = status["acquisitions"] - initial
                        assert acquired == requests * 2 and all(outcome == (True, 1.0) for outcome in outcomes)
                        latencies.sort()
                        row = {"monitor": enabled, "duration_s": duration, "p95_ms": latencies[int(.95 * (len(latencies) - 1))],
                            "samples": len(latencies), "acquisitions": acquired, "deadline_misses": misses,
                            "node": {"cpu_core_percent": (after[0]["cpu_s"] - before[0]["cpu_s"]) / duration * 100,
                                     "rss_mib": after[0]["rss_mib"]},
                            "board": {"cpu_core_percent": (after[1]["cpu_s"] - before[1]["cpu_s"]) / duration * 100,
                                      "rss_mib": after[1]["rss_mib"]},
                            "camera_observer": status["observer"], "node_allocations": status["memory"]}
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        for ws in sockets:
                            await ws.close()
                        await asyncio.gather(*readers)
                        await asyncio.sleep(.1)
                off = [r["p95_ms"] for r in rows if not r["monitor"]]
                on = [r["p95_ms"] for r in rows if r["monitor"]]
                increments = {}
                for role in ("node", "board"):
                    disabled = [r[role] for r in rows if not r["monitor"]]
                    enabled = [r[role] for r in rows if r["monitor"]]
                    increments[role] = {
                        "rss_mib": max(r["rss_mib"] for r in enabled) - min(r["rss_mib"] for r in disabled),
                        "cpu_core_percent": sum(r["cpu_core_percent"] for r in enabled) / len(enabled)
                            - sum(r["cpu_core_percent"] for r in disabled) / len(disabled)}
                report = {"rows": rows, "p95_regression_percent": (sum(on) / sum(off) - 1) * 100,
                    "increments": increments, "network": totals,
                    "scope": "synthetic scalar RPC; separate node/Board; 1280x720 textured cached camera resized to economy; HTTP consumers, browser measured separately"}
                print(json.dumps(report), flush=True)
                return report
        finally:
            for process in reversed(processes):
                if process.poll() is None:
                    process.stdin.write("stop\n")
                    process.stdin.flush()
                    await asyncio.wait_for(asyncio.to_thread(process.wait), 15)
                assert process.returncode == 0


async def test_runtime_separate_process_measurement_smoke() -> None:
    report = await _measure_runtime_processes(requests=10, repeats=1)
    assert report["network"]["snapshots"] and report["network"]["frames"]
    assert len(report["rows"]) == 4 and all(row["acquisitions"] == 20 for row in report["rows"])


async def _measure_runtime_browser(*, seconds: float = 30) -> dict[str, Any]:
    """Opt-in actual Chromium verification, isolated from the user's browser/profile.

    Uses the installed browser's DevTools interface only in this test harness.
    Production Runtime still uses the existing Board/media protocols. CPU/RSS
    include the entire owned browser tree; the baseline has the same two pages
    paused, so increments are conservative after image/renderer warm-up.
    """
    import base64
    import json
    import socket
    import tempfile
    import time
    from pathlib import Path
    from urllib.parse import urlencode
    import aiohttp
    from aiohttp.test_utils import TestClient, TestServer
    from leapflow.dashboard.server import DashboardServer

    chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if not chrome.exists():
        raise RuntimeError("Installed Chromium is required for opt-in browser verification")
    fixture = await _runtime_fixture_client()
    board = DashboardServer(client=fixture, token="fixture")
    http = TestClient(TestServer(board.build_app()))
    await http.start_server()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    profile = tempfile.TemporaryDirectory(prefix="runtime-browser-")
    process = await asyncio.create_subprocess_exec(str(chrome), "--headless=new",
        "--no-first-run", "--no-default-browser-check", "--disable-background-networking",
        "--disable-component-update", "--disable-sync", "--disable-extensions",
        f"--remote-debugging-port={port}", f"--user-data-dir={profile.name}", "about:blank",
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    sessions: list[str] = []
    serial = 0
    rows: list[dict[str, Any]] = []
    screenshots: list[str] = []
    try:
        async with aiohttp.ClientSession() as client:
            async with asyncio.timeout(15):
                while True:
                    try:
                        async with client.get(f"http://127.0.0.1:{port}/json/version") as response:
                            info = await response.json()
                        break
                    except aiohttp.ClientError:
                        if process.returncode is not None:
                            raise RuntimeError("Owned browser exited before readiness")
                        await asyncio.sleep(.1)
            async with client.ws_connect(info["webSocketDebuggerUrl"]) as ws:
                async def cdp(method: str, params: Any = None, session: str = "") -> Any:
                    nonlocal serial
                    serial += 1
                    message = {"id": serial, "method": method, "params": params or {}}
                    if session:
                        message["sessionId"] = session
                    await ws.send_json(message)
                    async with asyncio.timeout(10):
                        while True:
                            reply = await ws.receive_json()
                            if reply.get("id") == serial:
                                if "error" in reply:
                                    raise AssertionError(reply)
                                return reply.get("result", {})

                async def evaluate(session: str, expression: str) -> Any:
                    result = await cdp("Runtime.evaluate", {"expression": expression,
                        "returnByValue": True, "awaitPromise": True}, session)
                    assert "exceptionDetails" not in result, result
                    return result["result"].get("value")

                async def resource() -> dict[str, float]:
                    info = await cdp("SystemInfo.getProcessInfo")
                    processes = info["processInfo"]
                    cpu = sum(p["cpuTime"] for p in processes)
                    pids = ",".join(str(p["id"]) for p in processes)
                    ps = await asyncio.create_subprocess_exec("ps", "-o", "rss=", "-p", pids,
                        stdout=asyncio.subprocess.PIPE)
                    output, _ = await ps.communicate()
                    assert ps.returncode == 0
                    return {"cpu_s": cpu, "rss_mib": sum(float(v) for v in output.split()) / 1024}

                instrumentation = """(() => {
                    localStorage.setItem('leapboard.locale', 'en');
                    const p = window.__runtimeProbe = {live:new Set(),snapshots:0,frames:0,textBytes:0,mediaBytes:0,failures:[]};
                    const Original = window.WebSocket;
                    window.WebSocket = class extends Original {
                        constructor(url, ...args) {
                            super(url, ...args); p.live.add(this); let metadata = false;
                            this.addEventListener('close', () => p.live.delete(this));
                            this.addEventListener('message', e => {
                                if (typeof e.data === 'string') {
                                    p.textBytes += new TextEncoder().encode(e.data).length;
                                    const event = JSON.parse(e.data), own = new URL(url).searchParams.get('session_id');
                                    if (event.type === 'runtime.snapshot') {
                                        p.snapshots++;
                                        if(event.payload.ok && event.payload.session_id !== own && p.failures.length < 16) p.failures.push('scope');
                                    }
                                    if(event.type === 'frame.metadata') metadata = true;
                                } else {
                                    if(!metadata && p.failures.length < 16) p.failures.push('correlation');
                                    metadata = false; p.frames++; p.mediaBytes += e.data.size || e.data.byteLength || 0;
                                }
                            });
                        }
                    };
                })();"""
                probe_js = """JSON.stringify({width:innerWidth,scroll:document.documentElement.scrollWidth,
                    identity:document.querySelector('.runtime-identity')?.textContent,
                    badge:document.querySelector('.runtime-heading .badge')?.textContent,
                    visibility:document.visibilityState,
                    network:{live:__runtimeProbe.live.size,snapshots:__runtimeProbe.snapshots,frames:__runtimeProbe.frames,
                        textBytes:__runtimeProbe.textBytes,mediaBytes:__runtimeProbe.mediaBytes,failures:__runtimeProbe.failures},
                    consumed:[...document.querySelectorAll('.runtime-consumed img')].map(i=>({src:i.src,width:i.naturalWidth,hidden:i.hidden})),
                    panels:[...document.querySelectorAll('.runtime-panel')].map(p=>({x:p.getBoundingClientRect().x,width:p.getBoundingClientRect().width})),
                    nodes:document.querySelectorAll('*').length,heap:performance.memory?.usedJSHeapSize})"""
                for session_id in ("s1", "s2"):
                    target = await cdp("Target.createTarget", {"url": "about:blank"})
                    attached = await cdp("Target.attachToTarget", {"targetId": target["targetId"], "flatten": True})
                    session = attached["sessionId"]
                    sessions.append(session)
                    await cdp("Page.enable", session=session)
                    await cdp("Runtime.enable", session=session)
                    await cdp("Page.addScriptToEvaluateOnNewDocument", {"source": instrumentation}, session)
                    await cdp("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 1000,
                        "deviceScaleFactor": 1, "mobile": False}, session)
                    scope = {"token": "fixture", "template": "runtime", "session_id": session_id,
                        "workspace_root": "/tmp/runtime-" + session_id, "runtime_key": "fixture-" + session_id,
                        "run_id": "r" + session_id[-1], "sources": "arm.joints,arm.joint.0,host.cpu," + session_id + "_camera.rgb," + session_id + "_camera.depth"}
                    await cdp("Page.navigate", {"url": str(http.make_url("/")) + "?" + urlencode(scope)}, session)
                    async with asyncio.timeout(10):
                        while not await evaluate(session, "!!document.querySelector('.runtime-identity')"):
                            await asyncio.sleep(.1)
                    # Select economy through the real presentation control.
                    await evaluate(session, "(()=>{const s=[...document.querySelectorAll('select')].find(s=>[...s.options].some(o=>o.value==='economy'));s.value='economy';s.dispatchEvent(new Event('change'));})()")
                await asyncio.sleep(2)
                # Native tab activation drives the actual Visibility API and owners.
                await cdp("Page.bringToFront", session=sessions[0])
                await asyncio.sleep(1)
                hidden = json.loads(await evaluate(sessions[1], probe_js))
                assert hidden["visibility"] == "hidden" and hidden["network"]["live"] == 0, hidden
                # Exercise the shipped controls in a visible native browser, not
                # just their presence in a DOM snapshot or a mocked element tree.
                active = sessions[0]
                await evaluate(active, "(()=>{const s=document.querySelectorAll('.runtime-controls select')[0];s.value='30';s.dispatchEvent(new Event('change'));})()")
                assert await evaluate(active, "[...document.querySelectorAll('.runtime-plot text')].some(t=>t.textContent==='−30 s')")
                await evaluate(active, "(()=>{const s=document.querySelectorAll('.runtime-controls select')[0];s.value='300';s.dispatchEvent(new Event('change'));})()")
                for value in ("30", "300", "run"):
                    await evaluate(active, "(()=>{const s=document.querySelector('.runtime-assessment-controls select');s.value=" + json.dumps(value) + ";s.dispatchEvent(new Event('change'));})()")
                    assert await evaluate(active, "document.querySelector('.runtime-assessment-controls select').value") == value
                await evaluate(active, "(()=>{const s=document.querySelectorAll('.runtime-controls select')[1];s.value='host.cpu';s.dispatchEvent(new Event('change'));})()")
                async with asyncio.timeout(10):
                    while not await evaluate(active, "(()=>{const r=[...document.querySelectorAll('.runtime-utilization tbody tr')];return r.length===1&&r[0].children[0].textContent.startsWith('host.cpu /');})()"):
                        await asyncio.sleep(.1)
                assert await evaluate(active, "document.querySelectorAll('.runtime-media').length") == 0
                await evaluate(active, "(()=>{const s=document.querySelectorAll('.runtime-controls select')[1];s.value='';s.dispatchEvent(new Event('change'));})()")
                async with asyncio.timeout(10):
                    while not await evaluate(active, "document.querySelectorAll('.runtime-media').length===2"):
                        await asyncio.sleep(.1)
                await evaluate(active, "document.querySelector('.runtime-controls button').click()")
                await asyncio.sleep(1)
                paused = json.loads(await evaluate(active, probe_js))
                assert paused["network"]["live"] == 0, paused
                assert await evaluate(active, "document.querySelector('.runtime-controls button').textContent") == "Resume visualization"
                await evaluate(active, "document.querySelector('.runtime-controls button').click()")
                async with asyncio.timeout(10):
                    while json.loads(await evaluate(active, probe_js))["network"]["snapshots"] <= paused["network"]["snapshots"]:
                        await asyncio.sleep(.1)
                assert fixture.broker._registry.acquisitions == 0
                assert fixture.runtime_service._session_coordinator._session_registry.get("s1").engine._current_turn_id == "r1"
                print(json.dumps({"browser_controls": "30s/5min windows; all summary windows; source filtering/restoration; economy; pause/resume without task acquisition"}), flush=True)
                for width in (1440, 390):
                    await cdp("Emulation.setDeviceMetricsOverride", {"width": width, "height": 1000 if width == 1440 else 844,
                        "deviceScaleFactor": 1, "mobile": False}, sessions[0])
                    await asyncio.sleep(1)
                    layout = json.loads(await evaluate(sessions[0], probe_js))
                    assert layout["width"] == width and layout["scroll"] == width, layout
                    assert "Session s1 / run r1" in layout["identity"]
                    assert layout["consumed"] and layout["consumed"][0]["width"] > 0 and not layout["consumed"][0]["hidden"], layout
                    assert "consumed-s1" in layout["consumed"][0]["src"] and "session_id=s1" in layout["consumed"][0]["src"]
                    image = await cdp("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True}, sessions[0])
                    # An explicit spec deliverable: generated screenshots, no source/config writes.
                    path = Path(tempfile.gettempdir()) / f"runtime-verified-{width}.png"
                    path.write_bytes(base64.b64decode(image["data"]))
                    screenshots.append(str(path))
                    print(json.dumps({"browser_layout": layout, "screenshot": str(path)}), flush=True)
                await cdp("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 1000,
                    "deviceScaleFactor": 1, "mobile": False}, sessions[0])
                # Force a real transport reconnect, then simulate node link loss
                # at external I/O only. Task ownership and grants are untouched.
                before_reconnect = json.loads(await evaluate(sessions[0], probe_js))["network"]["snapshots"]
                await evaluate(sessions[0], "[...__runtimeProbe.live].filter(s=>new URL(s.url).pathname==='/ws').forEach(s=>s.close())")
                async with asyncio.timeout(10):
                    while json.loads(await evaluate(sessions[0], probe_js))["network"]["snapshots"] <= before_reconnect:
                        await asyncio.sleep(.2)
                fixture.unavailable = True
                await asyncio.sleep(2)
                notice = await evaluate(sessions[0], "document.querySelector('.runtime-notice').textContent")
                assert "unavailable" in notice, notice
                fixture.unavailable = False
                async with asyncio.timeout(10):
                    while await evaluate(sessions[0], "document.querySelector('.runtime-notice').textContent"):
                        await asyncio.sleep(.2)
                await cdp("Page.bringToFront", session=sessions[1])
                await asyncio.sleep(1)
                hidden = json.loads(await evaluate(sessions[0], probe_js))
                assert hidden["visibility"] == "hidden" and hidden["network"]["live"] == 0, hidden
                print(json.dumps({"browser_lifecycle": "native hide/show; released hidden sockets; reconnect; remote loss/recovery; scoped imagery", "hidden": hidden}), flush=True)
                for on in (False, True, True, False):
                    for session in sessions:
                        await evaluate(session, "(()=>{const b=[...document.querySelectorAll('button')].find(b=>/visualization/.test(b.textContent));if(b.textContent.startsWith(" + json.dumps("Resume" if on else "Pause") + "))b.click();})()")
                    await asyncio.sleep(1)
                    before, started = await resource(), time.monotonic()
                    await asyncio.sleep(seconds)
                    after = await resource()
                    probes = [json.loads(await evaluate(s, probe_js)) for s in sessions]
                    for index, data in enumerate(probes):
                        own, other = ("s1", "s2") if index == 0 else ("s2", "s1")
                        assert "Session " + own in data["identity"] and other not in json.dumps(data), data
                        assert not data["network"]["failures"], data
                        if on and data["visibility"] == "visible":
                            assert data["network"]["live"] == 3 and data["network"]["frames"] > 0, data
                        else:
                            assert data["network"]["live"] == 0, data
                    row = {"monitor": on, "duration_s": time.monotonic() - started,
                        "cpu_core_percent": (after["cpu_s"] - before["cpu_s"]) / (time.monotonic() - started) * 100,
                        "rss_mib": after["rss_mib"], "pages": probes}
                    rows.append(row)
                    print(json.dumps({"browser_measurement": row}), flush=True)
                off, on = [r for r in rows if not r["monitor"]], [r for r in rows if r["monitor"]]
                report = {"rows": rows, "screenshots": screenshots,
                    "incremental_rss_mib": max(r["rss_mib"] for r in on) - min(r["rss_mib"] for r in off),
                    "incremental_cpu_core_percent": sum(r["cpu_core_percent"] for r in on) / 2 - sum(r["cpu_core_percent"] for r in off) / 2,
                    "scope": "actual owned headless Chromium; two scoped tabs, one visible; economy; paused baseline; entire browser tree"}
                assert report["incremental_rss_mib"] <= 128, report
                assert report["incremental_cpu_core_percent"] <= 10, report
                print(json.dumps({"browser_complete": report}), flush=True)
                await cdp("Browser.close")
        await asyncio.wait_for(process.wait(), 10)
        return report
    finally:
        if process.returncode is None:
            process.terminate()
            await asyncio.wait_for(process.wait(), 10)
        profile.cleanup()
        await http.close()
        await fixture.broker.close()


async def _serve_runtime_fixture(*, legacy: bool = False, port: int = 8877) -> None:
    from leapflow.dashboard.server import DashboardServer
    client = await _runtime_fixture_client(legacy=legacy)
    try:
        await DashboardServer(client=client, token="fixture", port=port).serve()
    finally:
        await client.broker.close()


async def test_exact_runtime_media_is_session_run_bound_without_hardware_acquisition(tmp_path: Any) -> None:
    import base64
    import io
    import time
    from PIL import Image
    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.engine.tools.tool_attachments import ToolAttachment
    from leapflow.hardware.observability.runtime import record_image_presentations, projection_for
    from leapflow.hardware.preview import PreviewBroker

    base = _Engine("", [])
    registry = _registry(base)
    service = RuntimeLeapService(SimpleNamespace())
    broker = PreviewBroker(None)  # touching any registry/device method would fail
    service._ctx = SimpleNamespace(engine=base, _hardware_registry=SimpleNamespace(preview_broker=broker))
    service._session_coordinator._session_registry = registry
    a = await registry.acquire("client-a", workspace_root=tmp_path / "a")
    b = await registry.acquire("client-b", workspace_root=tmp_path / "b")
    image = io.BytesIO()
    Image.new("RGB", (20, 10), "blue").save(image, format="JPEG")
    for owned, key in ((a, "key-a"), (b, "key-b")):
        owned.engine._current_turn_id = "run-" + key
        owned.engine._runtime_view_key = (key, time.monotonic() + 300)
    attachment = ToolAttachment("call-a", "hw_skill_run", "image/jpeg",
        base64.b64encode(image.getvalue()).decode(), observation={"source": "node/cell/camera", "frame_id": "v1"})
    record_image_presentations(a.engine, [(attachment, "included_in_context")])
    ref = projection_for(a.engine).references[-1]["image_reference"]
    args = {"cache_only": True, "image_reference": ref, "frame_id": "v1", "session_id": "client-a",
            "workspace_root": str(a.workspace_root), "runtime_key": "key-a", "run_id": "run-key-a"}
    try:
        async with a.lock, b.lock:
            good = await service.hardware_frame(**args)
            assert good["ok"] and good["image_reference"] == ref and good["frame_id"] == "v1"
            assert good["session_id"] == "client-a" and a.lock.locked() and b.lock.locked()
            assert (await service.hardware_frame(**{**args, "runtime_key": "key-b"}))["code"] == "scope_denied"
            assert (await service.hardware_frame(**{**args, "workspace_root": str(b.workspace_root)}))["code"] == "scope_mismatch"
            assert (await service.hardware_frame(**{**args, "session_id": "client-b",
                "workspace_root": str(b.workspace_root), "runtime_key": "key-b", "run_id": "run-key-b"}))["code"] == "frame_reference_unavailable"
            assert (await service.hardware_frame(**{**args, "frame_id": "newer"}))["code"] == "frame_reference_unavailable"
            a.engine._current_turn_id = "new-run"
            assert (await service.hardware_frame(**args))["code"] == "run_changed"
            assert not broker._leases
    finally:
        await broker.close()
