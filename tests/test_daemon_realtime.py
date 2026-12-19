# Copyright (c) Alibaba, Inc. and its affiliates.
"""Named attachments with real engines, registries, admission and consent."""
import asyncio
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import make_settings
from test_realtime_session import Factory, NoiseGate, transcript
from test_session_factory import _build_base_engine, _EchoLLM
from leapflow.daemon.realtime import attach_realtime_device_source, attach_realtime_source
from leapflow.daemon.service import RuntimeLeapService
from leapflow.domain.media_stream import MediaFormat
from leapflow.domain.model_service import ModelStreamLimits, ServiceSpec
from leapflow.hardware.context import Channel, HardwareContext, TransportRef
from leapflow.hardware.registry import HardwareRegistry, HardwareSettings
from leapflow.llm.provider_registry import LLMProviderRegistry
from leapflow.llm.services.protocol import ServiceError
from leapflow.llm.services.runtime import ModelServiceRuntime
from leapflow.platform.event_bus import EventBus
from leapflow.security.approval import ApprovalDecision
from leapflow.security.grants import JsonApprovalGrantStore
from leapflow.security.orchestrator import ApprovalOrchestrator


class Provider:
    kind = "static"
    def discover(self):
        return (HardwareContext("microphone", display_name="test microphone", transport=TransportRef("mock"),
            channels=(Channel("pcm", "read", "audio", "pcm16", privacy="environment"),)),)


class Human:
    def __init__(self, decision):
        self.decision = decision
        self.requests = []
    async def request_approval(self, request):
        self.requests.append(request)
        return self.decision


async def service_fixture(tmp_path, monkeypatch, *, decision=ApprovalDecision.ALLOW_SESSION,
                          hardware_provider=None):
    import leapflow.daemon.service as service_module
    monkeypatch.setattr(service_module, "runtime_installation_error", lambda: None)
    base, memory = _build_base_engine(str(tmp_path), _EchoLLM())
    settings = replace(make_settings(str(tmp_path)), realtime_stream=json.dumps({
        "enabled": True, "asr_service": "asr", "muted": True}))
    base._settings = settings
    providers = LLMProviderRegistry()
    factory = Factory()
    providers.register_stream_factory(factory)
    spec = ServiceSpec("asr", factory.provider_id, "http://localhost", "fixture", "asr",
                       stream=ModelStreamLimits(), processing_location="local")
    spec = replace(spec, limits=replace(spec.limits, max_inflight=2))
    owner = ModelServiceRuntime(providers, (spec,))
    hardware = HardwareRegistry(HardwareSettings(enabled=True),
                                providers=[hardware_provider or Provider()])
    hardware.load()
    human = Human(decision)
    gate = ApprovalOrchestrator(human, grants=JsonApprovalGrantStore(tmp_path / "grants.json"))
    service = RuntimeLeapService(settings, mock_host=True)
    service._ctx = SimpleNamespace(engine=base, settings=settings, model_services=owner,
        event_bus=EventBus(SimpleNamespace(), SimpleNamespace()), _hardware_registry=hardware,
        _approval_orchestrator=gate, reload_runtime_config_if_changed=lambda: False)
    # This fixture has its own runtime; never borrow handlers bound to a previous
    # Context's devices. Use real plugin construction and dependency injection.
    import leapflow.plugins as plugins
    from leapflow.hardware.plugin import HardwareContextPlugin
    from leapflow.plugins.registry import ToolPluginRegistry
    from leapflow.plugins.tool_plugins.bridge import BridgePlugin
    from leapflow.plugins.tool_plugins.file_ops import FileOpsPlugin

    tool_registry = ToolPluginRegistry()
    tool_registry.register(HardwareContextPlugin())
    tool_registry.register(BridgePlugin())
    tool_registry.register(FileOpsPlugin())
    tool_registry.bind_runtime(hardware_registry=hardware, hardware_approval_gate=gate)
    monkeypatch.setattr(plugins, "_registry", tool_registry)
    return service, owner, factory, human, memory


FORMAT = MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1)


@pytest.mark.asyncio
async def test_two_clients_control_only_named_workspace_attachments(tmp_path, monkeypatch):
    from leapflow.daemon._transport import get_transport
    from leapflow.daemon.client import DaemonClient, DaemonRpcError
    from test_daemon_rpc import _short_tempdir, _start_server

    service, owner, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    holds = []
    async def deliver(chunk):
        pass
    async def hold(scope):
        holds.append(scope.session_id)
        return True
    try:
        a, b = await asyncio.gather(*(service.attach_realtime(session_id=sid,
            workspace_root=str(tmp_path / sid), source="microphone", channel="pcm",
            format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold) for sid in ("a", "b")))
        with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
            server, task, runtime_dir = await _start_server(Path(root), service)
            clients = [DaemonClient(get_transport().readiness_path(runtime_dir)) for _ in range(2)]
            try:
                states = await asyncio.gather(*(client.realtime_control(sid, str(tmp_path / sid))
                    for client, sid in zip(clients, ("a", "b"))))
                assert [state["realtime"]["session_id"] for state in states] == ["a", "b"]
                for state, sid in zip(states, ("a", "b")):
                    models = state["realtime"]["models"]
                    assert models["asr"]["scope"]["session_id"] == sid
                    assert models["asr"]["service_id"] == "asr" and "tts" not in models
                assert (await clients[0].realtime_control())["realtime"] is None
                assert (await clients[1].realtime_control("missing"))["realtime"] is None
                with pytest.raises(DaemonRpcError):
                    await clients[0].realtime_control("a", str(tmp_path / "b"), "interrupt")
                with pytest.raises(DaemonRpcError):
                    await clients[0].realtime_control(action="interrupt")
                assert not holds
                changed = await clients[0].realtime_control("a", str(tmp_path / "a" / "."), "interrupt")
                assert changed["ok"] and changed["realtime"]["action_epoch"] == 1
                assert holds == ["a"] and b.action_epoch == 0
                closed = await clients[0].realtime_control("a", str(tmp_path / "a"), "close")
                assert closed["ok"] and closed["realtime"]["closed"]
                assert not (await clients[1].realtime_control("b", str(tmp_path / "b")))["realtime"]["closed"]
                assert (await clients[0].realtime_control("a", str(tmp_path / "a"), "interrupt"))["ok"]
                assert a.store.status()["bytes"] == 0 and not b.status()["closed"]
            finally:
                await server.stop()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    finally:
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
async def test_two_rpc_clients_have_independent_mute_epochs_and_board_status(tmp_path, monkeypatch):
    from leapflow.daemon._transport import get_transport
    from leapflow.daemon.client import DaemonClient, DaemonRpcError
    from test_daemon_rpc import _short_tempdir, _start_server
    from test_realtime_session import Playback

    service, owner, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    owner.publish(tuple(replace(owner._specs["asr"], service_id=task, task=task)
                              for task in ("asr", "tts")))
    service.context.settings = replace(service.context.settings, realtime_stream=json.dumps({
        "asr_service": "asr", "tts_service": "tts", "muted": False}))
    holds = []
    async def deliver(chunk):
        pass
    async def hold(scope):
        holds.append(scope.session_id)
        return True
    try:
        a, b = await asyncio.gather(*(service.attach_realtime(session_id=sid,
            workspace_root=str(tmp_path / sid), source="microphone", channel="pcm",
            format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold, playback=Playback())
            for sid in ("a", "b")))
        with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
            server, task, runtime_dir = await _start_server(Path(root), service)
            clients = [DaemonClient(get_transport().readiness_path(runtime_dir)) for _ in range(2)]
            try:
                with pytest.raises(DaemonRpcError):
                    await clients[1].realtime_control("a", str(tmp_path / "b"), "mute")
                changed = await clients[0].realtime_control("a", str(tmp_path / "a"), "mute")
                assert changed["realtime"]["muted"] and changed["realtime"]["output_epoch"] == 1
                assert a.action_epoch == b.action_epoch == 0 and not holds
                other = await clients[1].realtime_control("b", str(tmp_path / "b"))
                assert not other["realtime"]["muted"] and other["realtime"]["output_epoch"] == 0
                views = await asyncio.gather(*(service.hardware_runtime_snapshot(sid,
                    workspace_root=str(tmp_path / sid)) for sid in ("a", "b")))
                for view, sid in zip(views, ("a", "b")):
                    assert view["ok"] and view["realtime"]["session_id"] == sid
                    assert view["realtime"]["muted"] is (sid == "a")
                    assert "scope" not in view["realtime"]["models"]["tts"]
                changed = await clients[0].realtime_control("a", str(tmp_path / "a"), "unmute")
                assert not changed["realtime"]["muted"] and changed["realtime"]["output_epoch"] == 2
                assert b.status()["output_epoch"] == 0 and not holds
            finally:
                await server.stop()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    finally:
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
async def test_closing_attachment_cannot_be_replaced_or_idle_evicted(tmp_path, monkeypatch):
    service, owner, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    entered, release = asyncio.Event(), asyncio.Event()
    async def deliver(chunk):
        pass
    async def hold(scope):
        if scope.session_id == "b":
            entered.set()
            await release.wait()
        return True
    closing = None
    try:
        await service._ensure_session_registry(service.context.engine).acquire("a", str(tmp_path / "a"))
        attachment = await service.attach_realtime(session_id="b", workspace_root=str(tmp_path / "b"),
            source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold)
        closing = asyncio.create_task(attachment.aclose())
        await asyncio.wait_for(entered.wait(), 1)
        assert attachment.status()["closing"] and not attachment.replaceable
        with pytest.raises(ServiceError) as failure:
            await service.attach_realtime(session_id="b", workspace_root=str(tmp_path / "b"),
                source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold)
        assert failure.value.failure.code == "media_busy"
        registry = service._session_registry
        registry._evict_oldest()
        assert registry.get("b").realtime is attachment
        release.set()
        await closing
        assert attachment.replaceable
        replacement = await service.attach_realtime(session_id="b", workspace_root=str(tmp_path / "b"),
            source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold)
        assert replacement is not attachment and not replacement.status()["disposed"]
    finally:
        release.set()
        if closing is not None:
            await asyncio.gather(closing, return_exceptions=True)
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["withdrawal", "hold"])
async def test_terminal_failure_delivers_scoped_recovery_and_audit(tmp_path, monkeypatch, failure_kind):
    from leapflow.engine.recovery.recovery_audit import JsonlAuditSink
    from leapflow.llm.base import LLMChatResponse

    class WaitingLLM(_EchoLLM):
        def __init__(self):
            self.started = asyncio.Event()
        async def achat(self, messages, **kwargs):
            self.started.set()
            await asyncio.Event().wait()
            return LLMChatResponse(content="unreachable")

    service, owner, factory, _, memory = await service_fixture(tmp_path, monkeypatch)
    llm = WaitingLLM()
    service.context.engine._llm = llm
    delivered, holds = [], []
    async def deliver(chunk):
        delivered.append(chunk)
    async def hold(scope):
        holds.append(scope.session_id)
        return failure_kind != "hold"
    try:
        attachment = await service.attach_realtime(session_id="a", workspace_root=str(tmp_path / "a"),
            source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold)
        engine = service._session_registry.get("a").engine
        engine._audit_sink = JsonlAuditSink(tmp_path / "recovery.jsonl")
        await attachment.accept_transcript(transcript("u1", "read current state"))
        await asyncio.sleep(.05)
        assert not [chunk for chunk in delivered if chunk.event_type == "error"], delivered
        await asyncio.wait_for(llm.started.wait(), 2)
        if failure_kind == "withdrawal":
            owner._registry.unregister_stream_factory(factory.provider_id)
        else:
            with pytest.raises(ServiceError):
                await attachment.interrupt()
        await asyncio.wait_for(asyncio.shield(attachment._runner), 3)
        errors = [chunk for chunk in delivered if chunk.event_type == "error"]
        assert errors and holds
        metadata = errors[-1].metadata
        assert metadata["session_id"] == "a" and metadata["side_effect_state"] == "unknown"
        assert metadata["recovery_action"] == "halt_with_checkpoint"
        assert metadata["interaction_request"]["resumption_key"]
        assert metadata["interaction_request"]["suggested_actions"]
        assert metadata["realtime"]["closed"]
        json.dumps(metadata)
        audit = [json.loads(line) for line in (tmp_path / "recovery.jsonl").read_text().splitlines()]
        assert audit[-1]["session_id"] == "a" and audit[-1]["action"] == "halt_with_checkpoint"
        assert factory.instances["asr"].closed and not owner._streams
        assert len([c for c in delivered if c.event_type == "final"]) == 0
    finally:
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
async def test_two_workspace_attachments_relay_normal_turns_and_isolate_status(tmp_path, monkeypatch):
    service, owner, _, human, memory = await service_fixture(tmp_path, monkeypatch)
    delivered = {"a": [], "b": []}
    holds = []
    async def hold(scope):
        holds.append(scope)
        return True
    async def attach(sid):
        async def deliver(chunk):
            delivered[sid].append(chunk)
        return await service.attach_realtime(session_id=sid, workspace_root=str(tmp_path / sid),
            source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold)
    try:
        a, b = await asyncio.gather(attach("a"), attach("b"))
        assert a.store.scope.workspace_id != b.store.scope.workspace_id
        assert len(human.requests) == 2
        ref = await a.store.publish(a.audio.stream_id, b"\0" * 640, sequence=1,
                                    source_identity="samples", duration_s=.02)
        with pytest.raises(ValueError):
            b.store.resolve(ref, scope=b.store.scope)
        await asyncio.gather(a.accept_transcript(transcript("a-utterance", "workspace alpha")),
                             b.accept_transcript(transcript("b-utterance", "workspace beta")))
        async def completed():
            while not all(any(chunk.event_type == "final" for chunk in chunks) for chunks in delivered.values()):
                await asyncio.sleep(.01)
        await asyncio.wait_for(completed(), 5)
        for sid in ("a", "b"):
            assert all(chunk.metadata["session_id"] == sid for chunk in delivered[sid])
            assert any(chunk.content == ("workspace alpha" if sid == "a" else "workspace beta")
                       for chunk in delivered[sid])
            status = await service.status(sid)
            assert status["realtime"]["session_id"] == sid
            assert status["realtime"]["media"]["scope"]["session_id"] == sid
        assert (await service.status())["realtime"] is None
        assert (await service.status("unknown"))["realtime"] is None
    finally:
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await owner.aclose()
        memory.close()
    assert {scope.session_id for scope in holds} == {"a", "b"}


@pytest.mark.asyncio
async def test_voice_scene_context_is_request_local_and_removed_on_close(tmp_path, monkeypatch):
    from copy import deepcopy
    from leapflow.llm.base import LLMChatResponse

    class ObservingLLM(_EchoLLM):
        def __init__(self):
            self.calls = []
        async def achat(self, messages, **kwargs):
            self.calls.append(deepcopy(messages))
            text = next(str(m.get("content")) for m in reversed(messages)
                        if m.get("role") == "user" and not m.get("_session_observation"))
            return LLMChatResponse(content=text)

    service, owner, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    llm = ObservingLLM()
    service.context.engine._llm = llm
    service.context.engine._settings = replace(service.context.engine._settings,
        llm_processing_location="local", llm_supports_vision="true", agent_compression_writeback=True)
    delivered = {"a": [], "b": []}
    async def hold(scope):
        return True
    async def attach(sid):
        async def deliver(chunk):
            delivered[sid].append(chunk)
        return await service.attach_realtime(session_id=sid, workspace_root=str(tmp_path / sid),
            source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold)
    try:
        a, b = await asyncio.gather(attach("a"), attach("b"))
        frames = {}
        for sid, attachment in (("a", a), ("b", b)):
            stream = await attachment.store.open_stream("camera-" + sid, "rgb",
                MediaFormat("video", "raw:rgb8:stride=6:bigendian=0", 2, 2))
            frames[sid] = await attachment.store.publish(stream, bytes([255, 0, 0] * 4),
                sequence=1, source_identity=sid)
        await asyncio.gather(a.accept_transcript(transcript("a1", "observe alpha")),
                             b.accept_transcript(transcript("b1", "observe beta")))
        async def complete():
            while not all(any(c.event_type == "final" for c in chunks) for chunks in delivered.values()):
                await asyncio.sleep(.01)
        await asyncio.wait_for(complete(), 5)
        assert len(llm.calls) == 2
        for call in llm.calls:
            own = "a" if any(m.get("content") == "observe alpha" for m in call) else "b"
            observations = [m for m in call if m.get("_session_observation")]
            assert all(m["_volatile_context"] is True for m in observations)
            assert frames[own].admission_id in str(observations)
            assert frames["b" if own == "a" else "a"].admission_id not in str(observations)
            assert "Admitted voice provenance" in str(observations)
            assert "image_url" not in str(observations) and "base64" not in str(observations)
            engine = service._session_registry.get(own).engine
            assert not any(m.get("_session_observation") for m in engine._wm.as_chat_messages())
        assert "media.session" not in service.context.engine._volatile_context_providers
        async for _ in service.engine_chat("ordinary text", session_id="a", workspace_root=str(tmp_path / "a")):
            pass
        assert not any(m.get("_session_observation") for m in llm.calls[-1])
        await a.aclose()
        assert "media.session" not in service._session_registry.get("a").engine._volatile_context_providers
        assert "media.session" in service._session_registry.get("b").engine._volatile_context_providers
    finally:
        await service._session_registry.drain_background()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
async def test_refusal_never_opens_source_and_capability_feasibility_precedes_consent(tmp_path, monkeypatch):
    service, owner, _, human, memory = await service_fixture(tmp_path, monkeypatch, decision=ApprovalDecision.DENY)
    opened = []
    async def capture():
        opened.append(True)
        raise AssertionError("refused source must not open")
    async def deliver(chunk):
        pass
    async def hold(scope):
        return True
    kwargs = dict(session_id="a", workspace_root=str(tmp_path / "a"), source="microphone", channel="pcm",
                  format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold, source_factory=capture)
    try:
        with pytest.raises(ServiceError):
            await service.attach_realtime(**kwargs)
        assert len(human.requests) == 1 and not opened and not owner._streams
        service.context.settings = replace(service.context.settings,
            realtime_stream=json.dumps({"enabled": True, "asr_service": "missing"}))
        with pytest.raises(ServiceError) as error:
            await service.attach_realtime(**kwargs)
        assert error.value.failure.code == "media_capability_unavailable"
        assert len(human.requests) == 1 and not opened
    finally:
        await service._session_registry.drain_background()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_failed_native_admission_preserves_exact_registry_and_session_owner(tmp_path, monkeypatch, cleanup_fails):
    import sys
    from leapflow.daemon.realtime import _acquire_device_source
    from leapflow.hardware.transports.media import build_transport
    from test_hardware_audio import NativeStream

    native = []
    class FailedNative(NativeStream):
        def start(self):
            raise OSError("native start unavailable")
        def close(self):
            if cleanup_fails:
                raise OSError("native close unverified")
            super().close()
    def construct(**kwargs):
        stream = FailedNative(**kwargs)
        native.append(stream)
        return stream
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(RawInputStream=construct, PortAudioError=OSError))
    service, owner, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    hardware = HardwareRegistry(HardwareSettings(enabled=True), providers=(),
                               transport_factories={"media": build_transport})
    declaration = replace(Provider().discover()[0], transport=TransportRef("media", {
        "kind": "microphone", "audio_device": "declared input"}))
    hardware.register_external_contexts("media", (declaration,))
    hardware.load()
    service.context._hardware_registry = hardware
    async def deliver(chunk):
        pass
    async def hold(scope):
        return True
    async def capture():
        return await _acquire_device_source(service, "a", "microphone", "pcm", FORMAT)
    kwargs = dict(session_id="a", workspace_root=str(tmp_path / "a"), source="microphone", channel="pcm",
                  format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold, source_factory=capture)
    try:
        with pytest.raises(Exception) as error:
            await service.attach_realtime(**kwargs)
        assert len(native) == 1
        context = service._session_registry.get("a")
        assert context.realtime is not None and not context._realtime_opening
        if cleanup_fails:
            assert isinstance(error.value, ServiceError)
            assert error.value.failure.code == "media_cleanup_failed"
            assert error.value.failure.side_effect_state == "unknown"
            assert not context.realtime.replaceable
            assert hardware._orphans["microphone"]._audio_source._stream is native[0]
            assert len(hardware.holders("microphone")) == 1
            with pytest.raises(ServiceError) as busy:
                await service.attach_realtime(**kwargs)
            assert busy.value.failure.code == "media_busy" and len(native) == 1
        else:
            assert context.realtime.replaceable and native[0].closed
            assert not hardware.holders("microphone") and not hardware._orphans
        other = await service.attach_realtime(session_id="b", workspace_root=str(tmp_path / "b"),
            source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold)
        assert not other.status()["closed"] and other.store.scope.session_id == "b"
    finally:
        cleanup_fails = False
        await service._session_registry.drain_background()
        for holder in hardware.holders("microphone"):
            await hardware.release_hold("microphone", holder)
        await hardware.close_all()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
async def test_failed_admission_model_cleanup_is_reported_and_reserves_session(tmp_path, monkeypatch):
    service, owner, factory, _, memory = await service_fixture(tmp_path, monkeypatch)
    provider = None
    async def deliver(chunk):
        pass
    async def hold(scope):
        return True
    async def capture():
        nonlocal provider
        provider = factory.instances["asr"]
        async def fail_close():
            raise OSError("provider close unverified")
        monkeypatch.setattr(provider, "aclose", fail_close)
        raise ServiceError("input unavailable", code="media_capability_unavailable")
    kwargs = dict(session_id="a", workspace_root=str(tmp_path / "a"), source="microphone", channel="pcm",
                  format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold, source_factory=capture)
    try:
        with pytest.raises(ServiceError) as error:
            await service.attach_realtime(**kwargs)
        assert error.value.failure.code == "media_cleanup_failed"
        assert error.value.failure.side_effect_state == "unknown"
        context = service._session_registry.get("a")
        assert context.realtime.status()["cleanup_failed"] and not context.realtime.replaceable
        with pytest.raises(ServiceError) as busy:
            await service.attach_realtime(**kwargs)
        assert busy.value.failure.code == "media_busy"
        assert context.realtime.store.status()["bytes"] == 0
    finally:
        if provider is not None:
            async def close():
                provider.closed = True
            monkeypatch.setattr(provider, "aclose", close)
        await service._session_registry.drain_background()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_failed_second_model_acquisition_keeps_first_model_owned(tmp_path, monkeypatch, cleanup_fails):
    from test_realtime_session import Playback

    service, owner, factory, _, memory = await service_fixture(tmp_path, monkeypatch)
    owner.publish(tuple(replace(owner._specs["asr"], service_id=task, task=task) for task in ("asr", "tts")))
    service.context.settings = replace(service.context.settings, realtime_stream=json.dumps({
        "asr_service": "asr", "tts_service": "tts", "muted": False}))
    create = factory.create_stream
    async def acquire(spec, **kwargs):
        if spec.task == "tts":
            raise OSError("tts acquisition unavailable")
        stream = await create(spec, **kwargs)
        if cleanup_fails:
            async def fail_close():
                raise OSError("asr disposal unverified")
            monkeypatch.setattr(stream, "aclose", fail_close)
        return stream
    monkeypatch.setattr(factory, "create_stream", acquire)
    async def deliver(chunk):
        pass
    async def hold(scope):
        return True
    playback = Playback()
    try:
        with pytest.raises(Exception) as error:
            await service.attach_realtime(session_id="a", workspace_root=str(tmp_path / "a"),
                source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(),
                deliver=deliver, hold=hold, playback=playback)
        attachment = service._session_registry.get("a").realtime
        assert attachment is not None and attachment.asr._stream is factory.instances["asr"]
        assert attachment.status()["disposed"] and playback.closed
        assert attachment.replaceable is not cleanup_fails
        assert attachment.status()["cleanup_failed"] is cleanup_fails
        if cleanup_fails:
            assert error.value.failure.code == "media_cleanup_failed"
            assert error.value.failure.side_effect_state == "unknown"
        else:
            assert factory.instances["asr"].closed
    finally:
        async def close():
            factory.instances["asr"].closed = True
        monkeypatch.setattr(factory.instances["asr"], "aclose", close)
        await service._session_registry.drain_background()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["model", "primary", "extra"])
async def test_close_joins_pending_admission_before_releasing_ownership(tmp_path, monkeypatch, stage):
    service, owner, factory, _, memory = await service_fixture(tmp_path, monkeypatch)
    entered, cancelled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    class Capture:
        closed = False
        async def read(self):
            raise AssertionError("closed admission must not read")
        async def aclose(self):
            self.closed = True
    capture = Capture()
    async def wait_for_native():
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            await release.wait()
    create = factory.create_stream
    async def acquire(spec, **kwargs):
        await wait_for_native()
        return await create(spec, **kwargs)
    async def source():
        await wait_for_native()
        return capture
    async def deliver(chunk):
        pass
    async def hold(scope):
        return True
    kwargs = dict(session_id="a", workspace_root=str(tmp_path / "a"), source="microphone", channel="pcm",
                  format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold)
    opening = closing = None
    try:
        if stage == "model":
            monkeypatch.setattr(factory, "create_stream", acquire)
        if stage == "extra":
            attachment = await service.attach_realtime(**kwargs)
            opening = asyncio.create_task(attach_realtime_source(service, session_id="a",
                workspace_root=str(tmp_path / "a"), source="microphone", channel="pcm", format=FORMAT, factory=source))
        else:
            opening = asyncio.create_task(service.attach_realtime(**kwargs,
                **({"source_factory": source} if stage == "primary" else {})))
        await asyncio.wait_for(entered.wait(), 1)
        attachment = service._session_registry.get("a").realtime
        assert attachment.status()["admitting"] and not attachment.replaceable
        closing = asyncio.create_task(service.realtime_control("a", str(tmp_path / "a"), "close"))
        await asyncio.wait_for(cancelled.wait(), 1)
        assert not closing.done() and not attachment.replaceable
        with pytest.raises(ServiceError) as busy:
            await service.attach_realtime(**kwargs)
        assert busy.value.failure.code == "media_busy"
        release.set()
        results = await asyncio.wait_for(asyncio.gather(opening, closing, return_exceptions=True), 2)
        assert isinstance(results[0], BaseException)
        assert attachment.replaceable and not attachment.status()["admitting"]
        assert factory.instances["asr"].closed and not owner._streams
        if stage != "model":
            assert capture.closed and attachment._sources[0].source is capture
    finally:
        release.set()
        await asyncio.gather(*(task for task in (opening, closing) if task is not None), return_exceptions=True)
        await service._session_registry.drain_background()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [False, True])
async def test_changed_acquired_source_failed_close_retains_exact_session(tmp_path, monkeypatch, extra):
    service, owner, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    hardware = HardwareRegistry(HardwareSettings(enabled=True), providers=())
    hardware.register_external_contexts("replacement", Provider().discover())
    hardware.load()
    service.context._hardware_registry = hardware
    class Capture:
        cleanup_fails = True
        async def read(self):
            raise AssertionError("changed declaration must never be read")
        async def aclose(self):
            if self.cleanup_fails:
                raise OSError("source disposal unverified")
    capture = Capture()
    async def source():
        changed = replace(hardware.context("microphone"), display_name="changed microphone")
        hardware.register_external_contexts("replacement", (changed,))
        await hardware.reconcile()
        return capture
    async def deliver(chunk):
        pass
    async def hold(scope):
        return True
    kwargs = dict(session_id="a", workspace_root=str(tmp_path / "a"), source="microphone", channel="pcm",
                  format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold)
    try:
        if extra:
            await service.attach_realtime(**kwargs)
        with pytest.raises(ServiceError) as error:
            if extra:
                await attach_realtime_source(service, session_id="a", workspace_root=str(tmp_path / "a"),
                    source="microphone", channel="pcm", format=FORMAT, factory=source)
            else:
                await service.attach_realtime(**kwargs, source_factory=source)
        assert error.value.failure.code == "media_cleanup_failed"
        assert error.value.failure.side_effect_state == "unknown"
        attachment = service._session_registry.get("a").realtime
        assert attachment._sources[0].source is capture and not attachment._source_tasks
        assert attachment.status()["cleanup_failed"] and not attachment.replaceable
        with pytest.raises(ServiceError) as busy:
            await service.attach_realtime(**kwargs)
        assert busy.value.failure.code == "media_busy"
    finally:
        capture.cleanup_fails = False
        await service._session_registry.drain_background()
        await hardware.close_all()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
async def test_registered_camera_attachment_releases_only_last_registry_holder(tmp_path, monkeypatch):
    from test_realsense_transport import _context, _FakeSdk
    from leapflow.hardware.drivers import realsense

    service, owner, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    sdk = _FakeSdk()
    monkeypatch.setattr(realsense, "_load_sdk", lambda: sdk)
    hardware = HardwareRegistry(HardwareSettings(enabled=True), providers=[Provider()],
        transport_factories={"realsense": realsense.build_transport})
    camera = _context()
    camera = replace(camera, transport=replace(camera.transport, config={**camera.transport.config,
        "color": {"width": 2, "height": 1, "fps": 30}}))
    hardware.register_external_contexts("camera", (camera,))
    hardware.load()
    service.context._hardware_registry = hardware
    async def deliver(chunk):
        pass
    async def hold(scope):
        return True
    try:
        a, b = await asyncio.gather(*(service.attach_realtime(session_id=sid,
            workspace_root=str(tmp_path / sid), source="microphone", channel="pcm",
            format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold) for sid in ("a", "b")))
        assert not hardware.opened_devices() and sdk.framesets == 0
        streams = await asyncio.gather(*(attach_realtime_device_source(service, session_id=sid,
            workspace_root=str(tmp_path / sid), source=camera.device_id, channel="camera.color.preview",
            format=MediaFormat("video", "raw:bgr8:stride=6:bigendian=0", 2, 1)) for sid in ("a", "b")))
        transport = hardware.get_open_transport(camera.device_id)
        assert len(hardware.holders(camera.device_id)) == 2
        async def ingested():
            while not all(any(pump["stream_id"] == stream and pump["captured_packets"] > 0
                              for pump in attachment.status()["sources"])
                          for attachment, stream in zip((a, b), streams)):
                await asyncio.sleep(.005)
        await asyncio.wait_for(ingested(), 2)
        await a.aclose()
        assert transport._hub.running and not sdk.stopped
        assert len(hardware.holders(camera.device_id)) == 1 and not b.status()["closed"]
        await b.aclose()
        assert sdk.stopped and not hardware.holders(camera.device_id) and not hardware.opened_devices()
    finally:
        await service._session_registry.drain_background()
        await hardware.close_all()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
async def test_source_declaration_change_during_consent_never_acquires(tmp_path, monkeypatch):
    service, owner, _, human, memory = await service_fixture(tmp_path, monkeypatch)
    hardware = HardwareRegistry(HardwareSettings(enabled=True), providers=())
    hardware.register_external_contexts("replacement", Provider().discover())
    hardware.load()
    service.context._hardware_registry = hardware
    opened = []
    async def capture():
        opened.append(True)
        raise AssertionError("changed declaration must not acquire")
    async def approve(request):
        changed = replace(hardware.context("microphone"), display_name="changed microphone")
        hardware.register_external_contexts("replacement", (changed,))
        await hardware.reconcile()
        return ApprovalDecision.ALLOW_SESSION
    human.request_approval = approve
    async def deliver(chunk):
        pass
    async def hold(scope):
        return True
    try:
        with pytest.raises(ServiceError) as error:
            await service.attach_realtime(session_id="a", workspace_root=str(tmp_path / "a"),
                source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(),
                deliver=deliver, hold=hold, source_factory=capture)
        assert error.value.failure.code == "media_source_changed" and not opened and not owner._streams
    finally:
        await service._session_registry.drain_background()
        await hardware.close_all()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("overrides", [
    {"sources": ""}, {"sources": {}}, {"sources": False}, {"source": []},
    {"session_id": ""}, {"format": {"modality": "audio", "codec": []}},
    {"format": {"modality": "audio", "codec": "pcm_s16le", "unknown": 1}},
    {"sources": [{"source": "camera", "channel": "rgb", "format": []}]},
    {"sources": [{"source": "microphone", "channel": "pcm", "format": {
        "modality": "audio", "codec": "pcm_s16le", "sample_rate": 16000, "channels": 1}}]},
])
async def test_rpc_attachment_malformed_input_is_typed_before_consent(tmp_path, monkeypatch, overrides):
    from leapflow.daemon.realtime import realtime_attach
    from dataclasses import asdict

    service, owner, _, human, memory = await service_fixture(tmp_path, monkeypatch)
    stream = realtime_attach(service, **{ "session_id": "a", "workspace_root": str(tmp_path / "a"),
        "source": "microphone", "channel": "pcm", "format": asdict(FORMAT), **overrides})
    try:
        with pytest.raises(ServiceError) as error:
            await anext(stream)
        assert error.value.failure.code == "media_invalid_attachment"
        assert not human.requests and not owner._streams
        assert not service.context._hardware_registry.opened_devices()
    finally:
        await stream.aclose()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
async def test_rpc_attachments_route_consent_and_turns_then_release_on_disconnect(tmp_path, monkeypatch):
    import sys
    import time
    from dataclasses import asdict
    from leapflow.daemon._transport import get_transport
    from leapflow.daemon.client import DaemonClient
    from leapflow.daemon.approval_coordinator import _DaemonApprovalGate
    from leapflow.hardware.transports.media import build_transport
    from test_hardware_audio import NativeStream
    from test_daemon_rpc import _short_tempdir, _start_server

    native = []
    class PacedStream(NativeStream):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._next_ready = 0.0

        @property
        def read_available(self):
            if self.available_frames <= 0:
                self.polled.set()
                return 0
            now = time.monotonic()
            if now < self._next_ready:
                return 0
            self._next_ready = now + .02
            return self.available_frames
    def open_native(**kwargs):
        stream = PacedStream(**kwargs)
        native.append(stream)
        return stream
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(
        RawInputStream=open_native, PortAudioError=OSError))
    service, owner, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    hardware = HardwareRegistry(HardwareSettings(enabled=True), providers=(),
                               transport_factories={"media": build_transport})
    hardware.register_external_contexts("microphones", tuple(replace(Provider().discover()[0],
        device_id="mic_" + sid, transport=TransportRef("media", {
            "kind": "microphone", "audio_device": sid})) for sid in ("a", "b")))
    hardware.load()
    service.context._hardware_registry = hardware
    service.context._approval_orchestrator = ApprovalOrchestrator(
        _DaemonApprovalGate(service._approval_coordinator),
        grants=JsonApprovalGrantStore(tmp_path / "routed-grants.json"))
    async def wait_until(predicate):
        while not predicate():
            await asyncio.sleep(.01)
    try:
        with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
            server, task, runtime_dir = await _start_server(Path(root), service, stream_heartbeat_s=.02)
            clients = [DaemonClient(get_transport().readiness_path(runtime_dir)) for _ in range(2)]
            streams = [client.realtime_attach(session_id=sid, workspace_root=str(tmp_path / sid),
                source="mic_" + sid, channel="pcm", format=asdict(FORMAT))
                for client, sid in zip(clients, ("a", "b"))]
            try:
                approvals = await asyncio.wait_for(asyncio.gather(*(anext(s) for s in streams)), 3)
                assert all(e.type == "approval_request" for e in approvals) and not native
                ids = [e.metadata["approval"]["pending_id"] for e in approvals]
                assert len(set(ids)) == 2
                await asyncio.gather(*(c.approval_resolve(i, "allow_session") for c, i in zip(clients, ids)))
                active = await asyncio.wait_for(asyncio.gather(*(anext(s) for s in streams)), 3)
                assert [e.metadata["session_id"] for e in active] == ["a", "b"]
                attachments = [service._session_registry.get(sid).realtime for sid in ("a", "b")]
                assert len(native) == 2 and not service._approval_coordinator._approval_pending
                for sid, attachment in zip(("a", "b"), attachments):
                    await attachment.asr._stream.events.put(transcript(sid, "workspace " + sid))
                async def final(stream, sid):
                    async for event in stream:
                        assert event.metadata.get("session_id") in (None, sid)
                        if event.type == "final":
                            return event.content
                finals = await asyncio.wait_for(asyncio.gather(*(final(s, sid)
                    for s, sid in zip(streams, ("a", "b")))), 5)
                assert finals == ["workspace a", "workspace b"]
                await streams[0].aclose()
                await asyncio.wait_for(wait_until(lambda: attachments[0].status()["closed"]
                    and not hardware.holders("mic_a")), 3)
                assert not attachments[1].status()["closed"] and hardware.holders("mic_b")
                assert (await clients[1].realtime_control("b", str(tmp_path / "b")))["ok"]
                await streams[1].aclose()
                await asyncio.wait_for(wait_until(lambda: attachments[1].status()["closed"]
                    and not hardware.holders("mic_b")), 3)
                assert all(s.closed for s in native) and not owner._streams
            finally:
                await asyncio.gather(*(s.aclose() for s in streams), return_exceptions=True)
                await server.stop()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    finally:
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await hardware.close_all()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["invalid", "deny", "disconnect"])
async def test_rpc_attachment_refusal_and_pending_consent_cleanup(tmp_path, monkeypatch, ending):
    from dataclasses import asdict
    from leapflow.daemon._transport import get_transport
    from leapflow.daemon.client import DaemonClient, DaemonRpcError
    from leapflow.daemon.approval_coordinator import _DaemonApprovalGate
    from leapflow.daemon.protocol import ErrorCode
    from test_daemon_rpc import _short_tempdir, _start_server

    service, owner, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    service.context._approval_orchestrator = ApprovalOrchestrator(
        _DaemonApprovalGate(service._approval_coordinator))
    try:
        with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
            server, task, runtime_dir = await _start_server(Path(root), service, stream_heartbeat_s=.02)
            client = DaemonClient(get_transport().readiness_path(runtime_dir))
            stream = client.realtime_attach(session_id="a", workspace_root=str(tmp_path / "a"),
                source="microphone", channel="pcm", format={} if ending == "invalid" else asdict(FORMAT))
            try:
                if ending != "invalid":
                    event = await asyncio.wait_for(anext(stream), 3)
                    assert event.type == "approval_request"
                    assert not owner._streams and not service.context._hardware_registry.opened_devices()
                    if ending == "deny":
                        await client.approval_resolve(event.metadata["approval"]["pending_id"], "deny")
                    else:
                        await stream.aclose()
                if ending != "disconnect":
                    with pytest.raises(DaemonRpcError) as error:
                        await asyncio.wait_for(anext(stream), 3)
                    assert error.value.code == ErrorCode.INVALID_PARAMS
                    failure = error.value.data["failure"]
                    assert failure["side_effect_state"] == "none"
                    assert failure["code"] == ("media_invalid_attachment" if ending == "invalid" else "consent_required")
                    if ending == "deny":
                        assert "Do not retry" in str(error.value)
                async def released():
                    while service._approval_coordinator._approval_pending or (
                            service._session_registry is not None
                            and getattr(service._session_registry.get("a"), "_realtime_opening", False)):
                        await asyncio.sleep(.01)
                await asyncio.wait_for(released(), 3)
                context = service._session_registry.get("a") if service._session_registry else None
                assert context is None or context.realtime is None
                assert not owner._streams and not service.context._hardware_registry.opened_devices()
            finally:
                await stream.aclose()
                await server.stop()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    finally:
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await service.context._hardware_registry.close_all()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
async def test_wrong_workspace_source_factory_is_never_invoked(tmp_path, monkeypatch):
    service, owner, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    async def deliver(chunk):
        pass
    async def hold(scope):
        return True
    async def capture():
        raise AssertionError("wrong workspace must not open any source")
    try:
        await service.attach_realtime(session_id="a", workspace_root=str(tmp_path / "a"),
            source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold)
        with pytest.raises(ServiceError) as error:
            await attach_realtime_source(service, session_id="a", workspace_root=str(tmp_path / "b"),
                source="microphone", channel="pcm", format=FORMAT, factory=capture)
        assert error.value.failure.code == "media_invalid_attachment"
    finally:
        await service._session_registry.drain_background()
        await owner.aclose()
        memory.close()
