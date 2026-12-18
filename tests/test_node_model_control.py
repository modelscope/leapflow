# Copyright (c) Alibaba, Inc. and its affiliates.
"""Shared registry/RPC/media composition; fake only native capture and model I/O."""
from __future__ import annotations

import asyncio
import tempfile
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path

import httpx
import pytest
from aiohttp import ClientSession

from conftest import make_settings
from leapflow.config_service import ConfigService
from leapflow.daemon.client import DaemonClient, DaemonRpcError
from leapflow.daemon.lifecycle import DaemonLock
from leapflow.daemon.node import NodeModelControl, node_model_control
from leapflow.domain.events import RecordScope
from leapflow.hardware.context import Channel, HardwareContext, TransportRef
from leapflow.hardware.registry import HardwareRegistry, HardwareSettings
from leapflow.hardware.transports.simulated import SimulatedTransport
from leapflow.hardware.vision import FrameHub
from leapflow.hardware.vision.stream import FrameHubSource
from leapflow.layout import workspace_id_for_path
from leapflow.llm.services.media import ModelMediaClient, pack, unpack
from leapflow.llm.services.composition import camera_consent_id
from leapflow.security.actions import ActionDescriptor, ActionKind
from leapflow.llm.services.protocol import ServiceError
from leapflow.security.approval import ApprovalDecision
from leapflow.security.orchestrator import ApprovalOrchestrator
from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context
from leapflow.utils.build_info import capture_build_info
from test_conversation_service import omni_declaration, owner_fixture, wait_until
from test_daemon_realtime import Human
from test_frame_hub import _SteppedProducer
from test_model_camera_fusion import SOURCES
from test_model_media_endpoint import AUTH, admit
from test_model_services import recorded_response


@asynccontextmanager
async def composition(tmp_path, port):
    settings = make_settings(str(tmp_path))
    transports = {}

    class NativeCamera(SimulatedTransport):
        async def open(self, context):
            status = await super().open(context)
            self.hub = FrameHub(_SteppedProducer(), name=context.device_id, poll_timeout_s=.01).start()
            transports[context.device_id] = self
            return status

        async def open_media_source(self, channel_id, *, format, timeout_s, max_bytes):
            return FrameHubSource(self.hub, lambda frame: frame.native, plane_name=channel_id,
                                  source_epoch=channel_id, timeout_s=timeout_s, max_bytes=max_bytes)

        async def close(self):
            self.hub.stop()
            await super().close()

    class Cameras:
        kind = "static"

        def discover(self):
            return tuple(HardwareContext(source.source, location="local", device_class="camera",
                transport=TransportRef("native-camera"), channels=(Channel("rgb", "read", "image", "rgb8",
                privacy="environment"),)) for source in SOURCES)

    hardware = HardwareRegistry(HardwareSettings(enabled=True), providers=[Cameras()],
        transport_factories={"native-camera": lambda config: NativeCamera(config)})
    hardware.load()
    url = f"http://127.0.0.1:{port}"
    node = owner_fixture(lambda _: httpx.Response(200, json=recorded_response({"answer": "node"})),
        auth=AUTH, resolve_secret=lambda _: "test-scoped-media-key",
        media_endpoint={"mode": "serve", "url": url})
    host = owner_fixture(lambda _: pytest.fail("Host must not call native model directly"),
        auth=AUTH, resolve_secret=lambda _: "test-scoped-media-key", allow_remote=True,
        processing_location="remote", media_endpoint={"mode": "connect", "url": url})
    node._profile_id = host._profile_id = "p"
    control = NodeModelControl(settings, hardware, node, capture_build_info())
    assert control.registry is hardware and control.models is node
    assert not transports and not node._deployment._media and not node._handles
    await node.model_operation("serve", "omni")
    try:
        yield control, node, host, hardware, transports
    finally:
        await host.aclose()
        await node.aclose()
        await hardware.close_all()


async def acquire(host, scope, workspace, gate, sources=SOURCES, *, context_session=None):
    token = set_tool_context(ToolExecutionContext.from_strings(
        workspace_root=str(workspace), session_id=context_session or scope.session_id, orchestrator=gate))
    try:
        return await host.acquire_conversation("omni", scope=scope, authorize_remote=admit, camera_sources=sources)
    finally:
        reset_tool_context(token)


@pytest.mark.asyncio
async def test_source_grants_bind_two_workspaces_selection_and_declarations(tmp_path, unused_tcp_port):
    async with composition(tmp_path, unused_tcp_port) as (control, node, host, hardware, transports):
        human = Human(ApprovalDecision.ALLOW_SESSION)
        gate = ApprovalOrchestrator(human)
        paths = [tmp_path / name for name in ("a", "b")]
        scopes = [RecordScope("p", workspace_id_for_path(path), "same-id") for path in paths]
        a, b = await asyncio.gather(*(acquire(host, scope, path, gate) for scope, path in zip(scopes, paths)))
        assert len(human.requests) == 2, "Same-environment cameras prompt once per exact workspace/set"
        assert len(transports) == 2 and all(transport.hub.running for transport in transports.values())
        assert not control._approval_coordinator.pending_count()
        assert not control._approval_coordinator._live_routes
        await a.aclose()
        assert all(transport.hub.running for transport in transports.values()), "The other session retains shared capture"
        a = await acquire(host, scopes[0], paths[0], gate)
        assert len(human.requests) == 2, "Unchanged scoped grants remain reusable on the host"
        await a.aclose()
        a = await acquire(host, scopes[0], paths[0], gate, SOURCES[:1])
        assert len(human.requests) == 3, "Changing selected source set does not inherit a broader grant"
        await a.aclose()
        hardware._contexts["global"] = replace(hardware.context("global"), display_name="changed declaration")
        a = await acquire(host, scopes[0], paths[0], gate)
        assert len(human.requests) == 4, "Changed node declarations invalidate previous source grants"
        assert human.requests[-1].metadata["action"]["metadata"]["approval_binding"]["declarations_sha256"]
        await a.aclose()
        await b.aclose()
        assert not hardware._holds and not node._camera_conversations and not host._camera_conversations


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["absent", "workspace", "session", "denied", "raising"])
async def test_wrong_or_failed_host_gate_cannot_acquire_node_cameras(tmp_path, unused_tcp_port, mode):
    async with composition(tmp_path, unused_tcp_port) as (control, node, host, hardware, transports):
        path = tmp_path / "own"
        scope = RecordScope("p", workspace_id_for_path(path), "same-id")
        human = Human(ApprovalDecision.DENY if mode == "denied" else ApprovalDecision.ALLOW_SESSION)
        if mode == "raising":
            async def broken(request):
                raise OSError("human surface disconnected")
            human.request_approval = broken
        gate = None if mode == "absent" else ApprovalOrchestrator(human)
        with pytest.raises(ServiceError) as error:
            await acquire(host, scope, tmp_path / "foreign" if mode == "workspace" else path, gate,
                          context_session="foreign" if mode == "session" else None)
        assert error.value.failure.code == "consent_required"
        assert not transports and not hardware._holds and not host._handles and not node._handles
        assert not control._approval_coordinator.pending_count()


@pytest.mark.asyncio
async def test_human_wait_exceeds_network_deadline_without_opening_capture(tmp_path, unused_tcp_port):
    async with composition(tmp_path, unused_tcp_port) as (control, node, host, _, transports):
        for owner in (node, host):
            spec = owner._specs["omni"]
            owner.publish((replace(spec, limits=replace(spec.limits, deadline_s=.15)),))
        await node.model_operation("stop", "omni")
        await node.model_operation("serve", "omni")
        entered, release = asyncio.Event(), asyncio.Event()
        human = Human(ApprovalDecision.ALLOW_SESSION)
        original = human.request_approval
        async def wait(request):
            entered.set()
            await release.wait()
            return await original(request)
        human.request_approval = wait
        path = tmp_path / "a"
        scope = RecordScope("p", workspace_id_for_path(path), "s")
        task = asyncio.create_task(acquire(host, scope, path, ApprovalOrchestrator(human)))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            await asyncio.sleep(.3)
            assert not task.done() and not transports and control._approval_coordinator.pending_count() == 1
            release.set()
            provider = await asyncio.wait_for(task, 2)
            await provider.aclose()
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["disconnect", "wrong-id", "foreign-decision", "extra"])
async def test_setup_disconnect_and_invalid_replies_release_pending_without_capture(tmp_path, unused_tcp_port, reply):
    async with composition(tmp_path, unused_tcp_port) as (control, node, _, hardware, transports):
        scope = RecordScope("p", "w", "s")
        async with ClientSession() as client:
            ws = await client.ws_connect(f"http://127.0.0.1:{unused_tcp_port}/session",
                headers={"Authorization": "Bearer test-scoped-media-key"})
            await ws.send_bytes(pack({"kind": "open", "scope": asdict(scope),
                "sources": [asdict(s) for s in SOURCES], "model": node._specs["omni"].model}, 65536))
            prompt = unpack((await ws.receive()).data, 65536)
            assert prompt["kind"] == "source_consent" and prompt["scope"] == asdict(scope)
            if reply != "disconnect":
                value = {"kind": "source_consent", "pending_id": prompt["approval"]["pending_id"], "decision": "allow_once"}
                if reply == "wrong-id":
                    value["pending_id"] = "foreign"
                elif reply == "foreign-decision":
                    value["decision"] = "allow_all_session"
                else:
                    value["extra"] = True
                await ws.send_bytes(pack(value, 65536))
                assert unpack((await ws.receive()).data, 65536)["kind"] == "error"
                assert unpack((await ws.receive()).data, 65536)["kind"] == "disposed"
            await ws.close()
        await asyncio.wait_for(wait_until(lambda: not control._approval_coordinator.pending_count()), 2)
        await asyncio.wait_for(wait_until(lambda: not node._deployment._media["omni"].scopes), 2)
        assert not transports and not hardware._holds and not control._approval_coordinator._live_routes


@pytest.mark.asyncio
@pytest.mark.parametrize("corruption", ["scope", "source", "session", "privacy", "binding-scope",
                                      "binding-sources", "digest", "pending", "extra", "replay"])
async def test_host_refuses_malformed_or_replayed_node_prompts_before_human(tmp_path, corruption):
    owner = owner_fixture(lambda _: pytest.fail("Consent must not infer"),
        auth=AUTH, resolve_secret=lambda _: "test-scoped-media-key",
        media_endpoint={"mode": "connect", "url": "http://127.0.0.1:8080"})
    handle = await owner.acquire("omni")
    scope = RecordScope("p", workspace_id_for_path(tmp_path), "s")
    client = ModelMediaClient(handle, scope)
    client.sources = SOURCES
    human = Human(ApprovalDecision.ALLOW_SESSION)
    gate = ApprovalOrchestrator(human)
    sent = []

    class Socket:
        async def receive(self):
            await asyncio.Event().wait()
        async def send_bytes(self, payload):
            sent.append(unpack(payload, 65536))

    client.ws = Socket()
    descriptor = replace(ActionDescriptor.device(kind=ActionKind.DEVICE_READ.value,
        device_id=SOURCES[0].source, channel_id=SOURCES[0].channel, reversible=True,
        metadata={"privacy": "environment", "consent_scope": "local-environment:camera",
                  "approval_binding": {"scope": asdict(scope), "sources": [asdict(s) for s in SOURCES],
                                       "declarations_sha256": "a" * 64}}), session_id=camera_consent_id(scope))
    action = descriptor.to_dict()
    body = {"kind": "source_consent", "scope": asdict(scope),
            "approval": {"pending_id": "first", "metadata": {"action": action}}}
    binding = action["metadata"]["approval_binding"]
    if corruption == "scope":
        body["scope"]["workspace_id"] = "foreign"
    elif corruption == "source":
        action["metadata"]["device_id"] = "foreign"
    elif corruption == "session":
        action["session_id"] = "foreign"
    elif corruption == "privacy":
        action["metadata"]["privacy"] = "public"
    elif corruption == "binding-scope":
        binding["scope"]["workspace_id"] = "foreign"
    elif corruption == "binding-sources":
        binding["sources"] = binding["sources"][:1]
    elif corruption == "digest":
        binding["declarations_sha256"] = "Z" * 64
    elif corruption == "pending":
        body["approval"]["pending_id"] = []
    elif corruption == "extra":
        body["extra"] = True
    token = set_tool_context(ToolExecutionContext.from_strings(
        workspace_root=str(tmp_path), session_id=scope.session_id, orchestrator=gate))
    asked = set()
    try:
        if corruption == "replay":
            await client._source_consent(body, asked)
            assert len(human.requests) == 1 and sent[0]["decision"] == "allow_once"
        with pytest.raises(ServiceError) as error:
            await client._source_consent(body, asked)
        assert error.value.failure.code == "permission_denied"
        assert len(human.requests) == (1 if corruption == "replay" else 0)
        assert len(sent) == (1 if corruption == "replay" else 0)
    finally:
        reset_tool_context(token)
        await handle.aclose()
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["disconnect", "cancel"])
async def test_host_prompt_termination_cancels_human_and_socket_wait(tmp_path, termination):
    owner = owner_fixture(lambda _: pytest.fail("Consent must not infer"))
    handle = await owner.acquire("omni")
    client = ModelMediaClient(handle, RecordScope("p", workspace_id_for_path(tmp_path), "s"))
    entered, disconnected = asyncio.Event(), asyncio.Event()
    human_cancelled, socket_cancelled = asyncio.Event(), asyncio.Event()

    class Surface:
        async def request_approval(self, request):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                human_cancelled.set()

    class Socket:
        async def receive(self):
            try:
                await disconnected.wait()
            finally:
                socket_cancelled.set()

    client.ws = Socket()
    descriptor = ActionDescriptor.device(kind=ActionKind.DEVICE_READ.value,
        device_id="global", channel_id="rgb", reversible=True,
        metadata={"privacy": "environment"})
    task = asyncio.create_task(client._decide_source(ApprovalOrchestrator(Surface()), descriptor))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        if termination == "disconnect":
            disconnected.set()
            with pytest.raises(ServiceError) as error:
                await asyncio.wait_for(task, 2)
            assert error.value.failure.code == "model_connection_lost"
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert human_cancelled.is_set() and socket_cancelled.is_set()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await handle.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_profile_rpc_reuses_owner_and_releases_socket_lock_on_shutdown(tmp_path):
    settings = make_settings(str(tmp_path))
    hardware = HardwareRegistry(HardwareSettings(enabled=True), providers=[])
    hardware.load()
    ConfigService(settings, hardware_registry=hardware).set_model_service("omni", omni_declaration())
    owner = owner_fixture(lambda _: pytest.fail("Startup/status must not infer"))
    stop = asyncio.Event()
    build = capture_build_info()
    with tempfile.TemporaryDirectory(prefix="lfn-", dir="/tmp") as root:
        settings = replace(settings, runtime_dir=Path(root))
        lock = DaemonLock(settings.runtime_dir / "leapd.lock")
        try:
            async with node_model_control(settings, hardware, owner, build, stop):
                client = DaemonClient(settings.runtime_dir / "leapd.sock")
                state = await client.status("foreign")
                assert state["role"] == "hardware_node" and state["session_id"] is None
                assert state["build"] == build.to_dict() and not owner._handles
                assert not lock.acquire()
                with pytest.raises(DaemonRpcError):
                    await client.request("session.create", {})
                result = await client.command_execute("config", "llm services status omni")
                assert result["ok"] and result["result"]["service_id"] == "omni"
            assert not (settings.runtime_dir / "leapd.sock").exists()
            assert not (settings.runtime_dir / "leapd.pid").exists()
            assert lock.acquire()
        finally:
            lock.release()
            await owner.aclose()
            await hardware.close_all()
