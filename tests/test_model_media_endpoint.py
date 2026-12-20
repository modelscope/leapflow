# Copyright (c) Alibaba, Inc. and its affiliates.
"""Real loopback binary endpoint, owners and stores; only native/model I/O is fake."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import struct
import subprocess
import threading
import wave
from dataclasses import asdict, replace

import httpx
import pytest
from aiohttp import ClientSession, WSServerHandshakeError, web
from aiohttp.test_utils import TestServer

from leapflow.domain.events import RecordScope
from leapflow.domain.media_stream import MediaStreamConfig
from leapflow.llm.base import LLMChatResponse
from leapflow.llm.services.config import parse_services
from leapflow.llm.services.conversation import bind_conversation
from leapflow.llm.services.media import pack, unpack
from leapflow.llm.services.protocol import ServiceError
from leapflow.llm.services.telemetry import capture_inference
from test_conversation_service import omni_declaration, owner_fixture, wait_until
from test_model_camera_fusion import SOURCES, fixture, publish_both
from test_model_services import recorded_response

AUTH = {"mode": "secret", "ref": "secret://profile/models/media"}


def wav_message():
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(b"\x01\x00" * 320)
    return [{"role": "user", "content": [{"type": "input_audio", "input_audio": {
        "format": "wav", "data": base64.b64encode(output.getvalue()).decode()}}]}]


def test_binary_media_roundtrip_is_detached_and_bounded():
    body = {"kind": "chat", "messages": wav_message()}
    original = json.dumps(body)
    frame = pack(body, 4096)
    assert b'"binary":0' in frame and b"RIFF" in frame
    assert body["messages"][0]["content"][0]["input_audio"]["data"].encode() not in frame
    assert unpack(frame, 4096) == body and json.dumps(body) == original
    for broken in (frame[:-1], frame + b"x", b"json", struct.pack("!I", len(frame) * 2) + frame[4:]):
        with pytest.raises(ServiceError):
            unpack(broken, 4096)
    with pytest.raises(ServiceError):
        pack(body, 64)


@pytest.mark.parametrize("header,blob", [
    ({"v": True, "body": {}, "sizes": []}, b""),
    ({"v": 2, "body": {}, "sizes": []}, b""),
    ({"v": 1, "body": [], "sizes": []}, b""),
    ({"v": 1, "body": {"id": float("nan")}, "sizes": []}, b""),
    ({"v": 1, "body": {"id": float("inf")}, "sizes": []}, b""),
    ({"v": 1, "body": {}, "sizes": [True]}, b"x"),
    ({"v": 1, "body": {}, "sizes": [0]}, b""),
    ({"v": 1, "body": {}, "sizes": [-1]}, b""),
    ({"v": 1, "body": {}, "sizes": [1]}, b"x"),
    ({"v": 1, "body": {"result": {"audio": {"data": {"binary": 1}}}}, "sizes": [1]}, b"x"),
])
def test_binary_protocol_rejects_wrong_versions_nonfinite_json_and_undeclared_blobs(header, blob):
    encoded = json.dumps(header).encode()
    frame = struct.pack("!I", len(encoded)) + encoded + blob
    with pytest.raises(ServiceError) as error:
        unpack(frame, len(frame))
    assert error.value.failure.code == "model_invalid_request"


def test_binary_protocol_accepts_exact_limit_and_rejects_invalid_audio_encoding():
    body = {"kind": "chat", "messages": wav_message()}
    frame = pack(body, 4096)
    assert pack(body, len(frame)) == frame and unpack(frame, len(frame)) == body
    with pytest.raises(ServiceError):
        unpack(frame, len(frame) - 1)
    body["messages"][0]["content"][0]["input_audio"]["data"] = "invalid!"
    with pytest.raises(ServiceError):
        pack(body, 4096)


@pytest.mark.parametrize("changes", [
    {"auth": {"mode": "none"}},
    {"media_endpoint": {"mode": "invalid", "url": "http://127.0.0.1:8090"}},
    {"media_endpoint": {"mode": "serve", "url": "https://127.0.0.1:8090"}},
    {"media_endpoint": {"mode": "serve", "url": "http://127.0.0.1"}},
    {"media_endpoint": {"mode": "serve", "url": "http://127.0.0.1:8090", "max_sessions": False}},
    {"media_endpoint": {"mode": "connect", "url": "http://192.0.2.1:8090"}},
    {"processing_location": "remote"},
])
def test_endpoint_requires_explicit_typed_locality_and_auth(changes):
    value = omni_declaration(auth=AUTH, media_endpoint={"mode": "serve", "url": "http://127.0.0.1:8090"})
    with pytest.raises(ValueError):
        parse_services({"omni": {**value, **changes}})


def test_node_camera_selection_surfaces_in_normal_media_config():
    value = {"conversation_service": "omni", "node_cameras": [asdict(s) for s in SOURCES]}
    assert MediaStreamConfig.from_json(json.dumps(value)).node_cameras == SOURCES
    for cameras in ([{}], [asdict(SOURCES[0])] * 2, {"global": "rgb"}):
        with pytest.raises(ValueError):
            MediaStreamConfig.from_json(json.dumps({**value, "node_cameras": cameras}))


async def pair(port, *, authorized=True, respond=None, speech_mode=False, speech_language=""):
    url = f"http://127.0.0.1:{port}"
    capabilities = {"conversation": {"audio_input": True, "image_input": True, "tool_output": True,
        "audio_output": True, "audio_voice": "test", "audio_output_mode": "speech",
        "audio_language": speech_language}} if speech_mode else {}
    node, factory, stores, captures, approvals, requests = fixture(authorized=authorized, respond=respond,
        auth=AUTH, media_endpoint={"mode": "serve", "url": url}, **capabilities)
    node._resolve_secret = lambda _: "test-scoped-media-key"
    node._profile_id = "p"
    result = await node.model_operation("serve", "omni")
    assert result["media_endpoint"]["sessions"] == 0 and not captures and not stores
    def refuse_direct(request):
        pytest.fail("The host must use binary transport, not send images/audio to the model directly")
    host = owner_fixture(refuse_direct, resolve_secret=lambda _: "test-scoped-media-key", auth=AUTH,
        allow_remote=True, processing_location="remote", media_endpoint={"mode": "connect", "url": url}, **capabilities)
    host._profile_id = "p"
    return node, host, stores, captures, approvals, requests


async def admit():
    return True


@pytest.mark.asyncio
@pytest.mark.parametrize("inference", [False, True])
async def test_on_demand_node_status_tracks_capture_without_inference_or_new_owners(unused_tcp_port, inference):
    entered, release = asyncio.Event(), asyncio.Event()

    async def respond(request):
        entered.set()
        await release.wait()
        return httpx.Response(200, json=recorded_response({"answer": "received"}))

    node, host, stores, captures, approvals, requests = await pair(unused_tcp_port, respond=respond)
    running = None
    try:
        a, b = await asyncio.gather(*(host.acquire_conversation("omni", scope=RecordScope("p", sid, sid),
            authorize_remote=admit, camera_sources=SOURCES) for sid in ("a", "b")))
        local = node._camera_conversations[("omni", a.scope)]
        await publish_both(local, captures)
        if inference:
            running = asyncio.create_task(a.achat(wav_message()))
            await asyncio.wait_for(entered.wait(), 1)
        for source in SOURCES:
            captures[(a.scope, source.source)].push()
        await asyncio.wait_for(wait_until(lambda: stores[a.scope].received == 4), 1)
        transport = a.handle.conversation_transport
        assert all(row["captured_packets"] == 0 for row in transport.node_status["node_cameras"]["capture"])
        await asyncio.gather(*(a.refresh_status() for _ in range(20)))
        view = transport.status()
        assert transport.status_identity == 1 and transport.identity == int(inference)
        assert view["status_observation"] == "cached_node_snapshot" and view["status_refresh"]
        assert 0 <= view["status_age_s"] < .25 and 0 <= view["status_round_trip_s"] < .25
        assert view["status_error"] == "" and view["node"]["scope"] == asdict(a.scope)
        cameras = view["node"]["node_cameras"]
        assert all(row["captured_packets"] == row["source_verified_ingested"] == 2 for row in cameras["capture"])
        assert cameras["prepared_requests"] == int(inference)
        assert len(requests) == int(inference) and len(captures) == 4 and len(approvals) == 2
        assert len(host._handles) == len(node._handles) == 2
        assert not any(capture.closed for capture in captures.values())
        assert b.handle.conversation_transport.node_status["node_cameras"]["media"]["unique_ingested"] == 0
        if running is not None:
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running
        await a.aclose()
        await a.refresh_status()
        assert transport.disposed and transport.status_identity == 1
        assert not any(captures[(b.scope, source.source)].closed for source in SOURCES)
        await b.aclose()
        assert not host._handles and not node._handles and not node._deployment._media["omni"].scopes
    finally:
        release.set()
        if running is not None:
            await asyncio.gather(running, return_exceptions=True)
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["chat", "cancel", "close"])
async def test_stalled_node_observer_send_is_bounded_and_never_blocks_controls(unused_tcp_port, monkeypatch, control):
    entered, drained, inference = asyncio.Event(), asyncio.Event(), asyncio.Event()
    attempts = []
    original = web.WebSocketResponse.send_bytes

    async def send(ws, data, *args, **kwargs):
        body = unpack(data, 1024 * 1024)
        if body.get("kind") == "status" and body["status"]["scope"]["session_id"] == "a":
            attempts.append(body["id"])
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                drained.set()
        else:
            await original(ws, data, *args, **kwargs)

    async def respond(request):
        if control == "cancel" and not inference.is_set():
            inference.set()
            await asyncio.Event().wait()
        return httpx.Response(200, json=recorded_response({"answer": "received"}))

    monkeypatch.setattr(web.WebSocketResponse, "send_bytes", send)
    node, host, _, _, _, _ = await pair(unused_tcp_port, respond=respond)
    running = refresh = None
    try:
        a, b = await asyncio.gather(*(host.acquire_conversation("omni", scope=RecordScope("p", sid, sid),
            authorize_remote=admit) for sid in ("a", "b")))
        transport = a.handle.conversation_transport
        if control == "cancel":
            running = asyncio.create_task(a.achat(wav_message()))
            await asyncio.wait_for(inference.wait(), 1)
        refresh = asyncio.create_task(transport.refresh_status(timeout_s=1))
        await asyncio.wait_for(entered.wait(), 1)
        for identity in range(2, 22):
            await transport.ws.send_bytes(pack({"kind": "status", "id": identity}, 65536))
        if control == "close":
            await asyncio.wait_for(a.aclose(), .2)
            assert transport.disposed and drained.is_set()
        elif control == "cancel":
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(running, .2)
            assert not drained.is_set() and not transport.closed
        else:
            assert (await asyncio.wait_for(a.achat(wav_message()), .2)).content
            assert not drained.is_set() and not transport.closed
        assert (await b.achat(wav_message())).content
        assert attempts == [1]
        if control != "close":
            await asyncio.wait_for(drained.wait(), .5)
            await a.aclose()
        await refresh
        await b.aclose()
        assert not host._handles and not node._handles and not node._deployment._media["omni"].scopes
    finally:
        for task in (running, refresh):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(*(task for task in (running, refresh) if task is not None), return_exceptions=True)
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["timeout", "cancel", "close", "foreign", "wrong_id", "malformed", "unadvertised"])
async def test_observation_failure_never_becomes_inference_or_unverified_disposal(outcome):
    scope = RecordScope("p", "w", "s")
    spec = parse_services({"omni": omni_declaration()})[0]
    own = {"scope": asdict(scope), "model": spec.model, "service_id": "omni", "node_cameras": None}
    entered, release = asyncio.Event(), asyncio.Event()
    observations, chats, tasks = [], [], []

    async def external_node(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        assert unpack((await ws.receive()).data, 65536)["scope"] == asdict(scope)
        await ws.send_bytes(pack({"kind": "ready", "model": spec.model, "status_refresh": outcome != "unadvertised",
            "capabilities": asdict(spec.conversation), "status": own}, 65536))

        async def observe(body):
            observations.append(body)
            entered.set()
            if outcome in {"timeout", "cancel", "close"}:
                await release.wait()
            if ws.closed:
                return
            value = {**own, "scope": {**asdict(scope), "session_id": "foreign"}} if outcome == "foreign" else own
            reply = {"kind": "status", "id": body["id"] + int(outcome == "wrong_id"), "status": value}
            if outcome == "malformed":
                reply["extra"] = "undeclared"
            await ws.send_bytes(pack(reply, 65536))

        try:
            async for frame in ws:
                body = unpack(frame.data, 65536)
                if body == {"kind": "close"}:
                    await ws.send_bytes(pack({"kind": "disposed"}, 65536))
                    break
                if body["kind"] == "status":
                    tasks.append(asyncio.create_task(observe(body)))
                else:
                    chats.append(body)
                    await ws.send_bytes(pack({"kind": "result", "id": body["id"], "status": own,
                        "result": asdict(LLMChatResponse(content="ordinary response"))}, 65536))
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/session", external_node)
    async with TestServer(app) as server:
        host = owner_fixture(lambda _: pytest.fail("No direct model call"),
            resolve_secret=lambda _: "test-scoped-media-key", auth=AUTH, allow_remote=True,
            processing_location="remote", media_endpoint={"mode": "connect", "url": str(server.make_url(""))})
        host._profile_id = "p"
        try:
            provider = await host.acquire_conversation("omni", scope=scope, authorize_remote=admit)
            transport = provider.handle.conversation_transport
            refresh = asyncio.create_task(transport.refresh_status(timeout_s=.02))
            if outcome in {"timeout", "cancel", "close"}:
                await asyncio.wait_for(entered.wait(), 1)
            if outcome == "cancel":
                refresh.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await refresh
            elif outcome == "close":
                await provider.aclose()
                await refresh
                assert transport.disposed and not host._handles
                return
            else:
                await refresh
            assert transport.node_status == own and transport.identity == 0
            assert transport.status_pending is None and not transport.status_lock.locked()
            assert not transport.closed and not transport.reader.done()
            expected = {"timeout": "model_timeout", "foreign": "model_identity_mismatch",
                        "wrong_id": "model_invalid_output", "malformed": "model_invalid_output"}.get(outcome, "")
            assert transport.status()["status_error"] == expected
            assert len(observations) == int(outcome != "unadvertised")
            release.set()
            if tasks:
                await asyncio.gather(*tasks)
            assert (await provider.achat(wav_message())).content == "ordinary response"
            assert len(chats) == 1 and chats[0]["id"] == 1
            await provider.aclose()
            assert transport.disposed and not host._handles and not host._camera_conversations
        finally:
            release.set()
            await host.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mismatch", [False, True])
async def test_declared_speech_language_is_node_owned_and_checked(unused_tcp_port, mismatch):
    rendered, accepted = [], []

    async def respond(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/audio/speech"):
            rendered.append(body)
            assert body["lang"] == "zh" and body["input"] == "口令是枫树。"
            return httpx.Response(200, content=b"xx" * 240, headers={"content-type": "audio/pcm;rate=24000"})
        result = recorded_response({})
        result["choices"][0]["message"]["content"] = "口令是枫树。"
        return httpx.Response(200, json=result)

    node, host, stores, captures, approvals, _ = await pair(
        unused_tcp_port, respond=respond, speech_mode=True, speech_language="zh")
    if mismatch:
        spec = host._specs["omni"]
        host.publish((replace(spec, conversation=replace(spec.conversation, audio_language="es")),))
    try:
        if mismatch:
            with pytest.raises(ServiceError) as error:
                await host.acquire_conversation("omni", scope=RecordScope("p", "w", "a"), authorize_remote=admit)
            assert error.value.failure.code == "model_capability_unavailable"
            assert not rendered
        else:
            provider = await host.acquire_conversation("omni", scope=RecordScope("p", "w", "a"), authorize_remote=admit)
            with bind_conversation(provider, current=lambda: True, audio_sink=accepted.append):
                assert (await provider.achat(wav_message())).content == "口令是枫树。"
            assert len(rendered) == len(accepted) == 1
            assert provider.handle.conversation_transport.node_status["audio_language"] == "zh"
            await provider.aclose()
            assert provider.handle.conversation_transport.disposed
        assert not stores and not captures and not approvals
        assert not host._handles and not node._handles
        assert not node._deployment._media["omni"].scopes
    finally:
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("speech_mode", [False, True])
async def test_exact_text_speech_is_advertised_and_never_semantic_chat(unused_tcp_port, speech_mode):
    rendered = []
    async def respond(request):
        assert request.url.path.endswith("/audio/speech"), "Synthesis must not reason through chat"
        body = json.loads(request.content)
        rendered.append(body["input"])
        return httpx.Response(200, content=b"xx" * 240, headers={"content-type": "audio/pcm;rate=24000"})
    node, host, _, _, _, _ = await pair(unused_tcp_port, respond=respond, speech_mode=speech_mode)
    try:
        provider = await host.acquire_conversation("omni", scope=RecordScope("p", "w", "a"), authorize_remote=admit)
        transport = provider.handle.conversation_transport
        assert transport.exact_text_speech is speech_mode
        if speech_mode:
            response = await transport.synthesize("Saved the photo. 照片已保存。")
            assert response.content == rendered[0] == "Saved the photo. 照片已保存。"
            assert response.audio is not None and not response.tool_calls
        else:
            with pytest.raises(ServiceError) as error:
                await transport.synthesize("Saved the photo.")
            assert error.value.failure.code == "model_capability_unavailable"
            assert not rendered and transport.identity == 0
        await provider.aclose()
        assert transport.disposed and not host._handles and not node._handles
    finally:
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [{}, {"text": ""}, {"text": "  "}, {"text": 1},
                                   {"text": "final", "tools": []}, {"text": "final", "messages": []}])
async def test_malformed_exact_text_requests_never_reach_provider(unused_tcp_port, fields):
    async def refuse(request):
        pytest.fail("Malformed speech must be rejected before provider invocation")
    node, host, _, _, _, _ = await pair(unused_tcp_port, respond=refuse, speech_mode=True)
    try:
        async with ClientSession() as client:
            async with client.ws_connect(f"http://127.0.0.1:{unused_tcp_port}/session",
                    headers={"Authorization": "Bearer test-scoped-media-key"}) as ws:
                await ws.send_bytes(pack({"kind": "open", "scope": asdict(RecordScope("p", "w", "a")),
                                          "sources": [], "model": node._specs["omni"].model}, 65536))
                ready = unpack((await ws.receive()).data, 65536)
                assert ready["kind"] == "ready" and ready["exact_text_speech"]
                await ws.send_bytes(pack({"kind": "speech", "id": 1, **fields}, 65536))
                failure = unpack((await ws.receive()).data, 65536)
                assert failure["kind"] == "error" and failure["code"] == "model_invalid_request"
                assert unpack((await ws.receive()).data, 65536)["kind"] == "disposed"
        assert not node._handles and not node._deployment._media["omni"].scopes
    finally:
        await host.aclose()
        await node.aclose()


class BoundaryPrimary:
    """External primary-model boundary; production engine/tool wiring stays real."""

    model = "configured-primary"

    def __init__(self, respond):
        self.respond = respond

    async def achat(self, messages, **kwargs):
        from leapflow.llm.base import ToolCallInfo

        assert "input_audio" not in str(messages) and "data:image" not in str(messages)
        response = await self.respond(httpx.Request("POST", "http://primary.test/chat", json={
            "messages": messages, "tools": kwargs.get("tools", [])}))
        choice = response.json()["choices"][0]
        message = choice["message"]
        return LLMChatResponse(content=message.get("content") or "", finish_reason=choice["finish_reason"],
            tool_calls=[ToolCallInfo(item["id"], item["function"]["name"],
                json.loads(item["function"]["arguments"])) for item in message.get("tool_calls", [])])


class DelayedSearch:
    """Block only external search-process I/O; ordinary tool/ledger logic stays real."""

    def __init__(self, monkeypatch):
        from leapflow.tools import file_operations

        self.entered = asyncio.Event()
        self.release = threading.Event()
        self.drained = asyncio.Event()
        self.patterns = []
        loop = asyncio.get_running_loop()
        run, which = subprocess.run, file_operations.shutil.which

        def delayed(args, **options):
            if args[0] != "rg":
                return run(args, **options)
            pattern = args[args.index("--") + 1]
            self.patterns.append(pattern)
            if pattern == "first":
                loop.call_soon_threadsafe(self.entered.set)
                try:
                    if not self.release.wait(10):
                        raise subprocess.TimeoutExpired(args, 10)
                finally:
                    loop.call_soon_threadsafe(self.drained.set)
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        monkeypatch.setattr(subprocess, "run", delayed)
        monkeypatch.setattr(file_operations.shutil, "which",
                            lambda name, *args, **kwargs: "rg" if name == "rg" else which(name, *args, **kwargs))


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [False, True])
async def test_ordinary_engine_tool_and_speech_cycle_uses_binary_node_cameras(
        tmp_path, monkeypatch, unused_tcp_port, interrupted):
    """Join production attachment, long tools, epoch invalidation, fusion and playback."""
    from test_daemon_realtime import FORMAT, service_fixture
    from test_realtime_session import NoiseGate, Playback

    service, compatibility, _, human, memory = await service_fixture(tmp_path, monkeypatch)
    semantic, rendering, delivered, holds = [], [], [], []
    entered, release = asyncio.Event(), asyncio.Event()
    speech_entered, speech_release = asyncio.Event(), asyncio.Event()
    hold_entered, hold_release = asyncio.Event(), asyncio.Event()
    search = DelayedSearch(monkeypatch)
    pcm = b"\x01\x00" * 320
    spoken = b"\x02\x00" * 240

    async def respond(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/audio/speech"):
            rendering.append(body)
            speech_entered.set()
            await speech_release.wait()
            return httpx.Response(200, content=spoken, headers={"content-type": "audio/pcm;rate=24000"})
        transcription = recorded_response({})
        transcription["choices"][0]["message"]["content"] = json.dumps({
            "utterance_kind": "speech", "speech_present": True,
            "addressed_to_assistant": True,
            "text": "Search the workspace for first and obsolete."})
        return httpx.Response(200, json=transcription)

    async def respond_primary(request):
        body = json.loads(request.content)
        semantic.append(body)
        result = recorded_response({"answer": "Both views received."})
        if len(semantic) == 1:
            entered.set()
            await release.wait()
            result["choices"][0]["message"].update(content="", tool_calls=[{
                "id": "describe", "type": "function", "function": {
                    "name": "tool_describe", "arguments": '{"tool_name":"code_search"}'}}])
            result["choices"][0]["finish_reason"] = "tool_calls"
        elif len(semantic) == 2:
            result["choices"][0]["message"].update(content="", tool_calls=[{
                "id": pattern, "type": "function", "function": {
                    "name": "code_search", "arguments": json.dumps({"pattern": pattern, "path": "."})}}
                for pattern in ("first", "obsolete")])
            result["choices"][0]["finish_reason"] = "tool_calls"
        return httpx.Response(200, json=result)

    primary = BoundaryPrimary(respond_primary)
    service.context.engine._llm = primary
    node, host, stores, captures, approvals, _ = await pair(unused_tcp_port, respond=respond, speech_mode=True)
    profile = service.context.settings.profile_manifest.profile_id
    node._profile_id = host._profile_id = profile
    service.context.model_services = host
    settings = replace(service.context.settings, agent_max_parallel_tools=1,
        native_tool_calling_enabled=True, realtime_stream=json.dumps({
        "conversation_service": "omni", "audio_processing": "off", "muted": False,
        "node_cameras": [asdict(source) for source in SOURCES]}))
    service.context.settings = service.context.engine._settings = settings
    playbacks = {sid: Playback() for sid in ("a", "b")}
    attachments = {}

    async def deliver(chunk):
        delivered.append(chunk)

    async def hold(scope):
        holds.append(scope)
        if interrupted and not hold_release.is_set():
            hold_entered.set()
            await hold_release.wait()
        return True

    async def feed(attachment, sequence):
        expected = attachment.status()["uncommitted_audio_bytes"] + len(pcm)
        await attachment.store.publish(attachment.audio.stream_id, pcm,
            sequence=sequence, source_identity=f"mac-samples-{sequence}", duration_s=.02)
        await asyncio.wait_for(wait_until(lambda: attachment.status()["uncommitted_audio_bytes"] == expected), 2)

    try:
        for sid in ("a", "b"):
            attachments[sid] = await service.attach_realtime(session_id=sid, workspace_root=str(tmp_path / sid),
                source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(),
                deliver=deliver, hold=hold, playback=playbacks[sid])
            attachment = attachments[sid]
            local = node._camera_conversations[("omni", attachment.store.scope)]
            await publish_both(local, captures)
            assert not attachment.asr and not attachment.tts
        a, b = attachments["a"], attachments["b"]
        for workspace in (tmp_path / "a", tmp_path / "b"):
            workspace.mkdir(exist_ok=True)
        await feed(a, 1)
        assert (await service.realtime_control("a", str(tmp_path / "a"), "commit"))["ok"]
        await asyncio.wait_for(entered.wait(), 2)
        # The Mac buffer and both node pumps continue while semantic work waits.
        await feed(a, 2)
        await publish_both(node._camera_conversations[("omni", a.store.scope)], captures)
        release.set()
        await asyncio.wait_for(search.entered.wait(), 2)
        assert len(semantic) == 2 and not rendering
        assert any(message["role"] == "tool" and "code_search" in str(message["content"])
                   for message in semantic[1]["messages"]), "Only the ordinary engine dispatches the complete tool"
        # Capture and the second workspace stay usable while the actual tool awaits I/O.
        if interrupted:
            assert (await service.realtime_control("a", str(tmp_path / "a"), "commit"))["ok"]
        await feed(a, 3)
        await feed(b, 1)
        await publish_both(node._camera_conversations[("omni", a.store.scope)], captures)
        assert a.status()["pending"] is interrupted and not b.status()["closed"]
        # Board observes current node counters while the ordinary execution lock is held.
        for attachment, sid in ((a, "a"), (b, "b")):
            snapshot = await service.hardware_runtime_snapshot(session_id=sid, workspace_root=str(tmp_path / sid))
            assert snapshot["ok"] and snapshot["session_id"] == sid
            view = snapshot["realtime"]
            assert view["model_transport"]["status_age_s"] < .25
            rows = view["node_cameras"]["capture"]
            assert {row["source"] for row in rows} == {source.source for source in SOURCES}
            local = node._camera_conversations[("omni", attachment.store.scope)]
            assert sum(row["unique_ingested"] for row in rows) == local.cameras.store.received
        assert len(semantic) == 2 and not rendering and search.patterns == ["first"]
        if interrupted:
            stopping = asyncio.create_task(service.realtime_control("a", str(tmp_path / "a"), "interrupt"))
            await asyncio.wait_for(hold_entered.wait(), 2)
            assert a.action_epoch == 1 and b.action_epoch == 0
            # Let the first tool return before cancellation: the next old proposal must still refuse.
            search.release.set()
            await asyncio.wait_for(search.drained.wait(), 2)
            await asyncio.wait_for(wait_until(lambda: a._active is None), 2)
            assert search.patterns == ["first"] and len(semantic) == 2 and not rendering
            hold_release.set()
            assert (await asyncio.wait_for(stopping, 2))["ok"]
            assert a.status()["hold_verified"] and not a.status()["pending"]
            assert not playbacks["a"].played and all(scope == a.store.scope for scope in holds)
            assert (await service.realtime_control("b", str(tmp_path / "b"), "commit"))["ok"]
            await asyncio.wait_for(speech_entered.wait(), 2)
            speech_release.set()
            await asyncio.wait_for(playbacks["b"].entered.wait(), 2)
            assert playbacks["b"].played == [spoken] and not b.status()["closed"]
            await a.aclose()
            assert all(captures[(a.store.scope, source.source)].closed for source in SOURCES)
            assert not any(captures[(b.store.scope, source.source)].closed for source in SOURCES)
            await b.aclose()
            assert not host._handles and not node._handles and not node._deployment._media["omni"].scopes
            return
        search.release.set()
        await asyncio.wait_for(speech_entered.wait(), 2)
        assert len(semantic) == 3 and len(rendering) == 1 and search.patterns == ["first", "obsolete"]
        assert sum(message["role"] == "tool" for message in semantic[2]["messages"]) == 3
        speech_release.set()
        await asyncio.wait_for(playbacks["a"].entered.wait(), 2)
        await asyncio.wait_for(wait_until(lambda: any(chunk.event_type == "final" for chunk in delivered)), 2)
        assert playbacks["a"].played == [spoken] and not playbacks["b"].played
        assert a.status()["speech_output"] == "native_conversation" and a.status()["state"] == "speaking"
        for body in semantic:
            assert "Search the workspace for first and obsolete." in str(body["messages"])
            assert "Admitted voice provenance:" in str(body["messages"])
            assert "input_audio" not in str(body) and "data:image" not in str(body)
        assert service._session_registry.get("a").engine._llm is primary
        final_text = next(chunk.content for chunk in delivered if chunk.event_type == "final")
        assert rendering[0]["input"] == final_text
        # Independent speech mute discards output without revoking the action epoch.
        epoch = a.action_epoch
        await a.set_muted(True)
        assert a.action_epoch == epoch and a.status()["speech_queue_bytes"] == 0
        assert not b.status()["muted"] and not b.status()["closed"]
        await a.aclose()
        assert a.replaceable and not stores[a.store.scope].status()["bytes"]
        assert all(captures[(a.store.scope, source.source)].closed for source in SOURCES)
        assert not any(captures[(b.store.scope, source.source)].closed for source in SOURCES)
        assert not b.status()["closed"] and all(hold_scope == a.store.scope for hold_scope in holds)
        assert len(approvals) == 2 and len(human.requests) == 4
        assert not host._streams and not compatibility._streams
        engine = service._session_registry.get("a").engine
        assert "input_audio" not in str(engine._wm.as_chat_messages())
        assert "data:image" not in str(engine._wm.as_chat_messages())
        assert all((chunk.metadata or {}).get("session_id") == "a" for chunk in delivered)
        await b.aclose()
        assert not host._handles and not node._handles
        assert not node._deployment._media["omni"].scopes
    finally:
        release.set()
        speech_release.set()
        hold_release.set()
        search.release.set()
        if search.entered.is_set():
            await asyncio.wait_for(search.drained.wait(), 2)
        for playback in playbacks.values():
            playback.release.set()
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await host.aclose()
        await node.aclose()
        await compatibility.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["mute", "mute_unmute", "interrupt", "close"])
async def test_rpc_controls_during_node_speech_rendering_keep_other_caller_live(
        tmp_path, monkeypatch, unused_tcp_port, control):
    """Real binary fusion, ordinary tools and RPC controls; only native I/O is substituted."""
    import tempfile
    from pathlib import Path
    from leapflow.daemon._transport import get_transport
    from leapflow.daemon.client import DaemonClient, DaemonRpcError
    from test_daemon_realtime import FORMAT, service_fixture
    from test_daemon_rpc import _short_tempdir, _start_server
    from test_realtime_session import NoiseGate, Playback

    service, compatibility, _, human, memory = await service_fixture(tmp_path, monkeypatch)
    entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    semantic, rendering, delivered, holds = [], [], [], []
    pcm = {sid: bytes([index, 0]) * 320 for index, sid in enumerate(("a", "b"), 1)}
    spoken = {sid: bytes([index, 0]) * 240 for index, sid in enumerate(("a", "b"), 3)}
    playbacks = {sid: Playback() for sid in pcm}

    async def respond(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/audio/speech"):
            rendering.append(body)
            sid = "a" if body["input"] == "Caller a final." else "b"
            if sid == "a" and not entered.is_set():
                entered.set()
                try:
                    await release.wait()
                finally:
                    finished.set()
            return httpx.Response(200, content=spoken[sid], headers={"content-type": "audio/pcm;rate=24000"})
        parts = [part for message in body["messages"] for part in
                 (message["content"] if isinstance(message.get("content"), list) else [])]
        assert sum(part["type"] == "image_url" for part in parts) == 2
        assert not body.get("tools")
        assert body.get("modalities", ["text"]) == ["text"]
        audio = next(part["input_audio"] for part in parts if part["type"] == "input_audio")
        with wave.open(io.BytesIO(base64.b64decode(audio["data"])), "rb") as reader:
            samples = reader.readframes(reader.getnframes())
        sid = next(sid for sid, data in pcm.items() if data == samples)
        result = recorded_response({})
        result["choices"][0]["message"]["content"] = json.dumps({
            "utterance_kind": "speech", "speech_present": True,
            "addressed_to_assistant": True, "text": f"Caller {sid} instruction."})
        return httpx.Response(200, json=result)

    async def respond_primary(request):
        body = json.loads(request.content)
        semantic.append(body)
        sid = next(sid for sid in pcm if f"Caller {sid} instruction." in str(body["messages"]))
        result = recorded_response({})
        message = result["choices"][0]["message"]
        if not any(message["role"] == "tool" for message in body["messages"]):
            message.update(content="", tool_calls=[{"id": "describe-" + sid, "type": "function", "function": {
                "name": "tool_describe", "arguments": '{"tool_name":"file_read"}'}}])
            result["choices"][0]["finish_reason"] = "tool_calls"
        else:
            assert any("file_read" in str(message["content"]) for message in body["messages"]
                       if message["role"] == "tool")
            message["content"] = f"Caller {sid} final."
        return httpx.Response(200, json=result)

    node, host, stores, captures, approvals, _ = await pair(unused_tcp_port, respond=respond, speech_mode=True)
    node._profile_id = host._profile_id = service.context.settings.profile_manifest.profile_id
    service.context.model_services = host
    primary = BoundaryPrimary(respond_primary)
    service.context.engine._llm = primary
    settings = replace(service.context.settings, native_tool_calling_enabled=True,
        realtime_stream=json.dumps({
        "conversation_service": "omni", "audio_processing": "off", "muted": False,
        "node_cameras": [asdict(source) for source in SOURCES]}))
    service.context.settings = service.context.engine._settings = settings
    attachments = {}

    async def deliver(chunk):
        delivered.append(chunk)

    async def hold(scope):
        holds.append(scope)
        return True

    async def feed(sid, sequence):
        attachment = attachments[sid]
        size = attachment.status()["uncommitted_audio_bytes"] + len(pcm[sid])
        await attachment.store.publish(attachment.audio.stream_id, pcm[sid], sequence=sequence,
            source_identity=f"mac-{sid}-{sequence}", duration_s=.02)
        await asyncio.wait_for(wait_until(lambda: attachment.status()["uncommitted_audio_bytes"] == size), 2)

    try:
        for sid in pcm:
            attachments[sid] = await service.attach_realtime(session_id=sid, workspace_root=str(tmp_path / sid),
                source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(),
                deliver=deliver, hold=hold, playback=playbacks[sid])
            await publish_both(node._camera_conversations[("omni", attachments[sid].store.scope)], captures)
        a, b = attachments["a"], attachments["b"]
        with tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()) as root:
            server, task, runtime_dir = await _start_server(Path(root), service)
            clients = [DaemonClient(get_transport().readiness_path(runtime_dir)) for _ in range(2)]
            try:
                await feed("a", 1)
                assert (await clients[0].realtime_control("a", str(tmp_path / "a"), "commit"))["ok"]
                await asyncio.wait_for(wait_until(lambda: entered.is_set() or any(
                    chunk.event_type == "error" for chunk in delivered)), 2)
                assert entered.is_set(), [(chunk.event_type, chunk.content, chunk.metadata) for chunk in delivered]
                assert len(semantic) == 2 and len(rendering) == 1 and not finished.is_set()
                assert not playbacks["a"].played
                # Both capture paths and another caller's tool/speech rounds run during rendering.
                for sid in pcm:
                    local = node._camera_conversations[("omni", attachments[sid].store.scope)]
                    before = local.cameras.store.received
                    await publish_both(local, captures)
                    await asyncio.wait_for(wait_until(lambda: local.cameras.store.received >= before + 2), 2)
                    await feed(sid, 2 if sid == "a" else 1)
                assert (await clients[1].realtime_control("b", str(tmp_path / "b"), "commit"))["ok"]
                await asyncio.wait_for(playbacks["b"].entered.wait(), 2)
                assert playbacks["b"].played == [spoken["b"]] and not finished.is_set()
                with pytest.raises(DaemonRpcError):
                    await clients[1].realtime_control("a", str(tmp_path / "b"), "mute")
                assert a.status()["output_epoch"] == 0 and not holds
                action = "mute" if control.startswith("mute") else control
                changed = await clients[0].realtime_control("a", str(tmp_path / "a"), action)
                assert changed["ok"] and changed["realtime"]["output_epoch"] == 1, changed
                assert a.action_epoch == int(action != "mute") and b.action_epoch == 0
                assert b.status()["output_epoch"] == 0 and not b.status()["muted"]
                assert not b.status()["closed"] and not playbacks["b"].stopped
                if action == "mute":
                    assert a.status()["muted"] and not holds and not finished.is_set()
                    if control == "mute_unmute":
                        restored = await clients[0].realtime_control("a", str(tmp_path / "a"), "unmute")
                        assert restored["ok"] and not restored["realtime"]["muted"]
                        assert a.status()["output_epoch"] == 2 and a.action_epoch == 0
                    release.set()
                else:
                    await asyncio.wait_for(finished.wait(), 2)
                    assert holds and all(scope == a.store.scope for scope in holds)
                    assert not a.status()["pending"] and a.status()["uncommitted_audio_bytes"] == 0
                await asyncio.wait_for(wait_until(lambda: a._active is None), 2)
                assert not playbacks["a"].played and a.status()["speech_queue_bytes"] == 0
                assert any(chunk.event_type == "final" and chunk.content == "Caller a final."
                           for chunk in delivered), "Accepted final is delivered before speech starts"
                if action == "close":
                    assert a.replaceable and a.turns.model.handle.conversation_transport.disposed
                    assert all(captures[(a.store.scope, source.source)].closed for source in SOURCES)
                    assert not stores[a.store.scope].status()["bytes"]
                else:
                    assert not a.status()["closed"] and not a.status()["failure"]
                    assert not any(captures[(a.store.scope, source.source)].closed for source in SOURCES)
                assert not any(captures[(b.store.scope, source.source)].closed for source in SOURCES)
                assert len(approvals) == 2 and len(human.requests) == 4
                assert not compatibility._streams and not host._streams
                assert {chunk.metadata["session_id"] for chunk in delivered} == {"a", "b"}
            finally:
                release.set()
                await server.stop()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    finally:
        release.set()
        for playback in playbacks.values():
            playback.release.set()
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await host.aclose()
        await node.aclose()
        await compatibility.aclose()
        memory.close()
    assert not host._handles and not node._handles and not node._deployment._media
    assert all(capture.closed for capture in captures.values())
    assert all(not store.status()["bytes"] for store in stores.values())


@pytest.mark.asyncio
async def test_two_clients_use_mac_audio_and_private_node_images_with_exact_usage_and_cleanup(unused_tcp_port):
    node, host, stores, captures, approvals, requests = await pair(unused_tcp_port)
    a = b = None
    try:
        a, b = await asyncio.gather(*(host.acquire_conversation("omni", scope=RecordScope("p", workspace, "same-sid"),
            authorize_remote=admit, camera_sources=SOURCES) for workspace in ("a", "b")))
        for provider in (a, b):
            local = node._camera_conversations[("omni", provider.scope)]
            await publish_both(local, captures)
        message = wav_message()
        before = json.dumps(message)
        charges = []
        a.handle.charge_request = charges.append
        with capture_inference(scope=a.scope) as usage:
            result = await a.achat(message)
        assert result.content and len(usage.attempts) == 1
        assert usage.attempts[0].scope == a.scope and usage.attempts[0].call_id == result.inference_call_id
        assert charges and len(approvals) == 2 and json.dumps(message) == before
        parts = [p for m in requests[0]["messages"] if isinstance(m["content"], list) for p in m["content"]]
        assert sum(p["type"] == "input_audio" for p in parts) == 1
        assert sum(p["type"] == "image_url" for p in parts) == 2
        assert "data:image" not in str(a.status())
        assert a.status()["media_transport"]["node"]["node_cameras"]["scope"] == asdict(a.scope)
        with pytest.raises(ServiceError):
            await host.acquire_conversation("omni", scope=a.scope, authorize_remote=admit, camera_sources=SOURCES)
        await a.aclose()
        await asyncio.wait_for(wait_until(lambda: a.scope not in node._camera_factory._sessions), 1)
        assert all(captures[(a.scope, s.source)].closed for s in SOURCES)
        assert not any(captures[(b.scope, s.source)].closed for s in SOURCES)
        await b.achat(message)
        await b.aclose()
        await asyncio.wait_for(wait_until(lambda: not node._deployment._media["omni"].scopes), 1)
        await node.model_operation("stop", "omni")
        assert not node._deployment._media and not stores[b.scope].status()["bytes"]
    finally:
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["auth", "nonascii_auth", "consent", "profile", "model", "capacity"])
async def test_failed_admission_never_captures_or_closes_an_incumbent(unused_tcp_port, failure):
    node, host, stores, captures, approvals, _ = await pair(unused_tcp_port, authorized=failure != "consent")
    try:
        if failure in {"auth", "nonascii_auth"}:
            async with ClientSession() as client:
                with pytest.raises(WSServerHandshakeError) as error:
                    await client.ws_connect(f"http://127.0.0.1:{unused_tcp_port}/session",
                        headers={"Authorization": "Bearer invalid-é"} if failure == "nonascii_auth" else {})
                assert error.value.status == 401
        else:
            scope = RecordScope("wrong" if failure == "profile" else "p", "w", "s")
            if failure == "model":
                spec = host._specs["omni"]
                host.publish((replace(spec, model="different"),))
            sources = SOURCES * 9 if failure == "capacity" else SOURCES
            with pytest.raises(ServiceError):
                await host.acquire_conversation("omni", scope=scope, authorize_remote=admit, camera_sources=sources)
        assert not captures and not stores and not host._handles
        assert len(approvals) == int(failure == "consent")
    finally:
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
async def test_cancel_drains_inference_and_keeps_both_cameras_live_for_next_request(unused_tcp_port):
    entered = asyncio.Event()
    cancelled = asyncio.Event()
    calls = 0
    async def respond(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        return httpx.Response(200, json=recorded_response({"answer": "new"}))
    node, host, _, captures, _, _ = await pair(unused_tcp_port, respond=respond)
    try:
        provider = await host.acquire_conversation("omni", scope=RecordScope("p", "w", "s"), authorize_remote=admit, camera_sources=SOURCES)
        await publish_both(node._camera_conversations[("omni", provider.scope)], captures)
        task = asyncio.create_task(provider.achat(wav_message()))
        await asyncio.wait_for(entered.wait(), 1)
        for _ in range(8):
            await publish_both(node._camera_conversations[("omni", provider.scope)], captures)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert cancelled.is_set() and not any(capture.closed for capture in captures.values())
        result = await provider.achat(wav_message())
        assert result.content and calls == 2 and not provider.handle.conversation_transport.closed
    finally:
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["transport", "internal"])
async def test_node_failures_resolve_promptly_and_preserve_failure_category(unused_tcp_port, failure, monkeypatch):
    async def respond(request):
        if failure == "transport":
            raise httpx.ConnectError("model offline", request=request)
        return httpx.Response(200, json=recorded_response({"answer": "received"}))
    node, host, _, captures, _, _ = await pair(unused_tcp_port, respond=respond)
    try:
        provider = await host.acquire_conversation("omni", scope=RecordScope("p", "w", "s"),
            authorize_remote=admit, camera_sources=SOURCES)
        local = node._camera_conversations[("omni", provider.scope)]
        if failure == "internal":
            async def defective_provider(*args, **kwargs):
                raise AttributeError("local provider defect")
            monkeypatch.setattr(local.handle._generation.provider, "achat", defective_provider)
        await publish_both(local, captures)
        with pytest.raises(ServiceError) as error:
            await asyncio.wait_for(provider.achat(wav_message()), 2)
        assert error.value.failure.code == ("model_provider_failed" if failure == "transport" else "internal_defect")
        if failure == "internal":
            assert error.value.failure.category == "internal_defect" and not error.value.failure.recoverable
        assert not any(capture.closed for capture in captures.values())
    finally:
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("late_result", [False, True])
async def test_repeated_binary_request_cancellation_retains_ack_and_exclusive_request(unused_tcp_port, late_result):
    entered, draining, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = []

    async def respond(request):
        calls.append(request)
        if len(calls) == 1:
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                draining.set()
                await release.wait()
                if not late_result:
                    raise
        return httpx.Response(200, json=recorded_response({"answer": "obsolete" if len(calls) == 1 else "current"}))

    node, host, stores, captures, _, _ = await pair(unused_tcp_port, respond=respond)
    running = None
    try:
        a, b = await asyncio.gather(*(host.acquire_conversation("omni", scope=RecordScope("p", sid, sid),
            authorize_remote=admit, camera_sources=SOURCES) for sid in ("a", "b")))
        for provider in (a, b):
            await publish_both(node._camera_conversations[("omni", provider.scope)], captures)
        transport = a.handle.conversation_transport
        running = asyncio.create_task(transport.chat(wav_message(), {}))
        await asyncio.wait_for(entered.wait(), 1)
        running.cancel()
        await asyncio.wait_for(draining.wait(), 1)
        acknowledgement = transport.cancel_ack
        pending = transport.pending
        for _ in range(3):
            running.cancel()
            await asyncio.sleep(0)
        assert not running.done() and transport.lock.locked()
        assert transport.cancel_ack is acknowledgement and acknowledgement is not None and not acknowledgement.done()
        assert transport.pending is pending and pending is not None and not transport.reader.done()
        await transport.refresh_status(timeout_s=.01)
        assert transport.status()["status_error"] == "model_timeout"
        assert transport.cancel_ack is acknowledgement and transport.pending is pending and transport.lock.locked()
        with pytest.raises(ServiceError) as error:
            await transport.chat(wav_message(), {})
        assert error.value.failure.code == "model_busy"
        assert (await b.achat(wav_message())).content and not any(capture.closed for capture in captures.values())
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 2)
        assert acknowledgement.done() and not acknowledgement.cancelled() and acknowledgement.exception() is None
        assert transport.pending is transport.cancel_ack is None and not transport.lock.locked()
        assert not transport.reader.done() and not transport.closed
        await publish_both(node._camera_conversations[("omni", a.scope)], captures)
        assert (await a.achat(wav_message())).content and transport.identity == 2
        await a.aclose()
        assert transport.disposed and all(captures[(a.scope, source.source)].closed for source in SOURCES)
        assert not any(captures[(b.scope, source.source)].closed for source in SOURCES)
        await b.aclose()
        assert not host._handles and not node._handles and not node._deployment._media["omni"].scopes
        assert all(not store.status()["bytes"] for store in stores.values())
    finally:
        release.set()
        if running is not None:
            await asyncio.gather(running, return_exceptions=True)
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("late_result", [False, True])
async def test_close_during_inference_drains_work_without_publishing_a_late_result(unused_tcp_port, late_result):
    entered, drained = asyncio.Event(), asyncio.Event()

    async def respond(request):
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if not late_result:
                raise
            return httpx.Response(200, json=recorded_response({"answer": "obsolete"}))
        finally:
            drained.set()

    node, host, _, captures, _, _ = await pair(unused_tcp_port, respond=respond)
    try:
        provider = await host.acquire_conversation("omni", scope=RecordScope("p", "w", "s"),
            authorize_remote=admit, camera_sources=SOURCES)
        await publish_both(node._camera_conversations[("omni", provider.scope)], captures)
        running = asyncio.create_task(provider.achat(wav_message()))
        await asyncio.wait_for(entered.wait(), 1)
        await asyncio.wait_for(provider.handle.conversation_transport.aclose(), 2)
        with pytest.raises(ServiceError) as error:
            await asyncio.wait_for(running, .5)
        assert error.value.failure.code == "model_connection_lost"
        assert drained.is_set() and provider.handle.conversation_transport.disposed
        await provider.aclose()
        assert all(capture.closed for capture in captures.values())
        assert not host._camera_conversations and not node._camera_conversations
    finally:
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("control", [
    {"kind": "status", "id": 0},
    {"kind": "status", "id": True},
    {"kind": "status", "id": "1"},
    {"kind": "status", "id": 1, "scope": "foreign"},
    {"kind": "cancel", "id": 0},
    {"kind": "cancel", "id": True},
    {"kind": "cancel", "id": "1"},
    {"kind": "cancel", "id": 1, "extra": "undeclared"},
    {"kind": "chat", "id": False, "messages": [], "options": {}},
])
async def test_malformed_controls_dispose_only_the_exact_session(unused_tcp_port, control):
    node, host, _, captures, _, requests = await pair(unused_tcp_port)
    try:
        incumbent = await host.acquire_conversation("omni", scope=RecordScope("p", "a", "a"),
            authorize_remote=admit, camera_sources=SOURCES)
        scope = RecordScope("p", "b", "b")
        async with ClientSession() as client:
            ws = await client.ws_connect(f"http://127.0.0.1:{unused_tcp_port}/session",
                headers={"Authorization": "Bearer test-scoped-media-key"})
            await ws.send_bytes(pack({"kind": "open", "scope": asdict(scope),
                "sources": [asdict(s) for s in SOURCES], "model": incumbent.model}, 4096))
            assert unpack((await ws.receive()).data, 65536)["kind"] == "ready"
            if "extra" in control:
                await publish_both(node._camera_conversations[("omni", scope)], captures)
                await ws.send_bytes(pack({"kind": "chat", "id": 1, "messages": wav_message(), "options": {}}, 4096))
                assert unpack((await ws.receive()).data, 65536)["kind"] == "result"
            await ws.send_bytes(pack(control, 4096))
            assert unpack((await ws.receive()).data, 65536)["code"] == "model_invalid_request"
            assert unpack((await ws.receive()).data, 65536)["kind"] == "disposed"
            await ws.close()
        assert len(requests) == int("extra" in control)
        assert all(captures[(scope, s.source)].closed for s in SOURCES)
        assert not any(captures[(incumbent.scope, s.source)].closed for s in SOURCES)
        assert incumbent.scope in node._deployment._media["omni"].scopes
        await incumbent.aclose()
    finally:
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
async def test_node_duplicate_scope_and_capacity_do_not_release_incumbent(unused_tcp_port):
    node, host, _, captures, approvals, _ = await pair(unused_tcp_port)
    try:
        a = await host.acquire_conversation("omni", scope=RecordScope("p", "a", "s"),
            authorize_remote=admit, camera_sources=SOURCES)
        async with ClientSession() as client:
            ws = await client.ws_connect(f"http://127.0.0.1:{unused_tcp_port}/session",
                headers={"Authorization": "Bearer test-scoped-media-key"})
            await ws.send_bytes(pack({"kind": "open", "scope": asdict(a.scope),
                "sources": [asdict(s) for s in SOURCES], "model": a.model}, 4096))
            assert unpack((await ws.receive()).data, 4096)["code"] == "media_busy"
            assert unpack((await ws.receive()).data, 4096)["kind"] == "disposed"
            await ws.close()
        assert a.scope in node._deployment._media["omni"].scopes and len(approvals) == 1
        b = await host.acquire_conversation("omni", scope=RecordScope("p", "b", "s"),
            authorize_remote=admit, camera_sources=SOURCES)
        async with ClientSession() as client:
            with pytest.raises(WSServerHandshakeError) as error:
                await client.ws_connect(f"http://127.0.0.1:{unused_tcp_port}/session",
                    headers={"Authorization": "Bearer test-scoped-media-key"})
            assert error.value.status == 503
        assert len(captures) == 4 and len(approvals) == 2
        await publish_both(node._camera_conversations[("omni", a.scope)], captures)
        assert (await a.achat(wav_message())).content
        await b.aclose()
    finally:
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
async def test_credential_rotation_during_inference_discards_output_but_allows_disposal(unused_tcp_port):
    entered, release = asyncio.Event(), asyncio.Event()
    async def respond(request):
        entered.set()
        await release.wait()
        return httpx.Response(200, json=recorded_response({"answer": "revoked"}))
    node, host, _, captures, _, _ = await pair(unused_tcp_port, respond=respond)
    try:
        provider = await host.acquire_conversation("omni", scope=RecordScope("p", "w", "s"),
            authorize_remote=admit, camera_sources=SOURCES)
        await publish_both(node._camera_conversations[("omni", provider.scope)], captures)
        running = asyncio.create_task(provider.achat(wav_message()))
        await asyncio.wait_for(entered.wait(), 1)
        node._resolve_secret = lambda _: "rotated-scoped-test-key"
        release.set()
        with pytest.raises(ServiceError) as error:
            await asyncio.wait_for(running, 2)
        assert error.value.failure.code == "permission_denied" and error.value.failure.category == "security"
        await provider.aclose()
        assert provider.handle.conversation_transport.status()["state"] == "disposed"
        assert not node._camera_conversations
    finally:
        release.set()
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
async def test_failed_disposal_receipt_retains_both_owners_and_other_session(unused_tcp_port):
    node, host, _, captures, _, _ = await pair(unused_tcp_port)
    a, b = await asyncio.gather(*(host.acquire_conversation("omni", scope=RecordScope("p", sid, sid),
        authorize_remote=admit, camera_sources=SOURCES) for sid in ("a", "b")))
    endpoint = node._deployment._media["omni"]
    captures[(a.scope, "global")].fail_close = True
    try:
        with pytest.raises(ServiceError) as error:
            await a.aclose()
        assert error.value.failure.code == "media_cleanup_failed"
        assert a.handle.conversation_transport.status()["state"] == "cleanup_failed"
        assert ("omni", a.scope) in host._camera_conversations and a.handle in host._handles
        assert a.scope in endpoint.scopes and ("omni", a.scope) in node._camera_conversations
        assert endpoint.status()["state"] == "cleanup_failed"
        assert not any(captures[(b.scope, source.source)].closed for source in SOURCES)
        with pytest.raises(ServiceError):
            await host.acquire_conversation("omni", scope=a.scope, authorize_remote=admit, camera_sources=SOURCES)
        await b.aclose()
        with pytest.raises(ServiceError):
            await node.model_operation("stop", "omni")
        assert node._deployment._media["omni"] is endpoint
    finally:
        captures[(a.scope, "global")].fail_close = False
        for capture in captures.values():
            await capture.aclose()
        for owner in (host, node):
            with pytest.raises(ServiceError):
                await owner.aclose()
        # Release the test listener only; retained ownership is not declared disposed.
        await endpoint.runner.cleanup()


@pytest.mark.asyncio
async def test_lost_socket_is_not_a_verified_node_disposal_receipt(unused_tcp_port):
    node, host, _, captures, _, _ = await pair(unused_tcp_port)
    try:
        provider = await host.acquire_conversation("omni", scope=RecordScope("p", "w", "s"),
            authorize_remote=admit, camera_sources=SOURCES)
        transport = provider.handle.conversation_transport
        await transport.ws.close()
        await asyncio.wait_for(wait_until(lambda: transport.closed), 1)
        assert transport.status()["state"] == "connection_lost"
        with pytest.raises(ServiceError):
            await provider.aclose()
        assert provider.handle in host._handles and ("omni", provider.scope) in host._camera_conversations
        await asyncio.wait_for(wait_until(lambda: not node._camera_conversations), 1)
        assert all(capture.closed for capture in captures.values())
    finally:
        with pytest.raises(ServiceError):
            await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["admission", "result"])
@pytest.mark.parametrize("field", ["profile_id", "workspace_id", "session_id", "model", "service_id", "node_cameras", "malformed",
                                  "missing_cameras", "missing_source", "wrong_source", "wrong_format", "camera_media"])
async def test_foreign_node_identity_never_publishes_status_or_proposals(phase, field):
    scope = RecordScope("p", "w", "s")
    disposed = asyncio.Event()
    spec = parse_services({"omni": omni_declaration()})[0]
    own = {"scope": asdict(scope), "model": spec.model, "service_id": "omni",
           "node_cameras": {"scope": asdict(scope), "sources": [asdict(source) for source in SOURCES],
                            "media": {"scope": asdict(scope)}}}
    foreign = json.loads(json.dumps(own))
    if field in {"profile_id", "workspace_id", "session_id"}:
        foreign["scope"][field] = "foreign"
    elif field == "node_cameras":
        foreign[field] = {"scope": {**asdict(scope), "workspace_id": "foreign"}}
    elif field == "malformed":
        foreign = []
    elif field == "missing_cameras":
        foreign.pop("node_cameras")
    elif field == "missing_source":
        foreign["node_cameras"]["sources"].pop()
    elif field == "wrong_source":
        foreign["node_cameras"]["sources"][0]["source"] = "foreign"
    elif field == "wrong_format":
        foreign["node_cameras"]["sources"][0]["format"]["width"] += 1
    elif field == "camera_media":
        foreign["node_cameras"]["media"]["scope"]["session_id"] = "foreign"
    else:
        foreign[field] = "foreign"

    async def external_node(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        assert unpack((await ws.receive()).data, 65536)["scope"] == asdict(scope)
        await ws.send_bytes(pack({"kind": "ready", "model": spec.model,
            "capabilities": asdict(spec.conversation), "status": foreign if phase == "admission" else own}, 65536))
        async for frame in ws:
            body = unpack(frame.data, 65536)
            if body == {"kind": "close"}:
                await ws.send_bytes(pack({"kind": "disposed"}, 65536))
                disposed.set()
                break
            await ws.send_bytes(pack({"kind": "result", "id": body["id"], "status": foreign,
                "result": asdict(LLMChatResponse(content="foreign must not reach the engine"))}, 65536))
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/session", external_node)
    async with TestServer(app) as server:
        host = owner_fixture(lambda _: pytest.fail("No direct model call"),
            resolve_secret=lambda _: "test-scoped-media-key", auth=AUTH, allow_remote=True,
            processing_location="remote", media_endpoint={"mode": "connect", "url": str(server.make_url(""))})
        host._profile_id = "p"
        try:
            with pytest.raises(ServiceError) as error:
                provider = await host.acquire_conversation("omni", scope=scope, authorize_remote=admit, camera_sources=SOURCES)
                await provider.achat(wav_message())
            assert error.value.failure.code == "model_identity_mismatch"
            if phase == "result":
                assert provider.handle.conversation_transport.node_status == own
                await provider.aclose()
            assert disposed.is_set() and not host._camera_conversations and not host._handles
        finally:
            await host.aclose()


@pytest.mark.asyncio
async def test_media_redirect_never_transmits_credentials_or_opens_replacement():
    destinations = []
    async def destination(request):
        destinations.append(dict(request.headers))
        return web.Response()
    target = web.Application()
    target.router.add_get("/session", destination)
    async with TestServer(target) as receiver:
        async def redirect(request):
            raise web.HTTPFound(str(receiver.make_url("/session")))
        app = web.Application()
        app.router.add_get("/session", redirect)
        async with TestServer(app) as server:
            host = owner_fixture(lambda _: pytest.fail("No direct model call"),
                resolve_secret=lambda _: "test-scoped-media-key", auth=AUTH, allow_remote=True,
                processing_location="remote", media_endpoint={"mode": "connect", "url": str(server.make_url(""))})
            try:
                with pytest.raises(ServiceError) as error:
                    await host.acquire_conversation("omni", scope=RecordScope("p", "w", "s"), authorize_remote=admit)
                assert error.value.failure.code == "permission_denied"
                assert not destinations and not host._camera_conversations and not host._handles
            finally:
                await host.aclose()


@pytest.mark.asyncio
async def test_text_only_node_cannot_satisfy_host_speech_or_break_another_caller(unused_tcp_port):
    node, host, stores, captures, _, requests = await pair(unused_tcp_port)
    for owner in (node, host):
        spec = owner._specs["omni"]
        owner.publish((replace(spec, conversation=replace(spec.conversation, audio_output=True, audio_voice="test")),))
    await node.model_operation("stop", "omni")
    await node.model_operation("serve", "omni")
    try:
        a, b = await asyncio.gather(*(host.acquire_conversation("omni", scope=RecordScope("p", sid, sid),
            authorize_remote=admit, camera_sources=SOURCES) for sid in ("a", "b")))
        for provider in (a, b):
            await publish_both(node._camera_conversations[("omni", provider.scope)], captures)
        accepted = []
        with bind_conversation(a, current=lambda: True, audio_sink=accepted.append):
            with pytest.raises(ServiceError) as error:
                await a.achat(wav_message())
            assert error.value.failure.code == "model_capability_unavailable"
            assert (await b.achat(wav_message())).content
        assert not accepted and requests[0]["modalities"] == ["text", "audio"]
        assert requests[1]["modalities"] == ["text"]
        assert a.handle._generation.admitted == 0 and not a.handle._tasks
        await a.aclose()
        assert all(captures[(a.scope, source.source)].closed for source in SOURCES)
        assert not any(captures[(b.scope, source.source)].closed for source in SOURCES)
        assert not stores[a.scope].status()["bytes"]
        await b.aclose()
        await asyncio.wait_for(wait_until(lambda: not node._deployment._media["omni"].scopes), 1)
    finally:
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["final", "tool", "muted"])
async def test_same_model_node_speech_is_rendered_once_and_preserves_private_camera_semantics(unused_tcp_port, mode):
    semantic, rendering = [], []
    pcm = b"\x01\x00" * 240
    async def respond(request):
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer test-scoped-media-key"
        if request.url.path.endswith("/audio/speech"):
            rendering.append(body)
            return httpx.Response(200, content=pcm, headers={"content-type": "audio/pcm;rate=24000"})
        semantic.append(body)
        value = recorded_response({"answer": "received"})
        if mode == "tool" and len(semantic) == 1:
            value["choices"][0]["message"]["tool_calls"] = [{"id": "proposal", "type": "function",
                "function": {"name": "existing_tool", "arguments": '{"target":"declared"}'}}]
        return httpx.Response(200, json=value)
    node, host, stores, captures, _, _ = await pair(unused_tcp_port, respond=respond, speech_mode=True)
    try:
        a, b = await asyncio.gather(*(host.acquire_conversation("omni", scope=RecordScope("p", sid, sid),
            authorize_remote=admit, camera_sources=SOURCES) for sid in ("a", "b")))
        for provider in (a, b):
            await publish_both(node._camera_conversations[("omni", provider.scope)], captures)
        audio = []
        with bind_conversation(a, current=lambda: True, audio_sink=None if mode == "muted" else audio.append,
                               output_epoch=7), capture_inference(scope=a.scope) as usage:
            result = await a.achat(wav_message())
        assert len(usage.attempts) == 1  # Host transmission; node owns both local stages.
        assert len(rendering) == int(mode == "final") and len(audio) == int(mode == "final")
        assert result.tool_calls[0].arguments == {"target": "declared"} if mode == "tool" else not result.tool_calls
        if mode == "final":
            assert rendering[0] == {"model": a.model, "input": result.content, "voice": "test", "response_format": "pcm"}
            assert audio[0].epoch == 7 and audio[0].payload == pcm and audio[0].sample_rate == 24000
        if mode == "tool":
            # Only the host engine may execute this proposal; the node merely returns it.
            assert not audio and not rendering
        assert "modalities" not in semantic[0] and "audio" not in semantic[0]
        parts = [part for message in semantic[0]["messages"] for part in
                 (message["content"] if isinstance(message.get("content"), list) else [])]
        assert sum(part["type"] == "image_url" for part in parts) == 2
        assert sum(part["type"] == "input_audio" for part in parts) == 1
        assert (await b.achat(wav_message())).audio is None and len(rendering) == int(mode == "final")
        await a.aclose()
        assert not stores[a.scope].status()["bytes"]
        assert all(captures[(a.scope, source.source)].closed for source in SOURCES)
        assert not any(captures[(b.scope, source.source)].closed for source in SOURCES)
        await b.aclose()
        assert not host._handles and not node._handles
    finally:
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["cancel", "close"])
async def test_remote_same_model_speech_termination_drains_node_not_other_session(unused_tcp_port, termination):
    entered, drained = asyncio.Event(), asyncio.Event()
    async def respond(request):
        if request.url.path.endswith("/audio/speech"):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                drained.set()
        return httpx.Response(200, json=recorded_response({"answer": "received"}))
    node, host, _, captures, _, _ = await pair(unused_tcp_port, respond=respond, speech_mode=True)
    try:
        a, b = await asyncio.gather(*(host.acquire_conversation("omni", scope=RecordScope("p", sid, sid),
            authorize_remote=admit, camera_sources=SOURCES) for sid in ("a", "b")))
        for provider in (a, b):
            await publish_both(node._camera_conversations[("omni", provider.scope)], captures)
        audio = []
        with bind_conversation(a, current=lambda: True, audio_sink=audio.append):
            running = asyncio.create_task(a.achat(wav_message()))
        await asyncio.wait_for(entered.wait(), 1)
        if termination == "cancel":
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(running, 2)
        else:
            await asyncio.wait_for(a.handle.conversation_transport.aclose(), 2)
            with pytest.raises(ServiceError):
                await asyncio.wait_for(running, 1)
        assert drained.is_set() and not audio
        assert (await b.achat(wav_message())).content
        assert not any(captures[(b.scope, source.source)].closed for source in SOURCES)
        await a.aclose()
        await b.aclose()
        assert not host._handles and not node._handles
    finally:
        await host.aclose()
        await node.aclose()


@pytest.mark.asyncio
async def test_complete_tools_and_native_pcm_return_to_host_without_node_actuation(unused_tcp_port):
    def response():
        value = recorded_response({"answer": "audio"})
        message = value["choices"][0]["message"]
        message["tool_calls"] = [{"id": "proposal", "type": "function", "function": {
            "name": "existing_tool", "arguments": '{"target":"declared"}'}}]
        message["audio"] = {"data": base64.b64encode(b"\x01\x00" * 240).decode(), "transcript": "audio"}
        return value
    async def respond(request):
        return httpx.Response(200, json=response())
    node, host, _, captures, _, requests = await pair(unused_tcp_port, respond=respond)
    for owner in (node, host):
        spec = owner._specs["omni"]
        owner.publish((replace(spec, conversation=replace(spec.conversation, audio_output=True, audio_voice="test")),))
    # Bind unchanged endpoint with the newly admitted capability generation.
    await node.model_operation("stop", "omni")
    await node.model_operation("serve", "omni")
    try:
        provider = await host.acquire_conversation("omni", scope=RecordScope("p", "w", "s"), authorize_remote=admit, camera_sources=SOURCES)
        await publish_both(node._camera_conversations[("omni", provider.scope)], captures)
        audio = []
        with bind_conversation(provider, current=lambda: True, audio_sink=audio.append, output_epoch=7):
            result = await provider.achat(wav_message(), tools=[{"type": "function", "function": {
                "name": "existing_tool", "parameters": {"type": "object", "properties": {"target": {"type": "string"}}}}}])
        assert result.tool_calls[0].arguments == {"target": "declared"}
        assert result.tool_calls[0].raw_arguments == '{"target":"declared"}'
        assert audio[0].epoch == 7 and audio[0].payload == b"\x01\x00" * 240
        assert requests[0]["tools"][0]["function"]["name"] == "existing_tool"
        assert requests[0]["modalities"] == ["text", "audio"]
        assert requests[0]["audio"] == {"format": "pcm16", "voice": "test"}
        parts = [part for message in requests[0]["messages"] for part in
                 (message["content"] if isinstance(message.get("content"), list) else [])]
        assert sum(part["type"] == "image_url" for part in parts) == len(SOURCES) == 2
        assert sum(part["type"] == "input_audio" for part in parts) == 1
    finally:
        await host.aclose()
        await node.aclose()
