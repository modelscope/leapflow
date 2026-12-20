# Copyright (c) Alibaba, Inc. and its affiliates.
"""Audio-first conversation through real model owners and existing session engines."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import wave
from dataclasses import replace

import httpx
import pytest

from test_daemon_realtime import FORMAT, service_fixture
from test_agent_execution import _OwnedCaptureLLM
from leapflow.llm.base import LLMChatResponse, ToolCallInfo
from test_model_services import declaration, recorded_response
from test_realtime_session import NoiseGate, Playback
from test_hardware_audio import dsp_backend as dsp_backend
from leapflow.domain.events import RecordScope
from leapflow.domain.media_stream import MediaFormat
from leapflow.llm.provider_registry import LLMProviderRegistry
from leapflow.llm.services.config import parse_services
from leapflow.llm.services.conversation import bind_conversation, bound_conversation
from leapflow.llm.services.protocol import ServiceError
from leapflow.llm.services.runtime import ModelServiceRuntime
from leapflow.llm.services.telemetry import capture_inference


def omni_declaration(**changes):
    return {**declaration(task="conversation", output="conversation", processing_location="local",
        conversation={"audio_input": True, "image_input": True, "tool_output": True, "thinking": False},
        limits={"max_inflight": 2, "deadline_s": 3}), **changes}


def owner_fixture(respond, *, resolve_secret=None, **changes):
    registry = LLMProviderRegistry()
    registry.discover_builtin()
    return ModelServiceRuntime(registry, parse_services({"omni": omni_declaration(**changes)}),
        resolve_secret=resolve_secret,
        client_factory=lambda spec: httpx.AsyncClient(transport=httpx.MockTransport(respond)))


async def wait_until(predicate):
    while not predicate():
        await asyncio.sleep(.001)


@pytest.mark.parametrize("changes", [
    {"conversation": {"audio_input": "true"}}, {"conversation": {"thinking": 1}},
    {"conversation": {"context_length": 0}}, {"conversation": {"native_duplex": True}},
    {"output": "json_text"}, {"task": "asr"}, {"stream": {}},
    {"conversation": {"audio_output_mode": "speech"}},
    {"conversation": {"audio_output_mode": []}},
    {"conversation": {"audio_output_mode": "ws"}},
])
def test_conversation_requires_typed_capabilities_and_complete_chat_mode(changes):
    value = {**omni_declaration(), **changes}
    with pytest.raises(ValueError):
        parse_services({"omni": value})


@pytest.mark.parametrize("language", [None, 1, [], "ZH", "eng", "z\nh", "中文", " zh", ""])
@pytest.mark.parametrize("mode", ["chat", "speech"])
def test_speech_language_requires_explicit_supported_rendering_mode(language, mode):
    value = omni_declaration(conversation={"audio_output": True, "audio_voice": "female",
                                          "audio_output_mode": mode, "audio_language": language})
    if language == "":
        assert parse_services({"omni": value})
    else:
        with pytest.raises(ValueError):
            parse_services({"omni": value})


@pytest.mark.asyncio
async def test_conversation_binding_is_exact_scoped_and_revocable():
    requests = []
    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=recorded_response({"answer": "ok"}))
    owner = owner_fixture(respond)
    scope = RecordScope("profile", "workspace", "caller")
    provider = await owner.acquire_conversation("omni", scope=scope)
    current = [True]
    try:
        with bind_conversation(provider, current=lambda: current[0]):
            assert bound_conversation(scope) is provider
            assert bound_conversation(replace(scope, session_id="other")) is None
            with capture_inference(scope=scope) as capture:
                result = await provider.achat([{"role": "user", "content": "hello"}])
            assert result.content and len(capture.attempts) == 1
            assert result.inference_call_id == capture.attempts[0].call_id
            assert capture.attempts[0].source == "primary" and capture.attempts[0].scope == scope
            current[0] = False
            with pytest.raises(ServiceError):
                bound_conversation(scope)
            current[0] = True
            owner.publish(())
            with pytest.raises(ServiceError):
                bound_conversation(scope)
        assert bound_conversation(scope) is None
        assert len(requests) == 1 and requests[0].get("stream", False) is False
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_remote_conversation_cannot_use_source_consent_as_destination_consent():
    owner = owner_fixture(lambda request: pytest.fail("No endpoint call before consent"),
                          base_url="http://192.0.2.10:8080/v1", allow_remote=True)
    try:
        with pytest.raises(ServiceError) as error:
            await owner.acquire_conversation("omni", scope=RecordScope("p", "w", "s"))
        assert error.value.failure.code == "permission_denied" and not owner._handles
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["thinking", "input_bytes", "image_capacity", "partial_tool", "truncated_tool"])
async def test_conversation_bounds_and_partial_proposals(mode):
    calls = []
    def respond(request):
        calls.append(request)
        body = recorded_response({})
        body["choices"][0]["message"]["tool_calls"] = [{"id": "call", "type": "function",
            "function": {"name": "tool_describe", "arguments": '{"tool_name":' if mode == "partial_tool" else
                         '{"tool_name":"file_read"}'}}]
        body["choices"][0]["finish_reason"] = "length" if mode == "truncated_tool" else "tool_calls"
        return httpx.Response(200, json=body)
    owner = owner_fixture(respond)
    provider = await owner.acquire_conversation("omni", scope=RecordScope("p", "w", "s"))
    try:
        messages, options = [{"role": "user", "content": "hello"}], {}
        if mode == "thinking":
            options["enable_thinking"] = True
        elif mode == "input_bytes":
            messages[0]["content"] = "x" * (provider.handle.spec.limits.max_request_bytes + 1)
        elif mode == "image_capacity":
            messages[0]["content"] = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}] * 17
        with pytest.raises(ServiceError):
            await provider.achat(messages, **options)
        assert len(calls) == (1 if mode in {"partial_tool", "truncated_tool"} else 0)
        assert provider.handle._generation.admitted == 0 and not provider.handle._tasks
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("audio_mode", ["text", "chat", "speech"])
async def test_audio_and_two_cameras_use_primary_with_bounded_specialist(tmp_path, monkeypatch, remote, audio_mode):
    native_audio = audio_mode != "text"
    exact_speech = audio_mode == "speech"
    service, compatibility_owner, _, human, memory = await service_fixture(tmp_path, monkeypatch)
    requests, rendered, delivered = [], [], []
    entered, release = asyncio.Event(), asyncio.Event()
    transcript = "Describe the two admitted camera references."
    answer = "Both admitted views and the spoken instruction were received."
    primary = _OwnedCaptureLLM([
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(
            id="describe", name="tool_describe", arguments={"tool_name": "file_read"})]), answer])
    service.context.engine._llm = primary
    speech = b"\x01\x00" * 240
    playback = Playback() if native_audio else None
    async def respond(request):
        assert request.url.host == ("192.0.2.10" if remote else "localhost")
        if remote:
            assert request.headers["authorization"] == "Bearer fixture-credential"
        body = json.loads(request.content)
        if request.url.path.endswith("/audio/speech"):
            rendered.append(body)
            return httpx.Response(200, content=speech, headers={"content-type": "audio/pcm;rate=24000"})
        requests.append(body)
        result = recorded_response({})
        entered.set()
        await release.wait()
        assert not body.get("tools")
        assert body.get("modalities", ["text"]) == ["text"]
        result["choices"][0]["message"]["content"] = json.dumps({"utterance_kind": "speech",
            "speech_present": True, "addressed_to_assistant": True, "text": transcript})
        return httpx.Response(200, json=result)
    remote_options = {"base_url": "http://192.0.2.10:8080/v1", "allow_remote": True,
        "processing_location": "remote", "auth": {"mode": "secret", "ref": "secret://profile/models/omni"},
        "resolve_secret": lambda ref: "fixture-credential"} if remote else {}
    owner = owner_fixture(respond, conversation={"audio_input": True, "image_input": True,
        "tool_output": True, "audio_output": native_audio, "audio_voice": "alloy" if native_audio else "",
        "audio_output_mode": "speech" if audio_mode == "speech" else "chat"},
        **remote_options)
    service.context.model_services = owner
    settings = replace(service.context.settings, native_tool_calling_enabled=True, realtime_stream=json.dumps({
        "conversation_service": "omni", "muted": not native_audio, "audio_processing": "off"}))
    service.context.settings = service.context.engine._settings = settings
    async def deliver(chunk):
        delivered.append(chunk)
    async def hold(scope):
        return True
    attachment = None
    try:
        attachment = await service.attach_realtime(session_id="a", workspace_root=str(tmp_path / "a"),
            source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold,
            playback=playback)
        assert attachment.tts is None
        assert attachment.asr is None and not owner._streams and not compatibility_owner._streams
        for name, color in (("global", b"\xff\x00\x00"), ("wrist", b"\x00\xff\x00")):
            stream = await attachment.store.open_stream(name, "rgb",
                MediaFormat("video", "raw:rgb8:stride=6:bigendian=0", 2, 2))
            await attachment.store.publish(stream, color * 4, sequence=1, source_identity=name)
        pcm = b"\x01\x00" * 320
        await attachment.store.publish(attachment.audio.stream_id, pcm,
                                      sequence=1, source_identity="mac-samples", duration_s=.02)
        await asyncio.wait_for(wait_until(lambda: attachment.status()["uncommitted_audio_bytes"] == len(pcm)), 2)
        result = await service.realtime_control("a", str(tmp_path / "a"), "commit")
        assert result["ok"]
        await asyncio.wait_for(entered.wait(), 2)
        # Capture is independent of the semantic lock and a slow native request.
        await attachment.store.publish(attachment.audio.stream_id, pcm,
                                      sequence=2, source_identity="mac-samples-2", duration_s=.02)
        await asyncio.wait_for(wait_until(lambda: attachment.status()["uncommitted_audio_bytes"] == len(pcm)), 2)
        release.set()
        await asyncio.wait_for(wait_until(lambda: any(chunk.event_type == "final" for chunk in delivered)), 3)
        if exact_speech:
            await asyncio.wait_for(playback.entered.wait(), 2)
        elif audio_mode == "chat":
            await asyncio.wait_for(wait_until(lambda: any("Speech output failed" in chunk.content
                for chunk in delivered)), 2)
            assert not playback.played
            assert [chunk.content for chunk in delivered if chunk.event_type == "final"] == [answer]
            failure = next(chunk.metadata["failure"] for chunk in delivered
                           if "Speech output failed" in chunk.content)
            assert failure["code"] == "model_capability_unavailable"
        assert len(requests) == 1 and len(rendered) == int(exact_speech)
        assert len(primary.calls) == 2
        if exact_speech:
            assert rendered[0]["input"] == "Both admitted views and the spoken instruction were received."
            assert rendered[0]["model"] == owner._specs["omni"].model and rendered[0]["voice"] == "alloy"
            assert all(request.get("modalities", ["text"]) == ["text"] and "audio" not in request
                       for request in requests)
        latency = attachment.status()["latency"]
        assert latency["first_text_ms"] is not None
        assert latency["input_boundary"] == "host_commit" and latency["consent_wait_excluded"]
        assert any((chunk.metadata or {}).get("realtime", {}).get("latency", {}).get("first_text_ms") is not None
                   for chunk in delivered if chunk.event_type in {"chunk", "final"})
        if exact_speech:
            await asyncio.wait_for(playback.entered.wait(), 2)
            assert playback.played == [speech]
            assert attachment.status()["latency"]["first_audio_ms"] is not None
            assert attachment.status()["speech_queue_bytes"] == len(speech)
            assert attachment.status()["speech_output"] == "native_conversation"
            assert attachment.status()["state"] == "speaking"
            assert not compatibility_owner._streams and not owner._streams
            assert base64.b64encode(speech).decode() not in str(delivered)
            assert base64.b64encode(speech).decode() not in str(service._session_registry.get("a").engine._wm.as_chat_messages())
            await attachment.set_muted(True)
            assert attachment.status()["speech_queue_bytes"] == 0
        parts = [part for message in requests[0]["messages"] for part in
                 (message["content"] if isinstance(message.get("content"), list) else [])]
        assert sum(part["type"] == "image_url" for part in parts) == 0
        audio = next(part["input_audio"] for part in parts if part["type"] == "input_audio")
        assert audio["format"] == "wav"
        with wave.open(io.BytesIO(base64.b64decode(audio["data"])), "rb") as reader:
            assert reader.getframerate() == 16000 and reader.readframes(reader.getnframes()) == pcm
        assert any(message["role"] == "tool" and "file_read" in str(message["content"])
                   for message in primary.calls[1])
        assert transcript in str(primary.calls[0])
        assert "global" in str(primary.calls[0]) and "wrist" in str(primary.calls[0])
        assert "input_audio" not in str(primary.calls) and "image_url" not in str(primary.calls)
        engine = service._session_registry.get("a").engine
        assert engine._llm is service.context.engine._llm
        assert all("input_audio" not in str(message) for message in engine._wm.as_chat_messages())
        assert attachment.status()["semantic_model"]["service_id"] == "omni"
        assert attachment.status()["semantic_model"]["processing_location"] == ("remote" if remote else "local")
        destination_requests = [request for request in human.requests
                                if request.action.metadata.get("platform") == "model_services"]
        assert len(destination_requests) == int(remote), "Session destination consent must be reused across model/tool rounds"
        if remote:
            assert destination_requests[0].action.session_id == "a"
            assert destination_requests[0].action.metadata["approval_binding"]["evidence_scope"] == "evidence"
            assert "fixture-credential" not in str(destination_requests)
        await attachment.aclose()
        assert not owner._handles and not owner._generations and attachment.replaceable
    finally:
        release.set()
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await owner.aclose()
        await compatibility_owner.aclose()
        memory.close()


@pytest.mark.asyncio
async def test_native_speech_streams_bounded_semantic_prefix_and_reports_truncation(tmp_path, monkeypatch):
    service, compatibility_owner, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    rendered, delivered, requests = [], [], []
    answer = "第一句很短。第二句也很短。第三句稍微长一些需要完整地继续讲下去。"
    primary = _OwnedCaptureLLM([answer])
    service.context.engine._llm = primary
    playback = Playback()
    playback.release.set()

    async def respond(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/audio/speech"):
            text = body["input"]
            assert body["model"] == "fixture-model" and body["voice"] == "alloy"
            rendered.append(text)
            samples = round(.15 * len(text) * 24000)
            return httpx.Response(200, content=b"\x01\x00" * samples,
                                  headers={"content-type": "audio/pcm;rate=24000"})
        requests.append(body)
        assert "input_audio" in str(body)
        result = recorded_response({})
        result["choices"][0]["message"]["content"] = json.dumps({
            "utterance_kind": "speech", "speech_present": True,
            "addressed_to_assistant": True, "text": "请回答。"})
        return httpx.Response(200, json=result)

    owner = owner_fixture(respond, model="fixture-model", conversation={
        "audio_input": True, "image_input": True, "tool_output": True,
        "audio_output": True, "audio_voice": "alloy", "audio_output_mode": "speech"})
    service.context.model_services = owner
    settings = replace(service.context.settings, realtime_stream=json.dumps({
        "conversation_service": "omni", "muted": False, "audio_processing": "off",
        "speech_budget_s": 2.4, "speech_max_chars": 100}))
    service.context.settings = service.context.engine._settings = settings

    async def deliver(chunk):
        delivered.append(chunk)

    async def hold(scope):
        return True

    attachment = None
    try:
        attachment = await service.attach_realtime(session_id="a",
            workspace_root=str(tmp_path / "a"), source="microphone", channel="pcm",
            format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold, playback=playback)
        assert attachment.tts is None
        pcm = b"\x01\x00" * 320
        await attachment.store.publish(attachment.audio.stream_id, pcm,
                                       sequence=1, source_identity="mac-samples", duration_s=.02)
        await asyncio.wait_for(wait_until(
            lambda: attachment.status()["uncommitted_audio_bytes"] == len(pcm)), 2)
        assert (await service.realtime_control("a", str(tmp_path / "a"), "commit"))["ok"]
        await asyncio.wait_for(wait_until(lambda: any(
            (chunk.metadata or {}).get("realtime_speech_truncated") for chunk in delivered)), 3)
        await asyncio.wait_for(wait_until(lambda: len(playback.played) == 2), 2)
        assert [chunk.content for chunk in delivered if chunk.event_type == "final"] == [answer]
        assert rendered == ["第一句很短。", "第二句也很短。"]
        assert len(playback.played) == 2
        assert sum(len(payload) for payload in playback.played) / 48000 == pytest.approx(1.95)
        assert all("Speech output failed" not in chunk.content for chunk in delivered)
        assert not compatibility_owner._streams and not owner._streams
        await attachment.aclose()
    finally:
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await owner.aclose()
        await compatibility_owner.aclose()
        memory.close()


@pytest.mark.asyncio
async def test_host_vad_composes_with_model_owner_and_two_admitted_images(tmp_path, monkeypatch, dsp_backend):
    service, compatibility, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    requests, delivered = [], []
    primary = _OwnedCaptureLLM([
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(
            id="describe", name="tool_describe", arguments={"tool_name": "file_read"})]), "Views received."])
    service.context.engine._llm = primary
    def respond(request):
        requests.append(json.loads(request.content))
        body = recorded_response({})
        body["choices"][0]["message"]["content"] = json.dumps({"utterance_kind": "speech",
            "speech_present": True, "addressed_to_assistant": True, "text": "Describe the admitted views."})
        return httpx.Response(200, json=body)
    owner = owner_fixture(respond)
    service.context.model_services = owner
    service.context.settings = service.context.engine._settings = replace(
        service.context.settings, native_tool_calling_enabled=True, realtime_stream=json.dumps({
        "conversation_service": "omni", "muted": True, "audio_processing": "webrtc",
        "vad_start_s": .01, "vad_silence_s": .01, "vad_preroll_s": .01}))
    async def deliver(chunk):
        delivered.append(chunk)
    async def hold(scope):
        return True
    attachment = None
    try:
        attachment = await service.attach_realtime(session_id="vad", workspace_root=str(tmp_path / "vad"),
            source="microphone", channel="pcm", format=FORMAT,
            noise_gate=NoiseGate(), deliver=deliver, hold=hold)
        assert attachment.status()["turn_boundary"] == "host_vad"
        assert len(dsp_backend) == 1 and attachment.asr is None and attachment.tts is None
        for name in ("global", "wrist"):
            stream = await attachment.store.open_stream(name, "rgb",
                MediaFormat("video", "raw:rgb8:stride=6:bigendian=0", 2, 2))
            await attachment.store.publish(stream, bytes(12), sequence=1, source_identity=name)
        await attachment.store.publish(attachment.audio.stream_id, b"\x01\x00" * 160 + bytes(320),
            sequence=1, source_identity="mac-vad", duration_s=.02)
        await asyncio.wait_for(wait_until(lambda: any(chunk.event_type == "final" for chunk in delivered)), 3)
        assert len(requests) == 1 and len(primary.calls) == 2 and attachment.committed_turns == 1
        latency = attachment.status()["latency"]
        assert latency["input_boundary"] == "host_processed_voiced_frame"
        assert latency["first_text_ms"] is not None and latency["source_sample_latency_ms"] is None
        parts = [part for message in requests[0]["messages"] for part in
                 (message["content"] if isinstance(message.get("content"), list) else [])]
        assert sum(part["type"] == "image_url" for part in parts) == 0
        audio = next(part["input_audio"] for part in parts if part["type"] == "input_audio")
        with wave.open(io.BytesIO(base64.b64decode(audio["data"])), "rb") as reader:
            pcm = reader.readframes(reader.getnframes())
        assert len(pcm) == 640 and pcm[:2] == b"\x02\x00"
        assert any(message["role"] == "tool" for message in primary.calls[1])
        assert "input_audio" not in str(primary.calls) and "image_url" not in str(primary.calls)
        assert not compatibility._streams and not owner._streams
    finally:
        if attachment is not None:
            await attachment.aclose()
            assert attachment.processor.status()["closed"] and attachment.replaceable
        await owner.aclose()
        await compatibility.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", ["unknown", "unauthenticated", "denied", "no_gate"])
async def test_remote_destination_refuses_before_capture_or_inference(tmp_path, monkeypatch, refusal):
    from leapflow.security.approval import ApprovalDecision
    from leapflow.security.orchestrator import ApprovalOrchestrator
    from leapflow.tools.execution_context import current_tool_context

    service, compatibility, _, human, memory = await service_fixture(tmp_path, monkeypatch)
    options = {"base_url": "http://192.0.2.10:8080/v1", "allow_remote": True,
        "processing_location": "unknown" if refusal == "unknown" else "remote",
        "auth": {"mode": "none"} if refusal == "unauthenticated" else
                {"mode": "secret", "ref": "secret://profile/models/omni"}}
    owner = owner_fixture(lambda request: pytest.fail("No inference after destination refusal"),
                          resolve_secret=lambda ref: "fixture-credential", **options)
    service.context.model_services = owner
    service.context.settings = replace(service.context.settings,
        realtime_stream=json.dumps({"conversation_service": "omni", "muted": True}))

    class DestinationHuman:
        async def request_approval(self, request):
            human.requests.append(request)
            if request.action.metadata.get("platform") == "model_services":
                if refusal == "no_gate":
                    raise RuntimeError("No destination human route")
                return ApprovalDecision.DENY
            return ApprovalDecision.ALLOW_SESSION

    if refusal in {"denied", "no_gate"}:
        service.context._approval_orchestrator = ApprovalOrchestrator(DestinationHuman())

    async def capture():
        pytest.fail("No microphone acquisition before destination admission")
    async def deliver(chunk):
        pass
    async def hold(scope):
        return True
    try:
        with pytest.raises(ServiceError) as error:
            await service.attach_realtime(session_id="a", workspace_root=str(tmp_path / "a"),
                source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(),
                deliver=deliver, hold=hold, source_factory=capture)
        assert error.value.failure.code == ("media_capability_unavailable" if refusal in
                                             {"unknown", "unauthenticated"} else "permission_denied")
        assert not owner._handles and not owner._generations
        assert service._session_registry.get("a").realtime is None
        assert current_tool_context() is None
    finally:
        await service._session_registry.drain_background()
        await owner.aclose()
        await compatibility.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("uncertain", ["hold", "refusal"])
async def test_destination_refusal_retains_unverified_attachment(tmp_path, monkeypatch, uncertain):
    from leapflow.security.approval import ApprovalDecision
    from leapflow.security.orchestrator import ApprovalOrchestrator

    service, compatibility, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    owner = owner_fixture(lambda request: pytest.fail("Refused destination must not infer"),
        base_url="http://192.0.2.10:8080/v1", allow_remote=True, processing_location="remote",
        auth={"mode": "secret", "ref": "secret://profile/models/omni"}, resolve_secret=lambda ref: "fixture-credential")
    service.context.model_services = owner
    service.context.settings = replace(service.context.settings,
        realtime_stream=json.dumps({"conversation_service": "omni", "muted": True}))

    class DestinationHuman:
        async def request_approval(self, request):
            return (ApprovalDecision.DENY if request.action.metadata.get("platform") == "model_services"
                    else ApprovalDecision.ALLOW_SESSION)

    service.context._approval_orchestrator = ApprovalOrchestrator(DestinationHuman())
    if uncertain == "refusal":
        async def acquire(*args, **kwargs):
            raise ServiceError("Destination effects are unverified", code="permission_denied",
                               category="security", side_effect_state="unknown")
        monkeypatch.setattr(owner, "acquire_conversation", acquire)
    async def capture():
        pytest.fail("Refused destination must not acquire a microphone")
    async def deliver(chunk):
        pass
    async def hold(scope):
        return uncertain != "hold"
    kwargs = dict(session_id="a", workspace_root=str(tmp_path / "a"), source="microphone",
        channel="pcm", format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold, source_factory=capture)
    try:
        with pytest.raises(ServiceError) as error:
            await service.attach_realtime(**kwargs)
        assert error.value.failure.code == ("media_cleanup_failed" if uncertain == "hold" else "permission_denied")
        assert error.value.failure.side_effect_state == "unknown"
        attachment = service._session_registry.get("a").realtime
        assert attachment is not None and attachment.status()["disposed"] and not attachment.replaceable
        assert not owner._handles and not owner._generations
        with pytest.raises(ServiceError) as busy:
            await service.attach_realtime(**kwargs)
        assert busy.value.failure.code == "media_busy"
        assert service._session_registry.get("a").realtime is attachment
    finally:
        await service._session_registry.drain_background()
        await owner.aclose()
        await compatibility.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("data,partial", [("not-base64!", False), ("eA==", False), ("", False), ("eHg=", True)])
async def test_native_audio_and_partial_tools_refuse_before_speech_acceptance(data, partial):
    def respond(request):
        body = recorded_response({})
        message = body["choices"][0]["message"]
        message["audio"] = {"id": "audio", "expires_at": 0, "data": data, "transcript": "reply"}
        if partial:
            message["tool_calls"] = [{"id": "call", "type": "function", "function": {
                "name": "tool_describe", "arguments": '{"tool_name":'}}]
        return httpx.Response(200, json=body)
    owner = owner_fixture(respond, conversation={"audio_input": True, "tool_output": True,
        "audio_output": True, "audio_voice": "alloy"})
    provider = await owner.acquire_conversation("omni", scope=RecordScope("p", "w", "a"))
    accepted = []
    try:
        with bind_conversation(provider, current=lambda: True, audio_sink=accepted.append):
            with pytest.raises(ServiceError):
                await provider.achat([{"role": "user", "content": "hello"}])
        assert not accepted and provider.handle._generation.admitted == 0
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["text_final", "empty_final", "complete_tool", "muted"])
async def test_requested_native_speech_cannot_silently_become_a_text_only_final(mode):
    requests, accepted = [], []
    def respond(request):
        requests.append(json.loads(request.content))
        body = recorded_response({"answer": "text-only endpoint"})
        message = body["choices"][0]["message"]
        if mode in {"empty_final", "complete_tool"}:
            message["content"] = ""
        if mode == "complete_tool":
            message["tool_calls"] = [{"id": "describe", "type": "function", "function": {
                "name": "tool_describe", "arguments": '{"tool_name":"file_read"}'}}]
            body["choices"][0]["finish_reason"] = "tool_calls"
        return httpx.Response(200, json=body)
    owner = owner_fixture(respond, conversation={"audio_output": True, "audio_voice": "alloy",
                                                "tool_output": True})
    a, b = await asyncio.gather(*(owner.acquire_conversation("omni", scope=RecordScope("p", sid, sid))
                                  for sid in ("a", "b")))
    try:
        with bind_conversation(a, current=lambda: True,
                               audio_sink=accepted.append if mode != "muted" else None):
            if mode in {"text_final", "empty_final"}:
                with pytest.raises(ServiceError) as error:
                    await a.achat([{"role": "user", "content": "reply aloud"}])
                assert error.value.failure.code == "model_capability_unavailable"
                assert "speech" in str(error.value).lower()
            else:
                result = await a.achat([{"role": "user", "content": "reply"}])
                assert bool(result.tool_calls) == (mode == "complete_tool")
            # A voice caller's refusal cannot prevent another caller's ordinary text.
            await b.achat([{"role": "user", "content": "typed input"}])
        assert requests[0]["modalities"] == (["text"] if mode == "muted" else ["text", "audio"])
        assert requests[1]["modalities"] == ["text"] and not accepted
        assert a.handle._generation.admitted == 0 and not a.handle._tasks
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("options,code", [
    ({"modalities": ["text", "audio"]}, "model_capability_unavailable"),
    ({"modalities": "audio"}, "model_invalid_request"),
    ({"modalities": ["text", "video"]}, "model_invalid_request"),
    ({"modalities": ["text", "text"]}, "model_invalid_request"),
    ({"modalities": []}, "model_invalid_request"),
])
async def test_conversation_output_modalities_are_admitted_before_http(options, code):
    owner = owner_fixture(lambda request: pytest.fail("Undeclared output must refuse before HTTP"))
    provider = await owner.acquire_conversation("omni", scope=RecordScope("p", "w", "s"))
    try:
        with pytest.raises(ServiceError) as error:
            await provider.handle.chat([{"role": "user", "content": "hello"}], **options)
        assert error.value.failure.code == code
        assert not provider.handle._tasks and provider.handle._generation.admitted == 0
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["final", "tool", "muted", "stale"])
@pytest.mark.parametrize("language", ["", "zh"])
async def test_same_model_speech_preserves_audiovisual_decision_and_exact_owner(mode, language):
    requests, accepted, current = [], [], [True]
    pcm = b"\x01\x00" * 240
    def respond(request):
        body = json.loads(request.content)
        requests.append((request.url.path, body, request.headers.get("authorization")))
        if request.url.path.endswith("/audio/speech"):
            assert body["input"] == "Red, blue" and body["model"] == "fixture-model"
            assert body["voice"] == "female" and body["response_format"] == "pcm"
            assert body.get("lang", "") == language
            assert ("lang" in body) == bool(language)
            return httpx.Response(200, content=pcm, headers={
                "content-type": "audio/pcm;rate=24000;encoding=signed-int;bits=16"})
        assert "modalities" not in body and "audio" not in body
        result = recorded_response({})
        result["choices"][0]["message"]["content"] = "Red, blue"
        if mode == "tool" and len(requests) == 1:
            result["choices"][0]["message"]["tool_calls"] = [{"id": "describe", "type": "function",
                "function": {"name": "tool_describe", "arguments": '{"tool_name":"file_read"}'}}]
            result["choices"][0]["finish_reason"] = "tool_calls"
        if mode == "stale" and len(requests) == 1:
            current[0] = False
        return httpx.Response(200, json=result)
    owner = owner_fixture(respond, model="fixture-model", resolve_secret=lambda _: "fixture-credential",
        auth={"mode": "secret", "ref": "secret://profile/models/omni"},
        conversation={"audio_input": True, "image_input": True, "tool_output": True,
            "audio_output": True, "audio_voice": "female", "audio_output_mode": "speech", "audio_language": language})
    assert owner._specs["omni"].declaration()["conversation"]["audio_language"] == language
    a, b = await asyncio.gather(*(owner.acquire_conversation("omni", scope=RecordScope("p", sid, sid))
                                  for sid in ("a", "b")))
    messages = [{"role": "user", "content": [{"type": "text", "text": "Name the colors"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQ=="}},
        {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}}]}]
    try:
        with bind_conversation(a, current=lambda: current[0], output_epoch=7,
                               audio_sink=accepted.append if mode != "muted" else None):
            with capture_inference() as capture:
                if mode == "stale":
                    with pytest.raises(ServiceError) as error:
                        await a.achat(messages)
                    assert error.value.failure.code == "model_capability_removed"
                else:
                    result = await a.achat(messages)
                    assert result.content == "Red, blue"
                    assert bool(result.tool_calls) == (mode == "tool")
                    assert len(capture.attempts) == (2 if mode == "final" else 1)
                await b.achat([{"role": "user", "content": "Other typed caller"}])
        assert requests[0][1]["messages"] == messages
        assert all(auth == "Bearer fixture-credential" for _, _, auth in requests)
        assert sum(path.endswith("/audio/speech") for path, _, _ in requests) == (mode == "final")
        if mode == "final":
            assert len(accepted) == 1 and accepted[0].payload == pcm and accepted[0].epoch == 7
            assert accepted[0].sample_rate == 24000
        else:
            assert not accepted
        assert not owner._streams and a.status()["audio_output_mode"] == "speech"
        assert a.status()["audio_language"] == language
        assert a.handle._generation.admitted == 0 and not a.handle._tasks
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["empty", "odd", "rate", "format", "oversized", "redirect", "status"])
async def test_same_model_speech_refuses_invalid_or_unavailable_output(mode):
    from leapflow.llm.services.http_client import BoundedTransport

    accepted = []
    def respond(request):
        if request.url.path.endswith("/chat/completions"):
            result = recorded_response({})
            result["choices"][0]["message"]["content"] = "Decision"
            return httpx.Response(200, json=result)
        status = 302 if mode == "redirect" else 503 if mode == "status" else 200
        content = b"" if mode == "empty" else b"x" if mode == "odd" else b"xx" * (2048 if mode == "oversized" else 1)
        mime = "audio/pcm;rate=invalid" if mode == "rate" else "audio/pcm;bits=32" if mode == "format" else "audio/pcm;rate=24000"
        return httpx.Response(status, content=content, headers={"content-type": mime,
            "location": "http://other.invalid:8080/audio/speech"})
    owner = owner_fixture(respond, limits={"max_response_bytes": 2048},
        conversation={"audio_output": True, "audio_voice": "female", "audio_output_mode": "speech"})
    owner._client_factory = lambda spec: httpx.AsyncClient(
        transport=BoundedTransport(spec, httpx.MockTransport(respond)), follow_redirects=False)
    provider = await owner.acquire_conversation("omni", scope=RecordScope("p", "w", "s"))
    try:
        with bind_conversation(provider, current=lambda: True, audio_sink=accepted.append):
            with pytest.raises(ServiceError) as error:
                await provider.achat([{"role": "user", "content": "Decision"}])
        assert error.value.failure.code == ("model_redirect" if mode == "redirect" else
            "model_response_too_large" if mode == "oversized" else "model_provider_failed" if mode == "status" else
            "model_invalid_output")
        assert not accepted and provider.handle._generation.admitted == 0 and not provider.handle._tasks
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["cancel", "close", "timeout", "stale"])
async def test_same_model_speech_termination_drains_exact_owned_request(mode):
    entered, released, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    accepted, current = [], [True]
    async def respond(request):
        if request.url.path.endswith("/chat/completions"):
            result = recorded_response({})
            result["choices"][0]["message"]["content"] = "Decision"
            return httpx.Response(200, json=result)
        entered.set()
        try:
            await released.wait()
            return httpx.Response(200, content=b"xx", headers={"content-type": "audio/pcm;rate=24000"})
        finally:
            finished.set()
    owner = owner_fixture(respond, limits={"deadline_s": .05 if mode == "timeout" else 3},
        conversation={"audio_output": True, "audio_voice": "female", "audio_output_mode": "speech"})
    provider = await owner.acquire_conversation("omni", scope=RecordScope("p", "w", "s"))
    try:
        with bind_conversation(provider, current=lambda: current[0], audio_sink=accepted.append):
            task = asyncio.create_task(provider.achat([{"role": "user", "content": "Decision"}]))
            await asyncio.wait_for(entered.wait(), 1)
            if mode == "cancel":
                task.cancel()
            elif mode == "close":
                await provider.aclose()
            elif mode == "stale":
                current[0] = False
                released.set()
            with pytest.raises(asyncio.CancelledError if mode in {"cancel", "close"} else ServiceError) as error:
                await task
            if mode in {"timeout", "stale"}:
                assert error.value.failure.code == ("model_timeout" if mode == "timeout" else "model_capability_removed")
        assert finished.is_set() and not accepted
        assert provider.handle._generation.admitted == 0 and not provider.handle._tasks
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_native_audio_sink_is_exact_provider_bound_and_epoch_revocable():
    requests, accepted = [], []
    current = [True]
    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        result = recorded_response({})
        if "audio" in body:
            result["choices"][0]["message"]["audio"] = {"id": "speech", "expires_at": 0,
                "data": "eHg=", "transcript": "reply"}
        return httpx.Response(200, json=result)
    owner = owner_fixture(respond, conversation={"audio_output": True, "audio_voice": "alloy"})
    a, b = await asyncio.gather(*(owner.acquire_conversation("omni", scope=RecordScope("p", "w", sid))
                                  for sid in ("a", "b")))
    try:
        with bind_conversation(a, current=lambda: current[0], audio_sink=accepted.append, output_epoch=7):
            await b.achat([{"role": "user", "content": "other caller"}])
            assert requests[-1]["modalities"] == ["text"] and not accepted
            await a.achat([{"role": "user", "content": "owned caller"}])
            assert len(accepted) == 1 and accepted[0].epoch == 7 and accepted[0].payload == b"xx"
            current[0] = False
            with pytest.raises(ServiceError):
                await a.achat([{"role": "user", "content": "superseded"}])
        assert len(requests) == 2
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_remote_conversation_grants_are_caller_bound_and_revocable(tmp_path, monkeypatch):
    from leapflow.security.approval import ApprovalDecision
    from leapflow.tools.execution_context import current_tool_context

    service, compatibility, _, human, memory = await service_fixture(tmp_path, monkeypatch)
    requests = []
    def respond(request):
        requests.append(request)
        return httpx.Response(200, json=recorded_response({"answer": "ok"}))
    owner = owner_fixture(respond, resolve_secret=lambda ref: "fixture-credential",
        base_url="http://192.0.2.10:8080/v1", allow_remote=True, processing_location="remote",
        auth={"mode": "secret", "ref": "secret://profile/models/omni"})
    service.context.model_services = owner
    service.context.settings = replace(service.context.settings,
        realtime_stream=json.dumps({"conversation_service": "omni", "muted": True}))
    async def deliver(chunk):
        pass
    async def hold(scope):
        return True
    try:
        a, b = await asyncio.gather(*(service.attach_realtime(session_id=sid,
            workspace_root=str(tmp_path / sid), source="microphone", channel="pcm", format=FORMAT,
            noise_gate=NoiseGate(), deliver=deliver, hold=hold) for sid in ("a", "b")))
        await a.turns.model.achat([{"role": "user", "content": "hello"}])
        await b.turns.model.achat([{"role": "user", "content": "hello"}])
        prompts = [request for request in human.requests if request.action.metadata.get("platform") == "model_services"]
        assert {request.action.session_id for request in prompts} == {"a", "b"} and len(prompts) == 2
        grants = service.context._approval_orchestrator._grants
        from leapflow.security.grants import ApprovalScope, grant_key
        a_key = grant_key(next(request.action for request in prompts if request.action.session_id == "a"),
                          ApprovalScope.SESSION)
        grants.remove_where(lambda grant: grant.key == a_key)
        human.decision = ApprovalDecision.DENY
        with pytest.raises(ServiceError) as error:
            await a.turns.model.achat([{"role": "user", "content": "after revocation"}])
        assert error.value.failure.code == "permission_denied"
        await b.turns.model.achat([{"role": "user", "content": "still admitted"}])
        assert len(requests) == 3 and not b.status()["closed"]
        assert current_tool_context() is None
    finally:
        await service._session_registry.drain_background()
        await owner.aclose()
        await compatibility.aclose()
        memory.close()


@pytest.mark.asyncio
async def test_remote_one_shot_consent_is_reused_within_one_attachment_only(tmp_path, monkeypatch):
    from leapflow.security.approval import ApprovalDecision

    service, compatibility, _, human, memory = await service_fixture(
        tmp_path, monkeypatch, decision=ApprovalDecision.ALLOW_ONCE,
    )
    requests = []
    def respond(request):
        requests.append(request)
        return httpx.Response(200, json=recorded_response({"answer": "ok"}))
    owner = owner_fixture(respond, resolve_secret=lambda ref: "fixture-credential",
        base_url="http://192.0.2.10:8080/v1", allow_remote=True, processing_location="remote",
        auth={"mode": "secret", "ref": "secret://profile/models/omni"})
    service.context.model_services = owner
    service.context.settings = replace(service.context.settings,
        realtime_stream=json.dumps({"conversation_service": "omni", "muted": True}))
    async def deliver(chunk):
        pass
    async def hold(scope):
        return True
    try:
        a = await service.attach_realtime(session_id="a", workspace_root=str(tmp_path / "a"),
            source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(),
            deliver=deliver, hold=hold)
        for turn in range(3):
            await a.turns.model.achat([{"role": "user", "content": f"turn {turn}"}])
        prompts = [request for request in human.requests
                   if request.action.metadata.get("platform") == "model_services"]
        assert len(prompts) == 1 and len(requests) == 3
        assert not int(a.status()["closed"])

        b = await service.attach_realtime(session_id="b", workspace_root=str(tmp_path / "b"),
            source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(),
            deliver=deliver, hold=hold)
        await b.turns.model.achat([{"role": "user", "content": "new attachment"}])
        prompts = [request for request in human.requests
                   if request.action.metadata.get("platform") == "model_services"]
        assert len(prompts) == 2 and len(requests) == 4
    finally:
        await service._session_registry.drain_background()
        await owner.aclose()
        await compatibility.aclose()
        memory.close()
