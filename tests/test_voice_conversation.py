# Copyright (c) Alibaba, Inc. and its affiliates.
"""Voice conversation regressions: audio-first user turn, neutral history, lean prompt."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import wave
from dataclasses import replace

import httpx
import pytest

from test_agent_execution import _OwnedCaptureLLM, _owned_engine
from test_conversation_service import owner_fixture, wait_until
from test_daemon_realtime import FORMAT, service_fixture
from test_media_stream import NoiseGate, store
from test_model_services import recorded_response
from leapflow.domain.media_stream import MediaFormat
from leapflow.domain.events import RecordScope
from leapflow.domain.voice_turn import VOICE_TURN_MARKER, VoiceTranscript, bind_voice
from leapflow.engine.context.voice_turn import VOICE_REPLY_GUIDANCE, merge_voice_turn_messages
from leapflow.perception.media_context import SessionMediaContext
from leapflow.prompts.templates import UNIFIED_SYSTEM_TEMPLATE


@pytest.mark.asyncio
async def test_scene_audio_message_is_audio_first_and_voice_marked():
    owner, _ = store()
    scene = SessionMediaContext(owner, local_processing=True)
    try:
        audio = scene.prepare_audio(b"\x01\x00" * 320, sample_rate=16000, channels=1)
        with scene.bind(at=owner.clock(), epoch=1, inputs=(), audio=audio):
            messages = scene.input_messages(session_id="session", supports_vision=True)
        assert len(messages) == 1 and messages[0]["_voice_turn"] is True
        assert messages[0]["content"] == [
            {"type": "input_audio", "input_audio": {"data": audio.data, "format": "wav"}}]

        stream = await owner.open_stream("camera", "rgb",
            MediaFormat("video", "raw:rgb8:stride=6:bigendian=0", 2, 2))
        ref = await owner.publish(stream, bytes([255, 0, 0] * 4), sequence=1, source_identity="cam")
        inputs = await scene.prepare((ref,))
        with scene.bind(at=owner.clock(), epoch=2, inputs=inputs, audio=audio):
            message = scene.input_messages(session_id="session", supports_vision=True)[0]
        assert message["_voice_turn"] is True
        assert message["content"][0]["type"] == "input_audio"
        assert not any(part.get("type") == "text" and "spoken instruction" in part.get("text", "")
                       for part in message["content"])
        assert message["content"][1]["type"] == "text"
        assert sum(part["type"] == "image_url" for part in message["content"]) == 1
    finally:
        await scene.aclose()
        await owner.aclose()


def test_voice_turn_merge_replaces_marker_but_keeps_continuation_prompt():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": VOICE_TURN_MARKER},
        {"role": "assistant", "content": "tool call"},
        {"role": "user", "content": "continuation prompt"},
    ]
    voice = [{
        "role": "user",
        "content": [{"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}}],
        "_voice_turn": True,
        "_volatile_context": True,
        "_session_observation": True,
    }]
    merged = merge_voice_turn_messages(messages, voice)
    assert merged[1]["content"][0]["type"] == "input_audio"
    assert merged[1]["_voice_turn"] is True and merged[1]["_volatile_context"] is True
    assert "_session_observation" not in merged[1]
    assert merged[3]["content"] == "continuation prompt"
    assert messages[1]["content"] == VOICE_TURN_MARKER


@pytest.mark.asyncio
async def test_voice_prompt_preserves_primary_contract_and_volatile_guidance(tmp_path) -> None:
    class VoiceProvider:
        provider_id = "media.session"
        categories = frozenset()

        def __init__(self, message):
            self.message = message

        def input_messages(self, *, session_id, supports_vision):
            return [self.message]

        def render_volatile_context(self, *, session_id, disclosure_level):
            return ""

    llm = _OwnedCaptureLLM(["ok"])
    engine, semantic = _owned_engine(tmp_path, llm)
    provider = VoiceProvider({
        "role": "user",
        "content": [{"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}}],
        "_voice_turn": True,
    })
    try:
        engine.register_volatile_context_provider(provider)
        engine._current_session_id = "voice-session"
        engine._current_task_contract = engine._prompt_assembler._build_task_contract(VOICE_TURN_MARKER)
        engine._current_turn_id = engine._current_task_contract.task_id
        transcript = VoiceTranscript("Capture a photo.", "u1", 1, 0, 0,
                                    RecordScope("p", "w", "voice-session"), "omni", 1)
        with bind_voice(transcript, current=lambda: True):
            assembly = await engine._prompt_assembler._assemble_unified_prompt(
                transcript.text, tool_definitions=[], enable_thinking=False)
        assert assembly.system.startswith(UNIFIED_SYSTEM_TEMPLATE.splitlines()[0])
        assert engine._learning_bridge.primary_provider(llm) is llm
        assert not engine._learning_bridge.has_conversational_primary()
        assert VOICE_REPLY_GUIDANCE in (assembly.volatile_context or "")
        assert VOICE_REPLY_GUIDANCE not in assembly.system

        prepared = engine._prompt_assembler._prepare_llm_messages([
            {"role": "system", "content": "system"},
            {"role": "user", "content": VOICE_TURN_MARKER},
        ])
        users = [message for message in prepared if message.get("role") == "user"]
        assert len(users) == 1
        assert users[0]["content"][0]["type"] == "input_audio"
        assert users[0]["_voice_turn"] is True and users[0]["_volatile_context"] is True
        assert "_session_observation" not in users[0]
        assert all(VOICE_TURN_MARKER != message.get("content") for message in users)
        assert not any(message.get("_session_observation") for message in prepared)
    finally:
        semantic.close()


@pytest.mark.asyncio
async def test_daemon_voice_persists_actual_transcripts_and_primary_answers(tmp_path, monkeypatch):
    service, compatibility_owner, _, human, memory = await service_fixture(tmp_path, monkeypatch)
    requests, delivered = [], []
    answers = ["我是 LeapFlow，你的语音助手。", "我可以调用可用工具帮你完成任务。"]
    transcripts = ["请将照片保存到 /tmp/照片.png。", "改为 /tmp/corrected.png，然后预览。"]
    primary = _OwnedCaptureLLM(answers)
    service.context.engine._llm = primary
    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        result = recorded_response({})
        result["choices"][0]["message"]["content"] = transcripts[len(requests) - 1]
        return httpx.Response(200, json=result)
    owner = owner_fixture(respond)
    service.context.model_services = owner
    settings = replace(service.context.settings, native_tool_calling_enabled=True, realtime_stream=json.dumps({
        "conversation_service": "omni", "muted": True, "audio_processing": "off"}))
    service.context.settings = service.context.engine._settings = settings
    async def deliver(chunk):
        delivered.append(chunk)
    async def hold(scope):
        return True
    attachment = None
    try:
        attachment = await service.attach_realtime(session_id="a", workspace_root=str(tmp_path / "a"),
            source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold)
        pcm_turns = [b"\x01\x00" * 320, b"\x02\x00" * 320]
        for index, pcm in enumerate(pcm_turns, start=1):
            await attachment.store.publish(attachment.audio.stream_id, pcm,
                sequence=index, source_identity=f"mac-{index}", duration_s=.02)
            await asyncio.wait_for(wait_until(
                lambda: attachment.status()["uncommitted_audio_bytes"] == len(pcm)), 2)
            result = await service.realtime_control("a", str(tmp_path / "a"), "commit")
            assert result["ok"]
            await asyncio.wait_for(wait_until(
                lambda: sum(chunk.event_type == "final" for chunk in delivered) == index), 5)
            await asyncio.wait_for(wait_until(
                lambda: attachment.status()["state"] == "listening"), 5)

        finals = [chunk.content for chunk in delivered if chunk.event_type == "final"]
        assert finals == answers
        assert len(requests) == 2
        for index, body in enumerate(requests):
            messages = body["messages"]
            assert messages[0]["role"] == "system"
            assert "Transcribe the supplied audio verbatim" in messages[0]["content"]
            assert not body.get("tools")
            assert "Respond to the admitted spoken instruction." not in str(messages)
            assert "Voice reply mode:" not in str(messages)
            user_indexes = [i for i, message in enumerate(messages) if message["role"] == "user"]
            current = messages[user_indexes[-1]]
            assert isinstance(current["content"], list)
            assert current["content"][0]["type"] == "input_audio"
            audio = current["content"][0]["input_audio"]
            with wave.open(io.BytesIO(base64.b64decode(audio["data"])), "rb") as reader:
                assert reader.readframes(reader.getnframes()) == pcm_turns[index]
            assert not any(part.get("type") == "text" and "Admitted session observations" in part.get("text", "")
                           for part in current["content"])
            assert messages[user_indexes[-1] - 1]["role"] != "user"
        assert len(primary.calls) == 2
        for index, messages in enumerate(primary.calls):
            assert any(message.get("content") == transcripts[index] for message in messages)
            assert "Voice reply mode:" in str(messages)
            assert "input_audio" not in str(messages) and "base64" not in str(messages)
        assert transcripts[0] in str(primary.calls[1])
        engine = service._session_registry.get("a").engine
        history = engine._wm.as_chat_messages()
        assert [message["content"] for message in history if message.get("role") == "user"] == [
            *transcripts]
        assert all("Respond to the admitted spoken instruction." != message.get("content")
                   for message in history)
        assert all("input_audio" not in str(message) for message in history)
        assert all("Admitted voice provenance:" in str(messages) and "omni" in str(messages)
                   for messages in primary.calls)
        model_requests = [request for request in human.requests
                          if request.action.metadata.get("platform") == "model_services"]
        assert len(model_requests) == 0, "Local processing must not ask destination consent"
    finally:
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await owner.aclose()
        await compatibility_owner.aclose()
        memory.close()


@pytest.mark.asyncio
async def test_empty_voice_and_primary_failure_leave_next_voice_turn_usable(tmp_path, monkeypatch):
    import openai

    service, compatibility_owner, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    delivered, requests = [], []
    texts = ["", "Hello, who are you?", "Hello again."]

    class RecoveringPrimary(_OwnedCaptureLLM):
        failed = True

        async def achat(self, messages, **kwargs):
            if self.failed:
                self.calls.append(messages)
                error = openai.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
                error.__cause__ = httpx.ConnectError("")
                raise error
            return await super().achat(messages, **kwargs)

    primary = RecoveringPrimary(["I am LeapFlow."])
    service.context.engine._llm = primary

    def respond(request):
        body = recorded_response({})
        body["choices"][0]["message"]["content"] = texts[len(requests)]
        requests.append(request)
        return httpx.Response(200, json=body)

    owner = owner_fixture(respond)
    service.context.model_services = owner
    settings = replace(service.context.settings, recovery_total_actions=0, realtime_stream=json.dumps({
        "conversation_service": "omni", "muted": True, "audio_processing": "off"}))
    service.context.settings = service.context.engine._settings = settings

    async def deliver(chunk):
        delivered.append(chunk)

    async def hold(scope):
        return True

    try:
        attachment = await service.attach_realtime(session_id="a", workspace_root=str(tmp_path / "a"),
            source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold)
        for index in range(3):
            await attachment.store.publish(attachment.audio.stream_id, b"\x01\x00" * 320,
                sequence=index + 1, source_identity=f"voice-{index}", duration_s=.02)
            await asyncio.wait_for(wait_until(lambda: attachment.status()["uncommitted_audio_bytes"] == 640), 2)
            await attachment.commit_audio()
            await asyncio.wait_for(wait_until(lambda: len(requests) == index + 1
                and attachment.status()["state"] == "listening"), 5)
            if index == 0:
                assert not primary.calls and not any(chunk.event_type == "final" for chunk in delivered)
            elif index == 1:
                errors = [chunk for chunk in delivered if chunk.event_type == "error"]
                assert errors and "ConnectError" in str(errors)
                assert attachment.failure is None and primary.calls
                primary.failed = False
            else:
                assert [chunk.content for chunk in delivered if chunk.event_type == "final"] == ["I am LeapFlow."]
    finally:
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await owner.aclose()
        await compatibility_owner.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", [None, [], {}, 3, "", "unknown", "length", "max_tokens", "content_filter", "tool_calls"])
async def test_transcription_requires_an_explicit_complete_finish(finish_reason):
    from leapflow.domain.model_stream import ModelStreamEvent
    from leapflow.llm.services.protocol import ServiceError
    from leapflow.llm.services.voice import ConversationalVoiceSpecialist
    from leapflow.perception.media_context import SceneAudioInput

    requests = []
    def respond(request):
        requests.append(json.loads(request.content))
        body = recorded_response({})
        body["choices"][0]["message"]["content"] = "Save to /tmp/照片.png."
        body["choices"][0]["finish_reason"] = finish_reason
        return httpx.Response(200, json=body)
    owner = owner_fixture(respond)
    provider = await owner.acquire_conversation("omni", scope=RecordScope("p", "w", "s"))
    try:
        with pytest.raises(ServiceError) as error:
            await ConversationalVoiceSpecialist(provider).transcribe(
                SceneAudioInput("AA==", 16000, 1, 1),
                ModelStreamEvent("transcript", 2, "utterance", 1, committed=True),
                action_epoch=3, current=lambda: True)
        assert error.value.failure.code == "model_invalid_output"
        assert len(requests) == 1 and not requests[0].get("tools")
        assert provider.handle._generation.admitted == 0 and not provider.handle._tasks
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True])
async def test_transcription_rejects_specialist_tool_proposals_without_dispatch(native):
    from leapflow.domain.model_stream import ModelStreamEvent
    from leapflow.llm.services.protocol import ServiceError
    from leapflow.llm.services.voice import ConversationalVoiceSpecialist
    from leapflow.perception.media_context import SceneAudioInput

    requests = []
    def respond(request):
        requests.append(json.loads(request.content))
        body = recorded_response({})
        message = body["choices"][0]["message"]
        message["content"] = '<tool_call>{"name":"hw_snapshot","arguments":{"device_id":"camera"}}</tool_call>'
        if native:
            message["tool_calls"] = [{"id": "proposal", "type": "function", "function": {
                "name": "hw_snapshot", "arguments": '{"device_id":"camera"}'}}]
        return httpx.Response(200, json=body)
    owner = owner_fixture(respond)
    provider = await owner.acquire_conversation("omni", scope=RecordScope("p", "w", "s"))
    try:
        with pytest.raises(ServiceError) as error:
            await ConversationalVoiceSpecialist(provider).transcribe(
                SceneAudioInput("AA==", 16000, 1, 1),
                ModelStreamEvent("transcript", 0, "utterance", 1, committed=True),
                action_epoch=0, current=lambda: True)
        assert error.value.failure.code == "model_invalid_output"
        assert len(requests) == 1 and not requests[0].get("tools")
        assert provider.handle._generation.admitted == 0 and not provider.handle._tasks
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["stop", "end_turn"])
@pytest.mark.parametrize("text", ["请保存到 /tmp/照片.png，然后预览。", ""])
async def test_complete_transcription_preserves_text_and_exact_provenance(finish_reason, text):
    from leapflow.domain.model_stream import ModelStreamEvent
    from leapflow.llm.services.voice import ConversationalVoiceSpecialist
    from leapflow.perception.media_context import SceneAudioInput

    def respond(request):
        body = recorded_response({})
        body["choices"][0]["message"]["content"] = text
        body["choices"][0]["finish_reason"] = finish_reason
        return httpx.Response(200, json=body)
    owner = owner_fixture(respond)
    scope = RecordScope("p", "w", "s")
    provider = await owner.acquire_conversation("omni", scope=scope)
    try:
        transcript = await ConversationalVoiceSpecialist(provider).transcribe(
            SceneAudioInput("AA==", 16000, 1, 1),
            ModelStreamEvent("transcript", 2, "utterance", 1, committed=True),
            action_epoch=3, current=lambda: True)
        assert transcript.text == text and transcript.scope == scope
        assert transcript.utterance_id == "utterance" and transcript.revision == 1
        assert transcript.input_epoch == 2 and transcript.action_epoch == 3
        assert transcript.service_id == "omni" and transcript.generation == provider.handle.generation
        assert transcript.attempt_id
    finally:
        await owner.aclose()
