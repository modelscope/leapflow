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


def _perception(text="", *, kind="speech", speech_present=True, addressed=True, confidence=None):
    payload = {"utterance_kind": kind, "speech_present": speech_present,
               "addressed_to_assistant": addressed, "text": text}
    if confidence is not None:
        payload["confidence"] = confidence
    return json.dumps(payload)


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
        result["choices"][0]["message"]["content"] = _perception(transcripts[len(requests) - 1])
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
            assert body["response_format"]["type"] == "json_schema"
            assert set(body["response_format"]["json_schema"]["schema"]["properties"]
                       ["utterance_kind"]["enum"]) >= {"speech", "non_speech_vocal", "noise"}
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
    perceptions = [
        _perception("", kind="silence_or_unintelligible", speech_present=False, addressed=False),
        _perception("Hello, who are you?"),
        _perception("Hello again."),
    ]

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
        body["choices"][0]["message"]["content"] = perceptions[len(requests)]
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
async def test_noise_and_malformed_perception_never_start_turns_and_speech_still_does(tmp_path, monkeypatch):
    service, compatibility_owner, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    requests, delivered, records = [], [], []
    perceptions = [
        "speech_present: true\naddressed_to_assistant: false\ntext: (\nconfidence: 0.01",
        "silence_or_unintelligible",
        _perception("A cough.", kind="non_speech_vocal", speech_present=False, addressed=False, confidence=0.98),
        _perception("", kind="noise", speech_present=False, addressed=False),
        _perception("Hello.", addressed=False, confidence=0.95),
    ]
    primary = _OwnedCaptureLLM(["Hello back."])
    service.context.engine._llm = primary

    def respond(request):
        body = json.loads(request.content)
        index = len(requests)
        requests.append(body)
        result = recorded_response({})
        result["choices"][0]["message"]["content"] = perceptions[index]
        return httpx.Response(200, json=result)

    bus = service.context.event_bus
    original_admit = bus.admit_record

    async def admit_record(event_type, payload, **kwargs):
        receipt = await original_admit(event_type, payload, **kwargs)
        if receipt.admitted and event_type == "media.utterance.revised":
            records.append(payload)
        return receipt

    monkeypatch.setattr(bus, "admit_record", admit_record)
    owner = owner_fixture(respond)
    service.context.model_services = owner
    settings = replace(service.context.settings, native_tool_calling_enabled=True, realtime_stream=json.dumps({
        "conversation_service": "omni", "muted": True, "audio_processing": "off"}))
    service.context.settings = service.context.engine._settings = settings

    async def deliver(chunk):
        delivered.append(chunk)

    async def hold(scope):
        return True

    def ignored():
        return [chunk for chunk in delivered if (chunk.metadata or {}).get("realtime_input_ignored")]

    async def speak(attachment, sequence):
        await attachment.store.publish(attachment.audio.stream_id, b"\x01\x00" * 320,
            sequence=sequence, source_identity=f"voice-{sequence}", duration_s=.02)
        await asyncio.wait_for(wait_until(lambda: attachment.status()["uncommitted_audio_bytes"] == 640), 2)
        await attachment.commit_audio()

    try:
        attachment = await service.attach_realtime(session_id="a", workspace_root=str(tmp_path / "a"),
            source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold)
        expected = ["silence_or_unintelligible", "silence_or_unintelligible", "non_speech_vocal", "noise"]
        for index, reason in enumerate(expected, start=1):
            await speak(attachment, index)
            await asyncio.wait_for(wait_until(lambda: len(ignored()) == index
                and attachment.status()["state"] == "listening"), 5)
            notice = ignored()[-1]
            assert notice.event_type == "status" and notice.metadata["ignore_reason"] == reason
            assert notice.metadata["session_id"] == "a" and notice.metadata["utterance_id"]
            assert notice.content.endswith("; no turn started.")
            assert not primary.calls and records == []
            assert attachment.failure is None
            assert not any(chunk.event_type == "final" for chunk in delivered)
            assert not any((chunk.metadata or {}).get("realtime_transcript") for chunk in delivered)
            assert not service._session_registry.get("a").engine._wm.as_chat_messages()
        assert ignored()[0].content == (
            "Voice input ignored (silence or unintelligible audio); no turn started.")
        assert ignored()[2].content == (
            "Voice input ignored (non-speech vocal sound); no turn started.")
        assert ignored()[3].content == "Voice input ignored (background noise); no turn started."

        await speak(attachment, 5)
        await asyncio.wait_for(wait_until(lambda: any(chunk.event_type == "final" for chunk in delivered)
            and attachment.status()["state"] == "listening"), 5)
        assert [chunk.content for chunk in delivered if chunk.event_type == "final"] == ["Hello back."]
        assert len(records) == 1 and records[0]["utterance_kind"] == "speech"
        assert records[0]["addressed_to_assistant"] is False
        assert records[0]["confidence"] == 0.95
        transcribed = [chunk for chunk in delivered if (chunk.metadata or {}).get("realtime_transcript")]
        assert [chunk.content for chunk in transcribed] == ["Hello."]
        assert len(primary.calls) == 1
        history = service._session_registry.get("a").engine._wm.as_chat_messages()
        assert [message["content"] for message in history if message.get("role") == "user"] == ["Hello."]
        assert "A cough." not in str(primary.calls)
        prompt = requests[0]["messages"][0]["content"]
        assert "JSON object" in prompt and "non_speech_vocal" in prompt
        assert all(request["response_format"]["type"] == "json_schema" for request in requests)
    finally:
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await owner.aclose()
        await compatibility_owner.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", ["media_gap", "user", None])
async def test_voice_tool_completion_always_has_visible_terminal_feedback(tmp_path, monkeypatch, interrupt):
    from leapflow.llm.base import LLMChatResponse, ToolCallInfo

    service, compatibility_owner, _, _, memory = await service_fixture(tmp_path, monkeypatch)
    delivered, holds = [], []
    follow_up = asyncio.Event()
    release = asyncio.Event()

    class ToolPrimary(_OwnedCaptureLLM):
        async def achat(self, messages, **kwargs):
            response = await super().achat(messages, **kwargs)
            if len(self.calls) == 2:
                follow_up.set()
                await release.wait()
            return response

    primary = ToolPrimary([
        LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="clock", name="time_get", arguments={})]),
        "The time was collected.", "The next voice turn works."])
    service.context.engine._llm = primary
    settings = replace(service.context.settings, native_tool_calling_enabled=True, realtime_stream=json.dumps({
        "conversation_service": "omni", "muted": True, "audio_processing": "off"}))
    service.context.settings = service.context.engine._settings = settings

    def transcribe(request):
        body = recorded_response({})
        body["choices"][0]["message"]["content"] = _perception("Collect the current time.")
        return httpx.Response(200, json=body)

    owner = owner_fixture(transcribe)
    service.context.model_services = owner

    async def deliver(chunk):
        delivered.append(chunk)

    async def hold(scope):
        holds.append(scope.session_id)
        return True

    async def speak(attachment, sequence):
        await attachment.store.publish(attachment.audio.stream_id, b"\x01\x00" * 320,
            sequence=sequence, source_identity=f"voice-{sequence}", duration_s=.02)
        await asyncio.wait_for(wait_until(lambda: attachment.status()["uncommitted_audio_bytes"] == 640), 2)
        await attachment.commit_audio()

    try:
        attachment = await service.attach_realtime(session_id="a", workspace_root=str(tmp_path / "a"),
            source="microphone", channel="pcm", format=FORMAT, noise_gate=NoiseGate(), deliver=deliver, hold=hold)
        await speak(attachment, 1)
        await asyncio.wait_for(follow_up.wait(), 5)
        await asyncio.wait_for(wait_until(lambda: any(chunk.event_type == "tool_complete" for chunk in delivered)), 2)
        request_id = attachment.status()["request_id"]
        assert request_id and not any(chunk.event_type == "final" for chunk in delivered)
        assert any(message.get("role") == "tool" for message in primary.calls[1])
        if interrupt == "media_gap":
            attachment.store.discontinue(attachment.audio.stream_id, "audio_overflow")
        elif interrupt == "user":
            await attachment.interrupt()
        else:
            release.set()
        await asyncio.wait_for(wait_until(lambda: attachment.status()["state"] == "listening"), 5)
        terminals = [chunk for chunk in delivered if chunk.event_type in {"final", "error"}
                     or (chunk.metadata or {}).get("realtime_turn_terminal")]
        assert len(terminals) == 1, "A completed tool must not silently return to listening"
        if interrupt:
            terminal = terminals[0]
            assert terminal.event_type == "status" and terminal.request_id == request_id
            assert terminal.metadata["realtime_turn_terminal"] == "interrupted"
            assert terminal.metadata["interruption_reason"] == interrupt
            assert terminal.metadata["realtime"]["hold_verified"] is True
            assert holds == ["a"] and attachment.action_epoch == 1
            assert not any(chunk.event_type == "final" for chunk in delivered)
        else:
            assert terminals[0].content == "The time was collected." and not holds
        release.set()
        await speak(attachment, 2)
        await asyncio.wait_for(wait_until(lambda: any(chunk.content == "The next voice turn works."
            and chunk.event_type == "final" for chunk in delivered)), 5)
        assert attachment.failure is None
    finally:
        release.set()
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await owner.aclose()
        await compatibility_owner.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", [None, [], {}, 3, "", "unknown", "length", "max_tokens", "content_filter", "tool_calls"])
async def test_unusable_transcription_finish_is_ignored_without_raising(finish_reason):
    from leapflow.domain.model_stream import ModelStreamEvent
    from leapflow.llm.services.voice import ConversationalVoiceSpecialist
    from leapflow.perception.media_context import SceneAudioInput

    requests = []
    def respond(request):
        requests.append(json.loads(request.content))
        body = recorded_response({})
        body["choices"][0]["message"]["content"] = _perception("Save to /tmp/照片.png.")
        body["choices"][0]["finish_reason"] = finish_reason
        return httpx.Response(200, json=body)
    owner = owner_fixture(respond)
    provider = await owner.acquire_conversation("omni", scope=RecordScope("p", "w", "s"))
    try:
        transcript = await ConversationalVoiceSpecialist(provider).transcribe(
            SceneAudioInput("AA==", 16000, 1, 1),
            ModelStreamEvent("transcript", 2, "utterance", 1, committed=True),
            action_epoch=3, current=lambda: True)
        assert transcript.utterance_kind == "silence_or_unintelligible"
        assert transcript.text == "" and transcript.admission_refusal == "silence_or_unintelligible"
        assert not transcript.admissible and transcript.attempt_id
        assert len(requests) == 1 and not requests[0].get("tools")
        assert requests[0]["response_format"]["type"] == "json_schema"
        assert provider.handle._generation.admitted == 0 and not provider.handle._tasks
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True])
async def test_transcription_ignores_specialist_tool_proposals_without_dispatch(native):
    from leapflow.domain.model_stream import ModelStreamEvent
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
        transcript = await ConversationalVoiceSpecialist(provider).transcribe(
            SceneAudioInput("AA==", 16000, 1, 1),
            ModelStreamEvent("transcript", 0, "utterance", 1, committed=True),
            action_epoch=0, current=lambda: True)
        assert transcript.utterance_kind == "silence_or_unintelligible"
        assert transcript.text == "" and not transcript.admissible
        assert len(requests) == 1 and not requests[0].get("tools")
        assert requests[0]["response_format"]["type"] == "json_schema"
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
        body["choices"][0]["message"]["content"] = _perception(text)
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


@pytest.mark.asyncio
@pytest.mark.parametrize("content, kind, text, refusal", [
    ('```json\n{"utterance_kind": "non_speech_vocal", "speech_present": false, '
     '"addressed_to_assistant": false, "text": "A hum.", "confidence": 0.97}\n```',
     "non_speech_vocal", "", "non_speech_vocal"),
    ('{"utterance_kind": "noise", "speech_present": false, "addressed_to_assistant": false, "text": ""}',
     "noise", "", "noise"),
    ('{"utterance_kind": "speech", "speech_present": true, "addressed_to_assistant": false, "text": "嗯"}',
     "speech", "嗯", ""),
    ('{"utterance_kind": "speech", "speech_present": true, "addressed_to_assistant": true, '
     '"text": " 请保存到 /tmp/照片.png。 ", "confidence": 0.9}',
     "speech", "请保存到 /tmp/照片.png。", ""),
])
async def test_structured_perception_classifies_before_admission(content, kind, text, refusal):
    from leapflow.domain.model_stream import ModelStreamEvent
    from leapflow.llm.services.voice import ConversationalVoiceSpecialist
    from leapflow.perception.media_context import SceneAudioInput

    def respond(request):
        body = recorded_response({})
        body["choices"][0]["message"]["content"] = content
        return httpx.Response(200, json=body)
    owner = owner_fixture(respond)
    scope = RecordScope("p", "w", "s")
    provider = await owner.acquire_conversation("omni", scope=scope)
    try:
        transcript = await ConversationalVoiceSpecialist(provider).transcribe(
            SceneAudioInput("AA==", 16000, 1, 1),
            ModelStreamEvent("transcript", 2, "utterance", 1, committed=True),
            action_epoch=3, current=lambda: True)
        assert transcript.utterance_kind == kind and transcript.text == text
        assert transcript.admission_refusal == refusal and transcript.admissible is (not refusal)
        assert transcript.scope == scope and transcript.utterance_id == "utterance"
        assert transcript.attempt_id
    finally:
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [
    "{not json",
    "speech_present: true\naddressed_to_assistant: false\ntext: (\nconfidence: 0.01",
    "silence_or_unintelligible",
    "noise",
    "It sounds like a cough.",
    '{"speech_present": true, "addressed_to_assistant": true, "text": "hi"}',
    '{"utterance_kind": "music", "speech_present": true, "addressed_to_assistant": true, "text": "hi"}',
    '{"utterance_kind": "speech", "speech_present": "yes", "addressed_to_assistant": true, "text": "hi"}',
    '{"utterance_kind": "speech", "speech_present": true, "addressed_to_assistant": true}',
    '{"utterance_kind": "speech", "speech_present": true, "addressed_to_assistant": true, "text": 3}',
    '{"utterance_kind": "noise", "speech_present": false, "addressed_to_assistant": false, '
    '"text": "", "confidence": 2}',
])
async def test_invalid_or_unstructured_perception_is_ignored_without_raising(content):
    from leapflow.domain.model_stream import ModelStreamEvent
    from leapflow.llm.services.voice import ConversationalVoiceSpecialist
    from leapflow.perception.media_context import SceneAudioInput

    def respond(request):
        body = recorded_response({})
        body["choices"][0]["message"]["content"] = content
        return httpx.Response(200, json=body)
    owner = owner_fixture(respond)
    provider = await owner.acquire_conversation("omni", scope=RecordScope("p", "w", "s"))
    try:
        transcript = await ConversationalVoiceSpecialist(provider).transcribe(
            SceneAudioInput("AA==", 16000, 1, 1),
            ModelStreamEvent("transcript", 0, "utterance", 1, committed=True),
            action_epoch=0, current=lambda: True)
        assert transcript.utterance_kind in {"noise", "silence_or_unintelligible"}
        assert transcript.text == "" and transcript.admission_refusal == transcript.utterance_kind
        assert not transcript.admissible and transcript.attempt_id
        assert provider.handle._generation.admitted == 0 and not provider.handle._tasks
    finally:
        await owner.aclose()
