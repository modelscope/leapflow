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
from leapflow.domain.voice_turn import VOICE_TURN_MARKER
from leapflow.engine.context.voice_turn import VOICE_REPLY_GUIDANCE, merge_voice_turn_messages
from leapflow.perception.media_context import SessionMediaContext
from leapflow.prompts.templates import CONVERSATIONAL_SYSTEM_TEMPLATE, UNIFIED_SYSTEM_TEMPLATE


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
async def test_conversational_prompt_is_lean_and_merges_audio_into_user_turn(tmp_path) -> None:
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
        engine._learning_bridge.has_conversational_primary = lambda: True

        assembly = await engine._prompt_assembler._assemble_unified_prompt(
            VOICE_TURN_MARKER, tool_definitions=[], enable_thinking=False)
        assert assembly.system.startswith(CONVERSATIONAL_SYSTEM_TEMPLATE.splitlines()[0])
        assert "voice assistant" in assembly.system
        assert "## Presentation Style" not in assembly.system
        assert len(CONVERSATIONAL_SYSTEM_TEMPLATE) < len(UNIFIED_SYSTEM_TEMPLATE) // 4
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
async def test_daemon_voice_audio_turns_persist_neutral_marker_and_distinct_answers(tmp_path, monkeypatch):
    service, compatibility_owner, _, human, memory = await service_fixture(tmp_path, monkeypatch)
    requests, delivered = [], []
    answers = ["我是 LeapFlow，你的语音助手。", "我可以调用可用工具帮你完成任务。"]
    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        result = recorded_response({})
        result["choices"][0]["message"]["content"] = answers[min(len(requests) - 1, len(answers) - 1)]
        return httpx.Response(200, json=result)
    owner = owner_fixture(respond)
    service.context.model_services = owner
    settings = replace(service.context.settings, llm_api_key="", realtime_stream=json.dumps({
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
                lambda: any(chunk.event_type == "final" for chunk in delivered)), 5)
            await asyncio.wait_for(wait_until(
                lambda: attachment.status()["state"] == "listening"), 5)

        finals = [chunk.content for chunk in delivered if chunk.event_type == "final"]
        assert finals == answers
        assert len(requests) == 2
        for index, body in enumerate(requests):
            messages = body["messages"]
            assert messages[0]["role"] == "system"
            assert "voice assistant" in messages[0]["content"]
            assert "## Presentation Style" not in messages[0]["content"]
            assert "Respond to the admitted spoken instruction." not in str(messages)
            assert any("Voice reply mode:" in str(message.get("content"))
                       for message in messages if message.get("role") == "system")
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
            if index == 1:
                assert any(message.get("role") == "user" and message.get("content") == VOICE_TURN_MARKER
                           for message in messages)
        engine = service._session_registry.get("a").engine
        history = engine._wm.as_chat_messages()
        assert [message["content"] for message in history if message.get("role") == "user"] == [
            VOICE_TURN_MARKER] * 2
        assert all("Respond to the admitted spoken instruction." != message.get("content")
                   for message in history)
        assert all("input_audio" not in str(message) for message in history)
        model_requests = [request for request in human.requests
                          if request.action.metadata.get("platform") == "model_services"]
        assert len(model_requests) == 0, "Local processing must not ask destination consent"
    finally:
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await owner.aclose()
        await compatibility_owner.aclose()
        memory.close()
