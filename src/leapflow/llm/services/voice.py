# Copyright (c) Alibaba, Inc. and its affiliates.
"""Bounded specialist operations; the session primary owns task reasoning."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Protocol, runtime_checkable

from leapflow.domain.model_stream import ModelStreamEvent
from leapflow.domain.voice_turn import VOICE_UTTERANCE_KINDS, VoiceTranscript
from leapflow.llm.base import LLMChatResponse, NativeSpeechProvider
from leapflow.llm.services.conversation import _audio_event, _render_speech, bind_conversation
from leapflow.llm.services.protocol import ServiceError

if TYPE_CHECKING:
    from leapflow.llm.services.conversation import ConversationProvider
    from leapflow.perception.media_context import SceneAudioInput

logger = logging.getLogger(__name__)

_TRANSCRIPTION_PROMPT = (
    "Transcribe the supplied audio verbatim in its original language only when it contains intelligible speech. "
    "Preserve names, file paths, and corrections. In the text field return only the spoken words; "
    "do not answer the request, propose tools, or describe the scene. "
    "Classify the audio first: speech (intelligible words), non_speech_vocal (coughing, clearing the throat, "
    "sighing, humming, breathing, laughter), noise (keyboard, background, or environmental sounds), "
    "or silence_or_unintelligible (silence, noise only, or unintelligible audio). "
    "Put only the spoken words in text. Never put captions describing a sound or noise in text. "
    "Set speech_present true only for intelligible words and false otherwise, with an empty text unless "
    "utterance_kind is speech. Set addressed_to_assistant true when the speaker is talking to this assistant; "
    "when uncertain, set it true. Return one JSON object with utterance_kind, speech_present, "
    "addressed_to_assistant, and text; do not return anything else."
)
_PERCEPTION_SCHEMA = {
    "type": "object",
    "properties": {
        "utterance_kind": {"type": "string", "enum": [
            "speech", "non_speech_vocal", "noise", "silence_or_unintelligible"]},
        "speech_present": {"type": "boolean"},
        "addressed_to_assistant": {"type": "boolean"},
        "text": {"type": "string"},
    },
    "required": ["utterance_kind", "speech_present", "addressed_to_assistant", "text"],
    "additionalProperties": False,
}
_PERCEPTION_RESPONSE_FORMAT = {"type": "json_schema", "json_schema": {
    "name": "voice_perception", "strict": True, "schema": _PERCEPTION_SCHEMA}}


@dataclass(frozen=True)
class _Perception:
    utterance_kind: str
    speech_present: bool
    addressed_to_assistant: bool
    text: str
    confidence: float | None = None


_IGNORED_PERCEPTION = _Perception("silence_or_unintelligible", False, False, "")


def _parse_perception(content: str) -> _Perception:
    """Parse specialist perception; malformed or unstructured output never becomes speech."""
    text = content.strip()
    if not text:
        return _IGNORED_PERCEPTION
    if text in VOICE_UTTERANCE_KINDS:
        return _Perception(text, False, False, "")
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return _IGNORED_PERCEPTION
    try:
        payload = json.loads(text[start:end + 1])
    except (json.JSONDecodeError, ValueError):
        return _IGNORED_PERCEPTION
    if not isinstance(payload, dict):
        return _IGNORED_PERCEPTION
    kind = payload.get("utterance_kind")
    if not isinstance(kind, str) or kind not in VOICE_UTTERANCE_KINDS:
        return _IGNORED_PERCEPTION
    speech_present = payload.get("speech_present")
    addressed = payload.get("addressed_to_assistant")
    if type(speech_present) is not bool or type(addressed) is not bool:
        return _IGNORED_PERCEPTION
    raw_text = payload.get("text", "")
    if ("text" not in payload and kind == "speech") or not isinstance(raw_text, str):
        return _IGNORED_PERCEPTION
    confidence = payload.get("confidence")
    if confidence is not None and (isinstance(confidence, bool)
            or not isinstance(confidence, (int, float)) or not math.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0):
        return _IGNORED_PERCEPTION
    if kind != "speech":
        speech_present = False
    if not speech_present:
        raw_text = ""
    return _Perception(kind, speech_present, addressed, raw_text.strip(),
                       float(confidence) if confidence is not None else None)


@runtime_checkable
class VoiceSpecialist(Protocol):
    async def transcribe(self, audio: SceneAudioInput, event: ModelStreamEvent, *,
                         action_epoch: int, current: Callable[[], bool]) -> VoiceTranscript: ...
    async def synthesize(self, text: str, *, output_epoch: int,
                         current: Callable[[], bool]) -> ModelStreamEvent: ...


class ConversationalVoiceSpecialist:
    """Reuse one admitted conversational generation for transcription and speech."""

    def __init__(self, provider: ConversationProvider) -> None:
        self.provider = provider

    async def _authorize(self, current: Callable[[], bool]) -> None:
        provider = self.provider
        provider.handle.check_admission()
        if provider._closing or not current():
            raise ServiceError("Voice operation was superseded", code="model_capability_removed")
        if provider._authorize_remote is not None and not await provider._authorize_remote():
            raise ServiceError("Voice destination consent was withdrawn", code="permission_denied", category="security")
        provider.handle.check_admission()
        if not current():
            raise ServiceError("Voice operation was superseded", code="model_capability_removed")

    async def transcribe(self, audio: SceneAudioInput, event: ModelStreamEvent, *,
                         action_epoch: int, current: Callable[[], bool]) -> VoiceTranscript:
        await self._authorize(current)
        provider = self.provider
        messages = [
            {"role": "system", "content": _TRANSCRIPTION_PROMPT},
            {"role": "user", "content": [{"type": "input_audio", "input_audio": {
                "data": audio.data, "format": "wav"}}]},
        ]
        with bind_conversation(provider, current=current):
            response = await provider.handle.chat(messages, modalities=["text"], enable_thinking=False,
                                                  response_format=_PERCEPTION_RESPONSE_FORMAT)
        if not current():
            raise ServiceError("Transcript was superseded", code="model_capability_removed")
        from leapflow.skills.tool_call_parser import parse_tool_call

        unusable = (bool(response.tool_calls) or response.audio is not None
                    or not isinstance(response.content, str)
                    or not isinstance(response.finish_reason, str) or response.finish_reason not in {"stop", "end_turn"}
                    or parse_tool_call(response.content) is not None)
        if unusable:
            logger.info("Voice specialist output ignored (session=%s finish=%r tool_calls=%s audio=%s)",
                        provider.scope.session_id, response.finish_reason, bool(response.tool_calls),
                        response.audio is not None)
            perception = _IGNORED_PERCEPTION
        else:
            perception = _parse_perception(response.content)
        return VoiceTranscript(perception.text, event.utterance_id, event.revision,
            event.epoch, action_epoch, provider.scope, provider.handle.spec.service_id,
            provider.handle.generation, response.inference_call_id or "",
            utterance_kind=perception.utterance_kind, speech_present=perception.speech_present,
            addressed_to_assistant=perception.addressed_to_assistant, confidence=perception.confidence)

    async def synthesize(self, text: str, *, output_epoch: int,
                         current: Callable[[], bool]) -> ModelStreamEvent:
        await self._authorize(current)
        provider, handle = self.provider, self.provider.handle
        spec, generation = handle.spec, handle._generation
        if (not isinstance(text, str) or not text.strip() or spec.conversation is None
                or not spec.conversation.audio_output or spec.conversation.audio_output_mode != "speech"
                or not isinstance(generation.provider, NativeSpeechProvider)):
            raise ServiceError("Specialist cannot render the final text", code="model_capability_unavailable")
        if generation.admitted >= spec.limits.max_inflight + spec.limits.max_queue:
            raise ServiceError("Speech specialist is busy", code="model_busy", recoverable=True)

        async def invoke() -> ModelStreamEvent:
            async with generation.semaphore:
                await self._authorize(current)
                call_id = uuid.uuid4().hex
                response = LLMChatResponse(content=text, inference_call_id=call_id)
                with bind_conversation(provider, current=current):
                    if handle.conversation_transport is None:
                        response.audio = await _render_speech(handle, response, call_id)
                    else:
                        started = time.monotonic()
                        try:
                            response = await handle.conversation_transport.synthesize(text)
                        except asyncio.CancelledError:
                            handle._record_attempt(call_id, 0, started, status="cancelled")
                            raise
                        except ServiceError as error:
                            handle._record_attempt(call_id, 0, started, status="failed", error_type=error.failure.code)
                            raise
                        handle._record_attempt(call_id, 0, started, status="succeeded", response=response)
                await self._authorize(current)
                return _audio_event(response, epoch=output_epoch)

        generation.admitted += 1
        task = asyncio.create_task(invoke(), name="final-voice-synthesis")
        handle._tasks.add(task)
        try:
            return await asyncio.wait_for(task, spec.limits.deadline_s)
        except TimeoutError as exc:
            raise ServiceError("Speech deadline exhausted; the text answer remains available",
                               code="model_timeout", recoverable=True) from exc
        finally:
            handle._tasks.discard(task)
            generation.admitted -= 1
