# Copyright (c) Alibaba, Inc. and its affiliates.
"""Bounded specialist operations; the session primary owns task reasoning."""
from __future__ import annotations

import asyncio
import time
import uuid
from typing import TYPE_CHECKING, Callable, Protocol, runtime_checkable

from leapflow.domain.model_stream import ModelStreamEvent
from leapflow.domain.voice_turn import VoiceTranscript
from leapflow.llm.base import LLMChatResponse, NativeSpeechProvider
from leapflow.llm.services.conversation import _audio_event, _render_speech, bind_conversation
from leapflow.llm.services.protocol import ServiceError

if TYPE_CHECKING:
    from leapflow.llm.services.conversation import ConversationProvider
    from leapflow.perception.media_context import SceneAudioInput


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
            {"role": "system", "content": (
                "Transcribe the supplied audio verbatim in its original language. "
                "Preserve names, file paths, and corrections. Return only the spoken words; "
                "do not answer the request, propose tools, or describe the scene. "
                "Return empty text when there is no intelligible speech.")},
            {"role": "user", "content": [{"type": "input_audio", "input_audio": {
                "data": audio.data, "format": "wav"}}]},
        ]
        with bind_conversation(provider, current=current):
            response = await provider.handle.chat(messages, modalities=["text"], enable_thinking=False)
        if not current():
            raise ServiceError("Transcript was superseded", code="model_capability_removed")
        from leapflow.skills.tool_call_parser import parse_tool_call

        if (response.tool_calls or response.audio is not None or not isinstance(response.content, str)
                or not isinstance(response.finish_reason, str) or response.finish_reason not in {"stop", "end_turn"}
                or parse_tool_call(response.content) is not None):
            raise ServiceError("Specialist did not return a complete transcript", code="model_invalid_output")
        return VoiceTranscript(response.content.strip(), event.utterance_id, event.revision,
            event.epoch, action_epoch, provider.scope, provider.handle.spec.service_id,
            provider.handle.generation, response.inference_call_id or "")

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
