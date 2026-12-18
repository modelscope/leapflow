# Copyright (c) Alibaba, Inc. and its affiliates.
"""Session-bound conversational selection on the existing model-service owner."""
from __future__ import annotations

import asyncio
import base64
import binascii
import json
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from typing import Any, AsyncIterator, Awaitable, Callable, Iterator, Mapping

from leapflow.domain.events import RecordScope
from leapflow.domain.model_stream import ModelCameraSession, ModelStreamEvent
from leapflow.llm.base import LLMChatResponse, LLMProvider, LLMResponseAudio, NativeSpeechProvider
from leapflow.llm.services.protocol import ConversationalServiceHandle, ServiceError, canonical
from leapflow.llm.services.telemetry import capture_inference


class ConversationTaskContract:
    """Inference proposes complete tools; only the ordinary engine may execute them."""

    task = "conversation"
    revision = "1"
    classification = "read_only"
    sensitive_input = True
    description = "Understand admitted conversational media and propose complete session tools"

    def schemas(self) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        return ({"type": "object", "properties": {"messages": {"type": "array"}}, "required": ["messages"]},
                {"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]})

    def validate_input(self, request: Mapping[str, Any]) -> None:
        if not isinstance(request.get("messages"), list):
            raise ValueError("Conversation requires a message list")

    def validate_result(self, request: Mapping[str, Any], result: Mapping[str, Any]) -> None:
        if not isinstance(result.get("content"), str):
            raise ValueError("Conversation requires text output")

    def evidence_references(self, request: Mapping[str, Any]) -> Mapping[str, str]:
        return {}


class ConversationProvider(LLMProvider):
    """Owned chat facade; never changes an engine's shared primary provider."""

    def __init__(self, handle: ConversationalServiceHandle, scope: RecordScope, *,
                 authorize_remote: Callable[[], Awaitable[bool]] | None = None) -> None:
        if handle.spec.conversation is None:
            raise ServiceError("Select a declared conversational capability", code="model_capability_unavailable")
        self.handle, self.scope = handle, scope
        self.cameras: ModelCameraSession | None = None
        self._camera_cleanup: Callable[[], Awaitable[None]] | None = None
        self._camera_release: Callable[[], None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._closing = False
        self._authorize_remote = authorize_remote
        self.model = handle.spec.model
        self.active_provider_name = handle.spec.provider
        self.context_length = (handle.spec.runtime.context_size if handle.spec.runtime else
                               handle.spec.conversation.context_length)

    async def achat(self, messages: list[dict[str, Any]], *, stream: bool = False,
                    enable_thinking: bool = False, on_chunk: Any = None, **options: Any) -> LLMChatResponse:
        self.handle.check_admission()
        if self._closing:
            raise ServiceError("Conversation is closing; wait for exact camera disposal", code="media_source_closed")
        binding = _binding.get()
        if binding is not None and binding.provider is self and not binding.current():
            raise ServiceError("Conversational instruction was superseded", code="model_capability_removed")
        if self._authorize_remote is not None:
            # Once per semantic request, never per captured chunk/frame. The real
            # orchestrator reuses scoped grants and observes explicit revocation.
            if not await self._authorize_remote():
                raise ServiceError("Conversational destination consent was withdrawn",
                                   code="permission_denied", category="security")
            self.handle.check_admission()
        scoped = binding is not None and binding.provider is self and binding.current()
        speech = scoped and binding.audio_sink is not None and self.handle.spec.conversation.audio_output
        if self.handle.spec.conversation.audio_output:
            options["modalities"] = ["text", "audio"] if speech else ["text"]
            if speech:
                options["audio"] = {"format": "pcm16", "voice": self.handle.spec.conversation.audio_voice}
            else:
                options.pop("audio", None)
        if self.cameras is not None:
            evidence = await self.cameras.prepare(current=lambda: not self._closing and (
                binding is None or binding.provider is not self or binding.current()))
            messages = [*messages, *evidence]
        result = await self.handle.chat(messages, enable_thinking=enable_thinking, **options)
        if self._closing or binding is not None and binding.provider is self and not binding.current():
            raise ServiceError("Conversational result was superseded; no further proposals may dispatch",
                               code="model_capability_removed")
        if result.audio is not None:
            if not speech:
                raise ServiceError("Unrequested native audio is not admitted", code="model_invalid_output")
            if binding.current():
                binding.audio_sink(_audio_event(result, epoch=binding.output_epoch))
        if on_chunk is not None and result.content:
            on_chunk(result.content)
        return result

    async def achat_stream(self, messages: list[dict[str, Any]], *, enable_thinking: bool = False,
                           **options: Any) -> AsyncIterator[str]:
        # Commit-based chat is intentionally not advertised as native model duplex.
        result = await self.achat(messages, enable_thinking=enable_thinking, **options)
        if result.tool_calls:
            raise ServiceError("Tool proposals require the engine's complete native-tool path",
                               code="model_invalid_output")
        if result.content:
            yield result.content

    async def aclose(self) -> None:
        self._closing = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._dispose())
        await asyncio.shield(self._close_task)

    async def _dispose(self) -> None:
        if self._camera_cleanup is not None:
            await self._camera_cleanup()
        await self.handle.aclose()
        if self._camera_release is not None:
            self._camera_release()

    async def refresh_status(self) -> None:
        """Observe only an existing media transport; never acquire or prepare cameras."""
        transport = getattr(self.handle, "conversation_transport", None)
        if not self._closing and transport is not None:
            await transport.refresh_status()

    def status(self) -> dict[str, Any]:
        return {"service_id": self.handle.spec.service_id, "generation": self.handle.generation,
                "model": self.model, "role": "fast_semantic", "scope": asdict(self.scope),
                "processing_location": self.handle.spec.processing_location,
                "native_duplex": False, "response_mode": "committed_chat",
                "audio_output": self.handle.spec.conversation.audio_output,
                "audio_output_mode": self.handle.spec.conversation.audio_output_mode,
                "audio_language": self.handle.spec.conversation.audio_language,
                "destination_consent": "scoped" if self._authorize_remote is not None else "local",
                "node_cameras": self.cameras.status() if self.cameras is not None else None,
                "media_transport": self.handle.conversation_transport.status()
                    if getattr(self.handle, "conversation_transport", None) is not None else None}


async def chat(handle: Any, messages: list[dict[str, Any]], options: dict[str, Any]) -> LLMChatResponse:
    """Bound complete chat on the handle's existing generation, semaphore and tasks."""
    handle.check_admission()
    spec, gen = handle.spec, handle._generation
    capabilities = spec.conversation
    if capabilities is None or spec.output != "conversation":
        raise ServiceError("Service does not declare conversational output", code="model_capability_unavailable")
    if not isinstance(messages, list) or any(not isinstance(item, dict) for item in messages):
        raise ServiceError("Conversation requires a message list", code="model_invalid_request")
    options = {**spec.declaration().get("request_options", {}), **options}
    options.pop("stream", None)
    thinking = options.pop("enable_thinking", False)
    if thinking and not capabilities.thinking:
        raise ServiceError("Thinking is unsupported by this conversational model", code="model_options_unsupported")
    options["enable_thinking"] = thinking
    output = options.setdefault("max_tokens", spec.limits.max_output_tokens)
    if type(output) is not int or not 0 < output <= spec.limits.max_output_tokens:
        raise ServiceError("Conversation exceeds its output token allowance", code="model_invalid_request")
    if options.get("tools") and not capabilities.tool_output:
        raise ServiceError("Conversation does not support tool proposals", code="model_capability_unavailable")
    modalities = options.get("modalities")
    if modalities is not None and (
        not isinstance(modalities, list) or not modalities
        or any(not isinstance(item, str) or item not in {"text", "audio"} for item in modalities)
        or len(set(modalities)) != len(modalities)
    ):
        raise ServiceError("Conversation output modalities must be a nonempty unique text/audio list",
                           code="model_invalid_request")
    audio_requested = modalities is not None and "audio" in modalities
    if audio_requested and not capabilities.audio_output:
        raise ServiceError("Conversation does not declare native speech output", code="model_capability_unavailable")
    render = audio_requested and capabilities.audio_output_mode == "speech" and handle.conversation_transport is None
    if render and not isinstance(gen.provider, NativeSpeechProvider):
        raise ServiceError("Provider has no same-model speech renderer", code="model_capability_unavailable")
    if (_validate_media(messages, capabilities) > spec.media.max_images
            or len(canonical({"messages": messages, **options}).encode()) > spec.limits.max_request_bytes):
        raise ServiceError("Conversation exceeds its request media/byte allowance", code="model_invalid_request")
    if gen.admitted >= spec.limits.max_inflight + spec.limits.max_queue:
        raise ServiceError("Conversational model busy; replace pending input", code="model_busy", recoverable=True)

    async def invoke() -> LLMChatResponse:
        async with gen.semaphore:
            call_id = uuid.uuid4().hex
            _check_current(handle)
            wire_options = dict(options)
            if capabilities.audio_output_mode == "speech" and handle.conversation_transport is None:
                # Keep all audiovisual evidence and tools in the semantic request.
                # Rendering speaks its exact final text through the same model.
                wire_options.pop("modalities", None)
                wire_options.pop("audio", None)
            with capture_inference(provider_accounting=False):
                response = await handle._call(messages, wire_options, call_id)
            # The owner accounts transmissions; the engine deduplicates by this identity.
            response.inference_call_id = call_id
            if response.tool_calls:
                if not capabilities.tool_output or response.finish_reason in {"length", "content_filter"}:
                    raise ServiceError("Incomplete/unsupported tool proposals are not executable", code="model_invalid_output")
                for call in response.tool_calls:
                    try:
                        arguments = json.loads(call.raw_arguments) if call.raw_arguments is not None else call.arguments
                    except (TypeError, ValueError) as exc:
                        raise ServiceError("Partial tool arguments cannot dispatch", code="model_invalid_output") from exc
                    if not call.id or not call.name or not isinstance(arguments, dict) or arguments != call.arguments:
                        raise ServiceError("Complete tool identity and object arguments required", code="model_invalid_output")
            if render and not response.tool_calls:
                _check_current(handle)
                if response.audio is not None or not response.content.strip():
                    raise ServiceError("Same-model speech requires a complete text decision", code="model_invalid_output")
                response.audio = await _render_speech(handle, response, call_id)
                _check_current(handle)
            if response.audio is not None:
                if not capabilities.audio_output:
                    raise ServiceError("Undeclared native audio output", code="model_invalid_output")
                _audio_event(response, epoch=0)
            elif audio_requested and not response.tool_calls:
                # A complete tool proposal may precede speech on the next round.
                # A text-only final does not satisfy an explicitly requested voice reply.
                raise ServiceError("Endpoint omitted requested native speech; verify its audiovisual speech interface "
                                   "or explicitly mute this session for text-only interaction",
                                   code="model_capability_unavailable")
            handle.check_admission()
            return response

    gen.admitted += 1
    task = asyncio.create_task(invoke())
    handle._tasks.add(task)
    try:
        return await asyncio.wait_for(task, spec.limits.deadline_s)
    except TimeoutError as exc:
        raise ServiceError("Conversational model deadline exhausted", code="model_timeout", recoverable=True) from exc
    finally:
        handle._tasks.discard(task)
        gen.admitted -= 1


def _validate_media(messages: list[dict[str, Any]], capabilities: Any) -> int:
    """Admit declared input modalities independently of output rendering."""
    images = 0
    for message in messages:
        content = message.get("content")
        for part in content if isinstance(content, list) else ():
            if not isinstance(part, dict):
                raise ServiceError("Invalid conversational content", code="model_invalid_request")
            kind = part.get("type")
            if kind == "input_audio" and not capabilities.audio_input:
                raise ServiceError("Conversation does not accept audio", code="model_capability_unavailable")
            if kind == "image_url":
                images += 1
                if not capabilities.image_input:
                    raise ServiceError("Conversation does not accept images", code="model_capability_unavailable")
            if kind not in {"text", "input_audio", "image_url"}:
                raise ServiceError("Undeclared conversational modality", code="model_capability_unavailable")
    return images


def _check_current(handle: Any) -> None:
    handle.check_admission()
    binding = _binding.get()
    if binding is not None and binding.provider.handle is handle and (
        binding.provider._closing or not binding.current()
    ):
        raise ServiceError("Conversational decision was superseded", code="model_capability_removed")


async def _render_speech(handle: Any, response: LLMChatResponse, call_id: str) -> LLMResponseAudio:
    """One same-origin rendering under the semantic task's semaphore and deadline."""
    from leapflow.llm.services.runtime import _provider_failure

    limits = handle.spec.limits
    language = handle.spec.conversation.audio_language
    body = {"model": handle.spec.model, "input": response.content,
            "voice": handle.spec.conversation.audio_voice, "response_format": "pcm"}
    if language:
        body["lang"] = language
    if len(canonical(body).encode()) > limits.max_request_bytes:
        raise ServiceError("Speech input exceeds the request allowance", code="model_invalid_request")
    # Reserve exact JSON metadata at the renderer's maximum rate precision.
    # Base64 grows in four-byte groups and PCM16 requires complete samples.
    empty = {**asdict(response), "audio": asdict(LLMResponseAudio("", 192000, 1))}
    encoded_allowance = limits.max_response_bytes - len(canonical(empty).encode())
    remaining = max(0, encoded_allowance // 4 * 3) // 2 * 2
    started = time.monotonic()
    try:
        options = {"language": language} if language else {}
        audio = await handle._generation.provider.render_speech(response.content,
            voice=handle.spec.conversation.audio_voice, max_bytes=remaining, **options)
    except asyncio.CancelledError:
        handle._record_attempt(call_id + ":speech", 0, started, status="cancelled")
        raise
    except Exception as exc:
        handle._record_attempt(call_id + ":speech", 0, started, status="failed", error_type=type(exc).__name__)
        failure = _provider_failure(exc, handle.spec.service_id)
        if failure is None:
            raise
        raise failure from exc
    handle._record_attempt(call_id + ":speech", 0, started, status="returned")
    if len(canonical({**asdict(response), "audio": asdict(audio)}).encode()) > limits.max_response_bytes:
        raise ServiceError("Combined speech response exceeds its allowance", code="model_invalid_output")
    return audio


def _audio_event(response: LLMChatResponse, *, epoch: int) -> ModelStreamEvent:
    audio = response.audio
    try:
        if (audio is None or not isinstance(audio.data, str)
                or type(audio.sample_rate) is not int or audio.sample_rate <= 0
                or type(audio.channels) is not int or audio.channels <= 0):
            raise ValueError("Invalid native audio metadata")
        payload = base64.b64decode(audio.data, validate=True)
        if not payload or len(payload) % (audio.channels * 2):
            raise ValueError("Invalid native PCM16")
    except (ValueError, binascii.Error) as exc:
        raise ServiceError("Invalid native PCM16 output", code="model_invalid_output") from exc
    return ModelStreamEvent("audio", epoch, response.inference_call_id, payload=payload,
                            sample_rate=audio.sample_rate, channels=audio.channels)


@dataclass(frozen=True)
class _ConversationBinding:
    provider: ConversationProvider
    current: Callable[[], bool]
    audio_sink: Callable[[ModelStreamEvent], None] | None = None
    output_epoch: int = 0


_binding: ContextVar[_ConversationBinding | None] = ContextVar("session_conversation", default=None)


@contextmanager
def bind_conversation(provider: ConversationProvider, *, current: Callable[[], bool],
                      audio_sink: Callable[[ModelStreamEvent], None] | None = None,
                      output_epoch: int = 0) -> Iterator[None]:
    provider.handle.check_admission()
    token = _binding.set(_ConversationBinding(provider, current, audio_sink, output_epoch))
    try:
        yield
    finally:
        _binding.reset(token)


def bound_conversation(scope: RecordScope) -> ConversationProvider | None:
    """Different callers never inherit selection; stale same-caller requests refuse."""
    binding = _binding.get()
    if binding is None or binding.provider.scope != scope:
        return None
    if not binding.current():
        raise ServiceError("Conversational instruction was superseded; no further proposals may dispatch",
                           code="model_capability_removed")
    binding.provider.handle.check_admission()
    return binding.provider
