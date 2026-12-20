# Copyright (c) Alibaba, Inc. and its affiliates.
"""Local plugin attachments into named daemon sessions; no media on JSON Lines."""
from __future__ import annotations

import asyncio
import logging
from contextlib import aclosing
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable

from leapflow.daemon.protocol import StreamChunk
from leapflow.domain.events import RecordNoiseGate, RecordScope
from leapflow.domain.media_stream import (
    AudioDuplexProcessor, AudioPlayback, AudioReferencePlayback, MediaFormat,
    MediaReference, MediaSource, MediaStreamConfig,
)
from leapflow.domain.model_stream import ModelStreamEvent
from leapflow.domain.voice_turn import VOICE_IGNORE_LABELS, VoiceTranscript, bind_voice
from leapflow.llm.services.composition import (
    _acquire_context_source, compose_model_camera_factory as compose_model_camera_factory,
)
from leapflow.engine.session.realtime import RealtimeSession, RealtimeTurnInterrupted
from leapflow.llm.services.protocol import ServiceError
from leapflow.llm.services.conversation import ConversationProvider
from leapflow.llm.services.speech_plan import SpeechPrefixPlanner
from leapflow.llm.services.voice import ConversationalVoiceSpecialist
from leapflow.perception.media_stream import SessionMediaStore
from leapflow.perception.media_context import SessionMediaContext
from leapflow.layout import workspace_id_for_path

logger = logging.getLogger(__name__)


class DaemonRealtimeTurns:
    """Relay the normal turn stream, including its ordinary routed approvals."""

    def __init__(self, service: Any, scope: RecordScope, workspace: Path,
                 deliver: Callable[[StreamChunk], Awaitable[None]],
                 hold: Callable[[RecordScope], Awaitable[bool]], *,
                 engine: Any, scene: SessionMediaContext, model: ConversationProvider | None = None) -> None:
        self.service, self.scope, self.workspace = service, scope, workspace
        self.deliver, self._hold = deliver, hold
        self.engine, self.scene, self.model = engine, scene, model
        # Engines are shallow clones; registration must not mutate the template's map.
        engine._volatile_context_providers = dict(engine._volatile_context_providers)
        engine.register_volatile_context_provider(scene)
        self._closed = False

    def select_observations(self, at: float) -> tuple[MediaReference, ...]:
        return self.scene.select(at)

    async def respond_observed(self, text: str, *, request_id: str, action_epoch: int,
                               at: float, references: tuple[MediaReference, ...]) -> str:
        inputs = await self.scene.prepare(references)
        if self._closed:
            raise ServiceError("Realtime context is closed", code="media_source_closed")
        with self.scene.bind(at=at, epoch=action_epoch, inputs=inputs):
            return await self.respond(text, request_id=request_id, action_epoch=action_epoch)

    async def respond_audio(self, event: ModelStreamEvent, *, request_id: str, action_epoch: int,
                            at: float, references: tuple[MediaReference, ...]) -> str:
        from dataclasses import asdict
        from leapflow.llm.services.telemetry import InferenceCapture, use_inference_capture

        if self.model is None:
            raise ServiceError("Audio input requires a transcription specialist", code="media_capability_unavailable")
        audio = self.scene.prepare_audio(event.payload, sample_rate=event.sample_rate, channels=event.channels)
        capture = InferenceCapture(scope=self.scope, sink=self.engine._usage_tracker)
        try:
            with use_inference_capture(capture):
                transcript = await ConversationalVoiceSpecialist(self.model).transcribe(audio, event,
                    action_epoch=action_epoch, current=lambda: self._current(action_epoch))
        except ServiceError as error:
            if error.failure.code != "model_invalid_output":
                raise
            logger.info("Voice specialist output ignored (session=%s code=%s)",
                        self.scope.session_id, error.failure.code)
            transcript = VoiceTranscript("", event.utterance_id, event.revision, event.epoch,
                action_epoch, self.scope, self.model.handle.spec.service_id,
                self.model.handle.generation, "", utterance_kind="silence_or_unintelligible",
                speech_present=False, addressed_to_assistant=False)
        await self.engine._learning_bridge._retain_primary_capture(capture)
        if not self._current(action_epoch):
            raise asyncio.CancelledError
        refusal = transcript.admission_refusal
        if refusal:
            await self._notify_input_ignored(transcript, refusal, request_id=request_id)
            return ""
        if len(transcript.text.encode()) > self.scene.store.config.max_text_bytes:
            raise ServiceError("Transcript exceeds the session budget", code="model_stream_budget")
        metadata = asdict(transcript)
        metadata.pop("text")
        receipt = await self.scene.store.port.admit_record("media.utterance.revised", {
            **metadata, "event_class": "record", "committed": True}, scope=self.scope,
            dedup_key=f"{event.utterance_id}:{event.revision}", noise_gate=self.scene.store.noise_gate)
        if not self._current(action_epoch):
            raise asyncio.CancelledError
        if not receipt.admitted or receipt.scope != self.scope:
            raise ServiceError("Transcript admission refused", code="media_admission_refused")
        await self.notify(ModelStreamEvent("transcript", event.epoch, event.utterance_id,
                                          event.revision, transcript.text, committed=True))
        return await self._respond_voice(transcript, request_id=request_id, at=at, references=references)

    async def _notify_input_ignored(self, transcript: VoiceTranscript, reason: str,
                                    *, request_id: str) -> None:
        label = VOICE_IGNORE_LABELS.get(reason, "non-speech input")
        logger.info("Voice input ignored (session=%s reason=%s kind=%s)",
                    self.scope.session_id, reason, transcript.utterance_kind)
        await self.deliver(StreamChunk(request_id,
            f"Voice input ignored ({label}); no turn started.", event_type="status", metadata={
                "session_id": self.scope.session_id, "realtime_input_ignored": True,
                "ignore_reason": reason, "utterance_id": transcript.utterance_id,
                "revision": transcript.revision, "utterance_kind": transcript.utterance_kind,
                "speech_present": transcript.speech_present,
                "addressed_to_assistant": transcript.addressed_to_assistant,
                "confidence": transcript.confidence, "action_epoch": transcript.action_epoch,
                "realtime": self.service._realtime_status(self.scope.session_id)}))

    async def respond_transcript(self, event: ModelStreamEvent, *, request_id: str,
                                 action_epoch: int, at: float,
                                 references: tuple[MediaReference, ...]) -> str:
        attachment = self.service._session_registry.get(self.scope.session_id).realtime
        from leapflow.domain.model_stream import ModelStreamStatus

        status = attachment.asr.status() if isinstance(attachment.asr, ModelStreamStatus) else {}
        transcript = VoiceTranscript(event.text, event.utterance_id, event.revision, event.epoch,
            action_epoch, self.scope, str(status.get("service_id", "")),
            int(status.get("generation", 0)), event.attempt_id, event.language or None)
        if event.attempt_id:
            from leapflow.llm.services.telemetry import (
                InferenceAttempt, InferenceCapture, freeze_usage, record_attempt, use_inference_capture,
            )

            capture = InferenceCapture(scope=self.scope, sink=self.engine._usage_tracker)
            spec = attachment.asr.spec
            with use_inference_capture(capture):
                record_attempt(InferenceAttempt(event.attempt_id, event.attempt_id, "specialist",
                    spec.provider, spec.model, "returned", event.elapsed_ms,
                    usage_json=freeze_usage({"completion_tokens": event.usage_tokens}),
                    service_id=spec.service_id, generation=attachment.asr.generation, scope=self.scope,
                    accounting_level="call_boundary"))
            await self.engine._learning_bridge._retain_primary_capture(capture)
        return await self._respond_voice(transcript, request_id=request_id, at=at, references=references)

    async def _respond_voice(self, transcript: VoiceTranscript, *, request_id: str, at: float,
                             references: tuple[MediaReference, ...]) -> str:
        epoch = transcript.action_epoch
        if not self._current(epoch):
            raise asyncio.CancelledError
        inputs = await self.scene.prepare(references)
        with bind_voice(transcript, current=lambda: self._current(epoch)), self.scene.bind(
                at=at, epoch=epoch, inputs=inputs):
            return await self.respond(transcript.text, request_id=request_id, action_epoch=epoch)

    def model_status(self) -> dict[str, Any]:
        primary = self.engine._llm
        result = self.model.status() if self.model is not None else {}
        primary_identity = {"model": getattr(primary, "model", ""),
            "provider": getattr(primary, "active_provider_name", type(primary).__name__)}
        context = self.service._session_registry.get(self.scope.session_id)
        attachment = context.realtime if context is not None else None
        from leapflow.domain.model_stream import ModelStreamStatus

        transcription = (attachment.asr.status() if attachment is not None
            and isinstance(attachment.asr, ModelStreamStatus) else result or None)
        synthesis = (attachment.tts.status() if attachment is not None
            and isinstance(attachment.tts, ModelStreamStatus) else
            result if attachment is not None and attachment._native_audio else None)
        return {**result, "role": "specialist", "primary": primary_identity, "roles": {
            "primary": primary_identity, "transcription": transcription,
            "perception": {"mode": "on_demand_model_query", "service_id": None},
            "synthesis": synthesis}}

    async def refresh_model_status(self) -> None:
        if not self._closed and self.model is not None:
            await self.model.refresh_status()

    def _current(self, epoch: int) -> bool:
        registry = self.service._session_registry
        context = registry.get(self.scope.session_id) if registry is not None else None
        attachment = context.realtime if context is not None else None
        return (not self._closed and attachment is not None and attachment.turns is self
                and not attachment.status()["closed"] and attachment.action_epoch == epoch)

    async def aclose(self) -> None:
        self._closed = True
        providers = self.engine._volatile_context_providers
        if providers.get(self.scene.provider_id) is self.scene:
            providers.pop(self.scene.provider_id)
        try:
            await self.scene.aclose()
        finally:
            if self.model is not None:
                await self.model.aclose()

    async def report_failure(self, error: ServiceError, *, action_epoch: int, effects_possible: bool) -> None:
        from leapflow.engine.recovery import FailureEnvelope, SideEffectState, create_audit_entry
        from leapflow.engine.recovery.failure_envelope import FailureContext, FailureSource

        from dataclasses import replace

        envelope = FailureEnvelope.from_service_failure(error.failure, message=str(error),
            source=FailureSource.SYSTEM, context=FailureContext(session_id=self.scope.session_id))
        if effects_possible and envelope.side_effect_state is SideEffectState.NONE:
            envelope = replace(envelope, side_effect_state=SideEffectState.UNKNOWN)
        coordinator = self.engine._recovery_coordinator
        decision = coordinator.evaluate(envelope)
        self.engine._audit_sink.record(create_audit_entry(envelope, decision, coordinator.budget,
                                                          session_id=self.scope.session_id))
        interaction = decision.interaction
        await self.deliver(StreamChunk("", str(error), event_type="error", metadata={
            "session_id": self.scope.session_id, "action_epoch": action_epoch,
            "failure": error.failure.to_dict(), "side_effect_state": envelope.side_effect_state.value,
            "recovery_action": decision.action.value,
            "interaction_request": interaction.to_json() if interaction else None,
            "realtime": self.service._realtime_status(self.scope.session_id)}))

    async def respond(self, text: str, *, request_id: str, action_epoch: int) -> str:
        attachment = self.service._session_registry.get(self.scope.session_id).realtime
        output_epoch = attachment.status()["output_epoch"]
        final = await self._respond(text, request_id=request_id, action_epoch=action_epoch)
        if (final and self.model is not None and attachment._native_audio
                and not attachment.status()["muted"]):
            def current() -> bool:
                return (self._current(action_epoch) and not attachment.status()["muted"]
                        and attachment.status()["output_epoch"] == output_epoch)
            if current():
                await self._speak_native(attachment, final, request_id=request_id,
                    action_epoch=action_epoch, output_epoch=output_epoch, current=current)
        return final

    async def _speak_native(self, attachment: RealtimeSession, final: str, *, request_id: str,
                            action_epoch: int, output_epoch: int,
                            current: Callable[[], bool]) -> None:
        """Synthesize a semantically bounded prefix in sentence chunks pipelined with playback."""
        config = attachment.store.config
        assert self.model is not None
        planner = SpeechPrefixPlanner(final, budget_s=config.speech_budget_s,
                                      max_chars=config.speech_max_chars)
        specialist = ConversationalVoiceSpecialist(self.model)
        try:
            while current() and not attachment.has_pending_input() and not planner.done:
                chunk = planner.next_chunk()
                if chunk is None:
                    break
                event = await specialist.synthesize(
                    chunk, output_epoch=output_epoch, current=current)
                duration = len(event.payload) / (event.sample_rate * event.channels * 2)
                if not planner.accept(duration):
                    break
                if not await attachment.accept_speech_chunk(event, action_epoch=action_epoch):
                    break
        except ServiceError as error:
            if not self._current(action_epoch):
                raise asyncio.CancelledError from error
            attachment._audio_failure = error
            await self.deliver(StreamChunk(request_id,
                "Speech output failed; the completed text answer remains available.",
                event_type="status", metadata={"session_id": self.scope.session_id,
                    "action_epoch": action_epoch, "failure": error.failure.to_dict(),
                    "realtime": attachment.status()}))
            return
        if current() and not attachment.has_pending_input() and planner.truncated:
            await self.deliver(StreamChunk(request_id,
                "Voice spoke the leading part only; the complete answer is on screen.",
                event_type="status", metadata={"session_id": self.scope.session_id,
                    "action_epoch": action_epoch, "realtime_speech_truncated": True,
                    "realtime": attachment.status()}))

    async def _respond(self, text: str, *, request_id: str, action_epoch: int) -> str:
        final = ""
        async with aclosing(self.service.engine_chat(text, request_id=request_id,
                session_id=self.scope.session_id, workspace_root=str(self.workspace))) as events:
            async for chunk in events:
                if not self._current(action_epoch):
                    raise asyncio.CancelledError
                if chunk.content and chunk.event_type in {"chunk", "final"}:
                    attachment = self.service._session_registry.get(self.scope.session_id).realtime
                    attachment.observe_output("first_text_ms", request_id=request_id, action_epoch=action_epoch)
                metadata = {**(chunk.metadata or {}), "session_id": self.scope.session_id,
                            "action_epoch": action_epoch,
                            "realtime": self.service._realtime_status(self.scope.session_id)}
                await self.deliver(StreamChunk(chunk.request_id, chunk.content, chunk.done, chunk.event_type, metadata))
                if chunk.event_type == "final":
                    final = chunk.content
                elif chunk.event_type == "error":
                    # The engine already delivered its structured recovery decision.
                    # Never replay the turn or render its error as a speech answer.
                    return ""
        return final

    async def cancel(self, request_id: str) -> None:
        await self.service.engine_cancel(request_id=request_id)

    async def hold(self) -> bool:
        return await self._hold(self.scope)

    async def notify(self, event: ModelStreamEvent | RealtimeTurnInterrupted) -> None:
        if isinstance(event, RealtimeTurnInterrupted):
            messages = {
                "media_gap": "Voice turn interrupted because microphone audio was lost.",
                "barge_in": "Voice turn interrupted by new speech.",
                "user": "Voice turn interrupted at your request.",
            }
            realtime = self.service._realtime_status(self.scope.session_id)
            await self.deliver(StreamChunk(event.request_id,
                messages[event.reason] + " Owned hold verified; completed actions were not undone. "
                "Tell me how to continue; check any uncertain action before repeating it.",
                event_type="status", metadata={
                    "session_id": self.scope.session_id, "realtime_turn_terminal": "interrupted",
                    "interruption_reason": event.reason, "interrupted_action_epoch": event.action_epoch,
                    "action_epoch": realtime["action_epoch"], "realtime": realtime}))
            return
        if event.kind == "state":
            await self.deliver(StreamChunk("", "", event_type="status", metadata={
                "session_id": self.scope.session_id,
                "realtime": self.service._realtime_status(self.scope.session_id)}))
            return
        await self.deliver(StreamChunk("", event.text, event_type="status", metadata={
            "session_id": self.scope.session_id, "realtime_transcript": event.kind == "transcript",
            "utterance_id": event.utterance_id, "revision": event.revision, "committed": event.committed}))


def _conversation_authorizer(service: Any, service_id: str, session_id: str,
                             workspace: Path) -> Callable[[], Awaitable[bool]] | None:
    """Reuse model destination consent, bound to the exact caller and declaration."""
    from urllib.parse import urlsplit
    from leapflow.llm.services.config import is_loopback
    from leapflow.security.grants import ApprovalScope
    from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context
    from leapflow.tools.model_tools import authorize_endpoint

    owner = service.context.model_services
    spec = owner._specs.get(service_id)
    if spec is None or spec.processing_location == "unknown":
        raise ServiceError("Declare the conversational model's actual processing location",
                           code="media_capability_unavailable")
    destination = spec.media_endpoint.url if spec.media_endpoint and spec.media_endpoint.mode == "connect" else spec.base_url
    loopback = is_loopback(urlsplit(destination).hostname or "")
    if loopback and spec.processing_location == "local":
        return None
    if not spec.allow_remote or not loopback and not spec.auth_ref:
        raise ServiceError("Remote conversational media requires allow_remote and an authenticated endpoint",
                           code="media_capability_unavailable")

    def current() -> None:
        if (service.context.model_services is not owner or owner._closed
                or owner._specs.get(service_id) != spec or not spec.enabled):
            raise ServiceError("Conversational destination changed; close and re-admit explicitly",
                               code="model_capability_removed")

    approved_once = False
    approval_lock = asyncio.Lock()

    async def authorize() -> bool:
        nonlocal approved_once
        current()
        if approved_once:
            return True
        async with approval_lock:
            current()
            if approved_once:
                return True
            token = set_tool_context(ToolExecutionContext.from_strings(
                workspace_root=str(workspace), session_id=session_id,
                orchestrator=getattr(service.context, "_approval_orchestrator", None)))
            try:
                decision = await authorize_endpoint(spec, None, sensitive=True, check_admission=current)
            finally:
                reset_tool_context(token)
            # An explicit one-shot consent belongs to this attachment and its
            # exact caller/destination; semantic rounds within the same
            # attachment reuse it without re-asking. Reusable grants stay with
            # the orchestrator so revocation continues to take effect.
            if (getattr(decision, "approved", False)
                    and getattr(decision, "user_consent", False)
                    and getattr(decision, "scope", "") == ApprovalScope.ONCE.value):
                approved_once = True
            return True

    return authorize


def _validate_realtime_models(config: MediaStreamConfig, owner: Any, playback: AudioPlayback | None) -> bool:
    if not config.enabled or not (config.conversation_service or config.asr_service):
        raise ServiceError("Configure a conversational model or compatibility ASR service; realtime.stream must be enabled",
                           code="media_capability_unavailable")
    if not config.muted and not isinstance(playback, AudioPlayback):
        raise ServiceError("Unmuted interaction requires owned playback", code="media_capability_unavailable")
    native_audio = False
    if config.conversation_service:
        entries = owner.describe(config.conversation_service)["services"]
        if (not entries or not entries[0]["usable"] or not entries[0].get("conversation", {}).get("audio_input")):
            raise ServiceError("Select an admitted audio conversational model", code="media_capability_unavailable")
        native_audio = bool(entries[0]["conversation"].get("audio_output", False) and not config.tts_service)
    if not config.muted and not native_audio and not config.tts_service:
        raise ServiceError("Select native conversational audio or configured compatibility TTS",
                           code="media_capability_unavailable")
    tasks = ([(config.asr_service, "asr")] if config.asr_service else [])
    if not config.muted and not native_audio:
        tasks.append((config.tts_service, "tts"))
    for name, task in tasks:
        entries = owner.describe(name)["services"]
        if (not entries or not entries[0]["usable"] or entries[0]["stream"] is None
                or entries[0]["task"] != task or entries[0]["processing_location"] != "local"):
            raise ServiceError("Portable attachment requires configured local ASR/TTS tasks", code="media_capability_unavailable")
    return native_audio


async def _prepare_host_processor(config: MediaStreamConfig, format: MediaFormat,
                                  playback: AudioPlayback | None,
                                  processor: AudioDuplexProcessor | None, *,
                                  retain: Callable[[AudioDuplexProcessor], None] | None = None) -> AudioDuplexProcessor:
    from leapflow.hardware.audio_processing import WebRTCAudioProcessor
    from leapflow.hardware.transport import TransportError

    if processor is not None and not isinstance(processor, AudioDuplexProcessor):
        raise ServiceError("Supply a complete owned host audio processor", code="media_invalid_attachment")
    try:
        if processor is None:
            processor = await asyncio.wait_for(WebRTCAudioProcessor.create(config, format),
                                               config.operation_timeout_s)
        if retain is not None:
            retain(processor)
        if processor.status()["available"] and playback is not None:
            if not isinstance(playback, AudioReferencePlayback):
                raise ServiceError("Host DSP requires playback with a paced reverse-reference port",
                                   code="media_capability_unavailable")
            playback.bind_processor(processor)
        return processor
    except BaseException as exc:
        if processor is not None:
            await processor.aclose()
        if isinstance(exc, TransportError):
            raise ServiceError(str(exc), code=exc.failure_code) from exc
        raise


async def _acquire_realtime_models(attachment: RealtimeSession, ctx: Any, config: MediaStreamConfig,
                                   format: MediaFormat, authorize_model: Any) -> None:
    """Publish each returned resource on the session before the next acquisition."""
    scope = attachment.store.scope
    await _prepare_host_processor(config, format, attachment.playback, attachment.processor,
        retain=lambda processor: setattr(attachment, "processor", processor))
    if config.conversation_service:
        from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context

        token = set_tool_context(ToolExecutionContext.from_strings(
            workspace_root=str(attachment.turns.workspace), session_id=scope.session_id,
            orchestrator=ctx._approval_orchestrator))
        try:
            attachment.turns.model = await ctx.model_services.acquire_conversation(config.conversation_service,
                scope=scope, authorize_remote=authorize_model, camera_sources=config.node_cameras)
        finally:
            reset_tool_context(token)
        attachment.turns.scene.local_processing = attachment.turns.model.handle.spec.processing_location == "local"
        attachment.turns.scene.processing_admitted = attachment.turns.scene.local_processing or authorize_model is not None
    if config.asr_service:
        attachment.asr = await ctx.model_services.acquire_stream(config.asr_service, scope=scope,
                                                                resolver=attachment.store)
    if not config.muted and not attachment._native_audio:
        attachment.tts = await ctx.model_services.acquire_stream(config.tts_service, scope=scope)


async def attach_realtime(service: Any, *, session_id: str, workspace_root: str,
                          source: str, channel: str, format: MediaFormat,
                          noise_gate: RecordNoiseGate,
                          deliver: Callable[[StreamChunk], Awaitable[None]],
                          hold: Callable[[RecordScope], Awaitable[bool]],
                          playback: AudioPlayback | None = None,
                          processor: AudioDuplexProcessor | None = None,
                          source_factory: Callable[[], Awaitable[MediaSource]] | None = None) -> RealtimeSession:
    """Admit before an injected local producer opens/feeds a microphone.

    This is an in-process plugin data-plane API, not an RPC accepting raw media or
    arbitrary caller-selected scope. The producer uses ``attachment.store`` and
    ``attachment.audio.stream_id`` after admission; it owns its capture lifetime.
    Conversational audio may use a declared authenticated model endpoint after
    existing destination consent. Remote capture and ASR/TTS remain separate adapters.
    """
    from leapflow.daemon.service import _consent_for_observation

    if not session_id or not workspace_root or format.modality != "audio":
        raise ServiceError("Name the caller's session, workspace and audio format", code="media_invalid_attachment")
    ctx = service.context
    config = MediaStreamConfig.from_json(ctx.settings.realtime_stream)
    owner = ctx.model_services
    native_audio = _validate_realtime_models(config, owner, playback)
    context = await service._ensure_session_registry(ctx.engine).acquire(session_id, workspace_root)
    if context.realtime is not None and not context.realtime.replaceable:
        raise ServiceError("This session still owns an attachment; wait for disposal or reconcile its cleanup failure",
                           code="media_busy")
    # Reserve on the exact session; asynchronous consent/factory construction may yield.
    if getattr(context, "_realtime_opening", False):
        raise ServiceError("This session is already admitting an attachment", code="media_busy")
    context._realtime_opening = True
    store = None
    attachment = None
    try:
        authorize_model = (_conversation_authorizer(service, config.conversation_service, session_id,
                            context.workspace_root) if config.conversation_service else None)
        declaration = ctx._hardware_registry.context(source)
        refusal = await _consent_for_observation(ctx, ctx._hardware_registry, source, channel, session_id=session_id)
        if refusal is not None:
            raise ServiceError(refusal["error"], code=refusal["code"])
        if ctx._hardware_registry.context(source) != declaration:
            raise ServiceError("Source declaration changed during consent; re-admit it", code="media_source_changed")
        scope = RecordScope(ctx.settings.profile, workspace_id_for_path(context.workspace_root), session_id)
        store = SessionMediaStore(scope, ctx.event_bus, noise_gate, config)
        stream = await store.open_stream(source, channel, format)
        audio = store.subscribe(stream, scope=scope)
        scene = SessionMediaContext(store,
            local_processing=context.engine._settings.llm_processing_location == "local",
            remote_processing_admitted=bool(config.conversation_service and authorize_model is not None))
        turns = DaemonRealtimeTurns(service, scope, context.workspace_root, deliver, hold,
                                    engine=context.engine, scene=scene)
        attachment = RealtimeSession(store, audio, None, turns, playback=playback,
                                     native_audio=native_audio, processor=processor, admitting=True)
        context.realtime = attachment

        def check_current() -> None:
            if ctx._hardware_registry.context(source) != declaration:
                raise ServiceError("Source declaration changed during acquisition", code="media_source_changed")

        async def acquire() -> None:
            await _acquire_realtime_models(attachment, ctx, config, format, authorize_model)
            if source_factory is not None:
                check_current()
                capture = await asyncio.wait_for(source_factory(), config.operation_timeout_s)
                attachment.add_source(stream, capture, check_current=check_current)
            attachment.start()

        await attachment.admit(acquire)
        return attachment
    except BaseException as error:
        if attachment is not None:
            if isinstance(error, ServiceError) and error.failure.side_effect_state != "none":
                attachment.failure = error
            await attachment.aclose()
            if attachment.status()["cleanup_failed"]:
                raise ServiceError("Attachment disposal is unverified; reconcile this session before Start",
                                   code="media_cleanup_failed", category="external_side_effect",
                                   side_effect_state="unknown") from error
            if (isinstance(error, ServiceError) and error.failure.category == "security"
                    and attachment.replaceable and context.realtime is attachment):
                context.realtime = None
        elif store is not None:
            await store.aclose()
        raise
    finally:
        context._realtime_opening = False


async def control_realtime(service: Any, *, session_id: str = "", workspace_root: str = "",
                           action: str = "status") -> dict[str, Any]:
    """Metadata-only caller control; never acquire a source or grant motion."""
    if action not in {"status", "interrupt", "close", "commit", "mute", "unmute"}:
        raise ServiceError("Use status, interrupt, close, commit, mute or unmute", code="media_invalid_attachment")
    if not session_id:
        if action == "status":
            return {"ok": True, "realtime": None}
        raise ServiceError("Name the caller's session and workspace", code="media_invalid_attachment")
    registry = service._session_registry
    context = registry.get(session_id) if registry is not None else None
    if context is None:
        if action == "status":
            return {"ok": True, "realtime": None}
        raise ServiceError("No attachment for this caller", code="media_source_closed")
    if not workspace_root or context.workspace_root != Path(workspace_root).expanduser().resolve():
        raise ServiceError("Name the attachment's exact workspace", code="media_invalid_attachment")
    attachment = context.realtime
    if attachment is None:
        return {"ok": True, "realtime": None}
    if action == "interrupt" and not attachment.status()["closed"]:
        await attachment.interrupt()
    elif action == "close":
        await attachment.aclose()
    elif action == "commit":
        await attachment.commit_audio()
    elif action in {"mute", "unmute"}:
        await attachment.set_muted(action == "mute")
    status = attachment.status()
    return {"ok": status["failure"] is None, "realtime": status}


async def attach_realtime_source(service: Any, *, session_id: str, workspace_root: str,
                                 source: str, channel: str, format: MediaFormat,
                                 factory: Callable[[], Awaitable[MediaSource]]) -> str:
    """Admit another local source into the named session, before invoking its factory."""
    from leapflow.daemon.service import _consent_for_observation

    registry = service._session_registry
    context = registry.get(session_id) if registry is not None and session_id else None
    if context is None or context.workspace_root != Path(workspace_root).expanduser().resolve():
        raise ServiceError("Name the attachment's exact session and workspace", code="media_invalid_attachment")
    attachment = context.realtime
    if attachment is None or attachment.status()["closed"]:
        raise ServiceError("Admit a portable session before adding media", code="media_source_closed")
    hardware = service.context._hardware_registry
    declaration = hardware.context(source)

    def check_current() -> None:
        if hardware.context(source) != declaration:
            raise ServiceError("Source declaration changed during acquisition", code="media_source_changed")

    async def acquire() -> str:
        refusal = await _consent_for_observation(service.context, hardware,
            source, channel, session_id=session_id)
        if refusal is not None:
            raise ServiceError(refusal["error"], code=refusal["code"])
        check_current()
        stream = await attachment.store.open_stream(source, channel, format)
        capture = None
        try:
            capture = await asyncio.wait_for(factory(), attachment.store.config.operation_timeout_s)
            attachment.add_source(stream, capture, check_current=check_current)
            return stream
        except BaseException:
            if capture is not None:
                try:
                    await capture.aclose()
                except BaseException as cleanup:
                    raise ServiceError("Source disposal is unverified; reconcile this session before Start",
                        code="media_cleanup_failed", category="external_side_effect",
                        side_effect_state="unknown") from cleanup
            await attachment.store.close_stream(stream, scope=attachment.store.scope)
            raise

    try:
        return await attachment.admit(acquire)
    except ServiceError as error:
        if error.failure.side_effect_state != "none":
            attachment.failure = error
            await attachment.aclose()
        raise


async def attach_realtime_device_source(service: Any, *, session_id: str, workspace_root: str,
                                        source: str, channel: str, format: MediaFormat) -> str:
    """Resolve an optional local capture capability through the existing registry.

    No SDK imports, remote media transfer, or motor authority enter this adapter.
    Consent and admission precede transport acquisition. The registry retains
    shared device ownership; the attachment disposes only its returned consumer.
    """
    async def acquire() -> MediaSource:
        return await _acquire_device_source(service, session_id, source, channel, format)

    return await attach_realtime_source(service, session_id=session_id, workspace_root=workspace_root,
                                        source=source, channel=channel, format=format, factory=acquire)


async def _acquire_device_source(service: Any, session_id: str, source: str,
                                 channel: str, format: MediaFormat) -> MediaSource:
    return await _acquire_context_source(service.context, session_id, source, channel, format)


async def _hold_owned_controls(service: Any, scope: RecordScope) -> bool:
    """Use the registered owner-filtered tools, never an aggregate device halt."""
    from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context

    context = service._session_registry.get(scope.session_id)
    handlers = context.engine._tool_dispatch._unified_tool_handlers()
    status, stop = handlers.get("hw_control_status"), handlers.get("hw_control_stop")
    skill_stop = handlers.get("hw_skill_stop")
    hardware = service.context._hardware_registry

    async def hold_device(device_id: str) -> bool:
        if not callable(status) or not callable(stop):
            return hardware.control_loop_status(device_id) is None
        state = await status(device_id=device_id)
        if state.get("ok") and state.get("status") in {"no_owned_loop", "no_loop"}:
            return True
        result = await stop(device_id=device_id)
        return result.get("ok") is True and result.get("stop_verified") is True

    async def hold_skills() -> bool:
        if not callable(skill_stop):
            return True
        result = await skill_stop(owned_only=True, reason="realtime caller takeover")
        if result.get("ok") is not True or result.get("unavailable"):
            return False
        for run in result.get("stopped", ()):
            stops = run.get("stops") or (run.get("evidence") or {}).get("stops") or {}
            if not stops or any(stop.get("stop_verified") is not True for stop in stops.values()):
                return False
        return True
    token = set_tool_context(ToolExecutionContext.from_strings(
        workspace_root=str(context.workspace_root), session_id=scope.session_id))
    try:
        # Every owned stop is requested even if one endpoint fails or is slow.
        results = await asyncio.gather(hold_skills(),
            *(hold_device(device.device_id) for device in hardware.contexts()), return_exceptions=True)
        return all(result is True for result in results)
    finally:
        reset_tool_context(token)


async def realtime_attach(service: Any, *, session_id: str, workspace_root: str,
                          source: str, channel: str, format: dict[str, Any],
                          sources: list[dict[str, Any]] | None = None) -> AsyncIterator[StreamChunk]:
    """Connection-owned local attachment; RPC carries only semantic output/metadata.

    The daemon's stream dispatcher routes source and tool approvals to this socket.
    Losing it closes capture, requests caller-owned hold and cancels the named turn.
    It never reconnects or automatically resumes physical execution.
    """
    from leapflow.monitor.signal_noise import SignalNoiseConfig, SignalNoiseGate
    from leapflow.hardware.audio import DeviceAudioPlayback

    try:
        config = MediaStreamConfig.from_json(service.context.settings.realtime_stream)
        if (any(not isinstance(value, str) or not value.strip() for value in
                (session_id, workspace_root, source, channel))
                or (sources is not None and not isinstance(sources, list))):
            raise ValueError("Name the session, workspace and declared source/channel")
        if not isinstance(format, dict) or len(sources or []) >= config.max_streams:
            raise ValueError("Supply declared media formats within the stream budget")
        audio_format = MediaFormat(**format)
        if audio_format.modality != "audio":
            raise ValueError("The primary source must be audio")
        extra = []
        identities = {(source, channel)}
        for item in sources or []:
            if (not isinstance(item, dict) or set(item) != {"source", "channel", "format"}
                    or any(not isinstance(item[key], str) or not item[key].strip()
                           for key in ("source", "channel"))
                    or not isinstance(item["format"], dict)):
                raise ValueError("Each additional source requires source, channel and format")
            identity = (item["source"], item["channel"])
            if identity in identities:
                raise ValueError("A source/channel can be attached only once")
            identities.add(identity)
            extra.append((*identity, MediaFormat(**item["format"])))
    except (ValueError, TypeError) as exc:
        raise ServiceError(str(exc), code="media_invalid_attachment") from exc
    hardware = service.context._hardware_registry
    declaration = hardware.context(source)
    if declaration is None or declaration.transport.kind == "lhp":
        raise ServiceError("Name an admitted node-local audio source", code="media_capability_unavailable")
    playback = None
    if not config.muted:
        device = declaration.transport.config.get("audio_output_device")
        if type(device) not in (int, str) or device == "":
            raise ServiceError("Declare audio_output_device for unmuted local playback", code="media_capability_unavailable")
        playback = DeviceAudioPlayback(device)
    queue: asyncio.Queue[StreamChunk] = asyncio.Queue(maxsize=32)
    async def deliver(chunk: StreamChunk) -> None:
        await asyncio.wait_for(queue.put(chunk), config.operation_timeout_s)
    async def hold(scope: RecordScope) -> bool:
        return await _hold_owned_controls(service, scope)
    async def acquire() -> MediaSource:
        return await _acquire_device_source(service, session_id, source, channel, audio_format)
    attachment = None
    try:
        attachment = await attach_realtime(service, session_id=session_id, workspace_root=workspace_root,
            source=source, channel=channel, format=audio_format,
            noise_gate=SignalNoiseGate(SignalNoiseConfig.from_settings(service.context.settings)),
            deliver=deliver, hold=hold, playback=playback, source_factory=acquire)
        for name, plane, media_format in extra:
            await attach_realtime_device_source(service, session_id=session_id, workspace_root=workspace_root,
                                                source=name, channel=plane, format=media_format)
        yield StreamChunk("", "Realtime attachment active", event_type="status", metadata={
            "session_id": session_id, "realtime": attachment.status()})
        while not attachment.status()["disposed"] or not queue.empty():
            try:
                yield await asyncio.wait_for(queue.get(), config.operation_timeout_s)
            except asyncio.TimeoutError:
                yield StreamChunk("", "", event_type="status", metadata={
                    "session_id": session_id, "realtime": attachment.status()})
    finally:
        if attachment is not None:
            await attachment.aclose()
        elif playback is not None:
            await playback.aclose()
