# Copyright (c) Alibaba, Inc. and its affiliates.
"""Portable session adaptation; semantic decisions stay in the existing engine."""
from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, replace
from typing import Awaitable, Callable, Literal, Protocol, TypeVar, runtime_checkable

from leapflow.domain.media_stream import (
    AudioCaptureLatency, AudioDuplexProcessor, AudioPlayback, AudioReferenceDelay,
    MediaConsumer, MediaFormat, MediaReference, MediaSource,
)
from leapflow.domain.model_stream import ManagedModelStream, ModelStreamEvent, ModelStreamInput, ModelStreamStatus
from leapflow.llm.services.protocol import ApprovalWaitObservation, ServiceError, observe_approval_wait
from leapflow.perception.media_stream import SessionMediaPump, SessionMediaStore
from leapflow.perception.audio_turn import AudioTurnGate
from leapflow.engine.session.realtime_capture import RealtimeCapture

logger = logging.getLogger(__name__)
_AdmissionResult = TypeVar("_AdmissionResult")


@dataclass(frozen=True)
class RealtimeTurnInterrupted:
    """A settled caller-scoped cancellation, independent of stale model output."""

    request_id: str
    action_epoch: int
    reason: Literal["user", "media_gap", "barge_in"]


@runtime_checkable
class RealtimeTurnPort(Protocol):
    """Caller-bound composition into ordinary turns and protective control.

    ``hold`` must settle caller-owned execution or report False. It never grants
    movement. ``respond`` uses the existing turn lock and dispatch/approval path;
    the input and playback tasks do not hold that lock.
    """

    async def respond(self, text: str, *, request_id: str, action_epoch: int) -> str: ...
    async def cancel(self, request_id: str) -> None: ...
    async def hold(self) -> bool: ...
    async def notify(self, event: ModelStreamEvent | RealtimeTurnInterrupted) -> None: ...


@runtime_checkable
class RealtimeObservationTurnPort(Protocol):
    """Freeze admitted references synchronously; prepare outside the semantic turn lock."""

    def select_observations(self, at: float) -> tuple[MediaReference, ...]: ...
    async def respond_observed(self, text: str, *, request_id: str, action_epoch: int,
                               at: float, references: tuple[MediaReference, ...]) -> str: ...


@runtime_checkable
class RealtimeAudioTurnPort(Protocol):
    """Admitted committed PCM, without a compulsory transcription model."""

    async def respond_audio(self, event: ModelStreamEvent, *, request_id: str, action_epoch: int,
                            at: float, references: tuple[MediaReference, ...]) -> str: ...


@runtime_checkable
class RealtimeTranscribedTurnPort(Protocol):
    """An already-admitted ASR result retains its identity into the primary turn."""

    async def respond_transcript(self, event: ModelStreamEvent, *, request_id: str,
                                 action_epoch: int, at: float,
                                 references: tuple[MediaReference, ...]) -> str: ...


@runtime_checkable
class RealtimeModelTurnPort(Protocol):
    def model_status(self) -> dict[str, object]: ...


@runtime_checkable
class RealtimeTurnLifecycle(Protocol):
    async def aclose(self) -> None: ...


@runtime_checkable
class RealtimeFailureTurnPort(Protocol):
    """Report a terminal attachment failure through the caller's recovery coordinator."""

    async def report_failure(self, error: ServiceError, *, action_epoch: int, effects_possible: bool) -> None: ...


@dataclass(frozen=True)
class _CommittedInput:
    event: ModelStreamEvent
    epoch: int
    at: float
    committed_mono: float
    references: tuple[MediaReference, ...] = ()
    voiced_mono: float | None = None


class RealtimeSession:
    """One active semantic response and one replaceable committed instruction.

    Raw audio travels only between the scoped store and managed models/playback.
    Partial transcripts are display-only. Provider failure halts the attachment;
    it never reconnects or replays a physical proposal automatically.
    """

    def __init__(self, store: SessionMediaStore, audio: MediaConsumer,
                 asr: ManagedModelStream | None, turns: RealtimeTurnPort, *,
                 tts: ManagedModelStream | None = None, playback: AudioPlayback | None = None,
                 native_audio: bool = False, processor: AudioDuplexProcessor | None = None,
                 admitting: bool = False) -> None:
        if not store.config.enabled or not isinstance(turns, RealtimeTurnPort):
            raise ValueError("An enabled scoped stream and complete turn port are required")
        if type(native_audio) is not bool or native_audio and tts is not None:
            raise ValueError("Select native conversational audio or compatibility TTS, not both")
        if not admitting and not store.config.muted and (not native_audio and tts is None or playback is None):
            raise ValueError("Unmuted interaction requires managed speech and owned playback")
        if not admitting and asr is None and not isinstance(turns, RealtimeAudioTurnPort):
            raise ValueError("Audio-first interaction requires a complete conversational turn port")
        self.store, self.audio, self.asr, self.turns = store, audio, asr, turns
        if processor is not None and not isinstance(processor, AudioDuplexProcessor):
            raise ValueError("Audio DSP must provide the complete owned duplex contract")
        self.processor = processor
        self._vad = (AudioTurnGate(store.config) if processor is not None
                     and processor.status()["available"] else None)
        self._capture = RealtimeCapture(self)
        self._processed_stream = ""
        self._processed_sequence = 0
        self._audio_buffer = bytearray()
        self._audio_format: MediaFormat | None = None
        self.tts, self.playback = tts, playback
        self._native_audio = native_audio
        self._speech_queue: asyncio.Queue[ModelStreamEvent] = asyncio.Queue(maxsize=1)
        self._speech_bytes = 0
        self._speech_duration = 0.0
        self._muted = store.config.muted
        self._output_epoch = 0
        self._audio_failure: ServiceError | None = None
        self._holding = False
        self._hold_verified: bool | None = None
        self.action_epoch = 0
        self._input_epoch = 0
        self._pending: _CommittedInput | None = None
        self._ready = asyncio.Event()
        self._revisions: OrderedDict[str, tuple[int, bool]] = OrderedDict()
        self._active: asyncio.Task[None] | None = None
        self._request_id = ""
        self._runner: asyncio.Task[None] | None = None
        self._closing = False
        self._disposed = False
        self._cleanup_failed = False
        self._interrupt_lock = asyncio.Lock()
        self._transcript_lock = asyncio.Lock()
        self._playing: asyncio.Task[None] | None = None
        self._playback_guard_until = 0.0
        self._paused_at: float | None = None
        self._playback_paused_total = 0.0
        self._playback_running = asyncio.Event()
        self._playback_running.set()
        self._barge_in_phase = "idle"
        self._barge_in_pauses = 0
        self._barge_in_resumes = 0
        self._barge_in_confirmed = 0
        self._tts_ready = asyncio.Event()
        self._tts_ready.set()
        self._cleanup: asyncio.Task[None] | None = None
        self._sources: list[SessionMediaPump] = []
        self._source_tasks: set[asyncio.Task[None]] = set()
        self._admitting = admitting
        self._admissions: set[asyncio.Task] = set()
        self.failure: ServiceError | None = None
        self.committed_turns = 0
        self.played_samples = 0
        self._voiced_mono: float | None = None
        self._response_timing: tuple[str, int, float, ApprovalWaitObservation] | None = None
        self._latency: dict[str, object] = {"input_boundary": "unavailable", "consent_wait_ms": None,
            "first_text_ms": None, "first_audio_ms": None, "hold_request_ms": None, "hold_response_ms": None}
        self._latency_samples: dict[tuple[str, str], deque[float]] = {
            (metric, boundary): deque(maxlen=store.config.max_revision_ids)
            for metric in ("first_text_ms", "first_audio_ms", "hold_request_ms", "hold_response_ms")
            for boundary in ("host_commit", "host_processed_voiced_frame", "host_interrupt")}

    def start(self) -> None:
        if self._closing or self.failure is not None or self._runner is not None:
            raise ValueError("Realtime attachment cannot be restarted; acquire fresh streams")
        if not self.store.config.muted and (not self._native_audio and self.tts is None or self.playback is None):
            raise ValueError("Unmuted interaction requires managed speech and owned playback")
        if self._native_audio and self.tts is not None:
            raise ValueError("Select native conversational audio or compatibility TTS, not both")
        if self.asr is None and not isinstance(self.turns, RealtimeAudioTurnPort):
            raise ValueError("Audio-first interaction requires a complete conversational turn port")
        if self.processor is not None and self.processor.status()["available"]:
            self._vad = AudioTurnGate(self.store.config)
        self._admitting = False
        self._runner = asyncio.create_task(self._run(), name=f"realtime-{self.store.scope.session_id}")

    async def admit(self, operation: Callable[[], Awaitable[_AdmissionResult]]) -> _AdmissionResult:
        """Join caller-scoped acquisition with Close before disposing its resources."""
        if self._closing:
            raise ServiceError("Realtime attachment is closed", code="media_source_closed")
        task = asyncio.create_task(operation())
        self._admissions.add(task)
        try:
            return await task
        finally:
            self._admissions.discard(task)

    def add_source(self, stream_id: str, source: MediaSource, *,
                   check_current: Callable[[], None] | None = None) -> None:
        """Own an already admitted source; no device access is performed here."""
        if any(pump.stream_id == stream_id for pump in self._sources):
            raise ValueError("Source is already attached")
        if (self.playback is not None and isinstance(source, AudioCaptureLatency)
                and isinstance(self.playback, AudioReferenceDelay)):
            latency_s = source.capture_latency_s()
            if latency_s is not None:
                self.playback.set_capture_latency_s(latency_s)
        pump = SessionMediaPump(self.store, stream_id, source)
        self._sources.append(pump)
        if self._closing:
            raise ServiceError("Realtime attachment is closed", code="media_source_closed")
        if check_current is not None:
            check_current()
        task = asyncio.create_task(pump.run(), name=f"media-{stream_id}")
        self._source_tasks.add(task)
        task.add_done_callback(self._source_finished)

    def _source_finished(self, task: asyncio.Task[None]) -> None:
        self._source_tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None and not self._closing:
            logger.warning("Session media source stopped", exc_info=(type(error), error, error.__traceback__))
            self.failure = error if isinstance(error, ServiceError) else ServiceError(
                "Media source failed; verify execution and re-admit the attachment", code="media_source_lost")
            if self._runner is not None:
                self._runner.cancel()

    async def _run(self) -> None:
        workers = [asyncio.create_task(self._input()), asyncio.create_task(self._decisions())]
        if self.asr is not None:
            workers.append(asyncio.create_task(self._transcripts()))
        if self.tts is not None or self._native_audio:
            workers.append(asyncio.create_task(self._speech()))
        try:
            await asyncio.gather(*workers)
        except asyncio.CancelledError:
            if not self._closing and self.failure is None:
                self.failure = ServiceError("Model stream was revoked; re-admit the attachment", code="model_capability_removed")
        except Exception as exc:
            logger.warning("Realtime attachment stopped", exc_info=True)
            self.failure = exc if isinstance(exc, ServiceError) else ServiceError(
                "Realtime attachment failed; verify execution before re-admitting",
                code=getattr(exc, "failure_code", "realtime_failed"))
        finally:
            self._closing = True
            # Preserve the named request until protective hold and routed cancel
            # have run; cancelling the decision worker first erases that identity.
            try:
                await self._finish()
            finally:
                for worker in workers:
                    worker.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                if self.failure is not None and isinstance(self.turns, RealtimeFailureTurnPort):
                    try:
                        await asyncio.wait_for(self.turns.report_failure(self.failure,
                            action_epoch=self.action_epoch, effects_possible=self.committed_turns > 0),
                            self.store.config.operation_timeout_s)
                    except Exception:
                        logger.warning("Realtime terminal feedback could not be delivered", exc_info=True)
                self._disposed = True

    async def _input(self) -> None:
        await self._capture.run()

    def _reset_capture_window(self) -> None:
        """Drop uncommitted capture so playback tail cannot complete a turn."""
        self._capture.reset()

    async def commit_audio(self) -> None:
        """Explicit turn boundary; capture continues during model/tool/output work."""
        await self._capture.commit_audio()

    async def _transcripts(self) -> None:
        while True:
            event = await self.asr.receive()
            if event.epoch != self._input_epoch:
                continue
            if event.kind == "gap":
                await self.interrupt(reason="media_gap")
            elif event.kind == "transcript":
                await self.accept_transcript(event)

    async def accept_transcript(self, event: ModelStreamEvent) -> None:
        """Admit semantic metadata privately before a committed turn can run."""
        epoch = self.action_epoch
        async with self._transcript_lock:
            if epoch != self.action_epoch:
                return
            await self._accept_transcript(event, epoch)

    async def _accept_transcript(self, event: ModelStreamEvent, epoch: int) -> None:
        if self._closing:
            raise ServiceError("Realtime attachment is closed", code="media_source_closed")
        if event.epoch != self._input_epoch:
            return
        if (event.kind != "transcript" or not event.utterance_id
                or type(event.committed) is not bool or type(event.revision) is not int or event.revision < 0):
            raise ServiceError("Invalid transcript identity/revision", code="model_invalid_output")
        previous = self._revisions.get(event.utterance_id)
        if previous and (previous[1] or event.revision <= previous[0]):
            return
        if previous is None and len(self._revisions) >= self.store.config.max_revision_ids:
            raise ServiceError("Utterance identity budget exhausted; re-admit the attachment", code="model_stream_budget")
        if not isinstance(event.text, str) or len(event.text.encode()) > self.store.config.max_text_bytes:
            raise ServiceError("Transcript exceeds the session byte budget", code="model_stream_budget")
        at = self.store.clock()
        references = (self.turns.select_observations(at)
                      if event.committed and isinstance(self.turns, RealtimeObservationTurnPort) else ())
        receipt = await self.store.port.admit_record("media.utterance.revised", {
            "event_class": "record", "utterance_id": event.utterance_id,
            "revision": event.revision, "committed": event.committed,
            "action_epoch": self.action_epoch,
        }, scope=self.store.scope, dedup_key=f"{event.utterance_id}:{event.revision}", noise_gate=self.store.noise_gate)
        if self._closing or epoch != self.action_epoch:
            return
        if not receipt.admitted or receipt.scope != self.store.scope:
            raise ServiceError("Transcript admission refused", code="media_admission_refused")
        self._revisions[event.utterance_id] = (event.revision, event.committed)
        await asyncio.wait_for(self.turns.notify(event), self.store.config.operation_timeout_s)
        if not self._closing and epoch == self.action_epoch and event.committed and event.text.strip():
            self._pending = _CommittedInput(event, epoch, at, time.monotonic(), references)
            self._ready.set()

    async def _decisions(self) -> None:
        while True:
            await self._ready.wait()
            # Committed input may arrive during hold; it cannot execute before hold settles.
            await self._tts_ready.wait()
            if self._closing:
                return
            event, self._pending = self._pending, None
            self._ready.clear()
            if event is None:
                continue
            epoch = event.epoch
            if epoch != self.action_epoch:
                continue
            self._request_id = uuid.uuid4().hex
            self._active = asyncio.create_task(self._respond(event, self._request_id))
            try:
                await self._active
            except asyncio.CancelledError:
                if self._closing or epoch == self.action_epoch:
                    raise
            finally:
                self._active = None
                if not self._closing:
                    self._request_id = ""

    async def _respond(self, committed: _CommittedInput, request_id: str) -> None:
        self.committed_turns += 1
        event, epoch = committed.event, committed.epoch
        output_epoch = self._output_epoch
        self._latency.update(input_boundary="host_processed_voiced_frame" if committed.voiced_mono is not None
                             else "host_commit", first_text_ms=None, first_audio_ms=None, consent_wait_ms=0.0)
        with observe_approval_wait() as consent:
            self._response_timing = (request_id, epoch,
                committed.voiced_mono if committed.voiced_mono is not None else committed.committed_mono, consent)
            try:
                if event.kind == "audio":
                    text = await self.turns.respond_audio(event, request_id=request_id, action_epoch=epoch,
                                                         at=committed.at, references=committed.references)
                elif isinstance(self.turns, RealtimeTranscribedTurnPort):
                    text = await self.turns.respond_transcript(event, request_id=request_id, action_epoch=epoch,
                                                              at=committed.at, references=committed.references)
                elif isinstance(self.turns, RealtimeObservationTurnPort):
                    text = await self.turns.respond_observed(event.text, request_id=request_id, action_epoch=epoch,
                                                            at=committed.at, references=committed.references)
                else:
                    text = await self.turns.respond(event.text, request_id=request_id, action_epoch=epoch)
                if text:
                    self.observe_output("first_text_ms", request_id=request_id, action_epoch=epoch)
            finally:
                if epoch == self.action_epoch:
                    self._latency["consent_wait_ms"] = consent.elapsed() * 1000
                self._response_timing = None
        await self._tts_ready.wait()
        if (text and self.tts is not None and self._audio_failure is None and not self._muted
                and epoch == self.action_epoch and output_epoch == self._output_epoch):
            try:
                await self.tts.send(ModelStreamInput("text", output_epoch, text=text))
            except asyncio.CancelledError:
                if self._closing or output_epoch == self._output_epoch or asyncio.current_task().cancelling():
                    raise
            except ServiceError as error:
                self._audio_failure = error
                await self.turns.notify(ModelStreamEvent("completed", output_epoch,
                    text="Speech output failed; the completed text answer remains available."))

    def observe_output(self, metric: str, *, request_id: str, action_epoch: int) -> None:
        """First host-observed output only; never infer capture or acoustic latency."""
        timing = self._response_timing
        if (metric not in {"first_text_ms", "first_audio_ms"} or timing is None or self._closing
                or timing[:2] != (request_id, action_epoch) or action_epoch != self.action_epoch
                or self._latency[metric] is not None):
            return
        waited = timing[3].elapsed()
        self._latency["consent_wait_ms"] = waited * 1000
        self._record_latency(metric, max(0.0, time.monotonic() - timing[2] - waited) * 1000)

    def _record_latency(self, metric: str, milliseconds: float) -> None:
        if math.isfinite(milliseconds) and milliseconds >= 0:
            self._latency[metric] = milliseconds
            boundary = "host_interrupt" if metric.startswith("hold_") else str(self._latency["input_boundary"])
            self._latency_samples[(metric, boundary)].append(milliseconds)

    def _latency_status(self) -> dict[str, object]:
        summaries = {}
        for metric in ("first_text_ms", "first_audio_ms", "hold_request_ms", "hold_response_ms"):
            boundary = "host_interrupt" if metric.startswith("hold_") else str(self._latency["input_boundary"])
            values = sorted(self._latency_samples.get((metric, boundary), ()))
            summaries[metric] = {"sample_count": len(values), **{
                f"p{percentile}_ms": values[math.ceil(len(values) * percentile / 100) - 1] if values else None
                for percentile in (50, 95, 99)}}
        return {**self._latency, "clock": "host_monotonic", "consent_wait_excluded": True,
                "source_sample_latency_ms": None, "acoustic_output_latency_ms": None,
                "mechanical_stop_latency_ms": None, "percentiles": summaries,
                "sample_limit": self.store.config.max_revision_ids}

    def accept_speech(self, event: ModelStreamEvent, *, action_epoch: int) -> bool:
        """Acknowledge bounded native output without waiting for playback-paced drain.

        Returns False when the event belongs to a superseded or muted output epoch.
        """
        if (self._closing or self._muted or action_epoch != self.action_epoch
                or event.epoch != self._output_epoch):
            return False
        if (not self._native_audio or event.kind != "audio" or not event.payload
                or type(event.sample_rate) is not int or event.sample_rate <= 0
                or type(event.channels) is not int or event.channels <= 0
                or len(event.payload) % (event.channels * 2)):
            raise ServiceError("Invalid native PCM playback event", code="model_invalid_output")
        duration = len(event.payload) / (event.sample_rate * event.channels * 2)
        if (self._speech_queue.full()
                or self._speech_bytes + len(event.payload) > self.store.config.max_audio_turn_bytes
                or self._speech_duration + duration > self.store.config.audio_turn_s):
            raise ServiceError("Native speech output reached its duration/byte budget",
                               code="model_stream_budget")
        self._speech_bytes += len(event.payload)
        self._speech_duration += duration
        self._speech_queue.put_nowait(event)
        self.observe_output("first_audio_ms", request_id=self._request_id, action_epoch=action_epoch)
        return True

    def has_pending_input(self) -> bool:
        """A newer committed input supersedes unspoken output of the current turn."""
        return self._pending is not None

    async def accept_speech_chunk(self, event: ModelStreamEvent, *, action_epoch: int) -> bool:
        """Wait for the one-slot streamed playback queue; keep synthesis pipelined.

        Waits are bounded by the configured audio turn budget and abandon waiting
        as soon as output is muted, superseded, closed, or a newer input commits.
        """
        deadline = time.monotonic() + self.store.config.audio_turn_s
        while True:
            if (self._closing or self._muted or action_epoch != self.action_epoch
                    or event.epoch != self._output_epoch or self._pending is not None):
                return False
            if not self._speech_queue.full():
                return self.accept_speech(event, action_epoch=action_epoch)
            if time.monotonic() >= deadline:
                raise ServiceError("Native speech output queue did not drain within its budget",
                                   code="model_stream_budget")
            await asyncio.sleep(0.01)

    def _release_speech(self, event: ModelStreamEvent) -> None:
        self._speech_bytes -= len(event.payload)
        self._speech_duration = max(0.0, self._speech_duration - len(event.payload) /
                                    (event.sample_rate * event.channels * 2))

    def _discard_speech(self) -> None:
        while not self._speech_queue.empty():
            self._release_speech(self._speech_queue.get_nowait())

    async def _speech(self) -> None:
        while True:
            await self._tts_ready.wait()
            try:
                event = await (self._speech_queue.get() if self._native_audio else self.tts.receive())
            except ServiceError as error:
                self._audio_failure = error
                await self.turns.notify(ModelStreamEvent("completed", self._output_epoch,
                    text="Speech output failed; text answers remain available. Close and re-admit speech output."))
                # A revoked/failed stream cannot be reused or polled in a retry loop.
                await asyncio.Event().wait()
                return
            try:
                await self._play_speech(event)
            finally:
                if self._native_audio:
                    self._release_speech(event)

    async def _play_speech(self, event: ModelStreamEvent) -> None:
        if event.epoch != self._output_epoch or event.kind != "audio" or self._muted:
            return
        if self._pending is not None:
            # A newer committed utterance is already waiting; do not speak stale text.
            logger.info("Dropping superseded realtime speech chunk (session=%s)",
                        self.store.scope.session_id)
            return
        if (not event.payload or event.sample_rate <= 0 or event.channels <= 0
                or len(event.payload) % (event.channels * 2)):
            raise ServiceError("Invalid PCM playback event", code="model_invalid_output")
        # A receive may complete while takeover is awaiting the node hold.
        await self._tts_ready.wait()
        if event.epoch != self._output_epoch or self._muted:
            return
        epoch = self._output_epoch
        self._reset_capture_window()
        self._playback_paused_total = 0.0
        self._paused_at = None
        self._playback_running.set()
        self._barge_in_phase = "idle"
        self._playing = asyncio.create_task(self.playback.play(
            event.payload, sample_rate=event.sample_rate, channels=event.channels))
        playing = self._playing
        completed = False
        try:
            duration = len(event.payload) / (event.sample_rate * event.channels * 2)
            await self._publish_status()
            await self._await_playback(playing, duration + self.store.config.operation_timeout_s)
            if epoch == self._output_epoch:
                self.played_samples += len(event.payload) // (event.channels * 2)
                completed = True
        except asyncio.CancelledError:
            if self._closing or asyncio.current_task().cancelling() or epoch == self._output_epoch:
                raise
        finally:
            if not playing.done():
                playing.cancel()
            self._playing = None
            self._clear_barge_in_state()
            self._playback_paused_total = 0.0
            if completed and not self._closing and epoch == self._output_epoch:
                # Tail echo can never complete a turn, even with barge-in enabled.
                self._playback_guard_until = time.monotonic() + self.store.config.vad_silence_s
                self._reset_capture_window()
            if not self._closing:
                await self._publish_status()

    async def _await_playback(self, playing: asyncio.Task[None], limit: float) -> None:
        """Await paced playback, excluding confirmed barge-in pause time from its timeout."""
        started = time.monotonic()
        while True:
            if playing.done():
                await playing
                return
            now = time.monotonic()
            paused = (now - self._paused_at) if self._paused_at is not None else 0.0
            remaining = limit - ((now - started) - self._playback_paused_total - paused)
            if remaining <= 0:
                playing.cancel()
                raise TimeoutError
            if self._paused_at is not None:
                await self._playback_running.wait()
                continue
            try:
                await asyncio.wait_for(asyncio.shield(playing), remaining)
                return
            except TimeoutError:
                # Re-check: the pause may have started while the timer ran.
                continue

    async def pause_playback(self) -> bool:
        """Pause owned output while host VAD confirms sustained new speech."""
        if (self.playback is None or self._playing is None or self._paused_at is not None
                or self._closing):
            return False
        self._paused_at = time.monotonic()
        self._barge_in_phase = "confirming"
        self._barge_in_pauses += 1
        self._playback_running.clear()
        try:
            await self.playback.pause()
        except Exception:
            logger.warning("Realtime playback pause failed; acoustic barge-in skipped", exc_info=True)
            self._paused_at = None
            self._barge_in_phase = "idle"
            self._playback_running.set()
            return False
        if self._playing is None or self._closing or self._paused_at is None:
            return False
        await self._publish_status()
        return True

    async def resume_playback(self) -> None:
        """Resume a paused reply from its exact offset after a rejected candidate."""
        if self._paused_at is None or self.playback is None:
            return
        self._playback_paused_total += max(0.0, time.monotonic() - self._paused_at)
        self._paused_at = None
        self._barge_in_phase = "idle"
        self._playback_running.set()
        self._barge_in_resumes += 1
        await self.playback.resume()
        if not self._closing:
            await self._publish_status()

    def _clear_barge_in_state(self) -> None:
        """Drop any pending acoustic candidate and release a paused playback wait."""
        self._capture.discard_barge_in()
        if self._paused_at is not None:
            self._playback_paused_total += max(0.0, time.monotonic() - self._paused_at)
            self._paused_at = None
        self._barge_in_phase = "idle"
        self._playback_running.set()

    async def _publish_status(self) -> None:
        """Push a status snapshot on playback/barge-in transitions without failing the turn."""
        if self._closing or self._disposed:
            return
        try:
            await asyncio.wait_for(self.turns.notify(ModelStreamEvent("state", self._output_epoch)),
                                   self.store.config.operation_timeout_s)
        except asyncio.CancelledError:
            if self._closing or asyncio.current_task().cancelling():
                raise
        except Exception:
            logger.debug("Realtime status push failed", exc_info=True)

    async def set_muted(self, muted: bool) -> None:
        """Session-owned output control; never cancels a turn or requests motion hold."""
        if type(muted) is not bool:
            raise ServiceError("Mute requires a boolean", code="media_invalid_attachment")
        async with self._interrupt_lock:
            if self._closing:
                raise ServiceError("Realtime attachment is closed", code="media_source_closed")
            if not muted and (not self._native_audio and self.tts is None or self.playback is None):
                raise ServiceError("This attachment has no admitted speech output; start with configured output",
                                   code="media_capability_unavailable")
            if not muted and self._audio_failure is not None:
                raise self._audio_failure
            if muted == self._muted and self._audio_failure is None:
                return
            self._muted = True
            self._output_epoch += 1
            self._discard_speech()
            self._tts_ready.clear()
            if self._playing is not None:
                self._playing.cancel()
            self._clear_barge_in_state()
            stopping = asyncio.create_task(self._stop_output())
            try:
                await asyncio.shield(stopping)
                self._muted = muted
            except asyncio.CancelledError:
                # RPC cancellation cannot abandon an owned, bounded device stop.
                await asyncio.shield(stopping)
                raise
            finally:
                self._tts_ready.set()

    async def _stop_output(self) -> None:
        timeout = self.store.config.operation_timeout_s
        operations = []
        if self.tts is not None:
            operations.append(asyncio.wait_for(self.tts.cancel(self._output_epoch), timeout))
        if self.playback is not None:
            operations.append(asyncio.wait_for(self.playback.stop(), timeout))
        results = await asyncio.gather(*operations, return_exceptions=True)
        if any(isinstance(result, BaseException) for result in results):
            self._audio_failure = ServiceError(
                "Speech output stop was not verified; close and re-admit audio output",
                code="realtime_audio_stop_failed")
            raise self._audio_failure
        self._audio_failure = None

    async def interrupt(self, *, preserve_input: bool = False,
                        reason: Literal["user", "media_gap", "barge_in"] = "user") -> None:
        """Always attempt hold and cancellation, even when another cleanup fails."""
        started = time.monotonic()
        async with self._interrupt_lock:
            await self._interrupt(started, preserve_input=preserve_input, reason=reason)

    async def _interrupt(self, started: float, *, preserve_input: bool = False,
                         reason: Literal["user", "media_gap", "barge_in"] = "user") -> None:
        interrupted = (RealtimeTurnInterrupted(self._request_id, self.action_epoch, reason)
                       if self._request_id and self._active is not None and not self._active.done() else None)
        if not preserve_input:
            self._input_epoch += 1
        self.action_epoch += 1
        self._output_epoch += 1
        self._discard_speech()
        self._holding = True
        self._hold_verified = None
        self._audio_buffer.clear()
        self._audio_format = None
        self._voiced_mono = None
        self._playback_guard_until = 0.0
        self._response_timing = None
        if self._vad is not None:
            self._vad.reset()
        self._pending = None
        self._ready.clear()
        self._tts_ready.clear()
        if self._playing is not None:
            self._playing.cancel()
        self._clear_barge_in_state()
        timeout = self.store.config.operation_timeout_s
        stop = (asyncio.create_task(asyncio.wait_for(self.playback.stop(), timeout))
                if self.playback is not None else None)
        held = False
        errors: list[BaseException] = []
        try:
            # Do not wait on an audio device before requesting the node-owned hold.
            requested = time.monotonic()
            self._record_latency("hold_request_ms", (requested - started) * 1000)
            self._latency["hold_response_ms"] = None
            held = await asyncio.wait_for(self.turns.hold(), timeout)
            self._record_latency("hold_response_ms", (time.monotonic() - requested) * 1000)
        except Exception as exc:
            errors.append(exc)
        finally:
            operations = []
            if self._request_id:
                operations.append(asyncio.wait_for(self.turns.cancel(self._request_id), timeout))
            if self._active is not None:
                self._active.cancel()
                operations.append(asyncio.wait_for(
                    asyncio.gather(self._active, return_exceptions=True), timeout))
            if self.tts is not None:
                operations.append(asyncio.wait_for(self.tts.cancel(self._output_epoch), timeout))
            if self.asr is not None and not preserve_input:
                operations.append(asyncio.wait_for(self.asr.cancel(self._input_epoch), timeout))
            if self.processor is not None:
                operations.append(asyncio.wait_for(self.processor.reset(), timeout))
            if stop is not None:
                operations.append(stop)
            results = await asyncio.gather(*operations, return_exceptions=True)
            errors.extend(result for result in results if isinstance(result, BaseException))
            self._holding = False
            self._hold_verified = held
            try:
                if held and not errors and not self._closing:
                    if interrupted is not None:
                        # Deliver before a pending new turn can emit output. The old
                        # model stream is stale and cannot own cancellation feedback.
                        logger.info("Realtime turn interrupted request_id=%s action_epoch=%s reason=%s",
                                    interrupted.request_id, interrupted.action_epoch, interrupted.reason)
                        await asyncio.wait_for(self.turns.notify(interrupted), timeout)
                    elif self._playing is not None:
                        # Playback preemption has no interrupted turn to report;
                        # clients still need the transition out of speaking.
                        await self._publish_status()
            finally:
                self._tts_ready.set()
        if not held or errors:
            failure = ServiceError(
                "Controlled hold or cancellation is unverified; use the physical stop and verify before resuming",
                code="realtime_hold_unverified", category="external_side_effect")
            failure.failure = replace(failure.failure, side_effect_state="unknown")
            self.failure = failure
            if not self._closing:
                self._closing = True
                if self._runner is not None and self._runner is not asyncio.current_task():
                    self._runner.cancel()
            raise failure from (errors[0] if errors else None)

    @property
    def replaceable(self) -> bool:
        """Cleanup, including powered hold, must finish before ownership is released."""
        return (self._disposed and not self._cleanup_failed
                and (self.failure is None or self.failure.failure.side_effect_state == "none"))

    def status(self) -> dict[str, object]:
        dsp_unavailable = (not self._closing and self.processor is not None
                           and self.store.config.audio_processing != "off"
                           and not self.processor.status()["available"])
        state = ("disposed" if self._disposed else "holding" if self._holding else
                 "degraded" if self.failure or self._audio_failure else "closing" if self._closing else
                 "processing" if self._admitting else "speaking" if self._playing is not None else
                 "processing" if self._active is not None or self._pending is not None else
                 "degraded" if dsp_unavailable else "listening")
        return {"session_id": self.store.scope.session_id, "action_epoch": self.action_epoch,
                "state": state, "degraded": bool(self.failure or self._audio_failure or dsp_unavailable),
                "muted": self._muted, "output_epoch": self._output_epoch,
                "hold_verified": self._hold_verified, "latency": self._latency_status(),
                "input_epoch": self._input_epoch,
                "request_id": self._request_id, "pending": self._pending is not None,
                "closed": self._closing, "closing": self._closing and not self._disposed,
                "disposed": self._disposed, "cleanup_failed": self._cleanup_failed,
                "admitting": self._admitting or bool(self._admissions),
                "replaceable": self.replaceable, "committed_turns": self.committed_turns,
                "played_samples": self.played_samples,
                "speech_output": "native_conversation" if self._native_audio else "compatibility_tts",
                "speech_queue_bytes": self._speech_bytes, "speech_queue_s": self._speech_duration,
                "input_mode": "audio_commit" if self.asr is None else "transcript_commit",
                "turn_boundary": "host_vad" if self._vad is not None else "manual" if self.asr is None else "asr",
                "uncommitted_audio_bytes": len(self._audio_buffer),
                "audio_processing": self.processor.status() if self.processor is not None else None,
                "vad": self._vad.status() if self._vad is not None else None,
                "automatic_barge_in": self._vad is not None and self.store.config.automatic_barge_in,
                "barge_in": {"enabled": self._vad is not None and self.store.config.automatic_barge_in,
                             "phase": self._barge_in_phase, "pauses": self._barge_in_pauses,
                             "resumes": self._barge_in_resumes, "confirmed": self._barge_in_confirmed},
                "failure": self.failure.failure.to_dict() if self.failure else None,
                "audio_failure": self._audio_failure.failure.to_dict() if self._audio_failure else None,
                "media": self.store.status(), "sources": [pump.status() for pump in self._sources],
                "semantic_model": self.turns.model_status() if isinstance(self.turns, RealtimeModelTurnPort) else None,
                "models": {task: stream.status() for task, stream in (("asr", self.asr), ("tts", self.tts))
                           if isinstance(stream, ModelStreamStatus)}}

    async def _finish(self) -> None:
        if self._cleanup is None:
            self._cleanup = asyncio.create_task(self._dispose())
        await asyncio.shield(self._cleanup)

    async def _dispose(self) -> None:
        admissions = tuple(self._admissions)
        for task in admissions:
            task.cancel()
        await asyncio.gather(*admissions, return_exceptions=True)
        self._admitting = False
        for task in tuple(self._source_tasks):
            task.cancel()
        try:
            await self.interrupt()
        except Exception as exc:
            self._cleanup_failed = True
            if self.failure is None:
                self.failure = exc if isinstance(exc, ServiceError) else ServiceError(
                    "Realtime cleanup failed; verify execution before resuming", code="realtime_cleanup_failed")
            logger.warning("Realtime final hold could not be verified", exc_info=True)
        self._audio_buffer.clear()
        resources = self._disposal_resources()
        timeout = self.store.config.operation_timeout_s
        results = await asyncio.gather(*(self._close_resource(name, resource, timeout)
                                        for name, resource in resources), return_exceptions=True)
        await asyncio.gather(*tuple(self._source_tasks), return_exceptions=True)
        self._request_id = ""
        failed = [result for result in results if isinstance(result, str) and result]
        escaped = [result for result in results if isinstance(result, BaseException)]
        if failed or escaped:
            self._cleanup_failed = True
            for error in escaped:
                logger.warning("Realtime disposal ended with %s: %s", type(error).__name__, error,
                               exc_info=error)
            logger.warning("Realtime resource disposal failed (%s); verify before reattaching",
                           ", ".join(failed) or "unexpected error")
            if self.failure is None:
                self.failure = ServiceError("Realtime resources could not be closed; verify before reattaching",
                                            code="realtime_cleanup_failed")

    def _disposal_resources(self) -> list[tuple[str, object]]:
        resources: list[tuple[str, object]] = [
            (f"source:{pump.stream_id}", pump) for pump in self._sources]
        resources.extend((("audio_consumer", self.audio), ("media_store", self.store)))
        if self.asr is not None:
            resources.append(("asr", self.asr))
        if isinstance(self.turns, RealtimeTurnLifecycle):
            resources.append(("turns", self.turns))
        if self.tts is not None:
            resources.append(("tts", self.tts))
        if self.playback is not None:
            resources.append(("playback", self.playback))
        if self.processor is not None:
            resources.append(("processor", self.processor))
        return resources

    async def _close_resource(self, name: str, resource: object, timeout: float) -> str:
        started = time.monotonic()
        try:
            await asyncio.wait_for(resource.aclose(), timeout)  # type: ignore[attr-defined]
        except BaseException as exc:
            elapsed = time.monotonic() - started
            logger.warning("Realtime resource %s did not close (%.2fs of %.2fs budget): %s: %s",
                           name, elapsed, timeout, type(exc).__name__, exc,
                           exc_info=not isinstance(exc, (TimeoutError, asyncio.CancelledError)))
            return name
        return ""

    async def aclose(self) -> None:
        was_closing = self._closing
        self._closing = True
        if self._runner is not None:
            if not was_closing and self._cleanup is None:
                self._runner.cancel()
            await asyncio.shield(asyncio.gather(self._runner, return_exceptions=True))
        await self._finish()
        self._disposed = True
