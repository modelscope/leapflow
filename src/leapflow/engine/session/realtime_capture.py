# Copyright (c) Alibaba, Inc. and its affiliates.
"""DSP-first bounded capture; semantic decisions and lifecycle remain session-owned."""
from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from typing import TYPE_CHECKING

from leapflow.domain.media_stream import MediaGap, MediaReference
from leapflow.domain.model_stream import ModelStreamEvent, ModelStreamInput
from leapflow.llm.services.protocol import ServiceError

if TYPE_CHECKING:
    from leapflow.engine.session.realtime import RealtimeSession

logger = logging.getLogger(__name__)


class RealtimeCapture:
    def __init__(self, session: RealtimeSession) -> None:
        self.session = session
        self.reference: MediaReference | None = None
        self._candidate: list[bytes] | None = None
        self._candidate_voiced = 0
        self._candidate_silent = 0

    def discard_barge_in(self) -> None:
        """Drop an unconfirmed acoustic candidate; playback owns its own state."""
        self._candidate = None
        self._candidate_voiced = 0
        self._candidate_silent = 0

    def reset(self) -> None:
        s = self.session
        s._audio_buffer.clear()
        s._audio_format = None
        s._voiced_mono = None
        self.reference = None
        self.discard_barge_in()
        if s._vad is not None:
            s._vad.reset()

    def suppressed(self) -> bool:
        s = self.session
        if s._playing is not None:
            # Echo suppression is relaxed only when host DSP can confirm new speech.
            return not (s.store.config.automatic_barge_in and s._vad is not None)
        return time.monotonic() < s._playback_guard_until

    async def run(self) -> None:
        s = self.session
        async for item in s.audio.events():
            if isinstance(item, MediaGap):
                logger.warning("Realtime audio discontinuity session=%s stream=%s reason=%s dropped_s=%s",
                               s.store.scope.session_id, item.stream_id, item.reason, item.dropped_duration_s)
                await s.interrupt(reason="media_gap")
                self.reset()
                if s.asr is not None:
                    await s.asr.send(ModelStreamInput("gap", s._input_epoch))
                continue
            payload = s.store.resolve(item, scope=s.store.scope)
            if s.processor is not None and s.processor.status()["available"]:
                epoch = s.action_epoch
                frames = await asyncio.wait_for(s.processor.capture(payload, format=item.format),
                                                s.store.config.operation_timeout_s)
                if epoch == s.action_epoch and not s._closing:
                    await self.capture_frames(item, frames)
            elif s.asr is not None:
                if not self.suppressed():
                    await s.asr.send(ModelStreamInput("media", s._input_epoch, media=item, payload=payload))
            else:
                self.buffer(item, payload)
        raise ServiceError("Audio source closed; re-admit the attachment", code="media_source_closed")

    async def capture_frames(self, reference: MediaReference, frames: tuple[tuple[bytes, bool], ...]) -> None:
        s = self.session
        if s._vad is None:
            raise ServiceError("No admitted VAD processor", code="media_capability_unavailable")
        epoch = s.action_epoch
        confirm = max(1, math.ceil(s.store.config.barge_in_confirm_s * 100))
        for pcm, voiced in frames:
            if epoch != s.action_epoch or s._closing:
                return
            if self._candidate is not None:
                await self._confirm_barge_in(reference, pcm, voiced, confirm)
                # Confirmation may interrupt the turn and advance the action epoch.
                epoch = s.action_epoch
                if s._closing:
                    return
                continue
            if self.suppressed():
                s._vad.reset()
                return
            started, accepted, ended = s._vad.feed(pcm, voiced)
            # Automatic barge-in only preempts active playback. Speech while a turn
            # is being processed is captured as a normal replaceable pending turn;
            # interrupting on every VAD onset cancels turns during transcription and
            # synthesis before the user has finished speaking.
            if (started and s.store.config.automatic_barge_in
                    and s._playing is not None):
                if await s.pause_playback():
                    # Hold the onset until post-pause frames confirm real speech.
                    self._candidate = list(accepted)
                    self._candidate_voiced = 0
                    self._candidate_silent = 0
                    continue
                s._vad.reset()
                self.discard_barge_in()
                return
            for block in accepted:
                if not await self._store_block(reference, block, epoch, voiced=voiced, started=started):
                    return
            if ended and s._audio_buffer:
                await self.commit_captured(epoch)

    async def _confirm_barge_in(self, reference: MediaReference, pcm: bytes,
                                voiced: bool, confirm_frames: int) -> None:
        """Decide a paused candidate from frames received after the pause."""
        s = self.session
        if s._playing is None:
            self.discard_barge_in()
            s._vad.reset()
            return
        candidate = self._candidate
        assert candidate is not None
        candidate.append(pcm)
        if voiced:
            self._candidate_voiced += 1
            self._candidate_silent = 0
        else:
            self._candidate_silent += 1
        if self._candidate_voiced < confirm_frames and self._candidate_silent < confirm_frames:
            return
        if self._candidate_silent >= confirm_frames:
            # Echo, cough or transient noise: resume the reply at its exact offset.
            self.discard_barge_in()
            s._vad.reset()
            await s.resume_playback()
            return
        restored = tuple(candidate)
        self.discard_barge_in()
        s._barge_in_confirmed += 1
        await s.interrupt(preserve_input=True, reason="barge_in")
        if s._closing:
            return
        epoch = s.action_epoch
        s._vad.reset()
        s._vad.active = True
        s._voiced_mono = time.monotonic()
        for block in restored:
            if not await self._store_block(reference, block, epoch, voiced=True, started=True):
                return

    async def _store_block(self, reference: MediaReference, block: bytes, epoch: int,
                           *, voiced: bool, started: bool) -> bool:
        s = self.session
        limit = min(s.store.config.max_audio_turn_bytes, s.store.config.audio_turn_s *
                    reference.format.sample_rate * reference.format.channels * 2)
        if s._audio_buffer and len(s._audio_buffer) + len(block) > limit:
            await self.commit_captured(epoch)
        if epoch != s.action_epoch or s._closing:
            return False
        if not s._audio_buffer and not voiced and not started:
            return True
        if voiced:
            s._voiced_mono = time.monotonic()
        if s.asr is not None:
            await self.send_processed(reference, block, epoch)
            if epoch != s.action_epoch or s._closing:
                return False
        self.buffer(reference, block)
        return True

    async def send_processed(self, reference: MediaReference, payload: bytes, epoch: int) -> None:
        s = self.session
        if not s._processed_stream:
            s._processed_stream = await s.store.open_stream(
                reference.source, reference.channel + ".processed", reference.format)
        if epoch != s.action_epoch or s._closing:
            return
        s._processed_sequence += 1
        derived = await s.store.publish(s._processed_stream, payload, sequence=s._processed_sequence,
            source_identity=f"{reference.source_identity}:{s._processed_sequence}",
            duration_s=len(payload) / (reference.format.sample_rate * reference.format.channels * 2))
        if derived is not None and epoch == s.action_epoch and not s._closing:
            await s.asr.send(ModelStreamInput("media", s._input_epoch, media=derived, payload=payload))

    async def commit_captured(self, epoch: int) -> None:
        s = self.session
        async with s._transcript_lock:
            if epoch == s.action_epoch and not s._closing and s._audio_buffer:
                await self.commit()

    def buffer(self, reference: MediaReference, payload: bytes) -> None:
        s, format = self.session, reference.format
        if (format.codec != "pcm_s16le" or len(payload) % (format.channels * 2)
                or s._audio_format is not None and s._audio_format != format):
            raise ServiceError("Audio-first input requires continuous declared PCM16", code="model_invalid_request")
        if len(s._audio_buffer) + len(payload) > min(s.store.config.max_audio_turn_bytes,
                s.store.config.audio_turn_s * format.sample_rate * format.channels * 2):
            raise ServiceError("Uncommitted audio reached its duration/byte budget; commit or restart the session",
                               code="model_stream_budget")
        s._audio_format, self.reference = format, reference
        s._audio_buffer.extend(payload)

    async def commit_audio(self) -> None:
        s = self.session
        if s._transcript_lock.locked():
            raise ServiceError("A turn boundary is already being admitted", code="media_busy")
        async with s._transcript_lock:
            if s.processor is not None and s.processor.status()["available"]:
                epoch = s.action_epoch
                tail = await asyncio.wait_for(s.processor.flush_capture(), s.store.config.operation_timeout_s)
                if epoch != s.action_epoch or s._closing:
                    return
                if tail and s._audio_buffer and self.reference is not None and not self.suppressed():
                    if s.asr is not None:
                        await self.send_processed(self.reference, tail, epoch)
                        if epoch != s.action_epoch or s._closing:
                            return
                    self.buffer(self.reference, tail)
                if s._vad is not None:
                    s._vad.reset()
            await self.commit()

    async def commit(self) -> None:
        from leapflow.engine.session.realtime import _CommittedInput, RealtimeObservationTurnPort

        s = self.session
        if s._closing:
            raise ServiceError("Commit requires a live session", code="media_capability_unavailable")
        if s.asr is not None:
            s._audio_buffer.clear()
            s._audio_format = None
            self.reference = None
            await s.asr.send(ModelStreamInput("commit", s._input_epoch))
            return
        if not s._audio_buffer or s._audio_format is None:
            raise ServiceError("No admitted audio to commit", code="media_source_empty")
        epoch, at = s.action_epoch, s.store.clock()
        committed_mono, voiced_mono = time.monotonic(), s._voiced_mono
        s._voiced_mono = None
        format, payload = s._audio_format, bytes(s._audio_buffer)
        s._audio_buffer.clear()
        self.reference = None
        references = (s.turns.select_observations(at)
                      if isinstance(s.turns, RealtimeObservationTurnPort) else ())
        identity = uuid.uuid4().hex
        receipt = await s.store.port.admit_record("media.audio.committed", {
            "event_class": "record", "utterance_id": identity, "action_epoch": epoch,
            "sample_count": len(payload) // (format.channels * 2), "stream_id": s.audio.stream_id,
        }, scope=s.store.scope, dedup_key=identity, noise_gate=s.store.noise_gate)
        if s._closing or epoch != s.action_epoch:
            return
        if not receipt.admitted or receipt.scope != s.store.scope:
            raise ServiceError("Audio commit admission refused", code="media_admission_refused")
        event = ModelStreamEvent("audio", s._input_epoch, identity, committed=True, payload=payload,
                                 sample_rate=format.sample_rate, channels=format.channels)
        s._pending = _CommittedInput(event, epoch, at, committed_mono, references, voiced_mono)
        s._ready.set()
