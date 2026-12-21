# Copyright (c) Alibaba, Inc. and its affiliates.
"""Portable turns through real private admission and managed stream ownership."""
import asyncio
import time
from types import SimpleNamespace
from dataclasses import replace

import pytest

from leapflow.domain.events import RecordScope
from leapflow.domain.media_stream import MediaFormat, MediaStreamConfig
from leapflow.domain.model_service import ModelStreamLimits, ServiceSpec
from leapflow.domain.model_stream import ModelStreamEvent
from leapflow.engine.session.realtime import _CommittedInput, RealtimeSession, RealtimeTurnInterrupted
from leapflow.llm.provider_registry import LLMProviderRegistry
from leapflow.llm.services.protocol import ServiceError
from leapflow.llm.services.runtime import ModelServiceRuntime
from leapflow.perception.media_stream import SessionMediaStore
from leapflow.platform.event_bus import EventBus
from test_hardware_audio import backend as backend, dsp_backend as dsp_backend


class NoiseGate:
    def should_pass(self, event):
        return True


class Stream:
    def __init__(self):
        self.events = asyncio.Queue()
        self.sent = []
        self.received = asyncio.Event()
        self.closed = False
        self.epoch = 0

    async def send(self, item):
        self.sent.append(item)
        self.received.set()

    async def receive(self):
        return await self.events.get()

    async def cancel(self, epoch):
        self.epoch = epoch

    async def aclose(self):
        self.closed = True


class Factory:
    provider_id = "session-fixture"
    tasks = ("asr", "tts")

    def __init__(self):
        self.instances = {}

    async def create_stream(self, spec, **kwargs):
        stream = Stream()
        self.instances[spec.task] = stream
        return stream


class Turns:
    def __init__(self):
        self.started = asyncio.Queue()
        self.release = asyncio.Event()
        self.calls = []
        self.cancelled = []
        self.notifications = []
        self.holds = 0
        self.hold_error = False

    async def respond(self, text, *, request_id, action_epoch):
        self.calls.append((text, request_id, action_epoch))
        self.started.put_nowait(text)
        await self.release.wait()
        return "response"

    async def cancel(self, request_id):
        self.cancelled.append(request_id)

    async def hold(self):
        self.holds += 1
        if self.hold_error:
            raise OSError("node unavailable")
        return True

    async def notify(self, event):
        self.notifications.append(event)


class Playback:
    def __init__(self):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = False
        self.stopped = 0
        self.fail_stop = False
        self.played = []
        self.paused = asyncio.Event()
        self.pauses = 0
        self.resumes = 0
        self.capture_latency_s = None

    def bind_processor(self, processor):
        self.processor = processor

    def set_capture_latency_s(self, latency_s):
        self.capture_latency_s = latency_s

    async def play(self, payload, **kwargs):
        self.played.append(payload)
        self.entered.set()
        await self.release.wait()

    async def pause(self):
        self.pauses += 1
        self.paused.set()

    async def resume(self):
        self.resumes += 1
        self.paused.clear()

    async def stop(self):
        self.stopped += 1
        if self.fail_stop:
            raise OSError("audio unavailable")

    async def aclose(self):
        self.closed = True


async def attachment(*, unmuted=False, config=None, native_audio=False):
    config = (replace(config, muted=not unmuted) if config is not None else
              MediaStreamConfig(enabled=True, muted=not unmuted, operation_timeout_s=.2))
    scope = RecordScope("profile", "workspace", "session")
    store = SessionMediaStore(scope, EventBus(SimpleNamespace(), SimpleNamespace()), NoiseGate(), config)
    stream = await store.open_stream("microphone", "pcm", MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1))
    registry = LLMProviderRegistry()
    factory = Factory()
    registry.register_stream_factory(factory)
    specs = tuple(ServiceSpec(task, factory.provider_id, "http://localhost", "fixture", task,
                             stream=ModelStreamLimits(), processing_location="local") for task in factory.tasks)
    owner = ModelServiceRuntime(registry, specs)
    asr = await owner.acquire_stream("asr", scope=scope, resolver=store)
    tts = await owner.acquire_stream("tts", scope=scope) if unmuted and not native_audio else None
    turns, playback = Turns(), Playback() if unmuted else None
    session = RealtimeSession(store, store.subscribe(stream, scope=scope), asr, turns, tts=tts, playback=playback,
                              native_audio=native_audio)
    return session, owner, factory, turns, playback, registry


def transcript(identity, text, revision=1, committed=True):
    return ModelStreamEvent("transcript", 0, identity, revision, text, committed)


async def next_started(turns):
    return await asyncio.wait_for(turns.started.get(), 1)


@pytest.mark.asyncio
async def test_voice_turn_survives_loop_stall_and_slow_capture_consumer(backend, monkeypatch):
    from leapflow.hardware.audio import DeviceAudioSource

    session, owner, factory, turns, _, _ = await attachment(config=MediaStreamConfig(
        audio_queue_s=.04, operation_timeout_s=1))
    source = await DeviceAudioSource(1, sample_rate=16000, channels=1, chunk_s=.02,
                                    source_epoch="voice", max_buffer_bytes=64000).open()
    reader = source._reader
    respond, send = turns.respond, factory.instances["asr"].send
    consumed = asyncio.Event()

    async def blocking_respond(text, **kwargs):
        time.sleep(.12)
        return await respond(text, **kwargs)

    async def slow_capture(item):
        if not factory.instances["asr"].sent:
            await asyncio.sleep(.08)
        await send(item)
        if len(factory.instances["asr"].sent) >= 12:
            consumed.set()

    monkeypatch.setattr(turns, "respond", blocking_respond)
    monkeypatch.setattr(factory.instances["asr"], "send", slow_capture)
    session.start()
    session.add_source(session.audio.stream_id, source)
    try:
        await session.accept_transcript(transcript("valid", "What can you do?"))
        assert await next_started(turns) == "What can you do?"
        await asyncio.wait_for(consumed.wait(), 2)
        sent = factory.instances["asr"].sent[:12]
        assert all(item.kind == "media" for item in sent)
        assert [item.media.sequence for item in sent] == list(range(1, 13))
        assert session.audio.dropped == 0 and session.action_epoch == 0
        assert not turns.cancelled and not turns.holds and session.failure is None
        turns.release.set()
        while session.committed_turns < 1:
            await asyncio.sleep(.001)
        assert not any(isinstance(event, RealtimeTurnInterrupted) for event in turns.notifications)
    finally:
        turns.release.set()
        await session.aclose()
        await owner.aclose()
    assert source.closed and reader is not None and not reader.is_alive()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["idle", "processing", "speaking"])
async def test_session_mute_stops_only_output_and_rejects_old_audio(phase):
    session, owner, factory, turns, playback, _ = await attachment(unmuted=True)
    session.start()
    try:
        assert session.status()["state"] == "listening"
        if phase == "processing":
            await session.accept_transcript(transcript("first", "continue the task"))
            await next_started(turns)
            assert session.status()["state"] == "processing"
        elif phase == "speaking":
            await factory.instances["tts"].events.put(ModelStreamEvent("audio", 0, payload=b"\0" * 640, sample_rate=16000, channels=1))
            await asyncio.wait_for(playback.entered.wait(), 1)
            assert session.status()["state"] == "speaking"
        await session.set_muted(True)
        assert session.status()["muted"] and session.action_epoch == 0
        assert turns.holds == 0 and not turns.cancelled and playback.stopped == 1
        assert session.store.config.muted is False
        await session.store.publish(session.audio.stream_id, b"\0" * 640,
            sequence=1, source_identity="still-listening", duration_s=.02)
        async def captured():
            while not factory.instances["asr"].sent:
                await asyncio.sleep(.001)
        await asyncio.wait_for(captured(), 1)
        await session.set_muted(False)
        turns.release.set()
        playback.release.set()
        await factory.instances["tts"].events.put(ModelStreamEvent("audio", 0, payload=b"obsolete", sample_rate=16000, channels=1))
        await asyncio.sleep(.01)
        assert b"obsolete" not in playback.played
        if phase == "processing":
            assert session.committed_turns == 1 and not factory.instances["tts"].sent
        await session.accept_transcript(transcript("fresh", "fresh task"))
        async def spoken():
            while not factory.instances["tts"].sent:
                await asyncio.sleep(.001)
        await asyncio.wait_for(spoken(), 1)
        assert factory.instances["tts"].sent[-1].epoch == 2
        assert session.failure is None and not session.status()["closed"]
        await session.interrupt()
        assert session.action_epoch == 1 and factory.instances["tts"].epoch == 3
        assert session.status()["hold_verified"] is True
    finally:
        await session.aclose()
        await owner.aclose()
    assert session.status()["state"] == "disposed"


@pytest.mark.asyncio
async def test_unmute_without_admitted_output_is_actionable_and_nonacquiring():
    session, owner, _, turns, _, _ = await attachment()
    session.start()
    try:
        with pytest.raises(ServiceError) as failure:
            await session.set_muted(False)
        assert failure.value.failure.code == "media_capability_unavailable"
        assert session.status()["muted"] and not turns.holds and not session.status()["closed"]
    finally:
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_failed_mute_is_degraded_without_cancelling_semantics_and_can_retry_stop():
    session, owner, factory, turns, playback, _ = await attachment(unmuted=True)
    session.start()
    try:
        await session.accept_transcript(transcript("active", "continue working"))
        await next_started(turns)
        playback.fail_stop = True
        with pytest.raises(ServiceError) as failure:
            await session.set_muted(True)
        assert failure.value.failure.code == "realtime_audio_stop_failed"
        assert session.status()["state"] == "degraded" and session.status()["muted"]
        assert session.status()["audio_failure"]["code"] == "realtime_audio_stop_failed"
        assert not session.status()["closed"] and not turns.holds and not turns.cancelled
        with pytest.raises(ServiceError):
            await session.set_muted(False)
        playback.fail_stop = False
        await session.set_muted(True)
        assert session.status()["audio_failure"] is None
        assert session.status()["state"] == "processing"
        await session.set_muted(False)
        turns.release.set()
        await asyncio.sleep(.01)
        assert not factory.instances["tts"].sent
    finally:
        playback.fail_stop = False
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_cancelled_mute_finishes_owned_stop_before_another_output_transition():
    session, owner, _, turns, playback, _ = await attachment(unmuted=True)
    entered, release = asyncio.Event(), asyncio.Event()
    original_stop = playback.stop
    async def stop():
        entered.set()
        await release.wait()
        await original_stop()
    playback.stop = stop
    session.start()
    muting = asyncio.create_task(session.set_muted(True))
    unmuting = None
    try:
        await asyncio.wait_for(entered.wait(), 1)
        muting.cancel()
        unmuting = asyncio.create_task(session.set_muted(False))
        await asyncio.sleep(.01)
        assert not muting.done() and not unmuting.done()
        assert session.status()["muted"] and not turns.holds
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await muting
        await unmuting
        assert not session.status()["muted"] and session.status()["output_epoch"] == 2
        assert playback.stopped == 2 and session.failure is None
    finally:
        release.set()
        await asyncio.gather(muting, *([unmuting] if unmuting is not None else []), return_exceptions=True)
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_audio_discontinuity_invalidates_old_transcripts_and_inputs():
    session, owner, factory, turns, _, _ = await attachment()
    session.start()
    try:
        session.store.restart(session.audio.stream_id)
        async def reset():
            while factory.instances["asr"].epoch != 1:
                await asyncio.sleep(.001)
        await asyncio.wait_for(reset(), 1)
        await session.accept_transcript(transcript("old", "obsolete instruction"))
        assert not turns.notifications and not session.status()["pending"]
        await session.accept_transcript(replace(transcript("fresh", "fresh instruction"), epoch=1))
        assert await next_started(turns) == "fresh instruction"
        await session.store.publish(session.audio.stream_id, b"\0" * 640,
            sequence=1, source_identity="new-samples", duration_s=.02)
        async def sent():
            while not any(item.kind == "media" for item in factory.instances["asr"].sent):
                await asyncio.sleep(.001)
        await asyncio.wait_for(sent(), 1)
        assert all(item.epoch == 1 for item in factory.instances["asr"].sent)
        assert session.failure is None
    finally:
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_commit_arriving_during_hold_waits_for_verified_hold():
    session, owner, _, turns, _, _ = await attachment()
    holding, held = asyncio.Event(), asyncio.Event()
    async def hold():
        holding.set()
        await held.wait()
        return True
    turns.hold = hold
    session.start()
    task = asyncio.create_task(session.interrupt())
    try:
        await asyncio.wait_for(holding.wait(), 1)
        await session.accept_transcript(replace(transcript("new", "new complete goal"), epoch=1))
        await asyncio.sleep(.01)
        assert not turns.calls and session.status()["pending"]
        held.set()
        await task
        assert await next_started(turns) == "new complete goal"
        assert turns.calls[-1][2] == session.action_epoch == 1
    finally:
        held.set()
        await asyncio.gather(task, return_exceptions=True)
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_pending_commit_retains_its_own_observation_boundary():
    session, owner, _, _, _, _ = await attachment()
    class ObservedTurns(Turns):
        def __init__(self):
            super().__init__()
            self.observations = ()
            self.boundaries = []
        def select_observations(self, at):
            return self.observations
        async def respond_observed(self, text, *, request_id, action_epoch, at, references):
            self.boundaries.append((text, at, references))
            return await self.respond(text, request_id=request_id, action_epoch=action_epoch)
    turns = ObservedTurns()
    session.turns = turns
    session.start()
    try:
        stream = await session.store.open_stream("camera", "rgb", MediaFormat("video", "jpeg", 2, 2))
        first = await session.store.publish(stream, b"first", sequence=1, source_identity="1")
        turns.observations = (first,)
        await session.accept_transcript(transcript("active", "active goal"))
        await next_started(turns)
        await session.accept_transcript(transcript("replaced", "replaced goal"))
        latest = await session.store.publish(stream, b"latest", sequence=2, source_identity="2")
        turns.observations = (latest,)
        await session.accept_transcript(transcript("pending", "pending goal"))
        turns.observations = ()
        turns.release.set()
        assert await next_started(turns) == "pending goal"
        assert [item[0] for item in turns.boundaries] == ["active goal", "pending goal"]
        assert [item[2] for item in turns.boundaries] == [(first,), (latest,)]
        assert latest.arrival_monotonic <= turns.boundaries[-1][1]
    finally:
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_partial_duplicate_and_replaceable_commits_with_full_duplex_input():
    session, owner, factory, turns, _, _ = await attachment()
    session.start()
    try:
        await session.accept_transcript(transcript("first", "do not", committed=False))
        assert not turns.calls and not session.status()["pending"]
        await session.accept_transcript(transcript("first", "do not move", revision=2))
        assert await next_started(turns) == "do not move"
        await session.accept_transcript(transcript("first", "move", revision=3))
        await session.accept_transcript(transcript("pending-a", "look left"))
        await session.accept_transcript(transcript("pending-b", "look right"))
        assert len(turns.calls) == 1
        ref = await session.store.publish(session.audio.stream_id, b"\x00" * 640,
            sequence=1, source_identity="sample:0:320", duration_s=.02)
        await asyncio.wait_for(factory.instances["asr"].received.wait(), 1)
        assert factory.instances["asr"].sent[0].media == ref
        turns.release.set()
        assert await next_started(turns) == "look right"
        assert [call[0] for call in turns.calls] == ["do not move", "look right"]
    finally:
        await session.aclose()
        await owner.aclose()
    assert factory.instances["asr"].closed and session.store.status()["bytes"] == 0


@pytest.mark.asyncio
async def test_takeover_cancels_named_turn_and_active_playback_then_accepts_fresh_commit():
    session, owner, factory, turns, playback, _ = await attachment(unmuted=True)
    session.start()
    try:
        await session.accept_transcript(transcript("old", "old goal"))
        await next_started(turns)
        old_request = turns.calls[0][1]
        factory.instances["tts"].events.put_nowait(ModelStreamEvent("audio", 0, payload=b"\0" * 640, sample_rate=16000, channels=1))
        await asyncio.wait_for(playback.entered.wait(), 1)
        await session.interrupt()
        assert turns.holds == 1 and turns.cancelled == [old_request]
        assert playback.stopped == 1 and factory.instances["tts"].epoch == 1
        assert session.played_samples == 0
        await session.accept_transcript(replace(transcript("new", "new goal"), epoch=1))
        assert await next_started(turns) == "new goal"
        assert turns.calls[-1][2] == 1 and session.failure is None
    finally:
        await session.aclose()
        await owner.aclose()
    assert playback.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", ["hold", "playback"])
async def test_cleanup_failure_does_not_skip_other_protection(failed):
    session, owner, factory, turns, playback, _ = await attachment(unmuted=True)
    session.start()
    try:
        await session.accept_transcript(transcript("old", "goal"))
        await next_started(turns)
        if failed == "hold":
            turns.hold_error = True
        else:
            playback.fail_stop = True
        with pytest.raises(ServiceError) as error:
            await session.interrupt()
        assert error.value.failure.side_effect_state == "unknown"
        assert turns.holds and turns.cancelled and playback.stopped
        assert factory.instances["tts"].epoch == 1
        assert session.status()["failure"]["code"] == "realtime_hold_unverified"
        assert session.status()["closed"]
        with pytest.raises(ServiceError):
            await session.accept_transcript(transcript("new", "must not resume"))
        assert len(turns.calls) == 1
    finally:
        await session.aclose()
        await owner.aclose()
    assert playback.closed and all(stream.closed for stream in factory.instances.values())


@pytest.mark.asyncio
async def test_withdrawal_halts_attachment_without_replaying_turns():
    session, owner, factory, turns, _, registry = await attachment()
    session.start()
    await session.accept_transcript(transcript("first", "goal"))
    await next_started(turns)
    registry.unregister_stream_factory(factory.provider_id)
    await asyncio.wait_for(asyncio.shield(session._runner), 1)
    assert session.status()["closed"] and session.failure is not None
    assert len(turns.calls) == 1 and turns.holds and turns.cancelled
    await session.aclose()
    await owner.aclose()


@pytest.mark.asyncio
async def test_immediate_and_concurrent_close_release_owned_resources_once():
    session, owner, factory, turns, _, _ = await attachment()
    session.start()
    await asyncio.gather(session.aclose(), session.aclose())
    assert turns.holds == 1 and factory.instances["asr"].closed
    assert session.store.status()["streams"] == 0
    await owner.aclose()


@pytest.mark.asyncio
async def test_closing_is_not_disposed_until_owned_resources_finish():
    session, owner, factory, turns, _, _ = await attachment()
    entered, release = asyncio.Event(), asyncio.Event()
    async def hold():
        entered.set()
        await release.wait()
        return True
    turns.hold = hold
    session.start()
    closing = asyncio.create_task(session.aclose())
    try:
        await asyncio.wait_for(entered.wait(), 1)
        state = session.status()
        assert state["closing"] and not state["disposed"] and not state["replaceable"]
        assert not factory.instances["asr"].closed
        release.set()
        await closing
        state = session.status()
        assert state["disposed"] and not state["closing"] and state["replaceable"]
        assert factory.instances["asr"].closed
    finally:
        release.set()
        await asyncio.gather(closing, return_exceptions=True)
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_failed_hold_never_releases_attachment_ownership():
    session, owner, _, turns, _, _ = await attachment()
    turns.hold_error = True
    try:
        await session.aclose()
        state = session.status()
        assert state["disposed"] and state["cleanup_failed"] and not state["replaceable"]
        assert state["failure"]["side_effect_state"] == "unknown"
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_committed_identity_budget_prevents_duplicate_replay():
    session, owner, _, turns, _, _ = await attachment(config=MediaStreamConfig(enabled=True, max_revision_ids=1))
    try:
        await session.accept_transcript(transcript("first", "goal"))
        await session.accept_transcript(transcript("first", "changed", revision=2))
        with pytest.raises(ServiceError) as error:
            await session.accept_transcript(transcript("second", "other goal"))
        assert error.value.failure.code == "model_stream_budget"
        assert len(turns.notifications) == 1
    finally:
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_native_speech_is_bounded_across_pending_and_in_use_and_mute_discards():
    session, owner, _, turns, playback, _ = await attachment(unmuted=True, native_audio=True,
        config=MediaStreamConfig(max_audio_turn_bytes=640, audio_turn_s=.02))
    speech = ModelStreamEvent("audio", 0, "native", payload=b"\x01\x00" * 160,
                              sample_rate=16000, channels=1)
    try:
        session.accept_speech(speech, action_epoch=0)
        with pytest.raises(ServiceError):
            session.accept_speech(speech, action_epoch=0)
        session.start()
        await asyncio.wait_for(playback.entered.wait(), 1)
        session.accept_speech(speech, action_epoch=0)
        assert session.status()["speech_queue_bytes"] == 640
        assert session.status()["speech_queue_s"] == pytest.approx(.02)
        with pytest.raises(ServiceError):
            session.accept_speech(speech, action_epoch=0)
        await session.set_muted(True)
        assert session.status()["speech_queue_bytes"] == 0
        assert not turns.cancelled and not turns.holds
        await session.set_muted(False)
        session.accept_speech(speech, action_epoch=0)  # Superseded output epoch.
        session.accept_speech(replace(speech, epoch=session.status()["output_epoch"]), action_epoch=99)
        assert session.status()["speech_queue_bytes"] == 0 and len(playback.played) == 1
        assert session.tts is None
    finally:
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_speech_chunk_backpressure_is_bounded_and_abandoned_by_newer_input_or_mute():
    session, owner, _, _, _, _ = await attachment(unmuted=True, native_audio=True,
        config=MediaStreamConfig(max_audio_turn_bytes=640, audio_turn_s=.03))
    speech = ModelStreamEvent("audio", 0, "native", payload=b"\x01\x00" * 320,
                              sample_rate=16000, channels=1)
    try:
        assert await session.accept_speech_chunk(speech, action_epoch=0)
        assert session.status()["speech_queue_bytes"] == 640
        with pytest.raises(ServiceError) as error:
            await session.accept_speech_chunk(speech, action_epoch=0)
        assert error.value.failure.code == "model_stream_budget"
        session._pending = _CommittedInput(speech, 0, 0.0, 0.0)
        assert session.has_pending_input()
        assert not await session.accept_speech_chunk(speech, action_epoch=0)
        session._pending = None
        waiting = asyncio.create_task(session.accept_speech_chunk(speech, action_epoch=0))
        await asyncio.sleep(.005)
        assert not waiting.done()
        await session.set_muted(True)
        assert not await waiting
    finally:
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_queued_speech_is_dropped_when_newer_input_is_pending():
    session, owner, _, turns, playback, _ = await attachment(unmuted=True, native_audio=True)
    speech = ModelStreamEvent("audio", 0, "native", payload=b"\x01\x00" * 160,
                              sample_rate=16000, channels=1)
    try:
        assert session.accept_speech(speech, action_epoch=0)
        session._pending = _CommittedInput(speech, 0, 0.0, 0.0)
        session.start()

        async def drained():
            while session.status()["speech_queue_bytes"]:
                assert session.failure is None
                await asyncio.sleep(.001)

        await asyncio.wait_for(drained(), 1)
        assert not playback.played and not playback.entered.is_set()
        assert session._speech_bytes == 0 and session._speech_duration == 0.0
        assert session._playing is None and turns.notifications == []
        assert session.status()["failure"] is None
    finally:
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_add_source_binds_capture_latency_into_playback_reference_delay():
    session, owner, _, _, playback, _ = await attachment(unmuted=True, native_audio=True,
        config=MediaStreamConfig(operation_timeout_s=5))
    gate = asyncio.Event()

    class Source:
        def capture_latency_s(self):
            return .037

        async def read(self):
            await gate.wait()

        async def aclose(self):
            gate.set()

    try:
        session.add_source(session.audio.stream_id, Source())
        assert playback.capture_latency_s == pytest.approx(.037)
    finally:
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("payload,rate,channels", [(b"x", 16000, 1), (b"xx", True, 1),
    (b"xx", 16000, 0), (b"", 16000, 1), (b"xx" * 161, 16000, 1)])
async def test_native_speech_refuses_invalid_or_excessive_output(payload, rate, channels):
    session, owner, _, _, _, _ = await attachment(unmuted=True, native_audio=True,
        config=MediaStreamConfig(max_audio_turn_bytes=320, audio_turn_s=.01))
    try:
        with pytest.raises(ServiceError):
            session.accept_speech(ModelStreamEvent("audio", 0, payload=payload,
                sample_rate=rate, channels=channels), action_epoch=0)
        assert session.status()["speech_queue_bytes"] == 0
    finally:
        await session.aclose()
        await owner.aclose()


class AudioTurns(Turns):
    async def respond_audio(self, event, *, request_id, action_epoch, at, references):
        self.calls.append((event, request_id, action_epoch))
        self.started.put_nowait(event)
        await self.release.wait()
        return "response"


async def audio_attachment(config, *, unmuted=False, native_audio=False):
    from leapflow.hardware.audio_processing import WebRTCAudioProcessor
    if unmuted:
        config = replace(config, muted=False)
    scope = RecordScope("profile", "workspace", "audio-session")
    store = SessionMediaStore(scope, EventBus(SimpleNamespace(), SimpleNamespace()), NoiseGate(), config)
    format = MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1)
    stream = await store.open_stream("microphone", "pcm", format)
    processor = await WebRTCAudioProcessor.create(config, format)
    turns = AudioTurns()
    playback = Playback() if unmuted else None
    session = RealtimeSession(store, store.subscribe(stream, scope=scope), None, turns,
                              playback=playback, native_audio=native_audio, processor=processor)
    session.start()
    return session, turns


async def capture_frames(session, sequence, payload):
    expected = session.processor.status()["capture_frames"] + len(payload) // 320
    await session.store.publish(session.audio.stream_id, payload,
        sequence=sequence, source_identity=str(sequence), duration_s=len(payload) / 32000)
    async def consumed():
        while session.processor.status()["capture_frames"] < expected:
            assert session.failure is None
            await asyncio.sleep(.001)
        await asyncio.sleep(.01)
    await asyncio.wait_for(consumed(), 1)


@pytest.mark.asyncio
async def test_host_vad_commits_bounded_turns_while_capture_continues_during_semantics(dsp_backend):
    config = MediaStreamConfig(muted=True, audio_processing="webrtc", vad_start_s=.03,
                              vad_silence_s=.02, vad_preroll_s=.02, automatic_barge_in=False)
    session, turns = await audio_attachment(config)
    try:
        for sequence in range(1, 5):
            await capture_frames(session, sequence, bytes(3200))
        assert session.status()["uncommitted_audio_bytes"] == 0
        assert session.status()["vad"]["preroll_bytes"] == 960 and not turns.calls
        await capture_frames(session, 5, b"\x01\x00" * 480 + bytes(640))
        event = await next_started(turns)
        assert event.kind == "audio" and len(event.payload) == 1600
        assert event.payload[:2] == b"\x02\x00" and session.status()["state"] == "processing"
        await capture_frames(session, 6, b"\x03\x00" * 480 + bytes(640))
        assert session.status()["pending"] and len(turns.calls) == 1
        await capture_frames(session, 7, b"\x04\x00" * 480 + bytes(640))
        assert session.status()["pending"] and not turns.holds
        turns.release.set()
        newest = await next_started(turns)
        assert b"\x04\x00" in newest.payload and b"\x03\x00" not in newest.payload
        assert session.status()["audio_processing"]["capture_frames"] == 55
        assert session.status()["automatic_barge_in"] is False
    finally:
        await session.aclose()
    assert session.processor.status()["closed"] and session.replaceable


@pytest.mark.asyncio
async def test_playback_echo_and_silence_tail_cannot_commit_or_replace_turns(dsp_backend):
    config = MediaStreamConfig(muted=False, audio_processing="webrtc", vad_start_s=.01,
                              vad_silence_s=.2, vad_preroll_s=.01, audio_queue_s=.5, automatic_barge_in=False)
    session, turns = await audio_attachment(config, unmuted=True, native_audio=True)
    playback = session.playback
    assert playback is not None
    try:
        await capture_frames(session, 1, b"\x01\x00" * 160 + bytes(6400))
        await next_started(turns)
        assert len(turns.calls) == 1
        speech = ModelStreamEvent("audio", session.status()["output_epoch"], "native",
            payload=b"\x05\x00" * 1600, sample_rate=16000, channels=1)
        session.accept_speech(speech, action_epoch=session.action_epoch)
        await asyncio.wait_for(playback.entered.wait(), 1)
        # Playback tail on the host microphone must not become a new turn.
        await capture_frames(session, 2, b"\x02\x00" * 160 + bytes(6400))
        assert not session.status()["pending"] and len(turns.calls) == 1
        assert session.status()["uncommitted_audio_bytes"] == 0
        playback.release.set()
        while session._playing is not None:
            await asyncio.sleep(.001)
        await capture_frames(session, 3, b"\x03\x00" * 160 + bytes(6400))
        assert not session.status()["pending"] and len(turns.calls) == 1
        await asyncio.sleep(.25)
        await capture_frames(session, 4, b"\x04\x00" * 160 + bytes(6400))
        assert session.status()["pending"] and len(turns.calls) == 1
        turns.release.set()
        newest = await next_started(turns)
        # The fixture DSP overwrites each frame's first sample with 0x0002, so
        # the real utterance carries one normalized 0x0002 sample plus 0x0004
        # speech; any echoed 0x0002/0x0003 frame would add another sample.
        assert b"\x04\x00" in newest.payload
        assert newest.payload.count(b"\x02\x00") == 1 and b"\x03\x00" not in newest.payload
    finally:
        await session.aclose()


@pytest.mark.asyncio
async def test_host_vad_opt_in_barge_in_does_not_cancel_active_processing_turn(dsp_backend):
    session, turns = await audio_attachment(MediaStreamConfig(muted=True, audio_processing="webrtc",
        vad_start_s=.01, vad_silence_s=.01, vad_preroll_s=.01, automatic_barge_in=True))
    try:
        await capture_frames(session, 1, b"\x01\x00" * 160 + bytes(320))
        await next_started(turns)
        old_request = turns.calls[0][1]
        assert session.status()["automatic_barge_in"] is True
        # New speech during transcription or semantics is a pending turn; it must
        # not hold or cancel the active request while the user is still speaking.
        await capture_frames(session, 2, b"\x03\x00" * 160 + bytes(320))
        assert session.status()["pending"] and len(turns.calls) == 1
        assert turns.holds == 0 and not turns.cancelled and session.action_epoch == 0
        assert session.status()["hold_verified"] is None
        turns.release.set()
        newest = await next_started(turns)
        assert newest.kind == "audio" and b"\x03\x00" in newest.payload
        assert turns.calls[-1][1] != old_request and turns.calls[-1][2] == 0
        assert session.committed_turns == 2 and turns.holds == 0 and not turns.cancelled
        assert not session.processor.status()["barge_in_qualified"]
        assert session.failure is None
    finally:
        turns.release.set()
        await session.aclose()


@pytest.mark.asyncio
async def test_repeated_speech_during_processing_never_interrupts_active_turn(dsp_backend):
    session, turns = await audio_attachment(MediaStreamConfig(muted=True, audio_processing="webrtc",
        vad_start_s=.01, vad_silence_s=.01, vad_preroll_s=.01, automatic_barge_in=True))
    try:
        await capture_frames(session, 1, b"\x01\x00" * 160 + bytes(320))
        await next_started(turns)
        # Several committed utterances while the first turn is still in flight
        # replace only the pending slot; none of them may interrupt the active turn.
        for sequence, marker in enumerate((b"\x03\x00", b"\x04\x00", b"\x05\x00"), start=2):
            await capture_frames(session, sequence, marker * 160 + bytes(320))
            assert session.status()["pending"] and len(turns.calls) == 1
        assert turns.holds == 0 and not turns.cancelled and session.action_epoch == 0
        assert session.committed_turns == 1
        turns.release.set()
        newest = await next_started(turns)
        assert len(turns.calls) == 2 and session.committed_turns == 2
        assert b"\x05\x00" in newest.payload
        assert b"\x03\x00" not in newest.payload and b"\x04\x00" not in newest.payload
        assert turns.holds == 0 and not turns.cancelled and session.action_epoch == 0
        assert not any(isinstance(event, RealtimeTurnInterrupted) for event in turns.notifications)
        assert session.failure is None
    finally:
        turns.release.set()
        await session.aclose()


@pytest.mark.asyncio
async def test_host_vad_barge_in_pauses_confirms_and_preempts_with_restored_onset(dsp_backend):
    config = MediaStreamConfig(muted=False, audio_processing="webrtc", automatic_barge_in=True,
                              vad_start_s=.01, vad_silence_s=.02, vad_preroll_s=.01, barge_in_confirm_s=.03)
    session, turns = await audio_attachment(config, unmuted=True, native_audio=True)
    playback = session.playback
    try:
        await capture_frames(session, 1, b"\x01\x00" * 160 + bytes(640))
        await next_started(turns)
        old_request = turns.calls[0][1]
        speech = ModelStreamEvent("audio", session.status()["output_epoch"], "native",
            payload=b"\x05\x00" * 1600, sample_rate=16000, channels=1)
        session.accept_speech(speech, action_epoch=session.action_epoch)
        await asyncio.wait_for(playback.entered.wait(), 1)
        assert session.status()["state"] == "speaking"
        # One voiced onset frame while speaking pauses output without interrupting.
        await capture_frames(session, 2, b"\x06\x00" * 160)
        async def paused():
            while playback.pauses < 1 or session.status()["barge_in"]["phase"] != "confirming":
                assert session.failure is None
                await asyncio.sleep(.001)
        await asyncio.wait_for(paused(), 1)
        assert playback.paused.is_set() and not turns.holds and not turns.cancelled
        # Post-pause sustained speech confirms barge-in and restores the onset.
        await capture_frames(session, 3, b"\x07\x00" * 480)
        async def confirmed():
            while (session.action_epoch < 1 or session._capture._candidate is not None
                   or len(session._audio_buffer) != 1280):
                assert session.failure is None
                await asyncio.sleep(.001)
        await asyncio.wait_for(confirmed(), 1)
        assert turns.holds == 1 and turns.cancelled == [old_request]
        assert session.status()["hold_verified"] is True and playback.stopped == 1
        assert session.status()["barge_in"] == {"enabled": True, "phase": "idle",
            "pauses": 1, "resumes": 0, "confirmed": 1}
        assert any(isinstance(event, ModelStreamEvent) and event.kind == "state"
                   for event in turns.notifications)
        await capture_frames(session, 4, bytes(640))
        newest = await next_started(turns)
        assert newest.kind == "audio" and newest.epoch == 0
        assert turns.calls[-1][1] != old_request and turns.calls[-1][2] == 1
        assert len(newest.payload) == 1920
        assert newest.payload[:320] == b"\x02\x00" + b"\x06\x00" * 159
        assert newest.payload[320:1280] == (b"\x02\x00" + b"\x07\x00" * 159) * 3
        assert newest.payload[1280:] == bytes(640)
    finally:
        turns.release.set()
        playback.release.set()
        await session.aclose()


@pytest.mark.asyncio
async def test_host_vad_transient_echo_resumes_paused_playback_without_interrupt(dsp_backend):
    config = MediaStreamConfig(muted=False, audio_processing="webrtc", automatic_barge_in=True,
                              vad_start_s=.01, vad_silence_s=.02, vad_preroll_s=.01, barge_in_confirm_s=.03)
    session, turns = await audio_attachment(config, unmuted=True, native_audio=True)
    playback = session.playback
    try:
        await capture_frames(session, 1, b"\x01\x00" * 160 + bytes(640))
        await next_started(turns)
        speech = ModelStreamEvent("audio", session.status()["output_epoch"], "native",
            payload=b"\x05\x00" * 1600, sample_rate=16000, channels=1)
        session.accept_speech(speech, action_epoch=session.action_epoch)
        await asyncio.wait_for(playback.entered.wait(), 1)
        await capture_frames(session, 2, b"\x06\x00" * 160)
        async def paused():
            while playback.pauses < 1 or not playback.paused.is_set():
                assert session.failure is None
                await asyncio.sleep(.001)
        await asyncio.wait_for(paused(), 1)
        assert session.status()["barge_in"]["phase"] == "confirming"
        await capture_frames(session, 3, bytes(960))
        async def resumed():
            while playback.resumes < 1:
                assert session.failure is None
                await asyncio.sleep(.001)
        await asyncio.wait_for(resumed(), 1)
        assert not playback.paused.is_set() and session.status()["state"] == "speaking"
        assert session.status()["barge_in"] == {"enabled": True, "phase": "idle",
            "pauses": 1, "resumes": 1, "confirmed": 0}
        assert not turns.holds and not turns.cancelled and playback.stopped == 0
        assert not session.status()["pending"] and session.status()["uncommitted_audio_bytes"] == 0
        turns.release.set()
        playback.release.set()
        async def finished():
            while session._playing is not None or session._active is not None:
                assert session.failure is None
                await asyncio.sleep(.001)
        await asyncio.wait_for(finished(), 1)
        assert session.committed_turns == 1 and len(turns.calls) == 1 and session.failure is None
    finally:
        turns.release.set()
        playback.release.set()
        await session.aclose()


@pytest.mark.asyncio
async def test_barge_in_pause_time_is_excluded_from_playback_timeout(dsp_backend):
    config = MediaStreamConfig(muted=False, audio_processing="webrtc", automatic_barge_in=True,
                              vad_start_s=.01, vad_silence_s=.01, vad_preroll_s=.01,
                              barge_in_confirm_s=.02, operation_timeout_s=.15)
    session, turns = await audio_attachment(config, unmuted=True, native_audio=True)
    playback = session.playback
    try:
        await capture_frames(session, 1, b"\x01\x00" * 160 + bytes(320))
        await next_started(turns)
        speech = ModelStreamEvent("audio", session.status()["output_epoch"], "native",
            payload=b"\x05\x00" * 320, sample_rate=16000, channels=1)
        session.accept_speech(speech, action_epoch=session.action_epoch)
        await asyncio.wait_for(playback.entered.wait(), 1)
        await capture_frames(session, 2, b"\x06\x00" * 160)
        async def paused():
            while playback.pauses < 1 or not playback.paused.is_set():
                assert session.failure is None
                await asyncio.sleep(.001)
        await asyncio.wait_for(paused(), 1)
        # Longer than playback duration plus operation timeout; only paused time elapses.
        await asyncio.sleep(.35)
        assert session.failure is None and session.status()["state"] == "speaking"
        assert session.status()["barge_in"]["phase"] == "confirming"
        await capture_frames(session, 3, bytes(640))
        async def resumed():
            while playback.resumes < 1:
                assert session.failure is None
                await asyncio.sleep(.001)
        await asyncio.wait_for(resumed(), 1)
        assert session.failure is None and session.status()["state"] == "speaking"
        turns.release.set()
        playback.release.set()
        async def finished():
            while session._playing is not None:
                assert session.failure is None
                await asyncio.sleep(.001)
        await asyncio.wait_for(finished(), 1)
        assert session.failure is None and session.played_samples == 320
    finally:
        turns.release.set()
        playback.release.set()
        await session.aclose()


@pytest.mark.asyncio
async def test_interrupt_during_pending_barge_in_confirmation_clears_candidate(dsp_backend):
    config = MediaStreamConfig(muted=False, audio_processing="webrtc", automatic_barge_in=True,
                              vad_start_s=.01, vad_silence_s=.02, vad_preroll_s=.01, barge_in_confirm_s=.05)
    session, turns = await audio_attachment(config, unmuted=True, native_audio=True)
    playback = session.playback
    try:
        await capture_frames(session, 1, b"\x01\x00" * 160 + bytes(640))
        await next_started(turns)
        speech = ModelStreamEvent("audio", session.status()["output_epoch"], "native",
            payload=b"\x05\x00" * 1600, sample_rate=16000, channels=1)
        session.accept_speech(speech, action_epoch=session.action_epoch)
        await asyncio.wait_for(playback.entered.wait(), 1)
        await capture_frames(session, 2, b"\x06\x00" * 160)
        async def paused():
            while playback.pauses < 1 or not playback.paused.is_set():
                assert session.failure is None
                await asyncio.sleep(.001)
        await asyncio.wait_for(paused(), 1)
        await session.interrupt(reason="user")
        assert session.status()["barge_in"] == {"enabled": True, "phase": "idle",
            "pauses": 1, "resumes": 0, "confirmed": 0}
        assert session._paused_at is None and session._capture._candidate is None
        assert session.status()["hold_verified"] is True and session.failure is None
        assert playback.stopped >= 1 and session.status()["uncommitted_audio_bytes"] == 0
        async def idle():
            while session._playing is not None or session._active is not None:
                assert session.failure is None
                await asyncio.sleep(.001)
        await asyncio.wait_for(idle(), 1)
        assert session.status()["state"] == "listening"
    finally:
        turns.release.set()
        playback.release.set()
        await session.aclose()


@pytest.mark.asyncio
async def test_natural_playback_completion_sets_guard_tail_with_barge_in_enabled(dsp_backend):
    config = MediaStreamConfig(muted=False, audio_processing="webrtc", vad_start_s=.01,
                              vad_silence_s=.5, vad_preroll_s=.01, automatic_barge_in=True)
    session, turns = await audio_attachment(config, unmuted=True, native_audio=True)
    playback = session.playback
    try:
        await capture_frames(session, 1, b"\x01\x00" * 160 + bytes(320))
        await session.commit_audio()
        await next_started(turns)
        speech = ModelStreamEvent("audio", session.status()["output_epoch"], "native",
            payload=b"\x05\x00" * 1600, sample_rate=16000, channels=1)
        playback.release.set()
        session.accept_speech(speech, action_epoch=session.action_epoch)
        async def finished():
            while session.played_samples < 1600 or session._playing is not None:
                assert session.failure is None
                await asyncio.sleep(.001)
        await asyncio.wait_for(finished(), 1)
        assert session.status()["barge_in"]["enabled"] is True
        await capture_frames(session, 2, b"\x06\x00" * 160 + bytes(1600))
        assert session.status()["pending"] is False
        assert session.status()["uncommitted_audio_bytes"] == 0
        assert not turns.holds
        turns.release.set()
        await asyncio.sleep(.01)
        assert len(turns.calls) == 1 and session.failure is None
    finally:
        turns.release.set()
        playback.release.set()
        await session.aclose()


@pytest.mark.asyncio
async def test_without_host_dsp_speech_started_never_barges_in_over_playback():
    session, owner, factory, turns, playback, _ = await attachment(unmuted=True, config=MediaStreamConfig(
        enabled=True, muted=False, automatic_barge_in=True, operation_timeout_s=.5))
    session.start()
    try:
        await session.accept_transcript(transcript("goal", "explain the plan"))
        await next_started(turns)
        factory.instances["tts"].events.put_nowait(ModelStreamEvent("audio", 0,
            payload=b"\0" * 640, sample_rate=16000, channels=1))
        await asyncio.wait_for(playback.entered.wait(), 1)
        assert session.status()["state"] == "speaking"
        assert session.status()["automatic_barge_in"] is False
        assert session.status()["barge_in"]["enabled"] is False
        await factory.instances["asr"].events.put(ModelStreamEvent("speech_started", 0))
        await asyncio.sleep(.02)
        assert session.status()["state"] == "speaking"
        assert turns.holds == 0 and not turns.cancelled and playback.stopped == 0
        assert session.failure is None
        await session.interrupt()
        assert turns.holds == 1 and playback.stopped == 1
    finally:
        turns.release.set()
        playback.release.set()
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_host_vad_long_speech_splits_within_byte_budget_without_closing(dsp_backend):
    session, turns = await audio_attachment(MediaStreamConfig(muted=True, audio_processing="webrtc",
        max_audio_turn_bytes=960, vad_start_s=.01, vad_silence_s=.01, vad_preroll_s=.01))
    try:
        await capture_frames(session, 1, b"\x01\x00" * 480)
        await capture_frames(session, 2, b"\x02\x00" * 480)
        first = await next_started(turns)
        assert len(first.payload) == 960
        await capture_frames(session, 3, bytes(320))
        assert session.status()["pending"] and not session.status()["closed"]
        assert session.status()["uncommitted_audio_bytes"] == 0
        assert len(session._pending.event.payload) == 960  # No silence-only replacement after splitting.
    finally:
        await session.aclose()


@pytest.mark.asyncio
async def test_host_manual_commit_flushes_incomplete_pcm_without_loss(dsp_backend):
    session, turns = await audio_attachment(MediaStreamConfig(muted=True, audio_processing="webrtc",
        vad_start_s=.01, vad_silence_s=.01, vad_preroll_s=.01))
    try:
        await capture_frames(session, 1, b"\x01\x00" * 180)
        assert session.processor.status()["remainder_bytes"] == 40
        await session.commit_audio()
        event = await next_started(turns)
        assert len(event.payload) == 360 and event.payload[-40:] == b"\x01\x00" * 20
        assert session.processor.status()["remainder_bytes"] == 0
    finally:
        await session.aclose()


@pytest.mark.asyncio
async def test_delayed_native_capture_cannot_rebuild_audio_after_interrupt(dsp_backend):
    session, turns = await audio_attachment(MediaStreamConfig(muted=True, audio_processing="webrtc",
        vad_start_s=.01, vad_silence_s=.01, vad_preroll_s=.01))
    native = dsp_backend[0]
    native.block = True
    try:
        await session.store.publish(session.audio.stream_id, b"\x01\x00" * 160,
            sequence=1, source_identity="delayed", duration_s=.01)
        assert await asyncio.to_thread(native.entered.wait, 1)
        stopping = asyncio.create_task(session.interrupt())
        async def held():
            while not turns.holds:
                await asyncio.sleep(.001)
        await asyncio.wait_for(held(), 1)
        assert not stopping.done()  # Hold was requested before waiting on DSP reset.
        native.release.set()
        await stopping
        assert session.action_epoch == 1 and session.status()["hold_verified"] is True
        assert not session._audio_buffer and not session._pending and not turns.calls
    finally:
        native.release.set()
        await session.aclose()


@pytest.mark.asyncio
async def test_latency_is_first_exact_output_and_excludes_nested_human_waits(monkeypatch):
    from leapflow.engine.session import realtime
    from leapflow.llm.services import protocol
    from leapflow.llm.services.protocol import exclude_approval_wait

    now = [100.0]
    clock = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(realtime, "time", clock)
    monkeypatch.setattr(protocol, "time", clock)
    session, owner, _, turns, playback, _ = await attachment(unmuted=True, native_audio=True)

    async def respond(text, *, request_id, action_epoch):
        with exclude_approval_wait():
            now[0] = 102
            with exclude_approval_wait():
                now[0] = 104
            now[0] = 105
        now[0] = 106
        session.observe_output("first_text_ms", request_id="foreign", action_epoch=action_epoch)
        assert session.status()["latency"]["first_text_ms"] is None
        session.observe_output("first_text_ms", request_id=request_id, action_epoch=action_epoch)
        session.accept_speech(ModelStreamEvent("audio", 0, payload=bytes(640),
            sample_rate=16000, channels=1), action_epoch=action_epoch)
        now[0] = 110
        session.observe_output("first_text_ms", request_id=request_id, action_epoch=action_epoch)
        turns.started.put_nowait(text)
        await turns.release.wait()
        return "response"

    turns.respond = respond
    session.start()
    try:
        await session.accept_transcript(transcript("latency", "private instruction"))
        await next_started(turns)
        latency = session.status()["latency"]
        assert latency["input_boundary"] == "host_commit"
        assert latency["consent_wait_ms"] == 5000
        assert latency["first_text_ms"] == latency["first_audio_ms"] == 1000
        assert latency["percentiles"]["first_text_ms"] == {
            "sample_count": 1, "p50_ms": 1000, "p95_ms": 1000, "p99_ms": 1000}
        assert latency["source_sample_latency_ms"] is None
        assert latency["acoustic_output_latency_ms"] is None
        assert "private" not in repr(latency)
        await session.set_muted(True)
        session.accept_speech(ModelStreamEvent("audio", 0, payload=bytes(640),
            sample_rate=16000, channels=1), action_epoch=0)
        assert session.status()["latency"]["percentiles"]["first_audio_ms"]["sample_count"] == 1
    finally:
        turns.release.set()
        playback.release.set()
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_hold_latency_separates_request_delivery_from_response_and_is_bounded(monkeypatch):
    from leapflow.engine.session import realtime
    now = [100.0]
    monkeypatch.setattr(realtime, "time", SimpleNamespace(monotonic=lambda: now[0]))
    session, owner, _, turns, _, _ = await attachment(config=MediaStreamConfig(max_revision_ids=2))
    original = turns.hold

    async def hold():
        now[0] += .25
        return await original()

    turns.hold = hold
    try:
        await session._interrupt_lock.acquire()
        interruption = asyncio.create_task(session.interrupt())
        await asyncio.sleep(0)
        now[0] += .1
        session._interrupt_lock.release()
        await interruption
        latency = session.status()["latency"]
        assert latency["hold_request_ms"] == pytest.approx(100)
        assert latency["hold_response_ms"] == pytest.approx(250)
        assert latency["mechanical_stop_latency_ms"] is None
        for _ in range(4):
            await session.interrupt()
        assert session.status()["latency"]["percentiles"]["hold_request_ms"]["sample_count"] == 2
        assert session.status()["latency"]["percentiles"]["hold_response_ms"]["sample_count"] == 2
        assert session.status()["hold_verified"] is True
    finally:
        if session._interrupt_lock.locked():
            session._interrupt_lock.release()
        await session.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_human_wait_observers_are_isolated_and_overlapping_waits_are_not_double_counted(monkeypatch):
    from leapflow.llm.services import protocol
    now = [10.0]
    monkeypatch.setattr(protocol, "time", SimpleNamespace(monotonic=lambda: now[0]))
    with protocol.observe_approval_wait() as first:
        with protocol.exclude_approval_wait():
            now[0] = 12
            with protocol.observe_approval_wait() as other:
                with protocol.exclude_approval_wait():
                    now[0] = 14
                assert other.elapsed() == 2
            now[0] = 15
        assert first.elapsed() == 5
        assert other.elapsed() == 2
    with protocol.observe_approval_wait() as fresh:
        assert fresh.elapsed() == 0


@pytest.mark.asyncio
async def test_child_task_human_waits_measure_union_and_remain_scoped(monkeypatch):
    from leapflow.llm.services import protocol
    now = [10.0]
    monkeypatch.setattr(protocol, "time", SimpleNamespace(monotonic=lambda: now[0]))
    entered = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]

    async def child(index):
        with protocol.exclude_approval_wait():
            entered[index].set()
            await release[index].wait()

    with protocol.observe_approval_wait() as observation:
        first = asyncio.create_task(child(0))
        await entered[0].wait()
        now[0] = 12
        second = asyncio.create_task(child(1))
        await entered[1].wait()
        now[0] = 14
        release[0].set()
        await first
        assert observation.elapsed() == 4
        now[0] = 16
        release[1].set()
        await second
        assert observation.elapsed() == 6 and observation.depth == 0
    with protocol.observe_approval_wait() as fresh:
        assert fresh.elapsed() == 0


@pytest.mark.asyncio
async def test_latency_percentiles_do_not_mix_commit_and_processed_voice_boundaries():
    session, owner, _, _, _, _ = await attachment(config=MediaStreamConfig(max_revision_ids=2))
    try:
        session._latency["input_boundary"] = "host_commit"
        for value in (100.0, 200.0, 300.0):
            session._record_latency("first_text_ms", value)
        committed = session.status()["latency"]["percentiles"]["first_text_ms"]
        assert committed == {"sample_count": 2, "p50_ms": 200, "p95_ms": 300, "p99_ms": 300}
        session._latency["input_boundary"] = "host_processed_voiced_frame"
        assert session.status()["latency"]["percentiles"]["first_text_ms"]["sample_count"] == 0
        session._record_latency("first_text_ms", 50.0)
        voiced = session.status()["latency"]["percentiles"]["first_text_ms"]
        assert voiced == {"sample_count": 1, "p50_ms": 50, "p95_ms": 50, "p99_ms": 50}
        session._latency["input_boundary"] = "host_commit"
        assert session.status()["latency"]["percentiles"]["first_text_ms"] == committed
    finally:
        await session.aclose()
        await owner.aclose()
