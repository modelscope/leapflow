# Copyright (c) Alibaba, Inc. and its affiliates.
"""Scoped streaming contracts through the production private admission pipeline."""
import asyncio
import json
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from leapflow.domain.events import RecordScope
from leapflow.domain.media_stream import MediaFormat, MediaGap, MediaPacket, MediaStreamConfig
from leapflow.perception.media_stream import SessionMediaPump, SessionMediaStore
from leapflow.perception.media_context import SessionMediaContext
from leapflow.platform.event_bus import EventBus


class NoiseGate:
    def should_pass(self, event):
        return True


def store(*, config=None, clock=None, privacy=None):
    bus = EventBus(SimpleNamespace(), SimpleNamespace(), privacy_filter=privacy)
    owner = SessionMediaStore(RecordScope("profile", "workspace", "session"), bus,
        NoiseGate(), config or MediaStreamConfig(enabled=True), **({"clock": clock} if clock else {}))
    return owner, bus


@pytest.mark.asyncio
async def test_scoped_admission_is_private_and_references_cannot_be_forged():
    owner, bus = store()
    delivered = []
    bus.subscribe(delivered.append)
    stream = await owner.open_stream("camera", "rgb", MediaFormat("video", "jpeg", 10, 10))
    ref = await owner.publish(stream, b"frame", sequence=1, source_identity="native-1")
    assert owner.resolve(ref, scope=owner.scope) == b"frame"
    assert delivered == [] and bus._event_buffer == []
    assert len(ref.admission_id) == 64
    for scope, candidate in ((replace(owner.scope, session_id="other"), ref),
                             (owner.scope, replace(ref, sequence=2))):
        with pytest.raises(ValueError):
            owner.resolve(candidate, scope=scope)
    await owner.aclose()
    with pytest.raises(ValueError):
        owner.resolve(ref, scope=owner.scope)


@pytest.mark.asyncio
async def test_record_only_owner_reuses_admission_without_agent_memory():
    bus = EventBus(None, None)
    owner = SessionMediaStore(RecordScope("p", "w", "s"), bus, NoiseGate(), MediaStreamConfig())
    stream = await owner.open_stream("camera", "rgb", MediaFormat("video", "jpeg", 10, 10))
    ref = await owner.publish(stream, b"frame", sequence=1, source_identity="native-1")
    assert owner.resolve(ref, scope=owner.scope) == b"frame"
    with pytest.raises(RuntimeError, match="both memory providers"):
        await bus.handle_event("media.unscoped", {"event_class": "record"})
    assert not bus._event_buffer
    await owner.aclose()
    await bus.shutdown()


@pytest.mark.asyncio
async def test_latest_video_and_source_identity_do_not_claim_duplicate_fps():
    owner, _ = store()
    stream = await owner.open_stream("camera", "rgb", MediaFormat("video", "jpeg", 10, 10))
    slow = owner.subscribe(stream, scope=owner.scope)
    fast = owner.subscribe(stream, scope=owner.scope)
    events = fast.events()
    first = await owner.publish(stream, b"one", sequence=1, source_identity="source-1")
    assert await anext(events) == first
    assert await owner.publish(stream, b"one", sequence=2, source_identity="source-1") is None
    second = await owner.publish(stream, b"two", sequence=2, source_identity="source-2")
    assert await anext(events) == second
    assert await anext(slow.events()) == second
    assert slow.dropped == 1 and owner.status()["unique_ingested"] == 2
    assert owner.status()["capture_fps"] is None and owner.status()["provider_fps"] is None
    owner.restart(stream)
    with pytest.raises(ValueError):
        owner.resolve(second, scope=owner.scope)
    assert isinstance(await anext(events), MediaGap)
    await owner.aclose()
    await events.aclose()


@pytest.mark.asyncio
async def test_ordered_audio_has_reserved_gap_capacity_and_expiry():
    now = [10.0]
    owner, _ = store(config=MediaStreamConfig(enabled=True, audio_queue_s=.04), clock=lambda: now[0])
    stream = await owner.open_stream("microphone", "pcm", MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1))
    consumer = owner.subscribe(stream, scope=owner.scope)
    for sequence in range(1, 4):
        ref = await owner.publish(stream, b"\x00" * 640, sequence=sequence,
            source_identity=str(sequence), duration_s=.02)
    events = consumer.events()
    gap = await anext(events)
    assert gap.reason == "audio_overflow" and gap.dropped_duration_s == pytest.approx(.04)
    assert await anext(events) == ref
    now[0] += 3
    with pytest.raises(ValueError):
        owner.resolve(ref, scope=owner.scope)
    assert owner.status()["bytes"] == 0
    await owner.aclose()
    await events.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_reader", [False, True, "late"])
async def test_local_audio_backpressure_preserves_fast_reader_and_isolated_slow_gaps(slow_reader):
    owner, _ = store(config=MediaStreamConfig(audio_queue_s=.04))
    format = MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1)
    stream = await owner.open_stream("microphone", "pcm", format)
    fast = owner.subscribe(stream, scope=owner.scope)
    slow = owner.subscribe(stream, scope=owner.scope) if slow_reader is True else None
    captured = 0
    blocked = asyncio.Event()

    class Source:
        async def read(self):
            nonlocal captured
            captured += 1
            if captured > 6:
                await blocked.wait()
            return MediaPacket(bytes(640), captured, str(captured), format, owner.clock(),
                               0.0, duration_s=.02, identity_verified=True)

        async def aclose(self):
            blocked.set()

    pump = SessionMediaPump(owner, stream, Source())
    task = asyncio.create_task(pump.run())
    events = fast.events()
    try:
        await asyncio.sleep(.05)
        assert owner.received == 2 and not task.done()
        if slow_reader == "late":
            slow = owner.subscribe(stream, scope=owner.scope)
        received = []
        for _ in range(6):
            item = await asyncio.wait_for(anext(events), 1)
            assert not isinstance(item, MediaGap)
            received.append(item.sequence)
            await asyncio.sleep(.01)
        assert received == list(range(1, 7)) and fast.dropped == 0
        if slow is not None:
            gap = await anext(slow.events())
            assert isinstance(gap, MediaGap) and gap.reason == "audio_overflow"
            assert slow.dropped > 0
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await pump.aclose()
        await owner.aclose()
        await events.aclose()


@pytest.mark.asyncio
async def test_native_discontinuity_is_reported_before_waiting_on_full_reader():
    owner, _ = store(config=MediaStreamConfig(audio_queue_s=.04))
    format = MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1)
    stream = await owner.open_stream("microphone", "pcm", format)
    reader = owner.subscribe(stream, scope=owner.scope)
    for sequence in (1, 2):
        await owner.publish(stream, bytes(640), sequence=sequence,
                            source_identity=str(sequence), duration_s=.02)
    blocked, published = asyncio.Event(), asyncio.Event()

    class Source:
        async def read(self):
            if published.is_set():
                await blocked.wait()
            published.set()
            return MediaPacket(bytes(640), 3, "new-epoch", format, owner.clock(), 0.0,
                               duration_s=.02, discontinuity="audio_device_overflow")
        async def aclose(self):
            blocked.set()

    pump = SessionMediaPump(owner, stream, Source())
    task = asyncio.create_task(pump.run())
    try:
        await asyncio.wait_for(published.wait(), 1)
        await asyncio.sleep(.02)
        assert owner.received == 3 and not task.done()
        gap = await anext(reader.events())
        assert isinstance(gap, MediaGap) and gap.reason == "audio_device_overflow"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await pump.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_audio_capacity_wait_wakes_on_close_without_spinning():
    owner, _ = store(config=MediaStreamConfig(audio_queue_s=.02))
    stream = await owner.open_stream("mic", "pcm", MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1))
    reader = owner.subscribe(stream, scope=owner.scope)
    await owner.publish(stream, bytes(640), sequence=1, source_identity="one", duration_s=.02)
    waiting = asyncio.create_task(owner.wait_for_audio_space(stream, .02))
    try:
        await asyncio.sleep(.01)
        assert not waiting.done()
        await reader.aclose()
        await asyncio.wait_for(waiting, 1)
    finally:
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        await owner.aclose()


@pytest.mark.asyncio
async def test_pressure_is_bounded_and_close_wakes_waiters():
    owner, _ = store(config=MediaStreamConfig(enabled=True, max_bytes=6))
    stream = await owner.open_stream("camera", "rgb", MediaFormat("video", "jpeg", 10, 10))
    consumer = owner.subscribe(stream, scope=owner.scope)
    ref = await owner.publish(stream, b"aaaa", sequence=1, source_identity="1")
    await owner.publish(stream, b"bbbb", sequence=2, source_identity="2")
    assert owner.status()["bytes"] == 4
    with pytest.raises(ValueError):
        owner.resolve(ref, scope=owner.scope)
    events = consumer.events()
    assert (await anext(events)).reason == "buffer_pressure"
    await anext(events)
    await consumer.aclose()
    with pytest.raises(StopAsyncIteration):
        await anext(events)
    await owner.aclose()


@pytest.mark.asyncio
async def test_disabled_and_privacy_refused_streams_store_nothing():
    owner, _ = store(config=MediaStreamConfig(enabled=False))
    with pytest.raises(ValueError):
        await owner.open_stream("camera", "rgb", MediaFormat("video", "jpeg", 10, 10))

    class Privacy:
        def should_ingest(self, *args):
            return False

    owner, _ = store(privacy=Privacy())
    with pytest.raises(ValueError):
        await owner.open_stream("camera", "rgb", MediaFormat("video", "jpeg", 10, 10))
    assert owner.status()["streams"] == owner.status()["bytes"] == 0


@pytest.mark.asyncio
async def test_scene_samples_are_commit_bound_and_revalidated_without_persistence():
    now = [10.0]
    owner, bus = store(clock=lambda: now[0])
    scene = SessionMediaContext(owner, local_processing=True)
    stream = await owner.open_stream("camera", "rgb", MediaFormat("video", "raw:rgb8:stride=6:bigendian=0", 2, 2))
    first = await owner.publish(stream, bytes([255, 0, 0] * 4), sequence=1, source_identity="native:1",
        source_pts=90000, source_timebase=1 / 90000, clock_domain="camera-clock", clock_uncertainty_s=.01)
    selected = scene.select(now[0])
    now[0] += .1
    second = await owner.publish(stream, bytes([0, 0, 255] * 4), sequence=2, source_identity="2")
    assert selected == (first,) and scene.select(now[0]) == selected
    assert owner.video_references(scope=owner.scope, at_monotonic=10.0) == (first,)
    assert owner.video_references(scope=owner.scope, at_monotonic=now[0]) == (second,)
    inputs = await scene.prepare(selected)
    with pytest.raises(ValueError):
        scene.observation_metadata(replace(first, scope=RecordScope("profile", "foreign", "session")), at=10)
    assert inputs[0].data_url.startswith("data:image/png;base64,")
    assert scene.input_messages(session_id="session", supports_vision=True) == []
    with scene.bind(at=10.0, epoch=3, inputs=inputs):
        messages = scene.input_messages(session_id="session", supports_vision=True)
        assert any(part["type"] == "image_url" for part in messages[0]["content"])
        metadata = json.loads(messages[0]["content"][1]["text"])
        assert metadata["source_identity"] == "native:1" and metadata["sequence"] == 1
        assert metadata["source_pts"] == 90000 and metadata["source_timebase"] == 1 / 90000
        assert metadata["clock_domain"] == "camera-clock" and metadata["clock_uncertainty_s"] == .01
        assert metadata["arrival_age_at_commit_s"] == 0 and metadata["arrival_age_now_s"] == pytest.approx(.1)
        assert metadata["action_epoch"] == 3 and metadata["admission_id"] == first.admission_id
        assert scene.input_messages(session_id="other", supports_vision=True) == []
        assert not any(part["type"] == "image_url" for part in
                       scene.input_messages(session_id="session", supports_vision=False)[0]["content"])
        owner.restart(stream)
        stale = scene.input_messages(session_id="session", supports_vision=True)
        assert not any(part["type"] == "image_url" for part in stale[0]["content"])
        assert "source restarted" in str(stale)
    assert bus._event_buffer == []
    assert scene.input_messages(session_id="session", supports_vision=True) == []
    await scene.aclose()
    await owner.aclose()


@pytest.mark.asyncio
async def test_scene_scope_locality_and_decoded_layout_limits():
    owner, _ = store()
    stream = await owner.open_stream("camera", "rgb", MediaFormat("video", "raw:rgb8:stride=1:bigendian=0", 2, 2))
    ref = await owner.publish(stream, b"xx", sequence=1, source_identity="1")
    local = SessionMediaContext(owner, local_processing=True)
    assert not (await local.prepare((ref,)))[0].data_url
    remote = SessionMediaContext(owner, local_processing=False)
    assert "not admitted" in (await remote.prepare((ref,)))[0].unavailable
    with pytest.raises(ValueError):
        owner.video_references(scope=replace(owner.scope, session_id="other"), at_monotonic=owner.clock())
    with pytest.raises(ValueError):
        local.select(float("nan"))
    now = owner.clock()
    inputs = await remote.prepare((ref,))
    async def request():
        with remote.bind(at=now, epoch=0, inputs=inputs):
            await asyncio.sleep(0)
            return remote.input_messages(session_id="session", supports_vision=True)
    task = asyncio.create_task(request())
    assert remote.input_messages(session_id="session", supports_vision=True) == []
    assert "not admitted" in str(await task)
    await owner.aclose()


@pytest.mark.asyncio
async def test_scene_encoding_timeout_reserves_one_worker(monkeypatch):
    owner, _ = store(config=MediaStreamConfig(enabled=True, operation_timeout_s=.02))
    stream = await owner.open_stream("camera", "rgb", MediaFormat("video", "jpeg", 2, 2))
    ref = await owner.publish(stream, b"xx", sequence=1, source_identity="1")
    scene = SessionMediaContext(owner, local_processing=True)
    release = threading.Event()
    calls = []
    def encode(*args):
        calls.append(1)
        release.wait(2)
        return "data:image/png;base64,fixture"
    monkeypatch.setattr(scene, "_encode", encode)
    try:
        assert not (await scene.prepare((ref,)))[0].data_url
        assert "occupied" in (await scene.prepare((ref,)))[0].unavailable
        assert calls == [1]
    finally:
        release.set()
        await asyncio.shield(scene._encoding)
        await scene.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_audio_history_eviction_affects_only_unread_consumers():
    owner, _ = store(config=MediaStreamConfig(max_bytes=1280))
    stream = await owner.open_stream("mic", "pcm", MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1))
    fast, slow = (owner.subscribe(stream, scope=owner.scope) for _ in range(2))
    events = fast.events()
    try:
        for sequence in range(1, 4):
            waiting = asyncio.create_task(anext(events))
            await asyncio.sleep(0)
            ref = await owner.publish(stream, b"\0" * 640, sequence=sequence,
                                      source_identity=str(sequence), duration_s=.02)
            assert await waiting == ref
            assert owner.resolve(ref, scope=owner.scope) == b"\0" * 640
        assert fast.dropped == 0 and fast._gap is None
        gap = await anext(slow.events())
        assert gap.reason == "buffer_pressure" and gap.dropped_duration_s == pytest.approx(.02)
        assert slow.dropped == 1 and len(slow._items) == 2
        assert owner.status()["bytes"] == 1280
    finally:
        await events.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_repeated_audio_overflow_accumulates_nonoverlapping_loss():
    owner, _ = store(config=MediaStreamConfig(audio_queue_s=.04))
    stream = await owner.open_stream("mic", "pcm", MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1))
    consumer = owner.subscribe(stream, scope=owner.scope)
    for sequence in range(1, 6):
        await owner.publish(stream, b"\0" * 640, sequence=sequence, source_identity=str(sequence), duration_s=.02)
    events = consumer.events()
    try:
        gap = await anext(events)
        assert gap.dropped_duration_s == pytest.approx(.08) and consumer.dropped == 4
        assert (await anext(events)).sequence == 5
        owner.discontinue(stream, "upstream_loss")
        assert (await anext(events)).dropped_duration_s is None
    finally:
        await events.aclose()
        await owner.aclose()


@pytest.mark.asyncio
async def test_video_pressure_cannot_evict_in_use_or_unread_audio():
    owner, _ = store(config=MediaStreamConfig(max_bytes=1280))
    audio = await owner.open_stream("mic", "pcm", MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1))
    video = await owner.open_stream("camera", "rgb", MediaFormat("video", "jpeg", 10, 10))
    consumer = owner.subscribe(audio, scope=owner.scope)
    events = consumer.events()
    try:
        first = await owner.publish(audio, b"\0" * 640, sequence=1, source_identity="1", duration_s=.02)
        assert await anext(events) == first
        second = await owner.publish(audio, b"\0" * 640, sequence=2, source_identity="2", duration_s=.02)
        assert await owner.publish(video, b"x" * 1000, sequence=1, source_identity="v1") is None
        assert owner.resolve(first, scope=owner.scope) == b"\0" * 640
        assert owner.resolve(second, scope=owner.scope) == b"\0" * 640
        assert consumer._gap is None and consumer.dropped == 0
        assert await anext(events) == second
    finally:
        await events.aclose()
        await owner.aclose()


def test_realtime_defaults_enable_capabilities_without_acquiring_resources():
    config = MediaStreamConfig.from_json("{}")
    assert config.enabled and not config.muted
    assert not config.asr_service and not config.tts_service
    assert config.audio_processing == "auto" and not config.automatic_barge_in
    assert config.barge_in_confirm_s == 0.2
    assert config.speech_budget_s == 20.0 and config.speech_max_chars == 100
    assert config.vad_mode == 3 and config.vad_start_s == 0.2
    assert MediaStreamConfig(audio_turn_s=.01).audio_processing == "auto"
    assert MediaStreamConfig(audio_processing="off", audio_turn_s=.01).audio_processing == "off"


def test_realtime_default_audio_capture_format_is_config_driven():
    default = MediaStreamConfig.from_json("{}")
    assert default.audio_sample_rate == 48000 and default.audio_channels == 1
    assert default.audio_format() == MediaFormat("audio", "pcm_s16le", sample_rate=48000, channels=1)
    configured = MediaStreamConfig.from_json(json.dumps({"audio_sample_rate": 16000, "audio_channels": 1}))
    assert configured.audio_format() == MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1)


def test_default_vad_gate_rejects_transient_blips_and_admits_sustained_speech():
    from leapflow.perception.audio_turn import AudioTurnGate
    default = MediaStreamConfig()
    gate = AudioTurnGate(default)
    frame = b"\0" * 320
    assert not any(gate.feed(frame, True)[0] for _ in range(3))
    assert not gate.active
    started = [gate.feed(frame, True)[0] for _ in range(17)]
    assert sum(started) == 1 and gate.active
    ended = [gate.feed(frame, False)[2] for _ in range(50)]
    assert sum(ended) == 1 and not gate.active


@pytest.mark.parametrize("value", ['[]', '{"enabled": "true"}', '{"provider_fps": 0}',
    '{"audio_queue_s": NaN}', '{"max_bytes": true}', '{"unknown": 1}',
    '{"audio_processing": []}', '{"audio_processing": true}', '{"automatic_barge_in": 1}',
    '{"barge_in_confirm_s": 0}', '{"barge_in_confirm_s": NaN}', '{"barge_in_confirm_s": true}',
    '{"speech_budget_s": 0}', '{"speech_budget_s": NaN}', '{"speech_budget_s": true}',
    '{"speech_max_chars": 0}', '{"speech_max_chars": 1.5}', '{"speech_max_chars": true}',
    '{"audio_sample_rate": 0}', '{"audio_sample_rate": 48000.0}', '{"audio_channels": true}',
    '{"vad_silence_s": 0}', '{"vad_preroll_s": NaN}',
    '{"vad_mode": 4}', '{"vad_mode": -1}', '{"vad_mode": 1.0}', '{"vad_mode": true}',
    '{"audio_processing": "webrtc", "audio_turn_s": 0.1}',
    '{"audio_processing": "webrtc", "audio_channels": 2}',
    '{"audio_processing": "webrtc", "audio_sample_rate": 24000}'])
def test_stream_configuration_is_strict(value):
    with pytest.raises(ValueError):
        MediaStreamConfig.from_json(value)
