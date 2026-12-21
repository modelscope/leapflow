# Copyright (c) Alibaba, Inc. and its affiliates.
"""Audio lifecycle tests replace only the optional native-device boundary."""
import asyncio
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from leapflow.hardware.audio import DeviceAudioPlayback, DeviceAudioSource
from leapflow.hardware.transport import TransportError


class NativeStream:
    def __init__(self, **kwargs):
        self.options = kwargs
        self.started = False
        self.closed = False
        self.aborted = threading.Event()
        self.polled = threading.Event()
        self.overflow = False
        self.available_frames = 1 << 20
        self.reads = 0
        self.written = []
        self.latency = .02
        self.next_capture = 0.0

    @property
    def read_available(self):
        if self.available_frames <= 0:
            self.polled.set()
        return self.available_frames if time.monotonic() >= self.next_capture else 0

    @property
    def write_available(self):
        if self.available_frames <= 0:
            self.polled.set()
        return self.available_frames

    def start(self):
        self.started = True
        self.next_capture = time.monotonic() + self.options.get("blocksize", 0) / self.options["samplerate"]

    def read(self, frames):
        # CoreAudio's blocking read spins forever on an empty ring buffer even
        # after abort; the source may enter native read only for ready frames.
        assert 0 < frames <= self.available_frames
        self.reads += 1
        self.next_capture = time.monotonic() + frames / self.options["samplerate"]
        return b"\0" * (frames * self.options["channels"] * 2), self.overflow

    def write(self, payload):
        frame_bytes = (self.options.get("channels") or 1) * 2
        frames = len(payload) // frame_bytes
        assert 0 < frames <= self.available_frames
        self.written.append(payload)

    def abort(self):
        self.aborted.set()

    def close(self):
        self.closed = True


@pytest.fixture
def backend(monkeypatch):
    opened = []
    def factory(**kwargs):
        stream = NativeStream(**kwargs)
        opened.append(stream)
        return stream
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(
        RawInputStream=factory, RawOutputStream=factory, PortAudioError=OSError))
    return opened


@pytest.mark.asyncio
async def test_capture_is_lazy_ordered_and_reports_sample_gaps(backend):
    source = DeviceAudioSource("declared mic", sample_rate=16000, channels=1, chunk_s=.02, source_epoch="open")
    assert not backend
    await source.open()
    first = await source.read()
    assert first.duration_s == .02 and first.source_identity == "open:0:0:320"
    assert first.identity_verified and first.source_pts is None
    backend[0].overflow = True
    gap = await source.read()
    assert gap.discontinuity == "audio_device_overflow" and gap.source_identity == "open:1:0:320"
    await source.aclose()
    assert backend[0].closed and backend[0].aborted.is_set()
    with pytest.raises(TransportError):
        await source.read()


@pytest.mark.asyncio
async def test_capture_survives_event_loop_stall_with_bounded_sample_handoff(backend):
    source = await DeviceAudioSource(1, sample_rate=16000, channels=1, chunk_s=.02,
                                    source_epoch="stall", max_buffer_bytes=6400).open()
    try:
        first = await source.read()
        before = backend[0].reads
        # Reproduce a synchronous tool/DB stall on the session loop. The native
        # reader must continue, retain ordered samples, and not invent a gap.
        time.sleep(.12)
        assert backend[0].reads >= before + 3
        packets = [await source.read() for _ in range(4)]
        assert [p.sequence for p in packets] == list(range(first.sequence + 1, first.sequence + 5))
        assert not any(p.discontinuity for p in packets)
        assert source._buffer_bytes <= source._buffer_limit
        assert packets[0].arrival_monotonic < time.monotonic() - .05
    finally:
        reader = source._reader
        await source.aclose()
    assert source.closed and reader is not None and not reader.is_alive()


@pytest.mark.asyncio
async def test_capture_handoff_overflow_is_explicit_and_close_joins_reader(backend):
    source = await DeviceAudioSource(1, sample_rate=16000, channels=1, chunk_s=.02,
                                    source_epoch="bounded", max_buffer_bytes=1280).open()
    try:
        await source.read()
        time.sleep(.12)
        packet = await source.read()
        assert packet.discontinuity == "audio_capture_overflow"
        assert source._buffer_bytes <= 1280
    finally:
        await source.aclose()
    assert source.closed and source._reader is None and not source._packets


@pytest.mark.asyncio
@pytest.mark.parametrize("failure,code", [(OSError("device gone"), "media_source_lost"),
    (TypeError("broken native adapter"), "internal_defect")])
async def test_capture_worker_failure_reaches_reader_and_releases_native_owner(backend, monkeypatch, failure, code):
    def fail_read(self, frames):
        raise failure
    monkeypatch.setattr(NativeStream, "read", fail_read)
    source = await DeviceAudioSource(1, sample_rate=16000, channels=1, chunk_s=.02,
                                    source_epoch="failure").open()
    try:
        with pytest.raises(TransportError) as error:
            await asyncio.wait_for(source.read(), 1)
        assert error.value.failure_code == code and error.value.__cause__ is failure
    finally:
        await source.aclose()
    assert source.closed and backend[0].closed


@pytest.mark.asyncio
async def test_capture_worker_start_failure_disposes_native_owner(backend, monkeypatch):
    start = threading.Thread.start
    def fail_start(self):
        if self.name.startswith("audio-capture-"):
            raise RuntimeError("worker unavailable")
        return start(self)
    monkeypatch.setattr(threading.Thread, "start", fail_start)
    source = DeviceAudioSource(1, sample_rate=16000, channels=1, chunk_s=.02, source_epoch="failure")
    with pytest.raises(RuntimeError, match="worker unavailable"):
        await source.open()
    await source.aclose()
    assert source.closed and backend[0].closed and backend[0].aborted.is_set()


@pytest.mark.asyncio
async def test_capture_close_aborts_outstanding_native_read(backend):
    source = await DeviceAudioSource(1, sample_rate=16000, channels=1, chunk_s=.02, source_epoch="open").open()
    native = backend[0]
    native.available_frames = 0
    reader = asyncio.create_task(source.read())
    assert await asyncio.to_thread(native.polled.wait, 1)
    await asyncio.wait_for(source.aclose(), 1)
    with pytest.raises(TransportError):
        await reader
    assert native.closed and native.aborted.is_set() and native.reads == 0


@pytest.mark.asyncio
async def test_playback_reuses_output_and_stop_discards_blocked_write(backend):
    output = DeviceAudioPlayback("speaker")
    assert not backend
    await output.play(b"\0" * 640, sample_rate=16000, channels=1)
    await output.play(b"\0" * 640, sample_rate=16000, channels=1)
    assert len(backend) == 1 and len(backend[0].written) == 2
    backend[0].available_frames = 0
    playing = asyncio.create_task(output.play(b"\0" * 640, sample_rate=16000, channels=1))
    assert await asyncio.to_thread(backend[0].polled.wait, 1)
    await output.stop()
    await playing
    assert backend[0].closed and backend[0].aborted.is_set() and len(backend[0].written) == 2
    await output.aclose()


@pytest.mark.asyncio
async def test_failed_capture_close_retains_exact_microphone_owner(backend, monkeypatch):
    from leapflow.domain.media_stream import MediaFormat

    transport, context = microphone_transport()
    await transport.open(context)
    format = MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1)
    source = await transport.open_media_source("pcm", format=format, timeout_s=1, max_bytes=640)
    stream = backend[0]
    close = stream.close
    def fail_close():
        raise OSError("native close unverified")
    monkeypatch.setattr(stream, "close", fail_close)
    try:
        with pytest.raises(OSError, match="close unverified"):
            await transport.halt()
        assert not source.closed and source._stream is stream
        assert (await transport.probe()).metadata["audio_capturing"]
        with pytest.raises(TransportError) as error:
            await transport.open_media_source("pcm", format=format, timeout_s=1, max_bytes=640)
        assert error.value.failure_code == "media_source_busy" and len(backend) == 1
        with pytest.raises(TransportError):
            await source.read()
        monkeypatch.setattr(stream, "close", close)
        await transport.halt()
        assert source.closed and stream.closed and source._stream is None
    finally:
        monkeypatch.setattr(stream, "close", close)
        await transport.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", ["capture", "release"])
async def test_held_source_explicit_close_retries_failed_exact_cleanup(backend, monkeypatch, failed):
    from leapflow.llm.services.composition import _HeldMediaSource

    source = await DeviceAudioSource(1, sample_rate=16000, channels=1, chunk_s=.02, source_epoch="open").open()
    native = backend[0]
    close = native.close
    releases = []
    retry = False
    async def release():
        releases.append(True)
        if failed == "release" and not retry:
            raise OSError("registry disposal unverified")
        return True
    def fail_close():
        raise OSError("native disposal unverified")
    if failed == "capture":
        monkeypatch.setattr(native, "close", fail_close)
    held = _HeldMediaSource(source, release)
    try:
        with pytest.raises(OSError, match="disposal unverified"):
            await held.aclose()
        assert len(releases) == (0 if failed == "capture" else 1)
        retry = True
        monkeypatch.setattr(native, "close", close)
        await asyncio.gather(held.aclose(), held.aclose())
        assert source.closed and native.closed and len(backend) == 1
        assert len(releases) == (1 if failed == "capture" else 2)
    finally:
        monkeypatch.setattr(native, "close", close)
        await source.aclose()


@pytest.mark.asyncio
async def test_failed_playback_close_keeps_handle_until_verified_retry(backend, monkeypatch):
    output = DeviceAudioPlayback("speaker")
    await output.play(bytes(640), sample_rate=16000, channels=1)
    stream = backend[0]
    close = stream.close
    def fail_close():
        raise OSError("native close unverified")
    monkeypatch.setattr(stream, "close", fail_close)
    try:
        with pytest.raises(OSError, match="close unverified"):
            await output.stop()
        assert output._stream is stream
        with pytest.raises(OSError, match="close unverified"):
            await output.play(bytes(640), sample_rate=24000, channels=1)
        assert len(backend) == 1 and len(stream.written) == 1
        monkeypatch.setattr(stream, "close", close)
        await output.aclose()
        assert output._stream is None and stream.closed
    finally:
        monkeypatch.setattr(stream, "close", close)
        await output.aclose()


@pytest.mark.asyncio
async def test_absent_optional_dependency_is_typed_and_does_not_activate(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    source = DeviceAudioSource(1, sample_rate=16000, channels=1, chunk_s=.02, source_epoch="open")
    with pytest.raises(TransportError) as error:
        await source.open()
    assert error.value.failure_code == "media_capability_unavailable"
    assert source._stream is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["capture", "playback"])
async def test_close_during_native_start_never_publishes_late_device(monkeypatch, kind):
    entered, release = threading.Event(), threading.Event()
    opened = []

    class SlowStart(NativeStream):
        def start(self):
            entered.set()
            assert release.wait(2)
            super().start()

    def factory(**kwargs):
        stream = SlowStart(**kwargs)
        opened.append(stream)
        return stream

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(
        RawInputStream=factory, RawOutputStream=factory, PortAudioError=OSError))
    device = (DeviceAudioSource(1, sample_rate=16000, channels=1, chunk_s=.02, source_epoch="open")
              if kind == "capture" else DeviceAudioPlayback(1))
    operation = asyncio.create_task(device.open() if kind == "capture" else
                                    device.play(b"\0" * 640, sample_rate=16000, channels=1))
    assert await asyncio.to_thread(entered.wait, 1)
    closing = asyncio.create_task(device.aclose())
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(operation, closing, return_exceptions=True)
    assert not isinstance(results[1], BaseException)
    assert opened[0].closed and device._stream is None
    assert not opened[0].written


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["capture", "playback"])
@pytest.mark.parametrize("failure_mode", ["start", "cancel", "cancel_twice", "revoked"])
async def test_failed_open_cleanup_retains_exact_native_owner(monkeypatch, kind, failure_mode):
    entered, release = threading.Event(), threading.Event()
    opened = []

    class FailedOpening(NativeStream):
        fail_close = True

        def start(self):
            entered.set()
            assert release.wait(2)
            if failure_mode == "start":
                raise OSError("native start failed")
            super().start()

        def close(self):
            if self.fail_close:
                raise OSError("opening close unverified")
            super().close()

    def factory(**kwargs):
        stream = FailedOpening(**kwargs)
        opened.append(stream)
        return stream

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(
        RawInputStream=factory, RawOutputStream=factory, PortAudioError=OSError))
    device = (DeviceAudioSource(0, sample_rate=48000, channels=1, chunk_s=.02, source_epoch="open")
              if kind == "capture" else DeviceAudioPlayback(1))
    operation = asyncio.create_task(device.open() if kind == "capture" else
                                   device.play(bytes(960), sample_rate=24000, channels=1))
    assert await asyncio.to_thread(entered.wait, 1)
    closing = None
    if failure_mode in {"cancel", "cancel_twice"}:
        operation.cancel()
        await asyncio.sleep(0)
        if failure_mode == "cancel_twice":
            operation.cancel()
            await asyncio.sleep(0)
    elif failure_mode == "revoked":
        closing = asyncio.create_task(device.aclose())
        await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(operation, *([closing] if closing else []), return_exceptions=True)
    stream = opened[0]
    try:
        assert isinstance(results[0], BaseException) or failure_mode == "revoked"
        assert device._stream is stream and not stream.closed
        if kind == "capture":
            assert not device.closed
            with pytest.raises(TransportError):
                await device.read()
            with pytest.raises((ValueError, TransportError)):
                await device.open()
        else:
            with pytest.raises((OSError, TransportError)):
                await device.play(bytes(960), sample_rate=24000, channels=1)
        assert len(opened) == 1 and not stream.written
    finally:
        stream.fail_close = False
        await device.aclose()
    assert stream.closed and device._stream is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["capture", "playback"])
@pytest.mark.parametrize("cancel_phase", ["start", "close"])
async def test_repeated_startup_cancellation_drains_native_disposal(monkeypatch, kind, cancel_phase):
    started, release_start = threading.Event(), threading.Event()
    closing, release_close = threading.Event(), threading.Event()
    opened = []

    class SlowDisposal(NativeStream):
        def start(self):
            started.set()
            assert release_start.wait(2)
            super().start()

        def close(self):
            closing.set()
            assert release_close.wait(2)
            super().close()

    def factory(**kwargs):
        stream = SlowDisposal(**kwargs)
        opened.append(stream)
        return stream

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(
        RawInputStream=factory, RawOutputStream=factory, PortAudioError=OSError))
    device = (DeviceAudioSource(0, sample_rate=48000, channels=1, chunk_s=.02, source_epoch="open")
              if kind == "capture" else DeviceAudioPlayback(1))
    operation = asyncio.create_task(device.open() if kind == "capture" else
                                   device.play(bytes(960), sample_rate=24000, channels=1))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        operation.cancel()
        await asyncio.sleep(0)
        if cancel_phase == "start":
            operation.cancel()
            await asyncio.sleep(0)
        assert not operation.done()
        release_start.set()
        assert await asyncio.to_thread(closing.wait, 1)
        if cancel_phase == "close":
            operation.cancel()
            await asyncio.sleep(0)
            operation.cancel()
            await asyncio.sleep(0)
        assert not operation.done() and device._stream is opened[0]
    finally:
        release_start.set()
        release_close.set()
        results = await asyncio.gather(operation, return_exceptions=True)
        await device.aclose()
    assert isinstance(results[0], asyncio.CancelledError)
    assert opened[0].closed and device._stream is None and not opened[0].written
    if kind == "capture":
        assert device.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["capture", "playback"])
@pytest.mark.parametrize("phase", ["abort", "close"])
async def test_repeated_close_cancellation_drains_exact_native_owner(monkeypatch, kind, phase):
    entered, release = threading.Event(), threading.Event()
    opened = []

    class SlowClose(NativeStream):
        abort_calls = 0
        close_calls = 0

        def abort(self):
            self.abort_calls += 1
            if phase == "abort":
                entered.set()
                assert release.wait(2)
            super().abort()

        def close(self):
            self.close_calls += 1
            if phase == "close":
                entered.set()
                assert release.wait(2)
            super().close()

    def factory(**kwargs):
        stream = SlowClose(**kwargs)
        opened.append(stream)
        return stream

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(
        RawInputStream=factory, RawOutputStream=factory, PortAudioError=OSError))
    device = (DeviceAudioSource(0, sample_rate=48000, channels=1, chunk_s=.02, source_epoch="open")
              if kind == "capture" else DeviceAudioPlayback(1))
    if kind == "capture":
        await device.open()
    else:
        await device.play(bytes(960), sample_rate=24000, channels=1)
    closing = asyncio.create_task(device.aclose())
    repeated = None
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        closing.cancel()
        await asyncio.sleep(0)
        closing.cancel()
        await asyncio.sleep(0)
        repeated = asyncio.create_task(device.aclose())
        await asyncio.sleep(.02)
        assert not closing.done() and not repeated.done()
        assert device._stream is opened[0] and not opened[0].closed
        assert opened[0].abort_calls == 1 and opened[0].close_calls <= 1
    finally:
        release.set()
        results = await asyncio.gather(closing, *([repeated] if repeated else []), return_exceptions=True)
        await device.aclose()
    assert isinstance(results[0], asyncio.CancelledError)
    assert not isinstance(results[1], BaseException)
    assert opened[0].closed and device._stream is None
    assert opened[0].abort_calls == opened[0].close_calls == 1


def microphone_transport(**config):
    from leapflow.hardware.context import Channel, HardwareContext, TransportRef
    from leapflow.hardware.transports.media import MediaTransport

    values = {"kind": "microphone", "audio_device": "declared mic", **config}
    context = HardwareContext("mic", transport=TransportRef("media", values),
        channels=(Channel("pcm", "read", "audio", "pcm16"),))
    return MediaTransport(values), context


@pytest.mark.asyncio
async def test_media_transport_failed_open_retains_source_until_verified_close(backend, monkeypatch):
    from leapflow.domain.media_stream import MediaFormat

    transport, context = microphone_transport()
    await transport.open(context)
    format = MediaFormat("audio", "pcm_s16le", sample_rate=48000, channels=1)
    def fail_start(self):
        raise OSError("native start failed")
    def fail_close(self):
        raise OSError("opening close unverified")
    close = NativeStream.close
    monkeypatch.setattr(NativeStream, "start", fail_start)
    monkeypatch.setattr(NativeStream, "close", fail_close)
    try:
        with pytest.raises((OSError, TransportError)):
            await transport.open_media_source("pcm", format=format, timeout_s=1, max_bytes=1920)
        assert transport._audio_source is not None and transport._audio_source._stream is backend[0]
        assert (await transport.probe()).metadata["audio_capturing"]
        with pytest.raises(TransportError) as error:
            await transport.open_media_source("pcm", format=format, timeout_s=1, max_bytes=1920)
        assert error.value.failure_code == "media_source_busy" and len(backend) == 1
    finally:
        monkeypatch.setattr(NativeStream, "close", close)
        await transport.close()
    assert backend[0].closed and not (await transport.probe()).metadata["audio_capturing"]


@pytest.mark.asyncio
async def test_media_transport_pcm_is_lazy_exclusive_and_halt_releases(backend):
    from leapflow.domain.media_stream import MediaFormat

    transport, context = microphone_transport()
    await transport.open(context)
    assert not backend and not (await transport.probe()).metadata["audio_capturing"]
    format = MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1)
    try:
        source = await transport.open_media_source("pcm", format=format, timeout_s=1, max_bytes=640)
        assert (await transport.probe()).metadata["audio_capturing"]
        assert len((await source.read()).payload) == 640
        for operation in (transport.open_media_source("pcm", format=format, timeout_s=1, max_bytes=640),
                          transport.read("pcm")):
            with pytest.raises(TransportError) as error:
                await operation
            assert error.value.failure_code == "media_source_busy"
        assert len(backend) == 1
        await transport.halt()
        assert source.closed and backend[0].closed
        assert not (await transport.probe()).metadata["audio_capturing"]
        replacement = await transport.open_media_source("pcm", format=format, timeout_s=1, max_bytes=640)
        assert replacement.source_epoch != source.source_epoch
        await replacement.aclose()
        again = await transport.open_media_source("pcm", format=format, timeout_s=1, max_bytes=640)
        await transport.close()
        assert again.closed and all(stream.closed for stream in backend)
    finally:
        await transport.close()


@pytest.fixture
def dsp_backend(monkeypatch):
    native = []
    class Frame:
        def __init__(self, data, sample_rate, num_channels, samples_per_channel):
            assert len(data) == samples_per_channel * num_channels * 2
            self.data = memoryview(bytearray(data)).cast("h")
            self.sample_rate, self.num_channels = sample_rate, num_channels
    class APM:
        def __init__(self, **kwargs):
            self.options = kwargs
            self.thread = threading.get_ident()
            self.capture, self.reverse, self.delays = [], [], []
            self.block = False
            self.entered, self.release = threading.Event(), threading.Event()
            native.append(self)
        def process_stream(self, frame):
            assert threading.get_ident() == self.thread
            self.entered.set()
            if self.block:
                assert self.release.wait(2)
            if frame.data[0]:
                frame.data[0] = 2
            self.capture.append(frame.data.tobytes())
        def process_reverse_stream(self, frame):
            assert threading.get_ident() == self.thread
            assert len(frame.data) == frame.sample_rate // 100 * frame.num_channels
            self.reverse.append(frame.data.tobytes())
        def set_stream_delay_ms(self, delay):
            self.delays.append(delay)
    class VAD:
        modes: list[int] = []
        def __init__(self, mode=0):
            self.mode = mode
            self.modes.append(mode)
        def is_speech(self, pcm, rate):
            assert rate in (8000, 16000, 32000, 48000) and len(pcm) == rate // 100 * 2
            return bool(any(pcm))
    class Resampler:
        def __init__(self, input_rate, output_rate, *, num_channels):
            self.rate, self.channels = output_rate, num_channels
        def push(self, frame):
            samples = self.rate // 100
            return [Frame(bytes(samples * self.channels * 2), self.rate, self.channels, samples)]
    monkeypatch.setitem(sys.modules, "livekit", SimpleNamespace(rtc=SimpleNamespace(
        AudioFrame=Frame, AudioProcessingModule=APM, AudioResampler=Resampler)))
    monkeypatch.setitem(sys.modules, "webrtcvad", SimpleNamespace(Vad=VAD))
    return native


@pytest.mark.asyncio
async def test_host_dsp_normalizes_bounded_frames_flushes_and_resamples_reverse(dsp_backend):
    from leapflow.domain.media_stream import MediaFormat, MediaStreamConfig
    from leapflow.hardware.audio_processing import WebRTCAudioProcessor
    format = MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1)
    processor = await WebRTCAudioProcessor.create(MediaStreamConfig(audio_processing="webrtc"), format)
    try:
        assert dsp_backend[0].options == dict(echo_cancellation=True, noise_suppression=True, high_pass_filter=True)
        assert await processor.capture(b"\x01\x00" * 80, format=format) == ()
        blocks = await processor.capture(b"\x01\x00" * 100, format=format)
        assert len(blocks) == 1 and blocks[0][1] and blocks[0][0][:2] == b"\x02\x00"
        assert processor.status()["remainder_bytes"] == 40
        assert await processor.flush_capture() == b"\x01\x00" * 20
        await processor.render(bytes(480), sample_rate=24000, channels=1, delay_ms=20)
        assert len(dsp_backend[0].reverse[-1]) == 320
        assert processor.status()["render_frames"] == 1 and not processor.status()["aec_qualified"]
        assert processor.status()["vad_mode"] == 3
        assert sys.modules["webrtcvad"].Vad.modes == [3]
        with pytest.raises(TransportError):
            await processor.capture(bytes(1024 * 1024 + 2), format=format)
        with pytest.raises(TransportError):
            await processor.render(bytes(640), sample_rate=16000, channels=1, delay_ms=0)
        await processor.reset()
        assert len(dsp_backend) == 2 and not processor.status()["remainder_bytes"]
        assert sys.modules["webrtcvad"].Vad.modes == [3, 3]
    finally:
        await processor.aclose()
    assert processor._executor is None and processor.status()["closed"]
    with pytest.raises(TransportError):
        await processor.capture(bytes(320), format=format)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancellations", [1, 3])
async def test_host_dsp_cancel_and_close_drain_exact_native_worker(dsp_backend, cancellations):
    from leapflow.domain.media_stream import MediaFormat, MediaStreamConfig
    from leapflow.hardware.audio_processing import WebRTCAudioProcessor
    format = MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1)
    processor = await WebRTCAudioProcessor.create(MediaStreamConfig(), format)
    native = dsp_backend[0]
    native.block = True
    capture = asyncio.create_task(processor.capture(bytes(320), format=format))
    assert await asyncio.to_thread(native.entered.wait, 1)
    with pytest.raises(TransportError) as duplicate:
        await processor.capture(bytes(320), format=format)
    assert duplicate.value.failure_code == "media_source_busy"
    closing = None
    try:
        for _ in range(cancellations):
            capture.cancel()
            if closing is None:
                closing = asyncio.create_task(processor.aclose())
            await asyncio.sleep(.01)
            assert not capture.done() and not closing.done()
            assert processor._lock.locked() and processor._capture_lock.locked()
            assert not processor.status()["closed"] and processor._executor is not None
            with pytest.raises(TransportError) as duplicate:
                await processor.capture(bytes(320), format=format)
            assert duplicate.value.failure_code == "media_source_busy"
    finally:
        native.release.set()
        results = await asyncio.gather(capture, closing, return_exceptions=True)
        await processor.aclose()
    assert isinstance(results[0], asyncio.CancelledError) and results[1] is None
    assert processor._executor is None and processor.status()["closed"]


@pytest.mark.asyncio
async def test_host_dsp_repeated_startup_cancel_drains_initialized_native_worker(dsp_backend, monkeypatch):
    from leapflow.domain.media_stream import MediaFormat, MediaStreamConfig
    from leapflow.hardware.audio_processing import WebRTCAudioProcessor

    rtc = sys.modules["livekit"].rtc
    initialize = rtc.AudioProcessingModule
    entered, release = threading.Event(), threading.Event()
    def blocked_initialize(**kwargs):
        native = initialize(**kwargs)
        entered.set()
        assert release.wait(2)
        return native
    monkeypatch.setattr(rtc, "AudioProcessingModule", blocked_initialize)
    creating = asyncio.create_task(WebRTCAudioProcessor.create(MediaStreamConfig(), MediaFormat(
        "audio", "pcm_s16le", sample_rate=16000, channels=1)))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        for _ in range(3):
            creating.cancel()
            await asyncio.sleep(.01)
            assert not creating.done()
    finally:
        release.set()
        results = await asyncio.gather(creating, return_exceptions=True)
    assert isinstance(results[0], asyncio.CancelledError) and len(dsp_backend) == 1
    assert not any(thread.ident == dsp_backend[0].thread for thread in threading.enumerate())


@pytest.mark.asyncio
async def test_host_dsp_repeated_close_retains_executor_until_shutdown(dsp_backend, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from leapflow.domain.media_stream import MediaFormat, MediaStreamConfig
    from leapflow.hardware.audio_processing import WebRTCAudioProcessor

    format = MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1)
    processor = await WebRTCAudioProcessor.create(MediaStreamConfig(), format)
    executor = processor._executor
    entered, release = threading.Event(), threading.Event()
    shutdown = ThreadPoolExecutor.shutdown
    calls = []
    def blocked_shutdown(self, *args, **kwargs):
        if self is executor:
            calls.append(True)
            entered.set()
            assert release.wait(2)
        return shutdown(self, *args, **kwargs)
    monkeypatch.setattr(ThreadPoolExecutor, "shutdown", blocked_shutdown)
    closing = asyncio.create_task(processor.aclose())
    again = None
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        again = asyncio.create_task(processor.aclose())
        for _ in range(3):
            closing.cancel()
            await asyncio.sleep(.01)
            assert not closing.done() and not again.done()
            assert processor._executor is executor and not processor.status()["closed"]
            assert not processor.status()["available"]
        with pytest.raises(TransportError) as failure:
            await processor.capture(bytes(320), format=format)
        assert failure.value.failure_code == "media_source_closed"
    finally:
        release.set()
        results = await asyncio.gather(closing, *([again] if again is not None else []), return_exceptions=True)
        await processor.aclose()
    assert isinstance(results[0], asyncio.CancelledError) and results[1] is None
    assert calls == [True] and processor._executor is None and processor.status()["closed"]
    assert all(not thread.is_alive() for thread in executor._threads)


@pytest.mark.asyncio
async def test_host_dsp_missing_dependency_degrades_auto_but_refuses_explicit(monkeypatch):
    from leapflow.domain.media_stream import MediaFormat, MediaStreamConfig
    from leapflow.hardware.audio_processing import WebRTCAudioProcessor
    monkeypatch.setitem(sys.modules, "livekit", None)
    format = MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1)
    processor = await WebRTCAudioProcessor.create(MediaStreamConfig(), format)
    assert not processor.status()["available"] and "leapflow[audio]" in processor.status()["reason"]
    assert processor._executor is None
    await processor.aclose()
    with pytest.raises(TransportError) as failure:
        await WebRTCAudioProcessor.create(MediaStreamConfig(audio_processing="webrtc"), format)
    assert failure.value.failure_code == "media_capability_unavailable"
    disabled = await WebRTCAudioProcessor.create(MediaStreamConfig(audio_processing="off"), format)
    assert disabled.status()["reason"] == "disabled" and disabled._executor is None
    await disabled.aclose()
    unsupported = await WebRTCAudioProcessor.create(MediaStreamConfig(), MediaFormat(
        "audio", "pcm_s16le", sample_rate=24000, channels=1))
    assert not unsupported.status()["available"] and unsupported._executor is None
    await unsupported.aclose()


@pytest.mark.asyncio
async def test_playback_pause_suspends_paced_blocks_and_resumes_at_offset(backend, dsp_backend):
    from leapflow.domain.media_stream import MediaFormat, MediaStreamConfig
    from leapflow.hardware.audio_processing import WebRTCAudioProcessor
    processor = await WebRTCAudioProcessor.create(MediaStreamConfig(), MediaFormat(
        "audio", "pcm_s16le", sample_rate=16000, channels=1))
    output = DeviceAudioPlayback("speaker")
    output.bind_processor(processor)
    payload = bytes(range(200)) * 8
    try:
        playing = asyncio.create_task(output.play(payload, sample_rate=16000, channels=1))
        while not backend or not backend[0].written:
            await asyncio.sleep(.001)
        await output.pause()
        await asyncio.sleep(.03)
        held = len(backend[0].written)
        assert 0 < held < len(payload) // 320
        await asyncio.sleep(.08)
        assert len(backend[0].written) == held
        await output.resume()
        await asyncio.wait_for(playing, 2)
        written = backend[0].written
        assert len(written) == len(payload) // 320
        assert b"".join(written) == payload
        assert len(dsp_backend[0].reverse) == len(written)
    finally:
        await output.aclose()
        await processor.aclose()


@pytest.mark.asyncio
async def test_stop_while_paused_discards_remaining_payload(backend, dsp_backend):
    from leapflow.domain.media_stream import MediaFormat, MediaStreamConfig
    from leapflow.hardware.audio_processing import WebRTCAudioProcessor
    processor = await WebRTCAudioProcessor.create(MediaStreamConfig(), MediaFormat(
        "audio", "pcm_s16le", sample_rate=16000, channels=1))
    output = DeviceAudioPlayback("speaker")
    output.bind_processor(processor)
    try:
        playing = asyncio.create_task(output.play(bytes(1600), sample_rate=16000, channels=1))
        while not backend or not backend[0].written:
            await asyncio.sleep(.001)
        await output.pause()
        await asyncio.sleep(.03)
        held = len(backend[0].written)
        await output.stop()
        await asyncio.wait_for(playing, 2)
        assert 0 < held < 5 and len(backend[0].written) == held
        assert backend[0].aborted.is_set() and backend[0].closed
    finally:
        await output.aclose()
        await processor.aclose()


@pytest.mark.asyncio
async def test_reverse_reference_follows_paced_output_and_stop_discards_future_frames(backend, dsp_backend):
    from leapflow.domain.media_stream import MediaFormat, MediaStreamConfig
    from leapflow.hardware.audio_processing import WebRTCAudioProcessor
    processor = await WebRTCAudioProcessor.create(MediaStreamConfig(), MediaFormat(
        "audio", "pcm_s16le", sample_rate=16000, channels=1))
    output = DeviceAudioPlayback("speaker")
    output.bind_processor(processor)
    try:
        await output.play(bytes(800), sample_rate=16000, channels=1)
        assert list(map(len, backend[0].written)) == [320, 320, 160]
        assert len(dsp_backend[0].reverse) == 3 and dsp_backend[0].delays == [20, 20, 20]
        backend[0].available_frames = 0
        backend[0].polled.clear()
        playing = asyncio.create_task(output.play(bytes(3200), sample_rate=16000, channels=1))
        assert await asyncio.to_thread(backend[0].polled.wait, 1)
        assert len(dsp_backend[0].reverse) == 4
        await output.stop()
        await playing
        assert len(dsp_backend[0].reverse) == 4 and len(backend[0].written) == 3
    finally:
        await output.aclose()
        await processor.aclose()


@pytest.mark.asyncio
async def test_reverse_reference_delay_includes_measured_capture_latency(backend, dsp_backend):
    from leapflow.domain.media_stream import MediaFormat, MediaStreamConfig
    from leapflow.hardware.audio_processing import WebRTCAudioProcessor
    processor = await WebRTCAudioProcessor.create(MediaStreamConfig(), MediaFormat(
        "audio", "pcm_s16le", sample_rate=16000, channels=1))
    source = await DeviceAudioSource(1, sample_rate=16000, channels=1, chunk_s=.02,
                                     source_epoch="open").open()
    output = DeviceAudioPlayback("speaker")
    output.bind_processor(processor)
    try:
        capture_latency = source.capture_latency_s()
        assert capture_latency == pytest.approx(.02)
        output.set_capture_latency_s(capture_latency)
        await output.play(bytes(320), sample_rate=16000, channels=1)
        assert dsp_backend[0].delays == [40]
        with pytest.raises(ValueError):
            output.set_capture_latency_s(-.01)
        with pytest.raises(ValueError):
            output.set_capture_latency_s(float("nan"))
    finally:
        await output.aclose()
        await processor.aclose()
        await source.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("config", [{"audio_device": None}, {"audio_device": True},
    {"audio_chunk_s": "invalid"}, {"audio_chunk_s": 0}, {"audio_chunk_s": .000001},
    {"audio_chunk_s": float("nan")}, {"audio_chunk_s": 1}])
async def test_media_transport_invalid_capture_never_opens(backend, config):
    from leapflow.domain.media_stream import MediaFormat

    transport, context = microphone_transport(**config)
    await transport.open(context)
    try:
        with pytest.raises(TransportError):
            await transport.open_media_source("pcm", format=MediaFormat(
                "audio", "pcm_s16le", sample_rate=16000, channels=1), timeout_s=1, max_bytes=640)
        assert not backend
    finally:
        await transport.close()


@pytest.mark.skipif(os.getenv("LEAPFLOW_NATIVE_DSP_SMOKE") != "1", reason="explicit native DSP smoke only")
@pytest.mark.asyncio
async def test_installed_host_dsp_without_device_acquisition():
    """Actual APM/VAD/resampler ABI; synthetic PCM is not acoustic qualification."""
    from leapflow.domain.media_stream import MediaFormat, MediaStreamConfig
    from leapflow.hardware.audio_processing import WebRTCAudioProcessor

    format = MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1)
    processor = await WebRTCAudioProcessor.create(MediaStreamConfig(audio_processing="webrtc"), format)
    try:
        assert processor.status()["available"]
        for _ in range(10):
            await processor.render(bytes(480), sample_rate=24000, channels=1, delay_ms=20)
            frames = await processor.capture(bytes(320), format=format)
            assert len(frames) == 1 and len(frames[0][0]) == 320 and type(frames[0][1]) is bool
        status = processor.status()
        assert status["capture_frames"] == 10 and status["render_frames"] > 0
        assert not status["aec_qualified"] and not status["barge_in_qualified"]
        await processor.reset()
        assert await processor.flush_capture() == b""
    finally:
        await processor.aclose()
    assert processor.status()["closed"] and processor._executor is None


@pytest.mark.asyncio
async def test_media_transport_existing_level_reader_prevents_second_capture(backend, monkeypatch):
    import leapflow.hardware.transports.media as media
    from leapflow.domain.media_stream import MediaFormat

    class Levels:
        async def start(self):
            pass
        async def read(self):
            return -20.
        async def stop(self):
            pass
    monkeypatch.setattr(media, "build_level_reader", lambda device: Levels())
    transport, context = microphone_transport()
    await transport.open(context)
    try:
        assert (await transport.read("pcm")).value == -20.
        with pytest.raises(TransportError) as error:
            await transport.open_media_source("pcm", format=MediaFormat(
                "audio", "pcm_s16le", sample_rate=16000, channels=1), timeout_s=1, max_bytes=640)
        assert error.value.failure_code == "media_source_busy" and not backend
    finally:
        await transport.close()
