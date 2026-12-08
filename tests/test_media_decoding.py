# Copyright (c) Alibaba, Inc. and its affiliates.
"""Decoding metadata and bounded-process contracts without media installations."""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
from dataclasses import replace

import pytest

from leapflow.domain.demonstration import SourceInterval
from leapflow.learning.media_source import MediaImportLimits, MediaSourceError
from leapflow.llm.services.protocol import ActiveCallBudget
from leapflow.perception.video.media import FFmpegMediaDecoder, MediaDecoder, SampledFrame, _run, fit_frame_bytes, parse_metadata


def metadata(**fields):
    result = {"streams": [{"codec_type": "video", "codec_name": "h264", "width": 640, "height": 480,
                           "avg_frame_rate": "30/1"}],
              "format": {"duration": "2.5", "format_name": "mov,mp4,m4a,3gp,3g2,mj2"}}
    for key, value in fields.items():
        if key in ("duration", "format_name"):
            result["format"][key] = value
        else:
            result["streams"][0][key] = value
    return json.dumps(result).encode()


def test_actual_metadata_and_original_interval():
    result = parse_metadata(metadata(), MediaImportLimits())
    assert (result.duration_s, result.width, result.height, result.frame_rate) == (2.5, 640, 480, 30)
    assert result.interval(SourceInterval(1, 2), MediaImportLimits()) == SourceInterval(1, 2)
    # Encoded-byte limits do not reduce admitted geometry to an uncompressed RGB footprint.
    original = parse_metadata(metadata(width=3840, height=2160), MediaImportLimits())
    preparation, facts = FFmpegMediaDecoder._preparation(original, MediaImportLimits())
    assert "iw*1" in preparation and "ih*1" in preparation
    assert "no crop" in " ".join(facts)
    bounded, _ = FFmpegMediaDecoder._preparation(original, replace(MediaImportLimits(), max_pixels=1920 * 1080))
    assert "iw*0.5" in bounded and "ih*0.5" in bounded
    from io import BytesIO
    from PIL import Image
    import hashlib

    image = Image.effect_noise((1280, 720), 40).convert("RGB")
    encoded = BytesIO()
    image.save(encoded, format="JPEG", quality=95)
    frame = SampledFrame(1.125, hashlib.sha256(encoded.getvalue()).hexdigest(), encoded.getvalue(),
                         transformations=("original display conversion",))
    fitted = fit_frame_bytes(frame, len(frame.content) // 2)
    assert len(fitted.content) <= len(frame.content) // 2 and fitted.source_time_s == frame.source_time_s
    assert Image.open(BytesIO(fitted.content)).size == image.size
    assert fitted.content_digest == hashlib.sha256(fitted.content).hexdigest()
    assert fitted.transformations[0] == frame.transformations[0] and "no crop" in fitted.transformations[-1]
    assert fit_frame_bytes(fitted, len(fitted.content)) is fitted
    from leapflow.perception.video.media import anchor_frame_detail, DETAIL_WINDOW_PREFIX

    window = (.2, .2, .4, .5)
    anchored = anchor_frame_detail(frame, window, max_pixels=image.width * image.height)
    geometry = Image.open(BytesIO(anchored.content)).size
    assert geometry[0] * geometry[1] <= image.width * image.height
    assert max(geometry) <= max(image.size)
    # The 256x216 declaration is enclosed by a source-aspect 384x216 context.
    # Native pixels include nearby context; neither subject nor scene is stretched.
    assert geometry == (768, 216)
    assert "native detail RIGHT=384x216" in anchored.transformations[-1]
    assert "full frame LEFT=384x216" in anchored.transformations[-1]
    assert "canvas (768, 216) to (768, 216)" in anchored.transformations[-1]
    assert "declared extent pixels=(256, 144, 512, 360)" in anchored.transformations[-1]
    assert "crop pixels left/top/right/bottom=(192, 144, 576, 360)" in anchored.transformations[-1]
    assert anchored.source_time_s == frame.source_time_s
    assert anchored.content_digest == hashlib.sha256(anchored.content).hexdigest()
    assert anchored.transformations[0] == frame.transformations[0]
    actual_window = (.15, .2, .45, .5)
    assert DETAIL_WINDOW_PREFIX + json.dumps(actual_window, separators=(",", ":")) in anchored.transformations
    assert actual_window[0] <= window[0] < window[2] <= actual_window[2]
    assert actual_window[1] <= window[1] < window[3] <= actual_window[3]
    assert frame.content_digest in anchored.transformations[-1] and "same source PTS" in anchored.transformations[-1]
    byte_bounded = fit_frame_bytes(anchored, len(anchored.content) // 2)
    assert len(byte_bounded.content) <= len(anchored.content) // 2
    assert Image.open(BytesIO(byte_bounded.content)).size == geometry
    assert byte_bounded.transformations[:len(anchored.transformations)] == anchored.transformations
    # Reproduce the real over-wide composite: its area fit, but its side did not.
    for size in ((2160, 3840), (3840, 2160)):
        original = Image.new("RGB", size)
        encoded = BytesIO()
        original.save(encoded, format="JPEG")
        frame = SampledFrame(2.125, hashlib.sha256(encoded.getvalue()).hexdigest(), encoded.getvalue())
        anchored = anchor_frame_detail(frame, (.15, .42, .95, .95), max_pixels=4096 * 4096)
        geometry = Image.open(BytesIO(anchored.content)).size
        assert max(geometry) <= max(size) < 4096
        assert geometry[0] * geometry[1] <= original.width * original.height
        assert anchored.source_time_s == frame.source_time_s
        assert "Lanczos scale=" in anchored.transformations[-1]
    with pytest.raises(MediaSourceError):
        result.interval(SourceInterval(0, 3), MediaImportLimits())


@pytest.mark.parametrize("fields", [{"width": True}, {"width": 999999}, {"duration": "NaN"},
                                    {"duration": "0"}, {"codec_type": "audio"},
                                    {"format_name": "hls"}, {"avg_frame_rate": "invalid"}])
def test_invalid_actual_media_never_becomes_evidence(fields):
    with pytest.raises(MediaSourceError):
        parse_metadata(metadata(**fields), MediaImportLimits())


@pytest.mark.asyncio
async def test_initial_jpeg_is_fitted_before_encoded_frame_admission(tmp_path, monkeypatch):
    import hashlib
    from io import BytesIO
    from PIL import Image

    image = Image.effect_noise((1280, 720), 40).convert("RGB")
    encoded = BytesIO()
    image.save(encoded, format="JPEG", quality=95)
    raw = encoded.getvalue()
    limits = replace(MediaImportLimits(), max_frame_bytes=len(raw) // 2)
    facts = parse_metadata(metadata(width=1280, height=720), limits)
    decoder = FFmpegMediaDecoder()

    async def probe(*args, **kwargs):
        return facts

    async def decode(argv, *, output_limit, timeout_s):
        assert output_limit == max(limits.max_frame_bytes, limits.max_pixels * 3)
        assert len(raw) > limits.max_frame_bytes and len(raw) < output_limit
        return raw, b"config in time_base: 1/1000\npts: 1125 pts_time:1.125\n"

    monkeypatch.setattr(decoder, "probe", probe)
    monkeypatch.setattr(decoder, "_binary", lambda name: name)
    monkeypatch.setattr("leapflow.perception.video.media._run", decode)
    frame, = await decoder.sample(tmp_path / "source.mp4", (1.1,), interval=SourceInterval(0, 2),
                                  limits=limits, budget=ActiveCallBudget(5))
    assert frame.source_time_s == 1.125 and len(frame.content) <= limits.max_frame_bytes
    assert Image.open(BytesIO(frame.content)).size == image.size
    assert frame.content_digest == hashlib.sha256(frame.content).hexdigest()
    assert "no crop" in frame.transformations[-1]


@pytest.mark.asyncio
async def test_real_process_output_and_rejection_are_bounded():
    output, errors = await _run((sys.executable, "-c", "print('media boundary')"), output_limit=64, timeout_s=5)
    assert output == b"media boundary\n"
    assert not errors
    with pytest.raises(MediaSourceError) as error:
        await _run((sys.executable, "-c", "print('x' * 1000000)"), output_limit=32, timeout_s=5)
    assert error.value.failure.failure_code == "source_budget"
    with pytest.raises(MediaSourceError):
        await _run((sys.executable, "-c", "raise SystemExit(1)"), output_limit=32, timeout_s=5)


@pytest.mark.asyncio
async def test_timeout_and_cancellation_terminate_real_processes():
    with pytest.raises(MediaSourceError) as error:
        await _run((sys.executable, "-c", "import time; time.sleep(10)"), output_limit=32, timeout_s=0.02)
    assert error.value.failure.failure_code == "decoder_timeout"
    task = asyncio.create_task(_run((sys.executable, "-c", "import time; time.sleep(10)"), output_limit=32, timeout_s=5))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)


@pytest.mark.asyncio
async def test_absent_decoder_reports_unassessed_capability(tmp_path, monkeypatch):
    monkeypatch.setattr("leapflow.perception.video.media.shutil.which", lambda _: None)
    decoder = FFmpegMediaDecoder()
    assert isinstance(decoder, MediaDecoder)
    with pytest.raises(MediaSourceError) as error:
        await decoder.probe(tmp_path / "demo.mp4", limits=MediaImportLimits(), budget=ActiveCallBudget(1))
    assert error.value.failure.failure_code == "decoder_unavailable"
    assert error.value.failure.category == "capability_unavailable"


@pytest.mark.asyncio
async def test_sample_and_clip_budgets_reject_before_decoder_access(tmp_path):
    decoder = FFmpegMediaDecoder()
    limits = MediaImportLimits()
    for times in ((), (float("nan"),), (-1,), (3,), (0,) * (limits.max_frames + 1)):
        with pytest.raises(MediaSourceError) as error:
            await decoder.sample(tmp_path / "demo", times, interval=SourceInterval(0, 2), limits=limits, budget=ActiveCallBudget(1))
        assert error.value.failure.failure_code == "invalid_interval"
    with pytest.raises(MediaSourceError) as error:
        await decoder.clip(tmp_path / "demo", interval=SourceInterval(0, 2), limits=replace(limits, max_clip_s=1), budget=ActiveCallBudget(1))
    assert error.value.failure.failure_code == "source_budget"


@pytest.mark.asyncio
async def test_real_clip_preserves_low_rate_source_coverage(tmp_path):
    encoder = shutil.which("ffmpeg")
    if not encoder or not shutil.which("ffprobe"):
        pytest.skip("Real decoder conformance requires configured ffmpeg and ffprobe")
    source = tmp_path / "indicator.mp4"
    await _run((encoder, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "lavfi", "-i", "color=c=red:s=64x64:r=5:d=1", "-f", "lavfi", "-i", "color=c=green:s=64x64:r=5:d=1",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", str(source)), output_limit=65536, timeout_s=15)
    decoder, limits, budget = FFmpegMediaDecoder(), MediaImportLimits(), ActiveCallBudget(30)
    metadata = await decoder.probe(source, limits=limits, budget=budget)
    selected = metadata.interval(None, limits)
    clip = await decoder.clip(source, interval=selected, limits=limits, budget=budget)
    assert clip.source_time_origin_s == selected.start_s
    assert clip.source_interval == selected
    assert clip.duration_s == selected.end_s - selected.start_s


@pytest.mark.asyncio
async def test_real_sample_uses_exact_pts_at_fractional_video_end(tmp_path):
    import math
    from fractions import Fraction

    encoder = shutil.which("ffmpeg")
    if not encoder or not shutil.which("ffprobe"):
        pytest.skip("Real decoder conformance requires configured ffmpeg and ffprobe")
    source = tmp_path / "fractional-end.mp4"
    await _run((encoder, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "lavfi", "-i", "color=c=red:s=64x64:r=30", "-frames:v", "1367",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)), output_limit=65536, timeout_s=15)
    decoder, limits, budget = FFmpegMediaDecoder(), MediaImportLimits(), ActiveCallBudget(30)
    facts = await decoder.probe(source, limits=limits, budget=budget)
    assert facts.duration_s == float(Fraction(1367, 30))
    interval = facts.interval(None, limits)
    last = math.nextafter(interval.end_s - 1 / facts.frame_rate, -math.inf)
    frames = await decoder.sample(source, (last,), interval=interval, limits=limits, budget=budget)
    assert len(frames) == 1 and frames[0].source_time_s == float(Fraction(1366, 30))
    assert last <= frames[0].source_time_s < interval.end_s
    # Batched decoding preserves single-seek pixels/PTS, request order, and two
    # distinct requested times landing on the same actual source frame.
    requested = (last, 0.011, 0.012, 0, 1.25)
    batched = await decoder.sample(source, requested, interval=interval, limits=limits, budget=budget)
    singles = [(await decoder.sample(source, (stamp,), interval=interval, limits=limits, budget=budget))[0]
               for stamp in requested]
    assert [(frame.source_time_s, frame.content_digest) for frame in batched] == [
        (frame.source_time_s, frame.content_digest) for frame in singles]
    assert batched[1] == batched[2] and batched[0] == frames[0]


@pytest.mark.asyncio
async def test_repeated_cancel_waits_for_real_decoder_process_teardown(monkeypatch):
    spawn = asyncio.create_subprocess_exec
    started, waiting, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    processes = []

    async def create(*args, **kwargs):
        proc = await spawn(*args, **kwargs)
        processes.append(proc)
        wait = proc.wait

        async def delayed_wait():
            waiting.set()
            await release.wait()
            return await wait()

        proc.wait = delayed_wait
        started.set()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)
    running = asyncio.create_task(_run((sys.executable, "-c", "import time; time.sleep(10)"),
                                      output_limit=32, timeout_s=5))
    try:
        await asyncio.wait_for(started.wait(), 2)
        running.cancel()
        await asyncio.wait_for(waiting.wait(), 2)
        running.cancel()
        await asyncio.sleep(0.01)
        running.cancel()
        await asyncio.sleep(0.01)
        assert not running.done(), "Cancellation abandoned process teardown"
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 2)
        assert len(processes) == 1 and processes[0].returncode is not None
        assert processes[0].stdout.at_eof() and processes[0].stderr.at_eof()
    finally:
        release.set()
        await asyncio.gather(running, return_exceptions=True)