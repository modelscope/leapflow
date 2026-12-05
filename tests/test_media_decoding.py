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
from leapflow.perception.video.media import FFmpegMediaDecoder, MediaDecoder, _run, parse_metadata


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
    with pytest.raises(MediaSourceError):
        result.interval(SourceInterval(0, 3), MediaImportLimits())


@pytest.mark.parametrize("fields", [{"width": True}, {"width": 999999}, {"duration": "NaN"},
                                    {"duration": "0"}, {"codec_type": "audio"},
                                    {"format_name": "hls"}, {"avg_frame_rate": "invalid"}])
def test_invalid_actual_media_never_becomes_evidence(fields):
    with pytest.raises(MediaSourceError):
        parse_metadata(metadata(**fields), MediaImportLimits())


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