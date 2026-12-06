# Copyright (c) Alibaba, Inc. and its affiliates.
"""Bounded finite-media decoding and actual provider-input materialization.

The caller supplies an owned temporary/cache path. No URL, device, live recorder,
provider upload, or persistent store is accessed here. FFmpeg tools are optional;
absence is a capability result, never a goal-only procedure fallback.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import shutil
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from leapflow.domain.demonstration import SourceInterval
from leapflow.learning.media_source import MediaImportLimits, MediaSourceError
from leapflow.llm.services.protocol import ActiveCallBudget

# This parses FFmpeg's declared showinfo output protocol, not user/task intent.
_FRAME_TIMESTAMP = re.compile(rb"\bpts_time:([-+0-9.eE]+)")
_FRAME_PTS = re.compile(rb"\bpts:\s*(-?\d+)\s+pts_time:")
_FRAME_TIME_BASE = re.compile(rb"config in time_base:\s*(\d+)/(\d+)")
_INPUT_FORMATS = "mov,matroska,webm,avi"


@dataclass(frozen=True)
class MediaMetadata:
    duration_s: float
    width: int
    height: int
    codec: str
    container: str
    mime: str
    frame_rate: float | None = None

    def interval(self, selected: SourceInterval | None, limits: MediaImportLimits) -> SourceInterval:
        result = selected or SourceInterval(0, self.duration_s)
        if result.end_s > self.duration_s or result.end_s <= result.start_s:
            raise MediaSourceError("invalid_interval", "Selected interval is outside the actual source duration")
        if result.end_s - result.start_s > limits.max_duration_s:
            raise MediaSourceError("source_budget", "Selected source duration exceeds the import budget")
        return result


@dataclass(frozen=True)
class SampledFrame:
    source_time_s: float
    content_digest: str
    content: bytes = field(repr=False, compare=False)
    mime: str = "image/jpeg"
    transformations: tuple[str, ...] = ()


@dataclass(frozen=True)
class MaterializedClip:
    source_interval: SourceInterval
    source_time_origin_s: float
    duration_s: float
    content_digest: str
    content: bytes = field(repr=False, compare=False)
    mime: str = "video/mp4"
    transformations: tuple[str, ...] = ()


@runtime_checkable
class MediaDecoder(Protocol):
    async def probe(self, path: Path, *, limits: MediaImportLimits, budget: ActiveCallBudget) -> MediaMetadata: ...
    async def validate(self, path: Path, *, limits: MediaImportLimits, budget: ActiveCallBudget) -> None: ...
    async def sample(self, path: Path, times: tuple[float, ...], *, interval: SourceInterval,
                     limits: MediaImportLimits, budget: ActiveCallBudget) -> tuple[SampledFrame, ...]: ...
    async def clip(self, path: Path, *, interval: SourceInterval, limits: MediaImportLimits,
                   budget: ActiveCallBudget) -> MaterializedClip: ...


def parse_metadata(payload: bytes, limits: MediaImportLimits) -> MediaMetadata:
    """Inspect actual container/stream metadata, never suffixes or page titles."""
    try:
        data = json.loads(payload)
        if (not isinstance(data, dict) or not isinstance(data.get("format"), dict)
                or not isinstance(data.get("streams"), list)
                or any(not isinstance(item, dict) for item in data["streams"])):
            raise ValueError("Invalid media metadata shape")
        streams = data["streams"]
        video = next(item for item in streams if item.get("codec_type") == "video")
        if type(video.get("duration_ts")) is int and video.get("time_base"):
            duration = float(video["duration_ts"] * Fraction(video["time_base"]))
        else:
            duration = float(video.get("duration") or data["format"]["duration"])
        width, height = video["width"], video["height"]
        container = data["format"]["format_name"]
        codec = video["codec_name"]
        rate = None
        declared_rate = video.get("avg_frame_rate", "0/0")
        if declared_rate != "0/0":
            rate = float(Fraction(declared_rate))
    except (ValueError, TypeError, KeyError, StopIteration, ZeroDivisionError):
        raise MediaSourceError("invalid_media", "Media lacks valid duration, container, or video stream metadata") from None
    if (not math.isfinite(duration) or not 0 < duration <= limits.max_duration_s
            or type(width) is not int or type(height) is not int or min(width, height) <= 0
            or width * height > limits.max_pixels or not isinstance(codec, str) or not codec
            or (rate is not None and (not math.isfinite(rate) or rate <= 0))):
        raise MediaSourceError("source_budget", "Actual duration or decoded dimensions exceed the media budget")
    if not isinstance(container, str) or not set(container.split(",")) & set(_INPUT_FORMATS.split(",")):
        raise MediaSourceError("unsupported_source", "Container is not a supported finite video; playlists and manifests are not decoded")
    mime = "video/webm" if "webm" in container or "matroska" in container else "video/mp4"
    return MediaMetadata(duration, width, height, codec, container, mime, rate)


async def _consume(stream: Any, cap: int) -> bytes:
    chunks: list[bytes] = []
    size = 0
    while chunk := await stream.read(min(65536, cap - size + 1)):
        size += len(chunk)
        if size > cap:
            raise MediaSourceError("source_budget", "Decoder output exceeded its bounded media budget")
        chunks.append(chunk)
    return b"".join(chunks)


async def _close_process(proc: asyncio.subprocess.Process, readers: list[asyncio.Task[Any]]) -> None:
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    for task in readers:
        if not task.done():
            task.cancel()
    if readers:
        await asyncio.gather(*readers, return_exceptions=True)

    async def drain(stream: Any) -> None:
        while await stream.read(65536):
            pass

    # Once killed, drain bounded pipe buffers without retaining their bytes.
    await asyncio.gather(drain(proc.stdout), drain(proc.stderr), proc.wait())


async def _run(argv: tuple[str, ...], *, output_limit: int, timeout_s: float,
               input_bytes: bytes | None = None) -> tuple[bytes, bytes]:
    """Pin process lifetime and bound both pipes; cancellation kills, then drains."""
    proc = None
    readers: list[asyncio.Task[Any]] = []
    try:
        async with asyncio.timeout(timeout_s):
            proc = await asyncio.create_subprocess_exec(*argv,
                    stdin=asyncio.subprocess.PIPE if input_bytes is not None else asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            readers = [asyncio.create_task(_consume(proc.stdout, output_limit)),
                       asyncio.create_task(_consume(proc.stderr, 65536))]
            if input_bytes is not None:
                async def feed() -> None:
                    try:
                        proc.stdin.write(input_bytes)
                        await proc.stdin.drain()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        proc.stdin.close()
                readers.append(asyncio.create_task(feed()))
            result = await asyncio.gather(*readers)
            output, diagnostics = result[:2]
            await proc.wait()
            if proc.returncode:
                raise MediaSourceError("invalid_media", "Decoder rejected media or could not materialize the requested evidence")
            return output, diagnostics
    except TimeoutError:
        raise MediaSourceError("decoder_timeout", "Media decoding exceeded its active-work budget", category="retrieval") from None
    except OSError:
        raise MediaSourceError("decoder_unavailable", "Configured decoder could not start; provide a supported local decoder", category="capability_unavailable") from None
    finally:
        if proc is not None:
            closing = asyncio.create_task(_close_process(proc, readers))
            try:
                await asyncio.shield(closing)
            except asyncio.CancelledError:
                while not closing.done():
                    try:
                        await asyncio.shield(closing)
                    except asyncio.CancelledError:
                        continue
                closing.result()
                raise


class FFmpegMediaDecoder:
    @staticmethod
    def _binary(name: str) -> str:
        binary = shutil.which(name)
        if binary is None:
            raise MediaSourceError("decoder_unavailable", f"{name} is not configured; retain evidence and configure a finite-media decoder", category="capability_unavailable")
        return binary

    @staticmethod
    def _input(path: Path) -> tuple[str, ...]:
        # Limit demuxers and protocols before parsing untrusted bytes. In
        # particular, a renamed playlist cannot fetch a secondary URL or device.
        return ("-protocol_whitelist", "file,pipe", "-format_whitelist", _INPUT_FORMATS,
                "-threads", "1", "-i", str(path))

    async def probe(self, path: Path, *, limits: MediaImportLimits, budget: ActiveCallBudget) -> MediaMetadata:
        output, _ = await budget.run(_run((self._binary("ffprobe"), "-v", "error", *self._input(path),
                                         "-show_streams", "-show_format", "-of", "json"),
                                         output_limit=65536, timeout_s=limits.probe_timeout_s))
        return parse_metadata(output, limits)

    async def validate(self, path: Path, *, limits: MediaImportLimits, budget: ActiveCallBudget) -> None:
        await budget.run(_run((self._binary("ffmpeg"), "-v", "error", "-xerror", "-err_detect", "explode",
                              *self._input(path), "-map", "0:v:0", "-an", "-sn", "-f", "null", "-"),
                              output_limit=65536, timeout_s=limits.acquisition_timeout_s))

    async def sample(self, path: Path, times: tuple[float, ...], *, interval: SourceInterval,
                     limits: MediaImportLimits, budget: ActiveCallBudget) -> tuple[SampledFrame, ...]:
        if not times or len(times) > limits.max_frames or any(type(t) not in (int, float) or not math.isfinite(t)
                or not interval.start_s <= t < interval.end_s for t in times):
            raise MediaSourceError("invalid_interval", "Sample only bounded selected original-source times")
        frames = []
        for requested in times:
            # Input seeking lands on the preceding keyframe so the work is one GOP,
            # not the whole prefix of a long or high-resolution recording; -copyts
            # keeps the actual source PTS for select/showinfo, and the frame is the
            # same one a prefix decode selects (both decode from a keyframe).
            output, diagnostics = await budget.run(_run((self._binary("ffmpeg"), "-v", "info",
                "-ss", f"{requested:.17g}", "-copyts", *self._input(path),
                "-map", "0:v:0", "-an", "-sn", "-vf", f"select=gte(t\\,{requested:.17g}),showinfo",
                "-fps_mode", "vfr", "-frames:v", "1", "-f", "image2pipe", "-c:v", "mjpeg", "-"),
                output_limit=limits.max_frame_bytes, timeout_s=limits.probe_timeout_s))
            timestamps = _FRAME_TIMESTAMP.findall(diagnostics)
            if not output.startswith(b"\xff\xd8") or not timestamps:
                raise MediaSourceError("evidence_unavailable", "No decoded frame and original-source timestamp at the requested time")
            pts, time_bases = _FRAME_PTS.findall(diagnostics), _FRAME_TIME_BASE.findall(diagnostics)
            if pts and time_bases:
                numerator, denominator = map(int, time_bases[0])
                if not denominator:
                    raise MediaSourceError("invalid_media", "Decoder reported an invalid frame time base")
                actual = float(Fraction(int(pts[0]) * numerator, denominator))
            else:
                actual = float(timestamps[0])
            if not math.isfinite(actual) or not requested <= actual < interval.end_s:
                raise MediaSourceError("evidence_unavailable", "Nearest decoded frame is outside the selected source interval")
            frames.append(SampledFrame(actual, hashlib.sha256(output).hexdigest(), output,
                transformations=("ffmpeg stream 0:v:0; input seek then nearest source PTS selection",
                    "decoder auto-orientation; no explicit crop or resize", "mjpeg encoding; audio/subtitles omitted",
                    "color conversion uncalibrated; no metric depth")))
        return tuple(frames)

    async def clip(self, path: Path, *, interval: SourceInterval, limits: MediaImportLimits,
                   budget: ActiveCallBudget) -> MaterializedClip:
        if not 0 < interval.end_s - interval.start_s <= limits.max_clip_s:
            raise MediaSourceError("source_budget", "Requested real clip exceeds the provider-input duration budget")
        first = (await self.sample(path, (interval.start_s,), interval=interval, limits=limits, budget=budget))[0]
        origin = first.source_time_s
        output, _ = await budget.run(_run((self._binary("ffmpeg"), "-v", "error", *self._input(path),
            "-map", "0:v:0", "-an", "-sn", "-vf", f"trim=start={origin:.9f}:end={interval.end_s:.9f},setpts=PTS-{origin:.9f}/TB",
            "-t", f"{interval.end_s - origin:.9f}", "-fps_mode", "passthrough", "-c:v", "libx264", "-threads", "1",
            "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "-"),
            output_limit=limits.max_clip_bytes, timeout_s=limits.acquisition_timeout_s))
        if len(output) < 12 or output[4:8] != b"ftyp":
            raise MediaSourceError("invalid_media", "Decoder did not produce a complete supported clip")
        facts, _ = await budget.run(_run((self._binary("ffprobe"), "-v", "error",
            "-protocol_whitelist", "pipe", "-format_whitelist", "mov", "-i", "pipe:0",
            "-show_streams", "-show_format", "-of", "json"), output_limit=65536,
            timeout_s=limits.probe_timeout_s, input_bytes=output))
        metadata = parse_metadata(facts, replace(limits, max_duration_s=limits.max_clip_s))
        if origin + metadata.duration_s > interval.end_s + 1e-6:
            raise MediaSourceError("invalid_interval", "Encoded clip extends beyond the user-selected source interval")
        actual_interval = SourceInterval(origin, min(interval.end_s, origin + metadata.duration_s))
        return MaterializedClip(actual_interval, origin, metadata.duration_s,
                                hashlib.sha256(output).hexdigest(), output,
                                transformations=("ffmpeg stream 0:v:0; trim and rebase PTS to source origin",
                                    "decoder auto-orientation; no explicit crop or resize",
                                    "libx264 MP4 encoding; audio/subtitles omitted; color uncalibrated; no metric depth"))
