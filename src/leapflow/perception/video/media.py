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
    rotation_deg: float = 0.0
    color_transfer: str = ""
    color_primaries: str = ""
    color_space: str = ""
    color_range: str = ""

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
    rotation = next((item.get("rotation", 0) for item in video.get("side_data_list", ())
                     if item.get("side_data_type") == "Display Matrix"), video.get("tags", {}).get("rotate", 0))
    try:
        rotation = float(rotation)
        if not math.isfinite(rotation):
            raise ValueError("Invalid rotation")
    except (TypeError, ValueError):
        raise MediaSourceError("invalid_media", "Stream orientation metadata is malformed") from None
    return MediaMetadata(duration, width, height, codec, container, mime, rate, rotation,
        *(str(video.get(key) or "") for key in ("color_transfer", "color_primaries", "color_space", "color_range")))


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
    # Changes supersede derived understanding without deleting original evidence.
    preparation_revision = "oriented-bounded-bt2100-sdr.v1"

    @staticmethod
    def _preparation(metadata: MediaMetadata, limits: MediaImportLimits) -> tuple[str, tuple[str, ...]]:
        # Bound the prepared RGB footprint by the existing frame-byte envelope.
        # FFmpeg applies the stream display matrix before this aspect-preserving scale.
        factor = min(1.0, math.sqrt(limits.max_frame_bytes / (3 * metadata.width * metadata.height)))
        scale = f"scale=w='max(2,trunc(iw*{factor:.17g}/2)*2)':h='max(2,trunc(ih*{factor:.17g}/2)*2)':flags=lanczos"
        filters = [scale]
        facts = [f"stream display matrix auto-orientation: {metadata.rotation_deg:g} degrees",
                 f"aspect-preserving scale factor {factor:.17g}; even dimensions; no crop"]
        transfer = metadata.color_transfer
        if transfer in {"arib-std-b67", "smpte2084"}:
            primaries = {"bt2020": "bt2020", "bt709": "bt709"}.get(metadata.color_primaries)
            if primaries is None:
                raise MediaSourceError("decoder_unavailable", "HDR primaries are undeclared or unsupported; retain the original for supported display conversion",
                                       category="capability_unavailable")
            # BT.2100 reference rendering, not measured scene radiance or metric depth.
            if transfer == "arib-std-b67":
                def inverse(channel: str) -> str:
                    value = f"{channel}(X,Y)"
                    return f"if(lte({value},0.5),pow({value},2)/3,(exp(({value}-0.55991073)/0.17883277)+0.28466892)/12)"
                linear = [inverse(channel) for channel in "rgb"]
                weights = (0.2627, 0.6780, 0.0593) if primaries == "bt2020" else (0.2126, 0.7152, 0.0722)
                luminance = "+".join(f"{weight}*({value})" for weight, value in zip(weights, linear))
                expressions = [f"10*({value})*pow(max(0,{luminance}),0.2)" for value in linear]
                peak = 10
                facts.append("BT.2100 HLG inverse OETF and luminance OOTF; reference display 1000 cd/m2, system gamma 1.2")
            else:
                expressions = []
                for channel in "rgb":
                    value = f"pow(max(0,{channel}(X,Y)),1/78.84375)"
                    expressions.append(f"100*pow(max(0,{value}-0.8359375)/max(0.0000001,18.8515625-18.6875*{value}),1/0.1593017578125)")
                peak = 100
                facts.append("SMPTE ST 2084 inverse EOTF; absolute luminance relative to 100 cd/m2 SDR")
            filters.extend(("format=gbrpf32le", "geq=" + ":".join(
                f"{channel}='{expression}'" for channel, expression in zip("rgb", expressions)),
                f"tonemap=tonemap=hable:peak={peak}:desat=0", "format=gbrp16le",
                f"colorspace=iprimaries={primaries}:itrc=linear:ispace=gbr:irange=pc:primaries=bt709:trc=srgb:space=bt709:range=pc"))
            facts.append(f"Hable display tone mapping, declared reference peak {peak}; source primaries to BT.709, sRGB transfer")
        else:
            facts.append(f"SDR decode: transfer={transfer or 'undeclared'}, primaries={metadata.color_primaries or 'undeclared'}, matrix={metadata.color_space or 'undeclared'}, range={metadata.color_range or 'undeclared'}")
        filters.append("format=yuvj420p")
        facts.extend(("display-referred JPEG; no metric depth", "exact filter graph: " + ",".join(filters)))
        return ",".join(filters), tuple(facts)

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
        metadata = await self.probe(path, limits=limits, budget=budget)
        preparation, transformations = self._preparation(metadata, limits)
        frames = []
        for requested in times:
            # Input seeking lands on the preceding keyframe so the work is one GOP,
            # not the whole prefix of a long or high-resolution recording; -copyts
            # keeps the actual source PTS for select/showinfo, and the frame is the
            # same one a prefix decode selects (both decode from a keyframe).
            output, diagnostics = await budget.run(_run((self._binary("ffmpeg"), "-v", "info",
                "-ss", f"{requested:.17g}", "-copyts", *self._input(path),
                "-map", "0:v:0", "-an", "-sn", "-vf", f"select=gte(t\\,{requested:.17g}),showinfo,{preparation}",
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
            # The end of the selected interval is inclusive, as SourceInterval.contains: the closing frame of a
            # demonstration is inside it, and refusing it would fail an otherwise complete import.
            if not math.isfinite(actual) or not requested <= actual <= interval.end_s:
                raise MediaSourceError("evidence_unavailable", "Nearest decoded frame is outside the selected source interval")
            frames.append(SampledFrame(actual, hashlib.sha256(output).hexdigest(), output,
                transformations=("ffmpeg stream 0:v:0; input seek then nearest source PTS selection",
                    *transformations, "mjpeg encoding; audio/subtitles omitted")))
        return tuple(frames)

    async def clip(self, path: Path, *, interval: SourceInterval, limits: MediaImportLimits,
                   budget: ActiveCallBudget) -> MaterializedClip:
        if not 0 < interval.end_s - interval.start_s <= limits.max_clip_s:
            raise MediaSourceError("source_budget", "Requested real clip exceeds the provider-input duration budget")
        first = (await self.sample(path, (interval.start_s,), interval=interval, limits=limits, budget=budget))[0]
        origin = first.source_time_s
        source_metadata = await self.probe(path, limits=limits, budget=budget)
        preparation, transformations = self._preparation(source_metadata, limits)
        output, _ = await budget.run(_run((self._binary("ffmpeg"), "-v", "error", *self._input(path),
            "-map", "0:v:0", "-an", "-sn", "-vf", f"trim=start={origin:.9f}:end={interval.end_s:.9f},setpts=PTS-{origin:.9f}/TB,{preparation}",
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
                                    *transformations, "libx264 MP4 encoding; audio/subtitles omitted"))
