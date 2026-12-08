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
from bisect import bisect_left
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from leapflow.domain.demonstration import EvidenceRegion, SourceInterval
from leapflow.learning.media_source import MediaImportLimits, MediaSourceError
from leapflow.llm.services.protocol import ActiveCallBudget

# This parses FFmpeg's declared showinfo output protocol, not user/task intent.
_FRAME_TIMESTAMP = re.compile(rb"\bpts_time:([-+0-9.eE]+)")
_FRAME_PTS = re.compile(rb"\bpts:\s*(-?\d+)\s+pts_time:")
_FRAME_TIME_BASE = re.compile(rb"config in time_base:\s*(\d+)/(\d+)")
_INPUT_FORMATS = "mov,matroska,webm,avi"
DETAIL_WINDOW_PREFIX = "source-image-detail-window:"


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


def fit_frame_bytes(frame: SampledFrame, max_bytes: int) -> SampledFrame:
    """Fit an owned display JPEG to its request share; preserve PTS and provenance."""
    if len(frame.content) <= max_bytes:
        return frame
    if max_bytes <= 0 or frame.mime != "image/jpeg":
        raise MediaSourceError("analysis_budget", "The admitted request has no supported image-byte capacity")
    from io import BytesIO
    from PIL import Image

    try:
        with Image.open(BytesIO(frame.content)) as decoded:
            image = decoded.convert("RGB")
        original_size = image.size
        while True:
            # Prefer unchanged geometry and the highest JPEG quality that actually
            # fits. Search the encoder's quality range, not an RGB byte estimate.
            low, high, best, quality = 1, 95, b"", 0
            while low <= high:
                candidate = (low + high) // 2
                output = BytesIO()
                image.save(output, format="JPEG", quality=candidate, optimize=True)
                content = output.getvalue()
                if len(content) <= max_bytes:
                    best, quality, low = content, candidate, candidate + 1
                else:
                    high = candidate - 1
            if best:
                facts = (f"request-byte JPEG preparation: {original_size[0]}x{original_size[1]} to "
                         f"{image.width}x{image.height}; quality={quality}; {len(best)} bytes <= {max_bytes}; no crop",)
                return replace(frame, content=best, content_digest=hashlib.sha256(best).hexdigest(),
                               transformations=(*frame.transformations, *facts))
            # Only measured encoded size can justify further aspect-preserving
            # scaling. Every iteration reduces geometry; a tiny envelope refuses.
            factor = math.sqrt(max_bytes / len(content))
            size = tuple(max(1, min(value - 1, math.floor(value * factor))) for value in image.size)
            if size == image.size:
                raise MediaSourceError("analysis_budget", "The admitted request cannot hold a JPEG image")
            image = image.resize(size, Image.Resampling.LANCZOS)
    except OSError as exc:
        raise MediaSourceError("invalid_media", "Prepared image could not be encoded within its request share") from exc


def anchor_frame_detail(frame: SampledFrame, window: tuple[float, float, float, float], *, max_pixels: int) -> SampledFrame:
    """Show native declared detail beside an aspect-preserving scene anchor at the same PTS."""
    from io import BytesIO
    from PIL import Image

    EvidenceRegion((frame.content_digest,), window)
    if frame.mime != "image/jpeg" or max_pixels <= 0:
        raise MediaSourceError("invalid_evidence", "Anchored detail requires a display JPEG and a positive pixel budget")
    with Image.open(BytesIO(frame.content)) as decoded:
        image = decoded.convert("RGB")
    left, top, right, bottom = window
    box = (math.floor(left * image.width), math.floor(top * image.height),
           math.ceil(right * image.width), math.ceil(bottom * image.height))
    declared_box = box
    # Enclose the declared extent in a source-aspect context window. This adds
    # surrounding pixels without inventing margins or stretching the subject.
    # A fixed declaration and source geometry produce one stable comparison frame.
    extent = max((box[2] - box[0]) / image.width, (box[3] - box[1]) / image.height)
    width, height = min(image.width, math.ceil(image.width * extent)), min(image.height, math.ceil(image.height * extent))
    x = max(0, min(image.width - width, (box[0] + box[2] - width) // 2))
    y = max(0, min(image.height - height, (box[1] + box[3] - height) // 2))
    box = (x, y, x + width, y + height)
    window = (box[0] / image.width, box[1] / image.height, box[2] / image.width, box[3] / image.height)
    detail = image.crop(box)
    # Preserve native subject pixels instead of spending the request on an
    # interpolated enlargement. The complete scene remains an independent anchor.
    anchor_scale = min(1.0, detail.height / image.height)
    anchor = image.resize((max(1, round(image.width * anchor_scale)),
                           max(1, round(image.height * anchor_scale))), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (anchor.width + detail.width, detail.height), (40, 40, 40))
    canvas.paste(anchor, (0, 0))
    canvas.paste(detail, (anchor.width, 0))
    initial = canvas.size
    # Bound both area and longest side by the admitted source, even when the
    # import ceiling is larger. A wide declared region can otherwise double it.
    scale = min(1.0, math.sqrt(min(max_pixels, image.width * image.height) / (canvas.width * canvas.height)),
                max(image.size) / max(canvas.size))
    if scale < 1:
        canvas = canvas.resize((max(1, math.floor(canvas.width * scale)), max(1, math.floor(canvas.height * scale))),
                               Image.Resampling.LANCZOS)
    output = BytesIO()
    canvas.save(output, format="JPEG", quality=95, optimize=True)
    content = output.getvalue()
    facts = (DETAIL_WINDOW_PREFIX + json.dumps(window, separators=(",", ":")),
             f"anchored detail: source sha256={frame.content_digest}; source={image.width}x{image.height}; "
             f"declared extent pixels={declared_box}; crop pixels left/top/right/bottom={box}; "
             f"full frame LEFT={anchor.width}x{anchor.height}; "
             f"native detail RIGHT={detail.width}x{detail.height}; anchor Lanczos scale={anchor_scale:.17g}; "
             f"canvas {initial} to {canvas.size}; Lanczos scale={scale:.17g}; JPEG quality=95; same source PTS")
    return replace(frame, content=content, content_digest=hashlib.sha256(content).hexdigest(),
                   transformations=(*frame.transformations, *facts))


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
    preparation_revision = "oriented-bounded-bt2100-sdr.v5"

    @staticmethod
    def _preparation(metadata: MediaMetadata, limits: MediaImportLimits) -> tuple[str, tuple[str, ...]]:
        # Pixel capacity bounds decoded geometry; max_frame_bytes separately bounds
        # the encoded JPEG output. Conflating these destroys small-subject evidence.
        # FFmpeg applies the stream display matrix before this aspect-preserving scale.
        factor = min(1.0, math.sqrt(limits.max_pixels / (metadata.width * metadata.height)))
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
        requested = sorted(set(times))
        # One decode visits each requested instant once. Select the first frame
        # crossing any not-yet-satisfied time; duplicate requests can share an actual
        # PTS, but never turn matching pixels at different PTS into one observation.
        selection = "+".join(f"gte(t\\,{stamp:.17g})*if(isnan(prev_selected_t)\\,1\\,lt(prev_selected_t\\,{stamp:.17g}))"
                             for stamp in requested)
        output, diagnostics = await budget.run(_run((self._binary("ffmpeg"), "-v", "info",
            "-ss", f"{requested[0]:.17g}", "-copyts", *self._input(path),
            "-map", "0:v:0", "-an", "-sn", "-vf", f"select={selection},showinfo,{preparation}",
            "-fps_mode", "vfr", "-frames:v", str(len(requested)), "-f", "image2pipe", "-c:v", "mjpeg", "-"),
            output_limit=min(limits.max_bytes, len(requested) * max(limits.max_frame_bytes, limits.max_pixels * 3)),
            # Aggregate the unchanged per-sample allowance; budget.run still caps
            # all decoding and inference at the operation's active-work deadline.
            timeout_s=len(requested) * limits.probe_timeout_s))
        # FFmpeg's own MJPEG encoder emits consecutive JPEGs without thumbnails;
        # entropy marker escaping makes EOI an unambiguous image2pipe delimiter.
        images = output.split(b"\xff\xd9")
        if images[-1] or any(not image.startswith(b"\xff\xd8") for image in images[:-1]):
            raise MediaSourceError("evidence_unavailable", "Decoder did not emit complete sampled JPEGs")
        timestamps = _FRAME_TIMESTAMP.findall(diagnostics)
        pts, time_bases = _FRAME_PTS.findall(diagnostics), _FRAME_TIME_BASE.findall(diagnostics)
        if not images[:-1] or len(timestamps) < len(images) - 1:
            raise MediaSourceError("evidence_unavailable", "No decoded frame and original-source timestamp at the requested time")
        time_base = None
        if pts and time_bases:
            numerator, denominator = map(int, time_bases[0])
            if not denominator or len(pts) < len(images) - 1:
                raise MediaSourceError("invalid_media", "Decoder reported an invalid frame time base or PTS sequence")
            time_base = Fraction(numerator, denominator)
        frames = []
        for index, image in enumerate(images[:-1]):
            actual = float(int(pts[index]) * time_base) if time_base is not None else float(timestamps[index])
            # SourceInterval contains its closing frame, including fractional PTS.
            if (not math.isfinite(actual) or not requested[0] <= actual <= interval.end_s
                    or frames and actual <= frames[-1].source_time_s):
                raise MediaSourceError("evidence_unavailable", "Sampled PTS is outside the selected interval or out of order")
            content = image + b"\xff\xd9"
            frame = SampledFrame(actual, hashlib.sha256(content).hexdigest(), content,
                transformations=("ffmpeg stream 0:v:0; input seek then nearest source PTS selection",
                    *transformations, "mjpeg encoding; audio/subtitles omitted"))
            frames.append(await budget.run(asyncio.to_thread(fit_frame_bytes, frame, limits.max_frame_bytes)))
        stamps = [frame.source_time_s for frame in frames]
        selected = [bisect_left(stamps, stamp) for stamp in times]
        if any(index == len(frames) for index in selected):
            raise MediaSourceError("evidence_unavailable", "No decoded frame at an admitted requested time")
        return tuple(frames[index] for index in selected)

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
