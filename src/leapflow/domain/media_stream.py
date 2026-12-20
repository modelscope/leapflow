# Copyright (c) Alibaba, Inc. and its affiliates.
"""Scoped ephemeral media contracts; payloads never travel on the event bus."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, AsyncIterator, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from leapflow.domain.model_stream import ModelCameraSource

from leapflow.domain.events import RecordScope


@dataclass(frozen=True)
class MediaStreamConfig:
    """Opt-in resource budgets, independent of device and motor safety limits."""

    enabled: bool = True
    max_bytes: int = 64 * 1024 * 1024
    max_streams: int = 4
    max_revision_ids: int = 64
    max_text_bytes: int = 16384
    reference_ttl_s: float = 2.0
    audio_queue_s: float = 0.2
    video_fps: float = 30.0
    provider_fps: float = 2.0
    operation_timeout_s: float = 5.0
    asr_service: str = ""
    tts_service: str = ""
    conversation_service: str = ""
    audio_turn_s: float = 10.0
    max_audio_turn_bytes: int = 1024 * 1024
    audio_sample_rate: int = 48000
    audio_channels: int = 1
    muted: bool = False
    audio_processing: str = "auto"
    vad_start_s: float = 0.2
    vad_silence_s: float = 0.5
    vad_preroll_s: float = 0.1
    vad_mode: int = 3
    automatic_barge_in: bool = False
    barge_in_confirm_s: float = 0.2
    speech_budget_s: float = 20.0
    speech_max_chars: int = 100
    node_cameras: tuple[ModelCameraSource, ...] = ()

    @classmethod
    def from_json(cls, value: str) -> MediaStreamConfig:
        data = json.loads(value or "{}")
        if not isinstance(data, dict) or set(data) - {f.name for f in fields(cls)}:
            raise ValueError("realtime.stream requires an object of declared media settings")
        if "node_cameras" in data:
            from leapflow.domain.model_stream import ModelCameraSource

            selected = data["node_cameras"]
            if not isinstance(selected, list):
                raise ValueError("node_cameras must be a list of typed camera selections")
            try:
                data["node_cameras"] = tuple(ModelCameraSource(
                    item["source"], item["channel"], MediaFormat(**item["format"])) for item in selected
                    if isinstance(item, dict) and set(item) == {"source", "channel", "format"})
            except (TypeError, KeyError) as exc:
                raise ValueError("node_cameras requires source, channel and video format") from exc
            if len(data["node_cameras"]) != len(selected):
                raise ValueError("node_cameras requires source, channel and video format")
        return cls(**data)

    def __post_init__(self) -> None:
        from leapflow.domain.model_stream import ModelCameraSource

        if (not isinstance(self.node_cameras, tuple) or len(self.node_cameras) > self.max_streams
                or any(not isinstance(source, ModelCameraSource) for source in self.node_cameras)
                or len({(source.source, source.channel) for source in self.node_cameras}) != len(self.node_cameras)
                or self.node_cameras and not self.conversation_service):
            raise ValueError("node_cameras requires distinct typed sources and a conversational service")
        if any(type(value) is not bool for value in (self.enabled, self.muted, self.automatic_barge_in)):
            raise ValueError("enabled, muted and automatic_barge_in must be booleans")
        if not isinstance(self.audio_processing, str) or self.audio_processing not in {"auto", "webrtc", "off"}:
            raise ValueError("audio_processing must be auto, webrtc or off")
        if any(not isinstance(v, str) or len(v) > 256 for v in (self.asr_service, self.tts_service, self.conversation_service)):
            raise ValueError("Model services must be bounded configured service ids")
        if any(type(v) is not int or v <= 0 for v in (self.max_bytes, self.max_streams, self.max_revision_ids, self.max_text_bytes, self.max_audio_turn_bytes, self.speech_max_chars)):
            raise ValueError("media resource budgets must be positive integers")
        if any(type(v) is not int or v <= 0 for v in (self.audio_sample_rate, self.audio_channels)):
            raise ValueError("audio capture format must be positive integers")
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (
            self.reference_ttl_s, self.audio_queue_s, self.video_fps, self.provider_fps, self.operation_timeout_s, self.audio_turn_s,
            self.vad_start_s, self.vad_silence_s, self.vad_preroll_s, self.barge_in_confirm_s,
            self.speech_budget_s,
        )):
            raise ValueError("media timing budgets must be positive and finite")
        if type(self.vad_mode) is not int or not 0 <= self.vad_mode <= 3:
            raise ValueError("vad_mode must be an integer from 0 to 3")
        if self.audio_processing == "webrtc" and (
                self.audio_channels != 1 or self.audio_sample_rate not in (8000, 16000, 32000, 48000)):
            raise ValueError("webrtc audio capture requires mono PCM16 at 8/16/32/48 kHz")
        if self.audio_processing == "webrtc" and max(
                self.vad_start_s, self.vad_silence_s, self.vad_preroll_s) >= self.audio_turn_s:
            raise ValueError("VAD windows must fit the bounded audio turn")

    def audio_format(self) -> MediaFormat:
        """Default local PCM capture format for conversational audio."""
        return MediaFormat("audio", "pcm_s16le", sample_rate=self.audio_sample_rate, channels=self.audio_channels)


@dataclass(frozen=True)
class MediaFormat:
    modality: Literal["video", "audio"]
    codec: str
    width: int = 0
    height: int = 0
    sample_rate: int = 0
    channels: int = 0

    def __post_init__(self) -> None:
        if (not isinstance(self.modality, str) or self.modality not in {"video", "audio"}
                or not isinstance(self.codec, str) or not self.codec or len(self.codec) > 256):
            raise ValueError("explicit media modality and bounded codec required")
        dimensions = (self.width, self.height) if self.modality == "video" else (self.sample_rate, self.channels)
        if any(type(v) is not int or v <= 0 for v in dimensions):
            raise ValueError("media dimensions or audio format must be positive integers")


@dataclass(frozen=True)
class MediaReference:
    scope: RecordScope
    source: str
    channel: str
    stream_id: str
    epoch: int
    sequence: int
    source_identity: str
    format: MediaFormat
    buffer_id: str
    byte_count: int
    arrival_monotonic: float
    observed_at: float
    expires_monotonic: float
    admission_id: str
    source_pts: float | None = None
    source_timebase: float | None = None
    clock_domain: str = ""
    clock_uncertainty_s: float | None = None
    duration_s: float = 0.0

    def __post_init__(self) -> None:
        if any(not isinstance(v, str) or not v for v in (
            self.scope.profile_id, self.scope.workspace_id, self.scope.session_id,
            self.source, self.channel, self.stream_id, self.source_identity,
            self.buffer_id, self.admission_id,
        )):
            raise ValueError("media requires explicit scope, source, buffer and admission identities")
        if any(type(v) is not int or v < 0 for v in (self.epoch, self.sequence, self.byte_count)):
            raise ValueError("media counters must be nonnegative integers")
        if any(not math.isfinite(v) for v in (self.arrival_monotonic, self.observed_at, self.expires_monotonic, self.duration_s)):
            raise ValueError("media timing must be finite")
        if self.expires_monotonic <= self.arrival_monotonic or self.duration_s < 0:
            raise ValueError("invalid media lifetime or duration")
        if self.format.modality == "audio" and self.duration_s <= 0:
            raise ValueError("audio references require a sample duration")
        for v in (self.source_pts, self.source_timebase, self.clock_uncertainty_s):
            if v is not None and not math.isfinite(v):
                raise ValueError("source timing must be finite when known")
        if self.source_timebase is not None and (self.source_timebase <= 0 or not self.clock_domain):
            raise ValueError("source timebase requires a clock domain")
        if self.clock_uncertainty_s is not None and self.clock_uncertainty_s < 0:
            raise ValueError("clock uncertainty cannot be negative")


@dataclass(frozen=True)
class MediaGap:
    stream_id: str
    epoch: int
    reason: str
    dropped_duration_s: float | None = None

    def __post_init__(self) -> None:
        if self.dropped_duration_s is not None and (
            type(self.dropped_duration_s) not in (int, float)
            or not math.isfinite(self.dropped_duration_s) or self.dropped_duration_s < 0
        ):
            raise ValueError("Known media loss duration must be finite and nonnegative")


@dataclass(frozen=True)
class MediaPacket:
    """Owned capture bytes with source identity; never an EventBus payload."""

    payload: bytes
    sequence: int
    source_identity: str
    format: MediaFormat
    arrival_monotonic: float
    observed_at: float
    duration_s: float = 0.0
    source_pts: float | None = None
    source_timebase: float | None = None
    clock_domain: str = ""
    clock_uncertainty_s: float | None = None
    identity_verified: bool = False
    discontinuity: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.payload, bytes) or not self.payload or not isinstance(self.format, MediaFormat):
            raise ValueError("Capture requires owned nonempty bytes and a declared format")
        if type(self.sequence) is not int or self.sequence < 0 or type(self.identity_verified) is not bool:
            raise ValueError("Capture counters and identity verification must be explicit")
        if (not isinstance(self.source_identity, str) or not self.source_identity
                or len(self.source_identity) > 256 or not isinstance(self.discontinuity, str)
                or len(self.discontinuity) > 256):
            raise ValueError("Capture identity and gap reason must be bounded")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (
                self.arrival_monotonic, self.observed_at, self.duration_s)) or self.duration_s < 0:
            raise ValueError("Capture timing must be finite and duration nonnegative")
        if self.format.modality == "audio" and self.duration_s <= 0:
            raise ValueError("Audio capture requires a sample duration")
        for value in (self.source_pts, self.source_timebase, self.clock_uncertainty_s):
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError("Source timing must be finite when known")
        if self.source_timebase is not None and (self.source_timebase <= 0 or not self.clock_domain):
            raise ValueError("Source timebase requires a declared clock domain")
        if self.clock_uncertainty_s is not None and self.clock_uncertainty_s < 0:
            raise ValueError("Clock uncertainty must be nonnegative")


@runtime_checkable
class MediaSource(Protocol):
    """An explicitly opened local source, owned by one admitted attachment."""

    async def read(self) -> MediaPacket: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class MediaSourceTransport(Protocol):
    """Optional node-local channel capability, never serialized through LHP.

    The registry owns the transport; an attachment owns only the returned
    consumer. Closing that consumer must not close another camera consumer.
    Acquisition is called only after source consent and session admission.
    """

    async def open_media_source(self, channel_id: str, *, format: MediaFormat,
                                timeout_s: float, max_bytes: int) -> MediaSource: ...


@runtime_checkable
class MediaConsumer(Protocol):
    def events(self) -> AsyncIterator[MediaReference | MediaGap]: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class AudioPlayback(Protocol):
    """Injected session-owned playback; stop discards pending audio immediately.

    ``pause`` suspends paced output without discarding it and ``resume``
    continues from the exact offset; both must be safe while ``play`` is active.
    """

    async def play(self, payload: bytes, *, sample_rate: int, channels: int) -> None: ...
    async def pause(self) -> None: ...
    async def resume(self) -> None: ...
    async def stop(self) -> None: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class AudioDuplexProcessor(Protocol):
    """Session-owned host DSP; normalized PCM never leaves private media owners."""

    async def capture(self, payload: bytes, *, format: MediaFormat) -> tuple[tuple[bytes, bool], ...]: ...
    async def render(self, payload: bytes, *, sample_rate: int, channels: int, delay_ms: int) -> None: ...
    async def flush_capture(self) -> bytes: ...
    async def reset(self) -> None: ...
    def status(self) -> dict[str, object]: ...
    async def aclose(self) -> None: ...


@runtime_checkable
class AudioReferencePlayback(Protocol):
    """Playback supplies reverse PCM only alongside actual paced device writes."""

    def bind_processor(self, processor: AudioDuplexProcessor) -> None: ...


@runtime_checkable
class AudioCaptureLatency(Protocol):
    """Capture exposes its measured device buffer latency once open."""

    def capture_latency_s(self) -> float | None: ...


@runtime_checkable
class AudioReferenceDelay(Protocol):
    """Playback combines capture latency into the reverse-reference delay hint."""

    def set_capture_latency_s(self, latency_s: float) -> None: ...


@runtime_checkable
class MediaResolver(Protocol):
    def resolve(self, reference: MediaReference, *, scope: RecordScope) -> bytes: ...
