# Copyright (c) Alibaba, Inc. and its affiliates.
"""Session-owned bounded media, admitted through the existing private signal port."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import asdict
from typing import AsyncIterator, Callable

from leapflow.domain.events import RecordNoiseGate, RecordScope, RecordSignalPort
from leapflow.domain.media_stream import MediaFormat, MediaGap, MediaPacket, MediaReference, MediaSource, MediaStreamConfig


class StreamConsumer:
    """Independent latest-video/ordered-audio queue with reserved gap capacity."""

    def __init__(self, owner: SessionMediaStore, stream_id: str) -> None:
        self._owner = owner
        self.stream_id = stream_id
        self._items: deque[MediaReference] = deque()
        self._duration = 0.0
        self._gap: MediaGap | None = None
        self._in_use: MediaReference | None = None
        self._delivered = False
        self._ready = asyncio.Event()
        self._space = asyncio.Event()
        self._closed = False
        self.dropped = 0

    def push(self, ref: MediaReference) -> None:
        if self._closed:
            return
        if ref.format.modality == "video":
            self.dropped += len(self._items)
            self._items.clear()
        elif (self._duration + ref.duration_s > self._owner.config.audio_queue_s
              or len(self._items) >= 1024):
            self.discontinue(ref.epoch, "audio_overflow", 0.0)
        self._items.append(ref)
        self._duration += ref.duration_s
        self._ready.set()

    def _record_gap(self, epoch: int, reason: str, duration: float | None) -> None:
        previous = self._gap
        if previous is not None:
            duration = (None if duration is None or previous.dropped_duration_s is None
                        else previous.dropped_duration_s + duration)
            if previous.reason != reason:
                reason = "multiple_discontinuities"
        self._gap = MediaGap(self.stream_id, epoch, reason, duration)
        self._ready.set()

    def discontinue(self, epoch: int, reason: str, duration: float | None = None) -> None:
        """Discard unread samples once, adding any separate upstream loss."""
        lost = None if duration is None else duration + self._duration
        self.dropped += len(self._items)
        self._items.clear()
        self._duration = 0.0
        self._space.set()
        self._record_gap(epoch, reason, lost)

    def lose(self, ref: MediaReference, reason: str) -> None:
        """Eviction affects only this reader's unread reference, not its history."""
        if ref not in self._items:
            return
        self._items.remove(ref)
        self._duration = max(0.0, self._duration - ref.duration_s)
        self._space.set()
        self.dropped += 1
        self._record_gap(ref.epoch, reason, ref.duration_s)

    async def wait_for_space(self, duration_s: float) -> None:
        """Wake a local audio pump when this reader can accept its next packet."""
        while (not self._closed and self._gap is None
               and self._duration + duration_s > self._owner.config.audio_queue_s):
            self._space.clear()
            await self._space.wait()

    async def events(self) -> AsyncIterator[MediaReference | MediaGap]:
        while not self._closed:
            await self._ready.wait()
            if self._gap is not None:
                gap, self._gap = self._gap, None
                yield gap
            elif self._items:
                ref = self._items.popleft()
                self._duration = max(0.0, self._duration - ref.duration_s)
                self._space.set()
                if ref.expires_monotonic <= self._owner.clock() or ref.buffer_id not in self._owner._buffers:
                    self.dropped += 1
                    yield MediaGap(self.stream_id, ref.epoch, "reference_expired", ref.duration_s)
                else:
                    # Resuming this iterator acknowledges the previously delivered item.
                    # Its bytes remain protected while the receiver is processing it.
                    self._in_use = ref
                    self._delivered = True
                    try:
                        yield ref
                    finally:
                        self._in_use = None
            if not self._items and self._gap is None:
                self._ready.clear()

    async def aclose(self) -> None:
        self._closed = True
        self._items.clear()
        self._duration = 0.0
        self._gap = None
        self._in_use = None
        self._ready.set()
        self._space.set()
        self._owner._consumers.discard(self)


class SessionMediaStore:
    """No persistence, global broadcast or automatic Decide activation.

    The composition owner supplies a signal port already enforcing source privacy
    and scope. Stream opening itself is admitted before any payload can be stored.
    All methods run on the owning event loop; producers marshal into that loop.
    """

    def __init__(self, scope: RecordScope, port: RecordSignalPort, noise_gate: RecordNoiseGate,
                 config: MediaStreamConfig, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.scope, self.port, self.noise_gate, self.config = scope, port, noise_gate, config
        self.clock = clock
        self._streams: dict[str, tuple[str, str, MediaFormat, int]] = {}
        self._last: dict[str, tuple[int, str]] = {}
        self._buffers: OrderedDict[str, tuple[MediaReference, bytes]] = OrderedDict()
        self._bytes = 0
        self._consumers: set[StreamConsumer] = set()
        self._closed = False
        self._opening = 0
        self._publishing: set[str] = set()
        self.received = 0
        self.duplicates = 0
        self.verified_ingested = 0
        self._started = clock()

    async def open_stream(self, source: str, channel: str, format: MediaFormat) -> str:
        if not self.config.enabled or self._closed:
            raise ValueError("realtime media is disabled or closed")
        if not source or not channel:
            raise ValueError("explicit source and channel required")
        if len(self._streams) + self._opening >= self.config.max_streams:
            raise ValueError("session stream capacity exhausted")
        stream_id = uuid.uuid4().hex
        self._opening += 1
        try:
            receipt = await self.port.admit_record("media.stream.opened", {
                "event_class": "record", "stream_id": stream_id, "source": source,
                "channel": channel, "format": asdict(format),
            }, scope=self.scope, dedup_key=stream_id, noise_gate=self.noise_gate)
            if self._closed or not receipt.admitted or receipt.scope != self.scope:
                raise ValueError("media stream admission refused")
            self._streams[stream_id] = (source, channel, format, 0)
            return stream_id
        finally:
            self._opening -= 1

    def subscribe(self, stream_id: str, *, scope: RecordScope) -> StreamConsumer:
        if self._closed or scope != self.scope or stream_id not in self._streams:
            raise ValueError("stream is not owned by this caller")
        consumer = StreamConsumer(self, stream_id)
        self._consumers.add(consumer)
        return consumer

    async def wait_for_audio_space(self, stream_id: str, duration_s: float) -> None:
        """Backpressure local capture against the fastest reader, within its budget.

        Independent slow readers still receive explicit gaps. Native capture keeps
        draining into its own bounded handoff while the signal consumer is busy.
        """
        if duration_s > self.config.audio_queue_s:
            return  # publish owns the existing oversized-packet refusal.
        while not self._closed and stream_id in self._streams:
            # Dropping a slow reader's queue is not consumption. Its pending gap
            # must not release backpressure for another reader's intact audio.
            readers = [c for c in self._consumers if c.stream_id == stream_id
                       and not c._closed and c._gap is None]
            if not readers:
                return
            # A newly subscribed, unread queue cannot outrun an existing reader.
            active = [c for c in readers if c._delivered]
            fullest = max(c._duration for c in readers)
            readers = active or [c for c in readers if c._duration == fullest]
            if any(c._duration + duration_s <= self.config.audio_queue_s for c in readers):
                return
            waits = [asyncio.create_task(c.wait_for_space(duration_s)) for c in readers]
            try:
                await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in waits:
                    task.cancel()
                await asyncio.gather(*waits, return_exceptions=True)

    async def publish(self, stream_id: str, payload: bytes, *, sequence: int,
                      source_identity: str, duration_s: float = 0.0,
                      source_pts: float | None = None, source_timebase: float | None = None,
                      clock_domain: str = "", clock_uncertainty_s: float | None = None,
                      arrival_monotonic: float | None = None, observed_at: float | None = None,
                      identity_verified: bool = False) -> MediaReference | None:
        if self._closed or stream_id not in self._streams:
            raise ValueError("stream is closed or unknown")
        if stream_id in self._publishing:
            raise ValueError("source must publish in order on its owning loop")
        source, channel, format, epoch = self._streams[stream_id]
        last = self._last.get(stream_id)
        if last is not None and sequence > last[0] + 1:
            self.discontinue(stream_id, "source_sequence_gap")
        if last is not None and (sequence <= last[0] or source_identity == last[1]):
            self.duplicates += 1
            return None
        if not isinstance(payload, bytes) or not payload or len(payload) > self.config.max_bytes:
            self.discontinue(stream_id, "oversized_media", duration_s)
            raise ValueError("media requires nonempty bytes within the session budget")
        now = self.clock()
        arrival = now if arrival_monotonic is None else arrival_monotonic
        if arrival > now:
            raise ValueError("arrival timing must use this process's monotonic clock")
        buffer_id = uuid.uuid4().hex
        data = payload
        ref = MediaReference(self.scope, source, channel, stream_id, epoch, sequence,
                             source_identity, format, buffer_id, len(data), arrival,
                             time.time() if observed_at is None else observed_at,
                             arrival + self.config.reference_ttl_s, buffer_id, source_pts,
                             source_timebase, clock_domain, clock_uncertainty_s, duration_s)
        if len(data) > self.config.max_bytes or (format.modality == "audio" and duration_s > self.config.audio_queue_s):
            self.discontinue(stream_id, "oversized_media", duration_s)
            raise ValueError("media exceeds its declared byte or duration budget")
        metadata = asdict(ref)
        metadata.pop("scope")
        metadata["event_class"] = "record"
        self._publishing.add(stream_id)
        try:
            receipt = await self.port.admit_record("media.window.received", metadata,
                scope=self.scope, dedup_key=f"{stream_id}:{epoch}:{sequence}", noise_gate=self.noise_gate)
            if (self._closed or self._streams.get(stream_id) != (source, channel, format, epoch)
                    or not receipt.admitted or receipt.scope != self.scope):
                raise ValueError("media window admission refused or revoked")
            if ref.expires_monotonic <= self.clock():
                self.discontinue(stream_id, "admission_delay", duration_s)
                return None
            admission_id = hashlib.sha256(json.dumps(asdict(receipt), sort_keys=True).encode()).hexdigest()
            from dataclasses import replace
            ref = replace(ref, admission_id=admission_id)
            self._evict()
            self._last[stream_id] = (sequence, source_identity)
            if not self._make_room(ref):
                # Video yields to retained audio; never reset an audio reader for
                # camera pressure. A dropped incoming audio packet has known loss.
                for consumer in tuple(self._consumers):
                    if consumer.stream_id == stream_id:
                        consumer.dropped += 1
                        if format.modality == "audio":
                            consumer._record_gap(epoch, "buffer_pressure", duration_s)
                return None
            self._buffers[buffer_id] = (ref, data)
            self._bytes += len(data)
            self._last[stream_id] = (sequence, source_identity)
            self.received += 1
            self.verified_ingested += int(identity_verified)
            for consumer in tuple(self._consumers):
                if consumer.stream_id == stream_id:
                    consumer.push(ref)
            return ref
        finally:
            self._publishing.discard(stream_id)

    def video_references(self, *, scope: RecordScope, at_monotonic: float) -> tuple[MediaReference, ...]:
        """Newest admitted frame per source at a local turn boundary, never a future frame.

        Alignment uses local arrival only. It cannot establish exposure/speech
        synchronization or compare a remote clock with this process's epoch.
        """
        if self._closed or scope != self.scope or not math.isfinite(at_monotonic) or at_monotonic > self.clock():
            raise ValueError("media selection requires a live caller and local arrival boundary")
        self._evict()
        selected: dict[str, MediaReference] = {}
        for ref, _ in self._buffers.values():
            if ref.format.modality == "video" and 0 <= at_monotonic - ref.arrival_monotonic <= self.config.reference_ttl_s:
                prior = selected.get(ref.stream_id)
                if prior is None or (ref.arrival_monotonic, ref.sequence) > (prior.arrival_monotonic, prior.sequence):
                    selected[ref.stream_id] = ref
        return tuple(selected[key] for key in sorted(selected))

    def resolve(self, reference: MediaReference, *, scope: RecordScope) -> bytes:
        self._evict()
        entry = self._buffers.get(reference.buffer_id)
        stream = self._streams.get(reference.stream_id)
        if (self._closed or scope != self.scope or reference.scope != scope or entry is None
                or entry[0] != reference or stream is None or stream[3] != reference.epoch):
            raise ValueError("media reference is expired, revoked or belongs to another caller")
        return entry[1]

    def discontinue(self, stream_id: str, reason: str, duration_s: float | None = None) -> None:
        stream = self._streams.get(stream_id)
        if stream is None:
            return
        for consumer in tuple(self._consumers):
            if consumer.stream_id == stream_id:
                consumer.discontinue(stream[3], reason, duration_s)

    async def close_stream(self, stream_id: str, *, scope: RecordScope) -> None:
        if scope != self.scope or stream_id not in self._streams:
            raise ValueError("stream is not owned by this caller")
        del self._streams[stream_id]
        self._last.pop(stream_id, None)
        for consumer in tuple(self._consumers):
            if consumer.stream_id == stream_id:
                await consumer.aclose()
        self._evict()

    def restart(self, stream_id: str, *, reason: str = "source_restart") -> None:
        source, channel, format, epoch = self._streams[stream_id]
        self._streams[stream_id] = (source, channel, format, epoch + 1)
        self._last.pop(stream_id, None)
        self.discontinue(stream_id, reason)
        self._evict()

    def _remove_buffer(self, key: str, reason: str) -> None:
        ref, data = self._buffers.pop(key)
        self._bytes -= len(data)
        for consumer in tuple(self._consumers):
            if consumer.stream_id == ref.stream_id:
                consumer.lose(ref, reason)

    def _make_room(self, incoming: MediaReference) -> bool:
        pinned = {c._in_use.buffer_id for c in self._consumers if c._in_use is not None}
        # Reclaim video first. Video cannot consume the ordered audio reserve.
        candidates = [key for key, (ref, _) in self._buffers.items()
                      if key not in pinned and ref.format.modality == "video"]
        if incoming.format.modality == "audio":
            candidates.extend(key for key, (ref, _) in self._buffers.items()
                              if key not in pinned and ref.format.modality == "audio")
        for key in candidates:
            if self._bytes + incoming.byte_count <= self.config.max_bytes:
                break
            self._remove_buffer(key, "buffer_pressure")
        return self._bytes + incoming.byte_count <= self.config.max_bytes

    def _evict(self) -> None:
        now = self.clock()
        for key, (ref, _) in tuple(self._buffers.items()):
            stream = self._streams.get(ref.stream_id)
            if ref.expires_monotonic <= now or stream is None or stream[3] != ref.epoch:
                self._remove_buffer(key, "reference_expired")

    def status(self) -> dict[str, object]:
        self._evict()
        elapsed = self.clock() - self._started
        return {"scope": asdict(self.scope), "streams": len(self._streams), "bytes": self._bytes,
                "unique_ingested": self.received, "duplicates": self.duplicates,
                "source_verified_ingested": self.verified_ingested,
                "ingestion_fps": self.received / elapsed if elapsed > 0 else 0.0,
                "provider_fps": None, "capture_fps": None,
                "consumers": [{"stream_id": c.stream_id, "queued_duration_s": c._duration,
                               "queued_packets": len(c._items), "dropped_packets": c.dropped,
                               "in_use": c._in_use is not None,
                               "gap_pending": c._gap is not None} for c in self._consumers]}

    async def aclose(self) -> None:
        self._closed = True
        self._streams.clear()
        for consumer in tuple(self._consumers):
            await consumer.aclose()
        self._buffers.clear()
        self._last.clear()
        self._bytes = 0


class SessionMediaPump:
    """Read one admitted local source without a FIFO or another capture opener."""

    def __init__(self, store: SessionMediaStore, stream_id: str, source: MediaSource) -> None:
        if stream_id not in store._streams or not isinstance(source, MediaSource):
            raise ValueError("A source must be bound to an admitted stream")
        self.store, self.stream_id, self.source = store, stream_id, source
        self._closed = False
        self.captured = 0
        self.verified = 0
        self.ingested = 0
        self.verified_ingested = 0
        self._last_arrival: float | None = None
        self._clock_domain = ""
        self._clock_uncertainty: float | None = None
        self._started = store.clock()

    async def run(self) -> None:
        while not self._closed:
            packet = await asyncio.wait_for(self.source.read(), self.store.config.operation_timeout_s)
            if self._closed:
                return
            if not isinstance(packet, MediaPacket):
                raise ValueError("Media sources must return immutable capture packets")
            source, channel, format, epoch = self.store._streams[self.stream_id]
            if packet.format.modality != format.modality:
                raise ValueError("Source cannot change an admitted stream's modality")
            if packet.format != format or packet.discontinuity:
                self.store._streams[self.stream_id] = (source, channel, packet.format, epoch)
                self.store.restart(self.stream_id, reason=packet.discontinuity or "source_format_changed")
            if packet.format.modality == "audio":
                await asyncio.wait_for(self.store.wait_for_audio_space(self.stream_id, packet.duration_s),
                                       self.store.config.operation_timeout_s)
                if self._closed:
                    return
            self.captured += 1
            self.verified += int(packet.identity_verified)
            reference = await self.store.publish(self.stream_id, packet.payload, sequence=packet.sequence,
                source_identity=packet.source_identity, duration_s=packet.duration_s,
                source_pts=packet.source_pts, source_timebase=packet.source_timebase,
                clock_domain=packet.clock_domain, clock_uncertainty_s=packet.clock_uncertainty_s,
                arrival_monotonic=packet.arrival_monotonic, observed_at=packet.observed_at,
                identity_verified=packet.identity_verified)
            if reference is not None:
                self.ingested += 1
                self.verified_ingested += int(packet.identity_verified)
                self._last_arrival = reference.arrival_monotonic
                self._clock_domain = reference.clock_domain
                self._clock_uncertainty = reference.clock_uncertainty_s

    def status(self) -> dict[str, object]:
        now = self.store.clock()
        elapsed = now - self._started
        source, channel, _, _ = self.store._streams.get(self.stream_id, ("", "", None, 0))
        return {"stream_id": self.stream_id, "source": source, "channel": channel,
                "captured_packets": self.captured, "unique_ingested": self.ingested,
                "ingestion_fps": self.ingested / elapsed if elapsed > 0 else 0.0,
                "arrival_age_s": max(0.0, now - self._last_arrival) if self._last_arrival is not None else None,
                "clock_domain": self._clock_domain, "clock_uncertainty_s": self._clock_uncertainty,
                "source_verified_packets": self.verified,
                "source_verified_ingested": self.verified_ingested,
                "verified_ingestion_fps": self.verified_ingested / elapsed if elapsed > 0 else 0.0,
                "provider_fps": None,
                "capture_fps": None, "closed": self._closed}

    async def aclose(self) -> None:
        self._closed = True
        await self.source.aclose()
