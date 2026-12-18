# Copyright (c) Alibaba, Inc. and its affiliates.
"""Bounded task evidence and cache-only Runtime snapshots.

No transport, persistence or event-bus work belongs here. A projection is owned by
one session engine, not the template or hardware registry. Hooks retain references
only; their failure cannot change execution. Availability is never consumption.
"""
from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass, fields
from itertools import islice
from typing import Any, Callable, Mapping, Sequence

from leapflow.hardware.observability.runtime_stats import RuntimeStatistics

SCHEMA_VERSION = 1
MAX_SOURCES = 12
MAX_REFERENCES = 64
MAX_TRACKED_SOURCES = MAX_REFERENCES
MAX_PAYLOAD_BYTES = 32 * 1024
MAX_IMAGES = 2
MAX_IMAGE_CHARS = (700 * 1024 + 2) // 3 * 4
REFERENCE_TTL_S = 600.0
_MAX_TEXT = 160


@dataclass(frozen=True)
class RuntimeMonitorSettings:
    """Presentation-only budgets; hard protocol/work ceilings cannot be raised."""

    cadence_s: float = 0.5
    rpc_timeout_s: float = 2.0
    max_groups: int = 16
    observer_channels: int = 12
    observer_workers: int = 2
    observer_frame_bytes: int = 100 * 1024
    media_bytes_s: int = 1024 * 1024
    observer_decoded_pixels: int = 2 * 1024 * 1024
    work_ms: float = 50.0
    confirm_samples: int = 4
    recovery_s: float = 30.0
    render_ms: float = 20.0
    statistics_s: float = 10.0

    @classmethod
    def parse(cls, raw: Any = "{}") -> RuntimeMonitorSettings:
        data = json.loads(raw or "{}") if isinstance(raw, str) else raw
        if not isinstance(data, Mapping) or set(data) - {f.name for f in fields(cls)}:
            raise ValueError("Runtime budgets must be an object with declared fields.")
        bounds = {"cadence_s": (.1, 10), "rpc_timeout_s": (.1, 10), "max_groups": (1, 16),
                  "observer_channels": (1, 12), "observer_workers": (1, 2),
                  "observer_frame_bytes": (1024, 100 * 1024), "media_bytes_s": (1024, 1024 * 1024),
                  "observer_decoded_pixels": (1, 2 * 1024 * 1024),
                  "work_ms": (1, 1000), "confirm_samples": (1, 100), "recovery_s": (1, 600),
                  "render_ms": (1, 1000), "statistics_s": (1, 60)}
        defaults = cls()
        for key, value in data.items():
            lo, hi = bounds[key]
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                    or not lo <= value <= hi or (isinstance(getattr(defaults, key), int) and not isinstance(value, int))):
                raise ValueError(f"Runtime {key} must be between {lo} and {hi} with the declared numeric type.")
        return cls(**data)

    def browser_budget(self) -> dict[str, float]:
        return {"render_ms": self.render_ms, "statistics_s": self.statistics_s}


def _text(value: Any) -> str:
    return str(value or "")[:_MAX_TEXT]


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _value(value: Any) -> Any:
    """Only compact measured values; never nested payloads, images or raw buffers."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value[:_MAX_TEXT]
    if isinstance(value, (list, tuple)):
        return [_number(item) for item in value[:MAX_SOURCES]]
    if isinstance(value, Mapping):
        return {_text(key): _number(item) for key, item in islice(value.items(), MAX_SOURCES)}
    return _number(value)


def _cached_points(registry: Any, device: str, channel: str, *, now: float, mono: float) -> list[dict[str, Any]]:
    """Preserve cached excursions between deliveries, using local reception time.

    At most 128 retained samples and two two-second buckets. Remote acquisition
    clocks never become aligned wall times here; this is explicitly reception.
    """
    read = getattr(registry, "cached_samples", None)
    if not callable(read):
        return []
    buckets: dict[float, dict[str, Any]] = {}
    for sample in islice(read(device, channel, limit=128), 128):
        at = _number(getattr(sample, "monotonic_at", None))
        if at is None or not 0 <= mono - at <= 2:
            continue
        bucket = math.floor((now - mono + at) / 2) * 2
        point = buckets.setdefault(bucket, {"x": bucket, "values": {}})
        value = _value(sample.value)
        components = enumerate(value) if isinstance(value, list) else value.items() if isinstance(value, dict) else [("", value)]
        for component, item in components:
            key = str(component)
            cell = point["values"].setdefault(key, {"y": None, "lo": None, "hi": None})
            item = _number(item) if sample.quality == "ok" else None
            cell["y"] = item
            if item is not None:
                cell["lo"] = item if cell["lo"] is None else min(cell["lo"], item)
                cell["hi"] = item if cell["hi"] is None else max(cell["hi"], item)
    return [buckets[key] for key in sorted(buckets)[-2:]]


class RuntimeProjection:
    """One active run, bounded recent references and cumulative evidence counts."""

    def __init__(self, session_id: str, run_id: str) -> None:
        self.session_id = session_id
        self.run_id = run_id
        self.generation = uuid.uuid4().hex
        self.started_at = time.time()
        self.started_mono = time.monotonic()
        self.sequence = 0
        self.references: deque[dict[str, Any]] = deque(maxlen=MAX_REFERENCES)
        # References to already-shared strings, never encoding or image I/O in a hook.
        self.images: dict[str, tuple[float, str, str, dict[str, Any]]] = {}
        self._reference_deadlines: dict[int, float] = {}
        self._image_deadlines: dict[str, float] = {}
        self._expiry_handle: asyncio.TimerHandle | None = None
        self.image_cleanup: Callable[[str], None] | None = None
        self.counts: Counter[str] = Counter()
        self.source_counts: dict[str, Counter[str]] = {}
        self.phase = "execution"
        self.status = "running"
        self.finished_mono: float | None = None
        self.statistics = RuntimeStatistics(self.started_mono)
        self.acquisition_baselines: dict[str, tuple[int, float, str, float | None]] = {}
        self.live_readings: dict[str, dict[str, Any]] = {}
        self.skill: dict[str, Any] = {}

    def record(self, evidence: Mapping[str, Any], *, state: str, basis: str,
               phase: str = "", tool_call_id: str = "") -> None:
        device = _text(evidence.get("device_id") or evidence.get("device"))
        channel = _text(evidence.get("channel_id") or evidence.get("channel"))
        source = _text(evidence.get("source")) or (f"{device}.{channel}" if device and channel else "")
        if not source or state not in {"observed", "consumed"} or self.finished_mono is not None:
            return
        if source not in self.source_counts and len(self.source_counts) >= MAX_TRACKED_SOURCES:
            self.counts["sources_omitted"] += 1
            return
        now = time.time()
        self.statistics.evidence(source, state, _text(phase), time.monotonic())
        self.phase = self.statistics.phase
        self.expire(now)
        self.sequence += 1
        row = {
            "sequence": self.sequence, "session_id": self.session_id,
            "task_id": self.run_id, "run_id": self.run_id,
            "source": source, "node_id": _text(evidence.get("node_id")),
            "device_id": device, "channel_id": channel, "state": state,
            "basis": basis, "phase": _text(phase) or self.phase,
            "sample_sequence": evidence.get("sequence") if type(evidence.get("sequence")) is int else None,
            "sequence_scope": _text(evidence.get("sequence_scope")),
            "image_presentation": "not_established",
            "frame_id": _text(evidence.get("frame_id") or evidence.get("observation_id")),
            "acquired_at": _number(evidence.get("observed_at") or evidence.get("timestamp")),
            "acquisition_epoch": _text(evidence.get("acquisition_epoch")),
            "consumed_at": now if state == "consumed" else None,
            "routed_at": now, "tool_call_id": _text(tool_call_id),
            # No cross-machine latency is inferred from remote timestamps.
            "latency_ms": None, "clock_relation": "unknown",
        }
        if len(self.references) == MAX_REFERENCES:
            self._reference_deadlines.pop(self.references[0]["sequence"], None)
        self.references.append(row)
        self._reference_deadlines[self.sequence] = time.monotonic() + REFERENCE_TTL_S
        self._schedule_expiry()
        self.counts[state] += 1
        self.source_counts.setdefault(source, Counter())[state] += 1

    def expire(self, now: float) -> None:
        while self.references and now - self.references[0]["routed_at"] > REFERENCE_TTL_S:
            self._reference_deadlines.pop(self.references.popleft()["sequence"], None)
        for key, item in tuple(self.images.items()):
            if now - item[0] > REFERENCE_TTL_S:
                self.images.pop(key, None)
                self._image_deadlines.pop(key, None)

    def _schedule_expiry(self) -> None:
        """One idle timer, no polling/encoding, even after the last viewer closes."""
        deadlines = (*self._reference_deadlines.values(), *self._image_deadlines.values())
        if self._expiry_handle is not None or not deadlines:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return  # synchronous owners still expire on reads; no background thread
        self._expiry_handle = loop.call_later(max(0.001, min(deadlines) - time.monotonic()), self._expire_retained)

    def _expire_retained(self) -> None:
        self._expiry_handle = None
        now = time.monotonic()
        # Retention uses monotonic time: a wall-clock correction cannot prolong it.
        while self.references and self._reference_deadlines.get(self.references[0]["sequence"], 0) <= now:
            self._reference_deadlines.pop(self.references.popleft()["sequence"], None)
        for key, deadline in tuple(self._image_deadlines.items()):
            if deadline <= now:
                self.images.pop(key, None)
                self._image_deadlines.pop(key, None)
        self._schedule_expiry()

    def dispose(self) -> None:
        """Release only observer references; never task/control/capture ownership."""
        if self._expiry_handle is not None:
            self._expiry_handle.cancel()
            self._expiry_handle = None
        self.images.clear()
        self.references.clear()
        self._reference_deadlines.clear()
        self._image_deadlines.clear()
        self.acquisition_baselines.clear()
        self.live_readings.clear()
        self.skill.clear()
        cleanup, self.image_cleanup = self.image_cleanup, None
        if cleanup is not None:
            try:
                cleanup(self.generation)
            except Exception:  # noqa: BLE001 - observer cleanup cannot fail a turn
                pass

    def image(self, evidence: Mapping[str, Any], *, tool_call_id: str, mime: str,
              data: str, presentation: str) -> None:
        """Record exact task attachment presentation, not proof of provider receipt."""
        if not evidence.get("frame_id") or not evidence.get("source"):
            return
        before = self.sequence
        shown = presentation in {"included_in_context", "already_in_context"}
        self.record(evidence, state="consumed" if shown else "observed", basis="tool_attachment",
                    tool_call_id=tool_call_id)
        if self.sequence == before:
            return
        row = self.references[-1]
        row["image_presentation"] = presentation
        row["image_reference"] = f"{self.generation}:{self.sequence}"
        row["camera"] = _text(evidence.get("camera"))
        row["capture_id"] = _text(evidence.get("capture_id"))
        row["observation_id"] = _text(evidence.get("observation_id"))
        for key in ("depth_scale_m", "depth_min_m", "depth_max_m"):
            if _number(evidence.get(key)) is not None:
                row[key] = _number(evidence[key])
        if evidence.get("color_map"):
            row["color_map"] = _text(evidence["color_map"])
        # Omitted/text-only attachments are references, not task-consumed imagery.
        if presentation not in {"included_in_context", "already_in_context"}:
            row["thumbnail_status"] = "not_presented"
            return
        if not isinstance(data, str) or len(data) > MAX_IMAGE_CHARS or mime not in {
                "image/jpeg", "image/png", "image/webp"}:
            row["thumbnail_status"] = "unavailable"
            return
        row["thumbnail_status"] = "retained"
        self.images[row["image_reference"]] = (row["routed_at"], mime, data, row.copy())
        self._image_deadlines[row["image_reference"]] = time.monotonic() + REFERENCE_TTL_S
        while len(self.images) > MAX_IMAGES:
            key = next(iter(self.images))
            self.images.pop(key)
            self._image_deadlines.pop(key, None)

    def finish(self, status: str) -> None:
        if self.finished_mono is None:
            self.status = status
            self.finished_mono = time.monotonic()
            self.counts[status if status in {"completed", "failed", "cancelled"} else "unknown"] += 1
            self.statistics.finish(status, self.finished_mono)

    def acquisition_rate(self, source: str, sample: Any) -> float | None:
        """Sequence intervals only, within one declared timebase/epoch.

        A delivery gap does not certify sample loss. Remote arrival clocks are
        not acquisition clocks, and repeated cached samples are not new samples.
        """
        if sample is None or getattr(sample, "sequence_scope", "") != "channel":
            return None
        sequence = getattr(sample, "sequence", None)
        epoch = str(getattr(sample, "acquisition_epoch", "") or "")
        at = _number(getattr(sample, "acquisition_at", None)) if epoch else None
        if at is None and getattr(sample, "rate_timebase", "") == "local":
            at = _number(getattr(sample, "monotonic_at", None))
            epoch = "local"
        if type(sequence) is not int or sequence <= 0 or at is None:
            return None
        previous = self.acquisition_baselines.get(source)
        if previous and previous[:3] == (sequence, at, epoch):
            return previous[3]
        rate = None
        if previous and previous[2] == epoch and sequence > previous[0] and at > previous[1]:
            rate = (sequence - previous[0]) / (at - previous[1])
        if source in self.acquisition_baselines or len(self.acquisition_baselines) < MAX_SOURCES:
            self.acquisition_baselines[source] = (sequence, at, epoch, rate)
        return rate


def projection_for(engine: Any) -> RuntimeProjection | None:
    """Resolve only this engine's run; never share a shallow-cloned projection."""
    session = str(getattr(engine, "_current_session_id", "") or "")
    run = str(getattr(engine, "_current_turn_id", "") or "")
    if not session or not run:
        return None
    current = getattr(engine, "_runtime_projection", None)
    if not isinstance(current, RuntimeProjection) or (current.session_id, current.run_id) != (session, run):
        if isinstance(current, RuntimeProjection):
            current.dispose()
        current = RuntimeProjection(session, run)
        engine._runtime_projection = current
    return current


def discard_runtime(engine: Any) -> None:
    """Session disposal seam, containing optional observation failures."""
    try:
        current = getattr(engine, "_runtime_projection", None)
        if isinstance(current, RuntimeProjection):
            current.dispose()
        engine._runtime_projection = None
        engine._runtime_view_key = None
    except Exception:  # noqa: BLE001 - observation cleanup cannot fail session disposal
        return


def begin_runtime(engine: Any) -> None:
    """Initialize the run clock at the existing session-entry seam, once per run."""
    try:
        projection_for(engine)
    except Exception:  # noqa: BLE001 - optional observation cannot fail a turn
        return


def record_routed_signals(engine: Any, events: Sequence[Mapping[str, Any]]) -> None:
    """Context insertion is routed evidence, not confirmation of provider input."""
    try:
        projection = projection_for(engine)
        if projection is not None:
            for event in events[-5:]:
                projection.record(event, state="observed", basis="signal_context")
    except Exception:  # noqa: BLE001 - optional observation cannot fail a turn
        return


def record_tool_observations(engine: Any, result: Mapping[str, Any], *,
                             tool_call_id: str = "", phase: str = "") -> None:
    """Record structured observations returned to the task, without copying results.

    This certifies task tool-result consumption, not that a model saw image bytes.
    Preview and model-frame references remain separate at the presentation seam.
    """
    try:
        projection = projection_for(engine)
        if projection is None or result.get("ok") is False:
            return
        candidates: list[Mapping[str, Any]] = []
        if result.get("ok") is not False and ("value" in result or "observed_at" in result):
            candidates.append(result)
        for key in ("readback", "reading", "frame", "observation"):
            item = result.get(key)
            if isinstance(item, Mapping):
                candidates.append(item)
        observations = result.get("observations")
        if isinstance(observations, (tuple, list)):
            candidates.extend(item for item in observations[:MAX_TRACKED_SOURCES] if isinstance(item, Mapping))
        for item in candidates:
            projection.record(item, state="consumed", basis="tool_result",
                              tool_call_id=tool_call_id, phase=phase)
    except Exception:  # noqa: BLE001 - optional observation cannot fail a turn
        return


def record_runtime_update(engine: Any, update: Mapping[str, Any], *, run_id: str,
                          tool_call_id: str = "") -> None:
    """Project existing skill.status feedback into its original turn only."""
    try:
        if str(getattr(engine, "_current_turn_id", "")) != run_id:
            return
        projection = projection_for(engine)
        if projection is None or projection.finished_mono is not None:
            return
        skill = {key: _text(update[key]) for key in ("run_id", "workcell", "skill_id", "status", "summary") if key in update}
        skill["elapsed_s"] = _number(update.get("elapsed_s"))
        progress = update.get("progress")
        if isinstance(progress, Mapping):
            skill["progress"] = {key: _number(progress.get(key)) for key in ("completed", "total", "step")}
            skill["progress"]["op"] = _text(progress.get("op"))
        if projection.skill != skill:
            projection.skill = skill
            phase = skill.get("skill_id", "")
            if phase:
                projection.statistics.transition(phase, time.monotonic())
                projection.phase = projection.statistics.phase
        observations = update.get("observations")
        for item in islice(observations if isinstance(observations, (list, tuple)) else (), MAX_TRACKED_SOURCES):
            if not isinstance(item, Mapping):
                continue
            device, channel = _text(item.get("device_id")), _text(item.get("channel_id"))
            source = _text(item.get("source")) or (f"{device}.{channel}" if channel else device)
            if not device or not (channel or item.get("frame_id")):
                continue
            previous = projection.live_readings.get(source)
            reading = {key: item.get(key) for key in ("device_id", "channel_id", "frame_id", "observed_at", "sequence", "quality",
                       "acquisition_at", "acquisition_epoch", "sequence_scope", "quantity", "unit", "acquisition_kind")}
            reading["value"] = _value(item.get("value"))
            if previous is not None and all(previous.get(key) == value for key, value in reading.items()):
                continue  # repeated status delivery is not a new acquisition
            if source not in projection.live_readings and len(projection.live_readings) >= MAX_TRACKED_SOURCES:
                continue
            projection.record(item, state="observed", basis="node_skill_feedback", phase=skill.get("skill_id", ""),
                              tool_call_id=tool_call_id)
            projection.live_readings.pop(source, None)
            projection.live_readings[source] = {**reading, "received_mono": time.monotonic()}
    except Exception:  # noqa: BLE001 - feedback must never change a physical outcome
        return


def _runtime_channels(registry: Any, projection: RuntimeProjection | None,
                      selected: set[str]) -> list[tuple[Any, Any]]:
    """Task evidence selects declarations before the presentation cap is applied."""
    used = set(projection.source_counts) if projection else set()
    media_devices = {r["device_id"] for r in projection.references
                     if r.get("frame_id") and r.get("device_id")} if projection else set()
    channels = [(ctx, ch) for ctx in islice(registry.contexts() if registry else (), 64)
                for ch in islice(ctx.channels, 64)
                if (f"{ctx.device_id}.{ch.channel_id}" in selected if selected else
                    not used and not (projection and projection.skill) or f"{ctx.device_id}.{ch.channel_id}" in used
                    or ch.is_media and ctx.device_id in media_devices)]
    if used and not selected:
        recent = {source: index for index, source in enumerate(projection.live_readings)}
        channels.sort(key=lambda pair: (not pair[1].is_media,
            -recent.get(f"{pair[0].device_id}.{pair[1].channel_id}", -1)))
    return channels


def record_image_presentations(engine: Any, presentations: Sequence[tuple[Any, str]]) -> None:
    """Thin presentation seam; retain bounded references, no encoding, I/O or persistence."""
    try:
        projection = projection_for(engine)
        if projection is not None:
            for attachment, status in presentations[-MAX_REFERENCES:]:
                projection.image(attachment.observation, tool_call_id=attachment.tool_call_id,
                                 mime=attachment.mime, data=attachment.data, presentation=status)
    except Exception:  # noqa: BLE001 - optional evidence cannot fail a turn
        return


def record_execution_latency(engine: Any, started_mono: float, status: str) -> None:
    """Measured tool duration at its owning seam, never remote sensor latency."""
    try:
        projection = projection_for(engine)
        if projection is not None:
            now = time.monotonic()
            projection.statistics.execution((now - started_mono) * 1000, status, now)
    except Exception:  # noqa: BLE001 - optional observation cannot fail a turn
        return


def _matches_sample(reference: Mapping[str, Any], reading: Mapping[str, Any]) -> bool:
    """Cumulative source use is not evidence for a different/latest sample."""
    acquired = reference.get("acquired_at")
    if acquired is None or acquired != reading.get("observed_at"):
        return False
    if reference.get("sample_sequence") is not None and reference["sample_sequence"] != reading.get("sequence"):
        return False
    epoch = reference.get("acquisition_epoch")
    return not epoch or epoch == reading.get("acquisition_epoch")


def finish_runtime(engine: Any, status: str) -> None:
    try:
        projection = projection_for(engine)
        if projection is not None:
            projection.finish(status)
    except Exception:  # noqa: BLE001 - optional observation cannot fail a turn
        return


def _runtime_source(registry: Any, projection: RuntimeProjection | None, context: Any,
                    channel: Any, *, now: float, mono: float) -> dict[str, Any]:
    source = f"{context.device_id}.{channel.channel_id}"
    sample = registry.latest_sample(context.device_id, channel.channel_id) if not channel.is_media else None
    feedback = projection.live_readings.get(source) if projection else None
    capture = projection.live_readings.get(context.device_id) if projection and channel.is_media else None
    reading = feedback if feedback is not None else sample.to_dict() if sample is not None else {}
    envelope = channel.envelope
    evidence = [r for r in projection.references if r["source"] == source or (
        channel.is_media and r["device_id"] == context.device_id and not r["channel_id"])] if projection else []
    counts = Counter(r["state"] for r in evidence) if channel.is_media else (
        projection.source_counts.get(source, {}) if projection else {})
    age = max(0.0, mono - feedback["received_mono"]) if feedback else (
        max(0.0, mono - sample.monotonic_at) if sample is not None else None)
    consumed = next((r.copy() for r in reversed(evidence) if r["state"] == "consumed"), None)
    exact = [r for r in evidence if _matches_sample(r, reading)]
    state = "consumed" if any(r["state"] == "consumed" for r in exact) else "observed" if exact else "available"
    stale_s = max(2.0, 3.0 / channel.sample_rate_hz) if channel.sample_rate_hz > 0 else None
    availability = "unavailable" if not reading or reading.get("quality") != "ok" else (
        "stale" if stale_s is not None and age is not None and age > stale_s else "available")
    return {
        "source": source, "device_id": _text(context.device_id), "channel_id": _text(channel.channel_id),
        "node_id": _text(getattr(context, "location", "")),
        "machine": _text(getattr(context, "display_name", "")) or _text(context.device_id),
        "device_class": _text(context.device_class), "quantity": _text(channel.quantity), "unit": _text(channel.unit),
        "representation": _text(channel.representation), "declared_hz": _number(channel.sample_rate_hz),
        "limits": {"min": _number(envelope.min_value), "max": _number(envelope.max_value)},
        "reading": {key: reading.get(key) for key in (
            "observed_at", "sequence", "quality", "sequence_scope", "acquisition_at", "acquisition_epoch")},
        "value": _value(reading.get("value")), "age_s": age,
        "cached_points": _cached_points(registry, context.device_id, channel.channel_id, now=now, mono=mono)
                         if not channel.is_media and not feedback else [],
        "chart_timebase": "local_reception", "cached_sample_limit": 128,
        "reading_basis": "node_skill_feedback" if feedback else "registry_cache",
        "state": state, "task_state": "consumed" if counts.get("consumed") else "observed" if counts else "unknown",
        "counts": dict(counts), "attribution": "task_evidence" if exact else "task_dependency" if evidence else "infrastructure",
        "last_consumed": consumed, "availability": availability,
        "device_capture": {key: capture.get(key) for key in ("frame_id", "observed_at", "acquisition_kind")}
                          if capture else {},
        "device_capture_age_s": max(0.0, mono - capture["received_mono"]) if capture else None,
        "acquired_hz": projection.acquisition_rate(source, sample) if projection and not feedback and availability == "available" else None,
        "consumed_hz": projection.statistics.consumption_rate(source, mono) if projection else None,
        "rate_window_s": 30, "phase": projection.phase if projection else "",
        "media_status": "cache_reference_only" if channel.is_media else "not_media",
    }


def _selected_reference(row: Mapping[str, Any], selected: set[str]) -> bool:
    return not selected or row["source"] in selected or (
        not row.get("channel_id") and bool(row.get("device_id"))
        and any(source.startswith(f"{row['device_id']}.") for source in selected))


def project_realtime(status: Mapping[str, Any] | None, *, session_id: str) -> dict[str, Any] | None:
    """Compact, caller-bound media metadata; never transcripts or provider payloads."""
    if not isinstance(status, Mapping) or status.get("session_id") != session_id:
        return None
    def mapping(value: Any) -> Mapping[str, Any]:
        return value if isinstance(value, Mapping) else {}

    def rows(value: Any) -> list[Mapping[str, Any]]:
        return [row for row in value[:MAX_SOURCES] if isinstance(row, Mapping)] if isinstance(value, (list, tuple)) else []

    def fields(row: Mapping[str, Any], *, text: tuple[str, ...] = (),
               numbers: tuple[str, ...] = (), flags: tuple[str, ...] = ()) -> dict[str, Any]:
        return ({key: _text(row.get(key)) if isinstance(row.get(key), str) else "" for key in text}
                | {key: _number(row.get(key)) for key in numbers}
                | {key: row.get(key) if type(row.get(key)) is bool else None for key in flags})

    result: dict[str, Any] = fields(status, text=("state", "input_mode"))
    result.update(session_id=session_id, muted=status.get("muted") is True,
                  hold_verified=status.get("hold_verified") if type(status.get("hold_verified")) is bool else None)
    for key in ("action_epoch", "output_epoch", "committed_turns", "played_samples", "uncommitted_audio_bytes"):
        result[key] = _number(status.get(key))
    latency = mapping(status.get("latency"))
    metrics = ("first_text_ms", "first_audio_ms", "hold_request_ms", "hold_response_ms")
    result["latency"] = fields(latency, text=("clock", "input_boundary"),
        numbers=(*metrics, "consent_wait_ms", "source_sample_latency_ms", "acoustic_output_latency_ms",
                 "mechanical_stop_latency_ms", "sample_limit"), flags=("consent_wait_excluded",))
    result["latency"]["percentiles"] = {metric: fields(mapping(mapping(latency.get("percentiles")).get(metric)),
        numbers=("sample_count", "p50_ms", "p95_ms", "p99_ms")) for metric in metrics}
    result["failure_code"] = fields(mapping(status.get("failure") or status.get("audio_failure")), text=("code",))["code"]
    media = mapping(status.get("media"))
    result["media"] = fields(media, numbers=(
        "bytes", "unique_ingested", "duplicates", "source_verified_ingested", "ingestion_fps", "provider_fps", "capture_fps"))
    result["media"]["consumers"] = [fields(row, text=("stream_id",),
        numbers=("queued_duration_s", "queued_packets", "dropped_packets"), flags=("in_use", "gap_pending"))
        for row in rows(media.get("consumers"))]
    result["sources"] = [fields(row, text=("source", "channel", "stream_id", "clock_domain"),
        numbers=("captured_packets", "unique_ingested", "ingestion_fps", "source_verified_packets",
                 "source_verified_ingested", "verified_ingestion_fps", "provider_fps", "capture_fps",
                 "arrival_age_s", "clock_uncertainty_s"), flags=("closed",))
        for row in rows(status.get("sources"))]
    model = mapping(status.get("semantic_model"))
    result["semantic_model"] = fields(model, text=("service_id", "model", "role", "processing_location", "response_mode"))
    result["semantic_model"]["native_duplex"] = model.get("native_duplex") is True
    scope = mapping(model.get("scope"))
    transport = mapping(model.get("media_transport"))
    node = mapping(transport.get("node"))
    exact_scope = (scope.get("session_id") == session_id and bool(scope.get("profile_id"))
                   and bool(scope.get("workspace_id")))
    result["model_transport"] = None
    if exact_scope and transport.get("scope") == scope:
        result["model_transport"] = fields(transport,
                    text=("state", "protocol", "status_observation", "status_error"),
                    numbers=("status_age_s", "status_round_trip_s"), flags=("native_duplex", "status_refresh"))
        result["model_transport"]["node_state"] = fields(node, text=("state",))["state"]
        result["model_transport"]["model_conformance"] = "not_qualified"
    cameras = mapping(node.get("node_cameras")) if transport else mapping(model.get("node_cameras"))
    result["node_cameras"] = None
    if exact_scope and cameras.get("scope") == scope and (
            not transport or transport.get("scope") == scope and node.get("scope") == scope):
        result["node_cameras"] = fields(cameras, text=("state", "alignment", "evidence_boundary"),
            numbers=("selected_images", "prepared_requests", "sampling_fps_limit"))
        result["node_cameras"]["latest_prepared"] = [fields(row,
            text=("source", "channel", "stream_id", "source_identity", "admission_id", "clock_domain"),
            numbers=("epoch", "sequence", "source_pts", "source_timebase", "clock_uncertainty_s",
                     "arrival_age_at_commit_s", "arrival_age_now_s")) for row in rows(cameras.get("latest_prepared"))]
        result["node_cameras"]["capture"] = [fields(row, text=("source", "channel", "stream_id", "clock_domain"),
            numbers=("captured_packets", "unique_ingested", "source_verified_packets", "source_verified_ingested",
                     "ingestion_fps", "verified_ingestion_fps", "provider_fps", "capture_fps",
                     "arrival_age_s", "clock_uncertainty_s"),
            flags=("closed",)) for row in rows(cameras.get("capture"))]
    result["models"] = {_text(task): fields(row, text=("service_id",),
        numbers=("input_bytes", "output_bytes", "usage_tokens"), flags=("closed",))
        for task, row in islice(mapping(status.get("models")).items(), 4) if isinstance(row, Mapping)}
    return result


def build_runtime_snapshot(registry: Any, engine: Any, *, session_id: str,
                           run_id: str = "", sources: Sequence[str] = (),
                           after: int = 0, realtime: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Bulk compact read of existing declarations/rings; no history or device I/O."""
    started = time.monotonic()
    projection = projection_for(engine)
    active_run = str(getattr(engine, "_current_turn_id", "") or "")
    if run_id and run_id != active_run:
        return {"ok": False, "code": "run_changed", "schema_version": SCHEMA_VERSION,
                "session_id": session_id, "run_id": active_run,
                "error": "The selected run ended. Reopen /board runtime from this session to follow its current run; task execution is unaffected."}
    now, mono = time.time(), time.monotonic()
    if projection:
        outcome = getattr(engine, "_last_turn_outcome", None)
        if outcome is not None and getattr(outcome, "turn_id", "") == active_run:
            projection.finish(str(outcome.status))
        projection.expire(now)
    selected = set(str(source) for source in sources[:MAX_SOURCES])
    rows: list[dict[str, Any]] = []
    omitted = 0
    channels = _runtime_channels(registry, projection, selected)
    omitted = max(0, len(channels) - MAX_SOURCES)
    for context, channel in channels[:MAX_SOURCES]:
        rows.append(_runtime_source(registry, projection, context, channel, now=now, mono=mono))
    references = []
    if projection:
        references = [row.copy() for row in projection.references if row["sequence"] > after
                      and _selected_reference(row, selected)]
    sequence = projection.sequence if projection else 0
    snapshot: dict[str, Any] = {
        "ok": True, "schema_version": SCHEMA_VERSION,
        "scope": {"session_id": session_id, "run_id": active_run},
        "session_id": session_id, "run_id": active_run,
        "generation": projection.generation if projection else "idle",
        "sequence": sequence, "generated_at": now,
        "resync": bool(after > sequence or (references and after and references[0]["sequence"] > after + 1)),
        "status": projection.status if projection else "idle", "phase": projection.phase if projection else "",
        "skill": dict(projection.skill) if projection else {},
        "realtime": project_realtime(realtime, session_id=session_id),
        "source_scope": "task_dependencies" if projection and (projection.skill or projection.source_counts) else "infrastructure",
        "elapsed_s": max(0.0, (projection.finished_mono or time.monotonic()) - projection.started_mono) if projection else None,
        "sources": rows, "sources_omitted": omitted, "references": references,
        "source_catalog": [_text(f"{ctx.device_id}.{ch.channel_id}") for ctx, ch in channels[:MAX_TRACKED_SOURCES]],
        "consumed_images": [dict(row, thumbnail_status="retained" if row.get("image_reference") in projection.images
                                 else "unavailable")
                            for row in list(projection.references)[-MAX_REFERENCES:]
                            if row.get("image_reference") and row["state"] == "consumed"
                            and _selected_reference(row, selected)][-MAX_IMAGES:]
                           if projection else [],
        "statistics": dict(projection.statistics.snapshot(mono)) if projection else {
            "counts": {}, "sample_count": 0, "latency": {"sample_count": 0, "p50_ms": None, "p95_ms": None}},

        "observer": {"snapshot_ms": (time.monotonic() - started) * 1000, "fidelity": "cached",
                     "media_bytes": 0},
    }
    return fit_runtime_snapshot(snapshot, selected=selected)


def fit_runtime_snapshot(snapshot: dict[str, Any], *, selected: set[str] | None = None,
                         max_bytes: int = MAX_PAYLOAD_BYTES) -> dict[str, Any]:
    """Reapply the wire cap after optional daemon enrichment/redaction."""
    # Do not mutate cached cumulative aggregates while fitting this wire response.
    max_bytes = min(MAX_PAYLOAD_BYTES, max(1024, int(max_bytes)))
    statistics = snapshot["statistics"] = dict(snapshot.get("statistics", {}))
    statistics["windows"] = dict(statistics.get("windows", {}))
    statistics["source_phases"] = [row.copy() for row in statistics.get("source_phases", ())
                                   if _selected_reference(row, selected or set())]
    statistics["phases"] = [row.copy() for row in statistics.get("phases", ())]
    # Exact wire bound, including UTF-8 and escaped text. Shed observer evidence only.
    while len(json.dumps(snapshot, ensure_ascii=True, allow_nan=False).encode()) > max_bytes:
        if snapshot.get("references"):
            snapshot["references"].pop(0)
            snapshot["resync"] = True
        elif statistics["source_phases"]:
            statistics["source_phases"].pop(0)
            statistics["source_phases_omitted"] = statistics.get("source_phases_omitted", 0) + 1
        elif snapshot.get("sources"):
            snapshot["sources"].pop()
            snapshot["sources_omitted"] = snapshot.get("sources_omitted", 0) + 1
        elif statistics["phases"]:
            statistics["phases"].pop(0)
            statistics["phases_omitted"] = statistics.get("phases_omitted", 0) + 1
        elif snapshot.get("consumed_images"):
            snapshot["consumed_images"].pop(0)
        elif snapshot.get("source_catalog"):
            snapshot["source_catalog"].pop()
        elif snapshot.get("realtime"):
            snapshot["realtime"] = None
            snapshot["realtime_omitted"] = True
        elif statistics["windows"]:
            statistics["windows"].pop(next(iter(statistics["windows"])))
            statistics["windows_omitted"] = statistics.get("windows_omitted", 0) + 1
        else:
            return {key: snapshot[key] for key in (
                "ok", "schema_version", "scope", "session_id", "run_id", "generation",
                "sequence", "generated_at", "status", "phase", "elapsed_s") if key in snapshot} | {
                    "sources": [], "references": [], "consumed_images": [], "resync": True,
                    "realtime": None, "realtime_omitted": bool(snapshot.get("realtime_omitted")),
                    "fidelity": "reduced", "statistics": {},
                    "notice": "Observer payload reduced to fit the telemetry budget; task execution is unaffected."}
    return snapshot
