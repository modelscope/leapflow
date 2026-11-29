# Copyright (c) Alibaba, Inc. and its affiliates.
"""Replay raw NDJSON segment files through the event detector.

Reads the segment files produced by ``ReadingStore._append_raw`` and feeds each
sample — expanded from its lossless run — through ``HardwareEventDetector.observe()``
in strict file order. The result is a deterministic event sequence: replaying the
same file twice always yields identical output, because the detector is stateful per
channel and the inputs arrive in the same order.

Two entry points:

* ``replay_segment(path, detector)`` — library API returning the event list.
* ``run_replay(path)`` — CLI helper that builds a minimal detector from the first
  reading's metadata and prints each event.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any, Iterable, Iterator

from leapflow.hardware.context import Channel, Envelope, HardwareContext
from leapflow.hardware.raw_encoding import FORMAT, expand_record
from leapflow.hardware.stream import HardwareEvent, HardwareEventDetector, ReadingRing
from leapflow.hardware.transport import Reading

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReplayReport:
    """Exact expanded sample count and events from one streaming pass."""

    readings: int
    events: tuple[HardwareEvent, ...]


def _reading_from_dict(data: dict[str, Any]) -> Reading:
    """Reconstruct a ``Reading`` from its ``to_dict()`` form.

    ``monotonic_at`` is absent in persisted data (see ``Reading.to_dict``).
    We synthesise it from ``observed_at`` so that elapsed-time calculations inside
    the detector produce the same wall-clock deltas the device originally did.
    Using wall-clock for monotonic is acceptable here because replay never competes
    with a live clock: there is no NTP step to worry about, and the only consumer
    of the monotonic field is rate-of-change arithmetic that needs a delta, not an
    absolute epoch.
    """
    return Reading(
        device_id=data.get("device_id", ""),
        channel_id=data.get("channel_id", ""),
        value=data.get("value"),
        quantity=data.get("quantity", ""),
        unit=data.get("unit", ""),
        observed_at=float(data.get("observed_at", 0.0)),
        monotonic_at=float(data.get("observed_at", 0.0)),
        sequence=int(data.get("sequence", 0)),
        quality=str(data.get("quality", "ok")),
        sequence_scope=str(data.get("sequence_scope", "channel")),
        acquisition_at=data.get("acquisition_at"),
        acquisition_epoch=str(data.get("acquisition_epoch", "")),
    )


def _segment_readings(path: Path) -> Iterator[Reading]:
    """Stream expanded readings; headers and malformed lines are never samples."""
    header: dict[str, Any] = {}
    try:
        with path.open(encoding="utf-8") as handle:
            for lineno, raw_line in enumerate(handle, start=1):
                if not raw_line.strip():
                    continue
                try:
                    data = json.loads(raw_line)
                    if not isinstance(data, dict):
                        raise ValueError("raw reading must be a JSON object")
                    if "format" in data:
                        if data["format"] != FORMAT:
                            raise ValueError("unsupported raw reading format")
                        header = data
                        continue
                    if not {"value", "observed_at", "sequence"} <= data.keys():
                        raise ValueError("raw reading is missing sample fields")
                    readings = [_reading_from_dict(sample) for sample in expand_record(data, header)]
                except (ValueError, TypeError, KeyError, OverflowError) as exc:
                    logger.warning("Skipping unparseable line %d in %s: %s", lineno, path, exc)
                    continue
                yield from readings
    except OSError as exc:
        logger.error("Cannot read segment %s: %s", path, exc)


def _replay_readings(readings: Iterable[Reading], detector: HardwareEventDetector) -> ReplayReport:
    """Use the live ring's scope- and epoch-aware gap accounting during replay."""
    ring = ReadingRing(capacity=2)
    events: list[HardwareEvent] = []
    count = 0
    for reading in readings:
        count += 1
        events.extend(detector.observe(reading, lost=ring.record(reading)))
    return ReplayReport(readings=count, events=tuple(events))


def replay_segment(
    path: Path,
    detector: HardwareEventDetector,
) -> list[HardwareEvent]:
    """Replay one NDJSON segment through *detector*, returning every event produced.

    Lines that cannot be parsed are logged and skipped — a partially written line at
    the tail of a segment is expected (the writer may have been interrupted) and must
    not abort the rest.

    Readings arrive in file order with the same scope- and epoch-aware loss
    accounting as live sampling. Device-wide sequence strides are not channel loss.
    """
    return list(_replay_readings(_segment_readings(path), detector).events)


def _build_replay_detector(
    device_id: str,
    channel_id: str,
    quantity: str = "",
    unit: str = "",
) -> HardwareEventDetector:
    """Build a minimal detector for a replay that has no live registry.

    Uses a permissive envelope — no limits, no rate constraints — so the replay
    faithfully surfaces quality, staleness, and sample-loss events without
    injecting threshold opinions that are absent from the segment file.
    """
    channel = Channel(
        channel_id=channel_id,
        direction="read",
        quantity=quantity,
        unit=unit,
        envelope=Envelope(),
    )
    context = HardwareContext(device_id=device_id, channels=(channel,))
    return HardwareEventDetector(context, channel)


def run_replay(path: Path) -> list[HardwareEvent]:
    """CLI convenience: replay a segment using metadata from the first reading.

    Returns the event list so the caller can render or serialise it.
    """
    return list(replay_report(path).events)


def replay_report(path: Path) -> ReplayReport:
    """Replay a segment once and count expanded samples, excluding headers and bad lines."""
    readings = _segment_readings(path)
    first = next(readings, None)
    if first is None:
        logger.warning("Segment %s contains no valid readings", path)
        return ReplayReport(readings=0, events=())
    detector = _build_replay_detector(
        device_id=first.device_id,
        channel_id=first.channel_id,
        quantity=first.quantity,
        unit=first.unit,
    )
    return _replay_readings(chain((first,), readings), detector)
