# Copyright (c) Alibaba, Inc. and its affiliates.
"""Compact, lossless NDJSON encoding for raw reading segments.

Each segment starts with shared channel metadata. A run record represents readings
with identical values and quality. Sequence strides or arrays and timestamp arrays retain exact
wall-clock and acquisition instants, including irregular sampling; no deadband,
rounding or bias compensation is applied to physical evidence.
"""

from __future__ import annotations

import json
from typing import Any, Iterator, Mapping, Sequence

from leapflow.hardware.transport import Reading

FORMAT = "leapflow.readings/2"
_SHARED = ("device_id", "channel_id", "quantity", "unit", "sequence_scope", "acquisition_epoch")


def segment_header(reading: Reading) -> dict[str, Any]:
    """Return the shared metadata for a newly opened segment."""
    return {"format": FORMAT, **{key: getattr(reading, key) for key in _SHARED}}


def _same_value(previous: Any, value: Any) -> bool:
    """Exact payload identity: nested ``1``/``True``/``1.0`` and ``0.0``/``-0.0`` never merge."""
    if type(value) is not type(previous):
        return False
    if isinstance(value, (str, int)):
        return value == previous
    return json.dumps(value, ensure_ascii=False) == json.dumps(previous, ensure_ascii=False)


def _same_run(previous: Reading, reading: Reading) -> bool:
    return (
        _same_value(previous.value, reading.value)
        and reading.quality == previous.quality
        and all(getattr(reading, key) == getattr(previous, key) for key in _SHARED)
        and (reading.acquisition_at is None) == (previous.acquisition_at is None)
    )


def compact_records(
    readings: Sequence[Reading], header: Mapping[str, Any],
) -> Iterator[dict[str, Any]]:
    """Encode readings without repeating metadata or unchanged payloads."""
    start = 0
    while start < len(readings):
        end = start + 1
        while end < len(readings) and _same_run(readings[end - 1], readings[end]):
            end += 1
        first = readings[start]
        record = {
            "observed_at": first.observed_at, "value": first.value,
            "sequence": first.sequence, "quality": first.quality,
        }
        record.update({key: getattr(first, key) for key in _SHARED
                       if getattr(first, key) != header[key]})
        if first.acquisition_at is not None:
            record["acquisition_at"] = first.acquisition_at
        if end - start > 1:
            record.update(count=end - start, until=readings[end - 1].observed_at,
                          observed_times=[r.observed_at for r in readings[start + 1:end]])
            step = readings[start + 1].sequence - first.sequence
            if all(r.sequence == first.sequence + i * step
                   for i, r in enumerate(readings[start:end])):
                if step != 1:
                    record["sequence_step"] = step
            else:
                record["sequences"] = [r.sequence for r in readings[start + 1:end]]
            if first.acquisition_at is not None:
                record["acquisition_times"] = [r.acquisition_at for r in readings[start + 1:end]]
        yield record
        start = end


def expand_record(record: Mapping[str, Any], header: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """Expand one lossless run, validating array lengths before yielding any sample."""
    count = record.get("count", 1)
    if type(count) is not int or count < 1:
        raise ValueError("raw reading run count must be a positive integer")
    shared = {key: header[key] for key in _SHARED if key in header}
    base = {**shared, **record}
    if count == 1:
        yield base
        return
    observed = record.get("observed_times")
    acquisition = record.get("acquisition_times")
    sequences = record.get("sequences")
    for name, values, required in (
        ("observed_times", observed, True),
        ("acquisition_times", acquisition, record.get("acquisition_at") is not None),
        ("sequences", sequences, sequences is not None),
    ):
        if (required or values is not None) and (not isinstance(values, list) or len(values) != count - 1):
            raise ValueError(f"raw reading {name} must contain count - 1 entries")
    first_sequence = int(record["sequence"])
    step = record.get("sequence_step", 1)
    if type(step) is not int:
        raise ValueError("raw reading sequence stride must be an integer")
    yield base
    for i in range(1, count):
        sample = {**base, "observed_at": observed[i - 1],
                  "sequence": sequences[i - 1] if sequences is not None else first_sequence + i * step}
        if acquisition is not None:
            sample["acquisition_at"] = acquisition[i - 1]
        yield sample
