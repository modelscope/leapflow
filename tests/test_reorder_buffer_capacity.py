# Copyright (c) Alibaba, Inc. and its affiliates.
"""Bounded event ordering: capacity flush, remaining tail and timer delivery."""

from __future__ import annotations

import asyncio

import pytest

from leapflow.platform.reorder_buffer import EventReorderBuffer


@pytest.mark.asyncio
async def test_capacity_flush_sorts_events_and_drain_delivers_the_tail() -> None:
    emitted: list[tuple[str, dict]] = []

    async def capture(event_type: str, payload: dict) -> None:
        emitted.append((event_type, payload))

    buffer = EventReorderBuffer(settle_s=10.0, emit=capture, max_buffer_size=3)
    try:
        for sequence in (2, 0):
            await buffer.submit("test.event", {"_mono_ts": float(sequence), "seq": sequence})
        assert buffer.pending_count == 2 and emitted == []
        await buffer.submit("test.event", {"_mono_ts": 1.0, "seq": 1})
        assert buffer.pending_count == 0
        assert [payload["seq"] for _, payload in emitted] == [0, 1, 2]
        await buffer.submit("test.event", {"_mono_ts": 3.0, "seq": 3})
        assert buffer.pending_count == 1 and len(emitted) == 3
    finally:
        await buffer.drain()
    assert buffer.pending_count == 0
    assert [payload["seq"] for _, payload in emitted] == [0, 1, 2, 3]
    assert all(event_type == "test.event" for event_type, _ in emitted)


@pytest.mark.asyncio
async def test_below_capacity_delivers_after_the_settle_window() -> None:
    emitted: list[int] = []
    delivered = asyncio.Event()

    async def capture(event_type: str, payload: dict) -> None:
        emitted.append(payload["seq"])
        if len(emitted) == 5:
            delivered.set()

    buffer = EventReorderBuffer(settle_s=0.01, emit=capture, max_buffer_size=100)
    try:
        for sequence in range(5):
            await buffer.submit("test.event", {"_mono_ts": float(sequence), "seq": sequence})
        assert buffer.pending_count == 5 and emitted == []
        await asyncio.wait_for(delivered.wait(), timeout=1.0)
        assert buffer.pending_count == 0 and emitted == list(range(5))
    finally:
        await buffer.drain()
