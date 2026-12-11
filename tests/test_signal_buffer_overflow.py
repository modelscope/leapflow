# Copyright (c) Alibaba, Inc. and its affiliates.
"""Signal buffer lifecycle preserves FIFO data and cumulative loss accounting."""

from __future__ import annotations

from leapflow.perception.signals import SignalBuffer
from leapflow.perception.types import InteractionSignal


def _make_signal(label: str = "click") -> InteractionSignal:
    return InteractionSignal(timestamp=0.0, signal_type=label)


def test_overflow_drain_refill_and_clear_preserve_loss_accounting() -> None:
    buf = SignalBuffer(capacity=2)
    for label in ("a", "b"):
        buf.record(_make_signal(label))
    assert buf.count == 2 and buf.dropped_count == 0
    buf.record(_make_signal("c"))
    assert buf.count == 2 and buf.dropped_count == 1
    drained = buf.drain()
    assert [signal.signal_type for signal in drained] == ["a", "b"]
    assert buf.count == 0 and buf.dropped_count == 1
    for label in ("d", "e", "f"):
        buf.record(_make_signal(label))
    assert buf.count == 2 and buf.dropped_count == 2
    buf.clear()
    assert buf.count == 0 and buf.dropped_count == 0
    buf.record(_make_signal("fresh"))
    assert [signal.signal_type for signal in buf.drain()] == ["fresh"]
    assert buf.dropped_count == 0
