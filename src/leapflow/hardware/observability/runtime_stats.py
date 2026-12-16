# Copyright (c) Alibaba, Inc. and its affiliates.
"""Bounded measured Runtime aggregates; no history reads or observer I/O.

Two-second buckets support live windows, while cumulative counters/histograms
cover a whole run without retaining each event. Percentiles are explicitly
histogram estimates, never clock-inferred sensor-to-model latency.
"""
from __future__ import annotations

import math
from collections import Counter, deque
from typing import Any

BUCKET_S = 2.0
MAX_BUCKETS = 300
MAX_PHASES = 24
LATENCY_BOUNDS_MS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000,
                     2000, 5000, 10000, 30000, 60000, math.inf)
_OUTCOMES = ("completed", "failed", "cancelled", "unknown")


def _distribution(bins: list[int]) -> dict[str, Any]:
    total = sum(bins)

    def percentile(fraction: float) -> float | None:
        cumulative = 0
        for upper, count in zip(LATENCY_BOUNDS_MS, bins):
            cumulative += count
            if total and cumulative >= math.ceil(total * fraction):
                return float(upper) if math.isfinite(upper) else None
        return None

    return {"sample_count": total, "p50_ms": percentile(.5), "p95_ms": percentile(.95),
            "histogram": [{"label": f"≤ {upper:g} ms" if math.isfinite(upper) else "> 60000 ms",
                           "count": count} for upper, count in zip(LATENCY_BOUNDS_MS, bins)],
            "basis": "tool execution duration; same-process monotonic clock; percentiles are bin-upper estimates"}


class RuntimeStatistics:
    """Fixed source/phase/cardinality budgets, independent of observer demand."""

    def __init__(self, started_mono: float) -> None:
        self.started_mono = started_mono
        self.counts: Counter[str] = Counter()
        self.latency = [0] * len(LATENCY_BOUNDS_MS)
        self.buckets: deque[dict[str, Any]] = deque(maxlen=MAX_BUCKETS)
        self.phase_counts: dict[str, dict[str, Counter[str]]] = {}
        self.phases: dict[str, float] = {"execution": 0.0}
        self.phase = "execution"
        self.phase_started = started_mono
        self.finished_mono: float | None = None
        self.revision = 0
        self._cached: dict[str, Any] = {}
        self._cached_at = -math.inf
        self._cached_revision = -1

    def _bucket(self, now: float) -> dict[str, Any]:
        at = math.floor(now / BUCKET_S) * BUCKET_S
        while self.buckets and self.buckets[0]["at"] <= at - MAX_BUCKETS * BUCKET_S:
            self.buckets.popleft()
        if not self.buckets or self.buckets[-1]["at"] != at:
            self.buckets.append({"at": at, "counts": Counter(), "sources": {},
                                 "latency": [0] * len(LATENCY_BOUNDS_MS)})
        return self.buckets[-1]

    def transition(self, phase: str, now: float) -> None:
        phase = str(phase or "")[:160]
        if not phase or phase == self.phase or self.finished_mono is not None:
            return
        # Retain named measured phases, aggregate further transitions without
        # inventing plan progress or allocating unbounded task identifiers.
        if phase not in self.phases and len(self.phases) >= MAX_PHASES - 1:
            phase = "other measured phases"
        self.phases[self.phase] += max(0.0, now - self.phase_started)
        self.phases.setdefault(phase, 0.0)
        self.phase, self.phase_started = phase, now
        self.revision += 1

    def evidence(self, source: str, state: str, phase: str, now: float) -> None:
        source = str(source or "")[:160]
        if (self.finished_mono is not None or state not in {"observed", "consumed"} or not source
                or (source not in self.phase_counts and len(self.phase_counts) >= 64)):
            return
        self.transition(phase, now)
        bucket = self._bucket(now)
        bucket["sources"].setdefault(source, Counter())[state] += 1
        bucket["counts"][state] += 1
        self.counts[state] += 1
        self.phase_counts.setdefault(source, {}).setdefault(self.phase, Counter())[state] += 1
        self.revision += 1

    def execution(self, duration_ms: float, status: str, now: float) -> None:
        if not math.isfinite(duration_ms) or duration_ms < 0 or self.finished_mono is not None:
            return
        index = next(i for i, upper in enumerate(LATENCY_BOUNDS_MS) if duration_ms <= upper)
        self.latency[index] += 1
        bucket = self._bucket(now)
        bucket["latency"][index] += 1
        key = "tool_" + (status if status in _OUTCOMES else "unknown")
        bucket["counts"][key] += 1
        self.counts[key] += 1
        self.revision += 1

    def finish(self, status: str, now: float) -> None:
        if self.finished_mono is not None:
            return
        status = status if status in _OUTCOMES else "unknown"
        self.counts[status] += 1
        self._bucket(now)["counts"][status] += 1
        self.phases[self.phase] += max(0.0, now - self.phase_started)
        self.finished_mono = now
        self.revision += 1

    def consumption_rate(self, source: str, now: float, window_s: float = 30.0) -> float:
        count = sum(b["sources"].get(source, {}).get("consumed", 0)
                    for b in self.buckets if b["at"] >= now - window_s)
        duration = min(window_s, max(0.0, now - self.started_mono))
        return count / duration if duration > 0 else 0.0

    def snapshot(self, now: float) -> dict[str, Any]:
        if now - self._cached_at < 10 and self._cached_revision == self.revision:
            return self._cached
        # Windows include partial two-second buckets, explicitly declared below.
        windows = {}
        for seconds in (30, 300):
            counts: Counter[str] = Counter()
            bins = [0] * len(LATENCY_BOUNDS_MS)
            for bucket in self.buckets:
                if bucket["at"] >= now - seconds:
                    counts.update(bucket["counts"])
                    bins = [a + b for a, b in zip(bins, bucket["latency"])]
            windows[str(seconds)] = {"counts": dict(counts), "sample_count": sum(counts[k] for k in _OUTCOMES),
                                     "latency": _distribution(bins), "bucket_s": BUCKET_S}
        phases = [{"phase": name, "duration_s": duration +
                   (max(0.0, now - self.phase_started) if name == self.phase and self.finished_mono is None else 0)}
                  for name, duration in self.phases.items()]
        self._cached = {"revision": self.revision, "counts": dict(self.counts),
                        "sample_count": sum(self.counts[k] for k in _OUTCOMES),
                        "latency": _distribution(self.latency), "windows": windows, "phases": phases,
                        "source_phases": [{"source": source, "phase": phase, **dict(counts)}
                                          for source, rows in self.phase_counts.items() for phase, counts in rows.items()],
                        "basis": "current-run task outcomes; source evidence; no inferred success rate",
                        "bucket_s": BUCKET_S}
        self._cached_at, self._cached_revision = now, self.revision
        return self._cached
