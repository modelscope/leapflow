# Copyright (c) Alibaba, Inc. and its affiliates.
"""Demand-driven Runtime sampling on the existing daemon client and ViewHub.

Scope selectors are not authority. Every read forwards the opaque session bearer
minted by /board runtime, and only a matching daemon reply can enter a queue.
No task watch, global notification, hardware acquisition or control is involved.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

from leapflow.dashboard.hub import ViewHub

MAX_GROUPS = 16
MAX_BATCH_BYTES = 32 * 1024


@dataclass(frozen=True)
class RuntimeScope:
    """Verified-by-daemon request identity, including presentation selection."""

    session_id: str
    workspace_root: str
    runtime_key: str = field(repr=False)
    run_id: str = ""
    sources: tuple[str, ...] = ()

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> RuntimeScope:
        values = {name: str(params.get(name) or "").strip()
                  for name in ("session_id", "workspace_root", "runtime_key", "run_id")}
        if not all(values[name] for name in ("session_id", "workspace_root", "runtime_key")):
            raise ValueError("Open /board runtime from the task session to authorize this view.")
        if (len(values["session_id"]) > 160 or len(values["run_id"]) > 160
                or len(values["workspace_root"]) > 4096 or len(values["runtime_key"]) > 128):
            raise ValueError("Runtime scope is too large.")
        raw = str(params.get("sources") or "")
        if len(raw) > 2048:
            raise ValueError("Runtime source selection is too large.")
        sources = tuple(sorted(set(item.strip() for item in raw.split(",") if item.strip())))
        if len(sources) > 12 or any(len(item) > 160 for item in sources):
            raise ValueError("Select at most twelve Runtime sources.")
        return cls(**values, sources=sources)


@dataclass
class MediaDeliveryBudget:
    """One bounded byte budget for all Runtime stills/streams on this Board.

    Admission drops observer delivery, never queues old images or touches capture.
    A small bounded burst permits one frame; sustained traffic stays at the rate.
    """

    rate: int = 1024 * 1024
    credit: float = field(init=False)
    updated: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        self.credit = float(self.capacity)

    @property
    def capacity(self) -> int:
        return min(self.rate, 128 * 1024)

    def admit(self, size: int, *, now: float | None = None) -> bool:
        at = time.monotonic() if now is None else now
        self.credit = min(self.capacity, self.credit + max(0.0, at - self.updated) * self.rate)
        self.updated = max(self.updated, at)
        if size < 0 or size > self.credit:
            return False
        self.credit -= size
        return True


@dataclass
class DeliveryPressure:
    """Observer delivery hysteresis; never evaluates physical task admission."""

    interval: float = 0.5
    confirm_samples: int = 4
    recovery_s: float = 30.0
    level: int = 0
    slow: int = 0
    headroom_since: float | None = None

    @property
    def fidelity(self) -> str:
        return ("balanced", "economy", "last")[self.level]

    @property
    def cadence(self) -> float:
        return self.interval * (1, 2, 4)[self.level]

    def observe(self, *, now: float, request_s: float, lag_s: float, failed: bool) -> None:
        """Request/cadence misses reduce observation only, with sustained recovery."""
        pressured = failed or request_s > self.interval or lag_s > self.interval
        self.slow = self.slow + 1 if pressured else 0
        if pressured:
            self.headroom_since = None
            if self.slow >= self.confirm_samples:
                self.level = min(2, self.level + 1)
                self.slow = 0
        elif request_s < self.interval / 2 and lag_s < self.interval / 2:
            if self.headroom_since is None:
                self.headroom_since = now
            if self.level and now - self.headroom_since >= self.recovery_s:
                self.level -= 1
                self.headroom_since = now
        else:
            self.headroom_since = None


@dataclass
class _Group:
    users: int = 0
    task: asyncio.Task[None] | None = None
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    latest: dict[str, Any] = field(default_factory=dict)
    sequence: int = 0
    generation: str = ""
    deliveries: int = 0
    pressure: DeliveryPressure = field(default_factory=DeliveryPressure)


class RuntimeSampler:
    """One outstanding bounded read per identical scope, only while demanded."""

    def __init__(self, client: Any, hub: ViewHub, *, interval: float = 0.5,
                 timeout: float = 2.0, max_groups: int = MAX_GROUPS,
                 pressure_samples: int = 4, recovery_s: float = 30.0) -> None:
        self._client = client
        self._hub = hub
        self._interval = max(0.1, interval)
        self._timeout = timeout
        self._max_groups = max_groups
        self._pressure_samples = max(1, pressure_samples)
        self._recovery_s = max(0.0, recovery_s)
        self._groups: dict[RuntimeScope, _Group] = {}

    async def acquire(self, scope: RuntimeScope) -> dict[str, Any]:
        """Join shared demand and return the current snapshot, not an event backlog.

        The caller must release even on cancellation. Creating demand before queue
        registration ensures that invalid scopes never get a private subscriber.
        """
        group = self._groups.get(scope)
        if group is None:
            if len(self._groups) >= self._max_groups:
                raise ValueError("Runtime observer capacity reached; close an unused tab.")
            group = self._groups[scope] = _Group(pressure=DeliveryPressure(
                interval=self._interval, confirm_samples=self._pressure_samples, recovery_s=self._recovery_s))
            group.task = asyncio.create_task(self._poll(scope, group))
        group.users += 1
        try:
            await group.ready.wait()
            return dict(group.latest)
        except BaseException:
            await self.release(scope)
            raise

    async def release(self, scope: RuntimeScope) -> None:
        group = self._groups.get(scope)
        if group is None:
            return
        group.users -= 1
        if group.users > 0:
            return
        self._groups.pop(scope, None)
        if group.task is not None:
            group.task.cancel()
            await asyncio.gather(group.task, return_exceptions=True)
        group.latest.clear()

    async def close(self) -> None:
        groups, self._groups = self._groups, {}
        for group in groups.values():
            if group.task is not None:
                group.task.cancel()
        await asyncio.gather(*(g.task for g in groups.values() if g.task), return_exceptions=True)

    async def _read(self, scope: RuntimeScope, after: int) -> dict[str, Any]:
        try:
            reply = await asyncio.wait_for(self._client.hardware_runtime_snapshot(
                session_id=scope.session_id, run_id=scope.run_id, sources=list(scope.sources),
                after=after, workspace_root=scope.workspace_root, runtime_key=scope.runtime_key),
                timeout=self._timeout)
        except AttributeError:
            return {"ok": False, "code": "rpc_unavailable", "fidelity": "reduced",
                    "error": "This daemon predates Runtime. Existing hardware device panels remain available."}
        except Exception as exc:  # noqa: BLE001 - observer-only failure containment
            code = getattr(exc, "code", None)
            if code == -32601:
                return {"ok": False, "code": "rpc_unavailable", "fidelity": "reduced",
                        "error": "This daemon predates Runtime. Use the existing hardware lens."}
            return {"ok": False, "code": "runtime_unavailable",
                    "error": "Runtime observation is unavailable; task execution is unaffected."}
        if not isinstance(reply, dict):
            return {"ok": False, "code": "invalid_snapshot"}
        if reply.get("ok") and (reply.get("session_id") != scope.session_id
                or (scope.run_id and reply.get("run_id") != scope.run_id)):
            return {"ok": False, "code": "scope_denied"}
        try:
            size = len(json.dumps(reply, ensure_ascii=True, allow_nan=False).encode())
        except (TypeError, ValueError):
            return {"ok": False, "code": "invalid_snapshot"}
        if size > MAX_BATCH_BYTES - 512:
            # Reserve bytes for the existing event envelope and observer metrics.
            from leapflow.hardware.observability.runtime import fit_runtime_snapshot

            reply = fit_runtime_snapshot(dict(reply), max_bytes=MAX_BATCH_BYTES - 512)
            if len(json.dumps(reply, ensure_ascii=True).encode()) > MAX_BATCH_BYTES - 512:
                return {"ok": False, "code": "snapshot_too_large",
                        "error": "Runtime payload could not fit its observer budget. Select fewer sources or reopen /board runtime; task execution is unaffected."}
        return reply

    async def _poll(self, scope: RuntimeScope, group: _Group) -> None:
        backoff = self._interval
        expected = time.monotonic()
        while True:
            started = time.monotonic()
            lag = max(0.0, started - expected)
            reply = await self._read(scope, group.sequence)
            elapsed = time.monotonic() - started
            group.pressure.observe(now=time.monotonic(), request_s=elapsed, lag_s=lag,
                                   failed=not bool(reply.get("ok")))
            if reply.get("ok"):
                generation = str(reply.get("generation") or "")
                changed = bool(group.generation and generation != group.generation)
                group.generation = generation
                try:
                    # The old provenance cursor cannot select references in a new
                    # run. Obtain its current references on the next bounded read.
                    group.sequence = 0 if changed else max(0, int(reply.get("sequence") or 0))
                except (TypeError, ValueError):
                    group.sequence = 0
                    reply = {"ok": False, "code": "invalid_snapshot"}
                backoff = self._interval
            else:
                backoff = min(8.0, max(self._interval, backoff * 2))
            group.deliveries += 1
            reply = dict(reply)
            reply["delivery_sequence"] = group.deliveries
            reply["delivered_at"] = time.time()
            reply["board_observer"] = {"request_ms": round(elapsed * 1000, 3),
                                       "delivery_lag_ms": round(lag * 1000, 3),
                                       "active_groups": len(self._groups), "pending_requests": 1,
                                       "fidelity": group.pressure.fidelity,
                                       "cadence_s": group.pressure.cadence,
                                       "pressure_basis": "observer request and event-loop delivery only"}
            group.latest = reply
            group.ready.set()
            self._hub.broadcast({"type": "runtime.snapshot", "payload": reply}, scope=scope)
            if reply.get("code") in {"scope_denied", "scope_mismatch", "session_not_found", "rpc_unavailable",
                                     "run_changed", "snapshot_too_large"}:
                return
            delay = max(backoff, group.pressure.cadence)
            expected = time.monotonic() + delay
            await asyncio.sleep(delay)
