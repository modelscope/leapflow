# Copyright (c) Alibaba, Inc. and its affiliates.
"""The physical-bench board: contract, derivation, wiring, and what it renders.

Grouped by the claim each assertion defends rather than by module, because the
failures worth catching here are connection failures. The board this replaces did
not exist; the board next to it, ``capability``, existed in full -- template,
producer, registered watch -- and rendered every value blank for want of one
dispatch branch. So the tests that matter most are the ones that follow data all
the way to a rendered node.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import pytest

from leapflow.dashboard.intent import DashboardIntent
from leapflow.dashboard.service import DashboardViewBuilder
from leapflow.dashboard.templates import TemplateLibrary
from leapflow.hardware.observability import (
    MAX_POINTS,
    MAX_SERIES,
    SERIES_SCHEMA_VERSION,
    WALL_CLOCK,
    ChannelSeries,
    HardwareObservationProducer,
    SeriesPoint,
    build_digest,
)
from leapflow.hardware.observability.series import clamp_series, decimate

_WALL = 1_787_000_000.0


# ════════════════════════════════════════════════════════════════
# Fakes shaped like the real registry surface
# ════════════════════════════════════════════════════════════════


def _envelope(**kwargs: Any) -> Any:
    defaults = {
        "declared": True,
        "min_value": 0.0,
        "max_value": 100.0,
        "quantization": 0.5,
        "notes": "",
    }
    return SimpleNamespace(**{**defaults, **kwargs})


def _channel(channel_id: str = "level", **kwargs: Any) -> Any:
    defaults = {
        "channel_id": channel_id,
        "quantity": "generic.level",
        "unit": "C",
        "sample_rate_hz": 10.0,
        "is_readable": True,
        "is_writable": True,
        "envelope": _envelope(),
    }
    return SimpleNamespace(**{**defaults, **kwargs})


def _context(channels: tuple[Any, ...] | None = None, **kwargs: Any) -> Any:
    chans = channels if channels is not None else (_channel(),)
    defaults = {
        "device_id": "bench",
        "display_name": "Bench node",
        "location": "lab-2",
        "halt_supported": True,
        "channels": chans,
        "writable_channels": tuple(c for c in chans if c.is_writable),
        "transport": SimpleNamespace(kind="mock"),
        "provenance": SimpleNamespace(verified_by="tester"),
    }
    return SimpleNamespace(**{**defaults, **kwargs})


def _event(kind: str = "threshold_exceeded", **kwargs: Any) -> Any:
    defaults = {
        "kind": kind,
        "device_id": "bench",
        "channel_id": "level",
        "detail": "left the declared range (0..100)",
        "value": 140.5,
        "unit": "C",
        "observed_at": _WALL,
    }
    return SimpleNamespace(**{**defaults, **kwargs})


class _Registry:
    """Answers the read-only questions the digest asks, and nothing else."""

    def __init__(
        self,
        *,
        contexts: tuple[Any, ...] | None = None,
        windows: list[dict[str, Any]] | None = None,
        events: tuple[Any, ...] = (),
        health: dict[str, Any] | None = None,
        store: Any | None = None,
        recorder: Any | None = None,
    ) -> None:
        self._contexts = contexts if contexts is not None else (_context(),)
        self._windows = windows if windows is not None else _windows()
        self._events = events
        self._health = health
        self.reading_store = store
        self.outcome_recorder = recorder
        self.read_calls = 0

    def contexts(self) -> tuple[Any, ...]:
        return self._contexts

    def opened_devices(self) -> tuple[str, ...]:
        return ("bench",)

    def channel_history(self, device_id: str, channel_id: str, *, limit: int = 200) -> list[dict[str, Any]]:
        return list(self._windows)

    def recent_events(self, device_id: str = "", limit: int = 10) -> tuple[Any, ...]:
        return self._events

    def stream_sources(self) -> tuple[Any, ...]:
        if self._health is None:
            return ()
        return (SimpleNamespace(health=dict(self._health), ring=None),)

    async def transport(self, device_id: str) -> Any:
        raise AssertionError("the digest must never open a transport")


def _windows(count: int = 20, breach_at: int | None = 7) -> list[dict[str, Any]]:
    rows = []
    for index in range(count):
        high = 105.0 if index == breach_at else 42.0 + index
        rows.append({
            "ended_at": _WALL - 60 * (count - index),
            "mean_value": 40.0 + index,
            "min_value": 38.0 + index,
            "max_value": high,
            "samples": 600,
            "dropped": 0,
            "quality_worst": "ok",
        })
    return rows


def _producer_ctx(now: float = _WALL) -> Any:
    return SimpleNamespace(
        spec=SimpleNamespace(watch_id="w1", params={}),
        now=now,
        run_count=1,
        last_run_at=0.0,
        services=None,
        force=False,
    )


# ════════════════════════════════════════════════════════════════
# The payload contract is versioned, bounded, and states its clock
# ════════════════════════════════════════════════════════════════


def test_payload_declares_its_version_and_clock() -> None:
    """A renderer must be able to refuse a shape it does not understand.

    The clock is stated rather than assumed because ``leapflow.hardware`` carries two
    of them and only one can go on a time axis. A chart drawn from the other looks
    entirely normal while being wrong by decades, so the axis has to be able to
    check.
    """
    payload = build_digest(_Registry()).to_payload()
    assert payload["schema_version"] == SERIES_SCHEMA_VERSION
    assert payload["clock"] == WALL_CLOCK
    # Every x is a wall-clock epoch, not a value off the monotonic clock the
    # subsystem also carries. A wall-clock instant is decades larger than any
    # monotonic reading (seconds since boot), so it must sit above the live
    # monotonic clock -- a relative floor that never expires, unlike a hardcoded
    # epoch. A monotonic sample plotted on this axis would fail here while looking
    # entirely normal: the "wrong by decades" mistake the axis has to catch.
    monotonic_now = time.monotonic()
    assert all(point["x"] > monotonic_now for point in payload["series"][0]["points"])


def test_counts_are_precomputed_because_there_is_no_length_path() -> None:
    """The template resolver walks mapping keys and indices only.

    A template asking for ``.length`` gets ``None`` and renders an empty value, with
    nothing to indicate the path was never supported.
    """
    payload = build_digest(_Registry(events=(_event(),))).to_payload()
    assert payload["counts"]["devices"] == 1
    assert payload["counts"]["series"] == 1
    assert payload["counts"]["events"] == 1


def test_series_are_capped_worst_quality_first() -> None:
    """When the cap bites, a healthy channel is the one that goes.

    Dropping by name or arrival order would sometimes discard exactly the channel
    somebody opened the board to look at.
    """
    healthy = [
        ChannelSeries(id=f"dev.ok{i}", label=f"ok{i}", quality_worst="ok")
        for i in range(MAX_SERIES + 3)
    ]
    degraded = ChannelSeries(id="dev.bad", label="bad", quality_worst="saturated")
    kept = clamp_series([*healthy, degraded])
    assert len(kept) == MAX_SERIES
    assert "dev.bad" in {series.id for series in kept}


def test_long_series_are_decimated_not_truncated() -> None:
    """Both ends must survive thinning.

    Cutting the tail hides the present and cutting the head hides the baseline;
    either turns the chart into a claim about a window the axis does not describe.
    """
    points = tuple(SeriesPoint(x=float(i), y=float(i)) for i in range(MAX_POINTS * 3))
    thinned = decimate(points)
    assert len(thinned) == MAX_POINTS
    assert thinned[0] is points[0]
    assert thinned[-1] is points[-1]


def test_an_oversized_payload_is_reduced_to_fit() -> None:
    """The payload is persisted, pushed and ring-buffered, so it cannot be unbounded."""
    from leapflow.hardware.observability.series import MAX_PAYLOAD_BYTES, HardwareDigest

    fat = tuple(
        ChannelSeries(
            id=f"dev.c{index}",
            label=f"channel {index}",
            points=tuple(SeriesPoint(x=_WALL + i, y=float(i)) for i in range(MAX_POINTS)),
        )
        for index in range(MAX_SERIES)
    )
    payload = HardwareDigest(generated_at=_WALL, series=fat, devices=({"device_id": "d"},)).to_payload()
    import json

    assert len(json.dumps(payload).encode("utf-8")) <= MAX_PAYLOAD_BYTES


def test_a_full_bench_with_long_history_stays_within_the_payload_ceiling() -> None:
    """The regression that killed the whole Board: an unbounded payload field.

    A bench with far more readable channels than are charted, each with a full
    history, produced a per-window ``conformance`` grid that ``_fit`` never touched
    -- it decimated only the series -- so one finding grew past 4 MiB, overran the
    JSON-RPC frame, and every Board view failed to assemble. The digest for that same
    bench must now stay inside the per-finding ceiling on its own.
    """
    import json

    from leapflow.hardware.observability.series import MAX_PAYLOAD_BYTES

    channels = tuple(_channel(channel_id=f"c{index}") for index in range(24))
    context = _context(channels=channels)
    registry = _Registry(contexts=(context,), windows=_windows(count=2000, breach_at=None))
    payload = build_digest(registry, now=_WALL).to_payload()
    assert len(json.dumps(payload).encode("utf-8")) <= MAX_PAYLOAD_BYTES


def test_the_wire_payload_carries_the_conformance_distribution_not_the_grid() -> None:
    """Only the rendered distribution ships; the per-window grid has no consumer.

    ``conformance_mix`` is what the board's BarChart binds. The raw per-window
    ``conformance`` list was one row per charted window, had no renderer and no other
    reader, and was the field that grew unbounded -- so it must not be on the wire,
    while its distribution and a window count must remain.
    """
    payload = build_digest(_Registry(), now=_WALL).to_payload()
    assert "conformance" not in payload
    assert "conformance_mix" in payload
    assert "conformance_windows" in payload["counts"]


def test_conformance_describes_only_the_channels_actually_charted() -> None:
    """Conformance is classified after the series are clamped, not before.

    Deriving it from the pre-clamp list made it describe channels the board never
    draws and made it the one section no ceiling applied to. Every conformance row
    must name a channel that survived into the charted series.
    """
    channels = tuple(_channel(channel_id=f"c{index}") for index in range(MAX_SERIES + 6))
    digest = build_digest(_Registry(contexts=(_context(channels=channels),)), now=_WALL)
    charted_ids = {series.id for series in digest.series}
    assert len(charted_ids) == MAX_SERIES
    assert {row["channel_id"] for row in digest.conformance} <= charted_ids


# ════════════════════════════════════════════════════════════════
# Derivation: every value comes from the declaration or the store
# ════════════════════════════════════════════════════════════════


def test_conformance_is_judged_on_the_window_extremes_not_the_mean() -> None:
    """An excursion that averages back inside the band still left it.

    The mean is precisely what hides it, which is why the storage tier keeps
    ``min``/``max`` at all. One injected window peaks at 105 against a declared
    maximum of 100 while its mean stays well inside.
    """
    digest = build_digest(_Registry())
    states = [row["state"] for row in digest.conformance]
    assert states.count("outside") == 1
    assert states.count("inside") == len(states) - 1


def test_near_the_boundary_is_distinguished_from_inside_it() -> None:
    """Approaching a limit and sitting inside one are different facts.

    A two-state view cannot express the difference, which is the reason somebody
    watches a trace rather than a boolean.
    """
    edge = _windows(count=3, breach_at=None)
    edge[1]["max_value"] = 99.0  # within 5% of the declared maximum of 100
    digest = build_digest(_Registry(windows=edge))
    assert "near" in {row["state"] for row in digest.conformance}


def test_conformance_is_unknown_without_a_declared_envelope() -> None:
    """An undeclared channel has no band, so no window can be judged against one."""
    undeclared = _context(channels=(_channel(envelope=_envelope(declared=False)),))
    digest = build_digest(_Registry(contexts=(undeclared,)))
    assert {row["state"] for row in digest.conformance} == {"unknown"}


def test_the_digest_never_touches_a_transport() -> None:
    """A board refresh must not become a reason the device bus is busy.

    The fake registry raises from ``transport``; reaching it at all is the failure.
    """
    digest = build_digest(_Registry(events=(_event(),)))
    assert digest.devices[0]["device_id"] == "bench"


def test_storage_health_reports_failures_not_only_successes() -> None:
    """``windows_written`` alone is a numerator with no denominator.

    A database that cannot be opened looks exactly like an idle bench, which is why
    the failure count is the only way the fault is ever noticed.
    """
    store = SimpleNamespace(
        raw_writes=120, windows_written=4, write_failures=3, rows_pruned=0, pending_channels=1
    )
    digest = build_digest(_Registry(store=store))
    assert digest.storage == {
        "persisting": True,
        "raw_writes": 120,
        "windows_written": 4,
        "write_failures": 3,
        "rows_pruned": 0,
        "pending_channels": 1,
    }


def test_learned_command_outcomes_reach_the_digest() -> None:
    """Until this panel, recalled experience only ever reached the model."""
    recorder = SimpleNamespace(
        recall=lambda **_: ({"command": "set level to 42 C", "outcome": "reached 41.6 C", "delta": 0.004},)
    )
    digest = build_digest(_Registry(recorder=recorder))
    assert digest.outcomes[0]["command"] == "set level to 42 C"
    assert digest.outcomes[0]["delta"] == pytest.approx(0.004)


def test_a_registry_that_cannot_answer_yields_a_partial_digest() -> None:
    """A missing section beats a missing board, and a raising watch stops the cycle."""

    class _Broken(_Registry):
        def recent_events(self, device_id: str = "", limit: int = 10) -> tuple[Any, ...]:
            raise RuntimeError("event ring unavailable")

    digest = build_digest(_Broken())
    assert digest.events == ()
    assert digest.series, "one broken section must not lose the rest"


# ════════════════════════════════════════════════════════════════
# The producer: severity drives whether anyone is told
# ════════════════════════════════════════════════════════════════


def _observe(registry: Any) -> Any:
    producer = HardwareObservationProducer(lambda: registry)
    findings = asyncio.run(producer.observe(_producer_ctx()))
    return findings


def test_an_envelope_event_is_an_alert() -> None:
    """Severity decides push versus persist, so a breach has to reach someone."""
    findings = _observe(_Registry(events=(_event("threshold_exceeded"),)))
    assert len(findings) == 1
    assert findings[0].severity.value == "alert"
    assert findings[0].payload["clock"] == WALL_CLOCK


def test_a_recovery_alone_does_not_raise_an_alert() -> None:
    """``settled`` is good news; colouring it like a breach teaches people to ignore
    the colour."""
    findings = _observe(_Registry(events=(_event("settled"),)))
    assert findings[0].severity.value == "info"


def test_unpersisted_windows_are_notable_on_their_own() -> None:
    """Dropped windows leave no trace in the data, so the count must speak up."""
    store = SimpleNamespace(raw_writes=1, windows_written=0, write_failures=2, pending_channels=0)
    findings = _observe(_Registry(store=store))
    assert findings[0].severity.value == "notable"
    assert "not being persisted" in findings[0].title


def test_a_cadence_shortfall_is_notable() -> None:
    """The stored series looks correct when a channel runs at two thirds of its rate."""
    health = {"channel_id": "level", "declared_hz": 10.0, "observed_hz": 6.4, "rate_ratio": 0.64}
    findings = _observe(_Registry(health=health))
    assert findings[0].severity.value == "notable"
    assert "behind declared rate" in findings[0].title


def test_jitter_within_a_fifth_is_not_reported_as_drift() -> None:
    """Scheduling jitter is not a defect; reporting it would bury the real thing."""
    health = {"channel_id": "level", "declared_hz": 10.0, "observed_hz": 9.5, "rate_ratio": 0.95}
    findings = _observe(_Registry(health=health))
    assert findings[0].severity.value == "info"


def test_no_devices_produces_no_finding() -> None:
    """Hardware is off by default, and a store full of "nothing happened" is noise."""
    assert _observe(_Registry(contexts=())) == []
    assert HardwareObservationProducer(lambda: None) and asyncio.run(
        HardwareObservationProducer(lambda: None).observe(_producer_ctx())
    ) == []


def test_a_raising_provider_does_not_fail_the_watch() -> None:
    """One panel is not worth stopping the monitor cycle for."""

    def _boom() -> Any:
        raise RuntimeError("registry gone")

    assert asyncio.run(HardwareObservationProducer(_boom).observe(_producer_ctx())) == []


def test_dedup_key_tracks_bench_state_not_the_trace() -> None:
    """A trace changes every cycle; deduping on it would notify on every cycle.

    Keyed on what a watcher reacts to -- degraded channels, live event kinds, whether
    persistence is failing -- so an unchanged bench stays quiet.
    """
    first = _observe(_Registry(events=(_event(),)))[0]
    shifted = _windows(count=20, breach_at=7)
    for row in shifted:
        row["mean_value"] += 5.0
    second = _observe(_Registry(windows=shifted, events=(_event(),)))[0]
    assert first.dedup_key == second.dedup_key

    changed = _observe(_Registry(events=(_event("stale"),)))[0]
    assert changed.dedup_key != first.dedup_key


# ════════════════════════════════════════════════════════════════
# Wiring: the board is reachable and actually renders the payload
# ════════════════════════════════════════════════════════════════


def test_the_hardware_template_is_discoverable() -> None:
    names = TemplateLibrary().names()
    assert "hardware" in names


def test_hardware_renders_the_finding_payload_not_the_session() -> None:
    """The assertion the ``capability`` board never had.

    Its template was valid, its producer registered, its watch armed -- and every
    value rendered blank, because the builder routed it to the session path where no
    ``capability_plan`` key exists. Following one real value to a rendered node is
    the only check that catches that.
    """
    finding = _observe(_Registry(events=(_event(),), store=SimpleNamespace(
        raw_writes=120, windows_written=4, write_failures=0, pending_channels=0)))[0]

    class _Provider:
        async def watches(self) -> list[dict[str, Any]]:
            return [{"domain": "hardware", "state": "watching", "name": "hardware-bench"}]

        async def findings(self, *, watch_id: str = "", limit: int = 50) -> list[dict[str, Any]]:
            return [{"domain": "hardware", "severity": "alert", "payload": finding.payload}]

        async def signal_metrics(self) -> dict[str, Any]:
            return {"metrics": {}, "signal_stream": []}

        async def hardware_inventory(self) -> dict[str, Any]:
            # The fleet list is read live rather than taken from the cycle payload, so
            # the device count on the board comes from here and not from the digest.
            return {
                "ok": True,
                "groups": [{"device_class": "bench", "devices": [{"device_id": "dev"}]}],
                "devices": [{"device_id": "dev"}],
                "counts": {"devices": 1, "channels": 3, "previewable": 0},
                "notes": [],
            }

        async def hardware_device(self, device_id: str) -> dict[str, Any]:
            return {"ok": False, "code": "unknown_device"}

    spec = asyncio.run(DashboardViewBuilder().build(DashboardIntent(template="hardware"), _Provider()))
    stats = _nodes_of_type(spec, "Stat")
    values = {node["props"].get("label"): node["props"].get("value") for node in stats}
    assert values["Devices"] == 1
    assert values["Raw samples written"] == 120
    assert values["Watch state"] == "watching"


def _implemented_renderers() -> set[str]:
    """Return the component types the shipped frontend can actually draw.

    Read out of ``app.js`` rather than the catalog because the two are different
    things: a catalog entry with no renderer degrades to a card printing its own type
    name, which is how ``Heatmap`` sat in ``COMPONENT_CATALOG`` for months while every
    template asking for one got a fallback.
    """
    from pathlib import Path
    import re

    app_js = Path(__file__).parents[1] / "src" / "leapflow" / "dashboard" / "static" / "app.js"
    source = app_js.read_text(encoding="utf-8")
    block = source.split("const RENDERERS = {", 1)[1]
    return set(re.findall(r"^\s{4}([A-Za-z]+):", block, flags=re.MULTILINE))


def test_every_rendered_component_has_a_frontend_renderer() -> None:
    """Catalog membership is not implementation.

    ``Heatmap`` is in ``COMPONENT_CATALOG`` and had no renderer in ``app.js``, so a
    template asking for one got a fallback card printing its own type name. This
    asserts against the renderer table in the shipped JS, not the catalog.
    """
    implemented = _implemented_renderers()
    spec = TemplateLibrary().render("hardware", {"hardware": _rich_payload(), "observation": {}})
    used = {node["type"] for node in _walk(spec.get("root", []))}
    missing = sorted(used - implemented)
    assert not missing, f"hardware.yaml uses components with no frontend renderer: {missing}"


def test_no_shipped_template_references_an_unrenderable_component() -> None:
    """The general form of the check above, across every template in the package.

    Per-template coverage was the gap: ``hardware.yaml`` was checked and the rest were
    not, so a new lens could reference a catalog type with no renderer and ship looking
    valid. Rendered with empty data on purpose -- ``when:`` gates would otherwise hide
    most nodes, and an unrenderable component is a defect whether or not data happens to
    reach it today.
    """
    library = TemplateLibrary()
    implemented = _implemented_renderers()
    problems: list[str] = []
    for name in library.names():
        raw = library.load(name)
        assert raw is not None, f"{name}: template did not load"
        # Rendered without ``when`` gating so every declared node is inspected, not just
        # the ones a particular data shape happens to reveal.
        for node in _walk(_ungated(raw).get("layout") or []):
            ntype = str(node.get("type") or "")
            if ntype and ntype not in implemented:
                problems.append(f"{name}: {ntype}")
    assert not problems, (
        "templates reference components with no renderer in app.js: " + ", ".join(sorted(set(problems)))
    )


def _ungated(node: Any) -> Any:
    """Return *node* with every ``when``/``repeat`` directive stripped.

    So the walk sees the template's full component vocabulary rather than the subset a
    given payload unlocks.
    """
    if isinstance(node, dict):
        return {
            key: _ungated(value)
            for key, value in node.items()
            if key not in ("when", "repeat", "as")
        }
    if isinstance(node, list):
        return [_ungated(item) for item in node]
    return node


def test_the_board_never_carries_an_action_that_touches_a_device() -> None:
    """Refined from "no actions at all", which is no longer the invariant.

    The board now navigates: a fleet row opens that device's page. What must stay true
    is the reason the original rule existed -- a browser session is a weaker identity
    than the TUI process that holds the approval route, so nothing the board can click
    may reach a device without the approval chain. Navigation cannot; a write cannot be
    expressed here at all.

    Asserted over both action forms, because a per-row action lives inside ``props`` and
    the node-level check alone would not see it.
    """
    spec = TemplateLibrary().render("hardware", {"hardware": _rich_payload(), "observation": {}})
    offending: list[str] = []
    for node in _walk(spec.get("root", [])):
        for action in (node.get("action"), (node.get("props") or {}).get("row_action")):
            if isinstance(action, dict) and str(action.get("kind")) != "nav":
                offending.append(f"{node.get('type')}:{action.get('kind')}")
    assert not offending, (
        "the fleet board may only navigate; found non-nav actions on " + ", ".join(offending)
    )


def test_capability_now_receives_its_own_payload() -> None:
    """The pre-existing break the payload-domain table also fixes."""

    class _Provider:
        async def watches(self) -> list[dict[str, Any]]:
            return [{"domain": "capability_adaptation", "state": "armed"}]

        async def findings(self, *, watch_id: str = "", limit: int = 50) -> list[dict[str, Any]]:
            return [{"domain": "capability_adaptation", "payload": {"phase": "executable"}}]

        async def signal_metrics(self) -> dict[str, Any]:
            return {"metrics": {}, "signal_stream": []}

    spec = asyncio.run(DashboardViewBuilder().build(DashboardIntent(template="capability"), _Provider()))
    values = {
        node["props"].get("label"): node["props"].get("value")
        for node in _nodes_of_type(spec, "Stat")
    }
    assert values.get("Loop phase") == "executable"


@pytest.mark.asyncio
async def test_the_hardware_producer_is_registered_only_when_hardware_is_enabled(
    tmp_path: Any,
) -> None:
    """Registration is conditional, and asserted on the registry the daemon built.

    Both directions matter: enabled must register, and disabled must not, or a
    profile with no devices runs a producer every cycle to conclude there is nothing
    to report.
    """
    from leapflow.daemon.monitor_coordinator import MonitorCoordinator
    from leapflow.storage.connection import LocalConnectionHolder

    async def _domains(*, hardware_enabled: bool) -> list[str]:
        holder = LocalConnectionHolder(tmp_path / f"hw-{hardware_enabled}.duckdb")
        ctx = SimpleNamespace(_db_holder=holder, event_bus=None, _hardware_registry=_Registry())
        bus = SimpleNamespace(emit_event=lambda *_a, **_k: None, emit=lambda *_a, **_k: None)
        settings = SimpleNamespace(
            scheduler_enabled=True,
            scheduler_tick_seconds=3600,
            scheduler_grace_seconds=120.0,
            workspace_root=str(tmp_path),
            hardware_enabled=hardware_enabled,
        )
        coordinator = MonitorCoordinator()
        await coordinator.start(ctx, bus, settings)
        try:
            manager = getattr(ctx, "monitors", None)
            assert manager is not None
            return manager.producers.domains()
        finally:
            await coordinator.stop()

    assert "hardware" in await _domains(hardware_enabled=True)
    assert "hardware" not in await _domains(hardware_enabled=False)


@pytest.mark.asyncio
async def test_a_hardware_watch_exists_to_invoke_the_producer(tmp_path: Any) -> None:
    """Registration without a watch naming the domain means the producer never runs."""
    from leapflow.daemon.monitor_coordinator import MonitorCoordinator
    from leapflow.monitor import MonitorManager
    from leapflow.storage.connection import LocalConnectionHolder

    holder = LocalConnectionHolder(tmp_path / "watches.duckdb")
    manager = MonitorManager(holder=holder, emit=lambda *_a, **_k: None, tick_seconds=3600)
    coordinator = MonitorCoordinator()
    coordinator._monitors = manager
    try:
        await coordinator._arm_default_watches()
        armed = {view.name: view for view in manager.list_watches()}
        assert "hardware-bench" in armed
        assert armed["hardware-bench"].domain == "hardware"
    finally:
        await manager.stop()


# ════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════


def _walk(nodes: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for node in nodes or []:
        if not isinstance(node, dict):
            continue
        out.append(node)
        out.extend(_walk(node.get("children")))
    return out


def _nodes_of_type(spec: dict[str, Any], type_name: str) -> list[dict[str, Any]]:
    return [node for node in _walk(spec.get("root", [])) if node.get("type") == type_name]


def _rich_payload() -> dict[str, Any]:
    """A payload with every section populated, so no ``when`` gate hides a node."""
    store = SimpleNamespace(raw_writes=1, windows_written=1, write_failures=0, pending_channels=0)
    recorder = SimpleNamespace(recall=lambda **_: ({"command": "c", "outcome": "o", "delta": 0.1},))
    registry = _Registry(
        events=(_event(),),
        store=store,
        recorder=recorder,
        health={"channel_id": "level", "declared_hz": 10.0, "observed_hz": 9.9, "rate_ratio": 0.99},
    )
    return build_digest(registry, now=time.time()).to_payload()


# ════════════════════════════════════════════════════════════════
# CBAG: producer and digest share the same ALERT_KINDS set
# ════════════════════════════════════════════════════════════════


def test_producer_and_digest_share_alert_kinds() -> None:
    """Producer's push-severity set must be the same object as digest's row-severity set.

    CBAG: the two drifted the first time a kind was added: the board coloured
    the row as an alert while the producer still declined to push it. Keeping
    them as one shared constant prevents silent divergence.

    If this assertion fails, a new event kind was added to one copy but not
    the other, causing the push/colour to disagree.
    """
    from leapflow.hardware.observability.digest import ALERT_KINDS as digest_set
    from leapflow.hardware.observability.producer import _ALERT_EVENTS as producer_set

    assert producer_set is digest_set, (
        "ALERT_KINDS drift: the producer's push set and the digest's row-severity "
        "set must be the *same* object, not copies that can diverge. "
        f"producer={sorted(producer_set)}, digest={sorted(digest_set)}"
    )


def test_alert_kinds_contains_the_known_alert_event_types() -> None:
    """ALERT_KINDS must contain at least the four canonical alert kinds.

    CBAG: removing a kind from the set would silently suppress push
    notifications for that event type. This locks the known-good baseline.
    """
    from leapflow.hardware.observability.digest import ALERT_KINDS

    expected = {"threshold_exceeded", "rate_exceeded", "stale", "unreachable"}
    missing = expected - ALERT_KINDS
    assert not missing, (
        f"ALERT_KINDS is missing {sorted(missing)}; removing them would suppress "
        "push notifications for those event types"
    )


def test_producer_severity_matches_digest_event_severity() -> None:
    """For every alert kind, both the row colour and the push severity agree.

    CBAG: the producer decides push-vs-persist from event kinds. The digest
    assigns per-event severity for the board timeline. If they use different
    sets, the board colours a row as "alert" but the producer does not push it
    (or vice versa).
    """
    from leapflow.hardware.observability.digest import ALERT_KINDS, _event_severity

    for kind in ALERT_KINDS:
        assert _event_severity(kind) == "alert", (
            f"digest colours {kind!r} as {_event_severity(kind)!r}, not 'alert'; "
            "but the producer treats it as push-worthy — the two disagree"
        )


def test_report_only_observation_warning_is_notable_and_clear_is_info() -> None:
    from leapflow.hardware.observability.digest import _event_severity

    assert _event_severity("observation_warning") == "notable"
    assert _event_severity("observation_cleared") == "info"


def test_digest_payload_clock_is_wall() -> None:
    """Every digest payload must declare ``clock=='wall'``.

    CBAG G16: a payload with the wrong clock would cause the chart to draw
    monotonic instants on a wall-clock axis, producing a correct-looking
    chart that is wrong by decades.
    """
    payload = build_digest(_Registry()).to_payload()
    assert payload["clock"] == WALL_CLOCK, (
        f"payload clock={payload['clock']!r}, expected 'wall'; G16 regression"
    )
    assert payload["schema_version"] == SERIES_SCHEMA_VERSION


def test_the_device_table_offers_buttons_rather_than_an_instruction() -> None:
    """"Select a row to open the device" is a sentence asking the reader to do the UI's job.

    Nothing about a table row says it is clickable, and a row that can do two things --
    open the device, preview it -- cannot say which one a click means. So the actions are
    buttons, and the Preview button appears only where there is something to preview,
    decided per row from the row's own data rather than from device knowledge in the
    template.
    """
    import pathlib

    import yaml

    import leapflow.dashboard.templates as templates_module

    source = pathlib.Path(templates_module.__file__).parent / "templates" / "hardware.yaml"
    spec = yaml.safe_load(source.read_text(encoding="utf-8"))

    def walk(node):
        if isinstance(node, dict):
            yield node
            for value in node.values():
                yield from walk(value)
        elif isinstance(node, list):
            for item in node:
                yield from walk(item)

    tables = [
        n["props"] for n in walk(spec)
        if n.get("type") == "Table" and "row_buttons" in (n.get("props") or {})
    ]
    assert tables, "the fleet device table must carry explicit row buttons"
    props = tables[0]

    assert "Select a row" not in str(props.get("caption", "")), (
        "the caption must not instruct the reader to discover a hidden affordance"
    )
    labels = [b["label"] for b in props["row_buttons"]]
    assert labels == ["Open", "Preview"]

    preview = props["row_buttons"][labels.index("Preview")]
    assert preview["require"] == "media", (
        "a Preview button on a device with nothing to preview is a button that cannot work"
    )
    # Both resolve their target from the row, because rows are expanded client-side and a
    # template placeholder has no row in scope when it is compiled.
    for button in props["row_buttons"]:
        assert button["param_from_row"]["device"] == "device_id"
        assert button["params"]["template"] == "hardware", "one lens, plus a target"
    assert preview["param_from_row"]["channel"] == "preview_channel", (
        "Preview must name the actual previewable channel, so it can start the target panel"
    )


def _condition_registry(*, hard: bool = False) -> Any:
    from leapflow.hardware.context import Channel, Envelope
    from leapflow.hardware.observation import ObservationJudgment, ObservationPolicy
    channel = Channel(channel_id="uncharted", direction="read", quantity="q", sample_rate_hz=10,
                      envelope=Envelope(declared=True, min_value=0, max_value=100))
    judgment = ObservationJudgment("bench", channel, ObservationPolicy(soft_max=80, margin_floor=1))
    class Conditions(_Registry):
        def observation_conditions(self) -> Any:
            return judgment.snapshots()
    registry = Conditions()
    registry.judgment = judgment
    registry.condition_name = "threshold_exceeded" if hard else "soft_upper"
    return registry


def _transition(registry: Any, value: float, at: float, *, valid: bool = True) -> None:
    from leapflow.hardware.transport import Reading
    name = registry.condition_name
    registry.judgment.condition(name, breached=value > 81, clear=value < 79,
        reading=Reading("bench", "uncharted", value, observed_at=_WALL + at), now=at,
        valid=valid, soft=name.startswith("soft"))


@pytest.mark.parametrize("hard", [False, True])
def test_episode_notifications_persist_across_watch_recreation_and_chart_churn(tmp_path: Any, hard: bool) -> None:
    from leapflow.monitor.finding_store import FindingStore
    store = FindingStore(tmp_path / "findings.duckdb")
    registry = _condition_registry(hard=hard)
    producer = HardwareObservationProducer(lambda: registry, finding_store=store)
    def poll(now: float, watch: str = "w1") -> list[Any]:
        ctx = _producer_ctx(_WALL + now)
        ctx.spec.watch_id = watch
        return list(asyncio.run(producer.observe(ctx)))
    try:
        _transition(registry, 83, 0)
        _transition(registry, 83, .2)
        first = poll(1)
        assert len(first) == 1
        assert first[0].severity.value == ("critical" if hard else "notable")
        store.save(first[0])
        registry._events = tuple(_event("sample_loss", observed_at=_WALL + i) for i in range(60))
        registry._windows = _windows(40)
        quiet = poll(2)
        assert all(f.severity.value == "info" for f in quiet)
        recreated = HardwareObservationProducer(lambda: registry, finding_store=store)
        ctx = _producer_ctx(_WALL + 3)
        ctx.spec.watch_id = "w2"
        assert all(f.severity.value == "info" for f in asyncio.run(recreated.observe(ctx)))
        _transition(registry, 50, 4)
        _transition(registry, 50, 4.5)
        recovery = poll(5, "w2")
        assert recovery[0].payload["notification"]["phase"] == "recovery"
        store.save(recovery[0])
        _transition(registry, 83, 6)
        _transition(registry, 83, 6.2)
        recurrence = poll(7, "w2")
        assert recurrence[0].dedup_key != first[0].dedup_key
        assert recurrence[0].payload["notification"]["phase"] == "entry"
        assert first[0].payload["notification"]["channel_id"] == "uncharted"
        assert "raw=83" in first[0].summary
    finally:
        store.close()


def test_hard_entry_and_recovery_between_polls_are_both_reportable_once(tmp_path: Any) -> None:
    from leapflow.monitor.finding_store import FindingStore
    store = FindingStore(tmp_path / "findings.duckdb")
    registry = _condition_registry(hard=True)
    producer = HardwareObservationProducer(lambda: registry, finding_store=store)
    try:
        _transition(registry, 101, 0)
        _transition(registry, 50, .1)
        findings = asyncio.run(producer.observe(_producer_ctx(_WALL + 120)))
        assert [f.payload["notification"]["phase"] for f in findings] == ["entry", "recovery"]
        for finding in findings:
            store.save(finding)
        assert store.latest_notification_checkpoints("hardware")["bench/uncharted/threshold_exceeded"]["active"] is False
        assert all(f.severity.value == "info" for f in asyncio.run(producer.observe(_producer_ctx(_WALL + 121))))
    finally:
        store.close()


def test_failed_persistence_retries_the_same_episode(tmp_path: Any) -> None:
    from leapflow.monitor.finding_store import FindingStore
    store = FindingStore(tmp_path / "findings.duckdb")
    registry = _condition_registry()
    producer = HardwareObservationProducer(lambda: registry, finding_store=store)
    try:
        _transition(registry, 83, 0)
        _transition(registry, 83, .2)
        first = asyncio.run(producer.observe(_producer_ctx(_WALL + 1)))[0]
        retried = asyncio.run(producer.observe(_producer_ctx(_WALL + 2)))[0]
        assert retried.dedup_key == first.dedup_key
        store.save(retried)
        assert asyncio.run(producer.observe(_producer_ctx(_WALL + 3)))[0].severity.value == "info"
    finally:
        store.close()


def test_restart_waits_for_fresh_confirmation_and_preserves_reminder_progress(tmp_path: Any) -> None:
    from leapflow.monitor.finding_store import FindingStore
    store = FindingStore(tmp_path / "findings.duckdb")
    registry = _condition_registry()
    producer = HardwareObservationProducer(lambda: registry, finding_store=store)
    try:
        _transition(registry, 83, 0)
        _transition(registry, 83, .2)
        entry = asyncio.run(producer.observe(_producer_ctx(_WALL + 1)))[0]
        store.save(entry)
        registry = _condition_registry()  # new runtime, no restored healthy assumption
        producer = HardwareObservationProducer(lambda: registry, finding_store=store)
        assert asyncio.run(producer.observe(_producer_ctx(_WALL + 2)))[0].severity.value == "info"
        _transition(registry, 83, 2)
        assert asyncio.run(producer.observe(_producer_ctx(_WALL + 2)))[0].severity.value == "info"
        _transition(registry, 83, 2.2)
        assert asyncio.run(producer.observe(_producer_ctx(_WALL + 3)))[0].severity.value == "info"
        _transition(registry, 83, 62.2)
        reminder = asyncio.run(producer.observe(_producer_ctx(_WALL + 63)))[0]
        metadata = reminder.payload["notification"]
        assert metadata["phase"] == "reminder"
        assert metadata["episode"] == entry.payload["notification"]["episode"]
        assert metadata["sequence"] == 1 and metadata["interval"] == 120
        store.save(reminder)
        _transition(registry, 83, 182.2)
        assert asyncio.run(producer.observe(_producer_ctx(_WALL + 182)))[0].severity.value == "info"
        next_reminder = asyncio.run(producer.observe(_producer_ctx(_WALL + 184)))[0]
        assert next_reminder.payload["notification"]["interval"] == 240
    finally:
        store.close()


def test_restart_short_stale_closes_old_checkpoint_without_new_alert(tmp_path: Any) -> None:
    from leapflow.hardware.transport import Reading
    from leapflow.monitor.finding_store import FindingStore
    store = FindingStore(tmp_path / "restart-stale.duckdb")
    registry = _condition_registry()
    name = "stale"
    def sample(reg: Any, at: float, breached: bool) -> None:
        reg.judgment.condition(name, breached=breached, clear=not breached, now=at,
            reading=Reading("bench", "uncharted", None, observed_at=_WALL + at))
    try:
        sample(registry, 1, True)
        sample(registry, 1.5, True)
        old = asyncio.run(HardwareObservationProducer(lambda: registry).observe(_producer_ctx(_WALL + 2)))[0]
        assert old.severity.value == "critical"
        store.save(old)
        registry = _condition_registry()
        producer = HardwareObservationProducer(lambda: registry, finding_store=store)
        sample(registry, 100, True)
        assert all(f.severity.value == "info" for f in asyncio.run(producer.observe(_producer_ctx(_WALL + 100))))
        sample(registry, 100.11, False)
        recovery = asyncio.run(producer.observe(_producer_ctx(_WALL + 100.11)))[0]
        assert recovery.severity.value == "notable"
        assert recovery.payload["notification"]["phase"] == "recovery"
        assert recovery.payload["notification"]["episode"] == old.payload["notification"]["episode"]
        store.save(recovery)
        assert all(f.severity.value == "info" for f in asyncio.run(producer.observe(_producer_ctx(_WALL + 101))))
    finally:
        store.close()


def test_cross_runtime_short_reminder_is_suppressed_but_recovery_survives() -> None:
    from leapflow.hardware.observability.producer import _notification
    old = {"active": True, "identity": "i", "runtime_id": "old", "episode": "persisted",
           "source_episode": "old-source", "sequence": 2, "next_report_at": 0}
    notice = {"phase": "entry", "condition": "stale", "identity": "i", "runtime_id": "new",
              "episode": "new-source", "duration_s": .11, "revision": 1, "confirm_s": .5}
    assert _notification(notice, old, 100) is None
    recovered = _notification({**notice, "phase": "recovery", "revision": 2}, old, 100.11)
    assert recovered["phase"] == "recovery" and recovered["episode"] == "persisted"


@pytest.mark.parametrize("value,quality,age,declared,severity", [
    (False, "ok", .1, True, "notable"), (0, "ok", .1, True, "notable"),
    (True, "ok", .1, True, "critical"), (False, "stale", .1, True, "critical"),
    (False, "ok", 1, True, "critical"), (False, "ok", -.1, True, "critical"),
    (False, "ok", .1, False, "critical"), (None, "ok", .1, True, "critical"),
])
def test_disabled_threshold_severity_requires_fresh_declared_evidence(
    value: Any, quality: str, age: float, declared: bool, severity: str,
) -> None:
    from leapflow.hardware.transport import Reading
    registry = _condition_registry(hard=True)
    context = _context(hc_version="hc.v1", actuation_state_channel="arm.enabled" if declared else "")
    context.channel = lambda _: _channel("arm.enabled")
    registry.context = lambda _: context
    registry.latest_sample = lambda *_: Reading("bench", "arm.enabled", value,
        observed_at=_WALL + 1 - age, quality=quality)
    _transition(registry, 103, 0)
    finding = asyncio.run(HardwareObservationProducer(lambda: registry).observe(_producer_ctx(_WALL + 1)))[0]
    assert finding.severity.value == severity
    if severity == "notable":
        assert "Check zero calibration" in finding.summary
        assert "do not move automatically" in finding.summary
    assert registry.judgment.states["threshold_exceeded"].active


def test_condition_presentation_bound_does_not_limit_monitoring() -> None:
    import json
    from leapflow.hardware.observability.series import HardwareDigest, MAX_PAYLOAD_BYTES
    rows = tuple({"key": f"device/channel/{i}", "reason": "x" * 1024} for i in range(1000))
    payload = HardwareDigest(generated_at=_WALL, conditions=rows).to_payload()
    assert payload["counts"]["conditions"] == len(rows)
    assert payload["conditions_omitted"] > 0
    assert len(json.dumps(payload, ensure_ascii=False).encode()) <= MAX_PAYLOAD_BYTES


def test_notification_payload_bounds_preserve_checkpoint_and_do_not_mutate_base() -> None:
    import copy
    import json
    from leapflow.hardware.observability.series import HardwareDigest, MAX_PAYLOAD_BYTES, _fit
    rows = tuple({"reason": "x" * 4000} for _ in range(100))
    base = HardwareDigest(generated_at=_WALL, events=rows, calibration=rows, conditions=rows).to_payload()
    original = copy.deepcopy(base)
    checkpoint = {"key": "device/channel/soft_upper", "episode": "e1", "sequence": 2,
                  "reason": "x" * 8192}
    payload = _fit({**base, "notification": checkpoint})
    assert payload["notification"] == checkpoint
    assert base == original
    assert len(json.dumps(payload, ensure_ascii=False).encode()) <= MAX_PAYLOAD_BYTES
    assert any(payload.get(f"{key}_omitted", 0) for key in ("conditions", "events", "calibration"))


def test_historical_advisory_events_notify_once_without_claiming_current_health() -> None:
    registry = _Registry(events=(_event("advisory_exceeded"),))
    producer = HardwareObservationProducer(lambda: registry)
    first = asyncio.run(producer.observe(_producer_ctx(_WALL + 1)))
    assert first[0].severity.value == "notable"
    assert first[0].payload["notification"]["phase"] == "entry"
    quiet = asyncio.run(producer.observe(_producer_ctx(_WALL + 2)))
    assert all(f.severity.value == "info" for f in quiet)
    assert "unknown" in quiet[0].title.lower()


# Runtime snapshots are independent of condition-deduplicated Findings.
class _RuntimeRegistry:
    def __init__(self, channels: int = 2) -> None:
        from leapflow.hardware.context import Channel, HardwareContext
        self.device = HardwareContext(device_id="arm", device_class="robot",
            channels=tuple(Channel(f"joint.{i}", quantity="angle", unit="rad", sample_rate_hz=5)
                           for i in range(channels)))
        self.sequence = 1

    def contexts(self) -> tuple[Any, ...]:
        return (self.device,)

    def latest_sample(self, device: str, channel: str) -> Any:
        from leapflow.hardware.transport import Reading
        return Reading(device, channel, self.sequence, sequence=self.sequence)

    def channel_history(self, *_: Any, **__: Any) -> Any:
        raise AssertionError("Runtime must not load history per tick")

    async def transport(self, *_: Any) -> Any:
        raise AssertionError("Runtime must not open or probe a device")


def _runtime_engine(session: str = "s1", run: str = "r1") -> Any:
    return SimpleNamespace(_current_session_id=session, _current_turn_id=run)


def test_runtime_cached_excursions_vectors_and_reception_clocks_are_bounded() -> None:
    from leapflow.hardware.context import Channel, HardwareContext
    from leapflow.hardware.observability.runtime import build_runtime_snapshot
    from leapflow.hardware.stream import ReadingRing
    from leapflow.hardware.transport import Reading

    mono = time.monotonic()
    ring = ReadingRing(capacity=256)
    for index, value in enumerate(([1, -3], [99, 10], [2, 4])):
        ring.record(Reading("arm", "joints", value, monotonic_at=mono - .1 + index * .01,
                            observed_at=42, sequence=index + 1))

    class Registry:
        def contexts(self) -> tuple:
            return (HardwareContext(device_id="arm", device_class="robot", channels=(
                Channel("joints", quantity="angle", unit="rad", representation="vector", sample_rate_hz=100),)),)

        def latest_sample(self, *_: Any) -> Any:
            return ring.latest

        def cached_samples(self, *_: Any, limit: int) -> tuple:
            assert limit == 128
            return ring.window(limit)

    result = build_runtime_snapshot(Registry(), _runtime_engine(), session_id="s1")
    row = result["sources"][0]
    assert row["value"] == [2, 4] and row["chart_timebase"] == "local_reception"
    points = row["cached_points"]
    assert len(points) <= 2 and all(abs(point["x"] - result["generated_at"]) <= 4 for point in points)
    assert max(point["values"]["0"]["hi"] for point in points) == 99
    assert min(point["values"]["1"]["lo"] for point in points) == -3
    assert row["state"] == "available" and row["attribution"] == "infrastructure"
    ring.record(Reading("arm", "joints", [float("nan")] * 1000, monotonic_at=mono,
                        quality="stale", sequence=4))
    row = build_runtime_snapshot(Registry(), _runtime_engine(), session_id="s1")["sources"][0]
    assert len(row["value"]) == 12 and all(value is None for value in row["value"])
    assert len(row["cached_points"][-1]["values"]) <= 12


async def test_runtime_retention_expires_without_viewers_despite_wall_clock_correction(monkeypatch: Any) -> None:
    import asyncio
    import time
    from leapflow.hardware.observability import runtime

    monkeypatch.setattr(runtime, "REFERENCE_TTL_S", .02)
    engine = _runtime_engine()
    projection = runtime.projection_for(engine)
    for index in range(100):
        projection.image({"source": "camera.rgb", "frame_id": str(index)}, tool_call_id=str(index),
                         mime="image/jpeg", data="already-shared", presentation="included_in_context")
    assert len(projection._reference_deadlines) <= runtime.MAX_REFERENCES
    assert len(projection._image_deadlines) <= runtime.MAX_IMAGES
    projection.finish("completed")
    handle = projection._expiry_handle
    assert handle is not None and not handle.cancelled()
    wall = time.time()
    monkeypatch.setattr(runtime.time, "time", lambda: wall - 10000)
    await asyncio.sleep(.05)
    assert not projection.images and not projection.references
    assert not projection._reference_deadlines and not projection._image_deadlines
    assert projection._expiry_handle is None
    assert projection.statistics.snapshot(time.monotonic())["sample_count"] == 1


async def test_runtime_run_replacement_and_session_disposal_retire_owned_references() -> None:
    from leapflow.hardware.observability.runtime import discard_runtime, projection_for

    engine = _runtime_engine()
    first = projection_for(engine)
    first.image({"source": "camera.rgb", "frame_id": "one"}, tool_call_id="call",
                mime="image/jpeg", data="shared", presentation="included_in_context")
    old_timer = first._expiry_handle
    engine._current_turn_id = "new-run"
    second = projection_for(engine)
    assert second is not first and not first.images and not first.references
    assert old_timer.cancelled() and first._expiry_handle is None
    second.image({"source": "camera.rgb", "frame_id": "two"}, tool_call_id="call",
                 mime="image/jpeg", data="shared", presentation="included_in_context")
    timer = second._expiry_handle
    discard_runtime(engine)
    assert timer.cancelled() and not second.images and not second.references
    assert engine._runtime_projection is None and engine._runtime_view_key is None


def test_runtime_exact_image_references_are_bounded_isolated_and_never_substituted() -> None:
    from leapflow.engine.tools.tool_attachments import ToolAttachment
    from leapflow.hardware.observability.runtime import (
        MAX_IMAGE_CHARS, REFERENCE_TTL_S, build_runtime_snapshot, projection_for, record_image_presentations,
    )
    engine, other = _runtime_engine(), _runtime_engine("s2", "r2")
    for index in range(5):
        image = ToolAttachment(str(index), "hw_skill_run", "image/jpeg", "exact" + str(index),
            observation={"source": "node/cell/camera", "frame_id": "f" + str(index), "observed_at": 123.0})
        record_image_presentations(engine, [(image, "included_in_context")])
    projection = projection_for(engine)
    assert len(projection.images) == 2
    assert [item[2] for item in projection.images.values()] == ["exact3", "exact4"]
    snapshot = build_runtime_snapshot(None, engine, session_id="s1", after=999)
    assert [r["frame_id"] for r in snapshot["consumed_images"]] == ["f3", "f4"]
    assert "exact3" not in repr(snapshot) and "exact4" not in repr(snapshot)
    assert not projection_for(other).images
    giant = ToolAttachment("large", "hw_skill_run", "image/jpeg", "x" * (MAX_IMAGE_CHARS + 1),
        observation={"source": "node/cell/camera", "frame_id": "large"})
    record_image_presentations(engine, [(giant, "included_in_context")])
    assert len(projection.images) == 2 and projection.references[-1]["thumbnail_status"] == "unavailable"
    record_image_presentations(engine, [(giant, "omitted")])
    assert projection.references[-1]["state"] == "observed"
    assert projection.references[-1]["thumbnail_status"] == "not_presented"
    projection.expire(time.time() + REFERENCE_TTL_S + 1)
    assert not projection.images and not projection.references
    engine._current_turn_id = "r3"
    assert projection_for(engine).generation != projection.generation
    assert not projection_for(engine).images


def test_runtime_payload_bound_is_reapplied_after_daemon_enrichment() -> None:
    import json
    from leapflow.hardware.observability.runtime import build_runtime_snapshot, fit_runtime_snapshot, MAX_PAYLOAD_BYTES
    snapshot = build_runtime_snapshot(_RuntimeRegistry(12), _runtime_engine(), session_id="s1")
    for row in snapshot["sources"]:
        row["media"] = {"note": "\u754c" * 500}
    fit_runtime_snapshot(snapshot)
    assert len(json.dumps(snapshot).encode()) <= MAX_PAYLOAD_BYTES
    assert snapshot["sources_omitted"] > 0


def test_runtime_current_samples_advance_without_findings_or_acquisition() -> None:
    from leapflow.hardware.observability.runtime import build_runtime_snapshot
    registry, engine = _RuntimeRegistry(), _runtime_engine()
    first = build_runtime_snapshot(registry, engine, session_id="s1")
    registry.sequence = 2
    second = build_runtime_snapshot(registry, engine, session_id="s1", after=first["sequence"])
    assert first["sources"][0]["value"] == 1
    assert second["sources"][0]["value"] == 2
    assert second["sources"][0]["state"] == "available"
    assert second["sources"][0]["attribution"] == "infrastructure"
    assert second["sequence"] == first["sequence"]  # delivery is not acquisition
    assert second["statistics"]["latency"]["p95_ms"] is None


def test_runtime_routing_is_not_consumption_and_tool_results_are_compact() -> None:
    from leapflow.hardware.observability.runtime import (
        build_runtime_snapshot, record_routed_signals, record_tool_observations,
    )
    registry, engine = _RuntimeRegistry(), _runtime_engine()
    event = {"device_id": "arm", "channel_id": "joint.0", "observed_at": time.time()}
    record_routed_signals(engine, [event])
    first = build_runtime_snapshot(registry, engine, session_id="s1")
    assert first["sources"][0]["state"] == "available"  # no exact cached sample match
    assert first["sources"][0]["task_state"] == "observed"
    assert first["references"][0]["consumed_at"] is None
    result = {"ok": True, "reading": {**event, "sequence": 77}, "data_b64": "x" * 100000}
    record_tool_observations(engine, result, tool_call_id="read-1", phase="inspect")
    second = build_runtime_snapshot(registry, engine, session_id="s1", after=first["sequence"])
    assert second["sources"][0]["state"] == "available"  # sample 77 is not the latest sample
    assert second["sources"][0]["task_state"] == "consumed"
    assert second["sources"][0]["last_consumed"]["sample_sequence"] == 77
    assert len(second["references"]) == 1
    reference = second["references"][0]
    assert reference["basis"] == "tool_result" and reference["sample_sequence"] == 77
    assert reference["phase"] == "inspect" and reference["tool_call_id"] == "read-1"
    assert reference["latency_ms"] is None and reference["clock_relation"] == "unknown"
    assert "data_b64" not in repr(second)
    assert result["data_b64"] == "x" * 100000  # no result mutation


def test_runtime_reference_byte_source_and_lifetime_bounds() -> None:
    import json
    from leapflow.hardware.observability.runtime import (
        MAX_PAYLOAD_BYTES as RUNTIME_BYTES, MAX_REFERENCES, MAX_SOURCES,
        REFERENCE_TTL_S, build_runtime_snapshot, projection_for, record_tool_observations,
    )
    registry, engine = _RuntimeRegistry(30), _runtime_engine()
    for sequence in range(MAX_REFERENCES * 3):
        record_tool_observations(engine, {"device_id": "arm", "channel_id": "joint.0",
            "value": 1, "sequence": sequence, "frame_id": "\u754c" * 2000})
    projection = projection_for(engine)
    assert len(projection.references) == MAX_REFERENCES
    snapshot = build_runtime_snapshot(registry, engine, session_id="s1")
    assert len(snapshot["sources"]) <= MAX_SOURCES
    assert [row["source"] for row in snapshot["sources"]] == ["arm.joint.0"]
    assert snapshot["sources_omitted"] == 0  # unrelated declarations are not task dependencies
    capped = build_runtime_snapshot(registry, _runtime_engine("s2", "r2"), session_id="s2")
    assert len(capped["sources"]) == MAX_SOURCES and capped["sources_omitted"] == 30 - MAX_SOURCES
    assert len(json.dumps(snapshot).encode()) <= RUNTIME_BYTES
    assert projection.counts["consumed"] == MAX_REFERENCES * 3  # cumulative, not history
    projection.expire(time.time() + REFERENCE_TTL_S + 1)
    assert not projection.references
    assert projection.counts["consumed"] == MAX_REFERENCES * 3


def test_runtime_run_change_resets_generation_and_never_replays_previous_task() -> None:
    from leapflow.hardware.observability.runtime import (
        build_runtime_snapshot, finish_runtime, record_tool_observations,
    )
    engine, registry = _runtime_engine(), _RuntimeRegistry()
    record_tool_observations(engine, {"device_id": "arm", "channel_id": "joint.0", "value": 1})
    first = build_runtime_snapshot(registry, engine, session_id="s1")
    finish_runtime(engine, "completed")
    finish_runtime(engine, "completed")
    done = build_runtime_snapshot(registry, engine, session_id="s1")
    assert done["statistics"]["sample_count"] == 1
    assert done["statistics"]["counts"]["completed"] == 1
    engine._current_turn_id = "r2"
    mismatch = build_runtime_snapshot(registry, engine, session_id="s1", run_id="r1")
    assert mismatch["code"] == "run_changed"
    second = build_runtime_snapshot(registry, engine, session_id="s1", after=first["sequence"])
    assert second["generation"] != first["generation"]
    assert second["resync"] is True and not second["references"]
    assert second["sources"][0]["state"] == "available"


def test_runtime_hooks_contain_observer_failures_and_reject_failed_reads() -> None:
    from leapflow.hardware.observability.runtime import record_tool_observations, projection_for
    engine = _runtime_engine()
    record_tool_observations(engine, {"ok": False, "device_id": "arm", "channel_id": "joint.0", "value": 0})
    assert not projection_for(engine).references

    class BrokenEngine:
        @property
        def _current_session_id(self) -> str:
            raise RuntimeError("observer unavailable")

    record_tool_observations(BrokenEngine(), {"value": 1})  # no exception on execution path


def test_runtime_latest_sample_attribution_is_exact_and_keeps_consumed_reference() -> None:
    from dataclasses import replace
    from leapflow.hardware.observability.runtime import build_runtime_snapshot, record_tool_observations
    from leapflow.hardware.transport import Reading
    engine, registry = _runtime_engine(), _RuntimeRegistry(1)
    sample = Reading("arm", "joint.0", 1, sequence=7, acquisition_epoch="boot1")
    registry.latest_sample = lambda *_: sample
    record_tool_observations(engine, {"reading": sample.to_dict()}, tool_call_id="t1")
    first = build_runtime_snapshot(registry, engine, session_id="s1")
    assert first["sources"][0]["state"] == "consumed"
    sample = replace(sample, sequence=8, value=2)
    second = build_runtime_snapshot(registry, engine, session_id="s1", after=first["sequence"])
    assert second["sources"][0]["state"] == "available"
    assert second["sources"][0]["attribution"] == "task_dependency"
    assert second["sources"][0]["last_consumed"]["sample_sequence"] == 7
    assert not second["references"]  # reference persists even after delta acknowledgement
    sample = replace(sample, sequence=7, acquisition_epoch="boot2")
    assert build_runtime_snapshot(registry, engine, session_id="s1")["sources"][0]["state"] == "available"


def test_runtime_measured_statistics_windows_cumulative_phases_and_bounds() -> None:
    from leapflow.hardware.observability.runtime_stats import RuntimeStatistics, MAX_BUCKETS, MAX_PHASES
    stats = RuntimeStatistics(0)
    for tick in range(1000):
        stats.evidence("arm.joint", "consumed", "inspect" if tick < 10 else "move", tick * 2)
        stats.execution(12.0, "completed", tick * 2)
    stats.finish("completed", 2000)
    stats.finish("failed", 2000)
    result = stats.snapshot(2000)
    assert len(stats.buckets) <= MAX_BUCKETS
    assert result["counts"]["consumed"] == 1000
    assert result["counts"]["tool_completed"] == 1000
    assert result["sample_count"] == 1 and result["counts"]["completed"] == 1
    assert result["windows"]["30"]["counts"]["consumed"] == 15
    assert result["windows"]["300"]["counts"]["consumed"] == 150
    assert sum(p["duration_s"] for p in result["phases"]) == 2000
    assert result["latency"]["sample_count"] == 1000
    assert result["latency"]["p50_ms"] == 20 and result["latency"]["p95_ms"] == 20
    assert "bin-upper estimates" in result["latency"]["basis"]
    assert stats.snapshot(2001) is result  # ten-second statistics cache
    assert stats.snapshot(2400)["windows"]["30"]["sample_count"] == 0
    bounded = RuntimeStatistics(0)
    for tick in range(1000):
        bounded.evidence(str(tick % 50), "consumed", str(tick), tick)
    assert len(bounded.phase_counts) == 50  # evidence retention is independent of twelve visible charts
    assert len(bounded.phases) <= MAX_PHASES
    assert all(len(rows) <= MAX_PHASES for rows in bounded.phase_counts.values())


def test_realtime_projection_is_scoped_bounded_and_never_copies_media_or_transcripts() -> None:
    import json
    from leapflow.hardware.observability.runtime import build_runtime_snapshot, project_realtime
    status = {"session_id": "s1", "state": "listening", "muted": True, "hold_verified": None,
        "transcript": "private speech", "payload": b"private audio", "action_epoch": 2,
        "latency": {"first_text_ms": 12, "first_audio_ms": None, "clock": "host_monotonic",
            "input_boundary": "host_commit", "consent_wait_excluded": True, "payload": "private",
            "percentiles": {"first_text_ms": {"sample_count": 2, "p95_ms": 15, "payload": "private"}}},
        "semantic_model": {"model": "Omni", "role": "fast_semantic", "credential": "private credential"},
        "models": {"tts": {"service_id": "speaker", "scope": {"session_id": "other"}, "usage_tokens": 3}},
        "sources": [{"source": "camera", "channel": "rgb", "stream_id": "video", "payload": b"raw",
            "capture_fps": None, "ingestion_fps": 2, "arrival_age_s": .1} for _ in range(100)],
        "media": {"bytes": 640, "provider_fps": None, "consumers": [{"queued_duration_s": .02} for _ in range(100)]}}
    assert project_realtime(status, session_id="other") is None
    view = build_runtime_snapshot(_RuntimeRegistry(1), _runtime_engine(), session_id="s1", realtime=status)
    rt = view["realtime"]
    assert rt["state"] == "listening" and rt["muted"] and rt["hold_verified"] is None
    assert rt["latency"]["first_text_ms"] == 12 and rt["latency"]["first_audio_ms"] is None
    assert rt["latency"]["percentiles"]["first_text_ms"]["p95_ms"] == 15
    assert rt["latency"]["source_sample_latency_ms"] is None and rt["latency"]["consent_wait_excluded"]
    assert len(rt["sources"]) == len(rt["media"]["consumers"]) == 12
    assert rt["sources"][0]["capture_fps"] is None
    assert rt["media"]["provider_fps"] is None
    assert rt["models"]["tts"]["usage_tokens"] == 3
    assert "private" not in json.dumps(view) and "payload" not in json.dumps(rt)
    assert status["models"]["tts"]["scope"]["session_id"] == "other"
    malformed = project_realtime({"session_id": "s1", "media": [], "failure": "broken",
        "sources": [None, {"source": b"private", "capture_fps": float("nan"), "closed": {"payload": "private"}}],
        "models": {"tts": None}, "semantic_model": []}, session_id="s1")
    assert malformed["failure_code"] == "" and malformed["models"] == {}
    assert malformed["sources"][0]["source"] == ""
    assert malformed["sources"][0]["capture_fps"] is None and malformed["sources"][0]["closed"] is None
    json.dumps(malformed, allow_nan=False)


def test_realtime_transport_projection_checks_full_nested_scope_and_redacts_payloads() -> None:
    from copy import deepcopy
    from leapflow.hardware.observability.runtime import project_realtime
    scope = {"profile_id": "p", "workspace_id": "w", "session_id": "s"}
    cameras = {"scope": scope, "state": "capturing", "selected_images": 2, "sampling_fps_limit": 2,
        "evidence_boundary": "prepared_not_provider_consumed",
        "latest_prepared": [{"source": "wrist", "source_identity": "native:7", "sequence": 7,
            "source_pts": 90000, "source_timebase": 1 / 90000, "clock_domain": "node-clock",
            "clock_uncertainty_s": None, "arrival_age_at_commit_s": .1, "payload": "private plane"} for _ in range(100)],
        "capture": [{"source": "wrist", "channel": "rgb", "ingestion_fps": 30, "provider_fps": 2,
            "payload": "private camera plane"}]}
    status = {"session_id": "s", "semantic_model": {"scope": scope, "model": "Omni",
        "media_transport": {"scope": scope, "state": "connected", "protocol": "leapflow-session-media.v1",
            "credential": "private", "node": {"scope": scope, "node_cameras": cameras}}}}
    projected = project_realtime(status, session_id="s")
    assert projected["model_transport"]["state"] == "connected"
    assert projected["node_cameras"]["capture"][0]["provider_fps"] == 2
    assert projected["node_cameras"]["evidence_boundary"] == "prepared_not_provider_consumed"
    assert len(projected["node_cameras"]["latest_prepared"]) == 12
    prepared = projected["node_cameras"]["latest_prepared"][0]
    assert prepared["source_identity"] == "native:7" and prepared["source_pts"] == 90000
    assert prepared["clock_uncertainty_s"] is None and prepared["arrival_age_at_commit_s"] == .1
    assert "private" not in repr(projected) and "payload" not in repr(projected)
    for part in ("transport", "node", "cameras"):
        other = deepcopy(status)
        transport = other["semantic_model"]["media_transport"]
        target = transport if part == "transport" else transport["node"] if part == "node" else transport["node"]["node_cameras"]
        target["scope"] = {**scope, "workspace_id": "foreign"}
        view = project_realtime(other, session_id="s")
        assert view["node_cameras"] is None
        if part == "transport":
            assert view["model_transport"] is None
    assert cameras["capture"][0]["payload"] == "private camera plane"


def test_runtime_acquisition_rate_requires_comparable_source_intervals() -> None:
    from dataclasses import replace
    from leapflow.hardware.observability.runtime import RuntimeProjection
    from leapflow.hardware.transport import Reading
    projection = RuntimeProjection("s1", "r1")
    sample = Reading("arm", "joint", 1, sequence=1, acquisition_at=10, acquisition_epoch="boot1", rate_timebase="unavailable")
    assert projection.acquisition_rate("arm.joint", sample) is None
    sample = replace(sample, sequence=11, acquisition_at=12)
    assert projection.acquisition_rate("arm.joint", sample) == 5
    assert projection.acquisition_rate("arm.joint", sample) == 5  # repeated preview is not acquisition
    assert projection.acquisition_rate("arm.joint", replace(sample, acquisition_epoch="boot2")) is None
    assert projection.acquisition_rate("arm.joint", replace(sample, acquisition_at=None, acquisition_epoch="")) is None
    assert projection.acquisition_rate("arm.joint", replace(sample, sequence_scope="device")) is None


def test_runtime_failure_contains_nested_readback_and_statistics_payload_fit() -> None:
    import json
    from leapflow.hardware.observability.runtime import (
        MAX_PAYLOAD_BYTES as RUNTIME_BYTES, build_runtime_snapshot, record_tool_observations, projection_for,
    )
    engine, registry = _runtime_engine(), _RuntimeRegistry(12)
    record_tool_observations(engine, {"ok": False, "reading": {"device_id": "arm", "channel_id": "joint.0", "value": 1}})
    assert not projection_for(engine).references
    for i in range(1000):
        record_tool_observations(engine, {"device_id": "arm", "channel_id": f"joint.{i % 12}", "value": 1}, phase=str(i) + "界" * 159)
    full = projection_for(engine).statistics.snapshot(time.monotonic())
    before = len(full["source_phases"])
    reply = build_runtime_snapshot(registry, engine, session_id="s1")
    assert len(json.dumps(reply).encode()) <= RUNTIME_BYTES
    assert len(full["source_phases"]) == before  # fitting never truncates the cumulative cache
    selected = build_runtime_snapshot(registry, engine, session_id="s1", sources=["arm.joint.0"])
    assert all(r["source"] == "arm.joint.0" for r in selected["statistics"]["source_phases"])


def test_runtime_node_feedback_is_live_bounded_and_bound_to_original_turn() -> None:
    from leapflow.hardware.observability.runtime import (
        build_runtime_snapshot, projection_for, record_runtime_update, finish_runtime,
    )
    engine, registry = _runtime_engine(), _RuntimeRegistry(30)
    update = {"run_id": "node-run", "skill_id": "motion.sequence", "status": "running",
              "progress": {"completed": 1, "total": 9, "step": 2, "op": "gripper"},
              "observations": [{"device_id": "arm", "channel_id": f"joint.{i}",
                                "value": i + 100, "observed_at": 123, "sequence": 1,
                                "quality": "ok"} for i in range(30)]}
    record_runtime_update(engine, update, run_id="r1")
    projection = projection_for(engine)
    first = build_runtime_snapshot(registry, engine, session_id="s1")
    assert first["skill"]["progress"]["completed"] == 1
    assert len(projection.live_readings) == 30 and len(first["source_catalog"]) == 30
    assert first["sources"][0]["source"] == "arm.joint.29"
    assert first["sources"][0]["reading_basis"] == "node_skill_feedback"
    assert first["sources"][0]["value"] == 129 and first["sources"][0]["state"] == "observed"
    assert first["sources"][0]["acquired_hz"] is None
    received = projection.live_readings["arm.joint.29"]["received_mono"]
    sequence = projection.sequence
    record_runtime_update(engine, update, run_id="r1")
    assert projection.sequence == sequence
    assert projection.live_readings["arm.joint.29"]["received_mono"] == received
    selected = build_runtime_snapshot(registry, engine, session_id="s1", sources=["arm.joint.29"])
    assert len(selected["sources"]) == 1 and selected["sources"][0]["value"] == 129
    finish_runtime(engine, "completed")
    record_runtime_update(engine, {**update, "status": "failed"}, run_id="r1")
    assert projection.skill["status"] == "running"
    engine._current_turn_id = "r2"
    record_runtime_update(engine, update, run_id="r1")
    assert not projection_for(engine).skill


def test_runtime_camera_device_capture_never_certifies_unacquired_planes() -> None:
    from leapflow.hardware.context import Channel, HardwareContext
    from leapflow.hardware.observability.runtime import build_runtime_snapshot, projection_for, record_runtime_update
    engine = _runtime_engine()
    registry = _RuntimeRegistry()
    cameras = [HardwareContext(device_id=device, device_class="camera", channels=(
        Channel("rgb", representation="frame"), Channel("infrared", representation="frame")))
        for device in ("node__wrist", "node__overhead")]
    registry.contexts = lambda: (*cameras, registry.device)
    record_runtime_update(engine, {"skill_id": "perceive.survey", "status": "running", "observations": [
        {"device_id": camera.device_id, "source": camera.device_id, "frame_id": f"f{index}",
         "observed_at": 123, "quality": "ok", "acquisition_kind": "rgbd"}
        for index, camera in enumerate(cameras)]}, run_id="r1")
    projection_for(engine).image({"device_id": "node__wrist", "source": "node/cell/camera.wrist",
        "frame_id": "exact"}, tool_call_id="call", mime="image/jpeg", data="shared",
        presentation="included_in_context")
    snapshot = build_runtime_snapshot(registry, engine, session_id="s1", sources=["node__wrist.rgb"])
    row = snapshot["sources"][0]
    assert row["device_capture"]["frame_id"] == "f0"
    assert row["availability"] == "unavailable" and not row["reading"]["quality"]
    assert row["attribution"] == "task_dependency"
    assert snapshot["consumed_images"][0]["frame_id"] == "exact"
    assert all(r["device_id"] == "node__wrist" for r in snapshot["references"])
    full = build_runtime_snapshot(registry, engine, session_id="s1")
    assert len(full["sources"]) == 4 and all(r["device_class"] == "camera" for r in full["sources"])


def test_runtime_statistics_invalidates_cached_snapshot_on_new_evidence() -> None:
    from leapflow.hardware.observability.runtime_stats import RuntimeStatistics
    stats = RuntimeStatistics(0)
    initial = stats.snapshot(1)
    stats.evidence("arm.gripper", "observed", "move", 2)
    changed = stats.snapshot(2)
    assert changed is not initial and changed["counts"]["observed"] == 1
    stats.execution(12, "completed", 3)
    assert stats.snapshot(3)["latency"]["sample_count"] == 1
