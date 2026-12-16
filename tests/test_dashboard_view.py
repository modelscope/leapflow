# Copyright (c) Alibaba, Inc. and its affiliates.
"""Hermetic tests for the dashboard view builder and WebSocket fan-out hub."""

from __future__ import annotations

import asyncio
from typing import Any

from leapflow.dashboard import (
    DashboardIntent,
    DashboardViewBuilder,
    TemplateLibrary,
    ViewHub,
    select_template,
)


class _FakeProvider:
    def __init__(
        self,
        watches: list[dict],
        findings: list[dict],
        evolution_projection: dict[str, Any] | None = None,
    ) -> None:
        self._watches = watches
        self._findings = findings
        self._evolution_projection = evolution_projection or {}

    async def watches(self) -> list[dict[str, Any]]:
        return list(self._watches)

    async def findings(self, *, watch_id: str = "", limit: int = 50) -> list[dict[str, Any]]:
        items = [f for f in self._findings if f.get("watch_id") == watch_id] if watch_id else list(self._findings)
        return items[:limit]

    async def evolution_projection(self, *, session_id: str) -> dict[str, Any]:
        result = dict(self._evolution_projection)
        result["session_id"] = session_id
        result["scope"] = "session"
        return {"ok": True, "projection": result}

    async def evolution_projection_aggregate(self) -> dict[str, Any]:
        return {"ok": True, "projection": dict(self._evolution_projection)}


def _flatten(spec: dict) -> list[dict]:
    flat: list[dict] = []

    def _walk(nodes: list) -> None:
        for node in nodes:
            flat.append(node)
            _walk(node.get("children") or [])

    _walk(spec["root"])
    return flat


def _session_provider() -> _FakeProvider:
    return _FakeProvider(
        watches=[{"watch_id": "s", "domain": "session", "state": "armed",
                  "last_run_at": 10.0, "next_due_at": 20.0, "run_count": 2}],
        findings=[
            {"finding_id": "s1", "watch_id": "s", "domain": "session", "title": "analysis",
             "severity": "notable", "payload": {
                 "story": "the arc",
                 "insights": [{"title": "i", "summary": "s", "severity": "notable"}],
                 "next_prompts": ["p"],
                 "observation_status": {"refresh_reason": "artifact_changed", "context_scope": "text_and_artifacts"},
                 "artifact_context": [{"name": "report.md", "status": "included"}],
             }},
            {"finding_id": "x1", "watch_id": "w", "domain": "finance", "title": "noise", "severity": "info"},
        ],
    )


# -- select_template: requested lens, else generic fallback -------------------


def test_select_template_returns_requested_or_generic_fallback() -> None:
    names = ["generic", "finance", "research"]
    assert select_template("finance", names) == "finance"
    assert select_template("", names) == "generic"
    assert select_template("unknown", names) == "generic"


# -- DashboardViewBuilder: one target (current session), template = lens ------


async def test_builder_default_template_renders_session_analysis() -> None:
    builder = DashboardViewBuilder(TemplateLibrary())
    spec = await builder.build(DashboardIntent(template=""), _session_provider())
    assert spec["title"] == "Session Analysis"
    types = {n["type"] for n in _flatten(spec)}
    assert {"StoryPanel", "BarChart", "EntityGraph", "Table"}.issubset(types)
    assert len([n for n in _flatten(spec) if n["type"] == "InsightCard"]) == 1


async def test_session_board_is_not_crowded_out_by_other_domain_findings() -> None:
    """The session build must fetch scoped to the session watch, not all domains.

    Findings are returned newest-first inside a byte-bounded batch. A burst of newer,
    larger findings from another domain (hardware payloads dwarf every other) would
    fill an unscoped batch and push a still-current session analysis past the end,
    blanking a board whose data plainly exists. Here sixty hardware findings sit ahead
    of the one session finding; scoping to the session watch renders it regardless.
    """
    hardware_findings = [
        {"finding_id": f"h{i}", "watch_id": "hw", "domain": "hardware",
         "title": "snapshot", "severity": "info"}
        for i in range(60)
    ]
    session_finding = {
        "finding_id": "s1", "watch_id": "s", "domain": "session", "title": "analysis",
        "severity": "notable", "payload": {
            "story": "the arc",
            "insights": [{"title": "i", "summary": "s", "severity": "notable"}],
        },
    }
    provider = _FakeProvider(
        watches=[
            {"watch_id": "hw", "domain": "hardware", "state": "armed"},
            {"watch_id": "s", "domain": "session", "state": "armed"},
        ],
        # Session finding last: an unscoped limit=50 read would never reach it.
        findings=[*hardware_findings, session_finding],
    )
    builder = DashboardViewBuilder(TemplateLibrary())
    spec = await builder.build(DashboardIntent(template=""), provider)
    assert spec["title"] == "Session Analysis"
    assert "StoryPanel" in {n["type"] for n in _flatten(spec)}


async def test_builder_named_template_reframes_same_session() -> None:
    builder = DashboardViewBuilder(TemplateLibrary())
    spec = await builder.build(DashboardIntent(template="finance"), _session_provider())
    types = {n["type"] for n in _flatten(spec)}
    # The finance lens renders the same session analysis, reframed.
    assert "StoryPanel" in types and "EntityGraph" in types


async def test_builder_unknown_template_falls_back_to_generic() -> None:
    builder = DashboardViewBuilder(TemplateLibrary())
    spec = await builder.build(DashboardIntent(template="does-not-exist"), _session_provider())
    assert spec["title"] == "Session Analysis"


async def test_builder_exposes_template_switcher_meta() -> None:
    # The web client renders its lens switcher from this meta (no hardcoding).
    # Only visible (non-hidden) templates appear in the switcher.
    builder = DashboardViewBuilder(TemplateLibrary())
    spec = await builder.build(DashboardIntent(template="finance"), _session_provider())
    assert spec["meta"]["active_template"] == "finance"
    assert {"generic", "runtime", "hardware", "capability", "evolution"}.issubset(spec["meta"]["templates"])
    assert not {"signals", "subagents"}.intersection(spec["meta"]["templates"])
    # Hidden templates must NOT appear in the switcher, and are exposed as a
    # client-side deny list so stale/custom metadata cannot re-render them.
    assert "finance" not in spec["meta"]["templates"]
    assert "research" not in spec["meta"]["templates"]
    assert "sentiment" not in spec["meta"]["templates"]
    assert {"causal_trace", "evolution_live", "finance", "research", "sentiment"}.issubset(
        set(spec["meta"]["hidden_templates"])
    )


def test_causal_trace_is_hidden_but_renderable_as_a_read_only_lens() -> None:
    spec = _build(_evolution_provider(), template="causal_trace")

    assert spec["meta"]["active_template"] == "causal_trace"
    assert "causal_trace" not in spec["meta"]["templates"]
    assert "causal_trace" in spec["meta"]["hidden_templates"]
    assert {"Page", "Grid"}.issubset({node["type"] for node in _flatten(spec)})
    assert not [node for node in _flatten(spec) if "action" in node]


def test_evolution_live_is_hidden_and_binds_the_authoritative_snapshot() -> None:
    provider = _evolution_provider()
    provider._findings[0]["payload"].update({
        "traces": [{"trace_id": "t-1", "stage": "observe", "kind": "interface_drift", "ts": 1.0}],
        "summary": {
            "episode_count": 1,
            "segments_with_evidence": 2,
            "segments_total": 4,
            "unadmitted_intent_count": 0,
            "regression_count": 0,
        },
    })

    spec = _build(provider, template="evolution_live")
    custom = [node for node in _flatten(spec) if node["type"] == "Custom"]

    assert spec["meta"]["active_template"] == "evolution_live"
    assert "evolution_live" not in spec["meta"]["templates"]
    assert "evolution_live" in spec["meta"]["hidden_templates"]
    assert custom[0]["props"]["render"] == "evolutionLive"
    assert custom[0]["props"]["data"]["traces"][0]["kind"] == "interface_drift"
    assert not [node for node in _flatten(spec) if "action" in node]


async def test_removed_board_pages_have_no_templates_or_data_access() -> None:
    from leapflow.dashboard.server import _MONITOR_EVENTS
    from leapflow.dashboard.service import DaemonDataProvider, DashboardDataProvider

    library = TemplateLibrary()
    builder = DashboardViewBuilder(library)
    for name, method in (("signals", "signal_metrics"), ("subagents", "subagent_state")):
        assert name not in library.names()
        assert library.load(name) is None
        assert not hasattr(DashboardDataProvider, method)
        assert not hasattr(DaemonDataProvider, method)
        spec = await builder.build(DashboardIntent(template=name), _session_provider())
        assert spec["meta"]["active_template"] == "generic"
        assert spec["title"] == "Session Analysis"
    assert not {"signal.stream", "subagent.started", "subagent.completed", "subagent.failed"}.intersection(_MONITOR_EVENTS)
    assert "evolution.presentation" in _MONITOR_EVENTS


# -- ViewHub fan-out ----------------------------------------------------------


async def test_view_hub_broadcast_and_unsubscribe() -> None:
    hub = ViewHub()
    queue = hub.subscribe("a")
    assert hub.broadcast({"type": "monitor.finding", "payload": {"x": 1}}) == 1
    assert (await queue.get())["type"] == "monitor.finding"
    hub.unsubscribe("a")
    assert hub.broadcast({"type": "x"}) == 0
    assert hub.subscriber_count == 0


async def test_view_hub_backpressure_drops_when_full() -> None:
    hub = ViewHub(maxsize=1)
    hub.subscribe("slow")
    assert hub.broadcast({"n": 1}) == 1
    assert hub.broadcast({"n": 2}) == 0  # queue full -> dropped, not blocked
    await hub.shutdown()
    assert hub.subscriber_count == 0


async def test_view_hub_requests_snapshot_resync_after_a_drop() -> None:
    hub = ViewHub(maxsize=1)
    queue = hub.subscribe("slow")
    assert hub.broadcast({"n": 1}) == 1
    assert hub.broadcast({"n": 2}) == 0
    assert (await queue.get())["n"] == 1

    # The first delivery after capacity returns is the resync instruction. The
    # dropped current increment is intentionally not replayed; fetchView() is the
    # authoritative recovery path.
    assert hub.broadcast({"n": 3}) == 0
    assert (await queue.get())["type"] == "view.resync"
    assert hub.broadcast({"n": 4}) == 1
    assert (await queue.get())["n"] == 4


# ── An empty hardware board must say why ────────────────────────────────────
#
# Every panel on the hardware lens gates on the data it renders, which is what lets a new
# peripheral appear with no template edit. The cost is that *no* data renders *no* panels:
# the board showed a bare "Hardware" heading over an empty page, which answers none of the
# three questions a person actually has -- is it off, is it broken, or is nothing plugged
# in. Each branch below names the next step, because only the message can tell them apart.


def _fleet_spec(inventory: dict, digest: dict | None = None) -> dict:
    import asyncio

    from leapflow.dashboard.intent import DashboardIntent
    from leapflow.dashboard.service import DashboardViewBuilder

    class _Provider:
        async def watches(self) -> list:
            return []

        async def findings(self, *, watch_id: str = "", limit: int = 50) -> list:
            if digest is None:
                return []
            return [{"domain": "hardware", "severity": "info", "payload": digest}]

        async def hardware_inventory(self) -> dict:
            return inventory

        async def hardware_device(self, device_id: str) -> dict:
            return {"ok": False, "code": "unknown_device"}

    builder = DashboardViewBuilder()
    return asyncio.run(builder.build(DashboardIntent(template="hardware"), _Provider()))


def _cards(spec: dict) -> list[tuple[str, str]]:
    """Return (title, body) for every Card that carries prose."""
    found: list[tuple[str, str]] = []

    def walk(nodes: list) -> None:
        for node in nodes:
            children = node.get("children") or []
            if node.get("type") == "Card":
                text = " ".join(
                    str((child.get("props") or {}).get("text", ""))
                    for child in children
                    if child.get("type") == "Markdown"
                )
                if text:
                    found.append((str((node.get("props") or {}).get("title", "")), text))
            walk(children)

    walk(spec.get("root") or [])
    return found


def _section_titles(spec: dict) -> list[str]:
    """Return every Section heading that survived its ``when`` gate."""
    titles: list[str] = []

    def walk(nodes: list) -> None:
        for node in nodes:
            if node.get("type") == "Section":
                title = str((node.get("props") or {}).get("title", ""))
                if title:
                    titles.append(title)
            walk(node.get("children") or [])

    walk(spec.get("root") or [])
    return titles


def test_a_disabled_hardware_subsystem_says_so_and_how_to_turn_it_on() -> None:
    spec = _fleet_spec({
        "ok": False, "code": "hardware_disabled",
        "error": "Hardware is disabled for this profile.",
    })

    cards = _cards(spec)
    assert cards, "a disabled subsystem rendered an empty page instead of an explanation"
    title, body = cards[0]
    assert "disabled" in title.lower()
    assert "hardware.enabled" in body, "the message must name the setting that changes it"
    assert "restart" in body.lower(), "hardware.* is restart-required and the message must say so"


def test_an_empty_bench_distinguishes_itself_from_a_broken_one() -> None:
    """Enabled with nothing attached is a different situation, and gets a different answer."""
    spec = _fleet_spec({"ok": True, "groups": [], "devices": [], "counts": {"devices": 0}})

    title, body = _cards(spec)[0]
    assert "no devices" in title.lower()
    assert "rescan" in body, "the next step for an empty bench is to scan again"
    assert "hardware.enabled" not in body, (
        "hardware is on here; telling the user to enable it would send them in a circle"
    )


def test_an_unreachable_subsystem_points_at_the_board_process() -> None:
    """The board is separately launched and long-lived, so its own age is a real cause."""
    spec = _fleet_spec({
        "ok": False, "code": "rpc_unavailable", "error": "This leapd build has no hardware RPC.",
    })

    title, body = _cards(spec)[0]
    assert "cannot reach" in title.lower()
    assert "This leapd build has no hardware RPC." in body, "the underlying error must survive"
    assert "leap board" in body


def test_a_bench_with_devices_gets_panels_and_no_notice() -> None:
    """The notice is for emptiness only: it must not sit above a page that has content."""
    spec = _fleet_spec({
        "ok": True,
        "counts": {"devices": 1, "channels": 2, "previewable": 1},
        "groups": [{"device_class": "camera", "devices": [{"device_id": "cam", "label": "Cam"}]}],
        "devices": [{"device_id": "cam"}],
    })

    assert _cards(spec) == [], "a populated bench must not be captioned as empty"
    titles = _section_titles(spec)
    assert "Attached devices" in titles


def test_the_fleet_renders_from_inventory_alone() -> None:
    """No synthetic mode flag: whatever data arrives, renders.

    This is the regression guard for the blank board. The panels used to gate on a ``fleet``
    key that only the newest builder supplied, so a board process serving fresh templates
    with older code produced a page with a title and nothing under it. Gating on the real
    data removes the whole class: an inventory with no digest still shows the devices.
    """
    spec = _fleet_spec({
        "ok": True,
        "counts": {"devices": 1, "channels": 2},
        "groups": [{"device_class": "camera", "devices": [{"device_id": "cam", "label": "Cam"}]}],
        "devices": [{"device_id": "cam"}],
    })

    assert "Attached devices" in _section_titles(spec)


def test_only_actionable_admission_notes_reach_the_board() -> None:
    """A V10 privacy warning is emitted per gated channel by design, not as a problem.

    Bound unfiltered, three cameras produced "Admission decisions: 3" under a heading that
    promises to explain why a device is not what it declared -- when nothing was demoted.
    """
    from leapflow.dashboard.service import _actionable_notes

    notes = _actionable_notes({"notes": [
        {"device_id": "cam", "rule": "V10", "outcome": "warning", "detail": "privacy"},
        {"device_id": "arm", "rule": "V4", "outcome": "demoted", "detail": "unverified"},
        {"device_id": "bad", "rule": "V2", "outcome": "rejected", "detail": "bad id"},
    ]})

    assert [n["outcome"] for n in notes] == ["demoted", "rejected"]
    assert _actionable_notes({}) == []


# ── A domain armed with more than one watch ──────────────────────────────────


def _evolution_provider(*, live_has_findings: bool = False) -> _FakeProvider:
    """Framework evolution as the daemon actually arms it: two watches, one domain.

    The polled watch carries the state snapshot; the event watch carries change and
    has produced nothing until something evolves. Ordered with the empty one first,
    which is the case that broke the page.
    """
    watches = [
        {
            "watch_id": "w-live",
            "domain": "framework_evolution",
            "name": "framework-evolution-live",
            "state": "armed",
            "run_count": 0,
        },
        {
            "watch_id": "w-poll",
            "domain": "framework_evolution",
            "name": "framework-evolution",
            "state": "armed",
            "run_count": 4,
        },
    ]
    findings = [
        {
            "watch_id": "w-poll",
            "domain": "framework_evolution",
            "ts": 100.0,
            "severity": "info",
            "payload": {"summary": {"active_plugins": 17, "tool_count": 55}},
        }
    ]
    if live_has_findings:
        findings.append({
            "watch_id": "w-live",
            "domain": "framework_evolution",
            "ts": 200.0,
            "severity": "notable",
            "payload": {"summary": {"active_plugins": 18, "tool_count": 58}},
        })
    return _FakeProvider(watches, findings)


def _build(provider: _FakeProvider, template: str = "evolution") -> dict:
    builder = DashboardViewBuilder(TemplateLibrary())
    return asyncio.run(builder.build(DashboardIntent(template=template), provider))


def test_evolution_view_overlays_the_event_projection_for_an_explicit_session():
    provider = _evolution_provider()
    provider._evolution_projection = {
        "summary": {"episode_count": 2, "by_action": {"absorb": 1}},
        "timeline": [{"title": "world_model → absorb", "summary": "repo.inspect"}],
        "episodes": [{"episode_id": "ep-1", "status": "committed"}],
        "mutation_matrix": [],
        "degraded": False,
    }
    builder = DashboardViewBuilder(TemplateLibrary())
    spec = asyncio.run(
        builder.build(DashboardIntent(template="evolution", session_id="session-a"), provider)
    )

    stats = {
        node["props"].get("label"): node["props"].get("value")
        for node in _flatten(spec)
        if node.get("type") == "Stat"
    }
    assert stats["Recent episodes"] == 2
    assert stats["Plugins"] == 17
    assert spec["meta"]["evolution_projection"]["session_id"] == "session-a"
    timeline = next(node for node in _flatten(spec) if node.get("type") == "Timeline")
    assert timeline["props"]["data"][0]["summary"] == "repo.inspect"


def test_a_second_watch_on_a_domain_cannot_blank_the_board():
    """The data existed under a sibling watch, and the page rendered em dashes.

    Selecting the first watch matching the domain and scoping the finding read to it
    meant an event-driven watch -- which has produced nothing until something
    evolves -- could shadow the polled watch that holds the snapshot.
    """
    spec = _build(_evolution_provider())

    stats = {
        (node.get("props") or {}).get("label"): (node.get("props") or {}).get("value")
        for node in _flatten(spec)
        if node.get("type") == "Stat"
    }
    # A whole-match ``{{ }}`` keeps the native type, so this is an int not a string.
    assert stats.get("Plugins") == 17, f"board rendered without its payload: {stats}"
    assert "empty" not in str(spec.get("data") or {})


def test_the_newest_finding_wins_regardless_of_which_watch_produced_it():
    """Two watches with data: newest, not first-listed."""
    spec = _build(_evolution_provider(live_has_findings=True))

    stats = {
        (node.get("props") or {}).get("label"): (node.get("props") or {}).get("value")
        for node in _flatten(spec)
        if node.get("type") == "Stat"
    }
    assert stats.get("Plugins") == 18


def test_an_unobserved_domain_explains_itself_instead_of_showing_dashes():
    """A board with no data must say why, and which of the three reasons it is."""
    provider = _FakeProvider(
        [{"watch_id": "w-poll", "domain": "framework_evolution", "state": "armed", "run_count": 0}],
        [],
    )
    spec = _build(provider)
    titles = [
        (node.get("props") or {}).get("title")
        for node in _flatten(spec)
        if node.get("type") == "Section"
    ]
    assert "Not yet observed" in titles
    # A watch exists but has not completed a cycle: waiting, not unscheduled.
    states = [
        (node.get("props") or {}).get("value")
        for node in _flatten(spec)
        if node.get("type") == "Stat" and (node.get("props") or {}).get("label") == "State"
    ]
    assert states == ["waiting"]


def test_no_watch_at_all_is_reported_as_unscheduled_not_waiting():
    """Nothing will ever arrive, which is a different next step from 'wait'."""
    spec = _build(_FakeProvider([], []))
    states = [
        (node.get("props") or {}).get("value")
        for node in _flatten(spec)
        if node.get("type") == "Stat" and (node.get("props") or {}).get("label") == "State"
    ]
    assert states == ["unscheduled"]


def test_a_ran_but_empty_domain_is_idle_rather_than_broken():
    """The producer ran and had nothing to say, which for this domain is legitimate."""
    provider = _FakeProvider(
        [{"watch_id": "w-poll", "domain": "framework_evolution", "state": "armed", "run_count": 9}],
        [],
    )
    spec = _build(provider)
    states = [
        (node.get("props") or {}).get("value")
        for node in _flatten(spec)
        if node.get("type") == "Stat" and (node.get("props") or {}).get("label") == "State"
    ]
    assert states == ["idle"]


def test_single_watch_domains_are_unaffected():
    """The resolver is shared with capability and hardware; one watch must behave as before."""
    provider = _FakeProvider(
        [{"watch_id": "w-cap", "domain": "capability_adaptation", "state": "armed", "run_count": 2}],
        [{
            "watch_id": "w-cap",
            "domain": "capability_adaptation",
            "ts": 10.0,
            "severity": "info",
            "payload": {"environment": {"fingerprint_id": "fp-1"}},
        }],
    )
    spec = _build(provider, template="capability")
    assert spec["root"], "capability board rendered nothing"


def test_runtime_hub_filters_before_queues_and_resync_bookkeeping() -> None:
    hub = ViewHub(maxsize=1)
    a = hub.subscribe("a", scope=("session-a", "run-a"))
    b = hub.subscribe("b", scope=("session-b", "run-b"))
    legacy = hub.subscribe("legacy")
    private = {"type": "runtime.snapshot", "payload": {"session_id": "session-a"}}
    assert hub.broadcast(private) == 0
    assert hub.broadcast(private, scope=("session-a", "run-a")) == 1
    assert a.qsize() == 1 and b.empty() and legacy.empty()
    hub.broadcast(private, scope=("session-a", "run-a"))
    assert hub._resync_required == {"a"}
    assert hub.broadcast({"type": "monitor.finding"}) == 1
    assert b.empty() and legacy.qsize() == 1
    assert a.get_nowait() == private
    hub.broadcast(private, scope=("session-a", "run-a"))
    assert a.get_nowait()["type"] == "view.resync"
    assert b.empty()
    hub.unsubscribe("a")
    assert "a" not in hub._scopes and "a" not in hub._resync_required


async def test_runtime_sampler_shares_demand_bounds_work_and_releases() -> None:
    from leapflow.dashboard.runtime import RuntimeSampler, RuntimeScope

    class Client:
        calls = 0
        pending = 0
        peak = 0

        async def hardware_runtime_snapshot(self, **params: Any) -> dict[str, Any]:
            self.calls += 1
            self.pending += 1
            self.peak = max(self.peak, self.pending)
            try:
                await asyncio.sleep(0.005)
                assert params["runtime_key"] == "private-key"
                return {"ok": True, "session_id": params["session_id"], "run_id": "run",
                        "sequence": self.calls, "generation": "g", "sources": []}
            finally:
                self.pending -= 1

    client, hub = Client(), ViewHub()
    sampler = RuntimeSampler(client, hub, interval=0.1, max_groups=1)
    scope = RuntimeScope("session", "/workspace", "private-key")
    first, second = await asyncio.gather(sampler.acquire(scope), sampler.acquire(scope))
    assert first == second and client.calls == 1 and client.peak == 1
    assert "private-key" not in repr(scope) and "private-key" not in repr(first)
    queue = hub.subscribe("viewer", scope=scope, maxsize=1)
    await asyncio.sleep(0.22)
    assert queue.qsize() == 1 and client.peak == 1
    await sampler.release(scope)
    assert len(sampler._groups) == 1
    await sampler.release(scope)
    calls = client.calls
    await asyncio.sleep(0.12)
    assert not sampler._groups and client.pending == 0 and client.calls == calls
    assert first["session_id"] == "session"  # releasing cannot erase a returned snapshot
    await sampler.close()


async def test_runtime_sampler_refuses_wrong_scope_and_supports_old_daemon() -> None:
    from leapflow.dashboard.runtime import RuntimeSampler, RuntimeScope

    class WrongClient:
        async def hardware_runtime_snapshot(self, **params: Any) -> dict[str, Any]:
            return {"ok": True, "session_id": "another-session", "run_id": "private-run"}

    scope = RuntimeScope("session", "/workspace", "key")
    sampler = RuntimeSampler(WrongClient(), ViewHub())
    reply = await sampler.acquire(scope)
    assert reply["code"] == "scope_denied" and "private-run" not in repr(reply)
    await sampler.release(scope)
    sampler = RuntimeSampler(object(), ViewHub())
    reply = await sampler.acquire(scope)
    assert reply["code"] == "rpc_unavailable" and reply["fidelity"] == "reduced"
    await sampler.release(scope)


def test_runtime_combined_media_budget_is_bounded_and_recovers_without_queueing() -> None:
    from leapflow.dashboard.runtime import MediaDeliveryBudget

    delivery = MediaDeliveryBudget(updated=0)
    total = 0
    for tick in range(1001):
        now = tick / 100
        # Four streams and two stills all spend the same observer delivery budget.
        for _ in range(6):
            if delivery.admit(100 * 1024, now=now):
                total += 100 * 1024
        assert total <= delivery.capacity + now * delivery.rate
        assert 0 <= delivery.credit <= delivery.capacity
    assert not delivery.admit(delivery.capacity + 1, now=11)
    assert not delivery.admit(-1, now=11)
    assert delivery.admit(100 * 1024, now=12)
    assert delivery.credit < delivery.capacity


def test_runtime_delivery_pressure_degrades_and_recovers_gradually() -> None:
    from leapflow.dashboard.runtime import DeliveryPressure

    delivery = DeliveryPressure(interval=.5, confirm_samples=4, recovery_s=30)
    for tick in range(3):
        delivery.observe(now=tick, request_s=.6, lag_s=0, failed=False)
    assert delivery.fidelity == "balanced"
    delivery.observe(now=3, request_s=.6, lag_s=0, failed=False)
    assert delivery.fidelity == "economy" and delivery.cadence == 1
    for tick in range(4, 8):
        delivery.observe(now=tick, request_s=.01, lag_s=.7, failed=False)
    assert delivery.fidelity == "last" and delivery.cadence == 2
    delivery.observe(now=8, request_s=.01, lag_s=0, failed=False)
    delivery.observe(now=37, request_s=.01, lag_s=0, failed=False)
    assert delivery.fidelity == "last"
    delivery.observe(now=38, request_s=.01, lag_s=0, failed=False)
    assert delivery.fidelity == "economy"
    delivery.observe(now=67, request_s=.01, lag_s=0, failed=False)
    assert delivery.fidelity == "economy"
    delivery.observe(now=68, request_s=.01, lag_s=0, failed=False)
    assert delivery.fidelity == "balanced"
    # An isolated miss must reset recovery, not immediately change task state.
    delivery.observe(now=69, request_s=.01, lag_s=0, failed=True)
    assert delivery.fidelity == "balanced" and delivery.headroom_since is None


async def test_runtime_sampler_fits_daemon_payload_and_stops_pinned_run_retry() -> None:
    import json
    from leapflow.dashboard.runtime import RuntimeSampler, RuntimeScope

    class Client:
        calls = 0
        changed = False

        async def hardware_runtime_snapshot(self, **params: Any) -> dict[str, Any]:
            self.calls += 1
            if self.changed:
                return {"ok": False, "code": "run_changed", "session_id": "session", "run_id": "next",
                        "error": "The selected run ended. Reopen /board runtime from this session."}
            return {"ok": True, "session_id": "session", "run_id": "run", "generation": "g", "sequence": 1,
                    "sources": [{"source": "scalar", "value": 1}],
                    "references": [{"source": "scalar", "basis": "e" * 500} for _ in range(64)],
                    "statistics": {"counts": {"completed": 1}}}

    client, hub = Client(), ViewHub()
    sampler = RuntimeSampler(client, hub, interval=.1)
    scope = RuntimeScope("session", "/workspace", "key", "run")
    try:
        reply = await sampler.acquire(scope)
        assert reply["ok"] and reply["sources"] and reply["statistics"]["counts"]["completed"] == 1
        assert reply["resync"] and len(reply["references"]) < 64
        assert len(json.dumps({"type": "runtime.snapshot", "payload": reply}).encode()) <= 32 * 1024
        client.changed = True
        async with asyncio.timeout(2):
            await sampler._groups[scope].task
        assert sampler._groups[scope].latest["code"] == "run_changed"
        assert "Reopen /board runtime" in sampler._groups[scope].latest["error"]
        calls = client.calls
        await asyncio.sleep(.2)
        assert client.calls == calls
    finally:
        await sampler.release(scope)


async def test_runtime_view_never_invokes_an_analysis_provider() -> None:
    builder = DashboardViewBuilder(TemplateLibrary())
    spec = await builder.build(DashboardIntent(template="runtime"), object())
    assert spec["title"] == "Task runtime"
    custom = next(n for n in _flatten(spec) if n["type"] == "Custom")
    assert custom["props"]["data"]["code"] == "scope_required"


async def test_runtime_legacy_panels_are_readonly_and_keep_reduced_navigation() -> None:
    class LegacyProvider:
        calls: list[str] = []

        async def hardware_inventory(self) -> dict:
            self.calls.append("inventory")
            return {"ok": True, "groups": [{"device_class": "camera", "devices": [
                {"device_id": "cam", "label": "Camera", "media": 1, "preview_channel": "rgb"}]}]}

        async def hardware_device(self, device_id: str) -> dict:
            self.calls.append(device_id)
            return {"ok": True, "device": {"device_id": device_id},
                    "channels": [{"channel_id": "temperature", "value": 23, "unit": "°C"}],
                    "traces": [{"label": "temperature", "points": [{"x": 1, "y": 23}]}],
                    "previews": [{"channel_id": "rgb"}], "controls": [{"channel_id": "power"}]}

    provider = LegacyProvider()
    builder = DashboardViewBuilder()
    spec = await builder.runtime_fallback_view(provider, device_id="cam")
    assert provider.calls == ["inventory", "cam"]
    assert spec["meta"]["runtime_fidelity"] == "reduced"
    assert spec["meta"]["active_template"] == "runtime"
    assert "do not establish use by the selected task" in repr(spec)
    nodes = _flatten(spec)
    assert {"Table", "Sparkline"}.issubset({node["type"] for node in nodes})
    assert not {"MediaPreview", "Form", "HardwareControl"}.intersection(node["type"] for node in nodes)
    buttons = [button for node in nodes for button in (node.get("props") or {}).get("row_buttons", [])]
    assert buttons and all(button["params"]["template"] == "runtime" for button in buttons)
    assert all("channel" not in button.get("param_from_row", {}) for button in buttons)
