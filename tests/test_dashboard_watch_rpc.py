# Copyright (c) Alibaba, Inc. and its affiliates.
"""Hermetic tests for the watch RPC surface and the /board command handler.

No network, no LLM, no full Context: the daemon service and slash handler are
exercised with an in-memory MonitorManager and a fake producer.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from leapflow.cli.commands.slash_handlers import command_execute
from leapflow.daemon.service import RuntimeLeapService
from leapflow.monitor import Finding, MonitorManager, ProducerRegistry, Severity, WatchSpec
from leapflow.monitor.types import ProducerContext
from leapflow.storage.connection import LocalConnectionHolder


class _DemoProducer:
    @property
    def domain(self) -> str:
        return "demo"

    async def observe(self, ctx: ProducerContext) -> list[Finding]:
        # Unsolicited presentation defaults to the critical floor; alert-level
        # evidence stays persisted and inspectable on the board.
        return [Finding(watch_id="", domain="demo", title="hit", severity=Severity.CRITICAL, dedup_key="d1")]


def _manager(tmp_path: Path, emit=None) -> MonitorManager:
    producers = ProducerRegistry()
    producers.register(_DemoProducer())
    return MonitorManager(
        holder=LocalConnectionHolder(tmp_path / "leap.duckdb"),
        producers=producers,
        emit=emit,
    )


# -- Service-level watch RPCs (transport for the monitor subsystem) -----------


async def test_service_watch_rpc_roundtrip(tmp_path: Path) -> None:
    emitted: list[tuple[str, dict]] = []
    service = RuntimeLeapService(SimpleNamespace())
    service._monitors = _manager(tmp_path, emit=lambda et, p: emitted.append((et, p)))

    view = await service.watch_arm({"name": "D", "domain": "demo", "sensitivity": "notable"})
    watch_id = view["watch_id"]
    assert service.has_active_watches() is True

    assert len(await service.watch_list()) == 1
    assert (await service.watch_get(watch_id))["domain"] == "demo"
    assert (await service.watch_get(watch_id))["client_coupled"] is False

    result = await service.watch_refresh(watch_id)
    assert result["ok"] is True and result["findings"] == 1
    # Presentation is bounded and coalesced: the notice is emitted on flush, not
    # inside the refresh RPC.
    await service._monitors.delivery.flush()
    assert any(et == "monitor.finding" for et, _ in emitted)
    assert len(await service.watch_findings(watch_id)) == 1

    assert (await service.watch_pause(watch_id))["state"] == "suspended"
    assert service.has_active_watches() is False
    assert (await service.watch_resume(watch_id))["state"] == "armed"
    assert (await service.watch_mute(watch_id, muted=True))["muted"] is True
    assert (await service.watch_stop(watch_id))["state"] == "done"


async def test_service_watch_summary_separates_keepalive_watches(tmp_path: Path) -> None:
    service = RuntimeLeapService(SimpleNamespace())
    service._monitors = _manager(tmp_path)

    await service.watch_arm({"name": "Session", "domain": "demo", "client_coupled": True})
    await service.watch_arm({"name": "Market", "domain": "demo"})
    summary = await service._watch_runtime_summary()

    assert summary["active"] == 2
    assert summary["client_coupled_active"] == 1
    assert summary["standalone_active"] == 1
    assert summary["active_samples"][0]["state"] == "armed"


async def test_service_watch_unavailable_is_graceful() -> None:
    service = RuntimeLeapService(SimpleNamespace())
    # No monitor runtime attached (scheduler disabled).
    assert service.has_active_watches() is False
    assert await service.watch_list() == []
    assert await service.watch_findings() == []


async def test_schedule_watch_once_runs_in_background(tmp_path: Path) -> None:
    """schedule_watch_once must not block the caller yet still produce findings."""
    manager = _manager(tmp_path)
    view = await manager.arm_watch(WatchSpec(name="D", domain="demo", sensitivity="notable"))

    manager.schedule_watch_once(view.watch_id, force=True)

    tasks = list(manager._background_tasks)
    assert len(tasks) == 1  # scheduled, not awaited inline
    assert manager.finding_store.count(watch_id=view.watch_id) == 0  # not run yet
    await asyncio.gather(*tasks)
    assert manager.finding_store.count(watch_id=view.watch_id) >= 1


# -- /board command: one target (current session), template = view lens -------


async def test_board_bare_opens_session_with_default_template(tmp_path: Path) -> None:
    """Bare /board analyzes the current session with the generic default and
    schedules the (LLM-backed) analysis in the background."""
    manager = _manager(tmp_path)
    ctx = SimpleNamespace(monitors=manager, settings=None, engine=None)

    payload = await command_execute(ctx, "board", "")

    assert payload["view"] == "dashboard" and payload["mode"] == "open"
    assert payload["template"] == "generic"
    assert payload.get("watch_id")  # session watch armed on demand
    assert len(manager._background_tasks) == 1  # analysis deferred, RPC returns fast
    await asyncio.gather(*list(manager._background_tasks))


async def test_board_named_template_opens_session_with_lens(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    ctx = SimpleNamespace(monitors=manager, settings=None, engine=None)

    payload = await command_execute(ctx, "board", "finance")

    assert payload["mode"] == "open"
    assert payload["template"] == "finance"
    assert "note" not in payload  # finance is a real builtin lens
    await asyncio.gather(*list(manager._background_tasks))


async def test_board_unknown_command_is_rejected(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    ctx = SimpleNamespace(monitors=manager, settings=None, engine=None)

    payload = await command_execute(ctx, "board", "nope")

    assert payload["ok"] is False
    assert "nope" in payload["message"] and "Unknown board command" in payload["message"]
    # A rejected command must not arm a session watch (no silent side effect).
    assert not manager._background_tasks


async def test_board_status_and_templates_are_discoverable(tmp_path: Path) -> None:
    ctx = SimpleNamespace(monitors=_manager(tmp_path), settings=None, engine=None)

    status_payload = await command_execute(ctx, "board status", "")
    assert status_payload["mode"] == "status"
    assert "generic" in status_payload["templates"]
    assert status_payload["default"] == "generic"
    assert isinstance(status_payload["watches"], list)
    assert isinstance(status_payload["findings"], list)

    templates = await command_execute(ctx, "board templates", "")
    assert templates["mode"] == "templates"
    names = {t["name"] for t in templates["templates"]}
    # Only visible (non-hidden) templates are listed.
    assert {"generic", "runtime", "hardware", "capability", "evolution"}.issubset(names)
    assert not {"signals", "subagents"}.intersection(names)
    assert "finance" not in names
    assert "research" not in names
    assert "sentiment" not in names


async def test_board_status_reports_none_without_a_configured_settings(tmp_path: Path) -> None:
    # No settings -> no dashboard-server discovery is possible; 'server' must
    # be a graceful None, never an error, never a missing key.
    ctx = SimpleNamespace(monitors=_manager(tmp_path), settings=None, engine=None)

    status_payload = await command_execute(ctx, "board status", "")

    assert status_payload["server"] is None


async def test_board_status_surfaces_running_dashboard_server_staleness(
    tmp_path: Path, monkeypatch
) -> None:
    """/board status must warn when the *separate* LeapBoard web server process
    (not the daemon itself) predates the current source tree — the exact class
    of bug a developer cannot otherwise detect from the terminal.
    """
    from leapflow.dashboard import launcher

    settings = SimpleNamespace(runtime_dir=tmp_path)
    launcher.write_state(settings, {"bind": "127.0.0.1", "port": 8766, "token": "tok", "pid": 999})
    monkeypatch.setattr(
        launcher, "fetch_server_info",
        lambda bind, port, token: {"build": {"pid": 999, "commit": "abc"}, "stale": True},
    )
    ctx = SimpleNamespace(monitors=_manager(tmp_path), settings=settings, engine=None)

    status_payload = await command_execute(ctx, "board status", "")

    assert status_payload["server"] == {"build": {"pid": 999, "commit": "abc"}, "stale": True}


async def test_board_refresh_reanalyzes_session(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    ctx = SimpleNamespace(monitors=manager, settings=None, engine=None)

    refreshed = await command_execute(ctx, "board refresh", "")
    assert refreshed["mode"] == "control"
    assert refreshed["action"] == "refresh" and refreshed["ok"] is True
    await asyncio.gather(*list(manager._background_tasks))


async def test_board_control_requires_monitor_runtime() -> None:
    ctx = SimpleNamespace(monitors=None, settings=None, engine=None)
    disabled = await command_execute(ctx, "board refresh", "")
    assert disabled["ok"] is False
    assert "unavailable" in disabled["message"].lower()


async def test_board_stop_defaults_to_current_session(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    ctx = SimpleNamespace(monitors=manager, settings=None, engine=None)
    session = await manager.arm_watch(WatchSpec(name="Session", domain="session", client_coupled=True))

    stopped = await command_execute(ctx, "board stop", "")

    assert stopped["ok"] is True and stopped["action"] == "stop"
    assert stopped["watch"]["watch_id"] == session.watch_id
    assert {w.watch_id: w.state for w in manager.list_watches()}[session.watch_id] == "done"


async def test_board_stop_by_id_targets_that_watch(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    ctx = SimpleNamespace(monitors=manager, settings=None, engine=None)
    view = await manager.arm_watch(WatchSpec(name="Market", domain="demo"))

    # Prefix id, exactly as /board status renders it.
    stopped = await command_execute(ctx, "board stop", view.watch_id[:8])

    assert stopped["ok"] is True and stopped["action"] == "stop"
    assert stopped["watch"]["watch_id"] == view.watch_id
    assert {w.watch_id: w.state for w in manager.list_watches()}[view.watch_id] == "done"


async def test_board_stop_unknown_id_is_rejected(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    ctx = SimpleNamespace(monitors=manager, settings=None, engine=None)

    result = await command_execute(ctx, "board stop", "does-not-exist")

    assert result["ok"] is False and "does-not-exist" in result["message"]


async def test_board_stop_without_session_reports_nothing_to_stop(tmp_path: Path) -> None:
    ctx = SimpleNamespace(monitors=_manager(tmp_path), settings=None, engine=None)

    result = await command_execute(ctx, "board stop", "")

    assert result["ok"] is False and "No active session board" in result["message"]


async def test_board_opens_without_monitor_runtime() -> None:
    """Bare /board and /board <template> open the web board even with no local
    monitor runtime (the in-process fallback), never leaking back to chat."""
    ctx = SimpleNamespace(monitors=None, settings=None, engine=None)
    for args in ("", "finance"):
        payload = await command_execute(ctx, "board", args)
        assert payload["ok"] is True, args
        assert payload["view"] == "dashboard"
        assert payload["mode"] == "open"


def test_build_view_url_carries_template() -> None:
    from leapflow.dashboard import launcher

    assert (
        launcher.build_view_url("127.0.0.1", 8765, "tok", template="finance")
        == "http://127.0.0.1:8765/?token=tok&template=finance"
    )
    # Default view needs no template query param.
    assert launcher.build_view_url("127.0.0.1", 8765, "tok") == "http://127.0.0.1:8765/?token=tok"


def _templates_ctx(templates_dir: Path) -> SimpleNamespace:
    layout = SimpleNamespace(dashboard=SimpleNamespace(templates_dir=templates_dir))
    return SimpleNamespace(monitors=None, engine=None,
                           settings=SimpleNamespace(profile_layout=layout))


_VALID_TEMPLATE = (
    "template: crypto\n"
    "title: '{{ title }}'\n"
    "layout:\n"
    "  - type: Page\n"
    "    props:\n"
    "      title: '{{ title }}'\n"
    "    children:\n"
    "      - type: StoryPanel\n"
    "        props:\n"
    "          title: Narrative\n"
    "          text: '{{ analysis.story }}'\n"
)


async def test_board_templates_add_list_remove_flow(tmp_path: Path) -> None:
    """A user points at any local YAML; it validates, installs into the profile
    templates dir, becomes discoverable, and is removable."""
    tpl_dir = tmp_path / "tpl"
    ctx = _templates_ctx(tpl_dir)
    src = tmp_path / "crypto.yaml"
    src.write_text(_VALID_TEMPLATE, encoding="utf-8")

    added = await command_execute(ctx, "board templates", f"add {src}")
    assert added["ok"] is True and added["template"] == "crypto"
    assert (tpl_dir / "crypto.yaml").exists()  # installed into the managed dir

    listed = await command_execute(ctx, "board templates", "")
    entry = next(t for t in listed["templates"] if t["name"] == "crypto")
    assert entry["source"] == "user"

    # The freshly added lens is immediately openable.
    opened = await command_execute(ctx, "board", "crypto")
    assert opened["mode"] == "open" and opened["template"] == "crypto" and "note" not in opened

    removed = await command_execute(ctx, "board templates", "remove crypto")
    assert removed["ok"] is True
    assert not (tpl_dir / "crypto.yaml").exists()


async def test_board_templates_add_rejects_invalid_and_reserved(tmp_path: Path) -> None:
    ctx = _templates_ctx(tmp_path / "tpl")

    bad = tmp_path / "bad.yaml"
    bad.write_text("just a string, not a template mapping", encoding="utf-8")
    invalid = await command_execute(ctx, "board templates", f"add {bad}")
    assert invalid["ok"] is False

    reserved = await command_execute(ctx, "board templates", f"add {bad} --name refresh")
    assert reserved["ok"] is False and "reserved" in reserved["message"].lower()


async def test_board_templates_cannot_remove_builtin(tmp_path: Path) -> None:
    ctx = _templates_ctx(tmp_path / "tpl")
    result = await command_execute(ctx, "board templates", "remove generic")
    assert result["ok"] is False and "builtin" in result["message"].lower()


class _CaptureConsole:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.printed: list[object] = []

    def system(self, message: str) -> None:
        self.lines.append(str(message))

    def success(self, message: str) -> None:
        self.lines.append(str(message))

    def warning(self, message: str) -> None:
        self.lines.append(str(message))

    def print(self, obj: object) -> None:
        self.printed.append(obj)


def test_render_dashboard_payload_covers_new_modes() -> None:
    """The TUI renderer must produce readable output for every new board mode
    (regression guard: payload-only tests missed the stale renderer)."""
    from leapflow.cli.commands.slash_handlers import render_command_payload

    status = _CaptureConsole()
    render_command_payload(status, {
        "ok": True, "view": "dashboard", "mode": "status",
        "templates": ["generic", "finance"], "default": "generic",
        "watches": [{"watch_id": "abc12345", "name": "Session", "domain": "session",
                     "state": "armed", "run_count": 2, "finding_count": 1, "last_run_at": 0}],
        "findings": [{"ts": 0, "severity": "notable", "title": "Spike detected", "summary": "x"}],
    })
    assert any("generic" in line and "finance" in line for line in status.lines)  # templates line
    assert len(status.printed) == 1  # watches table
    headers = [str(c.header) for c in status.printed[0].columns]
    assert "muted" not in headers  # muted column removed
    assert headers[-1] == "url"  # copyable board url added after 'last run'
    assert any("Spike detected" in line for line in status.lines)  # findings detail

    control = _CaptureConsole()
    render_command_payload(control, {
        "ok": True, "view": "dashboard", "mode": "control", "action": "refresh",
        "message": "Re-analyzing the current session; the board updates when it completes.",
    })
    assert any("Re-analyzing" in line for line in control.lines)

    listing = _CaptureConsole()
    render_command_payload(listing, {
        "ok": True, "view": "dashboard", "mode": "templates",
        "templates": [{"name": "generic", "source": "builtin", "title": "Session analysis"}],
    })
    assert len(listing.printed) == 1  # rendered as a table

    added = _CaptureConsole()
    render_command_payload(added, {
        "ok": True, "view": "dashboard", "mode": "templates", "action": "add",
        "message": "Registered template 'crypto'.",
    })
    assert any("crypto" in line for line in added.lines)

    failed = _CaptureConsole()
    render_command_payload(failed, {"ok": False, "message": "Could not add template: bad"})
    assert any("Could not add" in line for line in failed.lines)


def test_render_board_status_warns_when_web_server_is_stale() -> None:
    from leapflow.cli.commands.slash_handlers import render_command_payload

    stale = _CaptureConsole()
    render_command_payload(stale, {
        "ok": True, "view": "dashboard", "mode": "status",
        "templates": ["generic"], "default": "generic", "watches": [], "findings": [],
        "server": {"build": {"pid": 4242, "commit": "abc123"}, "stale": True},
    })
    assert any("4242" in line and "leap board stop" in line for line in stale.lines)

    fresh = _CaptureConsole()
    render_command_payload(fresh, {
        "ok": True, "view": "dashboard", "mode": "status",
        "templates": ["generic"], "default": "generic", "watches": [], "findings": [],
        "server": {"build": {"pid": 4242, "commit": "abc123"}, "stale": False},
    })
    assert any("up to date" in line for line in fresh.lines)

    # No dashboard server currently running (or verdict unknown): render nothing.
    silent = _CaptureConsole()
    render_command_payload(silent, {
        "ok": True, "view": "dashboard", "mode": "status",
        "templates": ["generic"], "default": "generic", "watches": [], "findings": [],
        "server": None,
    })
    assert not any("stale" in line.lower() or "up to date" in line for line in silent.lines)
