# Copyright (c) Alibaba, Inc. and its affiliates.
"""Signal admission through the real monitor bridge, notifications and metrics.

Path variants and cooldown boundaries remain local; transport-level signal
journeys are covered by the daemon layer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from leapflow.daemon.monitor_coordinator import MonitorCoordinator
from leapflow.domain.events import SystemEvent
from leapflow.monitor.event_bridge import EventBridge
from leapflow.monitor.signal_metrics import SignalMetricsCollector
from leapflow.monitor.signal_noise import SignalNoiseConfig, SignalNoiseGate
from leapflow.scheduler.triggers.event import EventTrigger

pytestmark = pytest.mark.component


def _event(event_type: str, source: str) -> SystemEvent:
    return SystemEvent(
        event_type=event_type, source=source, payload={"path": source}, timestamp=time.time()
    )


@dataclass
class _Notifications:
    events: list[tuple[str, dict]]

    def emit(self, notification) -> None:
        self.events.append((notification.event_type, notification.payload))


def test_admitted_signals_reach_bridge_stream_and_notifications() -> None:
    coordinator = MonitorCoordinator()
    coordinator._signal_noise_gate = SignalNoiseGate(
        SignalNoiseConfig(workspace_root="/repo", same_source_cooldown_s=0.0)
    )
    notifications = _Notifications([])
    bridge = EventBridge()
    file_trigger = EventTrigger(event_pattern="fs.*")
    gateway_trigger = EventTrigger(event_pattern="gateway.*")
    bridge.register("files", file_trigger)
    bridge.register("gateway", gateway_trigger)
    subscriber = coordinator._make_monitor_signal_subscriber(bridge.on_event, notifications)
    subscriber(_event("fs.change", "/cache/state.vscdb-shm"))
    assert not file_trigger.is_triggered and notifications.events == []
    clean = _event("fs.change", "/repo/src/app.py")
    gateway = _event("gateway.signal", "lark")
    subscriber(clean)
    subscriber(gateway)
    assert file_trigger.is_triggered and gateway_trigger.is_triggered
    expected = [
        {"event_type": event.event_type, "source": event.source, "ts": event.timestamp}
        for event in (clean, gateway)
    ]
    assert coordinator.get_signal_stream() == expected
    assert notifications.events == [("signal.stream", payload) for payload in expected]
    stats = coordinator.signal_noise_stats
    assert (stats["seen"], stats["passed"], stats["suppressed"]) == (3, 2, 1)


def test_path_filtering_preserves_platform_variants_and_opt_outs() -> None:
    cases = (
        ("/repo", "/repo/src/main.py", True, ""),
        ("/repo", "/cache/state.vscdb-shm", False, "transient_suffix"),
        ("/repo", "/repo/.git/index.lock", False, "transient_suffix"),
        ("C:/repo", r"C:\repo\.cache\state.db", False, "path_fragment"),
        ("C:/repo", "C:/repo/node_modules/pkg/index.js", False, "noisy_dir"),
        (r"C:\repo", "C:/repo/src/main.py", True, ""),
        ("/repo", "/other-project/src/main.py", False, "outside_workspace"),
    )
    for workspace, source, passed, reason in cases:
        gate = SignalNoiseGate(
            SignalNoiseConfig(workspace_root=workspace, same_source_cooldown_s=0.0)
        )
        assert gate.should_pass(_event("fs.change", source)) is passed, source
        assert gate.stats["passed"] == int(passed), source
        assert gate.stats["suppressed"] == int(not passed), source
        assert gate.stats["by_reason"] == ({reason: 1} if reason else {}), source
        if not passed:
            assert gate.stats["by_family"] == {"fs": 1}, source
    outside = _event("fs.change", "/other-project/src/main.py")
    allowed = SignalNoiseGate(
        SignalNoiseConfig(workspace_root="/repo", allow_fs_outside_workspace=True)
    )
    assert allowed.should_pass(outside) and allowed.stats["suppressed"] == 0
    disabled = SignalNoiseGate(SignalNoiseConfig(enabled=False, workspace_root="/repo"))
    assert disabled.should_pass(_event("fs.change", "/cache/noise.log"))
    assert disabled.stats["passed"] == 1 and disabled.stats["suppressed"] == 0
    gate = SignalNoiseGate(SignalNoiseConfig(workspace_root="/repo"))
    for event_type, source in (
        ("gateway.signal", "lark"),
        ("ui.action", "keyboard"),
        ("clipboard.change", "system.clipboard"),
    ):
        assert gate.should_pass(_event(event_type, source)), event_type
    assert gate.stats["passed"] == 3 and gate.stats["suppressed"] == 0


def test_burst_suppression_expires_and_metrics_report_the_same_evidence() -> None:
    gate = SignalNoiseGate(SignalNoiseConfig(workspace_root="/repo", same_source_cooldown_s=2.0))
    event = _event("fs.change", "/repo/src/main.py")
    with patch("leapflow.monitor.signal_noise.time.monotonic", return_value=100.0) as clock:
        assert gate.should_pass(event)
        clock.return_value = 101.0
        assert not gate.should_pass(event)
        clock.return_value = 103.1
        assert gate.should_pass(event)
    assert not gate.should_pass(_event("fs.change", "/cache/kanban.db-shm"))
    snapshot = SignalMetricsCollector().collect(signal_noise_gate=gate)
    assert (
        snapshot.signal_noise_seen,
        snapshot.signal_noise_passed,
        snapshot.signal_noise_suppressed,
    ) == (4, 2, 2)
    assert snapshot.signal_noise_by_reason == {"same_source_burst": 1, "transient_suffix": 1}
    assert snapshot.signal_noise_by_family == {"fs": 2}


def test_settings_control_the_signal_admission_policy() -> None:
    settings = SimpleNamespace(
        workspace_root="/work",
        signal_noise_gate_enabled=False,
        signal_noise_same_source_cooldown_s=0.5,
        signal_noise_allow_fs_outside_workspace=True,
        signal_noise_path_fragments=("/custom/noise/",),
        signal_noise_dir_names=("Generated",),
        signal_noise_suffixes=(".cachefile",),
    )
    config = SignalNoiseConfig.from_settings(settings)
    assert not config.enabled and config.workspace_root == "/work"
    assert config.same_source_cooldown_s == 0.5 and config.allow_fs_outside_workspace
    assert config.path_fragments == ("/custom/noise/",) and config.dir_names == ("Generated",)
    assert config.suffixes == (".cachefile",)
    gate = SignalNoiseGate(config)
    assert gate.should_pass(_event("fs.change", "/custom/noise/state.cachefile"))
