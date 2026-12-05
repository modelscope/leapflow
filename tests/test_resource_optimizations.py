# Copyright (c) Alibaba, Inc. and its affiliates.
"""Resource bounds and hot-path regressions, without live hardware or providers."""

from __future__ import annotations

import asyncio
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import duckdb
import pytest

from leapflow.cache.manager import CacheManager
from leapflow.hardware.context import Channel, Envelope, HardwareContext
from leapflow.hardware.raw_segment_index import RawSegmentIndex
from leapflow.hardware.stream import EventKind, HardwareEventDetector
from leapflow.hardware.transport import Reading
from leapflow.layout import build_layout
from leapflow.memory.providers.working import WorkingMemoryProvider
from leapflow.monitor.finding_store import FindingRetention, FindingStore
from leapflow.monitor.types import Finding
from leapflow.storage import duckdb_connect
from leapflow.storage.duckdb_connect import connect, resource_config
from leapflow.storage.write_buffer import execute_with_retry, transaction_with_retry


def test_duckdb_caps_and_config_catalog(tmp_path, monkeypatch):
    from conftest import make_settings
    from leapflow.config_service import ConfigService

    monkeypatch.setattr(duckdb_connect, "_configured", None)
    monkeypatch.setenv("LEAPFLOW_DB_MEMORY_LIMIT", "256MB")
    monkeypatch.setenv("LEAPFLOW_DB_THREADS", "2")
    assert resource_config() == {"memory_limit": "256MB", "threads": 2}
    assert resource_config(threads=1)["threads"] == 1
    with connect(tmp_path / "bounded.duckdb") as con:
        assert con.execute("SELECT current_setting('threads')").fetchone()[0] == 2
        assert con.execute("SELECT current_setting('memory_limit')").fetchone()[0] == "244.1 MiB"
    service = ConfigService(make_settings(str(tmp_path)))
    for key in ("db.memory_limit", "db.threads", "hardware.raw_quota_mb",
                "monitor.findings_max_age_s", "monitor.findings_max_per_watch"):
        assert key in service.writable_keys()
        assert service.describe(key).hot_reload == "restart-required"
        assert "restart" in service.describe(key).description.lower()


def test_durable_settings_caps_reach_connections_without_environment(tmp_path, monkeypatch):
    from dataclasses import replace

    from conftest import make_settings
    from leapflow.cli.context import Context

    monkeypatch.setattr(duckdb_connect, "_configured", None)
    monkeypatch.delenv("LEAPFLOW_DB_MEMORY_LIMIT", raising=False)
    monkeypatch.delenv("LEAPFLOW_DB_THREADS", raising=False)
    settings = replace(make_settings(str(tmp_path)), db_memory_limit="256MB", db_threads=2)
    Context(settings, mock_host=True)
    assert resource_config() == {"memory_limit": "256MB", "threads": 2}
    with connect(tmp_path / "settings.duckdb") as con:
        assert con.execute("SELECT current_setting('threads')").fetchone()[0] == 2


def test_mvcc_conflict_retries_but_permanent_failure_does_not():
    con = Mock()
    con.execute.side_effect = [duckdb.TransactionException("Conflict on update!"), None]
    execute_with_retry(con, "UPDATE armed_tasks SET next_due_at = 1", retries=2, jitter_ms=(0, 0))
    assert con.execute.call_count == 2
    con.execute.reset_mock()
    con.execute.side_effect = duckdb.ConstraintException("not a transient conflict")
    with pytest.raises(duckdb.ConstraintException):
        execute_with_retry(con, "UPDATE armed_tasks SET next_due_at = 1", jitter_ms=(0, 0))
    assert con.execute.call_count == 1


@pytest.mark.parametrize("converges", [True, False])
def test_idempotent_conflict_predicate_uses_existing_bounded_write_budget(converges):
    con = Mock()
    conflict = duckdb.ConstraintException('Duplicate key "id: invocation:one" violates primary key constraint')
    con.execute.side_effect = [conflict, None] if converges else conflict
    def predicate(exc):
        return exc is conflict

    if converges:
        execute_with_retry(con, "INSERT INTO terminal VALUES (?) ON CONFLICT DO NOTHING", ["one"],
            retries=2, jitter_ms=(0, 0), retry_if=predicate)
    else:
        with pytest.raises(duckdb.ConstraintException) as error:
            execute_with_retry(con, "INSERT INTO terminal VALUES (?) ON CONFLICT DO NOTHING", ["one"],
                retries=2, jitter_ms=(0, 0), retry_if=predicate)
        assert error.value is conflict
    assert con.execute.call_count == 2
    assert all(call.args[1] == ["one"] for call in con.execute.call_args_list)


def test_mvcc_transaction_rolls_back_before_retry():
    con = Mock()
    operation = Mock(side_effect=[duckdb.TransactionException("Conflict on update!"), None])
    transaction_with_retry(con, operation, retries=2, jitter_ms=(0, 0))
    assert [call.args[0] for call in con.execute.call_args_list] == [
        "BEGIN TRANSACTION", "ROLLBACK", "BEGIN TRANSACTION", "COMMIT",
    ]


def test_checkpoint_is_atomic_monotonic_and_survives_retention(tmp_path, monkeypatch):
    store = FindingStore(tmp_path / "findings.duckdb")
    try:
        for watch in ("a", "b"):
            for stamp in (1.0, 90.0, 95.0, 99.0):
                store.save(Finding(watch_id=watch, domain="hardware", title="sample", ts=stamp,
                                   payload={"notification": {"key": watch, "stamp": stamp}}))
        store.save(Finding(watch_id="a", domain="hardware", title="late", ts=2.0,
                           payload={"notification": {"key": "a", "stamp": 2.0}}))
        assert store.latest_notification_checkpoints("hardware")["a"]["stamp"] == 99.0
        assert store.prune(FindingRetention(max_age_s=20.0, max_per_watch=2), now=100.0) == 5
        assert store.count(watch_id="a") == store.count(watch_id="b") == 2
        before = store.notification_revision
        original = store._save

        def fail_after_insert(con, finding):
            original(con, finding)
            raise RuntimeError("injected failure before commit")

        monkeypatch.setattr(store, "_save", fail_after_insert)
        with pytest.raises(RuntimeError):
            store.save(Finding(watch_id="a", domain="hardware", title="failed", ts=101.0,
                               payload={"notification": {"key": "a", "stamp": 101.0}}))
        assert store.notification_revision == before
        assert store.count() == 4
        assert store.latest_notification_checkpoints("hardware")["a"]["stamp"] == 99.0
    finally:
        store.close()


def test_complete_snapshot_survives_dedup_partial_burst_and_retention(tmp_path):
    from leapflow.monitor.manager import _MonitorExecutor

    store = FindingStore(tmp_path / "burst.duckdb")
    try:
        store.save(Finding(finding_id="complete", watch_id="w", domain="hardware",
                           title="old", ts=1.0, dedup_key="same",
                           payload={"notification": {"key": "first"}, "summary": {"count": 1}}))
        executor = _MonitorExecutor(task_store=Mock(), finding_store=store, producers=Mock(),
                                    emit=None, services=None, delivery=Mock())
        complete = Finding(watch_id="w", domain="hardware", title="current", ts=99.0,
                           dedup_key="same", payload={"notification": {"key": "first"},
                                                      "summary": {"count": 31}})
        partials = [Finding(finding_id=f"partial-{i:02}", watch_id="w", domain="hardware",
                            title="transition", ts=99.0, dedup_key=f"new-{i}",
                            payload={"notification": {"key": f"condition-{i}"}, "partial": True})
                    for i in range(30)]
        saved, _ = executor._persist([complete, *partials], "w")
        assert len(saved) == 30  # the complete snapshot refresh is not a new transition
        latest = store.list(watch_id="w", limit=10)[0]
        assert latest.finding_id == "complete"
        assert latest.payload["summary"]["count"] == 31
        assert store.prune(FindingRetention(max_age_s=20, max_per_watch=2), now=100) == 29
        assert store.list(watch_id="w", limit=1)[0].finding_id == "complete"
        assert len(store.latest_notification_checkpoints("hardware")) == 31
    finally:
        store.close()


def test_raw_quota_spares_active_segment_and_other_session(tmp_path):
    layout = build_layout(tmp_path / "home").ensure(profile_id="default")
    cache = CacheManager(layout.cache, profile_id="default")
    raw = layout.cache.category_dir(scope="session", category="hardware_readings",
                                    workspace_id="ws", session_id="s")
    raw.mkdir(parents=True, exist_ok=True)
    paths = [raw / f"channel.{i}.ndjson" for i in range(3)]
    for i, path in enumerate(paths):
        path.write_bytes(b"x" * 10)
        cache.register(path=path, scope="session", category="hardware_readings", source=path.name,
                       workspace_id="ws", session_id="s", metadata={"order": i})
    other = layout.cache.category_dir(scope="session", category="hardware_readings",
                                      workspace_id="other-ws", session_id="other-s") / "other.ndjson"
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_bytes(b"x" * 30)
    cache.register(path=other, scope="session", category="hardware_readings", source=other.name,
                   workspace_id="other-ws", session_id="other-s")
    index = RawSegmentIndex(cache, category="hardware_readings", workspace_id="ws", session_id="s",
                            ttl_s=0, quota_bytes=20)
    index.mark_appended(paths[0])
    index.index_due()
    assert index.sweep_expired() == 1
    assert paths[0].exists() and sum(p.exists() for p in paths) == 2
    assert other.exists()
    assert index.sweep_expired() == 0
    # Rotation triggers an immediate quota check, independent of the hourly TTL timer.
    index.mark_rolled(paths[0])
    index.index_due()
    assert index._last_sweep_at is None


def test_segment_indexed_mid_sweep_waits_until_eviction_finishes(tmp_path):
    entered, release = threading.Event(), threading.Event()
    cache = Mock()
    cache.build_entry.side_effect = lambda **entry: entry

    def evict(**_kwargs):
        entered.set()
        assert release.wait(5)
        return 0

    cache.cleanup_quota.side_effect = evict
    index = RawSegmentIndex(cache, category="hardware_readings", ttl_s=0, quota_bytes=1)
    sweeper = threading.Thread(target=index.sweep_expired)
    sweeper.start()
    assert entered.wait(5)
    writer = threading.Thread(target=lambda: (index.mark_appended(tmp_path / "new.ndjson"),
                                              index.index_due()))
    writer.start()
    writer.join(0.1)
    assert writer.is_alive()  # registration cannot slip between protection and deletion
    cache.register_many.assert_not_called()
    release.set()
    sweeper.join(5)
    writer.join(5)
    assert not writer.is_alive() and cache.register_many.call_count == 1


def test_compact_runs_never_merge_type_distinct_payloads():
    from leapflow.hardware.raw_encoding import compact_records, expand_record, segment_header

    values = [{"x": 1}, {"x": True}, {"x": 1.0}, 0.0, -0.0, [1], [True]]
    readings = [Reading("arm", "state", value, sequence=i, monotonic_at=float(i), observed_at=100.0 + i)
                for i, value in enumerate(values)]
    header = segment_header(readings[0])
    records = list(compact_records(readings, header))
    assert len(records) == len(values)
    expanded = [sample["value"] for record in records for sample in expand_record(record, header)]
    assert [repr(v) for v in expanded] == [repr(v) for v in values]


def test_enumerated_envelope_violation_is_reported():
    channel = Channel(channel_id="mode", direction="readwrite", quantity="state", unit="",
                      sample_rate_hz=10, envelope=Envelope(declared=True, allowed_values=(0, 1)))
    detector = HardwareEventDetector(HardwareContext(device_id="arm", channels=(channel,)), channel)
    state = None
    for i, value in enumerate([1] * 5 + [2] * 30):
        detector.observe(Reading("arm", "mode", value, sequence=i, monotonic_at=1 + i * 0.1,
                                 observed_at=100 + i * 0.1))
        state = detector._observation.states["threshold_exceeded"]
    assert state.known and state.active
    assert detector.safety_evidence[EventKind.THRESHOLD_EXCEEDED] is not None


def test_cached_copilot_hint_survives_events_and_clears_on_eviction(monkeypatch):
    from leapflow.copilot.config import CopilotConfig
    from leapflow.copilot.context import ContextEncoder, CopilotEventSubscriber

    memory = WorkingMemoryProvider(max_tokens=1000)
    memory.remember_chat({"role": "user", "content": "  current intent  "})
    subscriber = CopilotEventSubscriber(ContextEncoder(CopilotConfig()), working_memory=memory)
    monkeypatch.setattr(memory, "as_chat_messages", Mock(side_effect=AssertionError("history copied")))
    event = SimpleNamespace(event_type="fs.change", source="test", timestamp=100.0, payload={})
    for _ in range(50):
        subscriber.on_system_event(event)
    assert subscriber._encoder.current_state.conversation_hint == "current intent"
    memory.remember_chat({"role": "user", "content": "next"})
    subscriber.on_system_event(event)
    assert subscriber._encoder.current_state.conversation_hint == "next"
    memory.reconfigure_max_tokens(1)
    assert memory.latest_user_text == ""
    memory.remember_chat({"role": "user", "content": "evicted immediately"})
    assert memory.latest_user_text == ""
    memory.clear()
    assert memory.latest_user_text == ""


def test_gripper_noise_does_not_page_but_raw_safety_remains_strict():
    channel = Channel(channel_id="gripper.effort", direction="readwrite", quantity="force", unit="N",
                      sample_rate_hz=100, envelope=Envelope(declared=True, min_value=0, max_value=5,
                                                           tolerance=0.05, quantization=0.001))
    detector = HardwareEventDetector(HardwareContext(device_id="arm", channels=(channel,)), channel)

    def sample(value, index):
        reading = Reading("arm", channel.channel_id, value, sequence=index, monotonic_at=1 + index * 0.01,
                          observed_at=100 + index * 0.01)
        detector.observe(reading)
        return detector._observation.states["threshold_exceeded"]

    for i in range(100):
        assert not sample((-0.029, 0.01, -0.03, 0.04)[i % 4], i).active
    assert not channel.envelope.contains(-0.029)  # command admission is unchanged
    sample(-0.029, 100)
    assert detector.safety_evidence[EventKind.THRESHOLD_EXCEEDED] is not None
    for i in range(101, 150):
        state = sample(-0.2, i)
    assert state.active  # a genuine excursion still confirms
    for i in range(150, 220):
        state = sample(-0.029, i)
    assert not state.active  # return to the noise band clears without reaching +0.05


async def test_focus_poll_is_off_loop_and_unavailable_backoff_is_bounded(monkeypatch):
    from leapflow.platform.observers import app_focus

    loop_thread = threading.get_ident()
    worker_threads = []
    backend = Mock()
    backend.get_active_app.side_effect = lambda: worker_threads.append(threading.get_ident())
    observer = app_focus.AppFocusObserver(Mock(), poll_interval_s=0.05, max_backoff_s=0.2)
    observer._impl = backend
    observer._running = True
    delays = []
    original_sleep = asyncio.sleep

    async def sleep(delay):
        delays.append(delay)
        if len(delays) == 3:
            observer._running = False
        await original_sleep(0)

    monkeypatch.setattr(app_focus.asyncio, "sleep", sleep)
    await observer._poll_loop()
    assert delays == [0.1, 0.2, 0.2]
    assert all(thread != loop_thread for thread in worker_threads)


def test_macos_locked_screen_skips_window_server_query(monkeypatch):
    from leapflow.platform.observers.app_focus import _MacOSFocusBackend

    quartz = SimpleNamespace(CGSessionCopyCurrentDictionary=lambda: {"CGSSessionScreenIsLocked": True},
                             CGWindowListCopyWindowInfo=Mock(side_effect=AssertionError("locked query")))
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    monkeypatch.setitem(sys.modules, "AppKit", SimpleNamespace(NSRunningApplication=Mock()))
    assert _MacOSFocusBackend().get_active_app() is None
    quartz.CGWindowListCopyWindowInfo.assert_not_called()
