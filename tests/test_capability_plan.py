# Copyright (c) Alibaba, Inc. and its affiliates.
"""Capability planning through persistence, monitoring and user introspection."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from leapflow.monitor.capability_adaptation_producer import CapabilityAdaptationProducer
from leapflow.monitor.types import ProducerContext, Severity, WatchSpec
from leapflow.plugins.capability_plan import CapabilityPlan
from leapflow.plugins.capability_resolver import CapabilityCandidate
from leapflow.plugins.tool_plugins.self_management import SelfManagementPlugin
from leapflow.storage.capability_plan_store import JsonCapabilityPlanStore

pytestmark = pytest.mark.component


def _context(store: JsonCapabilityPlanStore) -> ProducerContext:
    return ProducerContext(
        spec=WatchSpec(name="capability", domain="capability_adaptation", watch_id="watch-1"),
        now=1.0,
        services=SimpleNamespace(capability_plan_store=store),
    )


def _candidate(
    plugin_id: str,
    tool_name: str,
    *,
    provides: tuple[str, ...] = (),
    requires: tuple[str, ...] = (),
    risk_level: str = "read_only",
    requires_approval: bool = False,
    mutates_state: bool = False,
) -> CapabilityCandidate:
    return CapabilityCandidate(
        plugin_id=plugin_id,
        tool_name=tool_name,
        provides_capabilities=provides,
        requires_capabilities=requires,
        risk_level=risk_level,
        requires_approval=requires_approval,
        mutates_state=mutates_state,
    )


async def test_plan_completion_survives_restart_and_reaches_user_surfaces(tmp_path: Path) -> None:
    consumer = _candidate(
        "consumer", "consume_json", provides=("json.report",), requires=("json.read",)
    )
    provider = _candidate("provider", "read_json", provides=("json.read",))
    external = _candidate(
        "sender", "send", risk_level="external", requires_approval=True, mutates_state=True
    )
    path = tmp_path / "capability_plans.json"
    store = JsonCapabilityPlanStore(path)
    assert store.latest() is None
    incomplete = CapabilityPlan.from_candidates((consumer,), plan_id="plan-missing")
    assert not incomplete.executable and not incomplete.is_actionable
    assert incomplete.missing_dependencies[0].capability == "json.read"
    assert incomplete.to_dict()["missing_dependencies"][0]["step_id"] == "consumer:consume_json"
    store.add_record(
        record_id="before", plan=incomplete.to_dict(), environment={"fingerprint_id": "env-a"}
    )
    producer = CapabilityAdaptationProducer()
    missing = (await producer.observe(_context(store)))[0]
    assert missing.severity is Severity.NOTABLE and "unresolved dependencies" in missing.summary

    plan = CapabilityPlan.from_candidates((consumer, provider, external), plan_id="plan-json")
    names = [step.tool_name for step in plan.steps]
    assert names.index("read_json") < names.index("consume_json")
    assert plan.executable and plan.is_actionable and plan.missing_dependencies == ()
    policies = {step.tool_name: step.execution_policy for step in plan.steps}
    approvals = {step.tool_name: step.requires_approval for step in plan.steps}
    assert policies == {
        "read_json": "read_only",
        "consume_json": "read_only",
        "send": "external_side_effect",
    }
    assert approvals == {"read_json": False, "consume_json": False, "send": True}
    store.add_record(
        record_id="loop-a:after_install",
        source="closed_loop",
        phase="after_install",
        loop_id="loop-a",
        environment={"fingerprint_id": "env-b"},
        requirements=[{"capability": "json.report"}],
        resolutions=[
            {"selected": {"candidate": {"plugin_id": "consumer", "tool_name": "consume_json"}}}
        ],
        plan=plan.to_dict(),
        mutation={"action": "install", "plugin_id": "consumer"},
        registry_version_before=2,
        registry_version_after=4,
        decision_delta={
            "added": {"json.report": "consume_json"},
            "changed": {"json.report": {"before": "", "after": "consume_json"}},
        },
        observation_ids=["obs-1", "obs-2"],
        proposal={"proposal_id": "prop-1", "status": "PROBATION"},
        policy_decision={"action": "install", "autonomy_level": "trusted_autonomous"},
        metadata={"approval": "allowed"},
    )
    restored = JsonCapabilityPlanStore(path)
    records = restored.list_records()
    assert [record["record_id"] for record in records] == ["loop-a:after_install", "before"]
    assert len(restored.list_records(limit=1)) == 1
    latest = restored.latest()
    assert latest == records[0] and latest["environment"]["fingerprint_id"] == "env-b"
    assert latest["loop_id"] == "loop-a" and latest["metadata"] == {"approval": "allowed"}
    assert latest["mutation"] == {"action": "install", "plugin_id": "consumer"}
    assert latest["decision_delta"]["added"] == {"json.report": "consume_json"}

    finding = (await producer.observe(_context(restored)))[0]
    assert finding.watch_id == "watch-1" and finding.domain == "capability_adaptation"
    assert finding.severity is Severity.INFO and finding.suggested_actions[0].name == "plugin_plan"
    assert finding.payload == {**latest, "observation_count": 2}
    evidence = {item.label: item.value for item in finding.evidence}
    expected = {
        "loop_phase": "after_install",
        "mutation_action": "install",
        "registry_delta": "2->4",
        "observation_count": "2",
        "proposal_id": "prop-1",
        "proposal_status": "PROBATION",
        "policy_action": "install",
        "autonomy_level": "trusted_autonomous",
    }
    assert expected.items() <= evidence.items()
    assert evidence["selected_tools"] == "consume_json"
    assert "json.report" in evidence["selected_delta"]
    plugin = SelfManagementPlugin()
    plugin.bind_runtime(capability_plan_store=restored)
    payload = await plugin._plugin_plan_handler(limit=1)
    assert payload["ok"] and payload["count"] == 1
    assert payload["records"] == [latest]


def test_plan_reports_cycles_without_throwing() -> None:
    a = _candidate("a", "tool_a", provides=("cap.a",), requires=("cap.b",))
    b = _candidate("b", "tool_b", provides=("cap.b",), requires=("cap.a",))

    plan = CapabilityPlan.from_candidates((a, b), plan_id="plan-cycle")

    assert plan.cycle_detected is True
    assert plan.executable is False
    assert [s.tool_name for s in plan.steps] == ["tool_a", "tool_b"]


def test_corrupt_history_degrades_and_can_be_rebuilt(tmp_path: Path) -> None:
    path = tmp_path / "capability_plans.json"
    path.write_text("{not json", encoding="utf-8")
    store = JsonCapabilityPlanStore(path)
    assert store.list_records() == [] and store.latest() is None
    empty = CapabilityPlan.from_candidates(())
    assert empty.executable and not empty.is_actionable
    store.add_record(record_id="recovered", plan=empty.to_dict())
    assert JsonCapabilityPlanStore(path).latest()["record_id"] == "recovered"
