# Copyright (c) Alibaba, Inc. and its affiliates.
"""Capability evidence lifecycle: admission, durable aggregation and retirement."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from leapflow.analysis.environment_probe import EnvironmentProbe
from leapflow.domain.platform import Capability, PlatformID, PlatformManifest
from leapflow.learning.capability_gap_detector import CapabilityGapDetector
from leapflow.learning.capability_observation import (
    CapabilityObservationBuffer,
    CapabilityObservationService,
)
from leapflow.storage.capability_observation_store import JsonCapabilityObservationStore

pytestmark = pytest.mark.component


def test_evidence_survives_restart_and_reopens_after_recurrence(tmp_path: Path) -> None:
    manifest = PlatformManifest(PlatformID.DARWIN_15, "15.0", frozenset({Capability.FILE_OPS}))
    environment = EnvironmentProbe(("pyproject.toml",)).probe(platform_manifest=manifest)
    path = tmp_path / "observations.json"
    store = JsonCapabilityObservationStore(path)
    service = CapabilityObservationService(store)
    buffer = CapabilityObservationBuffer()
    result = {
        "ok": False,
        "error_type": "unknown_tool",
        "original_tool_name": "json_pretty",
        "suggestions": ["json_pretty_loop"],
        "secret": "must-not-persist",
    }

    assert not buffer.add_result({"ok": False, "error": "plain failure"})
    assert not buffer.add_result({"ok": True, "result": "done"})
    assert buffer.requirements() == ()
    assert service.observe_result({"ok": False, "error": "plain failure"}) is None
    assert buffer.add_result(result)
    assert buffer.requirements(min_count=2) == ()
    assert buffer.add_result(result)
    buffered = buffer.requirements(min_count=2)
    assert len(buffered) == 1 and buffered[0].origin == "unknown_tool"
    assert dict(buffered[0].metadata)["original_tool_name"] == "json_pretty"

    records = service.flush_buffer(buffer, environment=environment, workspace_root="/work/a")
    assert len(records) == 2 and records[0]["observation_id"] == records[1]["observation_id"]
    assert records[1]["occurrence_count"] == 2
    assert "secret" not in records[1]["result"]
    assert "must-not-persist" not in path.read_text(encoding="utf-8")
    buffer.clear()
    assert buffer.observations() == () and buffer.requirements() == ()

    reopened = JsonCapabilityObservationStore(path)
    service = CapabilityObservationService(reopened)
    requirements = service.requirements(min_count=2)
    assert len(requirements) == 1 and requirements[0].capability == "json_pretty"
    assert len(reopened.unresolved(min_count=2)) == 1
    assert service.resolve_capability("json_pretty") == (records[0]["observation_id"],)
    assert service.requirements() == ()
    recurring = service.observe_result(result, environment=environment, workspace_root="/work/a")
    assert recurring is not None and recurring["status"] == "open"
    assert recurring["occurrence_count"] == 3
    assert recurring["observation_id"] == records[0]["observation_id"]
    assert service.requirements()[0].capability == "json_pretty"


def test_detector_aggregates_evidence_into_normalized_requirements_and_proposals() -> None:
    detector = CapabilityGapDetector()
    result = {
        "error_type": "unknown_tool",
        "original_tool_name": "json.pretty-print",
        "suggestions": ["json_validate"],
        "recovery_hint": "No registered JSON formatter.",
    }
    results = [result, result, {"error_type": "unknown_tool", "original_tool_name": "other.tool"}]
    requirements = detector.requirements_from_tool_results(results, min_count=2)
    proposals = detector.proposals_from_tool_results(results, min_count=2)
    assert len(requirements) == len(proposals) == 1
    requirement, proposal = requirements[0], proposals[0]
    assert requirement.requirement_id == "req-unknown-tool-json_pretty_print"
    assert requirement.capability == "json_pretty_print" and requirement.origin == "unknown_tool"
    assert dict(requirement.metadata)["occurrences"] == "2"
    assert proposal.plugin_id == "json_pretty_print_plugin"
    assert proposal.proposed_tools[0].name == requirement.capability
    assert proposal.evidence[0].evidence_type == "unknown_tool"
    assert proposal.to_dict()["risk_level"] == "read_only"
    assert detector.proposal_from_unknown_tool(result).plugin_id == proposal.plugin_id


def test_explicit_requests_preserve_immutable_proposal_contracts() -> None:
    from leapflow.domain.plugin_proposal import GapEvidence, PluginProposal, ProposedToolSpec

    detector = CapabilityGapDetector()
    proposal = detector.proposal_from_capability_request(
        "Validate JSON and pretty-print it",
        plugin_id="json_tools",
        proposed_tool_names=("json_validate", "json_pretty_print"),
    )
    assert proposal.plugin_id == "json_tools"
    assert [tool.name for tool in proposal.proposed_tools] == ["json_validate", "json_pretty_print"]
    assert proposal.evidence[0].evidence_type == "explicit_capability_request"
    with pytest.raises(ValueError):
        detector.proposal_from_capability_request("")
    evidence = GapEvidence.create("explicit", "Need JSON tools", confidence=2.0)
    frozen = PluginProposal.create(
        plugin_id="json_tools",
        capability_summary="Validate JSON",
        evidence=(evidence,),
        proposed_tools=(ProposedToolSpec(name="json_validate", description="Validate JSON"),),
    )
    assert frozen.evidence[0].confidence == 1.0
    assert frozen.to_dict()["proposed_tools"][0]["name"] == "json_validate"
    with pytest.raises(FrozenInstanceError):
        frozen.plugin_id = "other"  # type: ignore[misc]
