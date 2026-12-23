# Copyright (c) Alibaba, Inc. and its affiliates.
"""R6 — daemon runtime lifecycle: start, report, restart, stop, recover from stale state.

Lifecycle is only meaningful across processes: a PID file, a Unix socket and a
metadata file are all real artefacts on disk, and "restart" means the old process
is gone and a new one owns them. A stale socket left by a crashed daemon must not
block the next start, and version reporting must describe the process actually
answering — not the client asking.

Scope note: inbound gateway signal classification is *not* here. The gateway RPCs
are not implemented in this daemon phase, so a journey could only assert the
NotImplementedError; normalization, SNR filtering, trigger policy and
self-message filtering are already covered where they run, in the mock layer
(``test_feishu_event_normalizer.py``, ``test_gateway_consumer_loop.py``,
``test_trigger_policy.py``).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from leapflow.daemon.client import DaemonUnavailableError
from leapflow.daemon.lifecycle import DaemonInfo, cleanup_stale
from leapflow.daemon._transport import get_transport
from tests._harness.cassette_proxy import answer, scripted, tool_call
from tests._harness.journey import Journey, JourneyFactory
from tests._harness.leapd import await_for, start_leapd
from tests._harness.media_replay import CURRENT_PLUGIN_SOURCE, bind_media_response

# Journey metadata read by tools/impact.py (see test_r1_conversation.py).
SUBJECT_PATHS = (
    "src/leapflow/daemon/",
    "src/leapflow/layout.py",
    "src/leapflow/cli/commands/daemon.py",
    "src/leapflow/plugins/dsh/",
    "src/leapflow/plugins/tool_plugins/self_management.py",
    "src/leapflow/learning/compatibility/",
    "src/leapflow/learning/document_revision.py",
    "src/leapflow/evolution/teacher_worker.py",
    "src/leapflow/storage/skill_library.py",
    "src/leapflow/cli/commands/skills.py",
)

# Deterministic scripted tool dispatch is sufficient for process lifecycle and
# DSH rediscovery; a live run would spend tokens without adding signal.
LIVE_SIGNAL = False

SESSION = "r6-lifecycle"
DSH_PLUGIN_ID = "r6_dsh_echo"
_DSH_FIXTURE = Path(__file__).resolve().parents[1] / "_fixtures" / "dsh_packages" / "echo"


async def _turn(client: Any, message: str, workspace: str, *, observe_outcomes: bool = False) -> list[Any]:
    """Run one turn through real approval and optional user-observation surfaces."""
    from leapflow.domain.skill_types import UserObservationRequest, UserObservationResponse

    events: list[Any] = []
    async for event in client.engine_chat(
        message, session_id=SESSION, workspace_root=workspace, observe_outcomes=observe_outcomes
    ):
        events.append(event)
        if event.type == "approval_request":
            approval = (event.metadata or {}).get("approval") or {}
            pending_id = str(approval.get("pending_id") or "")
            assert pending_id, f"approval event lacked pending_id: {event.metadata}"
            await client.approval_resolve(
                pending_id, "allow_once", reason="r6 DSH lifecycle"
            )
        elif event.type == "outcome_request":
            request = UserObservationRequest.from_mapping(event.metadata["observation"])
            assert observe_outcomes and request.invocation.scope.session_id == SESSION
            assert request.condition == "The echoed text was inspected"
            response = UserObservationResponse(request.request_id, request.invocation.invocation_id,
                request.invocation.scope, request.condition, "echoed text", "unknown")
            assert (await client.outcome_respond(event.metadata["request_id"], response.to_dict()))["ok"]
    return events


def _completed(events: list[Any], tool_name: str) -> bool:
    return any(
        event.type == "tool_complete" and event.content == tool_name
        for event in events
    )


async def _status_or_none(client: Any) -> dict[str, Any] | None:
    """Return daemon.status, tolerating the short restart reconnect window."""
    try:
        return await client.status()
    except DaemonUnavailableError:
        return None


async def _resume_or_none(client: Any) -> dict[str, Any] | None:
    """Return session_resume, tolerating the short restart reconnect window."""
    try:
        return await client.session_resume(SESSION)
    except DaemonUnavailableError:
        return None


async def _history_or_none(client: Any) -> dict[str, Any] | None:
    """Return session_history, tolerating the short restart reconnect window."""
    try:
        return await client.session_history(session_id=SESSION)
    except DaemonUnavailableError:
        return None


@pytest.mark.asyncio
async def test_r6_daemon_lifecycle(journeys: JourneyFactory) -> None:
    """The daemon starts, reports itself, serves work, stops, and recovers cleanly."""
    script = scripted(answer("Unused fallback."))
    journey = journeys(
        "r6_lifecycle",
        script=script,
        deadline_s=120.0,
        max_llm_calls=10,
        max_llm_tokens=160_000,
        skill_tools={
            "r6-install": ("plugin_install",),
            "r6-echo": ("fixture_echo",),
            "r6-cleanup": ("fixture_echo", "plugin_remove"),
        },
    )
    workspace_path = journey.workspace("life")
    workspace = str(workspace_path)
    dsh_source = workspace_path / "dsh-echo"
    shutil.copytree(_DSH_FIXTURE, dsh_source)
    original = _prepare_refinable_document(journey)
    instruction = "Inspect the echoed text before concluding the workflow"
    raw_requests: list[dict] = []
    bind_media_response(journey.proxy, raw_requests, plugin_source=dsh_source)
    script.system_turns["You are a trajectory evaluator with perfect hindsight."] = [
        answer(json.dumps({"grades": [], "adaptation_verdicts": [], "skill_refinements": [{
            "invocation_id": "$request:/skill_outcomes/1/invocation/invocation_id",
            "condition": "$request:/skill_outcomes/1/postconditions/0/condition",
            "layer": "postcondition", "change_kind": "portable_procedure",
            "explanation": "The user could not establish whether the echoed text was inspected",
            "instruction": instruction, "evidence_refs": "$request:/skill_outcomes/1/postconditions/0/evidence_refs",
            "transition_refs": []}]}))]
    script.model_turns["fixture-specialist"] = [
        answer('{"selected_id":"a","rationale":"before restart"}'),
        answer('{"selected_id":"a","rationale":"after restart"}')]
    script.turns[:] = [
        tool_call(
            "plugin_install",
            plugin_id=DSH_PLUGIN_ID,
            source_path=CURRENT_PLUGIN_SOURCE,
            version_label="r6",
        ),
        answer("Installed the hermetic DSH plugin."),
        tool_call("fixture_echo", text="before restart"),
        answer("The DSH tool ran before restart."),
        tool_call("fixture_echo", text="after restart"),
        tool_call("plugin_remove", plugin_id=DSH_PLUGIN_ID, delete_source=True),
        answer("The DSH tool ran after restart and its plugin was removed."),
    ]
    client = journey.client()

    with journey.phase("running: lifecycle artefacts exist and agree with each other"):
        info = journey.daemon.info()
        assert info.is_running, "the daemon reports itself as not running"
        assert info.is_healthy, "the socket exists but is not answering"
        assert journey.daemon.sock_path.exists(), "no Unix socket on disk"

        status = await await_for(
            lambda: _status_or_none(client),
            timeout_s=30.0,
            what="daemon.status to respond after startup",
        )
        assert status["pid"] == info.pid, (
            f"status() reports pid {status['pid']} but the pid file says {info.pid}"
        )

    with journey.phase("identity: the daemon describes its own runtime, not the client's"):
        status = await client.status()
        assert status["runtime_version"], "the daemon reported no version"
        assert status["runtime_executable"], "the daemon reported no executable"
        assert str(journey.daemon.data_dir) in status["profile_dir"], (
            f"the daemon is serving {status['profile_dir']}, not this journey's "
            f"profile under {journey.daemon.data_dir}"
        )
        assert status["runtime_dir"] == str(journey.daemon.runtime_dir)

    with journey.phase("serving: install and invoke a restricted DSH plugin"):
        installed = await _turn(
            client,
            "/r6-install Install the hermetic DSH echo plugin from this workspace.",
            workspace,
        )
        result = next((event.metadata or {} for event in installed
                       if event.type == "tool_complete" and event.content == "plugin_install"), {})
        assert result.get("ok") is True, (result, [event.type for event in installed])
        status = await client.command_execute(
            "plugin status", DSH_PLUGIN_ID, session_id=SESSION
        )
        assert status.get("ok") is True, status
        assert status.get("dsh", {}).get("runtime") == "node", status

        invoked = await _turn(
            client,
            "/r6-echo Invoke fixture_echo with the text before restart.",
            workspace, observe_outcomes=True,
        )
        assert len([event for event in invoked if event.type == "outcome_request"]) == 1
        assert _completed(invoked, "fixture_echo"), [event.type for event in invoked]
        assert not [event for event in invoked if event.type == "error"]

    with journey.phase("specialist lifecycle: cancelled consent releases admission, then fixture succeeds"):
        declaration = workspace_path / "specialist.json"
        declaration.write_text(json.dumps({"schema_version": 1, "provider": "openai",
            "base_url": journey.proxy.base_url, "model": "fixture-specialist", "task": "decision",
            "auth": {"mode": "none"}}))
        (workspace_path / "case.json").write_text(json.dumps({"schema_version": 1, "artifact_scope": "synthetic",
            "input": {"goal": "choose", "candidates": [{"id": "a", "description": "eligible"}]},
            "expected": {"properties": {"selected_id": {"enum": ["a"]}}}}))
        registered = await client.command_execute("config", f"llm services set fixture --file {declaration}",
                                                 session_id=SESSION)
        assert registered.get("ok"), registered
        calls = journey.proxy.stats.call_count
        cancelled_session = SESSION + "-cancelled"
        _ = [event async for event in client.engine_chat("/teach import",
            session_id=cancelled_session, workspace_root=workspace)]
        await _specialist_fixture(client, cancel=True, session_id=cancelled_session, workspace=workspace)
        denied = await client.command_execute("config", "llm services check fixture --case case.json",
            session_id=cancelled_session, workspace_root=workspace)
        assert not denied.get("ok") and denied["result"]["failure_code"] == "permission_denied", denied
        assert journey.proxy.stats.call_count == calls, "Cancelled consent reached the provider"
        await _specialist_fixture(client)
        assert journey.proxy.stats.call_count == calls + 1

    with journey.phase("feedback: terminal document evidence is evaluated once before restart"):
        result = await client.evolution_run(session_id=SESSION, wait=True, timeout_s=15)
        assert result.get("ok") and result["job"]["status"] == "COMPLETED", result
        metrics_before = _assert_terminal_effectiveness(result,
            await client.session_detail(SESSION, workspace_root=workspace), workspace)
        teacher_calls = journey.proxy.stats.prompts_containing("You are a trajectory evaluator with perfect hindsight.")
        assert len(teacher_calls) == 1
        assert "Host-owned skill_outcome:" in json.dumps(teacher_calls[0]["messages"])
        proposal_id, accepted, terminal = await _accept_teacher_revision(client, workspace, original, instruction, result)
        log = journey.daemon.log_path.read_text(encoding="utf-8")
        assert "Skill terminal outcome projection failed" not in log, log

    with journey.phase("stop: shutdown removes the process and its runtime files"):
        old_pid = journey.daemon.info().pid
        try:
            await client.shutdown()
        except DaemonUnavailableError:
            # A daemon that closes the socket while replying is a valid shutdown.
            pass
        gone = await await_for(
            lambda: _not_running(journey),
            timeout_s=30.0,
            what="the daemon process to exit",
        )
        assert gone, f"daemon pid {old_pid} is still running after shutdown"

    with journey.phase("stale state: leftover files do not block the next start"):
        # Simulate the crash case: runtime files present, no process behind them.
        journey.daemon.runtime_dir.mkdir(parents=True, exist_ok=True)
        (journey.daemon.runtime_dir / "leapd.pid").write_text("999999", encoding="utf-8")
        sock_path = get_transport().readiness_path(journey.daemon.runtime_dir)
        sock_path.touch(exist_ok=True)

        stale = DaemonInfo.discover(journey.daemon.runtime_dir)
        assert not stale.is_healthy, "a stale socket was reported as healthy"

        removed = cleanup_stale(journey.daemon.runtime_dir)
        assert removed, "stale runtime files were not cleaned up"
        assert not (journey.daemon.runtime_dir / "leapd.pid").exists()

    with journey.phase("restart: a fresh daemon takes over the same profile"):
        restarted = start_leapd(
            root=journey.daemon.data_dir.parent,
            llm_base_url=journey.proxy.base_url,
            llm_model=journey.daemon.env["LEAPFLOW_LLM_MODEL"],
            profile=journey.daemon.profile,
            # JourneyFactory disables ambient hardware so cassette fingerprints remain
            # deterministic. A manual restart must carry that same hermetic capability
            # set; otherwise it adds hw_* schemas only after restart and the next recorded
            # DSH turn misses its cassette.
            extra_env={"LEAPFLOW_HARDWARE_ENABLED": "0"},
        )
        journey.daemon.process = restarted.process
        try:
            assert restarted.info().is_healthy, "the replacement daemon never became healthy"
            fresh_client = restarted.client()
            status = await await_for(
                lambda: _status_or_none(fresh_client),
                timeout_s=30.0,
                what="daemon.status to respond after restart",
            )
            assert status["pid"] != old_pid, (
                "the replacement daemon reports the dead process' pid"
            )
            assert status["runtime_dir"] == str(journey.daemon.runtime_dir), (
                "the replacement daemon is not serving the same profile runtime"
            )

            with journey.phase("continuity: a prior session is resumable after restart"):
                # A fresh daemon holds no live session, so history is only reachable
                # the way a user reaches it: by resuming explicitly (`leap --resume`).
                resumed = await await_for(
                    lambda: _resume_or_none(fresh_client),
                    timeout_s=30.0,
                    what="session.resume to respond after restart",
                )
                assert resumed.get("found") is True, (
                    f"session {SESSION!r} was not recoverable after a restart: {resumed}"
                )
                assert resumed.get("session_id") == SESSION, (
                    f"resume returned a different session than asked for: {resumed}"
                )
                history = await await_for(
                    lambda: _history_or_none(fresh_client),
                    timeout_s=30.0,
                    what="session.history to respond after restart",
                )
                blob = str(history.get("messages") or [])
                assert "Install the hermetic DSH echo plugin" in blob, (
                    "the conversation recorded before the restart did not survive it"
                )

            with journey.phase("specialist continuity: declaration reloads without carrying session consent"):
                shown = await fresh_client.command_execute("config", "llm services show fixture", session_id=SESSION)
                assert shown["result"]["declarations"]["fixture"]["model"] == "fixture-specialist", shown
                calls = journey.proxy.stats.call_count
                await _specialist_fixture(fresh_client)
                assert journey.proxy.stats.call_count == calls + 1

            with journey.phase("DSH continuity: wrapper rediscovery and governed cleanup survive restart"):
                repeated = await fresh_client.evolution_run(session_id=SESSION, wait=True, timeout_s=15)
                assert repeated.get("ok") and not repeated["queued"], repeated
                metrics_after = _assert_terminal_effectiveness(repeated,
                    await fresh_client.session_detail(SESSION, workspace_root=workspace), workspace)
                assert metrics_after == metrics_before, "Restart or teacher replay changed terminal metrics"
                assert len(journey.proxy.stats.prompts_containing("You are a trajectory evaluator with perfect hindsight.")) == 1
                await _assert_revision_continuity(fresh_client, workspace, proposal_id, accepted, terminal, revision=2)
                rollback = await fresh_client.command_execute("skill rollback", "r6-echo 1", session_id=SESSION)
                assert rollback.get("ok") and rollback["revision"] == 1, rollback
                restored = await fresh_client.command_execute("skill show", "r6-echo", session_id=SESSION)
                assert restored["content"] == original and len(restored["revision_history"]) == 2, restored
                # A second actual process restart must preserve rollback, not reapply acceptance.
                rollback_pid = restarted.info().pid
                restarted.stop()
                restarted = start_leapd(root=journey.daemon.data_dir.parent, llm_base_url=journey.proxy.base_url,
                    llm_model=journey.daemon.env["LEAPFLOW_LLM_MODEL"], profile=journey.daemon.profile,
                    extra_env={"LEAPFLOW_HARDWARE_ENABLED": "0"})
                journey.daemon.process = restarted.process
                assert restarted.info().is_healthy and restarted.info().pid != rollback_pid
                fresh_client = restarted.client()
                assert (await fresh_client.session_resume(SESSION))["found"]
                await _assert_revision_continuity(fresh_client, workspace, proposal_id, restored, terminal, revision=1)
                replayed = await fresh_client.command_execute("skill approve", proposal_id, session_id=SESSION)
                assert replayed.get("ok") and replayed["revision"] == 1, replayed
                assert (await fresh_client.command_execute("skill show", "r6-echo", session_id=SESSION))["content"] == original
                reprojected = await fresh_client.evolution_run(session_id=SESSION, wait=True, timeout_s=15)
                assert reprojected.get("ok") and not reprojected["queued"], reprojected
                assert _assert_terminal_effectiveness(reprojected,
                    await fresh_client.session_detail(SESSION, workspace_root=workspace), workspace) == metrics_before
                assert len(journey.proxy.stats.prompts_containing("You are a trajectory evaluator with perfect hindsight.")) == 1
                plugin_status = await fresh_client.command_execute(
                    "plugin status", DSH_PLUGIN_ID, session_id=SESSION
                )
                assert plugin_status.get("ok") is True, plugin_status
                assert plugin_status.get("dsh", {}).get("source_kind") == "dsh_package"
                assert plugin_status.get("dsh", {}).get("verdict") == "adaptable"

                calls = journey.proxy.stats.call_count
                invoked = await _turn(
                    fresh_client,
                    "/r6-cleanup Invoke fixture_echo with the text after restart, then remove its plugin completely.",
                    workspace,
                )
                assert _completed(invoked, "fixture_echo"), [
                    event.type for event in invoked
                ]
                assert not [event for event in invoked if event.type == "error"]
                resumed_calls = journey.proxy.stats.requests[calls:]
                assert len(resumed_calls) == 3, "Echo, governed removal and final answer must not consume recovery attempts"
                assert "fixture_echo" in resumed_calls[1]["tools"]
                assert "plugin_remove" in resumed_calls[1]["tools"]
                # Restart loads the persisted service declaration alongside the
                # DSH wrapper. Both must be discoverable through the live catalog.
                assert "fixture_echo" in resumed_calls[0]["tools"]
                assert "plugin_install" not in resumed_calls[0]["tools"]
                assert "model_query" not in resumed_calls[0]["tools"]
                assert "model_query" in json.dumps(resumed_calls[0]["messages"])

            with journey.phase("specialist cleanup: removed declaration cannot reach a provider"):
                calls = journey.proxy.stats.call_count
                removed = await fresh_client.command_execute("config", "llm services unset fixture", session_id=SESSION)
                assert removed.get("ok"), removed
                absent = await fresh_client.command_execute("config", "llm services check fixture --case case.json",
                                                           session_id=SESSION)
                assert not absent.get("ok"), absent
                assert journey.proxy.stats.call_count == calls

            with journey.phase("DSH cleanup: removal deletes wrapper and managed bundle"):
                log = restarted.log_path.read_text(encoding="utf-8")
                assert "Skill terminal outcome projection failed" not in log, log
                assert "Skill outcome reconciliation failed" not in log, log
                assert _completed(invoked, "plugin_remove"), [
                    event.type for event in invoked
                ]
                assert not (
                    restarted.profile_layout.plugins_dir / f"{DSH_PLUGIN_ID}.py"
                ).exists()
                assert not (
                    restarted.profile_layout.dsh_plugins_dir / DSH_PLUGIN_ID
                ).exists()
        finally:
            restarted.stop()

    journey.finish()


def _prepare_refinable_document(journey: Journey) -> str:
    """Author a representative document fixture, not a runtime outcome or proposal."""
    from leapflow.learning.document import SkillDocParser, SkillDocRenderer, canonical_metadata

    path = journey.daemon.profile_layout.skills_dir / "r6-echo" / "SKILL.md"
    document = SkillDocParser().parse(path.read_text(encoding="utf-8"))
    document.metadata = canonical_metadata(document.metadata, skill_id="r6-echo", source="learned",
        revision=1, confidence=0.5, requires_tools=["fixture_echo"], dependencies_assessed=True)
    document.postconditions = ["The echoed text was inspected"]
    original = SkillDocRenderer().render(document)
    path.write_text(original, encoding="utf-8")
    return original


async def _accept_teacher_revision(client: Any, workspace: str, original: str, instruction: str,
                                   boundary: dict) -> tuple[str, dict, dict]:
    """Accept only the real teacher's scoped, evidence-linked persisted proposal."""
    detail = await client.session_detail(SESSION, workspace_root=workspace)
    terminals = [message for message in detail["messages"]
        if message.get("metadata", {}).get("message_kind") == "final"
        and (message["metadata"].get("skill_invocation") or {}).get("name") == "r6-echo"]
    assert len(terminals) == 1, detail
    terminal = terminals[0]
    outcome = terminal["metadata"]["skill_outcome"]
    assert outcome["invocation"]["document_digest"] == hashlib.sha256(original.encode()).hexdigest()
    assert outcome["postconditions"][0]["status"] == "unknown"
    assert outcome["postconditions"][0]["basis"] == "user_observed" and outcome["postconditions"][0]["evidence_refs"]
    caller = {"session_id": SESSION}
    review = await client.command_execute("skill review", **caller)
    assert review.get("ok") and len(review["suggestion_ids"]) == 1 and instruction in review["message"], review
    proposal_id = review["suggestion_ids"][0]
    before = await client.command_execute("skill show", "r6-echo", **caller)
    assert before["content"] == original and before["revision_history"] == [], before
    foreign = await client.command_execute("skill approve", proposal_id, session_id="r6-foreign")
    assert not foreign.get("ok"), foreign
    accepted = await client.command_execute("skill approve", proposal_id, **caller)
    assert accepted.get("ok") and accepted["revision"] == 2, accepted
    after = await client.command_execute("skill show", "r6-echo", **caller)
    receipt = after["revision_history"][0]
    assert receipt["suggestion_id"] == proposal_id and receipt["kind"] == "runtime_refinement", receipt
    assert receipt["before_digest"] == outcome["invocation"]["document_digest"]
    assert receipt["after_digest"] == hashlib.sha256(after["content"].encode()).hexdigest()
    assert instruction in after["content"] and after["content"] != original
    assert after["maturity"]["document_digest"] == receipt["after_digest"]
    assert after["maturity"]["verified_successes"] == 0 and not after["maturity"]["approval_exemption"]
    assert boundary["job"]["status"] == "COMPLETED"
    return proposal_id, after, terminal


async def _assert_revision_continuity(client: Any, workspace: str, proposal_id: str, expected: dict,
                                     terminal: dict, *, revision: int) -> None:
    """Check fresh RPC projections and exact frozen terminals after process replacement."""
    caller = {"session_id": SESSION}
    detail = await client.command_execute("skill show", "r6-echo", **caller)
    assert detail["version"] == revision and detail["content"] == expected["content"], detail
    assert detail["revision_history"] == expected["revision_history"]
    assert detail["maturity"] == expected["maturity"]
    listing = await client.command_execute("skill list", **caller)
    assert next(item for item in listing["skills"] if item["name"] == "r6-echo")["version"] == revision
    review = await client.command_execute("skill review", **caller)
    assert review.get("ok") and proposal_id not in review["suggestion_ids"], review
    persisted = await client.session_detail(SESSION, workspace_root=workspace, message_ids=[terminal["message_id"]])
    expected_terminal = {**terminal, "metadata": {**terminal["metadata"], "truncated": False}}
    assert persisted.get("ok") and persisted["messages"] == [expected_terminal], persisted


def _assert_terminal_effectiveness(boundary: dict, detail: dict, workspace: str) -> dict:
    """Compare daemon-projected metrics with the caller's actual durable terminals."""
    from leapflow.domain.skill_types import SkillOutcomeEvidence
    from leapflow.layout import workspace_id_for_path

    assert detail.get("ok"), detail
    outcomes = [SkillOutcomeEvidence.from_mapping(message["metadata"]["skill_outcome"])
        for message in detail["messages"]
        if message.get("metadata", {}).get("message_kind") == "final"
        and message["metadata"].get("skill_outcome")]
    assert outcomes, "The real document invocations produced no terminal evidence"
    assert len({item.invocation.invocation_id for item in outcomes}) == len(outcomes)
    assert all(item.invocation.scope.session_id == SESSION
        and item.invocation.scope.workspace_id == workspace_id_for_path(Path(workspace)) for item in outcomes)
    metrics = boundary["effectiveness"]
    assert metrics["available"] and metrics["basis"] == "durable_terminal_outcomes", metrics
    expected = {
        "executions_total": len(outcomes),
        "verified_successes": sum(item.verified_success for item in outcomes),
        "verified_outcomes": sum(item.postconditions_verified for item in outcomes),
        "assessed_outcomes": sum(item.task_status != "unknown" for item in outcomes),
        "document_revisions_observed": len({(item.invocation.skill_id,
            item.invocation.document_digest) for item in outcomes}),
    }
    expected.update({status: sum(item.terminal_status == status for item in outcomes)
        for status in ("completed", "refused", "cancelled", "failed")})
    expected.update({status: sum(item.task_status == status for item in outcomes)
        for status in ("satisfied", "violated", "unknown")})
    assert {name: metrics[name] for name in expected} == expected, metrics
    assert metrics["invalid_rows"] == 0 and not metrics["truncated"], metrics
    # These fixtures declare no verified postconditions; tool success and teacher
    # hindsight must remain unverified, including after the process restarts.
    assert metrics["unknown"] == metrics["executions_total"]
    assert metrics["verified_successes"] == metrics["verified_outcomes"] == 0
    assert metrics["success_rate"] == metrics["verification_coverage"] == 0
    return expected


async def _specialist_fixture(client: Any, *, cancel: bool = False, session_id: str = SESSION,
                              workspace: str = "") -> None:
    """Drive the real command approval route before and after process restart."""
    prompts = []

    async def decide(event: Any) -> None:
        if event.type == "approval_request":
            request = event.metadata["approval"]
            prompts.append(request)
            assert request["action"]["session_id"] == session_id
            if cancel:
                await client.approval_cancel(request["pending_id"], reason="r6 cancelled fixture")
            else:
                await client.approval_resolve(request["pending_id"], "allow_once", reason="r6 explicit fixture")

    checked = await client.command_execute("config", "llm services check fixture --case case.json",
                                           session_id=session_id, workspace_root=workspace, on_stream_event=decide)
    assert prompts, "The specialist fixture bypassed its caller's consent route"
    assert checked.get("ok") is (not cancel), checked
    if cancel:
        assert checked["result"]["failure_code"] == "permission_denied", checked
    else:
        assert checked["result"]["stages"]["fixture_assertions"] == "pass", checked
        assert checked["result"]["physical_authority"] is False
    pending = await client.approval_status()
    assert not pending.get("pending"), pending


async def _not_running(journey: Journey) -> bool:
    """True once no process owns the daemon's runtime directory."""
    return not DaemonInfo.discover(journey.daemon.runtime_dir).is_running
