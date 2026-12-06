# Copyright (c) Alibaba, Inc. and its affiliates.
"""R5 — the learning loop: teach → record → stop → distill → skill visible.

Progressive Trust starts at recording, so the loop only means something if each
stage survives a process boundary: the teaching session is opened inside the
daemon, steps accumulate on the daemon-owned session, distillation runs there,
and the resulting skill must be readable back through a separate RPC call. An
in-process test can hold all of that in one object graph and prove none of it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shlex
import shutil
import threading
from contextlib import AsyncExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterator

import pytest

from tests._harness.cassette_proxy import Script, answer, scripted, tool_call
from tests._harness.journey import Journey, JourneyFactory
from tests._harness.leapd import start_leapd
from tests._harness.media_replay import bind_media_response

# Journey metadata read by tools/impact.py (see test_r1_conversation.py).
SUBJECT_PATHS = (
    "src/leapflow/recording/",
    "src/leapflow/learning/",
    "src/leapflow/analysis/",
    "src/leapflow/skills/",
    "src/leapflow/engine/session/session.py",
    "src/leapflow/storage/",
)

# Distillation quality depends on the real model's output, so running it live is
# the only way to see whether a real answer still distils into a usable skill.
LIVE_SIGNAL = True

SESSION = "r5-learning"


async def _cmd(client: Any, name: str, args: str = "") -> dict[str, Any]:
    """Execute one slash command for this journey's session."""
    return await client.command_execute(name, args, session_id=SESSION)


async def _turn(journey: Journey, client: Any, message: str, workspace: str) -> list[Any]:
    """Run one turn so the teaching session has something to record."""
    events: list[Any] = []
    async for event in client.engine_chat(
        message, session_id=SESSION, workspace_root=workspace
    ):
        events.append(event)
    return events


@pytest.mark.asyncio
async def test_r5_learning_loop(journeys: JourneyFactory) -> None:
    """Teaching records, stops, distills, and leaves an inspectable skill library."""
    script = scripted(
            answer("Noted the first step."),
            answer("Noted the second step."),
            answer(
                '{"title": "Tidy invoices", '
                '"trigger_phrases": ["tidy invoices", "sort invoices"], '
                '"steps": ["List the invoice folder", "Classify by month", "Move into folders"], '
                '"parameters": [{"name": "path", "description": "invoice folder"}], '
                '"pre_conditions": [], "confidence": 0.7}'
            ),
            # The final entry repeats for every later call, so it must be a benign
            # answer. Leaving the distillation JSON last made the closing turn
            # re-read it as a reply and loop until its iteration budget ran out.
            answer("Done — nothing further needed."),
        )
    _media_script(script)
    journey = journeys(
        "r5_learning", script=script,
        deadline_s=120.0,
        # Three turns plus a possible background distillation call. Observed 3
        # calls against a real provider. A jump here is the signature of the loop
        # that used to re-read the distillation payload as a reply and run to its
        # iteration cap.
        max_llm_calls=12,
        # Observed 27k tokens against a real provider.
        max_llm_tokens=140_000,
        # Ambient replay stays off while legacy teaching opens. The media phase
        # later admits exactly one hindsight call under this same journey ceiling.
        extra_env={"LEAPFLOW_PREDICTION_ENABLED": "0"},
    )
    workspace = str(journey.workspace("learn"))
    client = journey.client()

    with journey.phase("baseline: the skill library is inspectable and starts empty"):
        listing = await _cmd(client, "skill", "list")
        assert listing.get("ok") is True, f"/skill list failed: {listing}"
        assert listing.get("view") == "skill_list"
        baseline = {str(item.get("name")) for item in listing.get("skills") or []}

    with journey.phase("open: a caller-owned turn must exist before teaching can attach to it"):
        # A malformed source command creates the real session without inference,
        # leaving one call for the later imported-document teacher evaluation.
        opening = "Let me show you something." if journey.is_live else "/teach import"
        events = await _turn(journey, client, opening, workspace)
        assert not [event for event in events if event.type == "error"], (
            "the seeding turn failed, so there is no session to teach against"
        )
        if not journey.is_live:
            assert journey.proxy.stats.call_count == 0
            assert any(event.type == "done" or event.type == "final" for event in events), events

    with journey.phase("record: /teach start enters learning mode"):
        started = await _cmd(client, "teach start", "tidy the invoice folder")
        assert started.get("session_mode") == "learning", (
            f"/teach start did not enter learning mode: {started}"
        )

    with journey.phase("status: the daemon reports the recording session honestly"):
        status = await _cmd(client, "teach status")
        assert status.get("ok") is not False, f"/teach status failed: {status}"

    with journey.phase("annotate: the user's own words are captured"):
        annotated = await _cmd(client, "annotate", "invoices go into per-month folders")
        assert annotated.get("ok") is True, f"/annotate failed: {annotated}"
        assert "invoices go into per-month folders" in annotated["message"], annotated

    with journey.phase("steps: activity accumulates on the daemon-owned session"):
        events = await _turn(journey, client, "Now sort them by month.", workspace)
        assert not [event for event in events if event.type == "error"], events
        assert any(event.type in ("done", "final") for event in events), events

    with journey.phase("stop: recording ends and reports what it captured"):
        stopped = await _cmd(client, "teach stop")
        assert stopped.get("ok") is True, f"/teach stop failed: {stopped}"
        assert stopped.get("session_mode") != "learning", (
            f"still in learning mode after /teach stop: {stopped}"
        )
        assert stopped.get("message"), "/teach stop said nothing about what it recorded"

    with journey.phase("library: skills remain listable, and nothing was corrupted"):
        after = await _cmd(client, "skill", "list")
        assert after.get("ok") is True, f"/skill list failed after teaching: {after}"
        names = {str(item.get("name")) for item in after.get("skills") or []}
        assert names >= baseline, (
            f"skills disappeared during the learning loop: {baseline - names}"
        )
        for entry in after.get("skills") or []:
            assert 0.0 <= float(entry.get("confidence", 0.0)) <= 1.0, (
                f"skill confidence is out of range: {entry}"
            )

    if journey.is_live:
        with journey.phase("still usable: a normal turn works after teaching"):
            events = await _turn(journey, client, "Thanks, that is all.", workspace)
            assert not [event for event in events if event.type == "error"]
        with journey.phase("persist: inspect completed teaching records after the daemon stops"):
            await asyncio.to_thread(journey.daemon.stop)
            await asyncio.to_thread(_assert_teaching_persistence, journey)
    else:
        await _finite_media_phases(journey, client, Path(workspace), script)
    journey.finish()


def _media_script(script: Script) -> None:
    """Fixed semantic fixtures; echo only actual request identity/evidence fields."""
    base = {"source_digest": "$request:/source_digest", "source_interval": "$request:/source_interval",
            "revision": "$request:/revision", "inspected_intervals": "$request:/inspected_intervals",
            "omitted_intervals": "$request:/omitted_intervals", "roles": [], "transitions": [], "lessons": [],
            "selected_lesson_ids": []}
    skipped = {**base, "summary": "No invoice procedure observed in the inspected keyframes",
               "decision": "skip", "reason": "The sampled indications establish no invoice procedure; temporal gaps remain unassessed",
               "negative_scope_complete": False}
    ambiguous = {**base, "summary": "An indication changes but its task meaning is unclear",
                 "decision": "ask", "reason": "The indication alone does not establish which readiness condition matters",
                 "next_questions": ["Which indication establishes readiness for your procedure?"]}
    ref = "$request:/views/0/evidence_ref"
    last_ref = "$request:/views/2/evidence_ref"
    interval = {"start_s": "$request:/views/0/interval/start_s",
                "end_s": "$request:/views/2/interval/end_s"}
    before = {"text": "Indicator is red", "basis": "observed", "evidence_refs": [ref]}
    after = {"text": "Indicator is green in the last sampled frame", "basis": "observed", "evidence_refs": [last_ref]}
    learned = {**base, "summary": "Observe an indication changing before continuing",
        "roles": [{"role_id": "indicator", "description": "User-selected readiness indication"}],
        "transitions": [{"transition_id": "readiness", "interval": interval, "roles": ["indicator"],
            "before": [before], "after": [after], "action": {"text": "Wait for the indication to change",
                "basis": "inferred", "evidence_refs": [ref, last_ref]}, "effect": after, "evidence_refs": [ref, last_ref],
            "uncertainties": ["Sparse keyframes do not establish the intervening causal action"]}],
        "lessons": [{"lesson_id": "readiness-lesson", "description": "Observe readiness before continuing",
            "kind": "procedure", "interval": interval, "transition_ids": ["readiness"], "evidence_refs": [ref, last_ref],
            "procedure": ["Observe the selected readiness indication before continuing"],
            "preconditions": ["An observable indication is available"], "postconditions": ["Readiness was observed"],
            "evidence_sufficient": True, "goal_relevance": "relevant", "novelty": "new"}],
        "decision": "learn", "reason": "A short waiting/observation condition is reusable",
        "selected_lesson_ids": ["readiness-lesson"], "value": .8, "evidence_confidence": .7}
    alignment = {"demonstration_revision": "$request:/instruction_json/demonstration_revision",
        "structural_digest": "$request:/instruction_json/structural_digest",
        "selected_workcell": "$request:/topology/selected_workcell",
        "compared_workcells": "$request:/topology/compared_workcells", "coverage": ["readiness"],
        "model_revision": "$request:/model_revision", "policy_revision": "$request:/policy_revision",
        "matches": [{"transition_id": "readiness", "status": "unresolved",
            "verification_conditions": ["Observe the actual current readiness indication"],
            "evidence_refs": ["$request:/views/0/evidence_ref"],
            "unresolved_requirements": ["No current physical indication or observation binding has been selected"]}]}
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract
    from leapflow.learning.flow_alignment import DemonstrationAlignmentContract
    from leapflow.llm.services.protocol import canonical

    def lane(contract: Any) -> str:
        # Exactly the registered codec's system schema; one PRIMARY model serves
        # both task lanes without changing production selection or wire identity.
        return "Return only the declared JSON result, not executable instructions.\nResult schema: " + canonical(contract.schemas()[1])

    script.system_turns[lane(DemonstrationUnderstandingContract())] = [answer(json.dumps(item)) for item in (skipped, ambiguous, learned)]
    camera_gap = {**alignment, "matches": [{**alignment["matches"][0],
        "unresolved_requirements": ["A declared camera is available, but the current readiness indication has not been observed"]}]}
    changed_gap = {**alignment, "matches": [{**alignment["matches"][0], "status": "blocked",
        "unresolved_requirements": ["Calibration changed and the selected camera is unavailable; obtain fresh qualified observation"]}]}
    no_camera_gap = {**alignment, "matches": [{**alignment["matches"][0], "status": "blocked",
        "unresolved_requirements": ["This workcell declares no camera; the portable waiting lesson lacks current observation"]}]}
    script.system_turns[lane(DemonstrationAlignmentContract())] = [answer(json.dumps(item)) for item in (camera_gap, changed_gap, no_camera_gap)]


async def _finite_media_phases(journey: Journey, client: Any, workspace: Path, script: Script) -> None:
    """Two declared node owners; imports still use only production governed RPCs."""
    from leapflow.hardware.lhp.permit import PermitIssuer, generate_keypair
    from leapflow.hardware.lhp.server import WRITE_MODE_PERMIT_REQUIRED
    from leapflow.hardware.skills.builtin.motion import skills as motion_skills
    from leapflow.hardware.skills.builtin.scene import Lift, Snapshot
    from leapflow.hardware.skills.builtin.sequence import skills as sequence_skills
    from tests._harness.skill_stubs import CAMERA_ID, WORKCELL_YAML, SimRgbdCamera
    from tests.test_skill_tools import _Node

    async with AsyncExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory(prefix="lfj-r5nodes-")))
        private, _ = generate_keypair()
        issuer = PermitIssuer(private)
        cell_a = {**WORKCELL_YAML, "roles": {**WORKCELL_YAML["roles"], "camera": CAMERA_ID},
                  "share_frames": True}
        nodes, endpoints = [], []
        for node_id, cell, devices in (("r5_camera", cell_a, {CAMERA_ID: SimRgbdCamera()}),
                                      ("r5_no_camera", WORKCELL_YAML, {})):
            node = _Node(root, issuer, node_id=node_id, write_mode=WRITE_MODE_PERMIT_REQUIRED,
                         cell=cell, devices=devices,
                         node_skills=(*motion_skills(), *sequence_skills(), Snapshot(), Lift()))
            stack.callback(node.registry.calibration_store.close)
            stack.push_async_callback(node.runtime.close)
            stack.push_async_callback(node.server.stop)
            host, port = await node.server.start(host="127.0.0.1", port=0)
            nodes.append(node)
            endpoints.append({"node_id": node_id, "endpoint": f"tcp://{host}:{port}"})
        await _finite_media_with_workcells(journey, client, workspace, script, nodes, endpoints, root, issuer)
        assert all(not node.sim.batches and not node.runtime.status() for node in nodes)


async def _finite_media_with_workcells(journey: Journey, client: Any, workspace: Path,
                                      script: Script, nodes: list[Any], endpoints: list[dict],
                                      node_root: Path, issuer: Any) -> None:
    """Production decoder/import/model/ownership/publication across the real RPC seam."""
    raw: list[dict] = []
    bind_media_response(journey.proxy, raw)
    source = workspace / "readiness clip.mp4"
    encoder = shutil.which("ffmpeg")
    assert encoder and shutil.which("ffprobe"), "Finite-media qualification requires real ffmpeg and ffprobe on PATH"
    process = await asyncio.create_subprocess_exec(encoder, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "lavfi", "-i", "color=c=red:s=64x64:r=5:d=1", "-f", "lavfi", "-i", "color=c=green:s=64x64:r=5:d=1",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", str(source), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    _, error = await asyncio.wait_for(process.communicate(), 15)
    assert process.returncode == 0, error.decode()
    approvals, stages = [], []
    async def human(event: Any) -> None:
        if event.type == "approval_request":
            approval = (event.metadata or {}).get("approval") or {}
            approvals.append(approval)
            await client.approval_resolve(approval["pending_id"], "allow_session", reason="isolated R5 media qualification")
        elif event.type == "thinking":
            stages.append(event.content)
    async def command(name: str, args: str = "", *, rpc: Any = None,
                      session_id: str = SESSION, root: Path = workspace,
                      on_event: Any = human) -> dict:
        from leapflow.cli.commands.router import CommandRouter

        rpc = rpc or client
        invocation = CommandRouter("daemon").parse("/" + name + (" " + args if args else ""))
        assert invocation is not None
        payload = await rpc.command_execute(invocation.command.name, invocation.args,
            session_id=session_id, on_stream_event=on_event)
        if not payload.get("stream"):
            return payload
        # Follow the ordinary TUI control-plane handoff to the public engine.
        events = []
        async for event in rpc.engine_chat(payload["prompt"], session_id=session_id, workspace_root=str(root)):
            events.append(event)
            await on_event(event)
        completions = [event for event in events if event.type == "tool_complete" and event.content == "learn_from_media"]
        assert completions, [(event.type, event.content, event.metadata) for event in events]
        key = (completions[-1].metadata or {}).get("idempotency_key")
        assert key, completions[-1].metadata
        detail = await rpc.session_execution_detail(session_id, key, workspace_root=str(root))
        assert detail.get("ok"), detail
        return detail["execution"]["result"]
    with journey.phase("primary-only media: explicit capability/locality through the normal configuration RPC"):
        for key, value in (("llm.supports_vision", "true"), ("llm.processing_location", "local")):
            configured = await command("config", f"set {key} {value}")
            assert configured.get("ok"), configured
        catalog = await command("config", "llm services show")
        assert catalog.get("ok") and not catalog.get("declarations"), catalog
    quoted = shlex.quote(str(source))
    with journey.phase("media cancel/restart: owned materialization survives without a partial skill or model call"):
        prompt = await client.command_execute("teach", f"import {quoted} --goal 'Tidy invoices'", session_id=SESSION)
        client, interrupted = await _cancel_media_import(journey, client, workspace, prompt["prompt"], human, raw)
    with journey.phase("media sparse negative: interrupted keyframes remain scoped unknown, without drafting"):
        skipped = await command("teach", f"import {quoted} --goal 'Tidy invoices'")
        assert skipped.get("ok") and skipped["results"][0]["status"] == "clarification_needed", skipped
        assert skipped["results"][0]["trajectory_id"] == interrupted["trajectory_id"]
        assert skipped.get("session_mode") != "learning" and skipped["hardware_actuated"] is False
        assert len(raw) == 1 and not _media_requests(raw, "alignment")
    with journey.phase("media ask: concise source form preserves scoped ambiguity without drafting"):
        ambiguous = await command("teach", f"{quoted} --goal 'Clarify indication'")
        assert ambiguous.get("ok") and ambiguous["results"][0]["status"] == "clarification_needed", ambiguous
        assert ambiguous["results"][0]["next_questions"] and len(raw) == 2
    with journey.phase("media workcells: explicit simulated fleet admission without ambient hardware"):
        client = await _restart_media_daemon(journey, extra_env={
            "LEAPFLOW_HARDWARE_ENABLED": "1", "LEAPFLOW_HARDWARE_PROVIDERS": "yaml",
            "LEAPFLOW_HARDWARE_DEVICES_DIR": str(workspace / "declared-devices"),
            "LEAPFLOW_HARDWARE_FLEET_NODES": json.dumps(endpoints),
            "LEAPFLOW_PREDICTION_ENABLED": "1", "LEAPFLOW_PREDICTION_BUDGET": "0",
            "LEAPFLOW_COMPARISON_BUDGET": "0", "LEAPFLOW_REPLAY_BUDGET": "0",
            "LEAPFLOW_GRADING_BUDGET": "0"})
    with journey.phase("media learn: selected visual lesson is matched before conditional publication"):
        args = (f"import {quoted} --goal 'Observe readiness' --skill readiness-check "
                "--workcell r5_camera/piper_cell")
        unaccepted = await command("teach", args)
        assert unaccepted.get("ok"), unaccepted
        assert unaccepted["results"][0]["status"] == "adaptation_required", unaccepted
        assert "skill" not in unaccepted["results"][0]
        initial_input = _alignment_input(raw[-1])
        args += " --accept-partial"
        learned = await command("teach", args)
        assert learned.get("ok"), learned
        saved = learned["results"][0]
        assert saved["trajectory_id"] == unaccepted["results"][0]["trajectory_id"]
        assert saved["status"] == "draft_saved" and saved["alignment"]["advisory_only"], saved
        assert saved["alignment"]["matches"][0]["status"] == "unresolved"
        assert saved["alignment"]["selected_workcell"] == "r5_camera/piper_cell"
        assert saved["alignment"]["compared_workcells"] == ["r5_camera/piper_cell"]
        topology = _alignment_input(raw[-1])["topology"]
        assert json.loads(topology["structure_json"])["r5_camera/piper_cell"]["roles"]["camera"]
        assert learned["hardware_actuated"] is False and len(raw) == 4
        assert len(raw[0]["messages"][-1]["content"]) == 4
        assert all(block["type"] == "image_url" for block in raw[0]["messages"][-1]["content"][1:])
        assert all(item["model"] == journey.daemon.env["LEAPFLOW_LLM_MODEL"] for item in raw)
        assert len(_media_requests(raw, "understanding")) == 3 and len(_media_requests(raw, "alignment")) == 1
        assert approvals, "The real evidence retention/egress approval route was never exercised"
    with journey.phase("media restart: retained assessment and document survive a new daemon process"):
        client = await _restart_media_daemon(journey)
    with journey.phase("media disappeared source: retry reports retrieval failure without erasing the retained draft"):
        relocated = source.with_name("temporarily unavailable.mp4")
        source.rename(relocated)
        try:
            unavailable = await command("teach", args)
            assert not unavailable.get("ok") and unavailable["failure_code"] == "source_unavailable", unavailable
            assert unavailable["hardware_actuated"] is False
            assert len(raw) == 4, "Missing input reached a model instead of returning retrieval failure"
            retained = await command("skill", "show " + saved["skill"]["name"])
            assert retained.get("ok") and retained["version"] == saved["skill"]["revision"], retained
            assert "Readiness was observed" in retained["content"]
        finally:
            relocated.rename(source)
    with journey.phase("media repeat: durable assessment and exact artifact survive daemon restart"):
        repeated = await command("teach", args)
        assert repeated.get("ok") and repeated["results"][0]["skill"] == saved["skill"], repeated
        media_calls = _media_requests(raw, "understanding") + _media_requests(raw, "alignment")
        assert len(media_calls) == 4, "Restart repeated visual understanding or alignment"
        detail = await command("skill", "show " + saved["skill"]["name"])
        assert detail.get("ok") and detail["version"] == saved["skill"]["revision"], detail
        assert detail["maturity"]["tier"] == "DRAFT"
        assert "Readiness was observed" in detail["content"]
    with journey.phase("media changed calibration/camera: stale plans refuse and only correspondence refreshes"):
        await _change_media_workcell(nodes[0], endpoints[0], node_root, issuer)
        refreshed = await command("teach", args)
        assert refreshed.get("ok") and refreshed["results"][0]["skill"] == saved["skill"], refreshed
        current = refreshed["results"][0]
        assert current["readiness"] == "requires_fresh_supervised_grounding"
        assert current["alignment"]["matches"][0]["status"] == "blocked"
        fresh_input = _alignment_input(raw[-1])
        initial_basis = json.loads(initial_input["instruction"].rsplit("\n", 1)[-1])
        fresh_basis = json.loads(fresh_input["instruction"].rsplit("\n", 1)[-1])
        assert fresh_basis["structural_digest"] != initial_basis["structural_digest"]
        assert fresh_basis["demonstration_revision"] == initial_basis["demonstration_revision"]
        assert fresh_input["understanding"] == initial_input["understanding"]
        old_cell = json.loads(initial_input["topology"]["structure_json"])["r5_camera/piper_cell"]
        new_cell = json.loads(fresh_input["topology"]["structure_json"])["r5_camera/piper_cell"]
        assert "camera" not in new_cell["roles"] and new_cell["calibration"] != old_cell["calibration"]
        retained = await command("skill", "show " + saved["skill"]["name"])
        assert retained["content"] == detail["content"] and retained["version"] == detail["version"]
        assert len(_media_requests(raw, "understanding")) == 3
        assert len(_media_requests(raw, "alignment")) == 2
    with journey.phase("primary image withdrawal: retain selected historical meaning and invalidate correspondence across RPC"):
        disabled = await command("config", "set llm.supports_vision false")
        assert disabled.get("ok"), disabled
        try:
            retained_args = (f"import --trajectory {saved['trajectory_id']} --goal 'Observe readiness' "
                             "--skill readiness-check --workcell r5_camera/piper_cell --accept-partial")
            waiting = await command("teach", retained_args)
            assert waiting.get("ok"), waiting
            preview = waiting["results"][0]
            assert preview["skill"] == saved["skill"] and preview["readiness"] == "alignment_unassessed", preview
            assert "alignment" not in preview
            assert len(_media_requests(raw, "understanding")) + len(_media_requests(raw, "alignment")) == 5
            retained = await command("skill", "show " + saved["skill"]["name"])
            assert retained["content"] == detail["content"] and retained["version"] == detail["version"], retained
        finally:
            enabled = await command("config", "set llm.supports_vision true")
            assert enabled.get("ok"), enabled
    with journey.phase("media feedback admission: seal import-only work before reserving one teacher call"):
        sealed = await client.evolution_run(session_id=SESSION, wait=True, timeout_s=15)
        assert sealed.get("ok") and sealed["job"]["status"] == "COMPLETED", sealed
        assert not journey.proxy.stats.prompts_containing("You are a trajectory evaluator with perfect hindsight.")
        client = await _restart_media_daemon(journey, extra_env={"LEAPFLOW_GRADING_BUDGET": "1"})
        assert (await client.session_resume(SESSION))["found"]
    instruction = "Confirm the indication is visible before concluding readiness"
    script.system_turns["You are a trajectory evaluator with perfect hindsight."] = [
        answer(json.dumps({"grades": [], "adaptation_verdicts": [], "skill_refinements": [{
            "invocation_id": "$request:/skill_outcomes/0/invocation/invocation_id",
            "condition": "$request:/skill_outcomes/0/postconditions/0/condition",
            "layer": "postcondition", "change_kind": "portable_procedure",
            "explanation": "The user could not establish readiness; review observation coverage",
            "instruction": instruction, "evidence_refs": "$request:/skill_outcomes/0/postconditions/0/evidence_refs",
            "transition_refs": []}]}))]
    terminal = await _concurrent_media_phase(journey, client, workspace, script, source, saved, command, approvals, stages, raw)
    expected_metrics = {"executions_total": 1, "completed": 1, "unknown": 1,
        "verified_successes": 0, "verified_outcomes": 0, "assessed_outcomes": 0,
        "document_revisions_observed": 1, "verification_coverage": 0, "success_rate": 0,
        "invalid_rows": 0, "truncated": False}
    with journey.phase("media outcome metrics: importing and a completed chat never establish task success"):
        projected = await client.evolution_run(session_id=SESSION, wait=True, timeout_s=15)
        assert projected.get("ok") and projected["effectiveness"]["available"], projected
        assert {key: projected["effectiveness"][key] for key in expected_metrics} == expected_metrics
        assert projected["job"]["status"] == "COMPLETED", projected
        proposal_id, accepted = await _accept_media_revision(journey, client, command, saved,
            terminal, detail["content"], instruction)
    with journey.phase("media feedback isolation: finalize B's import window without regrading A's invocation"):
        sealed_b = await client.evolution_run(session_id="r5-learning-second", wait=True, timeout_s=15)
        assert sealed_b.get("ok") and sealed_b["job"]["status"] == "COMPLETED", sealed_b
        assert sealed_b["job"]["session_id"] == "r5-learning-second"
        assert sealed_b["job"]["job_id"] != projected["job"]["job_id"]
        assert len(journey.proxy.stats.prompts_containing("You are a trajectory evaluator with perfect hindsight.")) == 1
    with journey.phase("accepted media revision: exact content and frozen evidence survive another daemon"):
        client = await _restart_media_daemon(journey, after_stop=lambda: _assert_feedback_queue(journey))
        assert (await client.session_resume(SESSION))["found"]
        await _assert_media_revision(journey, client, workspace, command, saved, terminal, accepted, expected_metrics)
    with journey.phase("media rollback: exact original bytes survive process replacement without republishing acceptance"):
        rolled_back = await command("skill", f"rollback {saved['skill']['name']} {saved['skill']['revision']}")
        assert rolled_back.get("ok") and rolled_back["revision"] == saved["skill"]["revision"], rolled_back
        restored = await command("skill", "show " + saved["skill"]["name"])
        assert restored["content"] == detail["content"] and len(restored["revision_history"]) == 2, restored
        assert restored["maturity"]["unverified_outcomes"] == 1
        client = await _restart_media_daemon(journey)
        assert (await client.session_resume(SESSION))["found"]
        await _assert_media_revision(journey, client, workspace, command, saved, terminal, restored, expected_metrics)
        replayed = await command("skill", "approve " + proposal_id)
        assert replayed.get("ok") and replayed["revision"] == saved["skill"]["revision"], replayed
        assert (await command("skill", "show " + saved["skill"]["name"]))["content"] == detail["content"]
    with journey.phase("media curation: disabling a restarted document updates the shared index"):
        disabled = await command("skill", "disable " + saved["skill"]["name"])
        assert disabled.get("ok"), disabled
        detail = await command("skill", "show " + saved["skill"]["name"])
        assert detail.get("ok") and detail["curation_state"] == "archived", detail
        assert detail["version"] == saved["skill"]["revision"] and detail["maturity"]["tier"] == "DRAFT"
        listing = await command("skill", "list")
        entry = next(item for item in listing["skills"] if item["name"] == saved["skill"]["name"])
        assert entry["curation_state"] == "archived", entry


async def _accept_media_revision(journey: Journey, client: Any, command: Any, saved: dict,
                                 terminal: dict, original: str, instruction: str) -> tuple[str, dict]:
    """Accept only the real teacher's proposal for the exact imported invocation."""
    outcome = terminal["metadata"]["skill_outcome"]
    assert outcome["invocation"]["document_digest"] == hashlib.sha256(original.encode()).hexdigest()
    assert f"trajectory:{saved['trajectory_id']}" in outcome["invocation"]["evidence_refs"]
    assert outcome["postconditions"][0]["evidence_refs"]
    review = await command("skill", "review")
    assert review.get("ok") and len(review["suggestion_ids"]) == 1 and instruction in review["message"], review
    proposal_id = review["suggestion_ids"][0]
    before = await command("skill", "show " + saved["skill"]["name"])
    assert before["content"] == original and not before["revision_history"], before
    foreign = await client.command_execute("skill approve", proposal_id, session_id="r5-learning-second")
    assert not foreign.get("ok"), foreign
    accepted = await command("skill", "approve " + proposal_id)
    assert accepted.get("ok") and accepted["revision"] == saved["skill"]["revision"] + 1, accepted
    after = await command("skill", "show " + saved["skill"]["name"])
    receipt = after["revision_history"][0]
    assert receipt["suggestion_id"] == proposal_id and receipt["kind"] == "runtime_refinement", receipt
    assert receipt["before_digest"] == outcome["invocation"]["document_digest"]
    assert receipt["before_task_digest"] == outcome["invocation"]["task_digest"]
    assert receipt["after_task_digest"] != receipt["before_task_digest"]
    assert receipt["after_digest"] == hashlib.sha256(after["content"].encode()).hexdigest()
    assert instruction in after["content"] and after["content"] != original
    assert after["maturity"]["document_digest"] == receipt["after_digest"]
    assert after["maturity"]["unverified_outcomes"] == after["maturity"]["verified_successes"] == 0
    assert not after["maturity"]["approval_exemption"]
    teacher_calls = journey.proxy.stats.prompts_containing("You are a trajectory evaluator with perfect hindsight.")
    assert len(teacher_calls) == 1 and "Host-owned skill_outcome:" in json.dumps(teacher_calls[0]["messages"])
    return proposal_id, after


async def _assert_media_revision(journey: Journey, client: Any, workspace: Path, command: Any,
                                 saved: dict, terminal: dict, expected: dict, metrics: dict) -> None:
    """Read fresh daemon projections; restart must not grade or rewrite frozen evidence."""
    from leapflow.domain.task import TaskSpec
    from leapflow.learning.document import SkillDocParser
    from leapflow.learning.task_artifact import validate_pair
    from leapflow.storage.skill_docs import SkillDocStore

    detail = await command("skill", "show " + saved["skill"]["name"])
    assert detail["version"] == expected["version"] and detail["content"] == expected["content"], detail
    documents = SkillDocStore(journey.daemon.profile_layout.skills_dir)
    markdown, companion = await asyncio.to_thread(documents.read_pair, saved["skill"]["name"])
    current_task = validate_pair(SkillDocParser().parse(markdown), companion)
    frozen = terminal["metadata"]["skill_outcome"]["invocation"]
    frozen_task = TaskSpec.parse(frozen["task_contract_json"])
    assert markdown == detail["content"] and current_task.revision == detail["version"]
    assert current_task.task_goal == frozen_task.task_goal
    assert frozen_task.content_digest() == frozen["task_digest"]
    assert frozen_task.revision == saved["skill"]["revision"]
    assert detail["revision_history"] == expected["revision_history"]
    assert detail["maturity"] == expected["maturity"]
    listing = await command("skill", "list")
    assert next(item for item in listing["skills"] if item["name"] == saved["skill"]["name"])["version"] == expected["version"]
    assert not (await command("skill", "review"))["suggestion_ids"]
    persisted = await client.session_detail(SESSION, workspace_root=str(workspace), message_ids=[terminal["message_id"]])
    expected_terminal = {**terminal, "metadata": {**terminal["metadata"], "truncated": False}}
    assert persisted.get("ok") and persisted["messages"] == [expected_terminal], persisted
    projected = await client.evolution_run(session_id=SESSION, wait=True, timeout_s=15)
    assert projected.get("ok") and not projected["queued"] and projected["effectiveness"]["available"], projected
    assert {key: projected["effectiveness"][key] for key in metrics} == metrics
    teacher_calls = journey.proxy.stats.prompts_containing("You are a trajectory evaluator with perfect hindsight.")
    assert len(teacher_calls) == 1, [{"task": str(call["messages"][-1]["content"])[:1500],
        "has_skill_outcome": "Host-owned skill_outcome:" in str(call["messages"])} for call in teacher_calls]


async def _concurrent_media_phase(journey: Journey, client: Any, workspace: Path, script: Script,
                                 source: Path, saved: dict, command: Any, approvals: list,
                                 stages: list, raw: list) -> dict:
    """One caller's HTTP/NL import stays isolated from another's document invocation."""
    with journey.phase("media concurrent callers: B's pending consent does not block A's skill invocation"):
        workspace_b = journey.workspace("learn-second")
        source_b = workspace_b / source.name
        shutil.copyfile(source, source_b)
        client_b = journey.client()
        session_b = "r5-learning-second"
        server_scope = _serve_media(source_b)
        source_url = server_scope.__enter__()
        # Normal model tool selection, not a source-keyword interception or a
        # second classifier. A finishes while B awaits its real human surface.
        script.model_turns["cassette-model"] = [
            tool_call("learn_from_media", sources=[{"locator": "CURRENT_SOURCE_URL"}],
                      goal="Observe readiness", skill_name="readiness-second", workcell="r5_no_camera/piper_cell",
                      accept_partial=True),
            answer("The first caller's inspection is unverified; no motion occurred."),
            answer("The second caller's portable draft was saved; no motion occurred."),
        ]
        pending, release = asyncio.Event(), asyncio.Event()
        approvals_b, stages_b = [], []

        async def human_b(event: Any) -> None:
            if event.type == "approval_request":
                approval = (event.metadata or {})["approval"]
                assert approval["action"]["session_id"] == session_b, approval
                approvals_b.append(approval)
                pending.set()
                await release.wait()
                await client_b.approval_resolve(approval["pending_id"], "allow_session", reason="isolated R5 second caller")
            elif event.type == "thinking":
                stages_b.append(event.content)

        async def natural_import() -> dict:
            events = []
            async for event in client_b.engine_chat(
                "Learn the readiness procedure in this video; save it as readiness-second. "
                "Use workcell r5_no_camera/piper_cell. I explicitly accept an incomplete portable draft. Do not execute it.\n"
                f"Source URL: {source_url}",
                session_id=session_b, workspace_root=str(workspace_b)):
                events.append(event)
                await human_b(event)
            assert not [event for event in events if event.type == "error"], events
            completions = [event for event in events if event.type == "tool_complete" and event.content == "learn_from_media"]
            assert len(completions) == 1, [(event.type, event.content) for event in events]
            key = completions[0].metadata["idempotency_key"]
            detail = await client_b.session_execution_detail(session_b, key, workspace_root=str(workspace_b))
            assert detail.get("ok"), detail
            return detail["execution"]["result"]

        task_b = asyncio.create_task(natural_import())
        wait_pending = asyncio.create_task(pending.wait())
        try:
            done, _ = await asyncio.wait((task_b, wait_pending), timeout=15, return_when=asyncio.FIRST_COMPLETED)
            if task_b in done:
                premature = await task_b
                pytest.fail(f"B completed before its human decision: {premature}")
            assert wait_pending in done, "B never reached the real consent surface"
            assert not task_b.done(), "B's human decision was not actually pending"
            count_a = len(approvals)
            stage_count_a = len(stages)
            status_a, status_b, anonymous = await asyncio.gather(
                client.status(SESSION), client_b.status(session_b), client.status())
            assert status_a["session_id"] == SESSION and status_b["session_id"] == session_b
            assert anonymous["session_id"] == "" and anonymous.get("context_used", 0) == 0
            from leapflow.domain.skill_types import SkillInvocation, UserObservationRequest, UserObservationResponse

            observations, events = [], []
            async for event in client.engine_chat(
                "/" + saved["skill"]["name"] + " inspect only; no motion",
                session_id=SESSION, workspace_root=str(workspace), observe_outcomes=True):
                events.append(event)
                if event.type != "outcome_request":
                    continue
                request = UserObservationRequest.from_mapping(event.metadata["observation"])
                observations.append(request)
                assert request.invocation.scope.session_id == SESSION
                assert request.invocation.name == saved["skill"]["name"]
                assert request.invocation.revision == saved["skill"]["revision"]
                assert request.condition == "Readiness was observed"
                before = await client.session_detail(SESSION, workspace_root=str(workspace))
                assert before.get("ok"), before
                assert not _invocation_terminals(before, request.invocation.invocation_id)
                response = UserObservationResponse(request.request_id, request.invocation.invocation_id,
                    request.invocation.scope, request.condition, "", "unknown").to_dict()
                owner = event.metadata["request_id"]
                assert not (await client_b.outcome_respond("second-callers-turn", response))["ok"]
                assert (await client.outcome_respond(owner, response))["ok"]
                assert not (await client.outcome_respond(owner, response))["ok"]
            assert not [event for event in events if event.type == "error"], events
            assert len(observations) == 1, events
            persisted = await client.session_detail(SESSION, workspace_root=str(workspace))
            assert persisted.get("ok"), persisted
            terminals = _invocation_terminals(persisted, observations[0].invocation.invocation_id)
            assert len(terminals) == 1, persisted
            terminal = terminals[0]
            outcome = terminal["metadata"]["skill_outcome"]
            assert SkillInvocation.from_mapping(outcome["invocation"]) == observations[0].invocation
            assert outcome["terminal_status"] == "completed" and outcome["task_status"] == "unknown"
            assert not outcome["verified_success"] and outcome["side_effect_state"] == "none"
            assert outcome["postconditions"][0]["basis"] == "user_observed"
            assert "Skill outcome" in terminal["content"] and "unverified" in terminal["content"]
            assert not task_b.done(), "A's turn resolved B's pending approval"
            assert len(approvals) == count_a and len(stages) == stage_count_a
            assert journey.proxy.stats.prompts_containing("Readiness was observed"), "Document was not injected into the ordinary model turn"
            detail = await command("skill", "show " + saved["skill"]["name"])
            assert detail["maturity"]["tier"] == "DRAFT", detail
            release.set()
            learned_b = await asyncio.wait_for(task_b, 30)
        finally:
            release.set()
            if not task_b.done():
                task_b.cancel()
            if not wait_pending.done():
                wait_pending.cancel()
            await asyncio.gather(task_b, wait_pending, return_exceptions=True)
            await asyncio.to_thread(server_scope.__exit__, None, None, None)
        assert learned_b.get("ok") and learned_b["hardware_actuated"] is False, learned_b
        saved_b = learned_b["results"][0]
        assert saved_b["status"] == "draft_saved" and saved_b["skill"]["name"] == "readiness-second", saved_b
        assert saved_b["trajectory_id"] != saved["trajectory_id"], "Equivalent bytes shared private caller evidence"
        input_a = _alignment_input(_media_requests(raw, "alignment")[0])
        assert saved_b["alignment"]["selected_workcell"] == "r5_no_camera/piper_cell"
        assert saved_b["alignment"]["compared_workcells"] == ["r5_no_camera/piper_cell"]
        assert saved_b["alignment"]["matches"][0]["status"] == "blocked"
        assert saved_b["alignment"]["matches"][0]["unresolved"]
        input_b = _alignment_input(_media_requests(raw, "alignment")[-1])
        assert input_b["understanding"]["source_digest"] == input_a["understanding"]["source_digest"]
        topology_b = input_b["topology"]
        assert "camera" not in json.loads(topology_b["structure_json"])["r5_no_camera/piper_cell"]["roles"]
        # Same source/semantic fixture, distinct justified current observation gaps.
        assert input_b["understanding"]["transitions"] == input_a["understanding"]["transitions"]
        basis_a = json.loads(input_a["instruction"].rsplit("\n", 1)[-1])
        basis_b = json.loads(input_b["instruction"].rsplit("\n", 1)[-1])
        assert basis_b["structural_digest"] != basis_a["structural_digest"]
        assert approvals_b and stages_b
        assert len(approvals) == count_a and len(stages) == stage_count_a, "B's stream leaked into A's client"
        history_a, history_b = await asyncio.gather(client.session_history(session_id=SESSION),
            client_b.session_history(session_id=session_b))
        assert "save it as readiness-second" not in str(history_a.get("messages"))
        assert "inspect only; no motion" not in str(history_b.get("messages"))
        assert len(_media_requests(raw, "understanding")) + len(_media_requests(raw, "alignment")) == 7
        return terminal


async def _change_media_workcell(node: Any, endpoint: dict, root: Path, issuer: Any) -> None:
    """Operator-owned simulated changes through actual declaration/permit/LHP seams."""
    from leapflow.hardware.lhp.client import SocketLhpClient
    from leapflow.hardware.lhp.permit import request_digest
    from tests._harness.skill_stubs import CAMERA_ID, SEQUENCE, WORKCELL_ID, WORKCELL_YAML, move_by, write_workcell

    wire = SocketLhpClient(endpoint["endpoint"], client_name="r5-simulated-operator")
    try:
        await wire.connect()
        planned = await wire.request("skill.plan", {"workcell": WORKCELL_ID, "skill": SEQUENCE, "args": move_by(10)})
        assert "plan" in planned, planned
        # The operator changes calibration, not the learner or its suggested chain.
        node.registry.calibrate("tcp.offset", pose={"x": 0, "y": 0, "z": 125})
        permit = issuer.issue(audience=endpoint["node_id"], session_id="r5-operator", workspace="r5-simulated",
            approval_id="explicit-stale-plan-fixture", digest=planned["permit_digest"]).to_dict()
        stale = await wire.request("skill.execute", {"plan_digest": planned["plan"]["digest"], "permit": permit})
        assert stale["outcome"]["failure_code"] == "plan_stale", stale
        assert stale["outcome"]["side_effect_state"] == "none"
        # Remove the camera role through a digest-bound, one-shot owner reload.
        write_workcell(root / endpoint["node_id"] / "workcells", WORKCELL_YAML)
        preview = await wire.request("skill.reload", {"workcell": WORKCELL_ID})
        binding = preview["reload"]["request"]
        reload_permit = issuer.issue(audience=endpoint["node_id"], session_id="r5-operator", workspace="r5-simulated",
            approval_id="explicit-camera-removal-fixture", digest=request_digest("skill.reload", binding)).to_dict()
        applied = await wire.request("skill.reload", {**binding, "permit": reload_permit})
        assert applied["reload"]["applied"] and applied["reload"]["invalidated_plans"] == 1, applied
        assert applied["reload"]["node_session_unchanged"]
        node.registry.devices.pop(CAMERA_ID)
        expired = await wire.request("skill.execute", {"plan_digest": planned["plan"]["digest"], "permit": permit})
        assert expired["outcome"]["failure_code"] == "plan_unknown", expired
        refused = await wire.request("skill.plan", {"workcell": WORKCELL_ID, "skill": "perceive.snapshot",
            "args": {"camera": "camera"}, "share_frames": True})
        assert refused["outcome"]["failure_code"] == "skill_unavailable", refused
        assert refused["outcome"]["side_effect_state"] == "none"
        assert not node.sim.batches and not node.runtime.status()
    finally:
        await wire.close()


def _media_requests(requests: list[dict], task: str) -> list[dict]:
    """Inspect typed request fields; all calls retain the same actual PRIMARY model."""
    selected = []
    for request in requests:
        content = request["messages"][-1].get("content")
        if not isinstance(content, list):
            continue
        data = _alignment_input(request)
        if (task == "alignment" and "topology" in data) or (task == "understanding" and "source_digest" in data):
            selected.append(request)
    return selected


def _alignment_input(request: dict) -> dict:
    """Inspect actual model input; no domain result or node state is manufactured."""
    blocks = request["messages"][-1]["content"]
    return json.loads(next(item["text"] for item in blocks if item["type"] == "text"))


def _invocation_terminals(detail: dict, invocation_id: str) -> list[dict]:
    """Read exact persisted final messages, not a current-engine or tool-success proxy."""
    return [message for message in detail["messages"]
            if (message.get("metadata", {}).get("skill_invocation") or {}).get("invocation_id") == invocation_id
            and message["metadata"].get("message_kind") == "final"]


async def _cancel_media_import(journey: Journey, client: Any, workspace: Path, prompt: str,
                               human: Any, raw: list) -> tuple[Any, dict]:
    """Cancel at real egress consent, then inspect durable production checkpoints."""
    events, cancelled = [], []
    async for event in client.engine_chat(prompt, session_id=SESSION, workspace_root=str(workspace)):
        events.append(event)
        if event.type == "approval_request" and event.metadata["approval"]["action"]["metadata"].get("platform") == "model_services":
            cancelled.append(event.metadata["approval"]["pending_id"])
            assert await client.engine_cancel(event.metadata["request_id"])
        else:
            await human(event)
    assert len(cancelled) == 1 and not raw, events
    assert any(event.type == "error" and "cancel" in event.content.lower() for event in events), events
    assert not [event for event in events if event.type == "tool_complete" and event.content == "learn_from_media"]
    assert not (await client.approval_resolve(cancelled[0], "allow_session"))["ok"]
    interrupted = {}

    def inspect() -> None:
        from leapflow.cache.manager import CacheManager
        from leapflow.evolution.artifact_store import ContentAddressedArtifactStore
        from leapflow.layout import workspace_id_for_path
        from leapflow.storage.trajectory_store import TrajectoryStore

        layout = journey.daemon.profile_layout
        _assert_teaching_persistence(journey)
        store = TrajectoryStore(layout.duckdb_path)
        try:
            records = [row for row in store.list_trajectories() if "demonstration_import" in row["metadata"]]
            assert len(records) == 1, records
            record = store.load_trajectory(records[0]["id"])
            header = record.metadata["demonstration_import"]
            assert header["stage"] == "interrupted" and record.steps == []
            assert header["scope"] == {"profile_id": journey.daemon.profile,
                "workspace_id": workspace_id_for_path(workspace), "session_id": SESSION}
            artifacts = ContentAddressedArtifactStore(layout.evolution_artifacts_dir)
            manifest = json.loads(artifacts.get_bytes(header["manifest"]["artifact_id"], max_bytes=1048576))
            assert manifest["retention_consented"] and manifest["admission"]["admitted"]
            assert manifest["scope"] == header["scope"]
            assert manifest["understanding_json"] == manifest["assessment_json"] == manifest["result_json"] == ""
            assert [item["kind"] for item in manifest["artifacts"]] == ["source", "image", "image", "image"]
            interrupted.update(manifest)
            assert not list(layout.skills_dir.rglob("SKILL.md"))
            cache = CacheManager(layout.cache, profile_id=journey.daemon.profile)
            assert cache.list_entries(category="media_learning") == []
        finally:
            store.close()

    restarted = await _restart_media_daemon(journey, after_stop=inspect)
    assert (await restarted.session_resume(SESSION))["found"]
    return restarted, interrupted


async def _restart_media_daemon(journey: Journey, *, after_stop: Any = None,
                                extra_env: dict[str, str] | None = None) -> Any:
    """Restart the real process under unchanged isolated profile and model bindings."""
    old_daemon = journey.daemon
    old_pid = old_daemon.info().pid
    await asyncio.to_thread(old_daemon.stop)
    if after_stop is not None:
        await asyncio.to_thread(after_stop)
    restarted = await asyncio.to_thread(start_leapd, root=old_daemon.data_dir.parent,
        llm_base_url=journey.proxy.base_url, profile=old_daemon.profile,
        llm_model=old_daemon.env["LEAPFLOW_LLM_MODEL"],
        extra_env={"LEAPFLOW_TOOLS_RIPGREP_AUTOINSTALL": "0",
                   **{key: value for key, value in old_daemon.env.items() if key.startswith("LEAPFLOW_HARDWARE_")
                      or key in ("LEAPFLOW_PREDICTION_ENABLED", "LEAPFLOW_PREDICTION_BUDGET",
                                 "LEAPFLOW_COMPARISON_BUDGET", "LEAPFLOW_REPLAY_BUDGET", "LEAPFLOW_GRADING_BUDGET")},
                   **(extra_env or {})})
    old_daemon.process = restarted.process
    old_daemon.env = restarted.env
    assert restarted.info().is_healthy and restarted.info().pid != old_pid
    return journey.client()


@contextmanager
def _serve_media(source: Path) -> Iterator[str]:
    """Actual bounded HTTP response, with network policy/consent still production-owned."""
    content = source.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/video":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *_: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/video"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _assert_feedback_queue(journey: Journey) -> None:
    """Inspect finalized caller jobs while no daemon owns the evidence database."""
    import duckdb

    with duckdb.connect(str(journey.daemon.profile_layout.duckdb_path), read_only=True) as database:
        jobs = database.execute("SELECT job_id, session_id, status, from_sequence, through_sequence "
                                "FROM evolution_teacher_jobs ORDER BY created_at").fetchall()
    assert jobs and all(row[2] == "COMPLETED" for row in jobs), jobs


def _assert_teaching_persistence(journey: Journey) -> None:
    """Inspect real completed teaching records while no daemon owns the database."""
    from leapflow.storage.session_store import LearningSessionStore
    from leapflow.storage.trajectory_store import TrajectoryStore

    path = journey.daemon.profile_layout.duckdb_path
    trajectories = TrajectoryStore(path)
    sessions = None
    try:
        sessions = LearningSessionStore(path)
        records = [row for row in trajectories.list_trajectories()
                   if "demonstration_import" not in row["metadata"]]
        assert len(records) == 1, records
        summary = records[0]
        trajectory = trajectories.load_trajectory(summary["id"])
        assert trajectory is not None, summary
        assert trajectory.end_time is not None and trajectory.end_time >= trajectory.start_time
        assert trajectory.step_count == summary["step_count"], summary
        session = sessions.find_by_trajectory(trajectory.trajectory_id)
        assert session is not None and session["status"] == "completed", session
        assert session["goal"] == "tidy the invoice folder", session
        assert session["end_time"] is not None and session["end_time"] >= session["start_time"], session
    finally:
        if sessions is not None:
            sessions.close()
        trajectories.close()
