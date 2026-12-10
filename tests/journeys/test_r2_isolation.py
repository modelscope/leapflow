# Copyright (c) Alibaba, Inc. and its affiliates.
"""R2 — concurrency and session identity across two workspaces on one daemon.

Several TUIs in different workspaces sharing one leapd is a supported way to use
LeapFlow, not an edge case, and it is the scenario a single-session test cannot
observe at all. Every incident in this area shipped with a green suite: a second
client adopted the first's session id, sent it with its own workspace, and was
rejected on every turn.

Phases: two sessions in two workspaces → interleaved turns → cross-read status,
history and usage → an anonymous status reveals nobody → cross-workspace reuse is
refused with an actionable message.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest

from tests._harness.cassette_proxy import answer, scripted
from tests._harness.journey import JourneyFactory

# Journey metadata read by tools/impact.py (see test_r1_conversation.py).
SUBJECT_PATHS = (
    "src/leapflow/daemon/",
    "src/leapflow/engine/",
    "src/leapflow/cli/",
)

# Concurrency and identity behaviour can shift with real provider latency, which
# is exactly the condition under which cross-client leakage appeared.
LIVE_SIGNAL = True

SESSION_A = "r2-client-a"
SESSION_B = "r2-client-b"


async def _provider_context_two_owned_tuis_without_cassette_rebaseline(scratch: Path) -> None:
    """Two real terminals exercise history, config, cancellation and resume offline."""
    import tempfile
    import threading
    from tests._harness.cassette import CassetteStore
    from tests._harness.cassette_proxy import CassetteProxy, SEED
    from tests._harness import leapd as harness

    blocked, release = threading.Event(), threading.Event()
    requests = []
    class LocalProvider(CassetteProxy):
        def _resolve(self, key, payload, *, stream, model):
            requests.append(payload)
            latest = next((str(message.get("content", "")) for message in reversed(payload.get("messages") or [])
                           if message.get("role") == "user" and str(message.get("content", "")).startswith(
                               ("A-constraint", "B-constraint", "WAIT-A", "B remains", "A resumes", "Initialize"))), "")
            if latest == "WAIT-A":
                blocked.set()
                release.wait(timeout=20)
            return answer("Local response: " + latest[-100:]).render(stream=stream, model=model)
    # This proxy serves fixtures directly and never records or consults existing cassettes.
    with LocalProvider(CassetteStore(scratch / "unused-cassettes"), mode=SEED,
                       max_calls=14, max_tokens=160_000) as proxy:
        with tempfile.TemporaryDirectory(prefix="lf-context-", dir="/tmp") as directory:
            daemon = await asyncio.to_thread(harness.start_leapd, root=Path(directory).resolve(),
                llm_base_url=proxy.base_url, extra_env={"LEAPFLOW_HARDWARE_ENABLED": "0",
                    "LEAPFLOW_LLM_MODEL": None, "LEAPFLOW_LLM_CONTEXT_LENGTH": None})
            terminals = []
            try:
                client = daemon.client()
                workspaces = [daemon.workspace("alpha"), daemon.workspace("beta")]
                await asyncio.gather(*(_turn(client, "Initialize " + session, session_id=session,
                    workspace=str(workspace)) for workspace, session in zip(workspaces, (SESSION_A, SESSION_B))))
                for workspace, session in zip(workspaces, (SESSION_A, SESSION_B)):
                    terminals.append(harness.TuiTerminal(daemon, workspace, session))
                async def ready():
                    return all("Ask LeapFlow" in terminal.drain() for terminal in terminals)
                await harness.await_for(ready, timeout_s=20, what="both isolated terminal prompts")
                await _context_terminal_turns(client, terminals, workspaces)
                a, b = terminals
                a.send("WAIT-A\r")
                async def waiting():
                    a.drain()
                    b.drain()
                    return blocked.is_set()
                await harness.await_for(waiting, timeout_s=15, what="A's owned provider request")
                before = await client.status(SESSION_B)
                b.send("B remains usable\r")
                async def b_finished():
                    a.drain()
                    b.drain()
                    status = await client.status(SESSION_B)
                    return status["session_turn_count"] > before["session_turn_count"]
                await harness.await_for(b_finished, timeout_s=15, what="B completes while A waits")
                a.send("/cancel\r")
                async def cancelled():
                    return "cancelled" in a.drain().lower()
                await harness.await_for(cancelled, timeout_s=10, what="A's actionable cancellation")
                release.set()
                assert (await client.status(SESSION_B))["session_id"] == SESSION_B
                assert "WAIT-A" not in str((await client.session_history(session_id=SESSION_B))["messages"])
                await _context_terminal_config_resume(client, daemon, terminals, workspaces)
                resumed_requests = [request for request in requests if request.get("model") == "context-mock-changed"
                    and "A resumes its original constraints" in json.dumps(request.get("messages"))]
                assert resumed_requests, "the resumed turn never reached the configured provider generation"
                resumed_history = json.dumps(resumed_requests[-1]["messages"], ensure_ascii=False)
                for index in range(3):
                    assert f"A-constraint-{index} Ω stays original" in resumed_history
                assert "B-constraint" not in resumed_history
                assert not proxy.stats.misses and not proxy.stats.budget_exceeded
                assert not proxy.stats.token_budget_exceeded and proxy.stats.total_tokens <= 160_000
                assert requests and not any("cache_control" in json.dumps(request) for request in requests)
            except AssertionError as exc:
                states = await asyncio.gather(client.status(SESSION_A), client.status(SESSION_B))
                raise AssertionError(f"{exc}\nStates: {states}\nTerminals: "
                    + "\n".join(terminal.drain() for terminal in terminals)
                    + "\nDaemon: " + daemon.tail_log()) from exc
            finally:
                release.set()
                for terminal in terminals:
                    terminal.close()
                await asyncio.to_thread(daemon.stop)


async def _context_terminal_turns(client, terminals, workspaces) -> None:
    from tests._harness.leapd import await_for

    for index in range(3):
        before = await asyncio.gather(client.status(SESSION_A), client.status(SESSION_B))
        for label, terminal in zip(("A", "B"), terminals):
            terminal.send(f"{label}-constraint-{index} Ω stays original\r")
        async def finished():
            for terminal in terminals:
                terminal.drain()
            states = await asyncio.gather(client.status(SESSION_A), client.status(SESSION_B))
            return all(state["session_turn_count"] > old["session_turn_count"] for state, old in zip(states, before))
        await await_for(finished, timeout_s=20, what="independent concurrent terminal turns")
    for session, foreign, workspace, terminal in zip((SESSION_A, SESSION_B), ("B", "A"), workspaces, terminals):
        status = await client.status(session)
        assert status["session_id"] == session and status["context_used"] > 0
        usage = await client.usage_summary(session)
        assert usage["ok"] and usage["total_tokens"] > 0
        assert usage["context_length"] == status["llm_context_length"]
        assert usage["turn_count"] == status["session_turn_count"]
        assert usage == await client.command_execute("usage", session_id=session)
        history = await client.session_history(session_id=session)
        assert f"{foreign}-constraint" not in str(history["messages"])
        offset = len(terminal.drain())
        terminal.send("/status\r")
        async def rendered():
            text = terminal.drain()[offset:]
            return session in text and str(workspace) in text and "Context:" in text
        await await_for(rendered, timeout_s=10, what="terminal's own context/status rendering")
        offset = len(terminal.drain())
        terminal.send("/usage\r")
        async def usage_rendered():
            text = terminal.drain()[offset:]
            return "Input tokens:" in text and "Context:" in text and "No active engine" not in text
        await await_for(usage_rendered, timeout_s=10, what="terminal's own usage rendering")
    assert not (await client.usage_summary())["ok"]


async def _context_terminal_config_resume(client, daemon, terminals, workspaces) -> None:
    from tests._harness.leapd import TuiTerminal, await_for

    for key, value in (("llm.context_length", "128000"), ("llm.model", "context-mock-changed")):
        result = await client.command_execute("config", f"set {key} {value}", session_id=SESSION_B)
        assert result.get("ok"), result
    for session in (SESSION_A, SESSION_B):
        status = await client.status(session)
        assert status["session_id"] == session
        assert status["model"] == "context-mock-changed" and status["llm_context_length"] == 128000
        usage = await client.usage_summary(session)
        assert usage["model"] == "context-mock-changed" and usage["context_length"] == 128000
    terminals[0].close()
    terminals[0] = TuiTerminal(daemon, workspaces[0], SESSION_A)
    async def resumed():
        return "Ask LeapFlow" in terminals[0].drain()
    await await_for(resumed, timeout_s=20, what="A resumes on the still-shared daemon")
    previous = (await client.status(SESSION_A))["session_turn_count"]
    terminals[0].send("A resumes its original constraints\r")
    async def complete():
        terminals[0].drain()
        return (await client.status(SESSION_A))["session_turn_count"] > previous
    await await_for(complete, timeout_s=15, what="resumed A's next turn")
    assert "B-constraint" not in str((await client.session_history(session_id=SESSION_A))["messages"])


async def _turn(client: Any, message: str, *, session_id: str, workspace: str) -> list[Any]:
    """Run one turn to completion and return its stream events."""
    events: list[Any] = []
    async for event in client.engine_chat(
        message, session_id=session_id, workspace_root=workspace
    ):
        events.append(event)
    return events


@pytest.mark.asyncio
async def test_r2_two_workspaces_stay_isolated(journeys: JourneyFactory) -> None:
    """Two clients on one daemon never see each other's session, usage, or turns."""
    script = scripted(
        answer("Workspace A acknowledged."), answer("Workspace B acknowledged."),
        answer("Still workspace A."), answer("Still workspace B."))
    journey = journeys(
        "r2_isolation",
        script=script,
        deadline_s=90.0,
        # Six turns across two clients. Observed 8 calls against a real provider.
        max_llm_calls=14,
        # Observed 72k tokens against a real provider (~8.9k prompt per call).
        max_llm_tokens=160_000,
    )
    workspace_a = journey.workspace("alpha")
    workspace_b = journey.workspace("beta")
    client_a = journey.client()
    client_b = journey.client()

    with journey.phase("cross-process: the daemon really is another process"):
        boot = await client_a.status()
        assert boot["pid"] != os.getpid(), (
            "status() reported this test's pid — the journey is not exercising a "
            "separate daemon process, so no cross-process contract is being tested"
        )
        assert boot["session_id"] == "", (
            "an anonymous caller must receive no session identity; reporting one "
            "is how a fresh client adopts another client's session"
        )

    if not journey.is_live:
        with journey.phase("provider context: owned terminals, usage, cancellation, config and resume"):
            await _provider_context_two_owned_tuis_without_cassette_rebaseline(journey.daemon.data_dir)

    with journey.phase("first turns: each client opens its own session"):
        events_a = await _turn(
            client_a, "Hello from A.", session_id=SESSION_A, workspace=str(workspace_a)
        )
        events_b = await _turn(
            client_b, "Hello from B.", session_id=SESSION_B, workspace=str(workspace_b)
        )
        for label, events in (("A", events_a), ("B", events_b)):
            errors = [event.content for event in events if event.type == "error"]
            assert not errors, f"client {label} turn failed: {errors}"

    with journey.phase("identity: each status reports only its own caller"):
        status_a = await client_a.status(SESSION_A)
        status_b = await client_b.status(SESSION_B)
        assert status_a["session_id"] == SESSION_A
        assert status_b["session_id"] == SESSION_B
        assert status_a["session_id"] != status_b["session_id"]
        for client, session, workspace, status in (
                (client_a, SESSION_A, workspace_a, status_a), (client_b, SESSION_B, workspace_b, status_b)):
            payload = await client.command_execute("status", session_id=session)
            assert payload["session_id"] == session and payload["cwd"] == str(workspace)
            assert payload["context_used"] == status["context_used"]
            assert payload["context_length"] == status["llm_context_length"]
            assert payload["turn_count"] == status["session_turn_count"]

    with journey.phase("anonymous status still reveals nobody after both are live"):
        anonymous = await client_a.status()
        assert anonymous["session_id"] == "", (
            "with two live sessions the daemon answered an unscoped status with a "
            "session identity — that value belongs to whichever session ran last"
        )
        assert anonymous.get("context_used", 0) == 0, (
            "unscoped status reported per-session context usage that belongs to "
            "some other client"
        )
        payload = await client_a.command_execute("status")
        assert payload["session_id"] == payload["cwd"] == ""
        assert payload["context_used"] == payload["turn_count"] == 0
        missing = await client_a.command_execute("status", session_id="never-opened")
        assert missing["session_id"] == "" and missing["context_used"] == 0

    with journey.phase("history: neither client can read the other's conversation"):
        history_a = await client_a.session_history(session_id=SESSION_A)
        history_b = await client_b.session_history(session_id=SESSION_B)
        blob_a = str(history_a.get("messages") or [])
        blob_b = str(history_b.get("messages") or [])
        assert "Hello from A." in blob_a
        assert "Hello from B." in blob_b
        assert "Hello from B." not in blob_a, "client A can read client B's conversation"
        assert "Hello from A." not in blob_b, "client B can read client A's conversation"

    with journey.phase("concurrent turns: interleaving does not cross-contaminate"):
        results = await asyncio.gather(
            _turn(client_a, "Second A turn.", session_id=SESSION_A, workspace=str(workspace_a)),
            _turn(client_b, "Second B turn.", session_id=SESSION_B, workspace=str(workspace_b)),
        )
        for label, events in zip(("A", "B"), results):
            errors = [event.content for event in events if event.type == "error"]
            assert not errors, f"concurrent turn for client {label} failed: {errors}"

        after_a = await client_a.status(SESSION_A)
        after_b = await client_b.status(SESSION_B)
        assert after_a["session_id"] == SESSION_A
        assert after_b["session_id"] == SESSION_B

        final_a = await client_a.session_history(session_id=SESSION_A)
        assert "Second B turn." not in str(final_a.get("messages") or []), (
            "a concurrent turn from client B landed in client A's session"
        )

    if not journey.is_live:
        with journey.phase("specialist fixtures: caller workspace, approvals and catalog churn stay isolated"):
            script.turns.append(answer('{"selected_id":"a","rationale":"workspace A fixture"}'))
            await _specialist_isolation(journey, client_a, client_b, workspace_a, workspace_b)
        script.model_turns["cassette-model"] = [answer("Inspection finished; human evidence determines the outcome.")]
        await _human_outcome_isolation(journey, client_a, client_b, workspace_a, workspace_b)

    with journey.phase("workspace binding: reuse from another workspace is refused"):
        events = await _turn(
            client_b, "Steal A's session.", session_id=SESSION_A, workspace=str(workspace_b)
        )
        errors = [event for event in events if event.type == "error"]
        assert errors, (
            "reusing session A from workspace B was accepted — a session is bound "
            "to the workspace of its first request"
        )
        metadata = errors[0].metadata or {}
        assert metadata.get("workspace_mismatch") is True, (
            f"refusal was not classified as a workspace mismatch: {metadata}"
        )
        assert metadata.get("session_id") == SESSION_A
        assert str(workspace_a) in str(metadata.get("expected_workspace_root", "")), (
            "the refusal must name the workspace the session is bound to, since "
            "an explicit --resume into another workspace is the only legitimate cause"
        )

    if not journey.is_live:
        suggestion_id = await _runtime_refinement_isolation(
            journey, script, client_a, client_b, workspace_a, workspace_b)
        await _outcome_restart(journey, client_a, client_b, workspace_a, workspace_b,
                               suggestion_id=suggestion_id)
    journey.finish()


async def _human_outcome_isolation(journey: Any, client_a: Any, client_b: Any,
                                   workspace_a: Path, workspace_b: Path) -> None:
    """Real session engines ask the owning human before persisting exact outcomes."""
    from leapflow.learning.document import SkillDocument, canonical_metadata
    from leapflow.storage.skill_docs import SkillDocStore

    # A hand-authored input artifact; no outcome, engine or observer wiring is fabricated.
    store = SkillDocStore(journey.daemon.profile_layout.skills_dir)
    store.save(SkillDocument(name="inspect-relation", description="Inspect without changing anything",
        instructions=["Observe only. Do not actuate hardware or change files."],
        postconditions=["Desired relation holds"], metadata=canonical_metadata({}, revision=3,
            skill_id="r2-relation-doc", source="learned")))
    pending, release = asyncio.Event(), asyncio.Event()
    count = journey.proxy.stats.call_count
    with journey.phase("human outcomes: A's unanswered observation does not block B"):
        task = asyncio.create_task(_observe_relation(client_a, SESSION_A, workspace_a, "satisfied", pending, release))
        wait_pending = asyncio.create_task(pending.wait())
        try:
            done, _ = await asyncio.wait((task, wait_pending), timeout=15, return_when=asyncio.FIRST_COMPLETED)
            assert wait_pending in done and not task.done(), "A never waited for an actual human observation"
            detail = await client_a.session_detail(SESSION_A, workspace_root=str(workspace_a))
            assert not [m for m in detail["messages"] if (m.get("metadata") or {}).get("skill_outcome")]
            events_b = await _turn(client_b, "B proceeds while A observes.", session_id=SESSION_B, workspace=str(workspace_b))
            assert not [e for e in events_b if e.type in ("error", "outcome_request")]
            assert not task.done(), "B accidentally answered A's observation"
            status_a, status_b = await asyncio.gather(client_a.status(SESSION_A), client_b.status(SESSION_B))
            assert status_a["session_id"] == SESSION_A and status_b["session_id"] == SESSION_B
            release.set()
            first = await asyncio.wait_for(task, 15)
        finally:
            release.set()
            task.cancel()
            wait_pending.cancel()
            await asyncio.gather(task, wait_pending, return_exceptions=True)
    with journey.phase("human outcomes: violated and unknown remain distinct across callers"):
        second = await _observe_relation(client_a, SESSION_A, workspace_a, "violated")
        third = await _observe_relation(client_b, SESSION_B, workspace_b, "unknown")
        assert len({o["invocation"]["invocation_id"] for o in (first, second, third)}) == 3
        assert len({o["invocation"]["document_digest"] for o in (first, second, third)}) == 1
        from leapflow.cli.commands.router import CommandRouter

        invocation = CommandRouter("daemon").parse("/skill show inspect-relation")
        assert invocation is not None
        shown = await client_a.command_execute(invocation.command.name, invocation.args, session_id=SESSION_A)
        assert shown.get("ok"), shown
        maturity = shown["maturity"]
        assert maturity["verified_successes"] == 1 and maturity["verified_failures"] == 1
        assert maturity["unverified_outcomes"] == 1 and not maturity["approval_exemption"]
        assert shown["version"] == 3 and journey.proxy.stats.call_count == count + 4
        histories = await asyncio.gather(client_a.session_detail(SESSION_A, workspace_root=str(workspace_a)),
            client_b.session_detail(SESSION_B, workspace_root=str(workspace_b)))
        for detail, session, expected in zip(histories, (SESSION_A, SESSION_B), (2, 1)):
            envelopes = [(m.get("metadata") or {}).get("skill_outcome") for m in detail["messages"]]
            envelopes = [o for o in envelopes if o]
            assert len(envelopes) == expected
            assert all(o["invocation"]["scope"]["session_id"] == session for o in envelopes)
    await _unattended_and_cancelled_outcomes(journey, client_a, client_b, workspace_a, workspace_b)


async def _unattended_and_cancelled_outcomes(
    journey: Any, client_a: Any, client_b: Any, workspace_a: Path, workspace_b: Path,
) -> None:
    with journey.phase("human outcomes: unattended caller completes unverified without a prompt"):
        events = await asyncio.wait_for(_turn(client_b, "/inspect-relation unattended",
            session_id=SESSION_B, workspace=str(workspace_b)), 15)
        assert not [e for e in events if e.type in ("outcome_request", "error")]
        detail = await client_b.session_detail(SESSION_B, workspace_root=str(workspace_b))
        outcomes = [m["metadata"]["skill_outcome"] for m in detail["messages"]
            if (m.get("metadata") or {}).get("skill_outcome")]
        assert len(outcomes) == 2
        unattended = outcomes[-1]
        assert unattended["terminal_status"] == "completed" and unattended["task_status"] == "unknown"
        assert not unattended["verified_success"]
        assert unattended["postconditions"][0]["basis"] == "unverified"
    with journey.phase("human outcomes: cancel pending observation without a late positive result"):
        from leapflow.domain.skill_types import UserObservationRequest, UserObservationResponse

        owner, question = await _cancel_from_two_tuis(journey, client_a, client_b, workspace_a, workspace_b)
        assert isinstance(question, UserObservationRequest)
        late = UserObservationResponse(question.request_id, question.invocation.invocation_id,
            question.invocation.scope, question.condition, "observed subject", "satisfied")
        assert not (await client_a.outcome_respond(owner, late.to_dict()))["ok"]
        detail = await client_a.session_detail(SESSION_A, workspace_root=str(workspace_a))
        outcomes = [m["metadata"]["skill_outcome"] for m in detail["messages"]
            if (m.get("metadata") or {}).get("skill_outcome")]
        matching = [o for o in outcomes if o["invocation"]["invocation_id"] == question.invocation.invocation_id]
        assert len(outcomes) == 3 and len(matching) == 1
        assert matching[0]["terminal_status"] == "cancelled"
        assert matching[0]["task_status"] == "unknown" and not matching[0]["verified_success"]
        assert matching[0]["side_effect_state"] == "none"
        assert (await client_b.status(SESSION_B))["session_id"] == SESSION_B


async def _cancel_from_two_tuis(journey: Any, client_a: Any, client_b: Any,
                                workspace_a: Path, workspace_b: Path) -> tuple[str, Any]:
    """Real terminal clients share leapd while only A's observation is cancelled."""
    from leapflow.domain.skill_types import UserObservationRequest
    from tests._harness.leapd import TuiTerminal, await_for

    terminals: list[TuiTerminal] = []
    async def ready() -> bool:
        return all("Ask LeapFlow" in terminal.drain() for terminal in terminals)
    try:
        for workspace, session in ((workspace_a, SESSION_A), (workspace_b, SESSION_B)):
            terminals.append(TuiTerminal(journey.daemon, workspace, session))
        a, b = terminals
        await await_for(ready, timeout_s=15, what="both real TUI input prompts")
        status = await client_a.status()
        for terminal, workspace, session in zip(terminals, (workspace_a, workspace_b), (SESSION_A, SESSION_B)):
            matching = [item for item in status.get("clients", []) if item.get("pid") == terminal.process.pid]
            assert len(matching) == 1 and matching[0]["kind"] == "tui"
            assert matching[0]["session_id"] == session
            assert matching[0]["workspace_root"] == str(workspace)
        a.send("/inspect-relation cancel pending observation\r")
        async def active() -> str:
            a.drain()
            b.drain()
            ids = (await client_a.status()).get("turn_admission", {}).get("active_request_ids", [])
            return ids[0] if len(ids) == 1 else ""
        request = await await_for(active, timeout_s=15, what="A's terminal-owned request")
        # A live attach transfers the pump's single subscriber. Keep A's original
        # stream attached until its terminal cancels; inspect the ledger afterward.
        async def observation_ready() -> bool:
            text = a.drain()
            return "Current condition:" in text and "/cancel stops the task" in text
        try:
            await await_for(observation_ready, timeout_s=10, what="A's human observation prompt")
        except AssertionError as exc:
            raise AssertionError(a.drain()) from exc
        before = await client_b.status(SESSION_B)
        offset = len(b.drain())
        b.send("/status\r")
        async def rendered() -> bool:
            import re

            text = b.drain()[offset:]
            return (bool(re.search(r"CWD:\s+" + re.escape(str(workspace_b)), text))
                and bool(re.search(r"Context:\s+" + re.escape(f"{before['context_used']:,} /"), text))
                and bool(re.search(r"Session:\s+" + re.escape(SESSION_B), text)))
        try:
            await await_for(rendered, timeout_s=10, what="B's own live status while A waits")
        except AssertionError as exc:
            raise AssertionError(b.drain()[offset:]) from exc
        assert str(workspace_a) not in b.drain()[offset:]
        a.send("/cancel\r")
        async def terminal() -> bool:
            import re

            return bool(re.search(r"\|--\s+LEAP\b.*cancelled", a.drain()))
        try:
            await await_for(terminal, timeout_s=10, what="A's terminal cancellation")
        except AssertionError as exc:
            raise AssertionError(a.drain()) from exc
        questions = [UserObservationRequest.from_mapping(event.metadata["observation"])
                     async for event in client_a.engine_attach(request) if event.type == "outcome_request"]
        assert len(questions) == 1
        question = questions[0]
        assert question.invocation.scope.session_id == SESSION_A
        after_a, after_b = await asyncio.gather(client_a.status(SESSION_A), client_b.status(SESSION_B))
        assert after_a["session_id"] == SESSION_A and after_b["session_id"] == SESSION_B
        assert after_b["context_used"] == before["context_used"]
        assert not after_a["turn_admission"]["active_request_ids"]
        assert not (await client_a.approval_status()).get("pending")
        return request, question
    finally:
        await asyncio.gather(*(asyncio.to_thread(terminal.close) for terminal in terminals))


async def _runtime_refinement_isolation(
    journey: Any, script: Any, client_a: Any, client_b: Any, workspace_a: Path, workspace_b: Path,
) -> str:
    """The real teacher projects exact outcomes into the existing scoped command surface."""
    from tests._harness.media_replay import bind_media_response

    instruction = "Verify the intended relation for the observed subject; retain unknown when evidence is inconclusive."
    script.model_turns["cassette-model"] = [answer(json.dumps({
        "grades": [], "adaptation_verdicts": [], "skill_refinements": [{
            "invocation_id": "$request:/skill_outcomes/0/invocation/invocation_id",
            "condition": "$request:/skill_outcomes/0/postconditions/0/condition",
            "evidence_refs": "$request:/skill_outcomes/0/postconditions/0/evidence_refs",
            "transition_refs": [], "layer": "postcondition", "change_kind": "portable_procedure",
            "explanation": "Subject-specific observation keeps verification distinct from turn completion.",
            "instruction": instruction}]}))]
    raw = []
    bind_media_response(journey.proxy, raw)
    with journey.phase("runtime refinement: finalized callers share no private suggestions"):
        calls = journey.proxy.stats.call_count
        jobs = await asyncio.gather(client_a.evolution_run(session_id=SESSION_A, wait=True, timeout_s=15),
                                    client_b.evolution_run(session_id=SESSION_B, wait=True, timeout_s=15))
        for result in jobs:
            assert result.get("ok") and result["job"]["status"] == "COMPLETED", result
        assert journey.proxy.stats.call_count == calls + 2
        assert len([body for body in raw if "Host-owned skill_outcome:" in json.dumps(body)]) == 2
        reviews = await asyncio.gather(client_a.command_execute("skill review", "", session_id=SESSION_A),
                                       client_b.command_execute("skill review", "", session_id=SESSION_B))
        assert all(item.get("ok") and len(item["suggestion_ids"]) == 1 for item in reviews), reviews
        id_a, id_b = (item["suggestion_ids"][0] for item in reviews)
        assert id_a != id_b
        for client, session, foreign in ((client_a, SESSION_A, id_b), (client_b, SESSION_B, id_a)):
            hidden = await client.command_execute("skill review", foreign, session_id=session)
            assert hidden["suggestion_ids"] == [] and instruction not in hidden["message"]
            assert not (await client.command_execute("skill approve", foreign, session_id=session))["ok"]
            assert not (await client.command_execute("skill reject", foreign, session_id=session))["ok"]
        anonymous = await client_a.command_execute("skill review", "")
        assert anonymous.get("ok") and anonymous["suggestion_ids"] == []
        rejected = await client_b.command_execute("skill reject", id_b, session_id=SESSION_B)
        assert rejected.get("ok"), rejected
        assert (await client_b.command_execute("skill review", "", session_id=SESSION_B))["suggestion_ids"] == []
        unchanged = await client_a.command_execute("skill show", "inspect-relation", session_id=SESSION_A)
        assert unchanged["version"] == 3 and instruction not in unchanged["content"]
        for client, session in ((client_a, SESSION_A), (client_b, SESSION_B)):
            repeated = await client.evolution_run(session_id=session, wait=True, timeout_s=15)
            assert not repeated["queued"]
        assert journey.proxy.stats.call_count == calls + 2
        return id_a


async def _outcome_restart(
    journey: Any, client_a: Any, client_b: Any, workspace_a: Path, workspace_b: Path,
    *, suggestion_id: str,
) -> None:
    with journey.phase("human outcomes: exact revision history and caller scopes survive daemon restart"):
        before = await asyncio.gather(client_a.session_detail(SESSION_A, workspace_root=str(workspace_a)),
            client_b.session_detail(SESSION_B, workspace_root=str(workspace_b)))
        previous = [[m["metadata"]["skill_outcome"] for m in detail["messages"]
            if (m.get("metadata") or {}).get("skill_outcome")] for detail in before]
        assert [len(items) for items in previous] == [3, 2]
        fresh = await _restart_outcome_daemon(journey)
        for session, workspace, expected in zip((SESSION_A, SESSION_B), (workspace_a, workspace_b), previous):
            resumed = await fresh.session_resume(session)
            assert resumed.get("found") and resumed["session_id"] == session, resumed
            detail = await fresh.session_detail(session, workspace_root=str(workspace))
            actual = [m["metadata"]["skill_outcome"] for m in detail["messages"]
                if (m.get("metadata") or {}).get("skill_outcome")]
            assert actual == expected
            assert (await fresh.status(session))["session_id"] == session
        shown = await fresh.command_execute("skill show", "inspect-relation", session_id=SESSION_A)
        assert shown.get("ok") and shown["version"] == 3, shown
        maturity = shown["maturity"]
        assert maturity["verified_successes"] == 1 and maturity["verified_failures"] == 1
        assert maturity["unverified_outcomes"] == 3 and not maturity["approval_exemption"]
    with journey.phase("runtime refinement: explicit acceptance, idempotent revision and immutable rollback"):
        pending = await fresh.command_execute("skill review", "", session_id=SESSION_A)
        assert pending["suggestion_ids"] == [suggestion_id], pending
        assert (await fresh.command_execute("skill review", "", session_id=SESSION_B))["suggestion_ids"] == []
        calls = journey.proxy.stats.call_count
        accepted = await fresh.command_execute("skill approve", suggestion_id, session_id=SESSION_A)
        assert accepted.get("ok") and accepted["revision"] == 4, accepted
        repeated = await fresh.command_execute("skill approve", suggestion_id, session_id=SESSION_A)
        assert repeated.get("ok") and repeated["revision"] == 4, repeated
        revised = await fresh.command_execute("skill show", "inspect-relation", session_id=SESSION_A)
        assert revised["version"] == 4 and "retain unknown when evidence is inconclusive" in revised["content"]
        assert revised["maturity"]["verified_successes"] == 0
        assert revised["maturity"]["unverified_outcomes"] == 0 and not revised["maturity"]["approval_exemption"]
    with journey.phase("accepted revision restart: exact new prose and old outcome attribution remain durable"):
        fresh = await _restart_outcome_daemon(journey)
        for session, workspace, expected in zip((SESSION_A, SESSION_B), (workspace_a, workspace_b), previous):
            resumed = await fresh.session_resume(session)
            assert resumed.get("found") and resumed["session_id"] == session, resumed
            detail = await fresh.session_detail(session, workspace_root=str(workspace))
            outcomes = [m["metadata"]["skill_outcome"] for m in detail["messages"]
                if (m.get("metadata") or {}).get("skill_outcome")]
            assert outcomes == expected, "Accepted prose reattributed previous terminal outcomes"
            repeated_job = await fresh.evolution_run(session_id=session, wait=True, timeout_s=15)
            assert repeated_job.get("ok") and not repeated_job["queued"], repeated_job
        persisted = await fresh.command_execute("skill show", "inspect-relation", session_id=SESSION_A)
        assert persisted["content"] == revised["content"] and persisted["version"] == 4, persisted
        assert persisted["maturity"] == revised["maturity"]
        assert persisted["revision_history"] == revised["revision_history"]
        repeated = await fresh.command_execute("skill approve", suggestion_id, session_id=SESSION_A)
        assert repeated.get("ok") and repeated["revision"] == 4, repeated
        assert (await fresh.command_execute("skill review", "", session_id=SESSION_B))["suggestion_ids"] == []
        assert journey.proxy.stats.call_count == calls, "Restart repeated completed grading or acceptance"
    with journey.phase("immutable rollback: restored exact revision retains its original evidence history"):
        restored = await fresh.command_execute("skill rollback", "inspect-relation 3", session_id=SESSION_A)
        assert restored.get("ok") and restored["revision"] == 3, restored
        rolled_back = await fresh.command_execute("skill show", "inspect-relation", session_id=SESSION_A)
        assert rolled_back["content"] == shown["content"] and rolled_back["maturity"] == shown["maturity"]
        assert len(rolled_back["revision_history"]) == 2 and journey.proxy.stats.call_count == calls


async def _restart_outcome_daemon(journey: Any) -> Any:
    """Restart the real process with the same isolated profile and capability declarations."""
    from tests._harness.leapd import start_leapd

    old_pid = journey.daemon.info().pid
    await asyncio.to_thread(journey.daemon.stop)
    restarted = await asyncio.to_thread(start_leapd, root=journey.daemon.data_dir.parent,
        llm_base_url=journey.proxy.base_url, profile=journey.daemon.profile,
        llm_model=journey.daemon.env["LEAPFLOW_LLM_MODEL"], extra_env={"LEAPFLOW_HARDWARE_ENABLED": "0"})
    journey.daemon.process = restarted.process
    assert restarted.info().is_healthy and restarted.info().pid != old_pid
    return restarted.client()


async def _observe_relation(client: Any, session: str, workspace: Path, status: str,
                            pending: asyncio.Event | None = None, release: asyncio.Event | None = None) -> dict:
    from dataclasses import replace
    from leapflow.domain.events import RecordScope
    from leapflow.domain.skill_types import UserObservationRequest, UserObservationResponse
    from leapflow.layout import workspace_id_for_path

    questions, events = [], []
    async for event in client.engine_chat("/inspect-relation " + workspace.name, session_id=session,
            workspace_root=str(workspace), observe_outcomes=True):
        events.append(event)
        if event.type != "outcome_request":
            continue
        question = UserObservationRequest.from_mapping(event.metadata["observation"])
        questions.append(question)
        assert question.invocation.scope == RecordScope("default", workspace_id_for_path(workspace), session)
        assert question.invocation.revision == 3 and workspace.name in question.invocation.parameters_json
        if pending is not None:
            pending.set()
        if release is not None:
            await release.wait()
        response = UserObservationResponse(question.request_id, question.invocation.invocation_id,
            question.invocation.scope, question.condition, workspace.name + "/observed-subject", status)
        foreign = replace(response, scope=RecordScope("default", "foreign-workspace", "foreign-session"))
        assert not (await client.outcome_respond(event.metadata["request_id"], foreign.to_dict()))["ok"]
        assert (await client.outcome_respond(event.metadata["request_id"], response.to_dict()))["ok"]
        assert not (await client.outcome_respond(event.metadata["request_id"], response.to_dict()))["ok"]
    assert len(questions) == 1 and not [e for e in events if e.type == "error"]
    detail = await client.session_detail(session, workspace_root=str(workspace))
    outcomes = [(m.get("metadata") or {}).get("skill_outcome") for m in detail["messages"]]
    matching = [o for o in outcomes if o and o["invocation"]["invocation_id"] == questions[0].invocation.invocation_id]
    assert len(matching) == 1
    outcome = matching[0]
    assert outcome["task_status"] == status and outcome["verified_success"] == (status == "satisfied")
    assert outcome["postconditions"][0]["basis"] == "user_observed"
    assert outcome["invocation"]["scope"]["session_id"] == session
    return outcome


async def _specialist_isolation(journey: Any, client_a: Any, client_b: Any,
                                workspace_a: Path, workspace_b: Path) -> None:
    """One session's allow-all cannot approve another client's fixture command."""
    declaration = workspace_a / "specialist.json"
    declaration.write_text(json.dumps({"schema_version": 1, "provider": "openai",
        "base_url": journey.proxy.base_url, "model": "fixture-specialist", "task": "decision",
        "auth": {"mode": "none"}}))
    for workspace, candidate in ((workspace_a, "a"), (workspace_b, "b")):
        (workspace / "case.json").write_text(json.dumps({"schema_version": 1, "artifact_scope": "synthetic",
            "input": {"goal": "choose", "candidates": [{"id": candidate, "description": "own workspace"}]},
            "expected": {"properties": {"selected_id": {"enum": [candidate]}}}}))
    registered = await client_a.command_execute("config", f"llm services set fixture --file {declaration}",
                                                session_id=SESSION_A)
    assert registered.get("ok"), registered
    approvals_a, approvals_b = [], []

    async def approve_a(event: Any) -> None:
        if event.type == "approval_request":
            request = event.metadata["approval"]
            approvals_a.append(request)
            assert request["action"]["session_id"] == SESSION_A
            await client_a.approval_resolve(request["pending_id"], "allow_all_session", reason="r2 client A only")

    async def deny_b(event: Any) -> None:
        if event.type == "approval_request":
            request = event.metadata["approval"]
            approvals_b.append(request)
            assert request["action"]["session_id"] == SESSION_B
            await client_b.approval_resolve(request["pending_id"], "deny", reason="r2 client B refuses")

    calls = journey.proxy.stats.call_count
    try:
        # A earns its own in-memory bypass before B starts; simultaneous status
        # and catalog mutations still run over their independent RPC clients.
        result_a = await client_a.command_execute("config", "llm services check fixture --case case.json",
                                                  session_id=SESSION_A, on_stream_event=approve_a)
        assert result_a.get("ok") and approvals_a, result_a
        result_b, status_a = await asyncio.gather(
            client_b.command_execute("config", "llm services check fixture --case case.json",
                                     session_id=SESSION_B, on_stream_event=deny_b),
            client_a.status(SESSION_A))
        assert not result_b.get("ok") and approvals_b, result_b
        assert result_b["result"]["failure_code"] == "permission_denied"
        assert status_a["session_id"] == SESSION_A
        assert journey.proxy.stats.call_count == calls + 1
        removed = await client_a.command_execute("config", "llm services unset fixture", session_id=SESSION_A)
        assert removed.get("ok"), removed
        shown = await client_b.command_execute("config", "llm services show", session_id=SESSION_B)
        assert not shown["result"]["declarations"], shown
    finally:
        await client_a.command_execute("config", "llm services unset fixture", session_id=SESSION_A)
