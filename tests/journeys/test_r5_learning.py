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
import json
import os
import shlex
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tests._harness.cassette import CassetteResponse
from tests._harness.cassette_proxy import Script, ScriptedTurn, answer, scripted
from tests._harness.journey import Journey, JourneyFactory
from tests._harness.leapd import start_leapd
from tests._harness.media_replay import bind_media_response, structured_input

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
    async for event in client.engine_chat(message, session_id=SESSION, workspace_root=workspace):
        events.append(event)
    return events


@pytest.mark.asyncio
async def test_r5_learning_loop(journeys: JourneyFactory, journey_mode: str) -> None:
    """Teaching records, stops, distills, and leaves an inspectable skill library."""
    source = _original_media_source(journey_mode)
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
    journey = journeys(
        "r5_learning",
        script=script,
        deadline_s=300.0,
        # Three turns plus a possible background distillation call. Observed 3
        # calls against a real provider. A jump here is the signature of the loop
        # that used to re-read the distillation payload as a reply and run to its
        # iteration cap.
        max_llm_calls=12,
        # Observed 27k tokens against a real provider.
        max_llm_tokens=140_000,
        # Ambient prediction stays off; the three media journeys share this ceiling.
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
        assert names >= baseline, f"skills disappeared during the learning loop: {baseline - names}"
        for entry in after.get("skills") or []:
            assert 0.0 <= float(entry.get("confidence", 0.0)) <= 1.0, (
                f"skill confidence is out of range: {entry}"
            )

    if journey.is_live:
        with journey.phase("still usable: a normal turn works after teaching"):
            events = await _turn(journey, client, "Thanks, that is all.", workspace)
            assert not [event for event in events if event.type == "error"]
    if source is not None:
        await _finite_media_phases(journey, client, Path(workspace), script, source)
    with journey.phase("persist: inspect completed teaching records after the daemon stops"):
        await asyncio.to_thread(journey.daemon.stop)
        await asyncio.to_thread(_assert_teaching_persistence, journey)
    journey.finish()


def _original_media_source(mode: str) -> Path | None:
    """Opt into source-specific assertions without requiring private media in CI."""
    configured = os.environ.get("LEAPFLOW_TEST_R5_DEMO_VIDEO")
    if not configured or mode not in {"replay", "seed"}:
        return None
    source = Path(configured).expanduser().resolve()
    assert source.is_file(), f"Missing configured R5 demonstration: {source}"
    return source


# Source-specific acceptance observations from the full original and its interiors.
# These are qualitative image observations, not metric poses or grasp qualifications.
_ORIGINAL_STAGES = (
    ("lift", 0, 6, ("Grip the carton and lift it clear of the table",)),
    ("upright", 6, 12, ("Hold the airborne carton level with its top face upward",)),
    (
        "turn",
        12,
        19,
        (
            "Tilt the airborne carton into the first diagonal display pose",
            "Hold the tilted display pose",
            "Turn the airborne carton toward the opposite diagonal display pose",
        ),
    ),
    ("restore", 19, 21, ("Restore the first diagonal display pose",)),
    (
        "redisplay",
        21,
        32,
        ("Repeat the turn toward the opposite diagonal display pose",
         "Return the wrist upright and turn the airborne carton to show its broad face",
         "Hold the final display pose"),
    ),
    ("return", 32, 40, ("Lower the carton back onto the table", "Release the supported carton")),
    ("withdraw", 40, 45.57, ("Withdraw the open gripper from the carton",)),
)
_ORIGINAL_GOAL = "Grip the carton, present it airborne, and return it to the table"


def _original_response(views: list[dict], *, refined: bool, novelty: str = "new", compared: bool = False) -> dict:
    """Replay fixed qualitative judgments; only request identity and refs are echoed."""
    base = {
        "source_digest": "$request:/source_digest",
        "source_interval": "$request:/source_interval",
        "revision": "$request:/revision",
        "inspected_intervals": "$request:/inspected_intervals",
        "omitted_intervals": "$request:/omitted_intervals",
        "decision": "learn",
        "reason": "Reusable carton presentation procedure",
        "summary": "Lift, present airborne, return and release the carton",
        "value": 0.8,
        "evidence_confidence": 0.8,
        "roles": [{"role_id": "carton", "description": "Small blue and white carton",
            # Fixed external judgments over the locally inspected original, not production localization.
            "image_regions": [] if refined else [
                {"evidence_refs": ["$request:/views/0/evidence_ref"], "window": [.70, .76, .90, .86]},
                {"evidence_refs": ["$request:/views/4/evidence_ref"], "window": [.65, .50, .92, .74]}]}],
        "transitions": [],
        "lessons": [],
    }
    stages = (
        _ORIGINAL_STAGES
        if refined
        else (
            (
                "overview",
                0,
                45.57,
                (
                    "Grip and lift the carton",
                    "Present the airborne carton",
                    "Return and release the carton",
                ),
            ),
        )
    )
    boundaries = [0]
    if refined:
        assert len(views) > len(stages), "The replay needs an endpoint pair for every source stage"
        for index, stage in enumerate(stages[:-1], 1):
            nearest = min(range(len(views)), key=lambda item: abs(views[item]["interval"]["start_s"] - stage[2]))
            boundaries.append(max(boundaries[-1] + 1, min(nearest, len(views) - len(stages) + index - 1)))
    boundaries.append(len(views) - 1)
    nodes, conditions = [], []
    previous = ()
    for index, (identity, _start, _end, procedure) in enumerate(stages):
        first, last = boundaries[index : index + 2]
        refs = [f"$request:/views/{item}/evidence_ref" for item in (first, last)]
        interval = {
            "start_s": f"$request:/views/{first}/interval/start_s",
            "end_s": f"$request:/views/{last}/interval/end_s",
        }
        claim = {"text": procedure[-1], "basis": "inferred", "evidence_refs": refs}
        # External replay compares exact endpoints, never cites an interior as if
        # it were the state at a stage boundary. These judgments prove integration,
        # not fresh provider fidelity or continuous coverage between samples.
        stage_transitions = []
        count = max(len(procedure), last - first) if refined else 1
        for offset in range(count):
            action = procedure[min(len(procedure) - 1, offset * len(procedure) // count)]
            pair = (first + min(last - first - 1, offset * (last - first) // count),) if refined else ()
            endpoints = (pair[0], pair[0] + 1) if refined else (first, last)
            transition_refs = [f"$request:/views/{item}/evidence_ref" for item in endpoints]
            transition_interval = {
                "start_s": f"$request:/views/{endpoints[0]}/interval/start_s",
                "end_s": f"$request:/views/{endpoints[1]}/interval/end_s",
            }
            states = [{"text": f"Sampled carton state during {identity}", "basis": "observed",
                       "evidence_refs": [ref]} for ref in transition_refs]
            transition_claim = {**claim, "evidence_refs": transition_refs}
            transition_id = f"{identity}-{offset + 1}"
            stage_transitions.append(transition_id)
            base["transitions"].append({
                "transition_id": transition_id,
                "interval": transition_interval,
                "roles": ["carton"],
                "before": [states[0]] if refined else [],
                "after": [states[1]] if refined else [claim],
                "action": {**transition_claim, "text": action},
                "effect": transition_claim,
                "ordering_after": [base["transitions"][-1]["transition_id"]] if base["transitions"] else [],
                "evidence_refs": transition_refs,
                "uncertainties": [
                    "Sampled states support the qualitative sequence; exact intervening motion and hold duration remain unmeasured"
                ],
            })
        base["lessons"].append(
            {
                "lesson_id": identity,
                "description": procedure[0],
                "kind": "procedure",
                "interval": interval,
                "transition_ids": stage_transitions,
                "procedure": list(procedure),
                "evidence_refs": refs,
                "evidence_sufficient": True,
                "goal_relevance": "relevant",
                "novelty": novelty,
                "existing_skill_refs": ["$request:/compared_skills/0/reference"]
                if compared
                else [],
            }
        )
        checkpoint = identity + "-checked"
        conditions.append(
            {
                "condition_id": checkpoint,
                "text": "Verify current completion: " + procedure[-1],
                "role_id": "carton",
                "scope": "checkpoint",
            }
        )
        nodes.append(
            {
                "subtask_id": identity,
                "parent_id": "",
                "depends_on": list(previous),
                "kind": "procedure",
                "intent": procedure[0],
                "lesson_ids": [identity],
                "transition_ids": stage_transitions if refined else [],
                "checkpoint_ids": [checkpoint],
                "goal_clause_ids": ["goal"],
            }
        )
        previous = (identity,)
    if refined:
        # A reusable whole-timeline lesson is legitimate. Its generic summary must
        # not replace the explicitly attributed actions in the canonical stages.
        shared = dict(base["lessons"][0])
        shared.update(lesson_id="demonstration", interval={
            "start_s": "$request:/views/0/interval/start_s",
            "end_s": "$request:/views/-1/interval/end_s"},
            transition_ids=[item["transition_id"] for item in base["transitions"]],
            evidence_refs=list(dict.fromkeys(ref for item in base["lessons"] for ref in item["evidence_refs"])),
            procedure=["Grip, present through successive orientations, return and release"])
        base["lessons"] = [shared]
        for node in nodes:
            node["lesson_ids"] = ["demonstration"]
    base["selected_lesson_ids"] = [lesson["lesson_id"] for lesson in base["lessons"]]
    base["task_intent"] = [
        {
            "input_kind": "task",
            "task_type": "object-presentation",
            "task_goal": "$request:/goal",
            "clauses": [
                {
                    "clause_id": "goal",
                    "text": "$request:/goal",
                    "support": "supported",
                    "claim": {
                        "text": "Demonstrated task stages",
                        "basis": "inferred",
                        "evidence_refs": [
                            f"$request:/views/{item}/evidence_ref" for item in boundaries
                        ],
                    },
                }
            ],
            "subtasks": nodes,
            "conditions": conditions,
        }
    ]
    return base


@dataclass(frozen=True)
class _OriginalAnswer(ScriptedTurn):
    """Bind fixed source judgments to actual request endpoints at the test provider."""

    requests: list[dict] = field(default_factory=list)
    refined: bool = False
    novelty: str = "new"
    compared: bool = False
    advisory: bool = False

    def render(self, *, stream: bool, model: str) -> CassetteResponse:
        request = _alignment_input(self.requests[-1])
        result = _original_response(request["views"], refined=self.refined,
                                    novelty=self.novelty, compared=self.compared)
        if self.advisory:
            result.update(decision="ask", next_questions=["Which current checkpoint establishes the desired display outcome?"])
            for lesson in result["lessons"]:
                lesson["goal_relevance"] = "uncertain"
            intent = result["task_intent"][0]
            intent["clauses"][0]["text"] = "A paraphrase that does not quote the caller goal"
            intent["questions"] = result["next_questions"]
            intent["conditions"].append({
                "condition_id": "display-outcome-unresolved",
                "text": "Resolve the caller's current display outcome checkpoint",
                "role_id": "carton",
                "scope": "checkpoint",
            })
            for node in intent["subtasks"]:
                node["checkpoint_ids"] = []
        return answer(json.dumps(result)).render(stream=stream, model=model)


def _original_lane(script: Script, requests: list[dict], *, novelty: str = "new", compared: bool = False,
                   advisory: bool = False, retained: bool = False) -> None:
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract

    lane = (
        "Return only the declared JSON result, not executable instructions.\nResult schema: "
        + json.dumps(DemonstrationUnderstandingContract().schemas()[1], separators=(",", ":"), allow_nan=False)
    )
    script.system_turns[lane] = [
        _OriginalAnswer(requests=requests, refined=value, novelty=novelty, compared=compared, advisory=advisory)
        for value in ((True,) if retained or advisory else (False, True))
    ]
    script._system_indices.pop(lane, None)
    script.system_turns[""] = [answer("$probe_colors")]


async def _media_command(client: Any, workspace: Path, session: str, args: str, human: Any) -> dict:
    """Follow the real TUI command handoff and read the daemon-owned execution result."""
    payload = await client.command_execute("teach", args, session_id=session, on_stream_event=human)
    if not payload.get("stream"):
        return payload
    completions = []
    async for event in client.engine_chat(
        payload["prompt"], session_id=session, workspace_root=str(workspace)
    ):
        await human(event)
        if event.type == "tool_complete" and event.content == "learn_from_media":
            completions.append(event)
    if not completions:
        return {"ok": False, "cancelled": True}
    key = completions[-1].metadata["idempotency_key"]
    detail = await client.session_execution_detail(session, key, workspace_root=str(workspace))
    assert detail.get("ok"), detail
    return detail["execution"]["result"]


async def _finite_media_phases(
    journey: Journey, client: Any, workspace: Path, script: Script, source: Path
) -> None:
    """Three coarse acceptance journeys, consolidated into the existing R5 case budget."""
    from dataclasses import replace
    from leapflow.learning.document import SkillDocParser
    from leapflow.learning.task_artifact import project_task, validate_pair
    from leapflow.storage.skill_docs import SkillDocStore

    local = workspace / "original.mp4"
    shutil.copyfile(source, local)
    raw, approvals = [], []
    bind_media_response(journey.proxy, raw)
    _original_lane(script, raw)

    async def human(event: Any) -> None:
        if event.type == "approval_request":
            approval = event.metadata["approval"]
            assert approval["action"]["session_id"] == SESSION
            approvals.append(approval)
            await client.approval_resolve(
                approval["pending_id"], "allow_once", reason="R5 scoped user decision"
            )

    for key, value in (("llm.supports_vision", "true"), ("llm.processing_location", "remote")):
        configured = await client.command_execute(
            "config", f"set {key} {value}", session_id=SESSION, on_stream_event=human
        )
        assert configured.get("ok"), configured
    args = f"import {shlex.quote(str(local))} --goal {shlex.quote(_ORIGINAL_GOAL)} --skill presentation-demo"
    documents = SkillDocStore(journey.daemon.profile_layout.skills_dir)
    with journey.phase("original video → canonical staged draft without a ready workcell"):
        result = await _media_command(client, workspace, SESSION, args, human)
        assert (
            result.get("ok")
            and result["operation_complete"]
            and result["hardware_actuated"] is False
        ), json.dumps(result, indent=2)
        saved = result["results"][0]
        assert saved["status"] == "draft_saved" and saved["semantic_completeness"] == "complete", (
            saved
        )
        markdown, companion = await asyncio.to_thread(documents.read_pair, saved["skill"]["name"])
        task = validate_pair(SkillDocParser().parse(markdown), companion)
        assert [node.subtask_id for node in task.subtasks] == [
            stage[0] for stage in _ORIGINAL_STAGES
        ]
        expected = [step for stage in _ORIGINAL_STAGES for step in stage[3]]
        actions = [step.split(" [historical", 1)[0] for node in task.subtasks for step in node.procedure]
        # Consecutive sampled holds retain every transition; separate repeated
        # excursions must remain present in their original chronological positions.
        assert [action for index, action in enumerate(actions) if index == 0 or action != actions[index - 1]] == expected
        assert all("[historical inferred;" in step for node in task.subtasks for step in node.procedure)
        assert not any(item.requirement_id in {"gap-shared-stages", "gap-unassigned-transitions"}
                       for item in task.requirements)
        assert all(step in markdown for stage in _ORIGINAL_STAGES for step in stage[3])
        calls = _media_requests(raw, "understanding")
        assert len(calls) == 2 and _alignment_input(calls[1])["overview"]
        for call in calls:
            request = _alignment_input(call)
            times = [view["interval"]["start_s"] for view in request["views"]]
            assert times == sorted(times) and len(times) <= 16
            blocks = call["messages"][-1]["content"]
            assert len(blocks) == 2 * len(times) + 2
            assert "instruction" not in json.loads(blocks[0]["text"])
            assert blocks[1] == {"type": "text", "text": "Task instruction:\n" + request["instruction"]}
            for view, caption, image in zip(request["views"], blocks[2::2], blocks[3::2]):
                assert caption["type"] == "text" and image["type"] == "image_url"
                described = json.loads(caption["text"].removeprefix("Next media artifact (data): "))
                assert described == {key: view[key] for key in (
                    "label", "interval", "source_time_origin_s", "display_window")}
            assert call["model"] == journey.daemon.env["LEAPFLOW_LLM_MODEL"]
        refined_views = _alignment_input(calls[1])["views"]
        states = {(ref, stamp) for item in task.reference_trajectory.transitions
                  for transition in (item.transition,)
                  for claims, stamp in ((transition.before, transition.interval.start_s),
                                        (transition.after, transition.interval.end_s))
                  for claim in claims for ref in claim.evidence_refs}
        assert all((task.references[index].ref_id, view["source_time_origin_s"]) in states
                   for index, view in enumerate(refined_views))
        details = [view for view in refined_views if view["display_window"]]
        overview_views = _alignment_input(calls[0])["views"]
        declared = {overview_views[0]["source_time_origin_s"]: [.70, .76, .90, .86],
                    overview_views[4]["source_time_origin_s"]: [.65, .50, .92, .74]}
        assert details and len({tuple(view["display_window"]) for view in details}) == 1
        left, top, right, bottom = details[0]["display_window"]
        assert 0 <= left < right <= 1 and 0 <= top < bottom <= 1
        assert all(left <= box[0] < box[2] <= right and top <= box[1] < box[3] <= bottom
                   for box in declared.values())
        assert all(any(view["source_time_origin_s"] == stamp for view in details) for stamp in declared)
        assert all(not view["display_window"] for view in _alignment_input(calls[0])["views"])
        assert len({view["source_time_origin_s"] for view in refined_views}) == len(refined_views)
        assert all(reference.transformations for reference in task.references)
        assert any("same source PTS" in fact for reference in task.references for fact in reference.transformations)
        model_grants = [
            item
            for item in approvals
            if item["action"]["metadata"].get("platform") == "model_services"
        ]
        assert len(model_grants) == 1, approvals

    with journey.phase(
        "differently titled incomplete skill → one frozen correction → reinforcement no-op"
    ):
        # Initial library fixture only; all subsequent mutations go through the real importer/revision owner.
        incomplete = replace(
            task,
            skill_id="legacy-existing",
            subtasks=(
                task.subtasks[0],
                replace(task.subtasks[-1], depends_on=(task.subtasks[0].subtask_id,)),
            ),
            conditions=tuple(
                item
                for item in task.conditions
                if item.condition_id
                in {*task.subtasks[0].checkpoint_ids, *task.subtasks[-1].checkpoint_ids}
            ),
        )
        legacy = project_task(
            replace(
                SkillDocParser().parse(markdown),
                name="renamed-carton",
                allowed_tools=["tool_describe"],
            ),
            incomplete,
        )
        await asyncio.to_thread(documents.save, legacy, task_content=incomplete.canonical_bytes())
        base = await client.command_execute("skill show", "renamed-carton", session_id=SESSION)
        assert base.get("ok"), base
        before = len(approvals)
        _original_lane(script, raw, compared=True, retained=True)
        correction_args = f"import --trajectory {saved['trajectory_id']} --skill legacy-existing"
        call_start = len(raw)
        corrected = await _media_command(client, workspace, SESSION, correction_args, human)
        correction_calls = [
            _alignment_input(call) for call in _media_requests(raw[call_start:], "understanding")
        ]
        assert len(correction_calls) == 1 and correction_calls[0].get("prior_understanding") and not (
            correction_calls[0].get("overview")
        ), {
            "result": corrected,
            "calls": [
                {
                    "prior": bool(call.get("prior_understanding")),
                    "overview": bool(call.get("overview")),
                    "views": len(call["views"]),
                }
                for call in correction_calls
            ],
        }
        correction_wire, = _media_requests(raw[call_start:], "understanding")
        assert len(correction_wire["messages"][-1]["content"]) == 2
        assert corrected.get("ok") and corrected["results"][0]["status"] == "correction_accepted", (
            json.dumps(corrected, indent=2)
        )
        changed = [
            item
            for item in approvals[before:]
            if item["action"]["metadata"].get("frozen_change_review")
        ]
        assert len(changed) == 1, approvals[before:]
        after = await client.command_execute("skill show", "renamed-carton", session_id=SESSION)
        assert after.get("ok"), after
        assert after["version"] == base["version"] + 1 and after["maturity"]["tier"] == "DRAFT", (
            after
        )
        corrected_markdown, corrected_companion = await asyncio.to_thread(
            documents.read_pair, "renamed-carton"
        )
        corrected_task = validate_pair(
            SkillDocParser().parse(corrected_markdown), corrected_companion
        )
        assert corrected_task.task_goal == incomplete.task_goal and len(
            corrected_task.subtasks
        ) == len(_ORIGINAL_STAGES)
        assert SkillDocParser().parse(corrected_markdown).allowed_tools == legacy.allowed_tools
        assert not (await client.command_execute("skill review", "", session_id=SESSION))[
            "suggestion_ids"
        ]
        _original_lane(script, raw, novelty="covered", compared=True, retained=True)
        before = len(approvals)
        call_start = len(raw)
        reinforcement_args = (f"import --trajectory {corrected['results'][0]['trajectory_id']} "
                              "--skill legacy-existing")
        reinforced = await _media_command(client, workspace, SESSION, reinforcement_args, human)
        assert (
            reinforced.get("ok") and reinforced["results"][0]["status"] == "reinforcement_noop"
        ), reinforced
        comparison, = _media_requests(raw[call_start:], "understanding")
        request = _alignment_input(comparison)
        assert request["prior_understanding"] and not request["overview"]
        assert len(comparison["messages"][-1]["content"]) == 2
        assert not _media_requests(raw[call_start:], "alignment")
        assert not [
            item
            for item in approvals[before:]
            if item["action"]["metadata"].get("frozen_change_review")
        ]
        unchanged = await client.command_execute("skill show", "renamed-carton", session_id=SESSION)
        assert unchanged["version"] == after["version"] and unchanged["content"] == after["content"]
        assert unchanged["maturity"] == after["maturity"]

    with journey.phase("retained clarification → advisory canonical draft without repeated decoding or inference"):
        from leapflow.learning.media_draft import render_media_result

        _original_lane(script, raw, advisory=True)
        clarified_goal = "Learn the airborne presentation and repetitions, with current outcome checkpoints"
        clarified_args = (f"import --trajectory {saved['trajectory_id']} --goal {shlex.quote(clarified_goal)} "
                          "--skill advisory-presentation")
        call_start = len(raw)
        clarified = await _media_command(client, workspace, SESSION, clarified_args, human)
        assert clarified.get("ok") and clarified["operation_complete"] and not clarified["hardware_actuated"], clarified
        partial, = clarified["results"]
        assert partial["status"] == "draft_saved" and partial["semantic_completeness"] == "partial", partial
        partial_markdown, partial_companion = await asyncio.to_thread(documents.read_pair, partial["skill"]["name"])
        partial_task = validate_pair(SkillDocParser().parse(partial_markdown), partial_companion)
        assert partial_task.task_goal == clarified_goal and partial_task.goal_validation.status == "unassessed"
        assert [node.procedure for node in partial_task.subtasks[:len(task.subtasks)]] == [
            node.procedure for node in task.subtasks]
        assert [node.transition_ids for node in partial_task.subtasks[:len(task.subtasks)]] == [
            node.transition_ids for node in task.subtasks]
        assert all(stage[0] + "-checked" in node.checkpoint_ids
                   for stage, node in zip(_ORIGINAL_STAGES, partial_task.subtasks))
        assert any(node.kind == "observation" and not node.procedure
                   and "display-outcome-unresolved" in node.checkpoint_ids for node in partial_task.subtasks)
        assert "Open questions (draft retained)" in render_media_result(clarified)
        clarified_calls = [_alignment_input(call) for call in _media_requests(raw[call_start:], "understanding")]
        assert len(clarified_calls) == 1 and clarified_calls[0]["goal_clarification"], clarified_calls
        assert clarified_calls[0]["views"] == _alignment_input(calls[-1])["views"]
        assert clarified_calls[0]["prior_understanding"] and not clarified_calls[0]["overview"]
        wire, = _media_requests(raw[call_start:], "understanding")
        assert len(wire["messages"][-1]["content"]) == 2  # Structured data and instruction; no images.
        repeat_start = len(raw)
        repeated = await _media_command(client, workspace, SESSION, clarified_args, human)
        assert repeated.get("ok") and repeated["results"][0]["skill"] == partial["skill"], repeated
        assert not _media_requests(raw[repeat_start:], "understanding")
        assert await asyncio.to_thread(documents.read_pair, partial["skill"]["name"]) == (partial_markdown, partial_companion)

    with journey.phase(
        "shared daemon → interrupted consent, restart, isolation and denied publication"
    ):
        workspace_b = journey.workspace("isolated")
        source_b = workspace_b / "original.mp4"
        shutil.copyfile(source, source_b)
        client_b, session_b = journey.client(), "r5-isolated"
        # Establish B's actual session without inference before command handoff.
        async for _ in client_b.engine_chat(
            "/teach import", session_id=session_b, workspace_root=str(workspace_b)
        ):
            pass
        pending, release = asyncio.Event(), asyncio.Event()
        observed = []

        async def wait_for_user(event: Any) -> None:
            if event.type == "approval_request":
                approval = event.metadata["approval"]
                assert approval["action"]["session_id"] == session_b
                observed.append((approval, event.metadata["request_id"]))
                pending.set()
                await release.wait()

        b_args = f"import {shlex.quote(str(source_b))} --goal {shlex.quote(_ORIGINAL_GOAL)} --skill isolated-draft"
        operation = asyncio.create_task(
            _media_command(client_b, workspace_b, session_b, b_args, wait_for_user)
        )
        try:
            await asyncio.wait_for(pending.wait(), 90)
            status_a, status_b = await asyncio.gather(
                client.status(SESSION), client_b.status(session_b)
            )
            assert status_a["session_id"] == SESSION and status_b["session_id"] == session_b
            script.system_turns.pop("", None)
            events = [
                event
                async for event in client.engine_chat(
                    "Report ready; do not execute anything",
                    session_id=SESSION,
                    workspace_root=str(workspace),
                )
            ]
            assert not [event for event in events if event.type in {"error", "approval_request"}]
            assert await client_b.engine_cancel(observed[-1][1])
        finally:
            release.set()
            await asyncio.wait_for(operation, 15)
        assert not (await client_b.approval_resolve(observed[-1][0]["pending_id"], "allow_once"))[
            "ok"
        ]
        assert documents.load("isolated-draft") is None
        client = await _restart_media_daemon(journey)
        client_b = journey.client()
        assert (await client.session_resume(SESSION))["found"]
        assert (await client_b.session_resume(session_b))["found"]

        async def deny(event: Any) -> None:
            if event.type == "approval_request":
                approval = event.metadata["approval"]
                assert approval["action"]["session_id"] == session_b
                await client_b.approval_resolve(
                    approval["pending_id"], "deny", reason="R5 denied scope"
                )

        refused = await _media_command(client_b, workspace_b, session_b, b_args, deny)
        assert not refused.get("ok") and refused["failure_code"] == "permission_denied", refused
        assert documents.load("isolated-draft") is None
        history_a, history_b = await asyncio.gather(
            client.session_history(session_id=SESSION),
            client_b.session_history(session_id=session_b),
        )
        assert "isolated-draft" not in str(history_a) and "Report ready" not in str(history_b)


def _media_requests(requests: list[dict], task: str) -> list[dict]:
    """Inspect typed request fields; all calls retain the same actual PRIMARY model."""
    selected = []
    for request in requests:
        content = request["messages"][-1].get("content")
        if not isinstance(content, list):
            continue
        try:
            data = _alignment_input(request)
        except json.JSONDecodeError:
            continue  # PRIMARY qualification has an image and plain-text probe.
        if (task == "alignment" and "topology" in data) or (
            task == "understanding" and "source_digest" in data
        ):
            selected.append(request)
    return selected


def _alignment_input(request: dict) -> dict:
    """Inspect actual model input; no domain result or node state is manufactured."""
    blocks = request["messages"][-1]["content"]
    return structured_input(blocks)


async def _restart_media_daemon(
    journey: Journey, *, after_stop: Any = None, extra_env: dict[str, str] | None = None
) -> Any:
    """Restart the real process under unchanged isolated profile and model bindings."""
    old_daemon = journey.daemon
    old_pid = old_daemon.info().pid
    await asyncio.to_thread(old_daemon.stop)
    if after_stop is not None:
        await asyncio.to_thread(after_stop)
    restarted = await asyncio.to_thread(
        start_leapd,
        root=old_daemon.data_dir.parent,
        llm_base_url=journey.proxy.base_url,
        profile=old_daemon.profile,
        llm_model=old_daemon.env["LEAPFLOW_LLM_MODEL"],
        extra_env={
            "LEAPFLOW_TOOLS_RIPGREP_AUTOINSTALL": "0",
            **{
                key: value
                for key, value in old_daemon.env.items()
                if key.startswith("LEAPFLOW_HARDWARE_")
                or key
                in (
                    "LEAPFLOW_PREDICTION_ENABLED",
                    "LEAPFLOW_PREDICTION_BUDGET",
                    "LEAPFLOW_COMPARISON_BUDGET",
                    "LEAPFLOW_REPLAY_BUDGET",
                    "LEAPFLOW_GRADING_BUDGET",
                )
            },
            **(extra_env or {}),
        },
    )
    old_daemon.process = restarted.process
    old_daemon.env = restarted.env
    assert restarted.info().is_healthy and restarted.info().pid != old_pid
    return journey.client()


def _assert_teaching_persistence(journey: Journey) -> None:
    """Inspect real completed teaching records while no daemon owns the database."""
    from leapflow.storage.session_store import LearningSessionStore
    from leapflow.storage.trajectory_store import TrajectoryStore

    path = journey.daemon.profile_layout.duckdb_path
    trajectories = TrajectoryStore(path)
    sessions = None
    try:
        sessions = LearningSessionStore(path)
        records = [
            row
            for row in trajectories.list_trajectories()
            if "demonstration_import" not in row["metadata"]
        ]
        assert len(records) == 1, records
        summary = records[0]
        trajectory = trajectories.load_trajectory(summary["id"])
        assert trajectory is not None, summary
        assert trajectory.end_time is not None and trajectory.end_time >= trajectory.start_time
        assert trajectory.step_count == summary["step_count"], summary
        session = sessions.find_by_trajectory(trajectory.trajectory_id)
        assert session is not None and session["status"] == "completed", session
        assert session["goal"] == "tidy the invoice folder", session
        assert session["end_time"] is not None and session["end_time"] >= session["start_time"], (
            session
        )
    finally:
        if sessions is not None:
            sessions.close()
        trajectories.close()
