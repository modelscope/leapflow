# Copyright (c) Alibaba, Inc. and its affiliates.
"""Optional execution-recipe plugin: one ordinary tool for a repeated task family.

The plugin owns task-specific phase construction, choice binding and terminal
checks (``relocation_recipe``) and the task's OODA cycle; the bounded loop
that runs the cycle -- observe, orient, decide, act, feedback -- is the
``hardware.loop`` supervisor. It owns no model transport and no hardware
governance: limits come from the read-only ``hw_skill_list``, decisions from the
existing ``model_query_batch`` tool and every run from ordinary
``hw_skill_run(wait=True)``, all invoked via the caller-bound
:class:`~leapflow.domain.tool_invoker.ToolInvoker` port, so each child keeps
validation, the ledger, approval, permits and freshness checks.

Default-off and reversible: with no hardware registry or no configured fleet
node, ``tools`` is empty and the tool index is byte-identical to a build without
this plugin. Disable it independently with ``disabled_plugins``; the decision
service and primary-only hardware workflows are unaffected either way. Children
run through the caller-bound invoker the dispatch installs for tools that
declare ``child_tools``; without it the tool refuses before any effect.

The recipe spawns no background tasks: all child work is awaited within the
invocation. A run refused before any effect may be re-decided from a fresh
observation while ``hardware_loop_max_attempts`` lasts (1 by default: one
attempt, then the verdict goes back to the model); any uncertain effect,
duplicate or refusal after an effect stops downstream runs and returns a
checkpointed halt naming the logical phase that failed. Nothing is replayed.

When the arm ends hovering over the goal, the goal camera cannot see past it;
if the goal is then measured by another camera, or not at all, or not met, the
arm steps back once (one more governed run to the place carry pose it already
visited) and the goal is measured again. The first measurement never counts against
the object when the second is available; a refused step back leaves it in place.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Callable, Mapping

from leapflow.domain.tool_invoker import CHILD_TOOLS_KEY, TIMEOUT_KEY, ToolInvoker
from leapflow.hardware import relocation_recipe as recipe
from leapflow.hardware.loop import (
    Decision,
    LoopBudget,
    LoopError,
    LoopHalt,
    LoopSpec,
    LoopSupervisor,
    NativeDecider,
    PolicyDecider,
    RunOutcome,
    ServiceDecider,
    confirm_goal,
    parse_budget,
)
from leapflow.hardware.loop.contract import brief
from leapflow.hardware.skill_results import as_mapping
from leapflow.hardware.skill_tool_defs import _WRITE_METADATA
from leapflow.hardware.verification import OperationVerdict, VerdictStatus
from leapflow.plugins.protocol import ToolMetadata

RUN_TOOL = "hw_skill_run"
LIMITS_TOOL = "hw_skill_list"
CHILD_TOOLS = (RUN_TOOL, "model_query_batch", LIMITS_TOOL)
# Which bound decisions each phase's arguments depend on (consultation attribution).
_PHASE_DECISIONS = (("display",), ("display", "place", "return_height"), ("return_height",))
# A cell that does not offer the observing skills keeps the declared-geometry path.
_UNAVAILABLE = frozenset({"capability_unavailable", "unknown_tool"})
_NO_REPLAY = ("Completed phases are not replayed. Inspect the workcell before any new attempt, "
              "which needs a new user-confirmed turn.")
# How far past its footprint the gripper and wrist still hide an object from an angled camera.
_HOVER_CLEAR_MM = 40.0
_REGROUND = "Ground the object again (perceive.snapshot, perceive.lift) and call again with the new handle."
# Result statuses by verdict: the runs did what the plan said, the goal says whether that was enough.
_STATUS = {
    VerdictStatus.SUCCESS.value: "succeeded",
    VerdictStatus.FAILURE.value: "goal_not_met",
    VerdictStatus.INCONCLUSIVE.value: "goal_unverified",
    VerdictStatus.SKIPPED.value: "succeeded",
}

Progress = Callable[[Mapping[str, Any]], None]


def _invoker() -> ToolInvoker | None:
    from leapflow.tools.execution_context import current_tool_context

    candidate = getattr(current_tool_context(), "tool_invoker", None)
    return candidate if isinstance(candidate, ToolInvoker) else None


def _ledger_note() -> Callable[[str, str], None] | None:
    from leapflow.tools.execution_context import current_tool_context

    ledger = getattr(current_tool_context(), "research_ledger", None)
    note = getattr(ledger, "note", None)
    return note if callable(note) else None


def _arm_over_goal(measurement: Mapping[str, Any]) -> bool:
    """Whether the TCP stands over the measured goal: inside its footprint, or within
    ``_HOVER_CLEAR_MM`` of it. Unknown geometry or no arm reading says not: stepping
    back is paid for only on evidence that the arm is in the way."""
    obj = as_mapping(measurement.get("object"))
    tcp = as_mapping(measurement.get("tcp"))
    center, size = obj.get("center"), as_mapping(obj.get("size"))
    if not (isinstance(center, Sequence) and len(center) >= 2 and "x" in tcp and "y" in tcp
            and isinstance(size.get("length"), (int, float)) and isinstance(size.get("width"), (int, float))):
        return False
    yaw = math.radians(float(obj.get("yaw_deg") or 0.0))
    dx, dy = float(tcp["x"]) - float(center[0]), float(tcp["y"]) - float(center[1])
    along, across = dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)
    outside = (max(abs(along) - float(size["length"]) / 2.0, 0.0),
               max(abs(across) - float(size["width"]) / 2.0, 0.0))
    return math.hypot(*outside) <= _HOVER_CLEAR_MM


class RelocationRunner:
    """One bounded invocation of the relocation recipe over a :class:`ToolInvoker`."""

    def __init__(self, invoker: ToolInvoker, *, live: Callable[[], bool] = lambda: True,
                 progress: Progress | None = None, budget: LoopBudget | None = None,
                 note: Callable[[str, str], None] | None = None) -> None:
        self._invoker = invoker
        self._live = live
        self._progress = progress
        self._budget = budget
        self._ledger = note  # the ledger callback; the guarded entry point is _note()
        self._events: list[dict[str, Any]] = []
        self._runs: list[dict[str, Any]] = []
        self._approvals_requested = 0  # counted when a run answers, so a run that then halts still counts
        self._decision: dict[str, Any] = {}
        self._phase = 0  # the 1-based logical phase in flight, or the one a check located
        self._executed_grasp: tuple[float, float] | None = None  # where the last run's jaws closed on the grasp
        self._moved = False  # a run executed (previews never move)
        self._supervisor: LoopSupervisor | None = None
        self._step_back: dict[str, Any] | None = None  # the move off the goal before its second measurement

    async def run(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        try:
            request = recipe.parse_request(arguments)
            supervisor = self._supervisor = self._loop(request)
            limits = await self._limits(supervisor, request)
            request, capped = recipe.bind_speed(request, limits)
            # A program the workcell cannot run is refused before any decision or motion.
            # A wrist-centred grasp is planned in two: the return leg waits for where the jaws closed.
            centred = bool(request.wrist_camera and request.object)
            groups = () if request.mode == "policy" else recipe.pack_runs(limits.max_steps, split=centred)
            cycle = _RelocationCycle(self, supervisor, request, groups)
            outcome = await supervisor.run(cycle)
        except recipe.RecipeError as exc:
            failure_class = "advice_rejected" if exc.code == "advice_rejected" else "invalid_request"
            return self._halted(LoopHalt(exc.code, str(exc), failure_class=failure_class), started)
        except LoopError as exc:
            return self._halted(LoopHalt(exc.code, str(exc), failure_class="invalid_request"), started)
        except LoopHalt as halt:
            return self._halted(halt, started)
        return self._completed(request, limits, outcome, cycle.goal, started, capped, arguments)

    def _loop(self, request: recipe.RelocationRequest) -> LoopSupervisor:
        """The loop's envelope: goal, region, decider and budget for this request."""
        budget = self._budget or LoopBudget(1)
        # Without a handle nothing can be re-observed, so a second cycle would replay
        # the same program: the declared-geometry path keeps exactly one attempt.
        attempts = budget.max_attempts if (request.object or request.mode == "policy") else 1
        spec = LoopSpec(
            workcell=request.workcell, recipe=recipe.RECIPE_ID, goal=recipe.goal_for(request),
            region={axis: list(bounds) for axis, bounds in request.workspace.items()},
            decider=request.mode, budget=LoopBudget(attempts, budget.max_duration_s),
            repeatable=request.mode == "policy",
        )
        return LoopSupervisor(spec, call=self._call, live=self._live, progress=self._record, note=self._ledger)

    async def _call(self, name: str, arguments: Mapping[str, Any], call_id: str) -> Mapping[str, Any]:
        result = await self._invoker.invoke(name, arguments, call_id=call_id)
        return result if isinstance(result, Mapping) else {}

    async def _limits(self, supervisor: LoopSupervisor, request: recipe.RelocationRequest) -> recipe.WorkcellLimits:
        """The workcell's published limits; an unreadable listing falls back to safe defaults."""
        node, _, _ = request.workcell.rpartition("/")
        if not self._live():
            raise LoopHalt("recipe_revoked", "The recipe plugin was disabled or removed; no further child call.")
        listing = await self._call(LIMITS_TOOL, {"skill": request.skill, **({"node": node} if node else {})},
                                   "limits-1")
        return recipe.workcell_limits(listing, request.workcell)

    def _completed(self, request: recipe.RelocationRequest, limits: recipe.WorkcellLimits, outcome: Any,
                   goal: Mapping[str, Any], started: float, capped: bool,
                   arguments: Mapping[str, Any]) -> dict[str, Any]:
        status = "previewed" if request.dry_run else _STATUS.get(outcome.status, "succeeded")
        result: dict[str, Any] = {
            "ok": True, "recipe": recipe.RECIPE_ID, "status": status,
            "decision": self._decision, "runs": self._runs, "speed_pct": request.speed_pct,
            "limits": {"max_steps": limits.max_steps, "published": limits.published},
            "goal": dict(goal), "verdict": dict(outcome.verdict),
            "attempts": [attempt.to_dict() for attempt in outcome.attempts],
            "measured_task_outcome": "unverified" if request.dry_run else outcome.measured_task_outcome,
            "evidence_refs": [run["run_id"] for run in self._runs if run.get("run_id")],
            "approvals_requested": self._approvals_requested,
            "side_effect_state": "none" if not self._moved else outcome.side_effect_state,
            "elapsed_s": round(time.monotonic() - started, 3), "progress": self._events,
        }
        if capped:
            result["speed_capped"] = True
        if self._step_back is not None:
            result["step_back"] = dict(self._step_back)
        if request.dry_run:
            result["dry_run"] = True
            result["next_step"] = "Nothing moved. Call again without dry_run to run it (one approval covers the session)."
            return result
        if outcome.next_step:
            result["next_step"] = outcome.next_step
        # A cycle registers as task progress in the turn frame, keyed by the program
        # asked, its verdict and its attempts: a retry after an unmet goal is new work,
        # an identical successful call is a repeat.
        asked = {key: value for key, value in arguments.items() if key not in ("dry_run", "speed_pct", "phase_timeout_s")}
        digest = hashlib.sha256(json.dumps(asked, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:32]
        result["task_progress"] = {"key": f"{request.workcell}:{recipe.RECIPE_ID}:{digest}:{outcome.status}:{len(outcome.attempts)}"}
        return result

    async def _governed(self, supervisor: LoopSupervisor, request: recipe.RelocationRequest, attempt: int, number: int,
                        phases: list[int], arguments: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """One governed ``hw_skill_run``: the executed result, or ``None`` after a recorded preview."""
        self._phase = phases[0] if phases else 0
        self._emit("run_started", run=number, phases=phases, attempt=attempt)
        call_id = f"run-{number}" if attempt == 1 else f"run-{attempt}-{number}"
        result = await supervisor.call(RUN_TOOL, arguments, call_id)
        # The human was asked before the run could fail; a halted run is still a run they approved.
        self._approvals_requested += bool(as_mapping(result.get("approval")).get("prompted"))
        if request.dry_run:
            plan = result.get("plan") if isinstance(result.get("plan"), Mapping) else {}
            if result.get("ok") is not True or result.get("dry_run") is not True:
                raise LoopHalt(str(result.get("failure_code") or "preview_refused"),
                               str(result.get("error") or "the node refused to plan this run"),
                               side_effect_state=str(result.get("side_effect_state") or "none"),
                               failure_class=str(result.get("failure_class") or ""), child=brief(result))
            self._runs.append({"run": number, "phases": phases, "plan_digest": plan.get("digest"),
                               "consent": plan.get("consent"), "summary": plan.get("summary"),
                               **({"steps": len(arguments["args"]["steps"])} if "steps" in arguments["args"] else {})})
            self._emit("run_previewed", run=number, attempt=attempt)
            return None
        if result.get("duplicate_suppressed") or result.get("already_executed"):
            raise LoopHalt("duplicate_run",
                           "An identical run is already recorded in this session and was not run again; "
                           "it is not a new execution. Bind fresh evidence or choices in a new turn.",
                           side_effect_state="unknown", child=brief(result))
        return result

    def _verified(self, result: Mapping[str, Any], number: int, phases: list[int], attempt: int) -> None:
        self._runs.append({"run": number, "phases": phases, **brief(result)})
        self._moved = True
        self._emit("run_verified", run=number, run_id=result.get("run_id"), attempt=attempt)

    async def _step_off(self, supervisor: LoopSupervisor, request: recipe.RelocationRequest, attempt: int,
                         program: Mapping[str, Any]) -> bool:
        """One governed move off the goal before it is measured again; ``True`` when it ran.

        It is an ordinary ``hw_skill_run`` (plan, approval, ledger) and never
        changes the verdict already in hand: refused, failed or duplicated, the
        first measurement stands and the record says so.
        """
        pose = program["steps"][0]["pose"]
        where = ", ".join(f"{axis} {pose[axis]:g}" for axis in ("x", "y", "z"))
        arguments: dict[str, Any] = {
            "workcell": request.workcell, "skill": request.skill,
            "intent": f"Step back off the goal ({where} mm) so the camera that measured it sees it again",
            "wait": True, "timeout_s": request.phase_timeout_s, "args": dict(program),
        }
        number = len(self._runs) + 1
        self._step_back = {"pose": {axis: pose[axis] for axis in ("x", "y", "z")}, "status": "refused"}
        try:
            result = await self._governed(supervisor, request, attempt, number, [], arguments)
        except LoopHalt as halt:
            self._step_back["error"] = str(halt)
            return False
        if result is None:
            return False
        self._step_back.update(brief(result))
        ran = (result.get("ok") is True and result.get("status") == "succeeded"
               and not result.get("timed_out") and result.get("side_effect_state") in ("committed", "partial"))
        if not ran:
            self._step_back["error"] = str(result.get("error") or result.get("message") or "the move did not complete")
            return False
        self._runs.append({"run": number, "phases": [], "purpose": "step_back", **brief(result)})
        self._moved = True
        self._emit("stepped_back", run=number, run_id=result.get("run_id"), pose=self._step_back["pose"])
        return True

    async def _run_group(self, supervisor: LoopSupervisor, request: recipe.RelocationRequest, attempt: int,
                         number: int, group: tuple[int, ...], program: Mapping[str, Any],
                         decision: Decision) -> RunOutcome | None:
        """One packed sequence run; ``None`` when it verified, else why it stopped the loop."""
        phases = [index + 1 for index in group]
        adopted = dict.fromkeys(name for index in group for name in _PHASE_DECISIONS[index])
        refs = [{"call_id": decision.consultations[name], "disposition": "adopted"}
                for name in adopted if name in decision.consultations]
        arguments: dict[str, Any] = {
            "workcell": request.workcell, "skill": request.skill,
            "intent": recipe.run_intent(request, group), "wait": True,
            "timeout_s": request.phase_timeout_s, "args": dict(program),
        }
        if refs:
            arguments["consultation_refs"] = refs
        if request.dry_run:
            arguments["dry_run"] = True
        result = await self._governed(supervisor, request, attempt, number, phases, arguments)
        if result is None:
            return None
        state = str(result.get("side_effect_state") or "unknown")
        located = recipe.check_run(request, group, result)
        if located is not None:
            self._phase = located[0] + 1
            return RunOutcome.refused(str(result.get("failure_code") or "phase_unverified"), located[1],
                                      side_effect_state=state, failure_class=str(result.get("failure_class") or ""),
                                      child=brief(result))
        self._verified(result, number, phases, attempt)
        self._executed_grasp = recipe.executed_grasp(result, group)
        return None

    def _halted(self, halt: LoopHalt, started: float) -> dict[str, Any]:
        state = _aggregate_effect(self._moved, halt.side_effect_state)
        self._emit("halted", failure_code=halt.code)
        result: dict[str, Any] = {
            "ok": False, "recipe": recipe.RECIPE_ID, "status": "halted" if state != "none" else "refused",
            "failure_code": halt.code, "error": str(halt), "side_effect_state": state,
            "recoverable": halt.recoverable and state == "none", "counts_as_failure": state != "none",
            "halted_phase": self._phase,
            "decision": self._decision, "runs": self._runs,
            "evidence_refs": [run["run_id"] for run in self._runs if run.get("run_id")],
            "approvals_requested": self._approvals_requested,
            "elapsed_s": round(time.monotonic() - started, 3), "progress": self._events,
            "next_step": _NO_REPLAY if state != "none" else (halt.next_step or "Nothing moved. Adjust the request and try again."),
        }
        if self._supervisor is not None and self._supervisor.attempts:
            result["attempts"] = [attempt.to_dict() for attempt in self._supervisor.attempts]
        if halt.failure_class:
            result["failure_class"] = halt.failure_class
        if halt.child:
            result["child"] = halt.child
        if state != "none":
            result["effect_uncertain"] = state != "committed"
        return result

    def _note(self, kind: str, text: str) -> None:
        if self._ledger is not None:
            try:
                self._ledger(kind, text)
            except Exception:  # noqa: BLE001 - a ledger note never changes a physical result
                pass

    def _emit(self, stage: str, **fields: Any) -> None:
        self._record({"type": "recipe.progress", "recipe": recipe.RECIPE_ID, "stage": stage, **fields})

    def _record(self, event: Mapping[str, Any]) -> None:
        """One progress list for the whole invocation: the loop's stages and the runs', in order."""
        self._events.append(dict(event))
        if self._progress is not None:
            try:
                self._progress(dict(event))
            except Exception:  # noqa: BLE001 - progress rendering never changes the outcome
                pass


def _aggregate_effect(completed_any: bool, current: str) -> str:
    """Effect of the whole invocation at a halt: an earlier verified run stays relevant."""
    if current == "unknown":
        return "unknown"
    if completed_any:
        return "partial"
    return current if current in {"none", "committed", "partial"} else "unknown"


class _NoObservation(Exception):
    """The workcell does not offer the observing skills; the cycle keeps the declared geometry."""


class _RelocationCycle:
    """The relocation's OODA cycle, as the recipe that knows the task writes it."""

    def __init__(self, runner: RelocationRunner, supervisor: LoopSupervisor, request: recipe.RelocationRequest,
                 groups: tuple[tuple[int, ...], ...]) -> None:
        self._runner = runner
        self._supervisor = supervisor
        self._groups = groups
        self._request = request  # rebound to the measured origin once a cycle observed a handle
        self._eligible = recipe.eligible_candidates(request) if request.mode != "policy" else {}
        self.goal = recipe.goal_for(request)
        self._grasps: tuple[Mapping[str, Any], ...] = ()
        self._center: tuple[float, float] | None = None
        self._goal_camera: str | None = None  # the camera that measured the handle the goal is defined by
        self._step_back_program: Mapping[str, Any] | None = None  # set once the act bound a place to return to
        self._attempt = 0  # one per observation, as the supervisor counts attempts

    @property
    def policy(self) -> bool:
        return self._request.mode == "policy"

    async def observe(self) -> Mapping[str, Any]:
        """Measure the object where it was remembered, then propose grasps on it."""
        self._attempt += 1
        if self.policy or not self._request.object:
            return {}
        try:
            return await self._observe_handles()
        except _NoObservation:
            self._request = replace(self._request, object="")
            self.goal = {}
            return {}

    async def _observe_handles(self) -> Mapping[str, Any]:
        workcell, handle = self._request.workcell, self._request.object
        confirmation = await self._observe(RUN_TOOL, {
            "workcell": workcell, "skill": "scene.confirm", "args": {"object": handle}}, f"observe-{self._attempt}-confirm")
        measured = as_mapping(confirmation.get("result")) if confirmation.get("ok") is True else {}
        if confirmation.get("ok") is not True or measured.get("presence") is False:
            raise LoopHalt("target_moved",
                           f"{handle} is no longer where it was measured ({measured.get('detail') or confirmation.get('error')}); "
                           "ground it again with perceive.snapshot and perceive.lift", recoverable=True,
                           child=brief(confirmation), next_step=_REGROUND)
        if measured.get("status") != VerdictStatus.SUCCESS.value:
            raise LoopHalt("target_moved",
                           f"{handle} moved {measured.get('planar_mm')} mm since it was measured; ground it again "
                           "with perceive.snapshot and perceive.lift", recoverable=True, child=brief(confirmation),
                           next_step=_REGROUND)
        center = as_mapping(measured.get("object")).get("center")
        self._goal_camera = as_mapping(measured.get("object")).get("camera") or None
        proposal = await self._observe(RUN_TOOL, {
            "workcell": workcell, "skill": "grasp.propose", "args": {"object": handle}}, f"observe-{self._attempt}-propose")
        proposed = as_mapping(proposal.get("result")) if proposal.get("ok") is True else {}
        grasps = proposed.get("grasps")
        if not isinstance(grasps, list) or not grasps:
            raise LoopHalt(str(proposal.get("failure_code") or "no_feasible_grasp"),
                           str(proposal.get("error") or f"no grasp could be proposed for {handle}"),
                           failure_class=str(proposal.get("failure_class") or ""), recoverable=True,
                           child=brief(proposal), next_step="Inspect the object (perceive.snapshot, perceive.lift, "
                                                              "grasp.propose) and choose an approach the planner can reach.")
        center = center or as_mapping(proposed.get("object")).get("center")
        self._grasps = tuple(grasp for grasp in grasps if isinstance(grasp, Mapping))
        self._check_region(center)
        return {"object": {"object_id": handle, "center": center, "shift_mm": measured.get("shift_mm")},
                "grasps": [dict(grasp) for grasp in self._grasps]}

    async def _observe(self, name: str, arguments: Mapping[str, Any], call_id: str) -> Mapping[str, Any]:
        """One observing read; a cell without the skill keeps the declared-geometry path.

        The handle then names nothing measurable, so the goal is not measurable either:
        the cycle falls back to the caller's geometry and the verdict says ``skipped``.
        """
        if not self._runner._live():
            raise LoopHalt("recipe_revoked", "The recipe plugin was disabled or removed; no further child call.")
        result = await self._runner._call(name, arguments, call_id)
        if result.get("ok") is not True and result.get("error_type") in _UNAVAILABLE:
            self._runner._note("finding", f"{self._request.workcell} does not offer {arguments['skill']}; "
                                           f"acting on the declared geometry with telemetry checks only")
            raise _NoObservation
        return result

    def _check_region(self, center: Any) -> None:
        """The envelope's region: an object measured outside it exits to the model."""
        if not isinstance(center, (list, tuple)) or len(center) < 2:
            return
        self._center = (float(center[0]), float(center[1]))
        for axis, value in zip(("x_mm", "y_mm"), self._center):
            low, high = self._request.workspace[axis]
            if not low <= value <= high:
                raise LoopHalt("infeasible_geometry",
                               f"{self._request.object} was measured outside the declared workspace "
                               f"({axis} {value:g} not in {low:g}..{high:g})", recoverable=True)

    async def decide(self, orientation: Mapping[str, Any]) -> Decision:
        observation = dict(orientation.get("observation") or {})
        eligible = dict(self._eligible)
        if self._grasps:
            eligible[recipe.GRASP_DECISION] = tuple(str(grasp["grasp_id"]) for grasp in self._grasps)
        # One eligible candidate is not a choice: it is bound as it stands, and the
        # decider is consulted only where two or more could be adopted (a choice
        # service refuses a one-option question, and nothing would be advised).
        settled = {name: ids[0] for name, ids in eligible.items() if len(ids) == 1}
        asked = {name: ids for name, ids in eligible.items() if len(ids) > 1}
        try:
            decision = (await self._decider(asked).decide(
                {**orientation, "observation": observation, "eligible": asked})
                if asked or self.policy else Decision("settled", {}))
        except recipe.RecipeError as exc:
            raise LoopHalt(exc.code, str(exc),
                           failure_class="advice_rejected" if exc.code == "advice_rejected" else "invalid_request") from exc
        if self.policy:
            self._runner._decision = {"mode": "policy", **dict(decision.choices), **dict(decision.detail)}
            return decision
        choices = {**settled, **dict(decision.choices)}
        if self._grasps:
            # The grasp the decider did not name is the proposal's best: the node measures it again anyway.
            choices.setdefault(recipe.GRASP_DECISION, str(max(
                self._grasps, key=lambda grasp: (float(grasp.get("score") or 0.0), str(grasp["grasp_id"])))["grasp_id"]))
        bound = Decision(decision.decider, choices, decision.consultations, decision.detail)
        self._runner._decision = {
            "mode": decision.decider, "choices": choices, **({"settled": settled} if settled else {}),
            **({"service_id": self._request.service_id, "consultations": dict(decision.consultations), "advisory": True}
               if decision.decider == "service" else {}),
            **({"objective": "travel_mm+dwell", "cost": decision.detail.get("cost")} if decision.decider == "native" else {}),
        }
        return bound

    def _decider(self, eligible: Mapping[str, tuple[str, ...]]) -> Any:
        request = self._request
        if self.policy:
            return PolicyDecider(request.policy, request.task)
        if request.mode == "supplied":
            return NativeDecider("supplied", lambda _: (recipe.supplied_choices(request, self._eligible), {}))
        if request.mode == "native":
            def native(_: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
                choices, cost = recipe.native_choices(request, self._eligible)
                return choices, {"cost": cost}
            return NativeDecider("native", native)
        return ServiceDecider(
            self._supervisor.call, service_id=request.service_id, live=self._runner._live,
            requests=lambda orientation: recipe.service_requests(request, eligible, {
                **orientation.get("observation", {}), "previous": orientation.get("previous")}),
            bind=lambda _, batch: recipe.service_choices(eligible, batch),
        )

    async def act(self, decision: Decision) -> RunOutcome:
        if self.policy:
            return await self._run_policy(decision)
        request = self._request
        handle = self._handle_for(decision)
        if handle:
            request = self._request = recipe.bind_origin(request, handle)
            self.goal = recipe.goal_for(request, handle)
        self._step_back_program = recipe.step_back(request, decision.choices) if handle else None
        groups = self._groups
        phases = recipe.build_phases(request, decision.choices, handle)
        for number, group in enumerate(groups, start=1):
            program = recipe.build_runs(phases, (group,))[0]
            refused = await self._runner._run_group(self._supervisor, request, self._attempt, number, group,
                                                    program, decision)
            if refused is not None:
                return refused
            if handle and request.wrist_camera and self._runner._executed_grasp is not None:
                # The jaws closed where the centring put them, not where the depth fit
                # said the object was: the phases still to run aim the object back there.
                at = self._runner._executed_grasp
                handle = {**handle, "x": at[0], "y": at[1]}
                request = self._request = recipe.bind_origin(request, handle)
                phases = recipe.build_phases(request, decision.choices, handle)
                self._step_back_program = recipe.step_back(request, decision.choices)
        return RunOutcome(True, "committed" if not request.dry_run else "none",
                          tuple(str(run["run_id"]) for run in self._runner._runs if run.get("run_id")))

    def _handle_for(self, decision: Decision) -> dict[str, Any] | None:
        """``{"grasp": gN, "x", "y", "open_mm"}`` from the chosen proposal and the measured centre."""
        if not self._request.object or not self._grasps or self._center is None:
            return None
        chosen = decision.choices.get(recipe.GRASP_DECISION)
        grasp = next((g for g in self._grasps if g.get("grasp_id") == chosen), None)
        if grasp is None:
            raise LoopHalt("advice_rejected", f"grasp advice names no proposed grasp ({chosen!r})",
                           failure_class="advice_rejected", recoverable=True)
        return {"grasp": f"grasp:{grasp['grasp_id']}", "object": self._request.object, "x": self._center[0],
                "y": self._center[1], "open_mm": float(grasp.get("open_mm") or 0.0)}

    async def _run_policy(self, decision: Decision) -> RunOutcome | None:
        request = self._request
        args: dict[str, Any] = {"policy": decision.choices["policy"], "task": str(decision.detail.get("task") or request.task)}
        duration = decision.detail.get("duration_s")
        if duration is not None:
            args["duration_s"] = duration
        arguments: dict[str, Any] = {
            "workcell": request.workcell, "skill": recipe.POLICY_SKILL, "intent": request.intent,
            "wait": True, "timeout_s": max(request.phase_timeout_s, float(duration or 0.0)), "args": args,
        }
        if request.dry_run:
            arguments["dry_run"] = True
        result = await self._runner._governed(self._supervisor, request, self._attempt, 1, [], arguments)
        if result is None:
            return RunOutcome(True, "none")
        state = str(result.get("side_effect_state") or "unknown")
        if result.get("ok") is True and result.get("status") == "succeeded" and not result.get("timed_out"):
            # The model's ``done`` or the elapsed duration is its claim, not the verdict: the goal is measured next.
            self._runner._verified(result, 1, [], self._attempt)
            return RunOutcome(True, state, (str(result["run_id"]),) if result.get("run_id") else ())
        return RunOutcome.refused(str(result.get("failure_code") or "policy_run_failed"),
                                  str(result.get("error") or result.get("message") or "the policy run did not succeed"),
                                  side_effect_state=state, failure_class=str(result.get("failure_class") or ""),
                                  child=brief(result))

    async def confirm(self) -> tuple[OperationVerdict, Mapping[str, Any]]:
        if self._request.dry_run:
            return OperationVerdict(VerdictStatus.SKIPPED.value, 0.0,
                                    detail="dry run: nothing moved, so there is no goal to measure"), {}
        presence = self._request.presence
        gripper_empty = ((lambda width: width < presence["closed_max_mm"] or width >= presence["released_min_mm"])
                         if presence else None)
        verdict, measurement = await confirm_goal(self._supervisor.call, workcell=self._request.workcell, goal=self.goal,
                                                  attempt=self._attempt, gripper_empty=gripper_empty)
        program = self._step_back_program or {}
        if not self._off_view(verdict, measurement):
            return verdict, measurement
        # The arm hovers over the goal the camera is looking at. A wrist camera this
        # close reads the goal a few millimetres off -- as much as the whole
        # tolerance -- and a fixed camera at an angle reads only the part of the
        # object the gripper leaves in view (run14: 83 x 47 mm of a 97 x 58 mm box,
        # 11 mm off, where a lift with the arm away read it within 0.5 mm of its
        # start). Step back once, as a governed run, and let that camera measure it
        # again; a goal met under the arm is met all the same, so that is not paid for.
        by = as_mapping(measurement.get("object")).get("camera") or "no camera"
        self._runner._note("finding", f"{self._request.object} was measured by {by} with the arm over "
                                       f"the goal ({verdict.detail}); stepping back and measuring again")
        stepped = await self._runner._step_off(self._supervisor, self._request, self._attempt, program)
        if not stepped:
            return verdict, measurement
        again, remeasured = await confirm_goal(self._supervisor.call, workcell=self._request.workcell, goal=self.goal,
                                              attempt=self._attempt, gripper_empty=gripper_empty, suffix="-stepped-back")
        # The view the arm shadowed stays beside the verdict: two cameras reading one
        # goal several millimetres apart is how a mount drift shows, and the stepped-
        # back measurement alone does not say the first was ever taken.
        shadowed = {"camera": by, "status": verdict.status, "planar_mm": measurement.get("planar_mm")}
        return again, {**remeasured, "shadowed_view": shadowed}

    def _off_view(self, verdict: OperationVerdict, measurement: Mapping[str, Any]) -> bool:
        """Whether the goal was measured by other than its own camera, with the arm
        over it and not met, or could not be."""
        if self._step_back_program is None:
            return False
        if verdict.status == VerdictStatus.INCONCLUSIVE.value:
            return True
        by = as_mapping(measurement.get("object")).get("camera")
        if self._goal_camera and by and by != self._goal_camera:
            return True
        return verdict.status == VerdictStatus.FAILURE.value and _arm_over_goal(measurement)


_DESCRIPTION = (
    "Run the reviewed relocation recipe (grasp, display, place, regrasp, return, release, air-close) "
    "as one tool call. Decision mode: service (advice from a configured decision service via "
    "model_query_batch), native (minimum travel among feasible candidates), supplied (your choices) or "
    "policy (a VLA runs `task`; policy and task required). Pass `object` (a handle from perceive.lift or "
    "perceive.locate) to act on measured grasp:gN targets -- the object is confirmed where it was measured, "
    "the goal is measured afterwards with scene.confirm and the verdict, attempts and measured_task_outcome "
    "come back in the result; geometry then supplies priors (heights, open width). When the "
    "arm ends over the goal and another camera (or none) measures it, the arm steps back "
    "to the place carry pose and the goal is measured once more by the camera that defined "
    "it. With `wrist_camera` (needs `object`) the grasp first hovers and centres on the object "
    "from that eye-in-hand camera, so the close pushes nothing, and the return leg aims at "
    "where the jaws actually closed. Without `object` the "
    "declared geometry is acted on and runs are verified by gripper telemetry only. Its three phases are "
    "packed into the fewest governed hw_skill_run runs the workcell's step limit allows (plan, approval, "
    "permit each; a session approval covers later runs). dry_run previews every run without moving. A run "
    "refused before any effect is re-decided from a fresh observation while hardware_loop_max_attempts "
    "lasts; any uncertain or duplicate run halts naming the phase, and nothing is replayed. Speed is "
    "capped by the workcell. Attitude must be evidenced."
)


class HardwareRecipePlugin:
    """Publishes the relocation recipe once a hardware fleet is configured."""

    def __init__(self) -> None:
        self._registry: Any = None
        self._scope: Any = None
        self._generation = 0

    @property
    def plugin_id(self) -> str:
        return "hardware_recipes"

    @property
    def category(self) -> str:
        return "hardware"

    @property
    def dependencies(self) -> list[str]:
        return ["hardware_registry", "effect_scope"]

    def bind_runtime(self, **deps: Any) -> None:
        if "hardware_registry" in deps:
            self._registry = deps.get("hardware_registry")
        scope = deps.get("effect_scope")
        if scope is not None and scope is not self._scope:
            self._scope = scope
            scope.effect(self.revoke)

    def revoke(self) -> None:
        """Refuse every later child call of in-flight invocations; in-flight phases stay governed."""
        self._generation += 1

    @property
    def tools(self) -> list[ToolMetadata]:
        if not self._fleet_configured():
            return []
        return [ToolMetadata(
            name=recipe.TOOL_NAME, description=_DESCRIPTION,
            parameters_schema=recipe.PARAMETERS_SCHEMA, handler=self.relocate,
            x_leapflow={**_WRITE_METADATA, "mutates_state": True, "execution_policy": "external_side_effect",
                        CHILD_TOOLS_KEY: list(CHILD_TOOLS), TIMEOUT_KEY: recipe.TOOL_TIMEOUT_S,
                        "recipe": recipe.RECIPE_ID,
                        "summary": "governed multi-phase relocation in one call"},
            provides_capabilities=("hardware.recipe.relocation",),
        )]

    async def relocate(self, **arguments: Any) -> dict[str, Any]:
        invoker = _invoker()
        if invoker is None:
            return {
                "ok": False, "error_type": "capability_unavailable", "failure_code": "child_invoker_unavailable",
                "failure_class": "invalid_request", "side_effect_state": "none", "recoverable": True,
                "counts_as_failure": False, "recipe": recipe.RECIPE_ID,
                "error": "This session cannot run composite tools; nothing moved.",
                "hint": "Use hw_skill_run for each phase instead.",
            }
        generation = self._generation
        settings = getattr(self._registry, "settings", None)
        try:
            budget = parse_budget(getattr(settings, "hardware_loop_max_attempts", 1),
                                  getattr(settings, "hardware_loop_max_duration_s", 0.0))
        except LoopError:
            budget = None  # a malformed setting keeps the default: one attempt
        return await RelocationRunner(invoker, live=lambda: self._generation == generation, budget=budget,
                                      note=_ledger_note()).run(arguments)

    def _fleet_configured(self) -> bool:
        if self._registry is None:
            return False
        from leapflow.hardware.fleet_config import configured_nodes_from_settings

        settings = getattr(self._registry, "settings", None)
        try:
            return bool(configured_nodes_from_settings(getattr(settings, "fleet_nodes", None)))
        except Exception:  # noqa: BLE001 - a malformed fleet config publishes nothing here
            return False


plugin = HardwareRecipePlugin()
