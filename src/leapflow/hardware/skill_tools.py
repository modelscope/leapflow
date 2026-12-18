# Copyright (c) Alibaba, Inc. and its affiliates.
"""LLM-callable node skills: ``hw_skill_list``, ``hw_skill_run``, ``hw_skill_status``,
``hw_skill_stop``, ``hw_skill_label``.

S2 (the LLM) names *what* to do -- a skill on a workcell, with arguments. The
node's ``SkillRuntime`` owns *how* (S1.5 planning, S1 motion) over LHP
``skill.v1``. The host's part is governance, and it never drives a control loop
across the network:

1. ``skill.plan`` -- the node plans and returns the plan, the digest a run
   permit must bind, and the skill's consent scope. A READ skill answers its
   outcome outright.
2. The host verifies that the plan digest covers exactly what it will show
   (``verify_wire_plan``), so the human approves the content the node executes.
3. The plan is approved as one ``device.skill`` action. A ``session`` consent
   grant covers later plans of the same skill version and workcell under no
   looser speed cap; ``each_run`` binds the grant to this plan alone.
4. ``skill.execute`` -- with a single-use permit bound to the plan when the node
   runs ``permit_required``. The run's lease belongs to this host connection and
   the host renews it while the run lives. A lost host, connection, or renewer
   lets the lease lapse, and the node halts the run (``lease_lost``).

The run's ``intent`` (S2's sub-goal) rides on ``skill.execute`` as its episode's
language label, outside the approval; ``hw_skill_label`` records S2's own
verification of a finished run as the episode's success label.

Result shaping (failure codes, next steps, views) lives in ``skill_results.py``; the
tool definitions in ``skill_tool_defs.py``; the envelope/``args`` split and its
repair in ``skill_arguments.py``.

Size note (over 800 lines): the run path and the lease mechanics it owns
(renewal, bounded polling, stop-on-loss) must share one ``_HostRun`` and one
connection table; splitting them would hand a run's lease to a second object
that can outlive the service which renews it. Observation learning is delegated
through a rebound Protocol; it does not acquire connections or own leases here.
Explicit consultation lineage is recorded at the verified-plan boundary, sharing
its terminal/cancellation path without introducing an execution or approval path.
Bounded run bookkeeping retains only frozen lineage identity for later status
observations, never an owning engine, sink, captured context, or extra sampler.
Runtime feedback forwards existing status replies through the caller's turn-bound
context; it does not retain that context or add a node-side polling owner.
Exact caller identity and unconfirmed startup records share the existing run table;
scoped takeover never sends a node-wide stop or forgets an uncertain effect.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

from leapflow.hardware.execution_authorization import approved_authorization
from leapflow.hardware.lhp.authority import WRITE_MODE_OBSERVE_ONLY, WRITE_MODE_PERMIT_REQUIRED
from leapflow.hardware.lhp.client import SocketLhpClient
from leapflow.hardware.lhp.permit import PERMIT_PARAM
from leapflow.hardware.lhp.protocol import CAP_SKILL_V1, LhpRemoteError
from leapflow.hardware.skill_arguments import (
    PAYLOAD_FIELD,
    RunRequest,
    declared_arguments,
    misplaced_fields,
    routing,
    split_request,
)
from leapflow.hardware.skill_results import (
    FAILURE_AMBIGUOUS_WORKCELL,
    FAILURE_APPROVAL_DENIED,
    FAILURE_EXECUTE_UNCONFIRMED,
    FAILURE_INVALID_REQUEST,
    FAILURE_NO_SKILL_NODES,
    FAILURE_PERMIT_ISSUER_UNAVAILABLE,
    FAILURE_PLAN_UNVERIFIED,
    FAILURE_SKILL_UNSUPPORTED,
    FAILURE_STATUS_UNAVAILABLE,
    FAILURE_UNKNOWN_NODE,
    FAILURE_WRITES_DISABLED,
    SkillRefusal,
    as_mapping,
    audit_outcome,
    declare_task_progress,
    next_step,
    outcome_result,
    plan_mismatch,
    plan_view,
    program_identity,
    refusal_result,
    run_view,
    runs_of,
    share_frame,
    stopped_run_note,
    unavailable_entry,
    unreachable,
    workcell_view,
)
from leapflow.hardware.skill_tool_defs import (
    DEFAULT_RUN_TIMEOUT_S,
    MAX_RUN_TIMEOUT_S,
    build_skill_tools,
)
from leapflow.hardware.skills.digest import run_permit_digest, verify_wire_plan
from leapflow.hardware.skills.episodes import MAX_INTENT_CHARS, MAX_LABEL_NOTE_CHARS
from leapflow.hardware.skills.protocol import (
    FAILURE_INVALID_ARGS,
    FAILURE_STOPPED,
    FAILURE_UNKNOWN_SKILL,
    FAILURE_UNKNOWN_WORKCELL,
    SIDE_EFFECT_NONE,
    SIDE_EFFECT_UNKNOWN,
)
from leapflow.hardware.snapshot_evidence import SessionEvidenceSink, export_snapshot_result, native_postconditions
from leapflow.hardware.view_priors import ViewPriorPort
from leapflow.hardware.write_governor import WriteGovernanceRequest, WriteGovernor
from leapflow.security.actions import ActionDescriptor
from leapflow.llm.services.telemetry import GovernedPlanRecord, record_governed_outcome, record_governed_plan
from leapflow.tools.execution_context import check_current_execution, current_tool_context, note_cancellation

logger = logging.getLogger(__name__)

DEFAULT_LEASE_S = 2.0
"""Run lease the host asks for; renewed every third of it, so two renewals may fail."""

STATUS_WAIT_S = 2.0
"""One bounded ``skill.status`` wait; under the node's 5 s cap and client timeouts."""
STOP_REQUEST_S = 2.0
"""One bounded ``skill.stop``; past it the node's lease deadman halts the run."""

_MAX_TRACKED_RUNS = 32
_WIRE_ERRORS = (LhpRemoteError, OSError, ValueError)


@runtime_checkable
class SkillNodeClient(Protocol):
    """The LHP client surface the skill service uses (socket or in-process)."""

    async def connect(self) -> Mapping[str, Any]: ...

    async def request(self, method: str, params: Mapping[str, Any] | None = None,
                      *, timeout_s: float | None = None) -> Any: ...

    async def close(self) -> None: ...


ClientFactory = Callable[[Any], SkillNodeClient]
"""Builds the client for one ``FleetNode``."""


def _socket_client(node: Any) -> SkillNodeClient:
    return SocketLhpClient(node.endpoint, token=node.token)


@dataclass
class _Link:
    """One node's client and its latest hello."""

    key: tuple[str, str, str]
    client: SkillNodeClient
    hello: Mapping[str, Any]

    @property
    def write_mode(self) -> str:
        return str(self.hello.get("write_mode") or "")


@dataclass(frozen=True)
class _Target:
    node_id: str
    workcell: str
    link: _Link

    @property
    def qualified(self) -> str:
        return f"{self.node_id}/{self.workcell}"


@dataclass
class _HostRun:
    """Host bookkeeping for a run this host started."""

    run_id: str
    node_id: str
    control_id: str
    lease_s: float
    renewer: asyncio.Task[None] | None = None
    lease_error: str = ""
    owner: tuple[str, str] = ("", "")
    pending_plan: str = ""
    interrupted: bool = False
    terminal: bool = False


class SkillService:
    """Governed access to the skill runtimes of every fleet node."""

    def __init__(
        self,
        fleet_manager: Any,
        *,
        gate: Any = None,
        audit_log: Any = None,
        session_id: str = "",
        client_factory: ClientFactory | None = None,
        lease_s: float = DEFAULT_LEASE_S,
        share_frames: bool = False,
        view_priors: ViewPriorPort | None = None,
        evidence_sink: SessionEvidenceSink | None = None,
    ) -> None:
        self._fleet = fleet_manager
        self._governor = WriteGovernor(gate=gate, audit_log=audit_log)
        self._audit = audit_log
        self._fallback_session_id = session_id
        self._client_factory = client_factory or _socket_client
        self._lease_s = float(lease_s)
        # The host half of camera-frame consent; a node also needs its workcell's.
        self._share_frames = bool(share_frames)
        self._view_priors = view_priors
        self._evidence_sink = evidence_sink
        self._links: dict[str, _Link] = {}
        self._runs: dict[str, _HostRun] = {}
        self._lineage: dict[str, GovernedPlanRecord] = {}
        self._background: set[asyncio.Task[Any]] = set()

    def set_gate(self, gate: Any) -> None:
        """Late-bind the approval gate (daemon ``install_gate`` path)."""
        self._governor.set_gate(gate)

    def set_view_priors(self, priors: ViewPriorPort | None) -> None:
        """Rebind optional ranking without replacing live run-lease ownership."""
        self._view_priors = priors

    def set_evidence_sink(self, sink: SessionEvidenceSink | None) -> None:
        """Rebind session evidence without replacing connections or live leases."""
        self._evidence_sink = sink

    async def close(self) -> None:
        """Stop renewing and drop every connection; nodes halt runs whose lease lapses."""
        for tracked in self._runs.values():
            _cancel(tracked.renewer)
        self._runs.clear()
        self._lineage.clear()
        for task in list(self._background):
            task.cancel()
        links, self._links = self._links, {}
        for link in links.values():
            try:
                await link.client.close()
            except (*_WIRE_ERRORS, RuntimeError):
                logger.debug("skill client close failed", exc_info=True)

    # ── Tools ──

    async def hw_skill_list(self, **kwargs: Any) -> dict[str, Any]:
        """Workcells and skill cards across nodes; ids are qualified ``node/workcell``.

        Naming a ``skill`` narrows every workcell to that skill and discloses its
        full ``args_schema``; the catalog carries one-line argument signatures.
        """
        wanted = str(kwargs.get("node") or "")
        skill = str(kwargs.get("skill") or "").strip()
        nodes = [node for node in self._nodes() if not wanted or node.node_id == wanted]
        if wanted and not nodes:
            return refusal_result(FAILURE_UNKNOWN_NODE, f"no fleet node {wanted!r}")
        workcells: list[dict[str, Any]] = []
        unavailable: list[dict[str, Any]] = []
        rejected: list[Any] = []
        for node in nodes:
            try:
                link = await self._link(node)
                listed = as_mapping(await self._request(node.node_id, link, "skill.list", {}))
            except SkillRefusal as refusal:
                unavailable.append(unavailable_entry(node.node_id, refusal))
                continue
            views = (
                workcell_view(node.node_id, cell, skill=skill)
                for cell in listed.get("workcells") or ()
                if isinstance(cell, Mapping)
            )
            workcells.extend(view for view in views if view["skills"] or not skill)
            rejected.extend(listed.get("rejected") or ())
        if skill and not workcells and not unavailable:
            return refusal_result(
                FAILURE_UNKNOWN_SKILL, f"no workcell offers skill {skill!r}", skill=skill
            )
        result: dict[str, Any] = {"ok": True, "workcells": workcells}
        if unavailable:
            result["unavailable"] = unavailable
        if rejected:
            result["rejected"] = rejected
        return result

    async def hw_skill_run(self, **kwargs: Any) -> dict[str, Any]:
        """Plan, approve, and run one skill; wait unless ``wait`` is false.

        ``approved_plan`` is a complete previously verified preview. It skips
        re-planning but never approval, permit issuance or node cache/freshness
        checks. An expired or consumed preview fails without replacing it.

        Envelope fields nested inside ``args`` are lifted out where the skill's
        schema makes that unambiguous (``skill_arguments``); the result says so.
        """
        started_at = time.monotonic()
        workcell, skill = routing(kwargs)
        try:
            if not skill:
                raise SkillRefusal(FAILURE_INVALID_REQUEST, "skill is required (see hw_skill_list)")
            target = await self._resolve(workcell)
            declared = None
            if misplaced_fields(kwargs.get(PAYLOAD_FIELD)):
                listed = await self._request(
                    target.node_id, target.link, "skill.list", {"workcell": target.workcell}
                )
                declared = declared_arguments(as_mapping(listed), skill)
            request = split_request(kwargs, declared)
            if request.export_evidence:
                if (request.candidates is not None or request.args.get("mode", "passive") != "passive"
                        or kwargs.get("approved_plan") is not None or request.dry_run):
                    raise SkillRefusal(FAILURE_INVALID_REQUEST, "Evidence export requires a fresh passive evidence skill")
                listed = as_mapping(await self._request(
                    target.node_id, target.link, "skill.list", {"workcell": target.workcell}))
                specs = [entry for cell in listed.get("workcells", ())
                         for entry in cell.get("skills", ()) if entry.get("skill_id") == skill]
                if (len(specs) != 1 or specs[0].get("evidence_media") not in {"image", "video"}
                        or specs[0].get("effect") != "read" or specs[0].get("leased", False)):
                    raise SkillRefusal(FAILURE_INVALID_REQUEST, "Skill does not declare non-leased read evidence_media")
                if not self._share_frames or not isinstance(self._evidence_sink, SessionEvidenceSink):
                    raise SkillRefusal(FAILURE_INVALID_REQUEST, "Evidence export needs hardware.share_frames and a bound session evidence sink")
            self._publish_runtime(target.node_id, {"workcell": target.workcell, "skill_id": skill,
                                                  "status": "planning"})
            planned = await self._plan(target, request, kwargs.get("approved_plan"))
        except SkillRefusal as refusal:
            return refusal_result(refusal.failure_code, refusal.message, skill=skill)
        result = await self._run(target, request, planned, started_at=started_at)
        self._qualify_attachments(target.node_id, result)
        self._publish_runtime(target.node_id, {**result, "workcell": target.workcell, "skill_id": skill})
        context = current_tool_context()
        if context is not None and context.skill_invocation is not None and context.skill_invocation.task_digest:
            result["task_association"] = {"invocation_id": context.skill_invocation.invocation_id,
                "task_digest": context.skill_invocation.task_digest,
                "task_subtask_id": str(result.get("task_subtask_id") or context.task_subtask_id),
                "run_id": str(result.get("run_id") or "")}
        declare_task_progress(result, program_identity(target.qualified, skill, planned, request))
        if "batch" in planned:
            result["batch"] = dict(as_mapping(planned["batch"]))
        if request.lifted:
            result["argument_repair"] = request.repair_view()
            logger.info("hw_skill_run %s: lifted %s out of args", skill, ", ".join(request.lifted))
            self._audit_record(
                "skill_args_repair", target.qualified, skill, f"lifted {', '.join(request.lifted)}"
            )
        return result

    async def _plan(
        self, target: _Target, request: RunRequest, approved: Any
    ) -> Mapping[str, Any]:
        """The node's plan reply, or the re-bound reply of a previously verified preview."""
        if request.candidates is not None:
            return await self._plan_batch(target, request)
        if approved is None:
            if (self._view_priors is not None and request.skill == "perceive.survey"
                    and request.args.get("mode", "passive") == "active"
                    and "priors" not in request.args and "prior_scope" not in request.args):
                request.args.update(await self._view_priors.hints(target.qualified))
            return as_mapping(
                await self._request(
                    target.node_id,
                    target.link,
                    "skill.plan",
                    {
                        "workcell": target.workcell,
                        "skill": request.skill,
                        "args": dict(request.args),
                        "share_frames": self._share_frames,
                    },
                )
            )
        if not isinstance(approved, Mapping) or approved.get("args") != request.args:
            raise SkillRefusal(FAILURE_PLAN_UNVERIFIED, "approved plan arguments differ from request")
        saved = dict(approved)
        return {
            "plan": saved, "consent": "each_run",
            "permit_digest": run_permit_digest(
                workcell=str(saved.get("workcell") or ""),
                skill_id=str(saved.get("skill_id") or ""),
                version=str(saved.get("version") or ""),
                plan_digest=str(saved.get("digest") or ""),
                limits=as_mapping(saved.get("limits")),
            ),
        }

    async def _plan_batch(self, target: _Target, request: RunRequest) -> Mapping[str, Any]:
        listed = as_mapping(await self._request(
            target.node_id, target.link, "skill.list", {"workcell": target.workcell}))
        capability: Mapping[str, Any] = {}
        for cell in listed.get("workcells") or ():
            for entry in as_mapping(cell).get("skills") or ():
                if as_mapping(entry).get("skill_id") == request.skill:
                    capability = as_mapping(as_mapping(entry).get("batch_planning"))
        if capability.get("supported") is not True:
            raise SkillRefusal(FAILURE_SKILL_UNSUPPORTED, "node/skill does not advertise batch planning")
        from leapflow.hardware.skills.planning import PlanningSettings, Selection, candidates
        from leapflow.hardware.skills.protocol import SkillError
        try:
            settings = PlanningSettings(**dict(as_mapping(capability.get("limits"))))
            candidates(request.candidates, settings)
            Selection.from_mapping(request.selection)
            settings.check_size({"candidates": request.candidates, "selection": request.selection})
        except (SkillError, ValueError, TypeError) as exc:
            raise SkillRefusal(FAILURE_INVALID_REQUEST, str(exc)) from exc
        return as_mapping(await self._request(
            target.node_id, target.link, "skill.plan",
            {"workcell": target.workcell, "skill": request.skill,
             "candidates": request.candidates, "selection": request.selection,
             "share_frames": self._share_frames}, timeout_s=settings.timeout_s + 5.0))

    async def _run(
        self, target: _Target, request: RunRequest, planned: Mapping[str, Any],
        *, started_at: float | None = None,
    ) -> dict[str, Any]:
        """Answer a READ outcome, or verify, approve, start and follow the plan."""
        skill = request.skill
        if "outcome" in planned:  # a READ skill's result, or a refusal to plan
            outcome = as_mapping(planned['outcome'])
            if self._view_priors is not None and skill == 'perceive.survey':
                self._view_priors.record_decision(target.node_id, target.workcell,
                    str(as_mapping(outcome.get('result')).get('observation_scope', '')),
                    'planning', outcome, uuid.uuid4().hex)
            result = outcome_result(target.qualified, skill, outcome)
            checks = native_postconditions(outcome, workcell=target.qualified,
                started_at=started_at if started_at is not None else time.monotonic())
            if checks:
                result["skill_postconditions"] = checks
            if request.export_evidence:
                exported = await export_snapshot_result(
                    self._evidence_sink, result, workcell=target.qualified,
                    started_at=started_at if started_at is not None else time.monotonic(),
                    share_frames=self._share_frames,
                )
                status = exported.get("evidence", {}).get("status", "refused")
                shared = bool(exported.get("_attachments"))
                self._audit_record("skill_frames", target.qualified, skill,
                                   f"session evidence {status}; primary snapshot shared={shared}")
                return exported
            shared = share_frame(result, consent=self._share_frames)
            if shared:
                self._audit_record("skill_frames", target.qualified, skill, f"shared {shared}")
            return result
        plan = as_mapping(planned.get("plan"))
        permit_digest = str(planned.get("permit_digest") or "")
        problem = verify_wire_plan(plan, permit_digest) or plan_mismatch(
            plan, target.workcell, skill
        )
        if problem:
            logger.error("skill plan from %s failed verification: %s", target.node_id, problem)
            return refusal_result(
                FAILURE_PLAN_UNVERIFIED, problem, workcell=target.qualified, skill=skill
            )
        result: dict[str, Any] = {"status": "interrupted", "side_effect_state": SIDE_EFFECT_UNKNOWN}
        progress = result  # the guard may name the stage a caller left open; it rides out on the result
        try:
            result = await self._run_verified(target, request, plan, permit_digest, planned, progress)
        except asyncio.CancelledError:
            if run_id := str(result.get("run_id") or ""):
                note_cancellation("", run_id=run_id)
            raise
        finally:
            lineage = record_governed_plan(workcell=target.qualified, skill_id=skill,
                plan_digest=str(plan["digest"]), permit_digest=permit_digest,
                references=request.consultation_refs, result=result)
            run_id = str(result.get("run_id") or "")
            if lineage is not None and run_id:
                self._lineage[run_id] = lineage
                while len(self._lineage) > _MAX_TRACKED_RUNS:
                    self._lineage.pop(next(iter(self._lineage)))
        if progress.get("task_subtask_id"):
            result["task_subtask_id"] = progress["task_subtask_id"]
        return result

    async def _run_verified(self, target: _Target, request: RunRequest, plan: Mapping[str, Any],
                            permit_digest: str, planned: Mapping[str, Any],
                            progress: dict[str, Any]) -> dict[str, Any]:
        """The existing governance path, entered only after digest verification."""
        skill = request.skill
        if self._view_priors is not None and skill == "perceive.survey":
            self._view_priors.expect_scope(target.qualified, str(as_mapping(plan.get("basis")).get("observation_scope", "")))
        base = {
            "workcell": target.qualified,
            "skill": skill,
            "plan": plan_view(plan, str(planned.get("consent") or "")),
        }
        # The task guard settles what only a human can: its open items ride into the approval
        # as disclosure, so one prompt is both the plan consent and the task's structured review.
        review: tuple[str, ...] = ()
        context = current_tool_context()
        if context is not None and context.skill_invocation is not None and context.skill_invocation.task_digest:
            if context.task_effect_guard is None:
                return refusal_result(FAILURE_INVALID_REQUEST, "Task-aware physical execution requires the owning host checkpoint guard", skill=skill)
            guarded = context.task_effect_guard(plan)
            if guarded is not None and guarded.get("ok") is False:
                return guarded
            review = tuple(guarded.get("review") or ()) if guarded else ()
            if guarded and not context.task_subtask_id:
                progress["task_subtask_id"] = guarded["task_subtask_id"]
        basis = as_mapping(plan.get("basis"))
        grasps = list(as_mapping(basis.get("grasps")).values())
        if basis.get("grasp"):
            grasps.append(basis["grasp"])
        assumptions = tuple(dict.fromkeys(
            f"Use {g['measurement_assumption']} measurement for object {g.get('object_id', '')} "
            "as a task-local operating assumption despite unknown precision. This does not certify "
            "calibration or remove clipping, conflict, freshness, jaw or IK limits."
            for g in grasps if isinstance(g, Mapping) and g.get("measurement_assumption")))
        if assumptions:
            base["measurement_review"] = True
            review += assumptions
        if review:
            base["task_review"] = list(review)
        if request.dry_run:
            return {
                "ok": True,
                "dry_run": True,
                **base,
                "side_effect_state": SIDE_EFFECT_NONE,
                "next_step": "Call hw_skill_run again without dry_run to run it (needs approval).",
            }
        gated = await self._approve(target, plan, base)
        if isinstance(gated, dict):
            if self._view_priors is not None and skill == 'perceive.survey':
                self._view_priors.record_decision(target.node_id, target.workcell,
                    str(as_mapping(plan.get('basis')).get('observation_scope', '')),
                    'approval', gated, str(plan['digest']))
            return gated
        intent = request.intent[:MAX_INTENT_CHARS]
        started = await self._start(target, gated, permit_digest, base, intent)
        if isinstance(started, dict):
            if self._view_priors is not None and skill == 'perceive.survey':
                self._view_priors.record_decision(target.node_id, target.workcell,
                    str(as_mapping(plan.get('basis')).get('observation_scope', '')),
                    'admission', started, str(plan['digest']))
            return started
        # Preserve the confirmed run identity even if the waiting caller is cancelled.
        progress["run_id"] = started.run_id
        if not request.wait:
            return {
                "ok": True,
                **base,
                "run_id": started.run_id,
                "status": "running",
                "side_effect_state": SIDE_EFFECT_UNKNOWN,
                "next_step": "Follow it with hw_skill_status; stop it with hw_skill_stop.",
            }
        return await self._finish(target, started, _skill_ref(gated), base, request.timeout_s)

    async def node_run_inventory(self, *, node_id: str) -> dict[str, Any]:
        """Administrative read-only inventory of one explicitly configured node.

        This is not a registered tool or a caller-scope override. Operations
        reporting supplies its selected fleet node; the existing authenticated
        client and skill capability checks still apply. It neither acquires run
        ownership nor changes leases, lineage, or caller runtime feedback.
        """
        nodes = [node for node in self._nodes() if node_id and node.node_id == node_id]
        if len(nodes) != 1:
            return refusal_result(FAILURE_UNKNOWN_NODE, "Select one registered fleet node", node=node_id)
        try:
            link = await self._link(nodes[0])
            reply = await self._request(node_id, link, "skill.status", {})
        except SkillRefusal as refusal:
            return {"ok": False, "runs": [], "unavailable": [unavailable_entry(node_id, refusal)]}
        return {"ok": True, "runs": [run_view(node_id, run) for run in runs_of(reply)]}

    async def hw_skill_status(self, **kwargs: Any) -> dict[str, Any]:
        """Caller-owned runs in a tool context; administrative status otherwise."""
        run_id = str(kwargs.get("run_id") or "")
        if kwargs.get("owned_only") or current_tool_context() is not None:
            return await self._owned_status(run_id)
        runs: list[dict[str, Any]] = []
        unavailable: list[dict[str, Any]] = []
        for node_id, link in await self._links_for(run_id, unavailable):
            try:
                reply = await self._request(node_id, link, "skill.status", {"run_id": run_id})
            except SkillRefusal as refusal:
                unavailable.append(unavailable_entry(node_id, refusal))
                continue
            for run in runs_of(reply):
                if run_id and run.get("run_id") == run_id:
                    self._publish_runtime(node_id, run)
                runs.append(self._view(node_id, run))
        result: dict[str, Any] = {"ok": True, "runs": runs}
        if unavailable:
            result["unavailable"] = unavailable
        return result

    async def hw_skill_stop(self, **kwargs: Any) -> dict[str, Any]:
        """Stop one run, or every run on every node. Never needs approval.

        Renewal stops first: even when a node cannot be reached, its lease then
        lapses and the node halts the run on its own.
        """
        run_id = str(kwargs.get("run_id") or "")
        reason = str(kwargs.get("reason") or "") or "stopped from the host"
        if kwargs.get("owned_only") or current_tool_context() is not None:
            return await self._stop_owned(run_id, reason)
        for tracked in self._runs.values():
            if not run_id or tracked.run_id == run_id:
                _cancel(tracked.renewer)
        params: dict[str, Any] = {"reason": reason}
        if run_id:
            params["run_id"] = run_id
        stopped: list[dict[str, Any]] = []
        unavailable: list[dict[str, Any]] = []
        for node_id, link in await self._links_for(run_id, unavailable):
            try:
                reply = await self._request(node_id, link, "skill.stop", params)
            except SkillRefusal as refusal:
                unavailable.append(unavailable_entry(node_id, refusal))
                continue
            stopped.extend(self._view(node_id, run) for run in runs_of(reply))
        self._audit_record("skill_stop", run_id or "*", "", f"stopped={len(stopped)} {reason}")
        result: dict[str, Any] = {"ok": not unavailable, "stopped": stopped}
        if unavailable:
            result["unavailable"] = unavailable
            result["next_step"] = (
                "Unreachable nodes halt their runs when the lease lapses (seconds). Use "
                "hw_estop on the arm if motion must end now."
            )
        return result

    def _owner(self) -> tuple[str, str]:
        context = current_tool_context()
        return (self._session_identity(), str(context.workspace_root) if context is not None else "")

    def _owned_runs(self, run_id: str, *, include_terminal: bool = False) -> list[_HostRun]:
        owner = self._owner()
        return [run for run in self._runs.values()
                if run.owner == owner and (run.run_id == run_id if run_id
                                          else include_terminal or not run.terminal)]

    async def _owned_status(self, run_id: str) -> dict[str, Any]:
        runs, unavailable = [], []
        for tracked in self._owned_runs(run_id, include_terminal=True):
            if not tracked.run_id:
                unavailable.append({"node": tracked.node_id, "failure_code": FAILURE_EXECUTE_UNCONFIRMED,
                    "plan_digest": tracked.pending_plan, "side_effect_state": SIDE_EFFECT_UNKNOWN})
                continue
            link = self._links.get(tracked.node_id)
            run = await self._poll(tracked, link, 0.0, publish=bool(run_id)) if link is not None else None
            if run is None:
                unavailable.append({"node": tracked.node_id, "run_id": tracked.run_id,
                    "failure_code": FAILURE_STATUS_UNAVAILABLE, "side_effect_state": SIDE_EFFECT_UNKNOWN})
            else:
                runs.append(self._view(tracked.node_id, run))
        return {"ok": not unavailable, "runs": runs, "unavailable": unavailable}

    async def _stop_owned(self, run_id: str, reason: str) -> dict[str, Any]:
        """Stop only exact starts in this caller's table, independently of semantic work."""
        tracked_runs = self._owned_runs(run_id)
        if run_id and not tracked_runs:
            return refusal_result("not_session_owner", "This caller owns no such skill run", run_id=run_id)
        # Mark every pending start before yielding; a late receipt must stop, not renew.
        for tracked in tracked_runs:
            tracked.interrupted = True
            _cancel(tracked.renewer)

        async def stop_one(tracked: _HostRun) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            link = self._links.get(tracked.node_id)
            failure = {"node": tracked.node_id, "run_id": tracked.run_id,
                       "side_effect_state": SIDE_EFFECT_UNKNOWN}
            if not tracked.run_id or link is None:
                return [], [{**failure, "failure_code": FAILURE_EXECUTE_UNCONFIRMED}]
            replies = await self._stop_run(tracked, link, reason)
            exact = [self._view(tracked.node_id, run) for run in replies
                     if run.get("run_id") == tracked.run_id]
            return (exact, []) if exact else ([], [{**failure, "failure_code": FAILURE_STATUS_UNAVAILABLE}])

        results = await asyncio.gather(*(stop_one(tracked) for tracked in tracked_runs))
        stopped = [run for runs, _ in results for run in runs]
        unavailable = [failure for _, failures in results for failure in failures]
        return {"ok": not unavailable, "stopped": stopped, "unavailable": unavailable}

    async def hw_skill_label(self, **kwargs: Any) -> dict[str, Any]:
        """Record S2's verdict on a finished run as its episode's success label."""
        run_id = str(kwargs.get("run_id") or "").strip()
        success = kwargs.get("success")
        if not run_id or not isinstance(success, bool):
            return refusal_result(FAILURE_INVALID_ARGS, "run_id and a boolean success are required")
        params = {
            "run_id": run_id,
            "success": success,
            "note": str(kwargs.get("note") or "")[:MAX_LABEL_NOTE_CHARS],
        }
        unavailable: list[dict[str, Any]] = []
        refused: dict[str, Any] = {}
        for node_id, link in await self._links_for(run_id, unavailable):
            try:
                reply = as_mapping(await self._request(node_id, link, "skill.label", params))
            except SkillRefusal as refusal:
                unavailable.append(unavailable_entry(node_id, refusal))
                continue
            if "label" in reply:
                self._audit_record("skill_label", node_id, run_id, f"success={success}")
                return {"ok": True, "node": node_id, "label": as_mapping(reply["label"])}
            refused = as_mapping(reply.get("outcome"))
        result = refusal_result(
            str(refused.get("failure_code") or FAILURE_INVALID_ARGS),
            str(refused.get("message") or f"no node recorded run {run_id!r}"),
            run_id=run_id,
        )
        if unavailable:
            result["unavailable"] = unavailable
        return result

    # ── Run path ──

    async def _approve(
        self, target: _Target, plan: Mapping[str, Any], base: Mapping[str, Any]
    ) -> ActionDescriptor | dict[str, Any]:
        """The approved ``device.skill`` descriptor, or a refusal result."""
        mode = target.link.write_mode
        if mode == WRITE_MODE_OBSERVE_ONLY:
            return refusal_result(
                FAILURE_WRITES_DISABLED, f"node {target.node_id!r} is observe-only", **base
            )
        if mode == WRITE_MODE_PERMIT_REQUIRED and self._fleet.permit_issuer is None:
            return refusal_result(
                FAILURE_PERMIT_ISSUER_UNAVAILABLE,
                f"node {target.node_id!r} requires signed permits and this host has no "
                "permit issuer key",
                **base,
            )
        # The task review is what the human is actually confirming; it rides as its own
        # visible section, never inside the truncated plan detail.
        descriptor = ActionDescriptor.device_skill(
            node_id=target.node_id,
            workcell=target.workcell,
            skill_id=str(plan.get("skill_id") or ""),
            version=str(plan.get("version") or ""),
            summary=str(plan.get("summary") or ""),
            plan_digest=str(plan.get("digest") or ""),
            consent=str(base["plan"]["consent"]),
            limits={str(k): float(v) for k, v in as_mapping(plan.get("limits")).items()},
            metadata={
                **({"task_review": list(base["task_review"])} if base.get("task_review") else {}),
                **({"human_review": True, "approval_binding": {
                    "purpose": "measurement_assumption", "target": target.qualified,
                    "plan_digest": str(plan["digest"]),
                }} if base.get("measurement_review") else {}),
            },
        )
        decision = await self._governor.evaluate(
            WriteGovernanceRequest(
                device_id=target.qualified,
                channel_ids=(),
                values=(),
                descriptor=descriptor,
                identity=self._session_identity(),
                reversible=False,
            )
        )
        # Whether a human answered for this run: a prompt is user attention, and the
        # caller (a recipe, a report) must be able to count it honestly.
        base["approval"] = {"prompted": decision.prompted}
        if decision.allowed:
            return descriptor
        self._audit_record(
            "skill_run", target.qualified, _skill_ref(descriptor), f"denied: {decision.denial}"
        )
        result = refusal_result(FAILURE_APPROVAL_DENIED, decision.denial, **base)
        if decision.no_gate:
            from leapflow.hardware.tools import no_gate_interaction

            result["interaction_request"] = no_gate_interaction(target.qualified)
        return result

    async def _start(
        self,
        target: _Target,
        descriptor: ActionDescriptor,
        permit_digest: str,
        base: Mapping[str, Any],
        intent: str = "",
    ) -> _HostRun | dict[str, Any]:
        """Execute the approved plan and start renewing its lease, or a result."""
        skill_ref = _skill_ref(descriptor)
        params: dict[str, Any] = {
            "plan_digest": str(descriptor.metadata["plan_digest"]),
            "lease_s": self._lease_s,
        }
        if intent:
            params["intent"] = intent
        if target.link.write_mode == WRITE_MODE_PERMIT_REQUIRED:
            authorization = approved_authorization(descriptor, session_id=self._session_identity())
            params[PERMIT_PARAM] = self._fleet.permit_issuer.issue(
                audience=str(target.link.hello.get("node_id") or target.node_id),
                session_id=authorization.session_id,
                workspace=authorization.workspace,
                approval_id=authorization.approval_id,
                digest=permit_digest,
            ).to_dict()
        check_current_execution()
        self._prune()
        if len(self._runs) >= _MAX_TRACKED_RUNS:
            return refusal_result(FAILURE_EXECUTE_UNCONFIRMED,
                "Reconcile existing skill starts before admitting another run", **base)
        pending = "pending:" + uuid.uuid4().hex
        startup = _HostRun("", target.node_id, "", self._lease_s,
            owner=self._owner(), pending_plan=params["plan_digest"])
        self._runs[pending] = startup
        try:
            started = as_mapping(await target.link.client.request("skill.execute", params))
        except asyncio.CancelledError:
            startup.interrupted = True
            note_cancellation("Skill startup was sent without a confirmed identity; reconcile node state.")
            raise
        except _WIRE_ERRORS as exc:
            self._audit_record("skill_run", target.qualified, skill_ref, f"unconfirmed: {exc}")
            return refusal_result(
                FAILURE_EXECUTE_UNCONFIRMED,
                f"skill.execute was sent but not confirmed: {exc}",
                side_effect_state=SIDE_EFFECT_UNKNOWN,
                **base,
            )
        if "outcome" in started:
            outcome = as_mapping(started["outcome"])
            if outcome.get("side_effect_state") == SIDE_EFFECT_NONE:
                self._runs.pop(pending, None)
            self._audit_record("skill_run", target.qualified, skill_ref, audit_outcome(outcome))
            return {**outcome_result(target.qualified, str(base["skill"]), outcome), **base}
        run, lease = as_mapping(started.get("run")), as_mapping(started.get("lease"))
        lease_s = lease.get("lease_s")
        valid_lease = (isinstance(lease.get("control_id"), str) and bool(lease["control_id"])
                       and type(lease_s) in (int, float) and math.isfinite(lease_s) and lease_s > 0)
        if not isinstance(run.get("run_id"), str) or not run["run_id"]:
            return refusal_result(FAILURE_EXECUTE_UNCONFIRMED,
                "The startup receipt omitted run identity; reconcile node state",
                side_effect_state=SIDE_EFFECT_UNKNOWN, **base)
        if not valid_lease:
            startup.interrupted = True
        tracked = self._track(target, run, lease, startup=startup)
        self._runs.pop(pending, None)
        if tracked.interrupted:
            stopped = await self._stop_run(tracked, target.link, "startup interrupted or unconfirmed")
            exact = [self._view(target.node_id, item) for item in stopped if item.get("run_id") == tracked.run_id]
            return refusal_result(FAILURE_EXECUTE_UNCONFIRMED,
                "The start was interrupted or lacked a valid lease; verify its exact stop before resuming",
                side_effect_state=SIDE_EFFECT_UNKNOWN, **base) | {"run_id": tracked.run_id, "stopped": exact}
        self._publish_runtime(target.node_id, as_mapping(started.get("run")))
        self._audit_record("skill_run", target.qualified, skill_ref, f"started {tracked.run_id}")
        if self._audit is not None and PERMIT_PARAM in params:
            self._audit.record(action="skill_permit", device=target.qualified, channel=skill_ref,
                               identity=self._session_identity(), value={
                                   "run_id": tracked.run_id, "plan_digest": params["plan_digest"],
                                   "request_digest": permit_digest, "audience": target.node_id,
                                   "approval_id": authorization.approval_id,
                               })
        return tracked

    async def _finish(
        self,
        target: _Target,
        tracked: _HostRun,
        skill_ref: str,
        base: Mapping[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]:
        """Wait for the run's outcome and shape it."""
        run, timed_out = await self._await_run(tracked, target.link, timeout_s)
        if run is None:
            return refusal_result(
                FAILURE_STATUS_UNAVAILABLE,
                "the run started but its state could not be read; the host asked the node "
                "to stop it and ended lease renewal, so the node's deadman halts it",
                side_effect_state=SIDE_EFFECT_UNKNOWN,
                run_id=tracked.run_id,
                **base,
            )
        result = {**self._view(target.node_id, run), "skill": base["skill"], "plan": base["plan"],
                  "approval": base["approval"]}
        if run.get("outcome"):
            self._audit_record(
                "skill_run", target.qualified, skill_ref, audit_outcome(as_mapping(run["outcome"]))
            )
        if timed_out:
            result["timed_out"] = True
            result["next_step"] = (
                f"The host stopped waiting after {timeout_s:g}s and stopped the run. "
                + next_step(FAILURE_STOPPED, str(result.get("side_effect_state") or ""))
            )
        return result

    def _track(self, target: _Target, run: Mapping[str, Any], lease: Mapping[str, Any],
               *, startup: _HostRun | None = None) -> _HostRun:
        tracked = startup or _HostRun("", target.node_id, "", self._lease_s, owner=self._owner())
        tracked.run_id = str(run.get("run_id") or "")
        tracked.control_id = str(lease.get("control_id") or "")
        if not tracked.interrupted:
            tracked.lease_s = float(lease.get("lease_s") or self._lease_s)
            tracked.renewer = asyncio.get_running_loop().create_task(
                self._renew(tracked, target.link.client), name=f"skill-lease-{tracked.run_id[:8]}"
            )
        self._prune()
        self._runs[tracked.run_id] = tracked
        return tracked

    async def _renew(self, tracked: _HostRun, client: SkillNodeClient) -> None:
        """Keep the run's lease alive until the node ends it or the lease lapses.

        A failed renewal is retried while the lease it renews still has time left,
        because the node is busy running the very skill this lease protects: it is
        momentarily slow, not gone. Ending renewal on the first failure turned one
        slow reply into a deadman halt of a healthy run -- the arm dropped to standby
        mid-capture, the host then read the halt as an unreadable status, and the
        cleanup could no longer reach the node either. Only a lease that has run out
        is recorded, and the node's deadman owns that outcome.
        """
        interval = max(0.05, tracked.lease_s / 3.0)
        loop = asyncio.get_running_loop()
        lapses_at = loop.time() + tracked.lease_s
        while True:
            await asyncio.sleep(interval)
            try:
                reply = as_mapping(
                    await asyncio.wait_for(
                        client.request("control.renew", {"control_id": tracked.control_id}),
                        # Never the whole lease: a renewal that spends the lease by
                        # waiting has already lost it, so bound the wait by what is left.
                        timeout=max(0.05, lapses_at - loop.time()),
                    )
                )
            except asyncio.TimeoutError:
                tracked.lease_error = "lease renewal timed out"
            except _WIRE_ERRORS as exc:
                tracked.lease_error = f"lease renewal failed: {exc}"
            else:
                if reply.get("ok"):
                    lapses_at = loop.time() + tracked.lease_s
                    continue
                if reply.get("failure_code") == "session_halted":
                    return  # the run ended; its lease went with it
                tracked.lease_error = str(reply.get("error") or reply.get("failure_code"))
            logger.warning("skill run %s: %s", tracked.run_id[:8], tracked.lease_error)
            if loop.time() >= lapses_at:
                return  # the lease is spent; the node's deadman ends the run
            interval = max(0.05, (lapses_at - loop.time()) / 3.0)

    async def _await_run(
        self, tracked: _HostRun, link: _Link, timeout_s: float
    ) -> tuple[dict[str, Any] | None, bool]:
        """Poll until the run ends or *timeout_s* passes (then stop it): ``(run, timed_out)``.

        A run whose status cannot be read is stopped too, and its lease renewal
        ends with it: an unobservable run must fall to the node's deadman, never
        keep moving on a lease the host renews blind.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        run: dict[str, Any] | None = None
        try:
            while (remaining := deadline - loop.time()) > 0:
                run = await self._poll(tracked, link, self._poll_wait(tracked, remaining))
                if run is None:
                    await self._stop_run(tracked, link, "the host lost the run's status")
                    return None, False
                if run.get("outcome"):
                    return run, False
        except asyncio.CancelledError:
            # The turn was cancelled: never leave the arm running unattended. The
            # stop is awaited within its bound so the node's own account of the
            # halted devices travels up with the cancellation: the result nobody
            # will read is the only other place it could go.
            stop = self._spawn(self._stop_run(tracked, link, "the host turn was cancelled"))
            try:
                stopped = await asyncio.shield(stop)
            except asyncio.CancelledError:
                stopped = []  # cancelled again: the stop still finishes in the background
            note_cancellation(stopped_run_note(tracked.node_id, stopped, run_id=tracked.run_id))
            raise
        await self._stop_run(tracked, link, f"host wait timed out after {timeout_s:g}s")
        return (await self._poll(tracked, link, 0.0)) or run, True

    @staticmethod
    def _poll_wait(tracked: _HostRun, remaining: float) -> float:
        """How long one ``skill.status`` may hold the wire, never over a third of the lease.

        The status wait used to be the full ``STATUS_WAIT_S`` (2 s), which is the whole
        default lease: one long-poll could then consume the period its sibling renewal
        had to land in, and a node that answered slowly answered the renewal too late.
        """
        return min(STATUS_WAIT_S, max(0.05, tracked.lease_s / 3.0), remaining)

    async def _poll(self, tracked: _HostRun, link: _Link, wait_s: float, *, publish: bool = True) -> dict[str, Any] | None:
        try:
            reply = await link.client.request(
                "skill.status", {"run_id": tracked.run_id, "wait_s": wait_s}
            )
        except _WIRE_ERRORS as exc:
            logger.warning("skill run %s: status failed: %s", tracked.run_id[:8], exc)
            return None
        found = [run for run in runs_of(reply) if run.get("run_id") == tracked.run_id]
        if not found:
            return None
        run = dict(found[0])
        if publish:
            self._publish_runtime(tracked.node_id, run)
        return run

    @staticmethod
    def _host_observation(node: Any, item: Mapping[str, Any]) -> dict[str, Any]:
        observation = dict(item)
        device = str(item.get("device_id") or "")
        if node is not None and device:
            observation["device_id"] = node.host_device_id(device)
            source = str(item.get("source") or "")
            if source == device or source == f"{device}.{item.get('channel_id') or ''}":
                observation["source"] = observation["device_id"] + (
                    f".{item['channel_id']}" if item.get("channel_id") else "")
        return observation

    def _qualify_attachments(self, node_id: str, result: dict[str, Any]) -> None:
        """Namespace frame evidence at the existing host attachment boundary."""
        try:
            node = next((node for node in self._nodes() if node.node_id == node_id), None)
            for attachment in (result.get("_attachments") or ())[:64]:
                if isinstance(attachment, dict) and isinstance(attachment.get("observation"), Mapping):
                    attachment["observation"] = self._host_observation(node, attachment["observation"])
        except Exception:  # noqa: BLE001 - optional references cannot fail a physical task
            logger.debug("skill frame namespace unavailable", exc_info=True)

    def _publish_runtime(self, node_id: str, run: Mapping[str, Any]) -> None:
        """Forward existing node feedback to the caller; no observer RPC or capture."""
        context = current_tool_context()
        if context is None or context.report_runtime is None:
            return
        try:
            node = next((node for node in self._nodes() if node.node_id == node_id), None)
            evidence = as_mapping(run.get("evidence"))
            runtime = as_mapping(run.get("runtime")) or as_mapping(evidence.get("runtime"))
            observations = []
            for item in (runtime.get("observations") or ())[:64]:
                observations.append(self._host_observation(node, as_mapping(item)))
            workcell = str(run.get("workcell") or "")
            if not workcell.startswith(f"{node_id}/"):
                workcell = f"{node_id}/{workcell}"
            context.report_runtime({**run, "workcell": workcell,
                                    "progress": runtime.get("progress"), "observations": observations})
        except Exception:  # noqa: BLE001 - feedback cannot fail a physical task
            logger.debug("skill runtime feedback unavailable", exc_info=True)

    async def _stop_run(self, tracked: _HostRun, link: _Link, reason: str) -> list[dict[str, Any]]:
        """Ask the node to stop the run; the stopped runs it answered with (none if unconfirmed)."""
        _cancel(tracked.renewer)
        try:
            reply = await asyncio.wait_for(
                link.client.request("skill.stop", {"run_id": tracked.run_id, "reason": reason}),
                timeout=STOP_REQUEST_S,
            )
        except asyncio.TimeoutError:
            logger.warning("skill run %s: stop timed out (lease will lapse)", tracked.run_id)
            return []
        except _WIRE_ERRORS as exc:
            logger.warning("skill run %s: stop failed (lease will lapse): %s", tracked.run_id, exc)
            return []
        return [dict(run) for run in runs_of(reply)]

    # ── Resolution ──

    def _nodes(self) -> list[Any]:
        # Unregistered (pending-retry) nodes are listed by topology for visibility
        # but have no admitted declarations host-side, so they never run skills.
        return [node for node in self._fleet.topology().nodes if node.status != "unregistered"]

    async def _link(self, node: Any) -> _Link:
        """The node's client with a fresh hello; refuses nodes without ``skill.v1``."""
        key = (node.node_id, node.endpoint, node.token)
        link = self._links.get(node.node_id)
        if link is not None and link.key != key:
            await link.client.close()
            link = None
        if link is None:
            link = _Link(key=key, client=self._client_factory(node), hello={})
            self._links[node.node_id] = link
        try:
            link.hello = as_mapping(await link.client.connect())
        except _WIRE_ERRORS as exc:
            raise unreachable(node.node_id, exc) from exc
        if CAP_SKILL_V1 not in tuple(link.hello.get("capabilities") or ()):
            raise SkillRefusal(
                FAILURE_SKILL_UNSUPPORTED, f"node {node.node_id!r} does not offer {CAP_SKILL_V1}"
            )
        return link

    async def _resolve(self, workcell: str) -> _Target:
        """``node/cell`` names its node; a bare ``cell`` must match on exactly one node."""
        node_id, _, cell = workcell.rpartition("/")
        if not cell:
            raise SkillRefusal(FAILURE_INVALID_REQUEST, "workcell is required (see hw_skill_list)")
        nodes = self._nodes()
        if not nodes:
            raise SkillRefusal(FAILURE_NO_SKILL_NODES, "no hardware node is registered")
        if node_id:
            nodes = [node for node in nodes if node.node_id == node_id]
            if not nodes:
                raise SkillRefusal(FAILURE_UNKNOWN_NODE, f"no fleet node {node_id!r}")
        if len(nodes) == 1:
            return _Target(nodes[0].node_id, cell, await self._link(nodes[0]))
        matches: list[_Target] = []
        for node in nodes:
            try:
                link = await self._link(node)
                listed = await self._request(node.node_id, link, "skill.list", {"workcell": cell})
            except SkillRefusal:
                continue
            if as_mapping(listed).get("workcells"):
                matches.append(_Target(node.node_id, cell, link))
        if not matches:
            raise SkillRefusal(
                FAILURE_UNKNOWN_WORKCELL, f"no reachable node offers workcell {cell!r}"
            )
        if len(matches) > 1:
            names = ", ".join(match.qualified for match in matches)
            raise SkillRefusal(FAILURE_AMBIGUOUS_WORKCELL, f"workcell {cell!r} is on {names}")
        return matches[0]

    async def _links_for(
        self, run_id: str, unavailable: list[dict[str, Any]]
    ) -> list[tuple[str, _Link]]:
        """The owning node of a tracked *run_id*, otherwise every skill node."""
        tracked = self._runs.get(run_id) if run_id else None
        nodes = self._nodes()
        if tracked is not None:
            nodes = [node for node in nodes if node.node_id == tracked.node_id] or nodes
        links: list[tuple[str, _Link]] = []
        for node in nodes:
            try:
                links.append((node.node_id, await self._link(node)))
            except SkillRefusal as refusal:
                if refusal.failure_code != FAILURE_SKILL_UNSUPPORTED:
                    unavailable.append(unavailable_entry(node.node_id, refusal))
        return links

    @staticmethod
    async def _request(node_id: str, link: _Link, method: str, params: Mapping[str, Any],
                       *, timeout_s: float | None = None) -> Any:
        """A request whose failure means nothing moved: raised as a NONE refusal."""
        try:
            if timeout_s is not None:
                return await link.client.request(method, params, timeout_s=timeout_s)
            return await link.client.request(method, params)
        except _WIRE_ERRORS as exc:
            raise unreachable(node_id, exc) from exc

    # ── Bookkeeping ──

    def _view(self, node_id: str, run: Mapping[str, Any]) -> dict[str, Any]:
        """``run_view`` plus host knowledge; an ended run stops being tracked."""
        view = run_view(node_id, run)
        if self._view_priors is not None:
            self._view_priors.record_run(node_id, run)
        run_id = str(run.get("run_id") or "")
        lineage = self._lineage.get(run_id)
        if lineage is not None:
            record_governed_outcome(lineage, view)
        tracked = self._runs.get(run_id)
        if tracked is None:
            return view
        if tracked.lease_error:
            view["lease_error"] = tracked.lease_error
        if run.get("outcome"):
            _cancel(tracked.renewer)
            outcome = as_mapping(run["outcome"])
            stops = run.get("stops") or as_mapping(run.get("evidence")).get("stops") or as_mapping(outcome.get("evidence")).get("stops")
            tracked.terminal = (all(as_mapping(stop).get("stop_verified") is True for stop in as_mapping(stops).values())
                                if stops else outcome.get("side_effect_state") == SIDE_EFFECT_NONE
                                or run.get("status") == "succeeded")
        return view

    def _prune(self) -> None:
        """Bound bookkeeping by retiring confirmed terminal ownership, never uncertain starts."""
        if len(self._runs) < _MAX_TRACKED_RUNS:
            return
        for run_id, tracked in list(self._runs.items()):
            if tracked.terminal:
                self._runs.pop(run_id, None)

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        """Run *coro* under the service's drain-on-close bookkeeping and return its task."""
        task = asyncio.get_running_loop().create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    def _session_identity(self) -> str:
        from leapflow.tools.execution_context import current_tool_context

        context = current_tool_context()
        session_id = getattr(context, "session_id", "") if context is not None else ""
        return str(session_id or self._fallback_session_id)

    def _audit_record(self, action: str, device: str, channel: str, outcome: str) -> None:
        if self._audit is None:
            return
        self._audit.record(
            action=action,
            device=device,
            channel=channel,
            outcome=outcome,
            identity=self._session_identity(),
        )


def _skill_ref(descriptor: ActionDescriptor) -> str:
    return f"{descriptor.metadata['skill_id']}@{descriptor.metadata['version']}"


def _cancel(task: asyncio.Task[Any] | None) -> None:
    if task is not None and not task.done():
        task.cancel()


__all__ = [
    "DEFAULT_LEASE_S",
    "DEFAULT_RUN_TIMEOUT_S",
    "MAX_RUN_TIMEOUT_S",
    "SkillNodeClient",
    "SkillService",
    "build_skill_tools",
]
