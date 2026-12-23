# Copyright (c) Alibaba, Inc. and its affiliates.
"""Host ``hw_skill_*`` tools against real node servers over simulated workcells.

Covers the governed run path end to end -- plan, host-side plan verification,
approval as one ``device.skill`` action, a plan-bound permit in
``permit_required`` mode, execute, and lease renewal -- plus every refusal
before motion (which must move nothing), the stop paths (explicit stop, host
timeout, cancelled turn, closed service), and the S2-facing result contract.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pytest

from leapflow.engine.context.result_budget import fit_result_to_budget
from leapflow.hardware.fleet import FleetNode
from leapflow.hardware.lhp.client import DirectLhpClient
from leapflow.hardware.lhp.permit import (
    PermitIssuer,
    PermitVerifier,
    generate_keypair,
    save_private_key,
)
from leapflow.hardware.lhp.server import (
    WRITE_MODE_OBSERVE_ONLY,
    WRITE_MODE_PERMIT_REQUIRED,
    WRITE_MODE_TRUSTED_V1,
    LhpNodeServer,
)
from leapflow.hardware.risk import HardwareRiskClassifier
from leapflow.hardware.skill_results import (
    FAILURE_AMBIGUOUS_WORKCELL,
    FAILURE_APPROVAL_DENIED,
    FAILURE_EXECUTE_UNCONFIRMED,
    FAILURE_NODE_UNREACHABLE,
    FAILURE_PERMIT_ISSUER_UNAVAILABLE,
    FAILURE_PLAN_UNVERIFIED,
    FAILURE_STATUS_UNAVAILABLE,
    FAILURE_WRITES_DISABLED,
    declare_task_progress,
    next_step,
    outcome_fields,
    program_identity,
    stopped_run_note,
)
from leapflow.hardware.skill_tools import SkillService, build_skill_tools
from leapflow.hardware.skills.builtin.motion import skills as motion_skills
from leapflow.hardware.skills.builtin.sequence import skills as sequence_skills
from leapflow.hardware.skills.episodes import EpisodeSettings, latest_labels
from leapflow.hardware.skills.protocol import (
    FAILURE_CALIBRATION_STALE,
    FAILURE_LEASE_LOST,
    FAILURE_PLAN_STALE,
    FAILURE_PLAN_UNKNOWN,
    FAILURE_STOPPED,
    FAILURE_TIMEOUT,
    FAILURE_UNKNOWN_SKILL,
    FAILURE_UNKNOWN_WORKCELL,
    SIDE_EFFECT_COMMITTED,
    SIDE_EFFECT_NONE,
    SIDE_EFFECT_PARTIAL,
    SIDE_EFFECT_UNKNOWN,
    STATUS_SUCCEEDED,
)
from leapflow.hardware.skills.runtime import SkillRuntime, SkillRuntimeSettings
from leapflow.security.actions import ActionDescriptor, ActionKind
from leapflow.security.risk import RiskLevel
from leapflow.tools.execution_context import CancellationEvidence, take_cancellation_evidence
from tests._harness.skill_stubs import (
    SEQUENCE,
    WORKCELL_ID,
    SimArmTransport,
    SkillNodeRegistry,
    move_by,
    write_workcell,
)

NODE_ID = "jetson01"
QUALIFIED = f"{NODE_ID}/{WORKCELL_ID}"
MOVE = {"workcell": WORKCELL_ID, "skill": SEQUENCE, "args": move_by(10)}


class _Node:
    """A node server over a simulated, calibrated workcell that trusts *issuer*."""

    def __init__(
        self,
        tmp_path: Path,
        issuer: PermitIssuer,
        *,
        node_id: str = NODE_ID,
        write_mode: str = WRITE_MODE_TRUSTED_V1,
        cell: Mapping[str, Any] | None = None,
        node_skills: tuple[Any, ...] | None = None,
        devices: Mapping[str, Any] | None = None,
        **sim: Any,
    ) -> None:
        root = tmp_path / node_id
        self.registry = SkillNodeRegistry(
            SimArmTransport(**sim), store_path=root / "cal.duckdb", devices=devices
        )
        self.registry.calibrate_cell()
        write_workcell(root / "workcells", cell) if cell is not None else write_workcell(root / "workcells")
        self.runtime = SkillRuntime(
            self.registry,
            settings=SkillRuntimeSettings(workcells_dir=root / "workcells"),
            skills=node_skills if node_skills is not None else (*motion_skills(), *sequence_skills()),
            poll_s=0.005,
        )
        self.server = LhpNodeServer(
            self.registry,
            node_id=node_id,
            write_mode=write_mode,
            permit_verifier=PermitVerifier({issuer.key_id: issuer.public_key}, node_id=node_id),
            skill_runtime=self.runtime,
        )
        self.fleet_node = FleetNode(
            node_id=node_id, display_name=node_id, endpoint=f"tcp://{node_id}:8767"
        )

    @property
    def sim(self) -> SimArmTransport:
        return self.registry.sim


class _Fleet:
    """The FleetManager surface the skill service reads."""

    def __init__(self, nodes: list[_Node], permit_issuer: PermitIssuer | None) -> None:
        self.nodes = nodes
        self._issuer = permit_issuer

    @property
    def permit_issuer(self) -> PermitIssuer | None:
        return self._issuer

    def topology(self) -> SimpleNamespace:
        return SimpleNamespace(nodes=tuple(node.fleet_node for node in self.nodes))


class _Gate:
    """A human answering every prompt."""

    def __init__(self, approve: bool = True) -> None:
        self.approve = approve
        self.seen: list[ActionDescriptor] = []

    async def evaluate(self, descriptor: ActionDescriptor) -> SimpleNamespace:
        self.seen.append(descriptor)
        return SimpleNamespace(approved=self.approve, user_consent=True, denial_message="the user declined")


class _Audit:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def record(self, **fields: Any) -> None:
        self.records.append(fields)


class _Tampering:
    """A client that lets a test rewrite requests or replies, or fail methods."""

    def __init__(
        self,
        inner: DirectLhpClient,
        *,
        on_reply: Any = None,
        on_params: Any = None,
        fail: str | tuple[str, ...] = (),
    ) -> None:
        self._inner = inner
        self._on_reply = on_reply
        self._on_params = on_params
        self._fail = (fail,) if isinstance(fail, str) else tuple(fail)
        self.calls: list[str] = []

    async def connect(self) -> Mapping[str, Any]:
        return await self._inner.connect()

    async def request(self, method: str, params: Mapping[str, Any] | None = None,
                      *, timeout_s: float | None = None) -> Any:
        self.calls.append(method)
        if method in self._fail:
            raise OSError("connection reset by peer")
        if self._on_params is not None:
            params = self._on_params(method, dict(params or {}))
        reply = await self._inner.request(method, params, timeout_s=timeout_s)
        return self._on_reply(method, reply) if self._on_reply is not None else reply

    async def close(self) -> None:
        await self._inner.close()


class _Rig:
    """Nodes, the fleet view, a gate, and the service under test."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        nodes: tuple[str, ...] = (NODE_ID,),
        write_mode: str = WRITE_MODE_TRUSTED_V1,
        host_issuer: bool = True,
        gate: _Gate | None = None,
        no_gate: bool = False,
        lease_s: float = 0.3,
        wrap: Any = None,
        share_frames: bool = False,
        **sim: Any,
    ) -> None:
        self.issuer = PermitIssuer(generate_keypair()[0])
        self.nodes = [
            _Node(tmp_path, self.issuer, node_id=node_id, write_mode=write_mode, **sim)
            for node_id in nodes
        ]
        servers = {node.fleet_node.node_id: node.server for node in self.nodes}
        self.gate = None if no_gate else (gate or _Gate())
        self.audit = _Audit()

        def factory(fleet_node: FleetNode) -> Any:
            client = DirectLhpClient(servers[fleet_node.node_id])
            return wrap(client) if wrap is not None else client

        self.service = SkillService(
            _Fleet(self.nodes, self.issuer if host_issuer else None),
            gate=self.gate,
            audit_log=self.audit,
            session_id="session-1",
            client_factory=factory,
            lease_s=lease_s,
            share_frames=share_frames,
        )

    @property
    def sim(self) -> SimArmTransport:
        return self.nodes[0].sim

    @property
    def runtime(self) -> SkillRuntime:
        return self.nodes[0].runtime


@pytest.fixture
async def rigs() -> Any:
    built: list[_Rig] = []

    def make(tmp_path: Path, **kwargs: Any) -> _Rig:
        rig = _Rig(tmp_path, **kwargs)
        built.append(rig)
        return rig

    yield make
    for rig in built:
        await rig.service.close()
        for node in rig.nodes:
            await node.server.stop()
            await node.runtime.close()


async def _until(predicate: Any, timeout_s: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "condition never held"
        await asyncio.sleep(0.01)


def _run_ended(runtime: SkillRuntime) -> bool:
    runs = runtime.status()
    return bool(runs) and not any(run.running for run in runs)


# ── Catalog ──────────────────────────────────────────────────────────────────


async def test_list_qualifies_workcells_by_node(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path)
    result = await rig.service.hw_skill_list()
    (cell,) = result["workcells"]
    assert result["ok"] and cell["workcell"] == QUALIFIED
    assert "not whole-task readiness" in cell["availability_scope"]
    assert "native admission" in cell["availability_scope"]
    skills = {skill["skill_id"]: skill for skill in cell["skills"]}
    assert skills[SEQUENCE]["available"] is True
    # The catalog names arguments in one line; the full schema is disclosed per skill.
    assert skills[SEQUENCE]["args"]["steps"].startswith("array")
    assert all("args_schema" not in skill for skill in skills.values())
    detail = await rig.service.hw_skill_list(skill=SEQUENCE)
    (narrowed,) = detail["workcells"]
    (only,) = narrowed["skills"]
    assert only["skill_id"] == SEQUENCE and only["args_schema"]["properties"]["steps"]
    assert narrowed["availability_scope"] == cell["availability_scope"]


async def test_describe_workcell_skill_miss_guides_to_read_only_schema_lookup(tmp_path: Path, rigs: Any) -> None:
    from leapflow.engine.context.context_control import ToolEvidenceBuilder
    from leapflow.hardware.skill_tool_defs import build_skill_tools
    from leapflow.hardware.skills.builtin.scene import skills as scene_skills
    from leapflow.plugins.tool_plugins.bridge import BridgePlugin
    from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context

    clients = []

    def wrap(client: DirectLhpClient) -> _Tampering:
        wrapped = _Tampering(client)
        clients.append(wrapped)
        return wrapped

    rig = rigs(tmp_path, node_skills=scene_skills(), wrap=wrap)
    tools = build_skill_tools(rig.service)
    definitions = [tool.to_openai_schema() for tool in tools]
    bridge = BridgePlugin()
    bridge.bind_runtime(capability_catalog_provider=lambda: definitions)

    for skill in ("perceive.snapshot", "perceive.lift", "grasp.propose"):
        args = {"tool_name": skill}
        miss = await bridge._tool_describe_handler(args)
        feedback = ToolEvidenceBuilder().build("tool_describe", args, miss)
        assert miss["ok"] is False and "activate_tools" not in miss
        assert f'hw_skill_list with {{"skill": "{skill}"}}' in feedback["recovery_hint"]
    assert clients == []  # A describe miss does not contact or invoke a node.

    lookup = await bridge._tool_describe_handler({"tool_name": "hw_skill_list"})
    assert lookup["activate_tools"] == ["hw_skill_list"]
    for skill in ("perceive.snapshot", "perceive.lift", "grasp.propose"):
        detail = await rig.service.hw_skill_list(skill=skill)
        (cell,) = detail["workcells"]
        (entry,) = cell["skills"]
        assert cell["workcell"] == QUALIFIED
        assert entry["skill_id"] == skill and entry["args_schema"]["type"] == "object"
    assert clients[0].calls == ["skill.list"] * 3
    assert rig.gate.seen == []

    restricted = ToolExecutionContext.from_strings(workspace_root=str(tmp_path), capability_catalog=lambda: [])
    token = set_tool_context(restricted)
    try:
        miss = await bridge._tool_describe_handler({"tool_name": "perceive.snapshot"})
        assert "recovery_hint" not in miss
    finally:
        reset_tool_context(token)


async def test_list_refuses_a_skill_no_workcell_offers(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path)
    result = await rig.service.hw_skill_list(skill="no.such_skill")
    assert result["ok"] is False and result["failure_code"] == FAILURE_UNKNOWN_SKILL
    assert result["side_effect_state"] == SIDE_EFFECT_NONE


async def test_list_reports_an_unreachable_node_without_failing(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path, wrap=lambda client: _Tampering(client, fail="skill.list"))
    result = await rig.service.hw_skill_list()
    assert result["ok"] and result["workcells"] == []
    (entry,) = result["unavailable"]
    assert entry["failure_code"] == FAILURE_NODE_UNREACHABLE


# ── The governed run path ────────────────────────────────────────────────────


async def test_trusted_run_is_approved_as_one_skill_action_and_moves(
    tmp_path: Path, rigs: Any
) -> None:
    rig = rigs(tmp_path)
    result = await rig.service.hw_skill_run(**MOVE)
    assert result["ok"] and result["status"] == STATUS_SUCCEEDED, result
    assert result["workcell"] == QUALIFIED and rig.sim.batches
    (descriptor,) = rig.gate.seen
    assert descriptor.kind == ActionKind.DEVICE_SKILL.value
    assert descriptor.resource.startswith(f"skill:{QUALIFIED}:{SEQUENCE}@")
    assert descriptor.metadata["plan_digest"] == result["plan"]["digest"]
    actions = [record["outcome"] for record in rig.audit.records]
    assert any(text.startswith("started ") for text in actions)
    assert result["approval"] == {"prompted": True}


async def test_a_run_covered_by_existing_consent_is_not_reported_as_a_prompt(
    tmp_path: Path, rigs: Any
) -> None:
    class _Covered(_Gate):
        """An existing grant answered this one: allowed, and nobody was asked."""

        async def evaluate(self, descriptor: ActionDescriptor) -> SimpleNamespace:
            self.seen.append(descriptor)
            return SimpleNamespace(approved=True, user_consent=False)

    rig = rigs(tmp_path, gate=_Covered())

    result = await rig.service.hw_skill_run(**MOVE)

    assert result["ok"] and result["approval"] == {"prompted": False}
    preview = await rig.service.hw_skill_run(**MOVE, dry_run=True)
    assert preview["ok"] and "approval" not in preview


async def test_permit_required_run_carries_a_plan_bound_permit(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path, write_mode=WRITE_MODE_PERMIT_REQUIRED)
    result = await rig.service.hw_skill_run(**MOVE)
    assert result["ok"] and result["status"] == STATUS_SUCCEEDED, result
    assert rig.sim.batches


async def test_permit_required_without_a_host_key_refuses_before_asking(
    tmp_path: Path, rigs: Any
) -> None:
    rig = rigs(tmp_path, write_mode=WRITE_MODE_PERMIT_REQUIRED, host_issuer=False)
    result = await rig.service.hw_skill_run(**MOVE)
    assert result["failure_code"] == FAILURE_PERMIT_ISSUER_UNAVAILABLE
    assert "permit-key" in result["next_step"]
    assert rig.gate.seen == [] and rig.sim.batches == []


async def test_observe_only_node_refuses_writes(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path, write_mode=WRITE_MODE_OBSERVE_ONLY)
    result = await rig.service.hw_skill_run(**MOVE)
    assert result["failure_code"] == FAILURE_WRITES_DISABLED
    assert rig.gate.seen == [] and rig.sim.batches == []


async def test_preview_handoff_survives_budgeting_and_executes_the_same_plan_once(
    tmp_path: Path, rigs: Any,
) -> None:
    rig = rigs(tmp_path, write_mode=WRITE_MODE_PERMIT_REQUIRED, wrap=_Tampering)
    preview = await rig.service.hw_skill_run(**MOVE, dry_run=True)
    assert preview["ok"] and preview["dry_run"] and preview["plan"]["digest"]
    assert preview["side_effect_state"] == SIDE_EFFECT_NONE
    assert "approved_plan" in preview["next_step"] and "plan.args" in preview["next_step"]
    assert rig.gate.seen == [] and rig.sim.batches == []
    assert not rig.runtime.status()

    budget = len(fit_result_to_budget(preview, 100_000)) + 100
    payload = {**preview, "diagnostics": "x" * budget}
    fitted = json.loads(fit_result_to_budget(payload, budget))
    assert fitted["context_compacted"] and "diagnostics" not in fitted
    for field in ("ok", "dry_run", "workcell", "skill", "plan", "next_step", "side_effect_state"):
        assert fitted[field] == preview[field]
    omitted = json.loads(fit_result_to_budget(payload, 160))
    assert omitted["context_fields_omitted"]
    assert not {"workcell", "skill", "plan", "next_step"} & omitted.keys()

    exact = {"workcell": fitted["workcell"], "skill": fitted["skill"],
             "args": fitted["plan"]["args"], "approved_plan": fitted["plan"]}
    result = await rig.service.hw_skill_run(**exact)
    assert result["ok"] and result["side_effect_state"] == SIDE_EFFECT_COMMITTED, result
    assert result["plan"]["digest"] == preview["plan"]["digest"]
    assert [d.metadata["plan_digest"] for d in rig.gate.seen] == [preview["plan"]["digest"]]
    link = rig.service._links[NODE_ID].client
    assert link.calls.count("skill.plan") == link.calls.count("skill.execute") == 1
    repeated = await rig.service.hw_skill_run(**exact)
    assert repeated["failure_code"] == FAILURE_PLAN_UNKNOWN
    assert len(rig.sim.batches) == 1


@pytest.mark.parametrize(("case", "code"), [
    ("denied", FAILURE_APPROVAL_DENIED),
    ("edited", FAILURE_PLAN_UNVERIFIED),
    ("expired", FAILURE_PLAN_UNKNOWN),
    ("changed_start", FAILURE_PLAN_STALE),
])
async def test_invalid_preview_continuations_move_nothing(
    tmp_path: Path, rigs: Any, monkeypatch: pytest.MonkeyPatch, case: str, code: str,
) -> None:
    rig = rigs(tmp_path, gate=_Gate(approve=case != "denied"), wrap=_Tampering)
    preview = await rig.service.hw_skill_run(**MOVE, dry_run=True)
    assert preview["ok"], preview
    if case == "expired":
        expired_at = rig.runtime._clock() + rig.runtime._settings.plan_ttl_s + 1
        monkeypatch.setattr(rig.runtime, "_clock", lambda: expired_at)
    elif case == "changed_start":
        rig.sim.pose[2] += 50
    result = await rig.service.hw_skill_run(
        workcell=preview["workcell"], skill=preview["skill"], approved_plan=preview["plan"],
        args=move_by(5) if case == "edited" else preview["plan"]["args"],
    )
    assert not result["ok"] and result["failure_code"] == code, result
    assert result["side_effect_state"] == SIDE_EFFECT_NONE and result["next_step"]
    assert not rig.sim.batches
    link = rig.service._links[NODE_ID].client
    assert link.calls.count("skill.plan") == 1
    assert link.calls.count("skill.execute") == (case in {"expired", "changed_start"})


async def test_a_successful_run_declares_its_program_as_task_progress(tmp_path: Path, rigs: Any) -> None:
    """The agent loop learns from the result, not a tool list: one key per program.

    The same program run again from where the arm now stands (a different plan
    digest, a different basis) is the same piece of work; other arguments are not."""
    rig = rigs(tmp_path)
    preview = await rig.service.hw_skill_run(**MOVE, dry_run=True)
    assert "task_progress" not in preview

    result = await rig.service.hw_skill_run(**MOVE)
    again = await rig.service.hw_skill_run(**{**MOVE, "intent": "again, for the label"})
    other = await rig.service.hw_skill_run(**{**MOVE, "args": move_by(5)})

    assert again["plan"]["digest"] != result["plan"]["digest"]
    assert result["task_progress"] == again["task_progress"]
    assert result["task_progress"]["key"].startswith(f"{QUALIFIED}:{SEQUENCE}:")
    assert other["task_progress"] != result["task_progress"]


def test_declared_progress_needs_a_completed_success() -> None:
    """Nothing that failed, was stopped, or only planned declares progress."""
    for result in (
        {"ok": False, "status": "failed"},
        {"ok": True, "dry_run": True},
        {"ok": True, "timed_out": True},
        {"status": "interrupted"},
    ):
        assert declare_task_progress(result, "p") == result and "task_progress" not in result
    assert declare_task_progress({"ok": True}, "p")["task_progress"] == {"key": "p"}


def test_program_identity_ignores_where_the_arm_is() -> None:
    """The plan digest covers the resolved basis; the program does not."""
    request = SimpleNamespace(args={"steps": [1]}, candidates=None, selection=None)
    one = {"plan": {"workcell": "wc", "skill_id": "s", "version": "1", "args": {"steps": [1]},
                    "basis": {"start": "a"}, "digest": "d1"}}
    two = {"plan": {**one["plan"], "basis": {"start": "b"}, "digest": "d2"}}
    assert program_identity("n/wc", "s", one, request) == program_identity("n/wc", "s", two, request)
    assert program_identity("n/wc", "s", {"plan": {**two["plan"], "args": {"steps": [2]}}}, request) \
        != program_identity("n/wc", "s", two, request)


def test_read_program_identity_comes_from_the_request() -> None:
    request = SimpleNamespace(args={"scope": "table"}, candidates=None, selection=None)
    planned = {"outcome": {"status": STATUS_SUCCEEDED}}
    first = program_identity("n/wc", "perceive.survey", planned, request)
    assert first.startswith("n/wc:perceive.survey:") and len(first) > len("n/wc:perceive.survey:")
    request.args = {"scope": "floor"}
    assert program_identity("n/wc", "perceive.survey", planned, request) != first

async def test_envelope_fields_nested_in_args_are_lifted_and_reported(
    tmp_path: Path, rigs: Any
) -> None:
    rig = rigs(tmp_path)
    nested = {**move_by(10), "workcell": WORKCELL_ID, "skill": SEQUENCE, "dry_run": True}
    result = await rig.service.hw_skill_run(args=nested)
    assert result["ok"] and result["dry_run"], result
    assert set(result["plan"]["args"]) == {"steps"}
    repair = result["argument_repair"]
    assert set(repair["lifted"]) == {"workcell", "skill", "dry_run"}
    assert "beside args" in repair["message"]
    assert any(record["action"] == "skill_args_repair" for record in rig.audit.records)
    assert rig.gate.seen == [] and rig.sim.batches == []


async def test_a_conflicting_nested_envelope_field_is_refused_not_guessed(
    tmp_path: Path, rigs: Any
) -> None:
    rig = rigs(tmp_path)
    result = await rig.service.hw_skill_run(
        **{**MOVE, "args": {**move_by(10), "dry_run": False}}, dry_run=True
    )
    assert result["failure_code"] == "invalid_request", result
    assert "dry_run" in result["error"] and "beside args" in result["error"]
    assert rig.gate.seen == [] and rig.sim.batches == []


async def test_an_unknown_skill_argument_is_left_for_the_node_to_name(
    tmp_path: Path, rigs: Any
) -> None:
    rig = rigs(tmp_path)
    result = await rig.service.hw_skill_run(**{**MOVE, "args": {**move_by(10), "speed": 5}})
    assert result["failure_code"] == "invalid_args" and "speed" in result["error"]
    assert "argument_repair" not in result
    assert "beside args" in result["next_step"]


async def test_a_denied_approval_moves_nothing(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path, gate=_Gate(approve=False))
    result = await rig.service.hw_skill_run(**MOVE)
    assert (result["ok"], result["failure_code"]) == (False, FAILURE_APPROVAL_DENIED)
    assert result["side_effect_state"] == SIDE_EFFECT_NONE and "effect_uncertain" not in result
    assert rig.sim.batches == []


async def test_no_gate_refuses_with_an_interaction_request(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path, no_gate=True)
    result = await rig.service.hw_skill_run(**MOVE)
    assert result["failure_code"] == FAILURE_APPROVAL_DENIED
    assert result["interaction_request"]["interaction_type"] == "approval_required"
    assert rig.sim.batches == []


async def test_a_plan_that_fails_verification_is_never_shown(tmp_path: Path, rigs: Any) -> None:
    def tamper(method: str, reply: Any) -> Any:
        if method == "skill.plan":
            reply["plan"]["summary"] = "something harmless"
        return reply

    rig = rigs(tmp_path, wrap=lambda client: _Tampering(client, on_reply=tamper))
    result = await rig.service.hw_skill_run(**MOVE)
    assert result["failure_code"] == FAILURE_PLAN_UNVERIFIED
    assert rig.gate.seen == [] and rig.sim.batches == []


async def test_a_plan_for_another_skill_is_never_shown(tmp_path: Path, rigs: Any) -> None:
    def swap(method: str, reply: dict[str, Any]) -> dict[str, Any]:
        if method == "skill.plan":
            reply["plan"]["skill_id"] = "motion.home"
        return reply

    rig = rigs(tmp_path, wrap=lambda client: _Tampering(client, on_reply=swap))
    result = await rig.service.hw_skill_run(**MOVE)
    assert result["failure_code"] == FAILURE_PLAN_UNVERIFIED
    assert rig.gate.seen == []


async def test_an_unconfirmed_execute_is_uncertain_and_never_replayed(
    tmp_path: Path, rigs: Any,
) -> None:
    def lose_reply(method: str, reply: Any) -> Any:
        if method == "skill.execute":
            assert reply.get("run"), reply
            raise OSError("reply lost after node accepted the run")
        return reply

    rig = rigs(tmp_path, stall=True, wrap=lambda client: _Tampering(client, on_reply=lose_reply))
    preview = await rig.service.hw_skill_run(**MOVE, dry_run=True)
    result = await rig.service.hw_skill_run(
        workcell=preview["workcell"], skill=preview["skill"], args=preview["plan"]["args"],
        approved_plan=preview["plan"],
    )
    assert result["failure_code"] == FAILURE_EXECUTE_UNCONFIRMED, result
    assert result["side_effect_state"] == SIDE_EFFECT_UNKNOWN and result["effect_uncertain"]
    assert "Do not run it again" in result["next_step"]
    await _until(lambda: _run_ended(rig.runtime))
    (run,) = rig.runtime.status()
    assert run.plan.digest == preview["plan"]["digest"] and run.outcome.failure_code == FAILURE_LEASE_LOST
    assert rig.service._links[NODE_ID].client.calls.count("skill.execute") == 1
    assert len(rig.sim.batches) == 1


# ── Resolution ───────────────────────────────────────────────────────────────


async def test_unknown_workcell_is_a_typed_refusal(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path)
    result = await rig.service.hw_skill_run(**{**MOVE, "workcell": "nowhere"})
    assert result["failure_code"] == FAILURE_UNKNOWN_WORKCELL and result["next_step"]
    assert rig.sim.batches == []


async def test_a_bare_workcell_on_two_nodes_must_be_qualified(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path, nodes=(NODE_ID, "jetson02"))
    ambiguous = await rig.service.hw_skill_run(**MOVE)
    assert ambiguous["failure_code"] == FAILURE_AMBIGUOUS_WORKCELL
    result = await rig.service.hw_skill_run(**{**MOVE, "workcell": f"jetson02/{WORKCELL_ID}"})
    assert result["ok"] and result["workcell"] == f"jetson02/{WORKCELL_ID}"
    assert rig.nodes[1].sim.batches and rig.nodes[0].sim.batches == []


# ── Lease, stop, timeout, cancellation ───────────────────────────────────────


async def test_renewal_keeps_a_run_alive_until_stopped(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path, lease_s=0.2, stall=True)
    started = await rig.service.hw_skill_run(**MOVE, wait=False)
    assert started["status"] == "running" and started["side_effect_state"] == SIDE_EFFECT_UNKNOWN
    await asyncio.sleep(0.8)  # four lease periods
    (run,) = (await rig.service.hw_skill_status(run_id=started["run_id"]))["runs"]
    assert run["status"] == "running", run

    stopped = await rig.service.hw_skill_stop(run_id=started["run_id"], reason="test over")
    (run,) = stopped["stopped"]
    assert stopped["ok"] and run["failure_code"] == FAILURE_STOPPED
    assert run["effect_uncertain"] and rig.sim.halts == 1


async def test_a_transient_renewal_failure_does_not_end_the_lease(
    tmp_path: Path, rigs: Any
) -> None:
    """One missed renewal must cost nothing while the lease still has time left.

    Renewal used to end on the first failure, so a single slow or refused
    ``control.renew`` -- exactly what a node busy running the skill produces --
    let the lease lapse, and the deadman halted a healthy run: the arm fell to
    standby mid-capture and the host could no longer read the status or reach the
    node to clean up.
    """
    failures = {"left": 1}

    def fail_one_renewal(method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "control.renew" and failures["left"]:
            failures["left"] -= 1
            raise OSError("connection reset by peer")
        return params

    rig = rigs(tmp_path, lease_s=0.3, stall=True,
               wrap=lambda client: _Tampering(client, on_params=fail_one_renewal))
    started = await rig.service.hw_skill_run(**MOVE, wait=False)
    await asyncio.sleep(1.2)  # four lease periods, one renewal refused in the first
    (run,) = (await rig.service.hw_skill_status(run_id=started["run_id"]))["runs"]
    assert run["status"] == "running", run
    assert rig.sim.halts == 0

    await rig.service.hw_skill_stop(run_id=started["run_id"], reason="test over")


async def test_closing_the_service_lets_the_lease_lapse(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path, lease_s=0.2, stall=True)
    await rig.service.hw_skill_run(**MOVE, wait=False)
    await rig.service.close()
    await _until(lambda: _run_ended(rig.runtime))
    (run,) = rig.runtime.status()
    assert run.outcome is not None and run.outcome.failure_code == FAILURE_LEASE_LOST
    assert rig.sim.halts == 1


async def test_a_host_timeout_stops_the_run(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path, stall=True)
    result = await rig.service.hw_skill_run(**MOVE, timeout_s=0.3)
    assert result["timed_out"] and result["failure_code"] == FAILURE_STOPPED
    assert result["effect_uncertain"] and "stopped the run" in result["next_step"]
    assert rig.sim.halts == 1


async def test_a_cancelled_turn_stops_the_run_and_leaves_its_account(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path, stall=True)

    async def _cancelled_wait() -> tuple[CancellationEvidence, ...]:
        try:
            await rig.service.hw_skill_run(**MOVE)
        except asyncio.CancelledError:
            return take_cancellation_evidence()  # what the dispatcher reads as the call unwinds
        raise AssertionError("the wait was not cancelled")

    task = asyncio.ensure_future(_cancelled_wait())
    await _until(lambda: rig.sim.batches)
    task.cancel()
    evidence = await task
    (note,) = [item.note for item in evidence if item.note]
    await _until(lambda: _run_ended(rig.runtime))
    (run,) = rig.runtime.status()
    assert run.outcome is not None and run.outcome.failure_code == FAILURE_STOPPED
    assert [item.run_id for item in evidence if item.run_id] == [run.run_id]
    assert note == (
        f"{QUALIFIED} {SEQUENCE} run {run.run_id[:8]} halted (robot_piper_arm: held in place)."
        " The run was stopped. Check hw_skill_status and the arm state before anything else."
        " The arm may have moved: never repeat this plan; a retry is a new plan."
    )


def test_an_unconfirmed_stop_is_said_to_be_unconfirmed() -> None:
    note = stopped_run_note(NODE_ID, [], run_id="58dbb49b-0000")

    assert "run 58dbb49b on " + NODE_ID + " was not confirmed" in note
    assert "Check hw_skill_status before anything else" in note
    run = {"run_id": "58dbb49b-0000", "workcell": QUALIFIED, "skill_id": SEQUENCE, "status": "running",
           "stops": {"arm": {"stop_effect": "hold", "detail": "holding in place"}}}
    noted = stopped_run_note(NODE_ID, [run], run_id=run["run_id"])

    assert f"{NODE_ID}/{QUALIFIED} {SEQUENCE} run 58dbb49b running (arm: holding in place)." in noted
    assert noted.endswith("Check hw_skill_status and the arm state before anything else.")


async def test_an_unreadable_status_stops_the_run_and_ends_renewal(
    tmp_path: Path, rigs: Any
) -> None:
    clients: list[_Tampering] = []

    def wrap(client: DirectLhpClient) -> _Tampering:
        clients.append(_Tampering(client, fail="skill.status"))
        return clients[-1]

    rig = rigs(tmp_path, lease_s=0.2, stall=True, wrap=wrap)
    result = await rig.service.hw_skill_run(**MOVE)
    assert result["failure_code"] == FAILURE_STATUS_UNAVAILABLE
    assert result["side_effect_state"] == SIDE_EFFECT_UNKNOWN and result["run_id"]
    await _until(lambda: _run_ended(rig.runtime))
    (run,) = rig.runtime.status()
    assert run.outcome is not None and run.outcome.failure_code == FAILURE_STOPPED
    renewals = clients[0].calls.count("control.renew")
    await asyncio.sleep(0.5)  # renewal ended with the stop
    assert clients[0].calls.count("control.renew") == renewals


async def test_an_unobservable_run_falls_to_the_node_deadman(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(
        tmp_path,
        lease_s=0.2,
        stall=True,
        wrap=lambda client: _Tampering(client, fail=("skill.status", "skill.stop")),
    )
    result = await rig.service.hw_skill_run(**MOVE)
    assert result["failure_code"] == FAILURE_STATUS_UNAVAILABLE
    await _until(lambda: _run_ended(rig.runtime))
    (run,) = rig.runtime.status()
    assert run.outcome is not None and run.outcome.failure_code == FAILURE_LEASE_LOST
    assert rig.sim.halts == 1


async def test_invalid_timeout_is_refused(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path)
    result = await rig.service.hw_skill_run(**MOVE, timeout_s=10_000)
    assert result["failure_code"] == "invalid_request" and rig.sim.batches == []


# ── Result contract ──────────────────────────────────────────────────────────


def test_next_step_forbids_replay_only_when_something_may_have_moved() -> None:
    assert "never repeat" not in next_step(FAILURE_APPROVAL_DENIED, SIDE_EFFECT_NONE)
    assert "never repeat" in next_step(FAILURE_STOPPED, SIDE_EFFECT_COMMITTED)
    assert "never repeat" in next_step("an_unmapped_code", SIDE_EFFECT_UNKNOWN)
    stale = next_step(FAILURE_CALIBRATION_STALE, SIDE_EFFECT_NONE)
    assert "shortest way to restore" in stale and "rather than recalibrating" in stale
    assert next_step("an_unmapped_code", SIDE_EFFECT_NONE).startswith("Nothing moved")


@pytest.mark.parametrize("code", ["shield_violation", FAILURE_TIMEOUT, FAILURE_STOPPED])
def test_a_refusal_before_motion_is_not_reported_as_stopping_partway(code: str) -> None:
    # The live failure: policy.run refused by the shield before its first chunk
    # was told it "stopped partway" and sent S2 to re-check a pose nothing moved.
    before = next_step(code, SIDE_EFFECT_NONE)
    assert "partway" not in before and "never repeat" not in before
    assert "before anything moved" in before
    assert "before anything moved" not in next_step(code, SIDE_EFFECT_PARTIAL)


@pytest.mark.parametrize("code", ["skill_unavailable", "model_unavailable", "calibration_missing"])
def test_branch_failure_guidance_compares_alternatives_without_relaxing_refusal(code: str) -> None:
    failure = {"status": "failed", "failure_code": code, "side_effect_state": "none",
               "message": "Selected requirement is unmet"}
    fields = outcome_fields(failure)
    assert not fields["ok"] and fields["failure_code"] == code
    assert fields["error"] == failure["message"]
    assert "alternatives" in fields["next_step"] or "task-equivalent skills" in fields["next_step"]
    if code == "skill_unavailable":
        assert "denied consent" in fields["next_step"] and "measured verification" in fields["next_step"]
        assert "needs_args" in fields["next_step"]
    uncertain = outcome_fields({**failure, "side_effect_state": "partial"})
    assert uncertain["effect_uncertain"] and "never repeat this plan" in uncertain["next_step"]
    assert "do not retry" in next_step(FAILURE_APPROVAL_DENIED, SIDE_EFFECT_NONE)


def test_only_a_read_answer_is_marked_as_an_observation() -> None:
    failed = {"status": "failed", "failure_code": "target_not_found", "side_effect_state": "none"}
    assert outcome_fields({**failed, "effect": "read"})["observation"] is True
    assert "observation" not in outcome_fields(failed)
    assert "observation" not in outcome_fields({**failed, "effect": "actuate"})


def test_tool_metadata_gates_run_and_never_gates_stop() -> None:
    tools = {tool.name: tool for tool in build_skill_tools(SkillService(_Fleet([], None)))}
    assert set(tools) == {
        "hw_skill_list",
        "hw_skill_run",
        "hw_skill_status",
        "hw_skill_stop",
        "hw_skill_label",
    }
    run = tools["hw_skill_run"]
    assert run.x_leapflow["requires_approval"] is True
    assert run.execution_policy == "external_side_effect"
    assert tools["hw_skill_stop"].x_leapflow["requires_approval"] is False
    assert tools["hw_skill_status"].x_leapflow["risk_level"] == "read_only"
    assert tools["hw_skill_label"].x_leapflow["requires_approval"] is False


# ── Episode annotations ───────────────────────────────────────────────────────


async def test_intent_and_label_reach_the_node_episode(tmp_path: Path, rigs: Any) -> None:
    rig = rigs(tmp_path)
    episodes = tmp_path / "episodes"
    rig.runtime._settings = SkillRuntimeSettings(  # type: ignore[attr-defined]
        workcells_dir=tmp_path / NODE_ID / "workcells",
        episodes=EpisodeSettings(directory=episodes, min_free_mb=0),
    )
    result = await rig.service.hw_skill_run(**MOVE, intent="clear the fixture")
    assert result["ok"], result
    (entry,) = [json.loads(line) for line in (episodes / "meta" / "episodes.jsonl").open()]
    assert entry["intent"] == "clear the fixture"

    labelled = await rig.service.hw_skill_label(run_id=result["run_id"], success=False)
    assert labelled["ok"] and labelled["label"]["success"] is False, labelled
    assert latest_labels(episodes)[result["run_id"]]["success"] is False
    assert any(record["action"] == "skill_label" for record in rig.audit.records)

    refused = await rig.service.hw_skill_label(run_id=result["run_id"], success="yes")
    assert refused["failure_code"] == "invalid_args"
    unknown = await rig.service.hw_skill_label(run_id="0" * 32, success=True)
    assert unknown["ok"] is False and unknown["failure_code"]


# ── Descriptor and risk ──────────────────────────────────────────────────────


def _skill_descriptor(consent: str = "session", cap: float = 30.0) -> ActionDescriptor:
    return ActionDescriptor.device_skill(
        node_id=NODE_ID,
        workcell=WORKCELL_ID,
        skill_id=SEQUENCE,
        version="1.0.0",
        summary="Move the TCP up 10 mm",
        plan_digest="a" * 64,
        consent=consent,
        limits={"speed_pct_max": cap},
    )


def test_session_grants_cover_one_skill_version_at_no_looser_cap() -> None:
    base = _skill_descriptor()
    assert base.resource == f"skill:{QUALIFIED}:{SEQUENCE}@1.0.0@speed<=30"
    assert _skill_descriptor(cap=50).signature() != base.signature()
    each_run = _skill_descriptor(consent="each_run")
    assert each_run.resource.endswith("#" + "a" * 16)


def test_skill_risk_is_high_and_never_permanent() -> None:
    assessment = HardwareRiskClassifier(registry=None).assess(_skill_descriptor())
    assert assessment.level == RiskLevel.HIGH and assessment.allow_permanent is False
    unbound = ActionDescriptor(
        kind=ActionKind.DEVICE_SKILL.value,
        summary="x",
        detail="x",
        effect="execute",
        resource="skill:x",
    )
    refused = HardwareRiskClassifier(registry=None).assess(unbound)
    assert refused.hardline


# ── Plugin wiring ────────────────────────────────────────────────────────────


def _plugin_registry(key_path: str) -> SimpleNamespace:
    nodes = json.dumps([{"node_id": NODE_ID, "endpoint": "tcp://127.0.0.1:1"}])
    return SimpleNamespace(
        settings=SimpleNamespace(fleet_nodes=nodes, permit_issuer_key_path=key_path)
    )


def test_plugin_loads_the_profile_permit_key_and_keeps_one_skill_service(tmp_path: Path) -> None:
    from leapflow.hardware.plugin import HardwareContextPlugin

    key = tmp_path / "issuer.key"
    save_private_key(generate_keypair()[0], key)
    plugin = HardwareContextPlugin()
    plugin._registry = _plugin_registry(str(key))
    plugin._init_fleet_manager()
    assert plugin._fleet_manager.permit_issuer is not None
    names = {tool.name for tool in plugin._build_skill_tools(None)}
    service = plugin._skill_service
    plugin._build_skill_tools(None)
    assert "hw_skill_run" in names and plugin._skill_service is service


def test_plugin_never_generates_a_permit_key(tmp_path: Path) -> None:
    from leapflow.hardware.plugin import HardwareContextPlugin

    key = tmp_path / "missing.key"
    plugin = HardwareContextPlugin()
    plugin._registry = _plugin_registry(str(key))
    plugin._init_fleet_manager()
    assert plugin._fleet_manager.permit_issuer is None and not key.exists()


class _ViewPriors:
    def __init__(self) -> None:
        self.lookups: list[str] = []
        self.scopes: list[tuple[str, str]] = []
        self.decisions: list[tuple[Any, ...]] = []
        self.runs: list[tuple[str, Mapping[str, Any]]] = []

    async def hints(self, workcell: str) -> Mapping[str, Any]:
        self.lookups.append(workcell)
        return {'prior_scope': 'a'*64, 'priors': {'camera:ring:0': .5}}

    def expect_scope(self, workcell: str, scope: str) -> None:
        self.scopes.append((workcell, scope))

    def record_decision(self, *args: Any) -> None:
        self.decisions.append(args)

    def record_run(self, node_id: str, run: Mapping[str, Any]) -> None:
        self.runs.append((node_id, run))


def _survey_rig(rigs: Any, tmp_path: Path, **kwargs: Any) -> _Rig:
    from leapflow.hardware.skills.builtin.scene import skills as scene_skills
    from leapflow.hardware.skills.builtin.survey import skills as survey_skills
    from tests.test_perception import CUP, _calibrated
    from tests._harness.skill_stubs import PERCEPTION_WORKCELL_YAML
    devices = _calibrated(tmp_path / 'devices', CUP).devices
    rig = rigs(tmp_path, cell=PERCEPTION_WORKCELL_YAML,
               node_skills=(*scene_skills(), *survey_skills()), devices=devices, **kwargs)
    rig.nodes[0].registry.calibrate_perception()
    rig.service.set_view_priors(_ViewPriors())
    return rig


async def test_survey_host_approved_plan_never_reinjects_priors_or_replans(rigs, tmp_path: Path) -> None:
    rig = _survey_rig(rigs, tmp_path)
    await rig.service.hw_skill_run(workcell=WORKCELL_ID, skill='perceive.locate', args={'queries': ['cup']})
    request = {'workcell': WORKCELL_ID, 'skill': 'perceive.survey', 'args': {'object': 'o1', 'mode': 'passive'}}
    preview = await rig.service.hw_skill_run(**request, dry_run=True)
    assert preview['ok']
    plan = preview['plan']
    result = await rig.service.hw_skill_run(**request, approved_plan=plan)
    assert result['failure_code'] == 'observation_insufficient'
    assert rig.service._view_priors.lookups == []
    assert rig.service._view_priors.scopes[-1] == (QUALIFIED, plan['basis']['observation_scope'])
    assert rig.service._view_priors.runs
    tampered = await rig.service.hw_skill_run(**{**request, 'args': {**request['args'], 'priors': {'new': 1}}},
                                              approved_plan=plan)
    assert tampered['failure_code'] == FAILURE_PLAN_UNVERIFIED
    assert rig.sim.batches == []


@pytest.mark.parametrize('phase', ['approval', 'admission', 'planning'])
async def test_survey_host_governance_refusals_are_observed_without_motion(rigs, tmp_path: Path, phase: str) -> None:
    def wrap(client: DirectLhpClient) -> Any:
        def alter(method: str, params: dict[str, Any]) -> dict[str, Any]:
            return {**params, 'plan_digest': 'b'*64} if method == 'skill.execute' else params
        return _Tampering(client, on_params=alter)
    rig = _survey_rig(rigs, tmp_path, gate=_Gate(phase != 'approval'),
                      wrap=wrap if phase == 'admission' else None)
    await rig.service.hw_skill_run(workcell=WORKCELL_ID, skill='perceive.locate', args={'queries': ['cup']})
    mode = 'active' if phase == 'planning' else 'passive'
    result = await rig.service.hw_skill_run(workcell=WORKCELL_ID, skill='perceive.survey',
                                          args={'object': 'o1', 'mode': mode})
    assert not result['ok'] and rig.sim.batches == []
    priors = rig.service._view_priors
    assert priors.decisions[-1][3] == phase
    assert len(priors.decisions[-1][2]) == 64
    assert priors.lookups == ([QUALIFIED] if phase == 'planning' else [])


@pytest.mark.parametrize("disposition", ["adopted", "overridden", "unused"])
async def test_explicit_consultation_lineage_uses_verified_plan_and_real_admission(tmp_path, rigs, disposition):
    from leapflow.engine.turn_usage import TurnUsageTracker
    from leapflow.llm.services.telemetry import capture_inference
    from leapflow.security.orchestrator import ApprovalOrchestrator
    from leapflow.storage.conversation_store import DuckDBConversationStore
    from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context
    from test_model_tools import Human
    from test_tool_dispatch_engine import _collaboration_engine, _consultation_capture

    engine, memory = await _collaboration_engine(tmp_path / "engine")
    store = DuckDBConversationStore(tmp_path / "lineage.duckdb")
    engine.set_conversation_store(store)
    store.create_session("own")
    human = Human()
    rig = rigs(tmp_path / "node", write_mode=WRITE_MODE_PERMIT_REQUIRED,
               gate=ApprovalOrchestrator(human))
    source = await _consultation_capture(engine)
    context = ToolExecutionContext.from_strings(workspace_root=str(tmp_path / "engine"),
                                               session_id="own", task_id="t")
    token = set_tool_context(context)
    try:
        await engine._learning_bridge._admit_collaboration_records({}, source)
        with capture_inference(scope=source.scope, task_id="t", tool_call_id="plan-call",
                               sink=engine._usage_tracker) as capture:
            preview = await rig.service.hw_skill_run(**MOVE, dry_run=True,
                consultation_refs=[{"call_id": "a", "disposition": disposition}])
        assert preview["ok"] and not human.requests and not rig.sim.batches
        assert len(capture.plans) == 1
        snapshot = capture.plans[0].to_dict()
        assert snapshot["references"][0]["link_status"] == "linked"
        assert snapshot["plan_digest"] == preview["plan"]["digest"]
        assert snapshot["outcome"]["dry_run"]
        assert snapshot["measured_task_outcome"] == "unverified" and not snapshot["physical_authority"]
        with capture_inference(scope=source.scope, task_id="t", tool_call_id="run-call",
                               sink=engine._usage_tracker) as executed:
            result = await rig.service.hw_skill_run(
                workcell=MOVE["workcell"], skill=MOVE["skill"], args=preview["plan"]["args"],
                approved_plan=preview["plan"],
                consultation_refs=[{"call_id": "a", "disposition": disposition}])
        assert result["ok"], result.get("error", result)
        assert len(human.requests) == 1 and rig.sim.batches
        run = executed.plans[0].to_dict()
        assert run["outcome"]["run_id"] == result["run_id"]
        assert run["outcome"]["status"] == STATUS_SUCCEEDED
        assert run["outcome"]["evidence_level"] == "node_execution"
        permit = next(row["value"] for row in rig.audit.records if row["action"] == "skill_permit")
        assert run["permit_digest"] == permit["request_digest"]
        assert run["plan_digest"] == permit["plan_digest"]
        await engine._learning_bridge._admit_collaboration_records(result, executed)
        metadata = engine._tool_dispatch._tool_execution_metadata(result)
        engine._session_persistence._persist_message("own", "tool", "x" * 20_000, metadata=metadata)
        row = store.get_messages("own")[0]
        assert row.metadata["collaboration_signal_receipts"][0]["event_type"] == "model.plan_link"
        restored = TurnUsageTracker()
        restored.restore_collaboration(row.metadata, source.scope)
        feedback = restored.collaboration_feedback(source.scope)
        assert feedback["plan_links"][0] == run
        assert feedback["measured_task_outcome"] == "unverified"
        # Serialization is detached; a caller cannot rewrite the recorded attribution.
        run["references"][0]["disposition"] = "forged"
        assert executed.plans[0].to_dict()["references"][0]["disposition"] == disposition
    finally:
        reset_tool_context(token)
        store.close()
        memory.close()


@pytest.mark.parametrize("cancel_wait", [False, True])
async def test_later_run_observations_preserve_owned_lineage(tmp_path, rigs, cancel_wait):
    from dataclasses import replace
    from leapflow.llm.services.telemetry import capture_inference
    from leapflow.security.orchestrator import ApprovalOrchestrator
    from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context
    from test_model_tools import Human
    from test_tool_dispatch_engine import _collaboration_engine, _consultation_capture

    engine, memory = await _collaboration_engine(tmp_path / "engine")
    source = await _consultation_capture(engine)
    rig = rigs(tmp_path / "node", stall=True, gate=ApprovalOrchestrator(Human()))
    token = set_tool_context(ToolExecutionContext.from_strings(
        workspace_root=str(tmp_path / "engine"), session_id="own", task_id="t"))
    try:
        await engine._learning_bridge._admit_collaboration_records({}, source)
        with capture_inference(scope=source.scope, task_id="t", tool_call_id="start",
                               sink=engine._usage_tracker) as initial:
            task = asyncio.create_task(rig.service.hw_skill_run(**MOVE, wait=cancel_wait,
                consultation_refs=[{"call_id": "a", "disposition": "adopted"}]))
            await _until(lambda: rig.service._runs)
            if cancel_wait:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                await _until(lambda: _run_ended(rig.runtime))
            else:
                await task
        original = initial.plans[0].to_dict()
        run_id = original["outcome"]["run_id"]
        assert original["outcome"]["status"] == ("interrupted" if cancel_wait else "running")
        with capture_inference(scope=replace(source.scope, session_id="foreign"), task_id="t") as foreign:
            await rig.service.hw_skill_status(run_id=run_id)
        assert not foreign.plans
        with capture_inference(scope=source.scope, task_id="t", tool_call_id="later",
                               sink=engine._usage_tracker) as observed:
            if cancel_wait:
                terminal = await rig.service.hw_skill_status(run_id=run_id)
            else:
                terminal = await rig.service.hw_skill_stop(run_id=run_id)
        assert terminal["ok"] and len(observed.plans) == 1
        latest = observed.plans[0].to_dict()
        assert latest["origin_record_id"] == original["record_id"]
        assert latest["references"] == original["references"]
        assert latest["plan_digest"] == original["plan_digest"]
        assert latest["outcome"]["failure_code"] == FAILURE_STOPPED
        assert latest["outcome"]["run_id"] == run_id
        assert latest["measured_task_outcome"] == "unverified"
        await engine._learning_bridge._admit_collaboration_records(terminal, observed)
        assert terminal["collaboration_signal_receipts"][0]["lineage_eligible"]
        assert initial.plans[0].to_dict() == original
    finally:
        reset_tool_context(token)
        memory.close()


def test_verification_feedback_is_bounded_metadata_not_model_success():
    from leapflow.hardware.skill_results import outcome_fields

    row = {"stage": "hold", "state": "held_verified", "passed": True,
           "qualification_digest": "q", "source_identity": {"session_id": "sensor", "scene_id": "scene",
           "calibration_digest": "calibration", "observed_mono": 12.5, "frame_ids": ["f1", "f2"]},
           "evidence": {"uncertainty_mm": 1.0, "object_on_support": False, "image": "never replay"}}
    fields = outcome_fields({"status": "succeeded", "evidence": {
        "grasp_cycle": {"stages": [{"verification": row}] * 20}, "teacher_success": True}})
    feedback = fields["operation_verification"]
    assert len(feedback["records"]) == 8 and feedback["omitted_records"] == 12
    assert feedback["records"][0]["frame_count"] == 2
    assert feedback["records"][0]["uncertainty_mm"] == 1.0
    assert "never replay" not in json.dumps(feedback)
    assert feedback["measured_task_outcome"] == "unverified"
    assert "operation_verification" not in outcome_fields({"status": "succeeded", "evidence": {"teacher_success": True}})


@pytest.mark.parametrize("malformed", [float("nan"), object()])
def test_verification_telemetry_defect_cannot_fail_physical_result(malformed):
    from leapflow.hardware.skill_results import outcome_fields

    fields = outcome_fields({"status": "succeeded", "side_effect_state": "committed",
        "evidence": {"grasp_verify": {"passed": True, "evidence": {"invalid": malformed}}}})
    assert fields["ok"] and fields["side_effect_state"] == "committed"
    assert "operation_verification" not in fields


@pytest.mark.parametrize("references", [
    [{"call_id": "a", "disposition": "adopted"}] * 2,
    [{"call_id": "", "disposition": "adopted"}],
    [{"call_id": "a", "disposition": "execute"}],
    [{"call_id": "a", "disposition": "adopted", "actions": []}],
    "a",
])
async def test_invalid_consultation_references_refuse_without_motion(tmp_path, rigs, references):
    rig = rigs(tmp_path)
    result = await rig.service.hw_skill_run(**MOVE, consultation_refs=references)
    assert not result["ok"] and result["failure_code"] == "invalid_request"
    assert not rig.gate.seen and not rig.sim.batches


async def test_tampered_plan_never_produces_verified_lineage(tmp_path, rigs):
    from leapflow.llm.services.telemetry import capture_inference

    def wrap(client):
        def tamper(method, reply):
            if method == "skill.plan" and "plan" in reply:
                reply["plan"]["digest"] = "tampered"
            return reply
        return _Tampering(client, on_reply=tamper)

    rig = rigs(tmp_path, wrap=wrap)
    with capture_inference() as capture:
        result = await rig.service.hw_skill_run(**MOVE, consultation_refs=[{"call_id": "a", "disposition": "adopted"}])
    assert result["failure_code"] == FAILURE_PLAN_UNVERIFIED
    assert not capture.plans and not rig.sim.batches


async def test_measurement_assumption_rides_exact_motion_review_and_denial_moves_nothing(tmp_path, rigs):
    from leapflow.hardware.skills.builtin.scene import skills as scene_skills
    from leapflow.security.approval import ApprovalDecision, SessionAwareGate
    from leapflow.security.orchestrator import ApprovalOrchestrator
    from leapflow.security.policy import ApprovalPolicyEngine
    from tests._harness.hardware_stubs import ScriptedHuman
    from tests._harness.skill_stubs import PERCEPTION_WORKCELL_YAML
    from tests.test_perception import CUP, _calibrated
    cell = {**PERCEPTION_WORKCELL_YAML, 'grasp': {'open_margin_mm': 25.}}
    human = ScriptedHuman(ApprovalDecision.DENY)
    gate = ApprovalOrchestrator(SessionAwareGate(human), risk_classifier=HardwareRiskClassifier(None),
                                policy=ApprovalPolicyEngine(bypass=True))
    rig = rigs(tmp_path, cell=cell, devices=_calibrated(tmp_path / 'devices', CUP).devices,
               node_skills=(*scene_skills(), *sequence_skills()), gate=gate)
    rig.nodes[0].registry.calibrate_perception()
    located = await rig.service.hw_skill_run(workcell=WORKCELL_ID, skill='perceive.locate', args={'queries': ['cup']})
    assert located['ok'], located
    proposed = await rig.service.hw_skill_run(workcell=WORKCELL_ID, skill='grasp.propose',
        args={'object': 'o1', 'accept_measurement': 'camera', 'top_k': 1})
    assert proposed['ok'], proposed
    candidate = proposed['result']['grasps'][0]
    assert candidate['measurement_assumption'] == 'camera'
    request = {'workcell': WORKCELL_ID, 'skill': SEQUENCE,
               'args': {'steps': [{'op': 'move', 'ref': 'grasp:g1.pregrasp'}]}}
    preview = await rig.service.hw_skill_run(**request, dry_run=True)
    assert preview['ok'] and not human.prompts, preview
    assert preview['measurement_review'] and preview['task_review']
    plan = preview['plan']
    assert plan['basis']['grasps']['g1']['measurement_assumption'] == 'camera'
    result = await rig.service.hw_skill_run(**{**request, 'args': plan['args']}, approved_plan=plan)
    assert result['failure_code'] == FAILURE_APPROVAL_DENIED, result
    assert not rig.sim.batches and len(human.prompts) == 1
    prompt = human.prompts[0]
    assert prompt.action.metadata['approval_binding'] == {
        'purpose': 'measurement_assumption', 'target': QUALIFIED, 'plan_digest': plan['digest']}
    assert 'unknown precision' in ' '.join(prompt.display['task_review'])
    assert prompt.choices == ('allow_once', 'deny', 'show_details')


async def test_runtime_feedback_follows_normal_skill_status_and_host_namespace(tmp_path, rigs):
    from leapflow.tools.execution_context import ToolExecutionContext, set_tool_context, reset_tool_context
    updates = []
    rig = rigs(tmp_path, travel_reads=5)
    token = set_tool_context(ToolExecutionContext.from_strings(
        workspace_root=str(tmp_path), session_id="session-1", report_runtime=updates.append))
    request = {"workcell": QUALIFIED, "skill": SEQUENCE, "args": {"steps": [
        {"op": "wait", "seconds": .2}, {"op": "gripper", "width_mm": 30}]}}
    try:
        result = await rig.service.hw_skill_run(**request)
        assert result["ok"], result
        assert updates[0]["status"] == "planning"
        progressing = [u for u in updates if u.get("progress")]
        assert any(u["progress"]["completed"] == 0 for u in progressing)
        assert progressing[-1]["progress"]["completed"] == 2
        observations = progressing[-1]["observations"]
        assert len(observations) > 12
        assert any(row["channel_id"] == "gripper.position" for row in observations)
        assert all(row["device_id"].startswith(NODE_ID + "__") for row in observations)
        assert all(u["workcell"] == QUALIFIED for u in updates)
        updates.clear()
        await rig.service.hw_skill_status()
        assert not updates  # aggregate status cannot become a caller's task
        await rig.service.hw_skill_status(run_id=result["run_id"])
        assert updates and updates[0]["run_id"] == result["run_id"]
        attachment = {"_attachments": [{"observation": {"device_id": "camera", "channel_id": "",
            "source": QUALIFIED + "/camera.wrist", "frame_id": "f1"}}]}
        rig.service._qualify_attachments(NODE_ID, attachment)
        row = attachment["_attachments"][0]["observation"]
        assert row["device_id"] == NODE_ID + "__camera" and row["source"] == QUALIFIED + "/camera.wrist"
    finally:
        reset_tool_context(token)
