# Copyright (c) Alibaba, Inc. and its affiliates.
"""Optional execution-recipe plugin: one ordinary tool for a repeated task family.

The plugin owns task-specific phase construction, choice binding and terminal
checks (``relocation_recipe``). It owns no model transport and no hardware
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
invocation. Any run failure, uncertain effect, duplicate or refusal stops
downstream runs and returns a checkpointed halt naming the logical phase that
failed; nothing is retried, replayed or resumed automatically.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping

from leapflow.domain.tool_invoker import CHILD_TOOLS_KEY, TIMEOUT_KEY, ToolInvoker
from leapflow.hardware import relocation_recipe as recipe
from leapflow.hardware.skill_results import as_mapping
from leapflow.hardware.skill_tool_defs import _WRITE_METADATA
from leapflow.plugins.protocol import ToolMetadata

DECISION_TOOL = "model_query_batch"
RUN_TOOL = "hw_skill_run"
LIMITS_TOOL = "hw_skill_list"
CHILD_TOOLS = (RUN_TOOL, DECISION_TOOL, LIMITS_TOOL)
# Which bound decisions each phase's arguments depend on (consultation attribution).
_PHASE_DECISIONS = (("display",), ("display", "place", "return_height"), ("return_height",))
_UNAVAILABLE_TYPES = frozenset({"capability_unavailable", "unknown_tool", "child_invocation_refused"})
_NO_REPLAY = ("Completed phases are not replayed. Inspect the workcell before any new attempt, "
              "which needs a new user-confirmed turn.")

Progress = Callable[[Mapping[str, Any]], None]


def _invoker() -> ToolInvoker | None:
    from leapflow.tools.execution_context import current_tool_context

    candidate = getattr(current_tool_context(), "tool_invoker", None)
    return candidate if isinstance(candidate, ToolInvoker) else None


class _Halt(Exception):
    def __init__(self, code: str, message: str, *, side_effect_state: str = "none",
                 failure_class: str = "", recoverable: bool = False, child: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.side_effect_state = side_effect_state
        self.failure_class = failure_class
        self.recoverable = recoverable
        self.child = dict(child or {})


class RelocationRunner:
    """One bounded invocation of the relocation recipe over a :class:`ToolInvoker`."""

    def __init__(self, invoker: ToolInvoker, *, live: Callable[[], bool] = lambda: True,
                 progress: Progress | None = None) -> None:
        self._invoker = invoker
        self._live = live
        self._progress = progress
        self._events: list[dict[str, Any]] = []
        self._runs: list[dict[str, Any]] = []
        self._approvals_requested = 0  # counted when a run answers, so a run that then halts still counts
        self._decision: dict[str, Any] = {}
        self._phase = 0  # the 1-based logical phase in flight, or the one a check located
        self._moved = False  # a run executed (previews never move)

    async def run(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        try:
            request = recipe.parse_request(arguments)
            eligible = recipe.eligible_candidates(request)
            limits = await self._limits(request)
            request, capped = recipe.bind_speed(request, limits)
            groups = recipe.pack_runs(limits.max_steps)
            choices, consultations = await self._decide(request, eligible)
            programs = recipe.build_runs(recipe.build_phases(request, choices), groups)
            for number, (group, program) in enumerate(zip(groups, programs), start=1):
                await self._run_group(request, number, group, program, consultations)
        except recipe.RecipeError as exc:
            failure_class = "advice_rejected" if exc.code == "advice_rejected" else "invalid_request"
            return self._halted(_Halt(exc.code, str(exc), failure_class=failure_class), started)
        except _Halt as halt:
            return self._halted(halt, started)
        self._emit("completed")
        result: dict[str, Any] = {
            "ok": True, "recipe": recipe.RECIPE_ID, "status": "previewed" if request.dry_run else "succeeded",
            "decision": self._decision, "runs": self._runs, "speed_pct": request.speed_pct,
            "limits": {"max_steps": limits.max_steps, "published": limits.published},
            "evidence_refs": [run["run_id"] for run in self._runs if run.get("run_id")],
            "approvals_requested": self._approvals_requested,
            "side_effect_state": "none" if request.dry_run else "committed",
            "elapsed_s": round(time.monotonic() - started, 3), "progress": self._events,
        }
        if capped:
            result["speed_capped"] = True
        if request.dry_run:
            result["dry_run"] = True
            result["next_step"] = "Nothing moved. Call again without dry_run to run it (one approval covers the session)."
        return result

    async def _limits(self, request: recipe.RelocationRequest) -> recipe.WorkcellLimits:
        """The workcell's published limits; an unreadable listing falls back to safe defaults."""
        node, _, _ = request.workcell.rpartition("/")
        listing = await self._child(LIMITS_TOOL, {"skill": request.skill, **({"node": node} if node else {})},
                                    call_id="limits-1", required=False)
        return recipe.workcell_limits(listing, request.workcell)

    async def _decide(
        self, request: recipe.RelocationRequest, eligible: Mapping[str, tuple[str, ...]]
    ) -> tuple[dict[str, str], dict[str, str]]:
        consultations: dict[str, str] = {}
        if request.mode == "supplied":
            choices = recipe.supplied_choices(request, eligible)
            self._decision = {"mode": "supplied", "choices": choices}
        elif request.mode == "native":
            choices, cost = recipe.native_choices(request, eligible)
            self._decision = {"mode": "native", "choices": choices, "objective": "travel_mm+dwell",
                              "cost": cost}
        else:
            batch = await self._child(DECISION_TOOL, {
                "service_id": request.service_id,
                "requests": recipe.service_requests(request, eligible),
            }, call_id="decide-1")
            if batch.get("ok") is not True:
                raise _Halt(str(batch.get("failure_code") or "advice_unavailable"),
                            str(batch.get("error") or "decision service refused the request"),
                            failure_class=str(batch.get("failure_class") or ""), child=_brief(batch))
            choices, consultations = recipe.service_choices(eligible, batch)
            self._decision = {"mode": "service", "service_id": request.service_id, "choices": choices,
                              "consultations": consultations, "advisory": True}
        self._emit("decided", choices=choices)
        return choices, consultations

    async def _run_group(self, request: recipe.RelocationRequest, number: int, group: tuple[int, ...],
                         program: Mapping[str, Any], consultations: Mapping[str, str]) -> None:
        phases = [index + 1 for index in group]
        adopted = dict.fromkeys(name for index in group for name in _PHASE_DECISIONS[index])
        refs = [{"call_id": consultations[name], "disposition": "adopted"}
                for name in adopted if name in consultations]
        arguments: dict[str, Any] = {
            "workcell": request.workcell, "skill": request.skill,
            "intent": recipe.run_intent(request, group), "wait": True,
            "timeout_s": request.phase_timeout_s, "args": dict(program),
        }
        if refs:
            arguments["consultation_refs"] = refs
        if request.dry_run:
            arguments["dry_run"] = True
        self._phase = phases[0]
        self._emit("run_started", run=number, phases=phases)
        result = await self._child(RUN_TOOL, arguments, call_id=f"run-{number}")
        # The human was asked before the run could fail; a halted run is still a run they approved.
        self._approvals_requested += bool(as_mapping(result.get("approval")).get("prompted"))
        if request.dry_run:
            plan = result.get("plan") if isinstance(result.get("plan"), Mapping) else {}
            if result.get("ok") is not True or result.get("dry_run") is not True:
                raise _Halt(str(result.get("failure_code") or "preview_refused"),
                            str(result.get("error") or "the node refused to plan this run"),
                            side_effect_state=str(result.get("side_effect_state") or "none"),
                            failure_class=str(result.get("failure_class") or ""), child=_brief(result))
            self._runs.append({"run": number, "phases": phases, "steps": len(program["steps"]),
                               "plan_digest": plan.get("digest"), "consent": plan.get("consent"),
                               "summary": plan.get("summary")})
            self._emit("run_previewed", run=number)
            return
        if result.get("duplicate_suppressed") or result.get("already_executed"):
            raise _Halt("duplicate_run",
                        "An identical run is already recorded in this session and was not run again; "
                        "it is not a new execution. Bind fresh evidence or choices in a new turn.",
                        side_effect_state="unknown", child=_brief(result))
        located = recipe.check_run(request, group, result)
        if located is not None:
            self._phase = located[0] + 1
            raise _Halt(str(result.get("failure_code") or "phase_unverified"), located[1],
                        side_effect_state=str(result.get("side_effect_state") or "unknown"),
                        failure_class=str(result.get("failure_class") or ""), child=_brief(result))
        self._runs.append({"run": number, "phases": phases, **_brief(result)})
        self._moved = True
        self._emit("run_verified", run=number, run_id=result.get("run_id"))

    async def _child(self, name: str, arguments: Mapping[str, Any], *, call_id: str,
                     required: bool = True) -> Mapping[str, Any]:
        if not self._live():
            raise _Halt("recipe_revoked", "The recipe plugin was disabled or removed; no further child call.")
        result = await self._invoker.invoke(name, arguments, call_id=call_id)
        result = result if isinstance(result, Mapping) else {}
        if required and result.get("ok") is not True and result.get("error_type") in _UNAVAILABLE_TYPES:
            raise _Halt(str(result.get("failure_code") or "capability_unavailable"),
                        str(result.get("error") or f"{name} is unavailable"),
                        failure_class="invalid_request", recoverable=not self._moved,
                        child=_brief(result))
        return result

    def _halted(self, halt: _Halt, started: float) -> dict[str, Any]:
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
            "next_step": _NO_REPLAY if state != "none" else "Nothing moved. Adjust the request and try again.",
        }
        if halt.failure_class:
            result["failure_class"] = halt.failure_class
        if halt.child:
            result["child"] = halt.child
        if state != "none":
            result["effect_uncertain"] = state != "committed"
        return result

    def _emit(self, stage: str, **fields: Any) -> None:
        event = {"type": "recipe.progress", "recipe": recipe.RECIPE_ID, "stage": stage, **fields}
        self._events.append(event)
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


def _brief(result: Mapping[str, Any]) -> dict[str, Any]:
    """A compact child reference; full payloads stay in the ledger and session evidence."""
    keys = ("run_id", "status", "elapsed_s", "side_effect_state", "failure_code", "execution_id",
            "execution_status", "plan_digest", "error_type", "approval")
    return {key: result[key] for key in keys if result.get(key) not in (None, "")}


_DESCRIPTION = (
    "Run the reviewed relocation recipe (grasp, display, place, regrasp, return, release, air-close) "
    "as one tool call. Decision mode: service (advice from a configured decision service via "
    "model_query_batch), native (minimum travel among feasible candidates) or supplied (your choices). "
    "Its three phases are packed into the fewest governed hw_skill_run runs the workcell's step limit "
    "allows (plan, approval, permit each; a session approval covers later runs). dry_run previews every "
    "run without moving. It halts on the first unverified, uncertain or duplicate run, naming the phase, "
    "and never retries. Speed is capped by the workcell. Attitude must be evidenced."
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
        return await RelocationRunner(invoker, live=lambda: self._generation == generation).run(arguments)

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
