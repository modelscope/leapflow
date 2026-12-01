# Copyright (c) Alibaba, Inc. and its affiliates.
"""Reviewed relocation recipe: request validation, choice binding, phases and checks.

One task family: grasp an object at a known origin, show it at a display height,
place it at a chosen spot, regrasp it, carry it back at a chosen height, release
it and close the gripper in the air at hover. Three logical phases of 6, 7 and 5
steps, packed into as few governed ``motion.sequence`` runs as the workcell's
step limit allows (one approval each; a session consent covers the rest).

This module is pure: it builds arguments and checks results but executes nothing.
Three explicit decision modes bind the same eligible candidate domain:

- ``service``: advisory ``decision`` requests for an existing model service;
- ``native``: minimum Cartesian travel (plus an optional declared dwell cost);
- ``supplied``: validated caller choices (primary-only and fixed comparisons).

None of them grants authority: every run still gets a fresh node plan,
approval, permit and freshness check. Advice can only name an eligible ID; it
cannot add tools, coordinates outside the candidates, speed or control flow.
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, replace
from typing import Any, Mapping

from leapflow.hardware.skills.episodes import MAX_INTENT_CHARS
from leapflow.hardware.skills.tuning import DEFAULT_LIMITS
from leapflow.llm.services.codec import validate_schema

RECIPE_ID = "relocation.v1"
TOOL_NAME = "hw_recipe_relocate"
DEFAULT_SKILL = "motion.sequence"
DECISIONS = ("display", "place", "return_height")
PHASE_STEPS = (6, 7, 5)
PHASE_LABELS = ("grasp and display", "place and regrasp", "return, release and air-close")
# Used when the workcell does not publish its limits: the reviewed speed and the
# node's default step limit. A published workcell limit always wins.
DEFAULT_SPEED_PCT = 25
DEFAULT_MAX_STEPS = int(DEFAULT_LIMITS["max_steps"])
SPEED_PCT_CEILING = 100
TRANSITS = ("linear", "joint")
DEFAULT_PHASE_TIMEOUT_S = 120.0
MAX_PHASE_TIMEOUT_S = 600.0
# Budget declared to the engine for one whole invocation: every run may spend its
# full phase timeout, and the decision call and the plan round-trips need room.
# The engine must never cut the recipe before its own governed bound does, or the
# checkpointed halt naming the phase would be replaced by an opaque timeout.
DECISION_MARGIN_S = 60.0
TOOL_TIMEOUT_S = len(PHASE_STEPS) * MAX_PHASE_TIMEOUT_S + DECISION_MARGIN_S
_MOVES = frozenset({"move", "move_linear"})

_GOALS = {
    "display": "Choose a display height and dwell: clear display, safe reachable motion, low cycle cost.",
    "place": "Choose a reachable placement that preserves clearance to nearby objects.",
    "return_height": "Choose a safe reachable return transport height with low travel cost.",
}


def _number(minimum: float = -10000.0, maximum: float = 10000.0) -> dict[str, Any]:
    return {"type": "number", "minimum": minimum, "maximum": maximum}


def _range() -> dict[str, Any]:
    return {"type": "array", "minItems": 2, "maxItems": 2, "items": _number()}


def _candidates(properties: dict[str, Any]) -> dict[str, Any]:
    item = {"type": "object", "properties": {"id": _ID, **properties},
            "required": ["id", *properties], "additionalProperties": False}
    return {"type": "array", "minItems": 1, "maxItems": 8, "items": item}


def _object(properties: dict[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required),
            "additionalProperties": False}


_ID = {"type": "string", "minLength": 1, "maxLength": 32}
_TEXT = {"type": "string", "minLength": 1, "maxLength": 512}
_ANGLE = _number(-180.0, 180.0)

PARAMETERS_SCHEMA: dict[str, Any] = _object({
    "workcell": {"type": "string", "minLength": 1, "maxLength": 128, "description": "<node>/<workcell>"},
    "skill": {"type": "string", "minLength": 1, "maxLength": 64,
              "description": f"Sequence skill id (default {DEFAULT_SKILL})"},
    "intent": {"type": "string", "maxLength": MAX_INTENT_CHARS, "description": "The task in one sentence"},
    "decision_mode": {"type": "string", "enum": ["service", "native", "supplied"],
                      "description": "service: model advice; native: minimum travel; supplied: your choices"},
    "service_id": {"type": "string", "minLength": 1, "maxLength": 128,
                   "description": "Configured decision service (service mode only)"},
    "choices": _object({name: _ID for name in DECISIONS}, DECISIONS),
    "attitude": _object({"rx": _ANGLE, "ry": _ANGLE, "rz": _ANGLE, "evidence_ref": _TEXT},
                        ("rx", "ry", "rz", "evidence_ref")),
    "geometry": _object({
        "origin_x_mm": _number(), "origin_y_mm": _number(), "grasp_z_mm": _number(),
        "hover_z_mm": _number(), "open_mm": _number(1.0, 200.0), "regrasp_lift_mm": _number(1.0, 200.0),
    }, ("origin_x_mm", "origin_y_mm", "grasp_z_mm", "hover_z_mm", "open_mm")),
    "candidates": _object({
        "display": _candidates({"z_mm": _number(), "dwell_s": _number(0.0, 30.0)}),
        "place": _candidates({"x_mm": _number(), "y_mm": _number()}),
        "return_height": _candidates({"z_mm": _number()}),
    }, DECISIONS),
    "workspace": _object({"x_mm": _range(), "y_mm": _range(), "z_mm": _range()},
                         ("x_mm", "y_mm", "z_mm")),
    "presence": _object({
        "held_min_mm": _number(0.0, 200.0), "held_max_mm": _number(0.0, 200.0),
        "released_min_mm": _number(0.0, 200.0), "closed_max_mm": _number(0.0, 200.0),
        "tcp_tolerance_mm": _number(0.1, 50.0),
    }, ("held_min_mm", "held_max_mm")),
    "objective": _object({"dwell_mm_per_s": _number(0.0, 10000.0)}),
    "goals": _object({name: _TEXT for name in DECISIONS}),
    "observations": {"type": "array", "maxItems": 8, "items": _TEXT},
    "artifacts": {"type": "object", "additionalProperties": {"type": "string"}},
    "speed_pct": {"type": "integer", "minimum": 1, "maximum": SPEED_PCT_CEILING,
                  "description": "Capped by the workcell's speed_pct_max (default: its default_speed_pct)"},
    "transit": {"type": "string", "enum": list(TRANSITS),
                "description": "linear: straight-line transits; joint: free point-to-point transits"},
    "dry_run": {"type": "boolean", "description": "Preview every run's node plan without moving"},
    "phase_timeout_s": _number(1.0, MAX_PHASE_TIMEOUT_S),
}, ("workcell", "decision_mode", "attitude", "geometry", "candidates", "workspace", "presence"))


class RecipeError(ValueError):
    """A typed refusal raised before any child effect."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class RelocationRequest:
    workcell: str
    skill: str
    intent: str
    mode: str
    service_id: str
    choices: Mapping[str, str]
    attitude: Mapping[str, float]
    evidence_ref: str
    geometry: Mapping[str, float]
    candidates: Mapping[str, Mapping[str, Mapping[str, float]]]
    workspace: Mapping[str, tuple[float, float]]
    presence: Mapping[str, float]
    dwell_mm_per_s: float
    goals: Mapping[str, str]
    observations: tuple[str, ...]
    artifacts: Mapping[str, str]
    speed_pct: int  # 0 until bound to the workcell's limits
    transit: str
    dry_run: bool
    phase_timeout_s: float


@dataclass(frozen=True)
class WorkcellLimits:
    max_steps: int
    speed_pct_max: int
    default_speed_pct: int
    published: bool


def parse_request(arguments: Mapping[str, Any]) -> RelocationRequest:
    """Validate the complete request; any problem refuses before any child call."""
    try:
        validate_schema(dict(arguments), PARAMETERS_SCHEMA, "arguments")
    except ValueError as exc:
        raise RecipeError("invalid_request", str(exc)) from exc
    mode = arguments["decision_mode"]
    if mode == "service" and not arguments.get("service_id"):
        raise RecipeError("invalid_request", "service mode requires service_id")
    if mode == "supplied" and not arguments.get("choices"):
        raise RecipeError("invalid_request", "supplied mode requires choices for every decision")
    if mode != "supplied" and arguments.get("choices"):
        raise RecipeError("invalid_request", "choices are accepted only in supplied mode")
    if any(not isinstance(value, str) for value in dict(arguments.get("artifacts") or {}).values()):
        raise RecipeError("invalid_request", "artifact references must be strings")
    candidates: dict[str, dict[str, dict[str, float]]] = {}
    for name in DECISIONS:
        entries = arguments["candidates"][name]
        ids = [entry["id"] for entry in entries]
        if len(ids) != len(set(ids)):
            raise RecipeError("invalid_request", f"duplicate {name} candidate id")
        candidates[name] = {entry["id"]: {k: float(v) for k, v in entry.items() if k != "id"}
                            for entry in entries}
    geometry = {key: float(value) for key, value in arguments["geometry"].items()}
    geometry.setdefault("regrasp_lift_mm", 45.0)
    presence = {key: float(value) for key, value in arguments["presence"].items()}
    presence.setdefault("released_min_mm", geometry["open_mm"] - 3.0)
    presence.setdefault("closed_max_mm", 5.0)
    presence.setdefault("tcp_tolerance_mm", 3.0)
    if presence["held_min_mm"] > presence["held_max_mm"]:
        raise RecipeError("invalid_request", "presence.held_min_mm exceeds held_max_mm")
    workspace = {axis: (float(low), float(high))
                 for axis, (low, high) in ((a, arguments["workspace"][a]) for a in ("x_mm", "y_mm", "z_mm"))}
    if any(low >= high for low, high in workspace.values()):
        raise RecipeError("invalid_request", "workspace ranges must be increasing")
    attitude = arguments["attitude"]
    request = RelocationRequest(
        workcell=arguments["workcell"], skill=arguments.get("skill") or DEFAULT_SKILL,
        intent=str(arguments.get("intent") or "Relocate the object and return it"),
        mode=mode, service_id=str(arguments.get("service_id") or ""),
        choices=dict(arguments.get("choices") or {}),
        attitude={axis: float(attitude[axis]) for axis in ("rx", "ry", "rz")},
        evidence_ref=attitude["evidence_ref"], geometry=geometry, candidates=candidates,
        workspace=workspace, presence=presence,
        dwell_mm_per_s=float(dict(arguments.get("objective") or {}).get("dwell_mm_per_s", 0.0)),
        goals={**_GOALS, **dict(arguments.get("goals") or {})},
        observations=tuple(arguments.get("observations") or ()),
        artifacts=dict(arguments.get("artifacts") or {}),
        speed_pct=int(arguments.get("speed_pct") or 0),
        transit=str(arguments.get("transit") or TRANSITS[0]),
        dry_run=bool(arguments.get("dry_run")),
        phase_timeout_s=float(arguments.get("phase_timeout_s") or DEFAULT_PHASE_TIMEOUT_S),
    )
    _check_fixed_geometry(request)
    return request


def _inside(request: RelocationRequest, axis: str, value: float) -> bool:
    low, high = request.workspace[axis]
    return low <= value <= high


def _check_fixed_geometry(request: RelocationRequest) -> None:
    g = request.geometry
    fixed = (("x_mm", g["origin_x_mm"]), ("y_mm", g["origin_y_mm"]), ("z_mm", g["grasp_z_mm"]),
             ("z_mm", g["hover_z_mm"]), ("z_mm", g["grasp_z_mm"] + g["regrasp_lift_mm"]))
    if not all(_inside(request, axis, value) for axis, value in fixed):
        raise RecipeError("infeasible_geometry", "origin, grasp, hover or regrasp pose is outside the workspace")
    if g["hover_z_mm"] <= g["grasp_z_mm"]:
        raise RecipeError("infeasible_geometry", "hover height must be above the grasp height")


def eligible_candidates(request: RelocationRequest) -> dict[str, tuple[str, ...]]:
    """Candidate IDs that are feasible in the declared workspace, per decision."""
    floor = request.geometry["grasp_z_mm"]

    def feasible(name: str, params: Mapping[str, float]) -> bool:
        if name == "place":
            return _inside(request, "x_mm", params["x_mm"]) and _inside(request, "y_mm", params["y_mm"])
        return _inside(request, "z_mm", params["z_mm"]) and params["z_mm"] > floor

    eligible = {name: tuple(cid for cid, params in request.candidates[name].items() if feasible(name, params))
                for name in DECISIONS}
    empty = [name for name, ids in eligible.items() if not ids]
    if empty:
        raise RecipeError("no_feasible_candidate", f"no feasible candidate for {', '.join(empty)}")
    return eligible


def supplied_choices(request: RelocationRequest, eligible: Mapping[str, tuple[str, ...]]) -> dict[str, str]:
    for name in DECISIONS:
        if request.choices.get(name) not in eligible[name]:
            raise RecipeError("ineligible_choice", f"{name} choice is not an eligible candidate")
    return {name: request.choices[name] for name in DECISIONS}


def native_choices(
    request: RelocationRequest, eligible: Mapping[str, tuple[str, ...]]
) -> tuple[dict[str, str], float]:
    """The eligible combination with the least travel plus declared dwell cost (ties by ID)."""
    best: tuple[float, tuple[str, ...]] | None = None
    for combination in itertools.product(*(sorted(eligible[name]) for name in DECISIONS)):
        choices = dict(zip(DECISIONS, combination))
        cost = travel_mm(build_phases(request, choices))
        cost += request.dwell_mm_per_s * request.candidates["display"][choices["display"]]["dwell_s"]
        if best is None or (cost, combination) < best:
            best = (cost, combination)
    assert best is not None  # eligible is never empty
    return dict(zip(DECISIONS, best[1])), round(best[0], 3)


def travel_mm(phases: tuple[Mapping[str, Any], ...]) -> float:
    """Cartesian TCP travel across all phase moves (a declared, computable objective)."""
    points = [(step["pose"]["x"], step["pose"]["y"], step["pose"]["z"])
              for phase in phases for step in phase["steps"] if step["op"] in _MOVES]
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def _names_cell(listed: Any, workcell: str) -> bool:
    """Whether a listed ``node/cell`` id names *workcell* (itself, or its bare ``cell``)."""
    if not isinstance(listed, str):
        return False
    if "/" in workcell:
        return listed == workcell
    return listed.rpartition("/")[2] == workcell


def workcell_limits(listing: Mapping[str, Any], workcell: str) -> WorkcellLimits:
    """The workcell's published limits from ``hw_skill_list``, else conservative defaults.

    A bare ``cell`` name is the caller's workcell only while exactly one node
    offers it; an ambiguous name publishes nothing.
    """
    cells = listing.get("workcells") if listing.get("ok") is True else None
    matches = [item for item in cells or () if isinstance(item, Mapping)
               and _names_cell(item.get("workcell"), workcell)]
    cell = matches[0] if len(matches) == 1 else None
    raw = cell.get("limits") if isinstance(cell, Mapping) else None
    raw = raw if isinstance(raw, Mapping) else {}

    def whole(key: str, default: int) -> int:
        value = raw.get(key)
        return int(value) if _finite(value) and value >= 1 else default

    speed_max = whole("speed_pct_max", DEFAULT_SPEED_PCT)
    return WorkcellLimits(
        max_steps=whole("max_steps", DEFAULT_MAX_STEPS), speed_pct_max=speed_max,
        default_speed_pct=min(whole("default_speed_pct", DEFAULT_SPEED_PCT), speed_max),
        published="max_steps" in raw,
    )


def bind_speed(request: RelocationRequest, limits: WorkcellLimits) -> tuple[RelocationRequest, bool]:
    """The request at its effective speed, and whether the workcell capped it."""
    wanted = request.speed_pct or limits.default_speed_pct
    speed = min(wanted, limits.speed_pct_max)
    return replace(request, speed_pct=speed), speed < wanted


def pack_runs(max_steps: int) -> tuple[tuple[int, ...], ...]:
    """Adjacent logical phases grouped greedily into the fewest runs within *max_steps*."""
    if max(PHASE_STEPS) > max_steps:
        raise RecipeError("program_too_long",
                          f"a phase needs {max(PHASE_STEPS)} steps; this workcell allows {max_steps} per run")
    groups: list[list[int]] = []
    for index, steps in enumerate(PHASE_STEPS):
        if groups and sum(PHASE_STEPS[i] for i in groups[-1]) + steps <= max_steps:
            groups[-1].append(index)
        else:
            groups.append([index])
    return tuple(tuple(group) for group in groups)


def service_requests(
    request: RelocationRequest, eligible: Mapping[str, tuple[str, ...]]
) -> list[dict[str, Any]]:
    """Independent ``decision`` contract requests: task state and eligible options only."""
    g = request.geometry
    state = {"origin_mm": [g["origin_x_mm"], g["origin_y_mm"]], "grasp_z_mm": g["grasp_z_mm"],
             "hover_z_mm": g["hover_z_mm"], "speed_pct": request.speed_pct,
             "workspace_mm": {axis: list(bounds) for axis, bounds in request.workspace.items()}}
    built = []
    for name in DECISIONS:
        options = [{"id": cid, "description": json.dumps(request.candidates[name][cid], sort_keys=True)}
                   for cid in eligible[name]]
        entry: dict[str, Any] = {"id": name, "input": {
            "goal": request.goals[name], "observations": list(request.observations),
            "state": state, "candidates": options}}
        if request.artifacts:
            entry["artifacts"] = dict(request.artifacts)
        built.append(entry)
    return built


def service_choices(
    eligible: Mapping[str, tuple[str, ...]], batch: Mapping[str, Any]
) -> tuple[dict[str, str], dict[str, str]]:
    """Bind ``model_query_batch`` advice to eligible IDs: ``(choices, consultation call IDs)``."""
    results = batch.get("results") if isinstance(batch.get("results"), Mapping) else {}
    choices: dict[str, str] = {}
    consultations: dict[str, str] = {}
    for name in DECISIONS:
        item = results.get(name) if isinstance(results.get(name), Mapping) else {}
        result = item.get("result") if isinstance(item.get("result"), Mapping) else {}
        selected = result.get("selected_id")
        if item.get("ok") is not True or selected not in eligible[name]:
            raise RecipeError("advice_rejected", f"{name} advice is missing or names no eligible candidate")
        choices[name] = selected
        consultation = item.get("consultation") if isinstance(item.get("consultation"), Mapping) else {}
        if isinstance(consultation.get("call_id"), str) and consultation["call_id"]:
            consultations[name] = consultation["call_id"][:64]
    return choices, consultations


def build_phases(request: RelocationRequest, choices: Mapping[str, str]) -> tuple[dict[str, Any], ...]:
    """The three governed sequence programs for one bound episode."""
    g = request.geometry
    display = request.candidates["display"][choices["display"]]
    place = request.candidates["place"][choices["place"]]
    carry = request.candidates["return_height"][choices["return_height"]]["z_mm"]
    ox, oy, gz, opened = g["origin_x_mm"], g["origin_y_mm"], g["grasp_z_mm"], g["open_mm"]
    px, py = place["x_mm"], place["y_mm"]

    def move(x: float, y: float, z: float, expect: str = "reached", first: bool = False,
             transit: bool = False) -> dict[str, Any]:
        pose = {"x": x, "y": y, "z": z, **(request.attitude if first else {})}
        op = "move" if transit and request.transit == "joint" else "move_linear"
        return {"op": op, "pose": pose, "expect": expect}

    def grip(width: float, expect: str | None = None) -> dict[str, Any]:
        return {"op": "gripper", "width_mm": width, **({"expect": expect} if expect else {})}

    runs = (
        # The approach always passes through the hover above the origin: a linear move
        # straight to grasp depth would sweep across the table from wherever the arm is.
        [grip(opened), move(ox, oy, g["hover_z_mm"], first=True), move(ox, oy, gz), grip(0, "held"),
         move(ox, oy, display["z_mm"], "held"),
         {"op": "wait", "seconds": display["dwell_s"], "expect": "held"}],
        [move(px, py, display["z_mm"], transit=True), move(px, py, gz), grip(opened, "released"),
         move(px, py, gz + g["regrasp_lift_mm"]), move(px, py, gz), grip(0, "held"),
         move(px, py, carry, "held")],
        [move(ox, oy, carry, transit=True), move(ox, oy, gz), grip(opened, "released"),
         move(ox, oy, g["hover_z_mm"]), grip(0)],
    )
    return tuple({"speed_pct": request.speed_pct, "steps": steps} for steps in runs)


def build_runs(
    phases: tuple[Mapping[str, Any], ...], groups: tuple[tuple[int, ...], ...]
) -> tuple[dict[str, Any], ...]:
    """One sequence program per group: its phases' steps joined in order."""
    return tuple({"speed_pct": phases[group[0]]["speed_pct"],
                  "steps": [step for index in group for step in phases[index]["steps"]]}
                 for group in groups)


def _finite(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def check_run(
    request: RelocationRequest, group: tuple[int, ...], result: Mapping[str, Any]
) -> tuple[int, str] | None:
    """``None`` when every phase of the run is verified, else ``(phase index, reason)``."""
    outcome = result.get("result") if isinstance(result.get("result"), Mapping) else {}
    steps = outcome.get("steps") if isinstance(outcome.get("steps"), list) else []
    if result.get("ok") is not True or result.get("status") != "succeeded" or result.get("timed_out"):
        # A failed sequence names its 1-based failing step; else the first without telemetry.
        failed = outcome.get("step")
        at = int(failed) - 1 if _finite(failed) and failed >= 1 else len(steps)
        return _phase_at(group, at), str(result.get("error") or result.get("message") or "run did not succeed")
    if len(steps) != sum(PHASE_STEPS[i] for i in group) or not all(isinstance(s, Mapping) for s in steps):
        return group[0], "run step telemetry is missing or has an unexpected step count"
    offset = 0
    for index in group:
        problem = _phase_problem(request, index, steps[offset:offset + PHASE_STEPS[index]], outcome)
        if problem is not None:
            return index, problem
        offset += PHASE_STEPS[index]
    return None


def _phase_at(group: tuple[int, ...], step: int) -> int:
    """The logical phase of *group* that holds the run's 0-based *step*."""
    for index in group:
        if step < PHASE_STEPS[index]:
            return index
        step -= PHASE_STEPS[index]
    return group[-1]


def _phase_problem(
    request: RelocationRequest, index: int, steps: list[Mapping[str, Any]], outcome: Mapping[str, Any]
) -> str | None:
    """Terminal presence evidence of logical phase *index* from its own steps."""
    p = request.presence
    if index in (0, 1):
        grasp = steps[3 if index == 0 else 5]
        width = grasp.get("gripper_mm")
        if grasp.get("blocked") is not True or not _finite(width) or not p["held_min_mm"] <= width <= p["held_max_mm"]:
            return "grasp presence evidence failed"
    if index in (1, 2):
        release = steps[2]
        if release.get("blocked") is not False or not _finite(release.get("gripper_mm")) \
                or release["gripper_mm"] < p["released_min_mm"]:
            return "release evidence is missing or inconsistent"
    if index == 2:
        # The last phase always ends its run, so the run's final TCP is its own.
        close = steps[-1]
        if close.get("blocked") is not False or not _finite(close.get("gripper_mm")) \
                or not 0 <= close["gripper_mm"] < p["closed_max_mm"]:
            return "final air-close evidence failed"
        tcp = outcome.get("tcp") if isinstance(outcome.get("tcp"), Mapping) else {}
        target = (request.geometry["origin_x_mm"], request.geometry["origin_y_mm"], request.geometry["hover_z_mm"])
        if any(not _finite(tcp.get(axis)) or abs(tcp[axis] - goal) > p["tcp_tolerance_mm"]
               for axis, goal in zip(("x", "y", "z"), target)):
            return "terminal hover evidence failed"
    return None


def run_intent(request: RelocationRequest, group: tuple[int, ...]) -> str:
    span = f"{group[0] + 1}" if len(group) == 1 else f"{group[0] + 1}-{group[-1] + 1}"
    labels = "; ".join(PHASE_LABELS[i] for i in group)
    return f"{request.intent} (phase {span}/{len(PHASE_STEPS)}: {labels})"[:MAX_INTENT_CHARS]
