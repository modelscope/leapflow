# Copyright (c) Alibaba, Inc. and its affiliates.
"""Shared skill-related data types used across learning and runtime layers."""

from __future__ import annotations

import enum
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Mapping, Optional

from leapflow.domain.events import RecordScope
from leapflow.domain.task import TaskSpec


@enum.unique
class SkillTier(enum.IntEnum):
    """Explicit maturity tier for skill lifecycle management.

    Graduation thresholds are checked in ConfirmLevel determination —
    skills progress through tiers based on execution count and confidence.
    """

    DRAFT = 1
    CANDIDATE = 2
    VERIFIED = 3
    PRODUCTION = 4

    @classmethod
    def from_metadata(
        cls,
        version: int,
        confidence: float,
        source: str = "",
    ) -> "SkillTier":
        """Derive tier from metadata signals (version count, confidence, source).

        Builtin/user skills start at VERIFIED since they were explicitly authored.
        Distilled skills progress through the full maturity ladder.
        """
        if source in ("builtin", "user"):
            if version >= 3 and confidence >= 0.9:
                return cls.PRODUCTION
            return cls.VERIFIED
        if version >= 10 and confidence >= 0.9:
            return cls.PRODUCTION
        if version >= 3 and confidence >= 0.7:
            return cls.VERIFIED
        if version >= 2 and confidence >= 0.6:
            return cls.CANDIDATE
        return cls.DRAFT


@dataclass(frozen=True)
class ResolvedSkillDocument:
    """One immutable read used for disclosure, injection, and attribution."""

    skill_id: str
    name: str
    revision: int
    document_digest: str
    content: str
    skill_dir: str
    source: str = "manual"
    requires_tools: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    postconditions: tuple[str, ...] = ()
    dependencies_assessed: bool = False
    task_content: str = ""
    task_digest: str = ""
    task: TaskSpec | None = None


@dataclass(frozen=True)
class SkillInvocation:
    """Exact activated revision and caller, never a mutable session lookup."""

    invocation_id: str
    task_id: str
    scope: RecordScope
    skill_id: str
    name: str
    revision: int
    document_digest: str
    parameters_json: str = "{}"
    evidence_refs: tuple[str, ...] = ()
    postconditions: tuple[str, ...] = ()
    started_at: float = field(default_factory=time.time)
    task_contract_json: str = ""
    task_digest: str = ""

    def __post_init__(self) -> None:
        import math

        if not math.isfinite(self.started_at) or self.started_at < 0:
            raise ValueError("Invocation time must be finite and nonnegative")
        if not self.invocation_id or not self.skill_id or not self.document_digest or self.revision < 1:
            raise ValueError("Invocation requires an exact skill revision identity")
        import json
        from leapflow.domain.demonstration import EvidenceLimits

        limits = EvidenceLimits()
        if len(self.parameters_json.encode()) > limits.max_bytes:
            raise ValueError("Invocation inputs exceed contract byte budget")
        try:
            parameters = json.loads(self.parameters_json)
        except (ValueError, TypeError) as exc:
            raise ValueError("Invocation inputs must be a JSON object") from exc
        if not isinstance(parameters, dict):
            raise ValueError("Invocation inputs must be a JSON object")
        if self.task_contract_json:
            task = TaskSpec.parse(self.task_contract_json)
            if (task.content_digest() != self.task_digest or task.skill_id != self.skill_id or task.revision != self.revision
                    or task.canonical_bytes().decode() != self.task_contract_json):
                raise ValueError("Invocation task companion mismatch")
        elif self.task_digest:
            raise ValueError("Invocation task digest lacks frozen bytes")
        for name in ("evidence_refs", "postconditions"):
            values = tuple(getattr(self, name))
            if any(not isinstance(item, str) or not item for item in values):
                raise ValueError(f"Invalid invocation {name}")
            object.__setattr__(self, name, tuple(dict.fromkeys(values)))

    @property
    def observation_conditions(self) -> tuple[str, ...]:
        task = TaskSpec.parse(self.task_contract_json) if self.task_contract_json else None
        return tuple(dict.fromkeys((*self.postconditions, *(item.text for item in task.conditions)))) if task else self.postconditions

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "SkillInvocation":
        data = dict(value)
        data["scope"] = RecordScope(**data["scope"])
        for name in ("evidence_refs", "postconditions"):
            data[name] = tuple(data.get(name, ()))
        return cls(**data)


PostconditionStatus = Literal["satisfied", "violated", "unknown"]
VerificationBasis = Literal["native_measured", "model_assessed", "user_observed", "unverified"]


@dataclass(frozen=True)
class PostconditionEvidence:
    """A producer's narrowly bound observation, not a task-success assertion.

    Native producers construct this type from their own measured checks. JSON
    echoed from tool arguments or a model answer cannot establish native evidence.
    Historical demonstration references are never current-state observations.
    """

    invocation_id: str
    scope: RecordScope
    condition: str
    subject: str
    status: PostconditionStatus = "unknown"
    basis: VerificationBasis = "unverified"
    evidence_refs: tuple[str, ...] = ()
    observed_at: float = 0.0
    expires_at: float = 0.0
    transition_refs: tuple[str, ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        import math

        if self.status not in ("satisfied", "violated", "unknown"):
            raise ValueError("Invalid postcondition conclusion")
        if self.basis not in ("native_measured", "model_assessed", "user_observed", "unverified"):
            raise ValueError("Invalid verification basis")
        if any(not math.isfinite(value) or value < 0 for value in (self.observed_at, self.expires_at)):
            raise ValueError("Observation times must be finite and nonnegative")
        for name in ("evidence_refs", "transition_refs"):
            values = tuple(getattr(self, name))
            if any(not isinstance(item, str) or not item for item in values):
                raise ValueError(f"Invalid observation {name}")
            object.__setattr__(self, name, values)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PostconditionEvidence":
        data = dict(value)
        data["scope"] = RecordScope(**data["scope"])
        return cls(**data)


@dataclass(frozen=True)
class UserObservationRequest:
    """A task-local question for a human, never an authorization request."""

    request_id: str
    invocation: SkillInvocation
    condition: str
    subject: str = ""

    def __post_init__(self) -> None:
        if (not isinstance(self.request_id, str) or not self.request_id or len(self.request_id) > 4096
                or not isinstance(self.invocation, SkillInvocation)
                or not isinstance(self.condition, str) or self.condition not in self.invocation.observation_conditions
                or not isinstance(self.subject, str) or len(self.subject) > 4096):
            raise ValueError("Observation request must name one declared invocation condition")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "UserObservationRequest":
        data = dict(value)
        data["invocation"] = SkillInvocation.from_mapping(data["invocation"])
        return cls(**data)


@dataclass(frozen=True)
class UserObservationResponse:
    """An explicit human answer; timestamps and evidence identity are host-owned."""

    request_id: str
    invocation_id: str
    scope: RecordScope
    condition: str
    subject: str
    status: PostconditionStatus

    def __post_init__(self) -> None:
        if self.status not in ("satisfied", "violated", "unknown"):
            raise ValueError("Invalid human observation conclusion")
        if (any(not isinstance(value, str) or not value or len(value) > 4096
                for value in (self.request_id, self.invocation_id, self.condition))
                or not isinstance(self.scope, RecordScope)
                or any(not isinstance(value, str) or not value or len(value) > 4096
                       for value in (self.scope.profile_id, self.scope.workspace_id, self.scope.session_id))
                or not isinstance(self.subject, str) or len(self.subject) > 4096
                or self.status != "unknown" and not self.subject.strip()):
            raise ValueError("Human observation requires an explicit condition and subject")

    def answers(self, request: UserObservationRequest) -> bool:
        return (self.request_id == request.request_id
                and self.invocation_id == request.invocation.invocation_id
                and self.scope == request.invocation.scope and self.condition == request.condition
                and (not request.subject or self.subject == request.subject or self.status == "unknown"))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "UserObservationResponse":
        data = dict(value)
        data["scope"] = RecordScope(**data["scope"])
        return cls(**data)


@dataclass(frozen=True)
class TaskCheckpoint:
    """Host stage receipt: a past achievement, not a current-state observation."""

    invocation_id: str
    task_digest: str
    subtask_id: str
    condition_id: str
    observation: PostconditionEvidence
    verified_at: float
    execution_ids: tuple[str, ...] = ()
    run_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.observation.invocation_id != self.invocation_id or not self.task_digest
                or not self.subtask_id or not self.condition_id or not self.execution_ids
                or not self.observation.observed_at <= self.verified_at < self.observation.expires_at):
            raise ValueError("Invalid task checkpoint receipt")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> TaskCheckpoint:
        return cls(**{**value, "observation": PostconditionEvidence.from_mapping(value["observation"]),
            "execution_ids": tuple(value.get("execution_ids", ())), "run_ids": tuple(value.get("run_ids", ()))})


@dataclass(frozen=True)
class TaskRunAssociation:
    """Host-owned join to a node run; episode availability remains unassessed until read."""

    invocation_id: str
    task_digest: str
    subtask_id: str
    execution_id: str
    run_id: str


@dataclass(frozen=True)
class TaskBlocker:
    """Settled execution incompleteness, not a violated condition or chat failure."""

    code: Literal["required_effects_not_started"]
    subtask_ids: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.code != "required_effects_not_started":
            raise ValueError("Invalid task blocker")
        object.__setattr__(self, "subtask_ids", tuple(self.subtask_ids))
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))


@dataclass(frozen=True)
class SkillOutcomeEvidence:
    """One terminal invocation with task conclusions separate from transport status."""

    invocation: SkillInvocation
    terminal_status: Literal["completed", "refused", "cancelled", "failed"]
    postconditions: tuple[PostconditionEvidence, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    side_effect_state: Literal["none", "committed", "partial", "unknown"] = "none"
    completed_at: float = field(default_factory=time.time)
    checkpoints: tuple[TaskCheckpoint, ...] = ()
    task_runs: tuple[TaskRunAssociation, ...] = ()
    task_blocker: TaskBlocker | None = None
    observation_ineligible_conditions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        import math

        if self.terminal_status not in ("completed", "refused", "cancelled", "failed"):
            raise ValueError("Invalid invocation terminal status")
        if self.side_effect_state not in ("none", "committed", "partial", "unknown"):
            raise ValueError("Invalid invocation side-effect state")
        if not math.isfinite(self.completed_at) or self.completed_at < self.invocation.started_at:
            raise ValueError("Invalid invocation completion time")
        object.__setattr__(self, "postconditions", tuple(self.postconditions))
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        object.__setattr__(self, "checkpoints", tuple(self.checkpoints))
        object.__setattr__(self, "task_runs", tuple(self.task_runs))
        object.__setattr__(self, "observation_ineligible_conditions", tuple(self.observation_ineligible_conditions))
        if not set(self.observation_ineligible_conditions) <= set(self.invocation.postconditions):
            raise ValueError("Observation eligibility must name declared conditions")
        if self.task_blocker is not None and (not isinstance(self.task_blocker, TaskBlocker)
                or self.side_effect_state != "none" or not self.invocation.task_contract_json):
            raise ValueError("A task blocker requires settled no-effect task evidence")
        task = TaskSpec.parse(self.invocation.task_contract_json) if self.invocation.task_contract_json else None
        nodes = {node.subtask_id for node in task.subtasks if node.kind != "group"} if task else set()
        if self.task_blocker is not None:
            effects = {node.subtask_id for node in task.subtasks if node.kind in {"procedure", "recovery"}}
            if (not self.task_blocker.subtask_ids or not set(self.task_blocker.subtask_ids) <= effects
                    or not self.task_blocker.evidence_refs or not set(self.task_blocker.evidence_refs) <= set(self.evidence_refs)
                    or set(self.task_blocker.evidence_refs).intersection(self.invocation.evidence_refs)):
                raise ValueError("A task blocker requires declared stages and task-local execution references")
        for item in self.task_runs:
            if (item.invocation_id != self.invocation.invocation_id or item.task_digest != self.invocation.task_digest
                    or item.subtask_id not in nodes or not item.execution_id or not item.run_id):
                raise ValueError("Invalid host task/run association")
        seen: set[str] = set()
        for item in self.postconditions:
            if (item.invocation_id != self.invocation.invocation_id or item.scope != self.invocation.scope
                    or item.condition not in self.invocation.postconditions or item.condition in seen):
                raise ValueError("Postcondition evidence must belong to one declared invocation condition")
            seen.add(item.condition)

    @property
    def checkpoints_verified(self) -> bool:
        if not self.invocation.task_contract_json:
            return True
        task = TaskSpec.parse(self.invocation.task_contract_json)
        mapped = {ref for node in task.subtasks if node.kind != "group" for ref in node.goal_clause_ids}
        if not task.goal_validation.clauses or mapped != {item.clause_id for item in task.goal_validation.clauses}:
            return False
        declared = {(node.subtask_id, ref) for node in task.subtasks for ref in node.checkpoint_ids}
        required = {key for key in declared if next(item for item in task.conditions if item.condition_id == key[1]).mandatory}
        if any(node.kind in {"procedure", "recovery"} and not any(key[0] == node.subtask_id for key in required)
               for node in task.subtasks):
            return False
        proofs = {}
        for item in self.checkpoints:
            key = (item.subtask_id, item.condition_id)
            declaration = next((condition for condition in task.conditions if condition.condition_id == item.condition_id), None)
            if (key not in declared or key in proofs or declaration is None
                    or item.invocation_id != self.invocation.invocation_id or item.task_digest != self.invocation.task_digest
                    or item.observation.scope != self.invocation.scope or item.observation.status != "satisfied"
                    or item.observation.condition != declaration.text
                    or not observation_names_task_subject(task, self.invocation, declaration.role_id, item.observation.subject)
                    or not item.observation.evidence_refs or set(item.observation.evidence_refs).intersection(self.invocation.evidence_refs)
                    or item.observation.basis not in ({"native_measured"} if declaration.metric_required else {"native_measured", "user_observed"})
                    or not self.invocation.started_at <= item.observation.observed_at <= item.verified_at <= self.completed_at):
                return False
            proofs[key] = item
        if not required or not required <= proofs.keys():
            return False
        for node in task.subtasks:
            current = [proofs[key].verified_at for key in required if key[0] == node.subtask_id]
            from leapflow.domain.task import task_dependencies

            for dependency in task_dependencies(task, node.subtask_id) if node.kind != "group" else ():
                previous = [proofs[key].verified_at for key in required if key[0] == dependency]
                if not previous or not current or max(previous) >= min(current):
                    return False
        return True

    @property
    def task_status(self) -> PostconditionStatus:
        if any(item.status == "violated" for item in (*self.postconditions, *(receipt.observation for receipt in self.checkpoints))):
            return "violated"
        if (self.invocation.postconditions and self.checkpoints_verified and self._terminal_conditions_complete()
                and {item.condition for item in self.postconditions} == set(self.invocation.postconditions)
                and all(item.status == "satisfied" for item in self.postconditions)):
            return "satisfied"
        return "unknown"

    @property
    def postconditions_verified(self) -> bool:
        """Complete, current measured/human coverage, including negative conclusions."""
        return (self.task_status != "unknown"
                and {item.condition for item in self.postconditions} == set(self.invocation.postconditions)
                and self.side_effect_state not in ("partial", "unknown") and self._terminal_conditions_complete()
                and all(item.status != "unknown" and item.basis in ("native_measured", "user_observed") and item.subject
                        and item.evidence_refs and not set(item.evidence_refs).intersection(self.invocation.evidence_refs)
                        and self.invocation.started_at <= item.observed_at <= self.completed_at < item.expires_at
                        and self._terminal_contract_matches(item) for item in self.postconditions))

    def _terminal_conditions_complete(self) -> bool:
        if not self.invocation.task_contract_json:
            return True
        task = TaskSpec.parse(self.invocation.task_contract_json)
        required = {item.text for item in task.conditions if item.scope == "terminal" and item.mandatory}
        return bool(required) and required <= {item.condition for item in self.postconditions}

    def _terminal_contract_matches(self, observation: PostconditionEvidence) -> bool:
        if not self.invocation.task_contract_json:
            return True
        task = TaskSpec.parse(self.invocation.task_contract_json)
        declarations = [item for item in task.conditions if item.scope == "terminal" and item.text == observation.condition]
        return bool(declarations) and all(
            observation_names_task_subject(task, self.invocation, item.role_id, observation.subject)
            and (not item.metric_required or observation.basis == "native_measured") for item in declarations)

    @property
    def verified_success(self) -> bool:
        task = TaskSpec.parse(self.invocation.task_contract_json) if self.invocation.task_contract_json else None
        return (self.terminal_status == "completed" and self.task_blocker is None and self.task_status == "satisfied"
                and self.postconditions_verified and (task is None or not task.goal_source.confirmation_required
                and task.goal_validation.status != "contradicted"))

    def to_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "task_status": self.task_status, "verified_success": self.verified_success}

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "SkillOutcomeEvidence":
        data = {key: item for key, item in value.items() if key in cls.__dataclass_fields__}
        data["invocation"] = SkillInvocation.from_mapping(data["invocation"])
        data["postconditions"] = tuple(PostconditionEvidence.from_mapping(item) for item in data.get("postconditions", ()))
        data["evidence_refs"] = tuple(data.get("evidence_refs", ()))
        data["checkpoints"] = tuple(TaskCheckpoint.from_mapping(item) for item in data.get("checkpoints", ()))
        data["task_runs"] = tuple(TaskRunAssociation(**item) for item in data.get("task_runs", ()))
        data["task_blocker"] = TaskBlocker(**data["task_blocker"]) if data.get("task_blocker") else None
        data["observation_ineligible_conditions"] = tuple(data.get("observation_ineligible_conditions", ()))
        return cls(**data)


def task_condition_subject(task: TaskSpec, invocation: SkillInvocation, role_id: str) -> str:
    """Resolve only the invocation's supplied selector, never historical scene identities."""
    import json

    if not role_id:
        return task.task_id
    role = next(item for item in task.roles if item.role_id == role_id)
    value = json.loads(invocation.parameters_json).get(role.selector_input)
    subject = value.get("subject", "") if isinstance(value, dict) else value
    return subject if isinstance(subject, str) else ""


def observation_names_task_subject(task: TaskSpec, invocation: SkillInvocation, role_id: str, subject: str) -> bool:
    """Whether an observation may speak for a task condition's subject.

    A subject can only disagree with one this invocation declared. A role whose
    selector the caller did not supply declares no subject (a plain ``/skill``
    instruction supplies none), so nothing can be compared against it; the
    observation then only has to name its own subject.
    """
    declared = task_condition_subject(task, invocation, role_id)
    return bool(subject) if not declared else subject == declared


@dataclass(frozen=True)
class RecoveryEvent:
    """An error-recovery pattern detected in a demonstration trajectory."""

    pattern: str
    trigger_action: str
    recovery_action: str
    confidence: float = 0.5


@dataclass(frozen=True)
class AnchorCandidate:
    """A UI element identifier extracted from a demonstration step."""

    step_index: int
    element_label: str
    element_role: str = ""
    app_bundle_id: str = ""


@dataclass(frozen=True)
class DistillationCandidate:
    """A candidate distilled routine."""

    title: str
    trigger_phrases: List[str]
    steps: List[str]
    parameters: List[Dict[str, str]] = field(default_factory=list)
    pre_conditions: List[str] = field(default_factory=list)
    post_conditions: List[str] = field(default_factory=list)
    source_trajectory_id: str = ""
    source_episode_id: str = ""
    confidence: float = 0.0
    recovery_events: List[RecoveryEvent] = field(default_factory=list)
    anchor_candidates: List[AnchorCandidate] = field(default_factory=list)
    procedure_graph: str = ""
    error_handling: List[Dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class SkillParameter:
    """Declares a skill parameter with type, default, and optional validation."""

    name: str
    type: str = "str"          # "str", "int", "float", "bool", "dict", "list", "path"
    required: bool = False
    default: Optional[Any] = None
    description: str = ""


@dataclass(frozen=True)
class SkillMetadata:
    """Provenance and versioning information for a skill."""

    source: str = "builtin"    # "builtin" | "distilled" | "user" | "template"
    source_trajectory_id: Optional[str] = None
    source_episode_id: Optional[str] = None
    confidence: float = 1.0
    version: int = 1
    created_at: float = field(default_factory=time.time)
    tags: tuple = ()           # immutable tag set

    # Hub source tracking
    source_tag: str = "learned"        # builtin | learned | hub | third_party
    source_repo_id: str = ""           # Hub repo_id (hub source only)
    source_version: str = ""           # Hub version (hub source only)
    source_hub_type: str = ""          # hub_type (hub source only)
    execution_policy: str = "external_side_effect"

    @property
    def tier(self) -> SkillTier:
        """Derived maturity tier based on version, confidence, and source."""
        return SkillTier.from_metadata(self.version, self.confidence, self.source)
