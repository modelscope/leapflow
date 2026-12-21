# Copyright (c) Alibaba, Inc. and its affiliates.
"""Tool execution identity, policy, and idempotency ledger."""
from __future__ import annotations

import asyncio
import hashlib
import json
import shlex
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Mapping, cast

from leapflow.domain.skill_types import PostconditionEvidence, SkillInvocation

ExecutionPolicy = Literal["read_only", "mutating_idempotent", "mutating_once", "external_side_effect"]
ExecutionStatus = Literal["reserved", "running", "completed", "failed_retryable", "failed_final"]

# Policies whose failure leaves the effect's fate unknown: the call may already
# have landed (a delivered message, a committed write) even though it reported an
# error, so a blind retry can duplicate it. ``mutating_idempotent`` is absent on
# purpose — re-applying it converges, so flagging it would stall safe retries.
UNCERTAIN_EFFECT_POLICIES: frozenset[str] = frozenset({"external_side_effect", "mutating_once"})


def effect_is_uncertain_on_failure(policy: str) -> bool:
    """Return whether a failed call under ``policy`` may still have taken effect."""
    return str(policy or "") in UNCERTAIN_EFFECT_POLICIES


def result_reports_no_effect(result: Any) -> bool:
    """Return whether *result* is producer evidence that the call changed nothing.

    ``side_effect_state: "none"`` is the producer's own verdict -- a refusal
    before anything was sent, a dry run, an observation. An explicit
    ``effect_uncertain`` overrides it, and anything else is not evidence.
    """
    if not isinstance(result, Mapping) or result.get("effect_uncertain") is True:
        return False
    state = result.get("side_effect_state")
    return isinstance(state, str) and state.strip().lower() == "none"


def result_is_observation(result: Any) -> bool:
    """Return whether *result* says this call only observed, whatever it failed at.

    A tool's declared policy covers everything it *can* do; a tool that drives
    hardware must declare an external side effect even though many of its calls
    only read. ``observation: true`` narrows the policy for one call, and only
    counts beside the producer's own no-effect verdict. A failed observation
    leaves nothing for the rest of a batch to be protected from.
    """
    return (
        isinstance(result, Mapping)
        and result.get("observation") is True
        and result_reports_no_effect(result)
    )


def failed_effect_is_uncertain(result: Mapping[str, Any], policy: str) -> bool:
    """Return whether this failed *result* may still have taken effect.

    The policy says what a tool could do in general; the result says what this
    attempt did. A producer that reports ``side_effect_state: "none"`` (a refusal
    before anything was sent, a dry run) has settled the question, and flagging
    it anyway tells the model to verify an effect that cannot exist. An explicit
    ``effect_uncertain`` always flags; any other or malformed state defers to the
    policy, mirroring ``UnifiedErrorClassifier``'s precedence of producer evidence.
    """
    if result.get("effect_uncertain") is True:
        return True
    if result_reports_no_effect(result):
        return False
    return effect_is_uncertain_on_failure(policy)


ResultTier = Literal["succeeded", "repaired", "refused", "failed", "skipped"]
TIER_SUCCEEDED: ResultTier = "succeeded"
TIER_REPAIRED: ResultTier = "repaired"
TIER_REFUSED: ResultTier = "refused"
TIER_FAILED: ResultTier = "failed"
TIER_SKIPPED: ResultTier = "skipped"


def result_is_control_signal(result: Any) -> bool:
    """Return whether *result* is execution-control metadata, not an attempt's result."""
    return isinstance(result, Mapping) and bool(
        result.get("already_executed")
        or result.get("duplicate_suppressed")
        or result.get("execution_skipped")
    )


def result_tier(result: Any) -> ResultTier:
    """Grade one tool result by what it means for the user and for reliability.

    ``ok: false`` alone conflates three different events, and treating them alike
    painted every self-corrected call as a red failure and charged a tool's trust
    for requests it correctly declined:

    - ``repaired``: the call's shape needed fixing. Either it was rejected before
      running so the model can correct it (``counts_as_failure: false``, or a
      declared ``failure_class: "invalid_request"`` that claims no uncertain
      effect), or it ran after the tool repaired it (a non-empty
      ``argument_repair``).
    - ``refused``: it failed while the producer reports it changed nothing
      (``side_effect_state: "none"``, see ``result_reports_no_effect``) -- a
      feasibility or precondition refusal the model can act on. A declared
      ``internal_defect`` is never a refusal: the tool's own code broke.
    - ``failed``: any other failure, where an effect may have landed or nothing
      says otherwise.
    - ``skipped``: execution control (a suppressed duplicate, a call skipped after
      an earlier failure); not an attempt at all.
    """
    if not isinstance(result, Mapping):
        return TIER_SUCCEEDED
    if result_is_control_signal(result):
        return TIER_SKIPPED
    if result.get("ok", True) is not False:
        return TIER_REPAIRED if result.get("argument_repair") else TIER_SUCCEEDED
    if result.get("counts_as_failure") is False:
        return TIER_REPAIRED
    failure_class = str(result.get("failure_class") or "")
    if failure_class == "internal_defect":
        return TIER_FAILED
    if failure_class == "invalid_request" and result.get("effect_uncertain") is not True:
        return TIER_REPAIRED
    return TIER_REFUSED if result_reports_no_effect(result) else TIER_FAILED


PROGRESS_KEY = "task_progress"


def result_progress_key(result: Any) -> str:
    """Return the identity of the work a successful *result* says it produced, or "".

    A tool whose output the harness cannot recognize by name -- a robot run, a
    camera snapshot, a model query -- declares ``task_progress: {"key": ...}`` with
    a stable id of what it produced (a plan digest, a run id). Consumers that
    judge whether a turn is advancing (stall detection, context governance) count
    a key they have not seen as new work; a repeat is not. Declared on the
    result rather than in a tool-name list so a new tool needs no core change.
    """
    if not isinstance(result, Mapping) or result.get("ok", True) is False:
        return ""
    declared = result.get(PROGRESS_KEY)
    key = declared.get("key") if isinstance(declared, Mapping) else declared
    text = str(key) if key is not None else ""
    return text[:200] if text else ""


def result_evidence_key(result: Any) -> str:
    """Identify observed work, excluding call identity and other harness bookkeeping.

    Process output is evidence even when the tool can also mutate: changing the
    command without changing its output is not new evidence. Other observations
    use their declared policy. Mutations with only an acknowledgement have no
    evidence key; callers may still count distinct actions by their arguments.
    Producers can disambiguate identical observations with ``task_progress``.
    """
    if result is None:
        return ""
    if (isinstance(result, Mapping) and (result.get("ok") is False
            or result_is_control_signal(result) or result_is_consent_outcome(result))):
        return ""
    declared = result_progress_key(result)
    if declared:
        return f"progress:{declared}"
    if not isinstance(result, Mapping):
        payload = result
    elif "stdout" in result or "stderr" in result:
        if (not result.get("stdout") and not result.get("stderr")
                and result.get("execution_policy") in EXECUTION_POLICIES - {"read_only"}
                and not result_is_observation(result)):
            return ""  # An output-free mutation acknowledges an action, not an observation.
        payload = {"stdout": result.get("stdout", ""), "stderr": result.get("stderr", ""),
                   "exit_code": exit_code_from(result)}
    elif result.get("execution_policy") == "read_only" or result_is_observation(result):
        bookkeeping = {"execution_id", "idempotency_key", "tool_call_id", "execution_status",
                       "execution_policy", "completion_evidence", "task_completion_ready",
                       "observed_at", "elapsed_ms", "duration_ms"}
        payload = {key: value for key, value in result.items() if key not in bookkeeping}
    else:
        return ""
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
    return "evidence:" + hashlib.sha256(encoded.encode()).hexdigest()


def result_is_consent_outcome(result: Any) -> bool:
    """Return whether *result* reports a consent decision rather than an attempt.

    An approval refusal, or a call that stopped because approval is required,
    executed nothing: the user's decision is not the tool failing, so progress
    accounting must not count it against the turn.
    """
    if not isinstance(result, Mapping):
        return False
    return result.get("requires_approval") is True or result.get("failure_code") == "approval_denied"


def exit_code_from(result: Any) -> int | None:
    """Return a process exit code from a tool result under either key name.

    Shell-shaped tools mirror ``subprocess``' own ``returncode`` attribute, while
    the model-facing evidence and the TUI read ``exit_code``. Reading only one
    name silently dropped the code from both surfaces, so the mapping lives here
    once instead of being re-guessed per consumer.
    """
    if not isinstance(result, Mapping):
        return None
    for key in ("exit_code", "returncode"):
        value = result.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value
    return None

EXECUTION_POLICIES: frozenset[str] = frozenset(
    {"read_only", "mutating_idempotent", "mutating_once", "external_side_effect"}
)


def normalize_execution_policy(
    value: Any,
    *,
    default: ExecutionPolicy = "external_side_effect",
) -> ExecutionPolicy:
    """Validate a declared policy, using a conservative fallback when absent."""
    candidate = str(value or "")
    if candidate in EXECUTION_POLICIES:
        return cast(ExecutionPolicy, candidate)
    return default


def canonical_json(value: Any) -> str:
    """Return deterministic JSON for execution identity keys."""
    return json.dumps(value or {}, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))


def execution_policy_for(tool_name: str, spec: Any | None = None) -> ExecutionPolicy:
    """Resolve execution policy exclusively from declared registry metadata.

    ``tool_name`` remains part of the API for diagnostics, but never influences
    classification. Missing or contradictory metadata fails safe as an external
    side effect instead of guessing from a vendor or verb embedded in the name.
    """
    del tool_name
    if spec is None:
        return "external_side_effect"
    declared = str(getattr(spec, "execution_policy", "") or "")
    if declared in EXECUTION_POLICIES:
        return cast(ExecutionPolicy, declared)
    risk_level = str(getattr(spec, "risk_level", "") or "")
    mutates_state = bool(getattr(spec, "mutates_state", False))
    idempotency_scope = str(getattr(spec, "idempotency_scope", "") or "")
    effect_scope = str(getattr(spec, "effect_scope", "") or "")
    if risk_level == "read_only" and not mutates_state and effect_scope != "external":
        return "read_only"
    if effect_scope == "external" or risk_level == "external":
        return "external_side_effect"
    if idempotency_scope == "session":
        return "mutating_once"
    if mutates_state:
        return "external_side_effect"
    return "external_side_effect"


def build_idempotency_key(
    *,
    session_id: str,
    turn_id: str,
    tool_name: str,
    arguments: Mapping[str, Any] | None,
    policy: ExecutionPolicy,
) -> str:
    """Build a stable system-owned idempotency key for a tool execution."""
    scope = "turn" if policy in {"read_only", "mutating_idempotent"} else "session"
    payload = {
        "session_id": session_id,
        "turn_id": turn_id if scope == "turn" else "",
        "scope": scope,
        "tool_name": str(tool_name or "").removeprefix("gp_"),
        "arguments": arguments or {},
        "policy": policy,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ToolExecutionRecord:
    """Immutable execution ledger row."""

    execution_id: str
    session_id: str
    turn_id: str
    command_id: str
    tool_call_id: str
    tool_name: str
    idempotency_key: str
    arguments: dict[str, Any]
    policy: ExecutionPolicy
    status: ExecutionStatus
    result: Any = None
    created_at: float = 0.0
    completed_at: float = 0.0
    skill_invocation: SkillInvocation | None = None
    postcondition_evidence: tuple[PostconditionEvidence, ...] = ()
    task_subtask_id: str = ""

    @classmethod
    def create(
        cls,
        *,
        session_id: str,
        turn_id: str,
        command_id: str,
        tool_call_id: str,
        tool_name: str,
        idempotency_key: str,
        arguments: Mapping[str, Any] | None,
        policy: ExecutionPolicy,
        skill_invocation: SkillInvocation | None = None,
    ) -> "ToolExecutionRecord":
        return cls(
            execution_id=uuid.uuid4().hex,
            session_id=session_id,
            turn_id=turn_id,
            command_id=command_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            idempotency_key=idempotency_key,
            arguments=dict(arguments or {}),
            policy=policy,
            status="running",
            created_at=time.time(),
            skill_invocation=skill_invocation,
            task_subtask_id=validated_subtask(skill_invocation, arguments or {}),
        )

    def mark_completed(self, result: Any) -> "ToolExecutionRecord":
        # A run may name the task stage it acted on when its caller left that open.
        named = validated_subtask(self.skill_invocation, {"task_subtask_id": result.get("task_subtask_id")}) \
            if isinstance(result, dict) else ""
        return replace(self, status="completed", result=result, completed_at=time.time(),
                       task_subtask_id=self.task_subtask_id or named)

    def mark_failed(self, result: Any, *, retryable: bool) -> "ToolExecutionRecord":
        named = validated_subtask(self.skill_invocation, result) if isinstance(result, dict) else ""
        return replace(
            self,
            status="failed_retryable" if retryable else "failed_final",
            result=result,
            completed_at=time.time(),
            task_subtask_id=self.task_subtask_id or named,
        )


def validated_subtask(invocation: SkillInvocation | None, arguments: Mapping[str, Any]) -> str:
    if invocation is None or not invocation.task_contract_json:
        return ""
    from leapflow.domain.task import TaskSpec

    selected = arguments.get("task_subtask_id", "")
    return selected if isinstance(selected, str) and selected in {
        node.subtask_id for node in TaskSpec.parse(invocation.task_contract_json).subtasks} else ""


@dataclass(frozen=True)
class TaskCompletionEvidence:
    """Immutable, per-step proof that a requested artifact or effect completed."""

    step_id: str
    artifact_uri: str
    artifact_hash: str
    effect_confirmed: bool
    opened_paths: tuple[str, ...]
    source: str
    observed_at: float

    def to_metadata(self) -> dict[str, Any]:
        """Return the safe structured form carried in tool/stream metadata."""
        return {
            "step_id": self.step_id,
            "artifact_uri": self.artifact_uri,
            "artifact_hash": self.artifact_hash,
            "effect_confirmed": self.effect_confirmed,
            "opened_paths": list(self.opened_paths),
            "source": self.source,
            "observed_at": self.observed_at,
        }


def _canonical_artifact_path(value: Any) -> str:
    """Normalize a local artifact path without treating URLs as filesystem paths."""
    text = str(value or "").strip()
    if not text or "://" in text and not text.startswith("file://"):
        return ""
    if text.startswith("file://"):
        text = text[7:]
    try:
        return str(Path(text).expanduser().resolve())
    except (OSError, ValueError):
        return ""


def _artifact_digest(path: str) -> str:
    """Hash an existing artifact so equal content is idempotent within a step."""
    if not path:
        return ""
    try:
        candidate = Path(path)
        if not candidate.is_file():
            return ""
        digest = hashlib.sha256()
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65_536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return ""


def _result_artifact_paths(result: Mapping[str, Any]) -> tuple[str, ...]:
    """Extract local artifact paths from the common result contract fields."""
    candidates: list[Any] = [
        result.get("artifact_uri"),
        result.get("path"),
        result.get("file_path"),
        result.get("screenshot_file_path"),
    ]
    artifacts = result.get("artifacts")
    if isinstance(artifacts, list):
        for artifact in artifacts:
            if isinstance(artifact, Mapping):
                candidates.append(artifact.get("uri") or artifact.get("path"))
            else:
                candidates.append(artifact)
    paths = [_canonical_artifact_path(candidate) for candidate in candidates]
    return tuple(dict.fromkeys(path for path in paths if path))


def _opened_paths(tool_name: str, arguments: Mapping[str, Any], result: Mapping[str, Any]) -> tuple[str, ...]:
    """Extract explicit or shell-requested local file opens from a successful call."""
    candidates: list[Any] = []
    for key in ("opened_path", "opened_file", "path_opened"):
        candidates.append(result.get(key))
    raw_paths = result.get("opened_paths")
    if isinstance(raw_paths, (list, tuple)):
        candidates.extend(raw_paths)
    if bool(result.get("opened")):
        candidates.extend((result.get("path"), result.get("file_path")))
    lowered_name = str(tool_name or "").lower()
    if lowered_name.startswith("open"):
        candidates.extend((arguments.get("path"), arguments.get("file_path")))
    if lowered_name == "shell_run":
        command = str(arguments.get("command") or "")
        try:
            tokens = shlex.split(command)
        except ValueError:
            tokens = []
        if len(tokens) >= 2 and tokens[0].lower() in {"open", "xdg-open", "start"}:
            candidates.append(tokens[-1])
    paths = [_canonical_artifact_path(candidate) for candidate in candidates]
    return tuple(dict.fromkeys(path for path in paths if path))


class TaskCompletionTracker:
    """Per-frame evidence ledger that turns completed screenshot work into a finalization signal."""

    def __init__(self) -> None:
        self._evidence: dict[tuple[str, str, str], TaskCompletionEvidence] = {}

    @property
    def evidence(self) -> tuple[TaskCompletionEvidence, ...]:
        return tuple(self._evidence.values())

    def record(
        self,
        *,
        step_id: str,
        tool_name: str,
        arguments: Mapping[str, Any] | None,
        result: Mapping[str, Any],
    ) -> tuple[TaskCompletionEvidence, ...]:
        """Record success evidence and return only records newly added this call."""
        if result.get("ok") is not True or result.get("duplicate_suppressed"):
            return ()
        args = arguments or {}
        source = "screenshot" if (
            tool_name == "screenshot"
            or bool(result.get("captured"))
            or bool(result.get("screenshot_file_path"))
        ) else "tool_result"
        effect_confirmed = bool(result.get("effect_confirmed", result.get("completed", True)))
        opened = _opened_paths(tool_name, args, result)
        added: list[TaskCompletionEvidence] = []
        for artifact_path in _result_artifact_paths(result):
            artifact_hash = _artifact_digest(artifact_path)
            # Screenshot completion needs a real file, not only the driver saying
            # where it intended to write one.
            if source == "screenshot" and not artifact_hash:
                continue
            identity = artifact_hash or artifact_path
            key = (step_id, source, identity)
            if key in self._evidence:
                continue
            evidence = TaskCompletionEvidence(
                step_id=step_id,
                artifact_uri=artifact_path,
                artifact_hash=artifact_hash,
                effect_confirmed=effect_confirmed,
                opened_paths=opened,
                source=source,
                observed_at=time.time(),
            )
            self._evidence[key] = evidence
            added.append(evidence)
        if opened:
            key = (step_id, "open_request", "|".join(opened))
            if key not in self._evidence:
                evidence = TaskCompletionEvidence(
                    step_id=step_id,
                    artifact_uri="",
                    artifact_hash="",
                    effect_confirmed=effect_confirmed,
                    opened_paths=opened,
                    source="open_request",
                    observed_at=time.time(),
                )
                self._evidence[key] = evidence
                added.append(evidence)
        return tuple(added)

    def ready_for_final_response(self) -> bool:
        """Return true once two real screenshots have each been requested open."""
        screenshots: dict[str, TaskCompletionEvidence] = {}
        opened: set[str] = set()
        for evidence in self._evidence.values():
            opened.update(evidence.opened_paths)
            if evidence.source == "screenshot" and evidence.effect_confirmed and evidence.artifact_uri:
                identity = evidence.artifact_hash or evidence.artifact_uri
                screenshots[identity] = evidence
        if len(screenshots) < 2:
            return False
        screenshot_paths = {evidence.artifact_uri for evidence in screenshots.values()}
        return screenshot_paths.issubset(opened)


class ToolExecutionLedger:
    """Turn-scope idempotency ledger with optional durable backing store."""

    def __init__(self, *, store: Any | None = None) -> None:
        self._records: dict[str, ToolExecutionRecord] = {}
        self._history: dict[str, ToolExecutionRecord] = {}
        self._inflight: dict[str, asyncio.Future[ToolExecutionRecord]] = {}
        self._store = store

    def snapshot(self, *, turn_id: str, invocation: SkillInvocation | None = None) -> tuple[ToolExecutionRecord, ...]:
        """Detach records, retaining repeated checks and explicitly related children."""
        from copy import deepcopy

        return tuple(deepcopy(record) for record in self._history.values()
                     if record.turn_id == turn_id or invocation is not None and record.skill_invocation == invocation)

    def reset(self, *, store: Any | None = None) -> None:
        self._records.clear()
        self._history.clear()
        self._inflight.clear()
        self._store = store

    def reserve(
        self,
        *,
        session_id: str,
        turn_id: str,
        command_id: str,
        tool_call_id: str,
        tool_name: str,
        arguments: Mapping[str, Any] | None,
        policy: ExecutionPolicy,
        skill_invocation: SkillInvocation | None = None,
    ) -> tuple[ToolExecutionRecord, ToolExecutionRecord | None]:
        """Reserve an execution or return the original record for duplicates.

        A settled original whose result reported no side effect does not
        suppress the new call: there is no effect to duplicate, and replaying
        its stale result would hand back an expired observation or a refusal
        the caller may since have addressed. An in-flight original still does.
        """
        key = build_idempotency_key(
            session_id=session_id,
            turn_id=turn_id,
            tool_name=tool_name,
            arguments=arguments,
            policy=policy,
        )
        superseded = False
        if policy != "read_only":
            existing = self._records.get(key) or self._get_durable(session_id, key)
            if existing is not None:
                if not self._settled_without_effect(existing):
                    return existing, existing
                superseded = True
        record = ToolExecutionRecord.create(
            session_id=session_id,
            turn_id=turn_id,
            command_id=command_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            idempotency_key=key,
            arguments=arguments,
            policy=policy,
            skill_invocation=skill_invocation,
        )
        self._records[key] = record
        self._history[record.execution_id] = record
        if policy != "read_only":
            self._inflight[key] = asyncio.get_running_loop().create_future()
        self._reserve_durable(record)
        if superseded:
            # The durable row keeps the key; mark it running again so a restart
            # mid-call cannot read the superseded result as this call's.
            self._complete_durable(record)
        return record, None

    @staticmethod
    def _settled_without_effect(record: ToolExecutionRecord) -> bool:
        return record.status not in {"reserved", "running"} and result_reports_no_effect(
            record.result
        )

    async def wait_for_completion(
        self,
        record: ToolExecutionRecord,
        *,
        timeout_s: float,
    ) -> ToolExecutionRecord:
        """Wait for an in-flight duplicate's original execution to finish."""
        future = self._inflight.get(record.idempotency_key)
        if future is None:
            return self._records.get(record.idempotency_key, record)
        try:
            return await asyncio.wait_for(asyncio.shield(future), timeout=max(1.0, timeout_s))
        except TimeoutError:
            current = self._records.get(record.idempotency_key, record)
            return current.mark_failed(
                {
                    "ok": False,
                    "error": "Original tool execution is still running.",
                    "retryable": True,
                    "already_executed": True,
                    "duplicate_suppressed": True,
                    "counts_as_failure": False,
                    "counts_as_tool_attempt": False,
                    "ui_hidden": True,
                },
                retryable=True,
            )

    def complete(self, record: ToolExecutionRecord, result: Any) -> ToolExecutionRecord:
        # Only typed producer observations carry native authority. An echoed JSON
        # payload or executing model's prose cannot manufacture a measured check.
        if isinstance(result, dict):
            from dataclasses import asdict

            declared = result.get("skill_postconditions", ())
            observations = tuple(item for item in declared if isinstance(item, PostconditionEvidence)) if isinstance(declared, (list, tuple)) else ()
            record = replace(record, postcondition_evidence=observations)
            if observations:
                result = {**result, "skill_postconditions": [asdict(item) for item in observations]}
        retryable = bool(result.get("retryable")) if isinstance(result, dict) else False
        ok = bool(result.get("ok", True)) if isinstance(result, dict) else True
        updated = record.mark_completed(result) if ok else record.mark_failed(result, retryable=retryable)
        self._records[record.idempotency_key] = updated
        self._history[record.execution_id] = updated
        future = self._inflight.pop(record.idempotency_key, None)
        if future is not None and not future.done():
            future.set_result(updated)
        self._complete_durable(updated)
        return updated

    @staticmethod
    def duplicate_result(record: ToolExecutionRecord) -> dict[str, Any]:
        """Return a structured payload for a suppressed duplicate side effect."""
        completed = record.status == "completed"
        payload: dict[str, Any] = {
            "ok": completed,
            "already_executed": True,
            "duplicate_suppressed": True,
            "execution_reused": completed,
            "execution_skipped": not completed,
            "counts_as_failure": False,
            "counts_as_tool_attempt": False,
            "ui_hidden": True,
            "execution_id": record.execution_id,
            "idempotency_key": record.idempotency_key,
            "execution_status": record.status,
            "original_result": record.result,
            "retryable": record.status == "failed_retryable",
        }
        if not completed:
            payload["error"] = "An identical side-effect attempt is already recorded. Review the original result before retrying."
        # Preserve the original attempt's uncertainty verdict: if that failure may
        # already have taken effect, the suppressed duplicate must say so too, or
        # the model loses exactly the warning that told it to verify first.
        original = record.result if isinstance(record.result, Mapping) else {}
        if original.get("side_effect_uncertain"):
            payload["side_effect_uncertain"] = True
            if original.get("retry_guidance"):
                payload["retry_guidance"] = original["retry_guidance"]
        return payload

    def _get_durable(self, session_id: str, key: str) -> ToolExecutionRecord | None:
        if self._store is None or not hasattr(self._store, "get_tool_execution_by_key"):
            return None
        try:
            return self._store.get_tool_execution_by_key(session_id, key)
        except Exception:
            return None

    def _reserve_durable(self, record: ToolExecutionRecord) -> None:
        if self._store is None or not hasattr(self._store, "reserve_tool_execution"):
            return
        try:
            self._store.reserve_tool_execution(record)
        except Exception:
            pass

    def _complete_durable(self, record: ToolExecutionRecord) -> None:
        if self._store is None or not hasattr(self._store, "complete_tool_execution"):
            return
        try:
            self._store.complete_tool_execution(record)
        except Exception:
            pass
