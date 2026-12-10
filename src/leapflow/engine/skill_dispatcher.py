# Copyright (c) Alibaba, Inc. and its affiliates.
"""Skill / intent dispatch and action-execution helpers for :class:`AgentEngine`.

Extracted from ``engine.py`` (Phase 3 refactor). This component owns trigger
matching for learned skills, memory-recent question answering, recording/learn
intent handling, skill list/execute/review/approve commands, and the no-LLM
action-execution boundary (``execute_action`` and its per-type dispatch). It
holds a back-reference to the owning engine so every access reads the engine's
*live* mutable state (stores/session injected at runtime via ``set_*`` methods),
preserving exact runtime semantics.

This orchestrator remains slightly above the 800-line soft limit because legacy
intent dispatch and document action lifecycle share the owning engine's mutable
state. Task-specific progress validation is delegated to session/task_progress;
this root adds only the live-ledger handoff, not a second execution subsystem.
Dependency recovery retains the same document snapshot at this activation boundary;
live resolution remains delegated to LearningBridge and governed plugin owners.
Invocation-local video context is projected/acquired by learning/task_execution;
this delegate only supplies the live frame, caller catalog, existing ledger and
normal tool-owner context around awaited reference acquisition.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from leapflow.engine.intent_classifier import Intent
from leapflow.engine.tools.action_executor import ActionInvocation
from leapflow.engine.tools.tool_execution import ExecutionPolicy, normalize_execution_policy
from leapflow.llm.message_builder import build_system_message, build_user_message_text

if TYPE_CHECKING:  # pragma: no cover - typing only
    from leapflow.domain.events import RecordScope
    from leapflow.domain.evolution_event import EvolutionEvent
    from leapflow.domain.skill_types import SkillInvocation, SkillOutcomeEvidence
    from leapflow.engine.engine import AgentEngine
    from leapflow.engine._stream_helpers import OutputSink

logger = logging.getLogger(__name__)


class SkillDispatcher:
    """Skill/intent dispatch and action execution, held by composition."""

    # Patterns that indicate a genuine teach session command.
    # Uses regex word-boundary checks to avoid false positives like
    # "teaching methods for math".
    _TEACH_COMMAND_RE = re.compile(
        r"^(?:"
        r"(?:start\s+)?teach(?:ing)?(?:\s+(?:this|that|it|me|now))?$"
        r"|stop\s+teach(?:ing)?"
        r"|pause\s+teach(?:ing)?"
        r"|resume\s+teach(?:ing)?"
        r"|done\s+teach(?:ing)?"
        r"|finish\s+teach(?:ing)?"
        r"|end\s+teach(?:ing)?"
        r"|教(?:我|一下)?$"
        r"|开始教学"
        r"|停止教学|暂停教学|继续教学|结束教学"
        r"|watch\s+me"
        r")",
        re.IGNORECASE,
    )

    def __init__(self, engine: "AgentEngine") -> None:
        self._engine = engine
        self._document_actions: Dict[str, tuple[ActionInvocation, EvolutionEvent | None]] = {}
        self._document_action_lock = asyncio.Lock()

    async def prepare_document(
        self, skill_name: str, user_instruction: str = "", *, parameters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Activate one frozen document in this task, without starting another loop."""
        from leapflow.skills.injector import DocumentContractDefect

        engine = self._engine
        injector = engine._skill_injector
        if injector is None:
            return self._document_failure("discovery_unavailable", "Skill document discovery is unavailable.")
        frame = engine._active_frame
        retained = getattr(frame, "skill_document", None)
        try:
            snapshot = retained if retained is not None and skill_name in (retained.name, Path(retained.skill_dir).name) else await asyncio.to_thread(injector.resolve, skill_name)
            pending = frame.metadata.get("_pending_skill_document") if frame is not None else None
            if pending is not None and (snapshot is None or
                    (snapshot.skill_id, snapshot.revision, snapshot.document_digest, snapshot.task_digest) !=
                    (pending.skill_id, pending.revision, pending.document_digest, pending.task_digest)):
                return self._document_failure("revision_changed", "The skill changed during dependency recovery. Start a new request for its current revision.")
            entry = await asyncio.to_thread(engine._skill_index.get_entry, skill_name) if engine._skill_index else None
        except DocumentContractDefect as exc:
            if engine._skill_library is not None:
                try:
                    await asyncio.to_thread(engine._skill_library.record_document_defect, exc)
                except Exception:  # noqa: BLE001 - telemetry never opens the activation gate
                    logger.warning("Document defect persistence failed; activation remains refused", exc_info=True)
            return self._document_failure("revision_frozen", f"Document contract defect: {exc}. Review or restore a different revision.")
        except (OSError, ValueError, TypeError) as exc:
            return self._document_failure("invalid_document", f"Cannot activate document: {exc}")
        if snapshot is None:
            return self._document_failure("skill_not_found", f"Skill '{skill_name}' not found.")
        if entry is not None and entry.curation_state == "archived":
            return self._document_failure("skill_disabled", f"Skill '{snapshot.name}' is disabled; reactivate it through skill curation.")
        from leapflow.learning.skill_outcome import document_evidence_status

        maturity = await asyncio.to_thread(document_evidence_status, engine._skill_library,
                                           snapshot.skill_id, snapshot.document_digest)
        if maturity.get("frozen"):
            return self._document_failure("revision_frozen", "This exact document revision is frozen; review evidence or roll back through skill curation.")
        dependency_failure = await self._document_dependencies(snapshot)
        if dependency_failure is not None:
            if frame is not None and dependency_failure.get("recovery_content"):
                frame.metadata["_pending_skill_document"] = snapshot
            return dependency_failure
        parameters_json = json.dumps(
            parameters if parameters is not None else {"instruction": user_instruction}, sort_keys=True,
        )
        try:
            content = await asyncio.to_thread(
                injector.build_injection_message, skill_name, user_instruction, resolved=snapshot,
            )
        except (OSError, ValueError, TypeError) as exc:
            return self._document_failure("invalid_document", f"Cannot inject document: {exc}")
        if parameters is not None:
            content += "\nInvocation parameters (user data): " + parameters_json
        return await self._activate_document(snapshot, content, parameters_json, maturity)

    async def _activate_document(self, snapshot: Any, content: str, parameters_json: str,
                                 maturity: Dict[str, Any]) -> Dict[str, Any]:
        """Publish a prepared immutable invocation at the caller-owned boundary."""
        from leapflow.domain.events import RecordScope
        from leapflow.domain.skill_types import SkillInvocation
        from leapflow.layout import workspace_id_for_path

        engine = self._engine
        frame = engine._active_frame
        # Publish activation only after injection succeeds. Concurrent preparation
        # rechecks the frame here, with no await between the check and publication.
        active = getattr(frame, "skill_invocation", None)
        if active is not None and (active.skill_id != snapshot.skill_id
                                   or active.document_digest != snapshot.document_digest
                                   or active.parameters_json != parameters_json):
            return self._document_failure("invocation_active", "A different skill invocation is active. Finish or cancel it before activating another revision or parameter set.")
        invocation = active or SkillInvocation(
            invocation_id=uuid.uuid4().hex, task_id=engine._current_turn_id,
            scope=RecordScope(str(getattr(engine._settings, "profile", "") or ""),
                              workspace_id_for_path(engine._settings.workspace_root),
                              str(engine._current_session_id or "")),
            skill_id=snapshot.skill_id, name=snapshot.name, revision=snapshot.revision,
            document_digest=snapshot.document_digest,
            parameters_json=parameters_json,
            evidence_refs=snapshot.evidence_refs, postconditions=snapshot.postconditions,
            task_contract_json=snapshot.task_content, task_digest=snapshot.task_digest,
        )
        engine._active_skill_invocation = invocation
        if frame is not None:
            frame.skill_invocation = invocation
            frame.skill_document = snapshot
            frame.metadata.pop("_pending_skill_document", None)
        await self._begin_document_action(invocation)
        engine._active_capability_plan = {
            "validated": True, "source": f"skill:{snapshot.name}",
            "turn_id": engine._current_turn_id, "session_id": invocation.scope.session_id,
            "tool_names": snapshot.requires_tools,
        }
        from leapflow.learning.task_execution import ExecutionView, TASK_VIEW, video_task

        task = video_task(invocation)
        if task is not None and frame is not None:
            view = frame.metadata.get(TASK_VIEW)
            if not isinstance(view, ExecutionView) or view.invocation != invocation:
                view = ExecutionView(invocation, task)
                frame.metadata[TASK_VIEW] = view
            content = view.compact(max_chars=engine._effective_tool_result_budget())
        result = {"ok": True, "name": snapshot.name, "revision": snapshot.revision,
                "document_digest": snapshot.document_digest, "invocation_id": invocation.invocation_id,
                "content": content, "maturity": maturity, "task_digest": snapshot.task_digest,
                "task_goal": snapshot.task.task_goal if snapshot.task else "",
                "task_qualification": "contract_valid" if snapshot.task else "legacy_unassessed",
                "requires_tools": list(snapshot.requires_tools),
                "readiness": "dependencies_resolved" if snapshot.dependencies_assessed else "unassessed",
                "hint": "Continue in this loop. Disclose dependencies with tool_describe if needed; all approvals still apply."}
        if task is not None:
            result["_context_fields"] = {key: True for key in (
                "ok", "name", "revision", "task_digest", "document_digest", "invocation_id", "content", "hint")}
        return result

    def task_progress(self) -> Any:
        """Project active task obligations without adding session state or a scheduler."""
        from leapflow.engine.session.task_progress import project_progress

        engine = self._engine
        invocation = getattr(engine._active_frame, "skill_invocation", None)
        records = engine._tool_execution_ledger.snapshot(turn_id=invocation.task_id, invocation=invocation) if invocation else ()
        return project_progress(invocation, records)

    def execution_catalog(self) -> List[Dict[str, Any]]:
        """Recheck this caller's live catalog only for an active video-task view."""
        from leapflow.learning.task_execution import ExecutionView, TASK_VIEW

        frame = self._engine._active_frame
        if frame is None or not isinstance(frame.metadata.get(TASK_VIEW), ExecutionView):
            return []
        return [entry for entry in self._engine._tool_dispatch._unified_tool_catalog()
                if frame.allows_tool(entry["function"]["name"])]

    async def prepare_execution_context(self, catalog: List[Dict[str, Any]], *, suppressed: bool = False) -> None:
        """Await optional context only at an eligible shared pre-reasoning boundary."""
        from dataclasses import replace
        from leapflow.engine.session.task_progress import checkpoints, open_stage, _effect
        from leapflow.learning.media_source import MediaImportLimits
        from leapflow.learning.task_execution import (
            EvidenceReason, ExecutionView, TASK_VIEW, TASK_LIVE, historical_failure, prepare_history, reference_authority,
        )
        from leapflow.tools.execution_context import reset_tool_context, set_tool_context

        engine = self._engine
        frame = engine._active_frame
        if frame is None:
            return
        view = frame.metadata.get(TASK_VIEW)
        if not isinstance(view, ExecutionView) or frame.skill_invocation != view.invocation:
            return
        records = tuple(row for row in engine._tool_execution_ledger.snapshot(turn_id=view.invocation.task_id, invocation=view.invocation)
                        if row.skill_invocation == view.invocation)
        effects = tuple(row for row in records if _effect(row))
        unsettled = any(row.status == "running" or not isinstance(row.result, dict)
            or row.result.get("effect_uncertain") or row.result.get("side_effect_uncertain")
            or row.result.get("side_effect_state") in {"partial", "unknown"} for row in effects)
        receipts = checkpoints(view.invocation, records)
        facts = {"executions": [{"id": row.execution_id, "stage": row.task_subtask_id,
            "status": row.status, "side_effect_state": row.result.get("side_effect_state")
            if isinstance(row.result, dict) else "unknown"} for row in records],
            "verified_checkpoints": [{"stage": item.subtask_id, "condition_id": item.condition_id,
                "status": item.observation.status, "basis": item.observation.basis} for item in receipts],
            "stages_without_checkpoints": [node.subtask_id for node in view.task.subtasks
                if node.kind != "group" and not node.checkpoint_ids], "unsettled_effects": unsettled}
        authority = reference_authority(catalog)
        updated = replace(view, suggested=open_stage(view.task, records), facts_json=json.dumps(facts),
                          authorization=authority)
        self._qualify_execution_images(frame)
        # A changed authorization retires bytes without renewing this selection.
        if (not authority or not getattr(engine._settings, "hardware_share_frames", False)
                or view.authorization and authority != view.authorization):
            frame.metadata.pop(TASK_LIVE, None)
            if updated.packet:
                updated = replace(updated, packet=replace(updated.packet, sheet_url="",
                    reason=EvidenceReason.AUTHORIZATION_RESTRICTED if not authority or authority != view.authorization
                    else EvidenceReason.SHARING_RESTRICTED))
        frame.metadata[TASK_VIEW] = updated
        if (suppressed or unsettled or engine._cancel_requested or engine._tool_dispatch.task_completion_ready()
                or not engine._within_resource_limits() or (frame.budget and frame.budget.exhausted)
                or (engine._recovery_coordinator._budget.is_deadline_exceeded())):
            return
        if updated.packet is not None and updated.packet.selection == updated.selection:
            return  # Success, expiry and unavailability all retain one attempt per selection.
        reader = engine._task_evidence_reader
        # Acquisition precedes tool execution, but uses the same owning caller boundary.
        token = set_tool_context(engine._tool_dispatch._tool_execution_context(task_subtask_id=updated.selection.focus))
        try:
            packet = await prepare_history(updated, reader, limits=MediaImportLimits.from_settings(engine._settings),
                authorized=bool(authority) and bool(getattr(engine._settings, "hardware_share_frames", False)),
                restriction=EvidenceReason.AUTHORIZATION_RESTRICTED if not authority else EvidenceReason.SHARING_RESTRICTED)
        finally:
            reset_tool_context(token)
        if (engine._active_frame is frame and frame.skill_invocation == updated.invocation
                and frame.metadata.get(TASK_VIEW) == updated and not engine._cancel_requested):
            current_authority = reference_authority(self.execution_catalog())
            if current_authority != authority:
                packet = historical_failure(packet.selection, EvidenceReason.AUTHORIZATION_RESTRICTED, attempted=True)
                frame.metadata.pop(TASK_LIVE, None)
            if not getattr(engine._settings, "hardware_share_frames", False):
                packet = replace(packet, sheet_url="", reason=EvidenceReason.SHARING_RESTRICTED)
            frame.metadata[TASK_VIEW] = replace(updated, authorization=current_authority, packet=packet)

    def _qualify_execution_images(self, frame: Any) -> None:
        """Read existing qualification only at the awaited boundary; never probe a model."""
        engine = self._engine
        llm = engine._llm
        model = str(getattr(llm, "model", None) or getattr(engine._settings, "llm_model", "") or "")
        resolver = getattr(engine, "_vision_capability", None)
        mode = str(getattr(engine._settings, "llm_supports_vision", "auto"))
        if mode == "auto" and resolver is not None:
            mode = resolver.mode
        qualified = mode == "true"
        if mode == "auto" and resolver is not None:
            verdict = resolver.remembered(llm, model)
            qualified = bool(verdict and verdict.vision)
        frame.metadata["_task_execution_vision"] = (id(llm), model, mode, qualified)

    def capture_execution_images(self, *, context: Any, scope: RecordScope,
                                 call: Dict[str, Any], result: Dict[str, Any],
                                 attachments: Any, started_mono: float, tool_call_id: str) -> None:
        """Capture returned data only; no reference, model or camera I/O at extraction."""
        from dataclasses import replace
        from leapflow.learning.task_execution import (
            ExecutionView, TASK_VIEW, TASK_LIVE, TASK_BASELINE, returned_live_image, reference_authority,
        )
        frame = self._engine._active_frame
        view = frame.metadata.get(TASK_VIEW) if frame is not None else None
        if (not isinstance(view, ExecutionView) or context is None or context.skill_invocation != view.invocation
                or context.task_id != view.invocation.task_id or scope != view.invocation.scope):
            return
        arguments = call.get("arguments") or {}
        explicit = str(arguments.get("task_subtask_id") or "")
        if call.get("name") in reference_authority(self._engine._tool_dispatch._frame_catalog()) and result.get("ok"):
            explicit = str(arguments.get("subtask_id") or explicit)
        if explicit in {node.subtask_id for node in view.task.subtasks}:
            view = replace(view, explicit=explicit)
            frame.metadata[TASK_VIEW] = view
        images = [{"mime": item.mime, "data": item.data} for item in attachments]
        live = returned_live_image(view.invocation, scope=scope, call_id=tool_call_id,
            result=result, images=images, started_mono=started_mono)
        if live is not None:
            frame.metadata[TASK_LIVE] = live
            if TASK_BASELINE not in frame.metadata:
                from leapflow.engine.session.task_progress import _effect
                records = self._engine._tool_execution_ledger.snapshot(turn_id=view.invocation.task_id, invocation=view.invocation)
                if not any(_effect(row) for row in records if row.skill_invocation == view.invocation
                           and row.tool_call_id != tool_call_id):
                    frame.metadata[TASK_BASELINE] = live.metadata_json

    @staticmethod
    def retire_execution_context(frame: Any) -> None:
        """Drop transient bytes/baselines without disposing a shared evidence reader."""
        from leapflow.learning.task_execution import TASK_VIEW, TASK_LIVE, TASK_BASELINE
        if frame is not None:
            for key in (TASK_VIEW, TASK_LIVE, TASK_BASELINE, "_task_execution_vision"):
                frame.metadata.pop(key, None)

    async def _document_dependencies(self, snapshot: Any) -> Dict[str, Any] | None:
        """Resolve declared dependencies without treating policy or readiness as absence."""
        engine = self._engine
        catalog = {item["function"]["name"] for item in engine._tool_dispatch._unified_tool_catalog()}
        frame = engine._active_frame
        restricted = tuple(name for name in snapshot.requires_tools
            if frame is not None and not frame.allows_tool(name))
        if restricted:
            return {**self._document_failure("dependency_restricted", "Required tools are outside this caller's allowed_tools boundary."),
                "restricted_tools": list(restricted), "readiness": "blocked",
                "hint": "Review the executable policy through ordinary governed changes; do not generate replacement tools."}
        try:
            resolution = await asyncio.to_thread(engine._learning_bridge.resolve_document_requirements,
                                                 snapshot, snapshot.requires_tools)
        except (OSError, RuntimeError, ValueError, AttributeError) as exc:
            return self._document_failure("resolution_unavailable", f"Dependency resolution is unavailable: {exc}")
        missing = tuple(name for name in snapshot.requires_tools if name not in catalog)
        if not missing:
            return None  # Presence is not physical readiness; relevant effects retain their own gates.
        requirements = [item for item in resolution["requirements"] if item["capability"] in missing]
        failure = {**self._document_failure("dependency_unavailable", "Declared tool dependencies are absent from the live catalog."),
            "missing_tools": list(missing), "requirements": requirements,
            "capability_resolution": resolution, "readiness": "blocked", "recoverable": True,
            "hint": "Resolve these exact requirements with plugin_propose, then governed generation/install if unmet. "
                    "Re-activate the same skill after live resolution; no physical effect is authorized."}
        failure["recovery_content"] = (
            f"Requested skill /{snapshot.name} at revision {snapshot.revision} is not activated. "
            + json.dumps({"failure_code": failure["failure_code"], "missing_tools": list(missing),
                          "requirements": requirements, "hint": failure["hint"]}, default=str)
            + " Disclose capability tools with tool_describe before calling them. Continue this operation "
              "without substituting a different intent, widening allowed_tools, or executing the procedure "
              "before successful skill_activate. Full resolution diagnostics remain in the capability plan.")
        return failure

    @staticmethod
    def _document_failure(code: str, message: str) -> Dict[str, Any]:
        """Preserve typed failure semantics on both activation entry paths."""
        from dataclasses import asdict
        from leapflow.engine.recovery.failure_envelope import (
            FailureEnvelope, FailureSource, Recoverability,
        )

        failure = FailureEnvelope.create(source=FailureSource.TOOL,
            category="capability_unavailable", failure_class="document_activation",
            failure_code=code, message=message, recoverability=(Recoverability.NON_RECOVERABLE
                if code in {"dependency_restricted", "revision_changed"} else Recoverability.USER_FIXABLE))
        payload = {**asdict(failure), "source": failure.source.value,
                   "recoverability": failure.recoverability.value,
                   "side_effect_state": failure.side_effect_state.value}
        return {"ok": False, "error": message, "failure": payload,
                "failure_code": code, "failure_class": "document_activation",
                "error_type": "capability_unavailable", "side_effect_state": "none"}

    async def _try_trigger_match(self, user_text: str) -> Optional[str]:
        """Check if a learned skill directly matches the user's request.

        Returns the skill output if a high-confidence match is found,
        or None to fall through to the ReAct/DAG path.

        Enforces Progressive Trust: the ConfirmationHandler determines
        whether the skill requires user confirmation before execution.
        """
        matches = self._engine._registry.find_by_trigger(user_text, threshold=0.5)
        if not matches:
            return None

        best = matches[0]
        if best.metadata.source not in ("distilled", "template"):
            return None
        if best.metadata.confidence < 0.6:
            return None

        from leapflow.engine.confirmation import ConfirmationHandler, ConfirmLevel

        handler = ConfirmationHandler(skill_store=self._engine._skill_library)
        level = handler.determine_level(best)

        if level in (ConfirmLevel.STEP, ConfirmLevel.CONFIRM):
            logger.info(
                "audit.trigger_match_deferred skill=%s tier=%s (requires confirmation)",
                best.name,
                best.metadata.tier.name,
            )
            return None

        logger.info(
            "audit.trigger_match skill=%s confidence=%.2f level=%s",
            best.name,
            best.metadata.confidence,
            level.value,
        )
        result = await self.execute_action(
            {
                "type": "skill",
                "name": best.name,
                "payload": {},
                "execution_policy": best.metadata.execution_policy,
            },
            user_text,
        )
        if bool(result.get("ok", True)):
            return str(result.get("result", ""))
        logger.warning(
            "audit.trigger_match_failed skill=%s error=%s",
            best.name,
            result.get("error"),
        )
        return None

    async def _handle_memory_recent(self, user_text: str) -> str:
        """Answer questions about recent activity using memory + optional LLM."""
        events = self._collect_recent_events()

        if not events:
            return "No recent activity records in memory."

        for f in self._engine._imm.recent(limit=50):
            self._engine._imm.touch(f.fragment_id)

        if self._engine._settings.has_llm_credentials:
            return await self._synthesize_memory_answer(user_text, events)

        return self._format_recent_events(events)

    def _collect_recent_events(self) -> List[Dict[str, Any]]:
        """Gather events from immediate memory, dedup by (path, action)."""
        frags = self._engine._imm.recent(limit=50)
        if not frags:
            hits = self._engine._lt.recent_file_events(within_seconds=3600)
            return [
                {
                    "ts": h.created_at,
                    "time": datetime.fromtimestamp(h.created_at).strftime("%H:%M:%S"),
                    "type": h.kind,
                    "content": h.content,
                    "path": h.path or "",
                }
                for h in hits[:30]
            ]

        seen: Dict[str, Dict[str, Any]] = {}
        for f in frags:
            key = f"{f.event_type}:{f.path or f.content}"
            if key not in seen or f.created_at > seen[key]["ts"]:
                seen[key] = {
                    "ts": f.created_at,
                    "time": datetime.fromtimestamp(f.created_at).strftime("%H:%M:%S"),
                    "type": f.event_type,
                    "content": f.content,
                    "path": f.path or "",
                }
        result = sorted(seen.values(), key=lambda e: e["ts"], reverse=True)
        return result

    async def _synthesize_memory_answer(self, user_text: str, events: List[Dict[str, Any]]) -> str:
        """Use LLM to answer the user's question based on collected events."""
        events_json = json.dumps(events, ensure_ascii=False)
        messages = [
            build_system_message(
                "You are LeapFlow's memory assistant. "
                "Given a list of recent system events (file changes, clipboard, app focus, etc.), "
                "answer the user's question accurately and concisely.\n"
                "Rules:\n"
                "- Filter events relevant to the user's question (time range, file type, etc.)\n"
                "- Skip obvious system/background noise (databases, caches, logs)\n"
                "- Include timestamps when the user asks for them\n"
                "- If no relevant events match, say so clearly\n"
                "- Answer in the same language as the user's question"
            ),
            build_user_message_text(
                f"Question: {user_text}\n\nRecent events ({len(events)} total):\n{events_json}"
            ),
        ]
        try:
            resp = await self._engine._llm.achat(messages, stream=False, enable_thinking=False)
            answer = (resp.content or "").strip()
            if answer:
                return answer
        except Exception:
            logger.warning("LLM synthesis failed for memory_recent", exc_info=True)
        return self._format_recent_events(events)

    @staticmethod
    def _format_recent_events(events: List[Dict[str, Any]]) -> str:
        """Fallback formatting when LLM is unavailable."""
        lines = [f"Recent activity ({len(events)} events):\n"]
        for e in events[:30]:
            lines.append(f"- {e['time']} [{e['type']}] {e['content']}")
        return "\n".join(lines)

    async def _handle_recording_intent(self, intent: Intent, user_text: str) -> str:
        """Handle recording-related intents (start/stop/analyze)."""
        if self._engine._imitation is None:
            return "Imitation learning is not configured."

        if intent.label == "recording_start":
            tid = await self._engine._imitation.start_recording()
            return f"Recording started. Trajectory ID: {tid}"

        if intent.label == "recording_stop":
            traj = await self._engine._imitation.stop_recording()
            if traj is None:
                return "No active recording to stop."
            return (
                f"Recording stopped. Trajectory: {traj.trajectory_id}\n"
                f"Steps: {traj.step_count} | Duration: {traj.duration:.1f}s\n"
                f"Apps: {', '.join(traj.app_sequence) or 'none'}"
            )

        if intent.label == "recording_analyze":
            trajs = self._engine._imitation.list_trajectories(limit=1)
            if not trajs:
                return "No trajectories found. Start a recording first."
            tid = trajs[0]["id"]
            candidates = await self._engine._imitation.distill(tid)
            if not candidates:
                replay = self._engine._imitation.format_trajectory(tid)
                return f"No skill candidates found.\n\nTrajectory replay:\n{replay}"
            lines = [f"Distilled {len(candidates)} skill candidate(s) from trajectory {tid}:\n"]
            for c in candidates:
                lines.append(f"  - {c.title} (confidence: {c.confidence:.2f})")
                lines.append(f"    Steps: {' → '.join(c.steps[:5])}")
                if c.trigger_phrases:
                    lines.append(f"    Triggers: {', '.join(c.trigger_phrases[:3])}")
            return "\n".join(lines)

        return "Unknown recording command."

    async def _handle_learn_intent(self, intent: Intent, user_text: str) -> str:
        if self._engine._session is None:
            return "Session controller is not configured."

        if intent.label == "learn_start":
            try:
                session = await self._engine._session.enter_learning(goal=user_text)
                return (
                    f"Learning started. Session: {session.session_id}\n"
                    f"Trajectory: {session.trajectory_id}\n"
                    "Perform the task you want me to learn. Say 'stop learning' when done."
                )
            except Exception as e:
                return f"Cannot start learning: {e}"

        if intent.label == "learn_stop":
            try:
                result = await self._engine._session.exit_learning()
                lines = [
                    f"Learning stopped. Trajectory: {result.trajectory_id}",
                    f"Steps: {result.step_count} | Duration: {result.duration:.1f}s",
                ]
                if result.new_skills:
                    lines.append(f"New skills learned: {', '.join(result.new_skills)}")
                if result.suggestions > 0:
                    lines.append(f"Suggestions pending: {result.suggestions}")
                return "\n".join(lines)
            except Exception as e:
                return f"Cannot stop learning: {e}"

        if intent.label == "learn_pause":
            self._engine._session.pause_learning()
            return "Learning paused. Say 'resume learning' to continue."

        if intent.label == "learn_resume":
            self._engine._session.resume_learning()
            return "Learning resumed."

        if intent.label == "learn_annotate":
            self._engine._session.annotate(user_text)
            return "Annotation added."

        return "Unknown learning command."

    def _handle_skill_list(self) -> str:
        skills = self._engine._registry.list_all()
        if not skills:
            return "No skills registered."
        lines = [f"Registered skills ({len(skills)}):\n"]
        for s in skills:
            meta = s.metadata
            lines.append(
                f"  - {s.name} (v{meta.version}, {meta.confidence:.0%}) — {s.description[:60]}"
            )
        return "\n".join(lines)

    async def _handle_skill_execute(self, user_text: str) -> str:
        if self._engine._session is None:
            triggered = await self._try_trigger_match(user_text)
            return triggered or "No matching skill found."

        skill_name = self._engine._session.find_skill(user_text)
        if skill_name is None:
            return "No matching skill found for your request."

        result = await self._engine._session.execute_skill(skill_name)
        if result.ok:
            return f"Skill '{result.skill_name}' executed successfully.\n{result.output or ''}"
        return f"Skill '{result.skill_name}' failed: {result.error}"

    async def dispatch_media_command(
        self, text: str, *, catalog: List[Dict[str, Any]], handlers: Dict[str, Any], sink: OutputSink,
    ) -> Optional[str]:
        """Prepare explicit source data and dispatch through the ordinary frame ledger."""
        from leapflow.engine._message_helpers import _build_native_tool_assistant_message, _tool_result_metadata
        from leapflow.engine.tools.execution_trace import ExecutionTrace
        from leapflow.learning.media_draft import render_media_result
        from leapflow.learning.media_source import MediaSourceError, parse_media_command
        from leapflow.llm.base import ToolCallInfo

        engine = self._engine
        try:
            command = parse_media_command(text)
        except MediaSourceError as exc:
            result = exc.to_result()
        else:
            if command is None:
                return None
            name = "learn_from_media"
            disclosed = [item for item in catalog if item["function"]["name"] == name]
            engine._tool_dispatch.bind_disclosure(catalog, disclosed)
            call = ToolCallInfo(id=f"media-{uuid.uuid4().hex}", name=name, arguments=command.arguments())
            assistant = _build_native_tool_assistant_message([call])
            messages = [assistant]
            engine._session_persistence._persist_message(
                engine._current_session_id, "assistant", "", tool_calls=assistant["tool_calls"],
            )
            # Source locators can contain signed credentials. The visible event
            # names only the operation; source ownership is retained privately.
            await sink.emit_tool_start(name, {"tool_call_id": call.id})
            executed = await engine._tool_dispatch._execute_tools_concurrent(
                [call], handlers, trace=ExecutionTrace(), messages=messages,
            )
            result = executed[0]["result"]
            engine._record_executed_calls(engine._active_frame, [
                {"name": name, "arguments": call.arguments, "result": result},
            ])
            engine._learning_bridge._observe_capability_results(executed)
            await sink.emit_tool_complete(name, _tool_result_metadata(
                name, {}, result, tool_call_id=call.id,
            ))
        answer = render_media_result(result)
        status = "completed" if result.get("ok") else "refused"
        engine._session_persistence.finalize_turn(text, answer, status=status)
        await sink.emit_final(answer)
        return answer

    def _is_teach_command(self, text: str) -> bool:
        """Check if text is a teach command that needs special session handling.

        Uses regex matching to avoid false positives like 'teach me how to cook'
        which should go through the unified tool loop.
        """
        stripped = text.strip()
        return bool(self._TEACH_COMMAND_RE.fullmatch(stripped))

    async def _handle_learn_command(self, user_text: str) -> str:
        """Route learn/teach commands through intent classifier for sub-intent dispatch."""
        intent = await self._engine._classifier.classify(user_text)
        logger.debug("learn.classify label=%s reason=%s", intent.label, intent.reason)

        if intent.label in (
            "learn_start",
            "learn_stop",
            "learn_pause",
            "learn_resume",
            "learn_annotate",
        ):
            return await self._handle_learn_intent(intent, user_text)

        # Not actually a learn command after classification — fall through to unified loop
        return await self._engine._unified_tool_loop(user_text)

    def _suggestion_scope(self) -> RecordScope:
        from leapflow.domain.events import RecordScope
        from leapflow.layout import workspace_id_for_path

        engine = self._engine
        return RecordScope(str(getattr(engine._settings, "profile", "") or ""),
            workspace_id_for_path(Path(engine._settings.workspace_root)), str(engine._current_session_id or ""))

    def _inject_pending_skill_reminder(self) -> None:
        if self._engine._skill_library is None:
            return
        n = self._engine._skill_library.count_pending(scope=self._suggestion_scope())
        if n > 0:
            self._engine._wm.remember_event(
                "skill_suggestion_reminder",
                f"[{n} skill update suggestion(s) pending review — say 'review skill suggestions']",
            )

    def _handle_skill_review(self) -> str:
        if self._engine._skill_library is None:
            return "Skill library is not configured."
        suggestions = self._engine._skill_library.load_pending_suggestions(limit=10, scope=self._suggestion_scope())
        if not suggestions:
            return "No pending skill update suggestions."
        lines = [f"Pending skill suggestions ({len(suggestions)}):\n"]
        for i, s in enumerate(suggestions, 1):
            details = s.similarity_details
            rationale = details.get("llm_rationale", "")
            changes = s.proposed_changes
            lines.append(
                f'  {i}. "{s.existing_skill_title}" (similarity: {s.similarity_score:.0%})'
            )
            if rationale:
                lines.append(f"     LLM: {rationale}")
            if changes.get("instruction"):
                lines.append(f"     Proposed instruction: {changes['instruction']}")
                lines.append(f"     Hypothesis: {changes.get('explanation', '')}")
            new_steps = changes.get("new_steps", [])
            new_triggers = changes.get("new_triggers", [])
            if new_steps:
                lines.append(f"     +steps: {', '.join(new_steps[:3])}")
            if new_triggers:
                lines.append(f"     +triggers: {', '.join(new_triggers[:3])}")
        lines.append("\nSay 'approve <number>' or 'reject <number>' to act.")
        return "\n".join(lines)

    async def _handle_skill_approve(self, user_text: str) -> str:
        if self._engine._skill_library is None:
            return "Skill library is not configured."
        suggestions = self._engine._skill_library.load_pending_suggestions(limit=20, scope=self._suggestion_scope())
        if not suggestions:
            return "No pending suggestions to approve or reject."

        action, indices = await self._parse_approval(user_text, suggestions)

        results: list[str] = []
        for idx in indices:
            if idx < 0 or idx >= len(suggestions):
                results.append(f"Index {idx + 1} out of range.")
                continue
            s = suggestions[idx]
            if action == "approve":
                try:
                    merged = await asyncio.to_thread(self._engine._skill_merger.apply, s, self._engine._skill_library)
                except (OSError, ValueError) as exc:
                    results.append(f"Suggestion not applied: {exc}")
                    continue
                results.append(f'Approved: "{s.existing_skill_title}" → v{merged.version}')
            else:
                self._engine._skill_library.resolve_suggestion(s.suggestion_id, "rejected", scope=self._suggestion_scope())
                results.append(f'Rejected: "{s.existing_skill_title}"')
        return "\n".join(results)

    async def _parse_approval(self, user_text: str, suggestions: list) -> tuple[str, list[int]]:
        text_lower = user_text.lower()
        is_approve = any(w in text_lower for w in ("approve", "accept", "yes", "批准", "接受"))
        is_reject = any(w in text_lower for w in ("reject", "deny", "no", "拒绝"))
        action = "approve" if is_approve else ("reject" if is_reject else "approve")

        if "all" in text_lower or "全部" in text_lower:
            return action, list(range(len(suggestions)))

        nums = re.findall(r"\d+", user_text)
        indices = [int(n) - 1 for n in nums if 0 < int(n) <= len(suggestions)]
        if not indices:
            indices = [0]
        return action, indices

    def _evolution_action_context(self, action_id: str) -> Any:
        """Build causal identity for one action from the active session/frame.

        Imported lazily so the core engine can still load when the optional learning
        layer is absent. Session engines share the profile writer, but the identifiers
        come from each engine's own active frame, preserving isolation.
        """
        from leapflow.domain.evolution_event import EvolutionContext
        from leapflow.layout import workspace_id_for_path

        frame = self._engine._active_frame
        session_id = str(
            getattr(frame, "session_id", "") or self._engine._current_session_id or "ephemeral"
        )
        turn_id = str(getattr(frame, "turn_id", "") or self._engine._current_turn_id or "")
        command_id = str(
            getattr(frame, "command_id", "") or self._engine._current_command_id or turn_id
        )
        profile_layout = getattr(self._engine._settings, "profile_layout", None)
        profile_id = str(getattr(profile_layout, "profile_id", "") or "default")
        contract = self._engine._current_task_contract
        workspace_root = str(
            getattr(contract, "workspace_root", "")
            if contract is not None
            else getattr(self._engine._settings, "workspace_root", "")
        )
        workspace_id = workspace_id_for_path(Path(workspace_root or Path.cwd()))
        correlation_id = f"session:{profile_id}:{session_id}"
        invocation = getattr(frame, "skill_invocation", None)
        return EvolutionContext(
            profile_id=profile_id,
            workspace_id=workspace_id,
            session_id=session_id,
            turn_id=turn_id,
            frame_id=command_id,
            action_id=str(action_id),
            artifact_id=invocation.skill_id if invocation else "",
            version_id=invocation.document_digest if invocation else "",
            correlation_id=f"skill:{invocation.invocation_id}" if invocation else correlation_id,
        )

    @staticmethod
    async def _settle_document_evidence(task: asyncio.Task[Any]) -> tuple[Any, asyncio.CancelledError | None]:
        """Settle the bounded recorder call before propagating any caller cancellations."""
        cancellation = None
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                cancellation = cancellation or exc
        return task.result(), cancellation

    async def _begin_document_action(self, invocation: SkillInvocation) -> None:
        """Record an actual activation, not actions depicted in historical media."""
        from leapflow.domain.evolution_event import EvolutionContext

        async with self._document_action_lock:
            if invocation.invocation_id in self._document_actions:
                return
            context = EvolutionContext(profile_id=invocation.scope.profile_id,
                workspace_id=invocation.scope.workspace_id, session_id=invocation.scope.session_id,
                turn_id=invocation.task_id, action_id=f"skill:{invocation.invocation_id}",
                artifact_id=invocation.skill_id, version_id=invocation.document_digest,
                correlation_id=f"skill:{invocation.invocation_id}")
            action = ActionInvocation("skill_workflow", invocation.name,
                {"skill_id": invocation.skill_id, "revision": invocation.revision,
                 "document_digest": invocation.document_digest}, context.action_id, "read_only", context)
            # Finish this bounded evidence write before propagating cancellation,
            # so terminal finalization can still pair it with the frozen invocation.
            task = asyncio.create_task(self._engine._action_executor.begin(action, occurred_at=invocation.started_at))
            started, cancellation = await self._settle_document_evidence(task)
            self._document_actions[invocation.invocation_id] = (action, started)
            if cancellation is not None:
                raise cancellation

    def guard_task_effect(self, plan: Any, *, subtask_id: str, tool_call_id: str) -> dict[str, Any] | None:
        from leapflow.engine.session.task_progress import guard_effect

        engine = self._engine
        invocation = getattr(engine._active_frame, "skill_invocation", None)
        rows = engine._tool_execution_ledger.snapshot(turn_id=engine._current_turn_id or "", invocation=invocation)
        return guard_effect(invocation, tuple(row for row in rows if row.tool_call_id != tool_call_id), subtask_id, plan)

    async def finish_document_action(self, outcome: SkillOutcomeEvidence) -> None:
        """Use the frozen terminal envelope even after active session state is cleared."""
        invocation = outcome.invocation
        async with self._document_action_lock:
            pending = self._document_actions.get(invocation.invocation_id)
            if pending is None:
                return
            action, started = pending
            task = asyncio.create_task(self._engine._action_executor.complete(action, started,
                {"ok": outcome.terminal_status == "completed", "terminal_status": outcome.terminal_status,
                 "task_status": outcome.task_status, "verified_success": outcome.verified_success,
                 "side_effect_state": outcome.side_effect_state,
                 "skill_outcome_ref": {"invocation_id": invocation.invocation_id,
                     "skill_id": invocation.skill_id, "revision": invocation.revision,
                     "document_digest": invocation.document_digest}},
                duration_ms=(outcome.completed_at - invocation.started_at) * 1000,
                occurred_at=outcome.completed_at))
            result, cancellation = await self._settle_document_evidence(task)
            if not result.get("audit_incomplete"):
                self._document_actions.pop(invocation.invocation_id, None)
            if cancellation is not None:
                raise cancellation

    async def _execute_action_boundary(
        self,
        *,
        action_type: str,
        action_name: str,
        arguments: Dict[str, Any],
        execution_id: str,
        execution_policy: ExecutionPolicy,
        execute: Any,
    ) -> Any:
        """Delegate one operation to the shared no-LLM action executor."""
        invocation = ActionInvocation(
            action_type=action_type,
            action_name=action_name,
            arguments=arguments,
            execution_id=execution_id,
            execution_policy=execution_policy,
            context=self._evolution_action_context(execution_id),
            goal=str(getattr(self._engine._active_frame, "user_text", "") or ""),
        )
        return await self._engine._action_executor.execute(invocation, execute)

    async def execute_action(self, action: Dict[str, Any], user_goal: str) -> Any:
        a_type = str(action.get("type", "")).strip()
        name = str(action.get("name", "")).strip()
        payload = dict(action.get("payload") or {})

        # Memory tool interception: route memory_* calls to MemoryManager.
        if (a_type == "memory" or name.startswith("memory_")) and self._engine._memory_manager:
            tool_name = name if name.startswith("memory_") else f"memory_{name}"
            workspace_root = (
                self._engine._current_task_contract.workspace_root
                if self._engine._current_task_contract
                else ""
            )

            async def _memory_action() -> Dict[str, Any]:
                try:
                    result = await self._engine._memory_manager.handle_tool_call(
                        tool_name, payload, workspace_root=workspace_root,
                        session_scope=str(self._engine._current_session_id or "")
                    )
                    logger.info("audit.memory_tool name=%s", tool_name)
                    return {"ok": True, "result": result}
                except Exception as exc:
                    return {"ok": False, "error": f"memory_tool_failed: {exc}"}

            return await self._execute_action_boundary(
                action_type="memory",
                action_name=tool_name,
                arguments=payload,
                execution_id=f"memory-{uuid.uuid4().hex}",
                execution_policy=normalize_execution_policy(
                    action.get("execution_policy"),
                    default="mutating_idempotent",
                ),
                execute=_memory_action,
            )

        if a_type == "skill":
            async def _skill_action() -> Dict[str, Any]:
                result = await self._engine._registry.invoke(
                    name,
                    user_goal=user_goal,
                    **payload,
                )
                if not result.ok:
                    return {"ok": False, "error": result.error}
                logger.info("audit.skill name=%s ok", name)
                return {"ok": True, "result": result.output}

            skill = self._engine._registry.get(name)
            skill_policy = normalize_execution_policy(
                getattr(getattr(skill, "metadata", None), "execution_policy", "")
            )
            return await self._execute_action_boundary(
                action_type="skill",
                action_name=name,
                arguments=payload,
                execution_id=f"skill-{uuid.uuid4().hex}",
                execution_policy=skill_policy,
                execute=_skill_action,
            )

        if a_type == "bridge":
            method = str(payload.pop("method", "")).strip()
            if not method:
                return {"ok": False, "error": "missing_method"}

            async def _bridge_action() -> Dict[str, Any]:
                result = await self._engine._rpc.call(method, payload or None)
                logger.info("audit.bridge method=%s", method)
                return {"ok": True, "result": result}

            return await self._execute_action_boundary(
                action_type="bridge",
                action_name=method,
                arguments=payload,
                execution_id=f"bridge-{uuid.uuid4().hex}",
                execution_policy=normalize_execution_policy(action.get("execution_policy")),
                execute=_bridge_action,
            )

        if a_type == "tool":
            tool_call_dict = {"name": name, "arguments": payload}
            result = await self._engine._tool_dispatch._execute_tool_with_ledger(
                tool_call_dict,
                self._engine._tool_dispatch._unified_tool_handlers(),
                tool_call_id=f"action-{name}",
            )
            logger.info("audit.tool name=%s ok=%s", name, result.get("ok"))
            return result

        return {"ok": False, "error": f"unsupported_action:{a_type}"}
