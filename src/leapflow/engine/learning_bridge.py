# Copyright (c) Alibaba, Inc. and its affiliates.
"""Learning/observation bridge helpers for :class:`AgentEngine`.

Extracted from ``engine.py`` (Phase 3 refactor). This component owns the
post-turn review, episode persistence, world-model / experience-store bridging,
learning event emission (chat interactions, episodes, execution traces),
semantic tool-focus recording, and the observe-only capability / co-evolution
outcome recording. It holds a back-reference to the owning engine so every
access reads the engine's *live* mutable state (stores injected at runtime via
``set_*`` methods), preserving exact runtime semantics.

This delegate remains slightly above the 800-line soft limit because durable
learning causality and live requirement resolution share the owning engine's
injected stores and caller scope. Request-local primary selection is a thin
adapter at its existing inference boundary, not another execution loop.
Domain comparison, capability planning and
mutation remain in their existing learning/plugin owners; this bridge only
composes those owners and records their outcomes, without another state store.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging

from leapflow.engine.agent_loop import TurnOutcome
from leapflow.engine.tools.tool_execution import result_tier
import time
from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, List

from leapflow.engine.session.session import SessionMode
from leapflow.engine.context.context_focus import ContextPlane
from leapflow.engine.tools.execution_trace import ExecutionMode, ExecutionTrace
from leapflow.engine.turn_usage import build_adaptive_learning_signal
from leapflow.engine._tool_helpers import _default_tool_registry
from leapflow.memory.nudge import MemoryNudgePolicy, MemoryNudgeTriggered

if TYPE_CHECKING:  # pragma: no cover - typing only
    from leapflow.engine.engine import AgentEngine

logger = logging.getLogger(__name__)


class LearningBridge:
    """Learning-signal emission and observation bridge, held by composition."""

    # Deprecated fallback: name-based context_plane inference.
    # Tools should declare context_plane via x_leapflow metadata in their spec.
    _EVIDENCE_TOOL_NAMES: frozenset[str] = frozenset(
        {"file_read", "web_fetch", "code_search", "text_search", "memory_search"}
    )

    def __init__(self, engine: "AgentEngine") -> None:
        self._engine = engine
        self._nudge_policy = MemoryNudgePolicy()
        self._episode_lock = asyncio.Lock()
        self._last_turn_end: float = time.monotonic()

    def _emit_chat_event(self, sub_action: str, payload: Dict[str, Any]) -> None:
        """Emit a chat interaction event for trajectory recording during LEARNING.

        Only fires when the session is in LEARNING mode and an EventBus is available.
        The recorder's state machine ensures these events are only persisted as
        trajectory steps when recording is active.
        """
        if self._engine._event_bus is None:
            return
        if self._engine._session is None or self._engine._session.mode != SessionMode.LEARNING:
            return
        from leapflow.domain.events import SystemEvent

        event = SystemEvent(
            event_type="chat.interaction",
            source="leapflow.engine",
            payload={"action": sub_action, **payload},
            timestamp=time.time(),
        )
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(
                self._engine._event_bus.handle_event(
                    event.event_type,
                    event.payload,
                )
            )
        except RuntimeError:
            pass

    def _record_tool_focus(
        self,
        tool_name: str,
        arguments: Dict[str, Any] | None,
        result: Any,
    ) -> None:
        """Record semantic focus/control-plane state from a completed tool."""
        try:
            self._engine._focus_state.record_tool_result(
                tool_name,
                arguments or {},
                result,
                turn_id=self._engine._focus_turn_id(),
            )
        except (TypeError, ValueError, RuntimeError):
            logger.debug("semantic focus update failed for tool %s", tool_name, exc_info=True)

    def _tool_focus_metadata(
        self,
        tool_name: str,
        arguments: Dict[str, Any] | None,
        result: Any,
    ) -> Dict[str, Any]:
        """Return compact metadata describing a tool result's context plane."""
        name = str(tool_name or "").removeprefix("gp_")

        # Primary path: check tool manifest metadata (declarative)
        spec = _default_tool_registry().specs.get(name)
        if spec is not None:
            declared_plane = getattr(spec, "context_plane", None)
            if declared_plane:
                return {"context_plane": declared_plane}

        # Deprecated fallback: name-based inference (to be removed once all tools declare metadata)
        if name.startswith("config_"):
            logger.debug(
                "context_plane inferred from prefix for %s "
                "(deprecated; declare x_leapflow.context_plane)",
                name,
            )
            metadata: Dict[str, Any] = {"context_plane": ContextPlane.CONTROL_PLANE.value}
            if isinstance(result, dict):
                key = str(result.get("key") or (arguments or {}).get("key") or "")
                if key:
                    metadata["control_event_key"] = key
            return metadata
        if name in self._EVIDENCE_TOOL_NAMES:
            logger.debug(
                "context_plane inferred from name set for %s "
                "(deprecated; declare x_leapflow.context_plane)",
                name,
            )
            return {"context_plane": ContextPlane.TOOL_EVIDENCE.value}
        return {}

    async def _maybe_nudge(self, messages: List[Dict[str, Any]]) -> None:
        """Check the nudge policy and emit a *MemoryNudgeTriggered* event if due.

        Called from ``_post_turn_review`` so it piggybacks on the existing
        post-turn background task without adding a new scheduling path.
        The nudge is advisory: listeners decide whether to act.
        """
        try:
            turn_count = getattr(self._engine, "_turn_count", 0) or 0
            idle_seconds = time.monotonic() - self._last_turn_end

            if not self._nudge_policy.should_nudge(turn_count, idle_seconds):
                return

            if self._engine._event_bus is None:
                return

            topics = self._nudge_policy.extract_topics(messages)
            session_id = str(
                getattr(self._engine, "_current_session_id", "") or ""
            )
            event = MemoryNudgeTriggered(
                session_id=session_id,
                turn_count=turn_count,
                suggested_topics=tuple(topics),
            )

            await self._engine._event_bus.handle_event(
                "memory.nudge_triggered",
                {
                    "session_id": event.session_id,
                    "turn_count": event.turn_count,
                    "suggested_topics": list(event.suggested_topics),
                },
            )

            self._nudge_policy.record_nudge(turn_count)
            logger.debug(
                "memory nudge fired: turn=%d topics=%s",
                turn_count,
                topics,
            )
        except Exception:
            logger.debug("memory nudge check failed", exc_info=True)

    async def persist_skill_outcome(self, outcome: TurnOutcome) -> None:
        """An append-once terminal projection, independent of review capacity/model DI."""
        library = self._engine._skill_library
        if outcome.skill_outcome is None:
            return
        if library is not None:
            try:
                await asyncio.to_thread(library.save_runtime_outcome, outcome.skill_outcome)
            except Exception:  # noqa: BLE001 - local projection failure is not a provider failure
                logger.warning("Skill terminal outcome projection failed; retained conversation envelope remains retryable", exc_info=True)
        try:
            await self._engine._skill_dispatcher.finish_document_action(outcome.skill_outcome)
        except Exception:  # noqa: BLE001 - workflow evidence cannot fail a completed turn
            logger.warning("Skill workflow completion evidence unavailable", exc_info=True)

    async def _post_turn_review(self, outcome: TurnOutcome) -> None:
        """Background post-turn review: detect memorable patterns and persist episodes.

        Scans the turn's tool calls for interesting patterns (successes, failures)
        and records them as skill episodes for evolution learning. Delegates
        persistence, world-model bridging, and event emission to focused helpers.
        Also checks the memory nudge policy for periodic review triggers.
        """
        # Update idle-timer anchor *before* the review so the next nudge
        # measures idle time from the end of this turn.
        self._last_turn_end = time.monotonic()

        # Terminal skill evidence precedes optional episode analysis. Failure,
        # refusal and cancellation are retained even without evolution/model DI.
        await self.persist_skill_outcome(outcome)
        if self._engine._evolution is None:
            return
        try:
            tool_actions: List[Dict[str, Any]] = []
            for record in outcome.executions:
                tool_actions.append({
                    "tool": record.tool_name,
                    "args_preview": json.dumps(record.arguments, default=str)[:100],
                    "result_tier": result_tier(record.result),
                })

            if not tool_actions:
                return

            tiers = [action["result_tier"] for action in tool_actions]
            has_success = "succeeded" in tiers
            has_failure = "failed" in tiers
            # Execution success is not evidence of task usefulness.
            reward = (1.0 if outcome.skill_outcome is not None and outcome.skill_outcome.verified_success
                      else -0.5 if has_failure and not has_success else 0.0)

            # Serialize the append, not event delivery: a slow consumer cannot
            # block deduplication or persistence of another completed review.
            async with self._episode_lock:
                episode = await self._record_turn_episode(outcome, tool_actions, reward, has_success, has_failure)
            if episode is None:
                return
            original_tiers = [action["result_tier"] for action in episode.actions]
            self._bridge_to_experience_store(episode, episode.actions, episode.reward,
                "succeeded" in original_tiers, "failed" in original_tiers)
            await self._emit_episode_event(episode, episode.reward, outcome)
        except Exception:
            logger.debug("post_turn_review failed (episode)", exc_info=True)

    async def _record_turn_episode(self, outcome: TurnOutcome, actions: List[Dict[str, Any]],
                                   reward: float, has_success: bool, has_failure: bool) -> Any:
        """Deduplicate exact captured turns, including cold and retried local writes."""
        identity = json.dumps([outcome.scope.profile_id, outcome.scope.workspace_id,
                               outcome.scope.session_id, outcome.turn_id], separators=(",", ":"))
        episode_id = "turn:" + hashlib.sha256(identity.encode()).hexdigest()
        lookup = getattr(self._engine._evolution, "get_episode", None)
        existing = lookup(episode_id) if callable(lookup) else None
        if existing is not None:
            # Only a previously failed durable append may newly publish feedback.
            if self._engine._evolution_store is not None and await self._persist_episode(existing):
                return existing
            return None
        store_lookup = getattr(self._engine._evolution_store, "get_episode", None)
        if callable(store_lookup) and await asyncio.to_thread(store_lookup, episode_id) is not None:
            return None
        context = {
            "final_content_preview": outcome.final_answer[:200],
            "session_id": outcome.scope.session_id, "workspace_root": outcome.workspace_root,
            "turn_id": outcome.turn_id, "terminal_status": outcome.status,
            "task_usefulness": "verified" if outcome.skill_outcome is not None and outcome.skill_outcome.verified_success else "unverified",
            "skill_outcome": outcome.skill_outcome.to_dict() if outcome.skill_outcome else None,
        }
        context.update(json.loads(outcome.usage_json))
        context.update(build_adaptive_learning_signal(json.loads(outcome.context_json)))
        episode = self._engine._evolution.record_episode(
            skill_name=f"turn_{actions[0]['tool']}", actions=actions[:10], reward=reward, context=context,
            outcome=outcome.status if outcome.status != "completed" else "executed" if has_success and not has_failure else "mixed",
            episode_id=episode_id,
            timestamp=(outcome.skill_outcome.completed_at if outcome.skill_outcome is not None
                       else max(record.completed_at or record.created_at for record in outcome.executions)),
        )
        return episode if await self._persist_episode(episode) else None

    async def _persist_episode(self, episode: Any) -> bool:
        """Write outside the event loop; publish feedback only for a new durable row."""
        if episode is None:
            return False
        if self._engine._evolution_store is None:
            return True
        try:
            inserted = await asyncio.to_thread(self._engine._evolution_store.save_episode,
                episode_id=episode.episode_id,
                skill_name=episode.skill_name,
                actions=episode.actions,
                outcome=episode.outcome,
                reward=episode.reward,
                context=episode.context,
                timestamp=episode.timestamp,
            )
            return inserted is not False
        except Exception:
            logger.warning("evolution_store.save_episode failed; original episode remains retryable", exc_info=True)
            return False

    def _bridge_to_experience_store(
        self,
        episode: Any,
        tool_actions: List[Dict[str, Any]],
        reward: float,
        has_success: bool,
        has_failure: bool,
    ) -> None:
        """Bridge tool-loop outcomes to ExperienceStore for world-model trajectory."""
        if self._engine._experience_store is None or episode is None:
            return
        try:
            tool_names = ",".join(a.get("tool", "") for a in tool_actions[:3])
            self._engine._experience_store.store(
                action_description=f"chat_tools:{tool_names}",
                app_context="",
                predicted_effect="",
                actual_effect=episode.outcome,
                delta=abs(reward),
                grade_label="unverified" if has_success and not has_failure else "mixed",
            )
        except Exception:
            logger.debug("experience_store.store failed", exc_info=True)

    async def _emit_episode_event(self, episode: Any, reward: float, outcome: TurnOutcome) -> None:
        """Emit within the owned review task, retaining the originating scope."""
        if episode is None or self._engine._event_bus is None:
            return
        threshold = getattr(self._engine._settings, "episode_emit_reward_threshold", 0.8)
        if abs(reward) < threshold:
            return
        try:
            await self._engine._event_bus.handle_event(
                "learning.episode_recorded",
                {
                    "skill_name": episode.skill_name,
                    "reward": episode.reward,
                    "actions": [a.get("tool", "") for a in episode.actions[:5]],
                    "outcome": episode.outcome,
                    "profile_id": outcome.scope.profile_id,
                    "workspace_id": outcome.scope.workspace_id,
                    "workspace_root": outcome.workspace_root,
                    "session_id": outcome.scope.session_id,
                    "turn_id": outcome.turn_id,
                    "terminal_status": episode.context.get("terminal_status", outcome.status),
                },
            )
        except RuntimeError:
            pass

    def _observe_capability_results(self, results: List[Dict[str, Any]]) -> None:
        """Observe structured tool results without mutating runtime state."""
        for item in results:
            result = item.get("result") if isinstance(item, dict) else None
            self._observe_capability_result(result)
            self._record_coevolution_outcome(
                item, str(getattr(self._engine._settings, "workspace_root", "") or "")
            )

    def _primary_capture(self) -> Any:
        from pathlib import Path
        from leapflow.domain.events import RecordScope
        from leapflow.layout import workspace_id_for_path
        from leapflow.llm.services.telemetry import InferenceCapture, current_capture

        engine = self._engine
        contract = engine._current_task_contract
        scope = RecordScope(str(engine._settings.profile or ""),
            workspace_id_for_path(Path(contract.workspace_root if contract else engine._settings.workspace_root)),
            str(engine._current_session_id or ""))
        parent = current_capture()
        owned = parent if parent is not None and parent.scope == scope else None
        return InferenceCapture(scope=scope, task_id=contract.task_id if contract else owned.task_id if owned else "",
            tool_call_id=owned.tool_call_id if owned else "", sink=engine._usage_tracker)

    def primary_provider(self, provider: Any) -> Any:
        """Identity lookup is read-only, including while an old turn is cancelling."""
        return provider

    def check_primary_proposal(self) -> None:
        """Validate the owning voice epoch only at inference/action boundaries."""
        from leapflow.domain.voice_turn import current_voice
        from leapflow.llm.services.protocol import ServiceError

        binding = current_voice(self._primary_capture().scope)
        if binding is not None and not binding.current():
            raise ServiceError("Voice instruction was superseded", code="model_capability_removed")

    def has_conversational_primary(self) -> bool:
        """A specialist attachment never exempts the configured primary's admission."""
        return False

    async def call_primary(self, provider: Any, messages: List[Dict[str, Any]], *,
                           inference_tool_call_id: str | None = None, **options: Any) -> Any:
        """Capture attempts, including auxiliary inference for an owned tool attachment."""
        from leapflow.llm.services.telemetry import ProviderAttempt, new_call_id, use_inference_capture

        self.check_primary_proposal()
        provider = self.primary_provider(provider)
        capture = self._primary_capture()
        if inference_tool_call_id is not None:
            capture.tool_call_id = inference_tool_call_id
        response = None
        failure: BaseException | None = None
        with use_inference_capture(capture):
            fallback = ProviderAttempt(new_call_id(), 1, str(getattr(provider, "active_provider_name", "")),
                                       str(getattr(provider, "model", "")), accounting_level="call_boundary")
            try:
                response = await provider.achat(messages, **options)
                self.check_primary_proposal()  # Epoch changes invalidate proposals before dispatch.
                return response
            except BaseException as exc:
                failure = exc
                raise
            finally:
                if not capture.attempts:
                    if response is not None:
                        fallback.response(response)
                    fallback.__exit__(type(failure) if failure else None, failure, None)
                await self._retain_primary_capture(capture)

    async def stream_primary(self, provider: Any, messages: List[Dict[str, Any]], *,
                             accounting: Dict[str, Any], **options: Any) -> AsyncIterator[str]:
        """Capture each generator await in its own ContextVar scope (stale-guard safe)."""
        from leapflow.llm.services.telemetry import ProviderAttempt, new_call_id, use_inference_capture

        self.check_primary_proposal()
        provider = self.primary_provider(provider)
        capture = self._primary_capture()
        with use_inference_capture(capture):
            fallback = ProviderAttempt(new_call_id(), 1, str(getattr(provider, "active_provider_name", "")),
                                       str(getattr(provider, "model", "")), accounting_level="call_boundary")
        stream = None
        failure: BaseException | None = None
        try:
            with use_inference_capture(capture):
                stream = provider.achat_stream(messages, **options).__aiter__()
            while True:
                with use_inference_capture(capture):
                    try:
                        chunk = await stream.__anext__()
                    except StopAsyncIteration:
                        break
                self.check_primary_proposal()
                yield chunk
        except BaseException as exc:
            failure = exc
            raise
        finally:
            try:
                with use_inference_capture(capture):
                    close = getattr(stream, "aclose", None)
                    if callable(close):
                        await close()
            except BaseException as exc:
                if failure is None:
                    failure = exc
                    raise
                logger.warning("Provider stream cleanup failed after terminal failure", exc_info=True)
            finally:
                if not capture.attempts:
                    fallback.__exit__(type(failure) if failure else None, failure, None)
                try:
                    last = capture.attempts[-1]
                    import json
                    accounting.update(usage=json.loads(last.usage_json), model=last.model,
                                      inference_call_id=last.call_id)
                except Exception:  # noqa: BLE001 - stream metadata must not change completion
                    logger.warning("Streaming usage metadata unavailable", exc_info=True)
                await self._retain_primary_capture(capture)

    def _retain_child_inference(self, tracker: Any) -> None:
        """Include delegated costs once without transferring child artifact/advice authority."""
        if tracker is None or tracker is self._engine._usage_tracker:
            return
        try:
            for attempt in tracker.inference_records():
                self._engine._usage_tracker.record_inference(attempt)
        except Exception:  # noqa: BLE001 - accounting cannot replace child completion/cancellation
            logger.warning("Child inference accounting retention failed", exc_info=True)

    async def _retain_primary_capture(self, capture: Any) -> None:
        try:
            result: Dict[str, Any] = {}
            await self._admit_collaboration_records(result, capture)
            if result:
                self._engine._session_persistence._persist_message(capture.scope.session_id, "record", "",
                    metadata=self._engine._tool_dispatch._tool_execution_metadata(result))
        except Exception:  # noqa: BLE001 - accounting cannot replace a provider exception
            logger.warning("Primary inference receipt retention failed", exc_info=True)

    async def _admit_collaboration_records(self, result: Any, capture: Any) -> None:
        """Retain private admitted receipts in the existing ledger/trace result.

        No subscriber broadcast, trust promotion, or physical-success inference.
        The capture is supplied by the owning tool dispatcher, not resolved from
        daemon-global state. Redacted receipts, including refusals, stay visible.
        """
        if not isinstance(result, dict) or not (capture.attempts or capture.consultations or capture.plans):
            return
        try:
            from dataclasses import asdict
            from leapflow.domain.events import RecordAdmission, RecordSignalPort
            from leapflow.llm.services.telemetry import admitted_record_value
            from leapflow.monitor.signal_noise import SignalNoiseConfig, SignalNoiseGate

            signals = self._engine._event_bus
            if not isinstance(signals, RecordSignalPort):
                result["collaboration_signal_status"] = "unavailable"
                return
            records = [("model.inference_attempt", attempt.attempt_id, attempt.to_dict())
                       for attempt in capture.attempts if attempt.scope == capture.scope]
            for consultation in capture.consultations:
                if consultation.scope == capture.scope:
                    metadata = consultation.to_dict()
                    metadata.pop("attempts")
                    records.append(("model.consultation", consultation.call_id, metadata))
            records.extend(("model.plan_link", plan.record_id, plan.to_dict())
                           for plan in capture.plans if plan.scope == capture.scope)
            receipts = []
            result["collaboration_signal_receipts"] = receipts
            gate = SignalNoiseGate(SignalNoiseConfig.from_settings(self._engine._settings))
            for event_type, identity, metadata in records:
                item = {"event_type": event_type, "record_id": identity,
                        "scope": asdict(capture.scope), "admitted": False,
                        "lineage_eligible": False, "reason": "admission_unavailable", "payload_json": "{}"}
                receipts.append(item)
                try:
                    receipt = await signals.admit_record(event_type,
                        {"event_class": "record", "value": metadata}, scope=capture.scope,
                        dedup_key=identity, noise_gate=gate)
                    owned = (isinstance(receipt, RecordAdmission) and receipt.scope == capture.scope
                             and receipt.event_type == event_type)
                    admitted = owned and receipt.admitted is True
                    eligible = admitted_record_value(receipt, capture.scope,
                        event_type=event_type, identity=identity) is not None
                    item.update(admitted=admitted, lineage_eligible=eligible,
                        reason=receipt.reason if owned else "ownership_mismatch",
                        payload_json=receipt.payload_json if eligible else "{}")
                except Exception:  # noqa: BLE001 - one broken admission cannot hide other records
                    logger.warning("Collaboration record admission failed", exc_info=True)
                    result["collaboration_signal_status"] = "unavailable"
                    continue
                if eligible:
                    try:
                        self._engine._usage_tracker.record_collaboration(receipt)
                    except Exception:  # noqa: BLE001 - feedback failure cannot lose durable receipts
                        logger.warning("Collaboration feedback retention failed", exc_info=True)
                        result["collaboration_signal_status"] = "feedback_unavailable"
        except Exception:  # noqa: BLE001 - observation must never affect execution
            logger.warning("Collaboration record admission failed", exc_info=True)
            result["collaboration_signal_status"] = "unavailable"

    @staticmethod
    def _record_coevolution_outcome(item: Any, workspace: str = "") -> None:
        """Pair a tool outcome with the requirement its plugin was selected to serve.

        Recorded here rather than at the usage sink because this is the only place that
        sees the *full result payload*, and the payload is where a tool reports what it
        observably did. Without that, a successful call can only be graded
        ``unverifiable`` -- so verification could refute an acquisition but never
        confirm one.

        A no-op for every plugin the system did not acquire, which is almost all of
        them. Bookkeeping only: never raises.
        """
        if not isinstance(item, dict):
            return
        try:
            from leapflow.evolution.observations import record_tool_outcome
            from leapflow.learning.capability_effect_verifier import (
                observed_effect_from_result,
            )
            from leapflow.plugins import get_registry

            tool_name = str(item.get("name") or "")
            if not tool_name:
                return
            plugin_id = str((get_registry().tool_owners or {}).get(tool_name) or "")
            if not plugin_id:
                return
            result = item.get("result")
            ok = True
            if isinstance(result, dict):
                ok = bool(result.get("ok", True)) and not result.get("error")
            record_tool_outcome(
                plugin_id,
                tool_name,
                ok,
                observed_effect=observed_effect_from_result(result),
                workspace=workspace,
            )
        except Exception:  # noqa: BLE001 - observation must never affect execution
            logger.debug("co-evolution outcome not recorded", exc_info=True)

    def resolve_document_requirements(self, snapshot: Any, names: tuple[str, ...]) -> dict[str, Any]:
        """Resolve exact declared dependencies through the existing durable capability owner."""
        import hashlib
        from leapflow.analysis.environment_probe import EnvironmentProbe
        from leapflow.domain.capability_requirement import CapabilityRequirement
        from leapflow.plugins import get_registry
        from leapflow.plugins.adaptive_loop import AdaptiveLoopRequest, AdaptivePluginLoop, live_learning_signals
        from leapflow.storage.capability_plan_store import JsonCapabilityPlanStore

        engine = self._engine
        settings = engine._settings
        if not names:
            return {"requirements": [], "resolutions": [], "plan": {}}
        # An OS identity alone does not establish application or physical readiness.
        environment = EnvironmentProbe().probe(workspace_root=str(settings.workspace_root))
        scope = f"{settings.profile}:{engine._current_session_id}:{environment.fingerprint_id}"
        requirements = tuple(CapabilityRequirement.create(name, "task_contract",
            evidence=f"skill:{snapshot.skill_id}@{snapshot.revision}:{snapshot.document_digest}",
            metadata={"required_tool": name, "session_id": engine._current_session_id,
                      "workspace_root": settings.workspace_root, "profile_id": settings.profile},
            requirement_id="req-task-" + hashlib.sha256(
                f"{snapshot.document_digest}:{scope}:{name}".encode()).hexdigest()) for name in names)
        registry = get_registry()
        trust, usage = live_learning_signals()
        loop = AdaptivePluginLoop(registry=registry,
            plan_store=JsonCapabilityPlanStore(settings.profile_layout.capability_plans_path),
            trust_ledger=trust, usage_tracker=usage, settings=settings)
        decision = loop.resolve_once(AdaptiveLoopRequest(environment=environment, requirements=requirements,
            source="document_activation", loop_id="document-" + requirements[0].requirement_id,
            candidate_filter=lambda candidate: engine._active_frame is None
                or engine._active_frame.allows_tool(candidate.tool_name)),
            mutation={"action": "resolve", "skill_id": snapshot.skill_id, "revision": snapshot.revision,
                      "session_id": engine._current_session_id, "workspace_root": str(settings.workspace_root)})
        for resolution in decision.resolutions:
            self._record_coevolution_resolution(resolution)
        return {"requirements": [item.to_dict() for item in requirements],
                "resolutions": [item.to_dict() for item in decision.resolutions],
                "plan": decision.plan.to_dict()}

    def _observe_capability_result(self, result: Any) -> None:
        """Persist an observe-only adaptive capability plan from structured gaps.

        This hook intentionally performs no install, disable, remove, retry, or
        natural-language classification. It only reflects structured tool-result
        evidence into the capability plan store so the next disclosure/planning
        step can see an explicit, reviewable requirement.
        """
        if not isinstance(result, dict):
            return
        try:
            buffer = getattr(self._engine, "_capability_observation_buffer", None)
            if buffer is None:
                from leapflow.learning.capability_observation import (
                    CapabilityEvidenceClassifier,
                    CapabilityObservationBuffer,
                )

                # The buffer gate runs first, so it must honour the same accepted
                # set as the durable service; otherwise a configured evidence kind
                # would be dropped here and the setting would have no effect.
                buffer = CapabilityObservationBuffer(
                    classifier=CapabilityEvidenceClassifier.from_settings(self._engine._settings)
                )
                self._engine._capability_observation_buffer = buffer
            if not buffer.add_result(result):
                return

            profile_layout = getattr(self._engine._settings, "profile_layout", None)
            if profile_layout is None:
                return

            from leapflow.domain.environment_fingerprint import EnvironmentFingerprint
            from leapflow.domain.platform import PlatformManifest
            from leapflow.learning.capability_observation import (
                CapabilityEvidenceClassifier,
                CapabilityObservationService,
            )
            from leapflow.plugins import get_registry
            from leapflow.plugins.adaptive_loop import (
                AdaptiveLoopRequest,
                AdaptivePluginLoop,
                live_learning_signals,
            )
            from leapflow.storage.capability_observation_store import JsonCapabilityObservationStore
            from leapflow.storage.capability_plan_store import JsonCapabilityPlanStore

            registry = get_registry()
            environment = EnvironmentFingerprint.from_platform_manifest(
                PlatformManifest.default_darwin(),
                workspace_root=getattr(self._engine._settings, "workspace_root", ""),
            )
            observation_store = JsonCapabilityObservationStore(
                profile_layout.capability_observations_path
            )
            observation_service = CapabilityObservationService(
                observation_store,
                classifier=CapabilityEvidenceClassifier.from_settings(self._engine._settings),
            )
            observation_record = observation_service.observe_result(
                result,
                environment=environment,
                source="engine_observe",
                session_id=str(getattr(self._engine, "_current_session_id", "") or ""),
                turn_id=str(getattr(self._engine, "_current_turn_id", "") or ""),
                workspace_root=str(getattr(self._engine._settings, "workspace_root", "") or ""),
            )
            requirements = observation_service.requirements(min_count=1)
            if not requirements:
                return
            loop_id = "observe-{}-{}".format(
                str(
                    getattr(self._engine, "_current_turn_id", "")
                    or getattr(self._engine, "_current_session_id", "")
                    or "turn"
                ),
                len(buffer.observations()),
            )
            store = JsonCapabilityPlanStore(profile_layout.capability_plans_path)
            trust_ledger, usage_tracker = live_learning_signals()
            loop = AdaptivePluginLoop(
                registry=registry,
                plan_store=store,
                # Without these two, ``TrustScorer`` and ``ReliabilityScorer`` report
                # "unavailable" and score 0 for every candidate, so the two adaptive
                # signals contribute nothing and an alphabetical tie-break decides.
                trust_ledger=trust_ledger,
                usage_tracker=usage_tracker,
                # The live settings, not ``get_settings()``: that singleton is a boot
                # snapshot with no refresh path, while ``_settings`` is what
                # ``reconfigure_runtime`` replaces. Pushing it is what makes
                # ``selection.policy`` genuinely hot-reloadable.
                settings=self._engine._settings,
                # Channel C2: the teacher's rebind recommendation becomes a *preference*
                # in scoring. Resolved through the engine's own store so it follows the
                # same expiry and retraction as the knowledge it came from.
                distilled_preferences=self._engine._prompt_assembler._rebind_preferences,
            )
            decision = loop.resolve_once(
                AdaptiveLoopRequest(
                    environment=environment,
                    requirements=requirements,
                    source="engine_observe",
                    loop_id=loop_id,
                ),
                phase="observation",
                registry_version_before=registry.version,
                registry_version_after=registry.version,
                mutation={
                    "action": "observe",
                    # The real evidence kind, not a hardcoded literal. Stamping every
                    # observation as "unknown_tool" made the causal ledger classify a
                    # world-model or environment-driven episode as an unknown-tool one,
                    # so the driver attribution on the board was wrong for exactly the
                    # episodes self-evolution cares about.
                    "error_type": str(result.get("error_type") or "unknown_tool"),
                    "observation_id": (observation_record or {}).get("observation_id", ""),
                },
            )
            self._engine._active_capability_plan = decision.plan.to_dict()
            # Retire evidence whose gap this resolution closed. Without it the
            # observation backlog only ever grows and keeps reporting capabilities
            # the system already has.
            for resolution in getattr(decision, "resolutions", ()):
                self._record_coevolution_resolution(resolution)
                if getattr(resolution, "unmet", True):
                    continue
                capability = getattr(getattr(resolution, "requirement", None), "capability", "")
                if capability:
                    observation_service.resolve_capability(
                        capability, reason=f"resolved in {loop_id}"
                    )
        except (ImportError, AttributeError, RuntimeError, OSError, TypeError, ValueError) as exc:
            logger.debug("capability observation skipped: %s", exc, exc_info=True)

    @staticmethod
    def _record_coevolution_resolution(resolution: Any) -> None:
        """Report one resolution to the co-evolution buffer for the cold-path sweep.

        Exclusions are recorded as the excluded component's **scorer name**
        (``risk_cost``, ``environment_affordance``, ...) rather than its prose. The
        reaper needs to tell a durable exclusion from an environment one, and keying
        that off a human-readable reason would stop working the moment the resolver
        rewords it.

        Bookkeeping only: never raises, so a buffer problem cannot disturb the turn
        that produced the resolution.
        """
        try:
            from leapflow.evolution.observations import record_resolution

            selected = getattr(resolution, "selected", None)
            selected_id = ""
            if selected is not None:
                selected_id = str(getattr(getattr(selected, "candidate", None), "plugin_id", ""))
            exclusions: dict[str, list[str]] = {}
            for score in getattr(resolution, "candidates", ()) or ():
                plugin_id = str(getattr(getattr(score, "candidate", None), "plugin_id", ""))
                if not plugin_id or getattr(score, "eligible", False):
                    continue
                exclusions[plugin_id] = [
                    str(getattr(component, "scorer", ""))
                    for component in getattr(score, "components", ()) or ()
                    if getattr(component, "excluded", False)
                ]
            record_resolution(
                requirement=getattr(resolution, "requirement", None),
                selected_plugin=selected_id,
                exclusions=exclusions,
            )
        except Exception:  # noqa: BLE001 - observation must never affect execution
            logger.debug("co-evolution resolution not recorded", exc_info=True)

    async def _emit_execution_trace(self, trace: ExecutionTrace) -> None:
        """Fire-and-forget: emit trace as learning signal for the evolution ring."""
        try:
            logger.debug("emit_trace steps=%d tokens=%d", trace.step_count, trace.total_tokens)
            # Write episode to evolution memory if available
            if self._engine._evolution and self._engine._settings.memory_integration_enabled:
                actions = [
                    {"state": e.state.value, **(e.action or {})}
                    for e in trace.entries
                    if e.state == ExecutionMode.ACTING and e.action
                ]
                outcome = "success" if trace.success else "failure"
                reward = 1.0 if trace.success else -0.5
                self._engine._evolution.record_episode(
                    skill_name="react_loop",
                    actions=actions,
                    outcome=outcome,
                    reward=reward,
                    context={
                        "steps": trace.step_count,
                        "tokens": trace.total_tokens,
                        **build_adaptive_learning_signal(self._engine._last_context_snapshot or {}),
                    },
                )
                logger.debug(
                    "evolution.record_episode outcome=%s actions=%d", outcome, len(actions)
                )
        except Exception:
            pass  # never fail the main loop
