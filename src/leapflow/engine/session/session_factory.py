# Copyright (c) Alibaba, Inc. and its affiliates.
"""Session-scoped engine factory for concurrent, isolated turn execution (Stage 3).

Builds a per-session ``AgentEngine`` that SHARES the base engine's stateless /
already-wired services (LLM client, DuckDB stores, skill registry, tool bridge,
subagent manager, ...) by reference, but owns fresh working memory, compressor
configuration, guardrails, and idempotency ledger, starting from a clean
per-turn state slate.

This isolates exactly the substrate that concurrent turns corrupt — the working
memory (a single unkeyed deque) and the engine's per-turn state — without
duplicating the engine wiring (which is scattered across the context setup) or
changing the engine's single-turn internals.

SessionRegistry uses this factory for daemon clients; unified delegates reuse
it for child-owned loop and prompt state without inheriting parent evidence.
"""
from __future__ import annotations

import atexit
import copy
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

from leapflow.engine.prefix_commitment import PrefixCommitmentController
from leapflow.engine.recovery.recovery_coordinator import RecoveryCoordinator
from leapflow.engine.research_ledger import ResearchLedger
from leapflow.engine.tools.tool_execution import ToolExecutionLedger
from leapflow.engine.turn_usage import TurnUsageTracker
from leapflow.learning.plugin_trust import PluginTrustLedger

logger = logging.getLogger(__name__)

# Process-global DuckDB store backing the plugin trust ledger. Set once during
# first-time sink wiring; used by ``persist_plugin_trust_state`` (atexit / daemon
# shutdown) so trust earned in one process survives a restart.
_DEFAULT_STATS_STORE: Any = None


class _PersistingTrustLedger(PluginTrustLedger):
    """Trust ledger that flushes to a DuckDB store on trust-level transitions.

    Trust levels change rarely (only on a promotion/demotion after a streak, or
    a hard-failure freeze), so persisting on a *level change* keeps DuckDB writes
    off the per-tool hot path while guaranteeing the durable state tracks the
    in-memory ledger. The final counter state is additionally flushed on process
    exit via ``persist_plugin_trust_state`` (registered with ``atexit``).
    """

    def __init__(self, *, store: Any = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._store = store

    def set_store(self, store: Any) -> None:
        """Attach (or replace) the durable store used for flushing."""
        self._store = store

    def record_success(self, plugin_id: str) -> None:
        before = self.level(plugin_id)
        super().record_success(plugin_id)
        after = self.level(plugin_id)
        if after != before:
            self._flush()
            self._trace_transition(plugin_id, before, after, hard=False)

    def record_failure(self, plugin_id: str, *, hard: bool = False) -> None:
        before = self.level(plugin_id)
        super().record_failure(plugin_id, hard=hard)
        after = self.level(plugin_id)
        # ``hard`` freezes the plugin even when the reported level is unchanged
        # (already DRAFT), so persist it explicitly to record the frozen set.
        if hard or after != before:
            self._flush()
            self._trace_transition(plugin_id, before, after, hard=hard)

    def unfreeze(self, plugin_id: str) -> bool:
        before = self.level(plugin_id)
        result = super().unfreeze(plugin_id)
        if result:
            after = self.level(plugin_id)
            self._flush()
            self._trace_transition(plugin_id, before, after, hard=False, trigger="unfreeze")
        return result

    def _trace_transition(
        self, plugin_id: str, before: Any, after: Any, *, hard: bool, trigger: str = ""
    ) -> None:
        """Emit the trust transition, which nothing else records durably.

        Placed here rather than in ``PluginTrustLedger`` for two reasons. The base
        ledger is a pure domain object with no dependencies, and an observability
        import does not belong in it; and this subclass has *already* computed the
        before/after pair for the flush, so the transition is a fact in hand rather
        than one that has to be detected a second time.

        Only the level a plugin currently holds is persisted. The moment it moved,
        and the direction, exist nowhere else -- which is exactly why a promotion to
        PRODUCTION or a freeze on an internal defect cannot be reconstructed after
        the fact from the trust state alone.
        """
        # ── DuckDB trust transition history (cold-path, best-effort) ──
        try:
            store = self._store
            if store is not None:
                before_int = int(before) if hasattr(before, '__int__') else int(before)
                after_int = int(after) if hasattr(after, '__int__') else int(after)
                if trigger:
                    pass  # Caller-supplied trigger (e.g. "unfreeze")
                elif hard:
                    trigger = "hard_failure"
                elif after_int > before_int:
                    trigger = "success"
                else:
                    trigger = "failure"
                ok_count = self._consecutive_ok.get(plugin_id, 0)
                fail_count = self._consecutive_fail.get(plugin_id, 0)
                store.record_trust_transition(
                    plugin_id, before_int, after_int, trigger, ok_count, fail_count
                )
        except Exception:  # noqa: BLE001 - trust history is best-effort, never fail a turn
            pass

        # ── EvolutionTap telemetry ──
        try:
            from leapflow.domain.evolution_trace import EvolutionStage
            from leapflow.telemetry.evolution_tap import emit_trace, is_enabled

            if not is_enabled():
                return
            from_name = getattr(before, "name", str(before))
            to_name = getattr(after, "name", str(after))
            frozen = bool(self.is_frozen(plugin_id))
            emit_trace(
                EvolutionStage.LEARN,
                "trust_frozen" if hard else "trust_transition",
                correlation={"plugin_id": plugin_id},
                summary=(
                    f"{plugin_id}: frozen at {to_name} by an internal defect"
                    if hard
                    else f"{plugin_id}: {from_name} -> {to_name}"
                ),
                detail={
                    "plugin_id": plugin_id,
                    "from": from_name,
                    "to": to_name,
                    # A frozen plugin reports DRAFT, so the level alone cannot say
                    # whether it is new or permanently disqualified.
                    "frozen": frozen,
                    "hard_failure": hard,
                },
            )
        except Exception:  # noqa: BLE001 - trust accounting must not fail on telemetry
            logger.debug("plugin trust: evolution trace failed", exc_info=True)

    def _flush(self) -> None:
        """Persist current ledger state; failures degrade to memory-only."""
        store = self._store
        if store is None:
            return
        try:
            store.save_trust_state(self.to_state())
        except (RuntimeError, OSError, TypeError, ValueError) as exc:
            logger.warning("Plugin trust flush failed (memory-only): %s", exc)


def _default_stats_db_path() -> Optional[Path]:
    """Derive ``plugin_stats.duckdb`` from the active profile layout's DB dir.

    Placed alongside the other profile DuckDB stores (e.g. the memory store),
    using only existing ``ProfileLayout`` APIs — no new config field or layout
    descriptor. Returns ``None`` when no profile layout is reachable.
    """
    try:
        from leapflow.config import get_settings

        layout = getattr(get_settings(), "profile_layout", None)
        db_dir = getattr(layout, "db_dir", None)
        if db_dir is None:
            return None
        return Path(db_dir) / "plugin_stats.duckdb"
    except (ImportError, RuntimeError, AttributeError, OSError) as exc:
        logger.warning("Cannot derive plugin stats DB path: %s", exc)
        return None


def _resolve_stats_store(db_path: str | Path | None) -> Any:
    """Build a ``PluginStatsStore`` for ``db_path`` (or the profile default).

    Degrades to ``None`` (memory-only) if the store cannot be constructed, so a
    missing DuckDB backend never crashes engine wiring.
    """
    try:
        from leapflow.learning.plugin_stats_store import PluginStatsStore

        path = Path(db_path) if db_path is not None else _default_stats_db_path()
        if path is None:
            return None
        return PluginStatsStore(path)
    except (ImportError, RuntimeError, OSError) as exc:
        logger.warning("Plugin stats persistence unavailable: %s", exc)
        return None


def _load_or_new_trust_ledger(store: Any) -> _PersistingTrustLedger:
    """Restore the persisted trust ledger, or start fresh. Never raises.

    A missing or corrupt store yields a fresh (DRAFT) ledger rather than an
    error, honoring graceful degradation.
    """
    if store is not None:
        try:
            state = store.load_trust_state()
        except (RuntimeError, OSError, ValueError) as exc:
            logger.warning("Failed to load plugin trust state: %s", exc)
            state = None
        if state:
            try:
                ledger = _PersistingTrustLedger.load_state(state)
                ledger.set_store(store)
                return ledger
            except (ValueError, TypeError, KeyError) as exc:
                logger.warning("Corrupt plugin trust state ignored: %s", exc)
    return _PersistingTrustLedger(store=store)


def _load_or_new_usage_tracker(store: Any) -> Any:
    """Restore the persisted usage tracker, or start fresh. Never raises.

    Reliability scoring needs history that outlives the process; a missing or
    corrupt blob yields an empty tracker rather than an error, so a bad write
    costs recent signal instead of the session.
    """
    from leapflow.learning.plugin_stats import PluginUsageTracker as _PUTracker

    if store is not None:
        try:
            state = store.load_usage_state()
        except (RuntimeError, OSError, ValueError) as exc:
            logger.warning("Failed to load plugin usage state: %s", exc)
            state = None
        if state:
            try:
                return _PUTracker.load_state(state)
            except (ValueError, TypeError, KeyError) as exc:
                logger.warning("Corrupt plugin usage state ignored: %s", exc)
    return _PUTracker()


def persist_plugin_trust_state() -> bool:
    """Flush the process-global plugin trust ledger to its DuckDB store.

    Safe to call at any time (registered with ``atexit`` and callable on daemon
    shutdown). Returns ``True`` when state was written, ``False`` when no store /
    ledger is wired or the write failed. Never raises.
    """
    store = _DEFAULT_STATS_STORE
    if store is None:
        return False
    try:
        from leapflow.learning.plugin_advisor import get_default_advisor

        advisor = get_default_advisor()
        ledger = getattr(advisor, "_trust_ledger", None) if advisor is not None else None
        if ledger is None:
            return False
        saved = bool(store.save_trust_state(ledger.to_state()))
        # Usage samples are flushed alongside trust: the two are read back as a
        # pair by reliability scoring, and persisting only one would restore a
        # trust level with no evidence behind it.
        usage_tracker = getattr(advisor, "_usage_tracker", None)
        if usage_tracker is not None:
            store.save_usage_state(usage_tracker.to_state())
        return saved
    except (ImportError, RuntimeError, AttributeError, OSError, TypeError, ValueError) as exc:
        logger.warning("Failed to persist plugin trust state: %s", exc)
        return False


def _wire_plugin_stats_sink(
    tracker: TurnUsageTracker, db_path: str | Path | None = None
) -> None:
    """Attach process-global plugin learning sink to a TurnUsageTracker.

    Lazily initializes the PluginUsageTracker, PluginTrustLedger, and
    PluginAdvisor singletons on first call. Safe to call multiple times;
    subsequent calls simply set the sink reference.

    On first-time initialization the trust ledger and the rolling usage samples
    are restored from a profile-scoped DuckDB store (``plugin_stats.duckdb``
    beside the other profile DBs) so trust and reliability history survive
    process restarts. ``db_path`` overrides the derived path (used by tests);
    when omitted the profile layout supplies it. If the store is unavailable both
    stay in memory only.
    """
    try:
        from leapflow.learning.plugin_advisor import (
            PluginAdvisor,
            get_default_advisor,
            set_default_advisor,
        )

        advisor = get_default_advisor()
        if advisor is not None:
            # Already initialized — just set the sink
            tracker.set_plugin_stats_sink(advisor._usage_tracker)
            return

        # First-time initialization: restore durable trust + usage state if present.
        store = _resolve_stats_store(db_path)
        trust_ledger = _load_or_new_trust_ledger(store)
        usage_tracker = _load_or_new_usage_tracker(store)
        usage_tracker.set_trust_ledger(trust_ledger)
        # Quarantine had no feed at all: trust demotion was immediate but a failing
        # plugin was never disabled. The tracker is process-level so the tool-outcome
        # sink that increments it and the cold-path sweep that drains it share one
        # instance.
        try:
            from leapflow.evolution.observations import current_quarantine_tracker

            usage_tracker.set_quarantine_tracker(current_quarantine_tracker())
        except Exception:  # noqa: BLE001 - governance wiring must not fail composition
            logger.debug("quarantine tracker not attached", exc_info=True)
        advisor = PluginAdvisor(trust_ledger, usage_tracker)
        set_default_advisor(advisor)
        tracker.set_plugin_stats_sink(usage_tracker)

        global _DEFAULT_STATS_STORE
        if store is not None and _DEFAULT_STATS_STORE is None:
            _DEFAULT_STATS_STORE = store
            atexit.register(persist_plugin_trust_state)
    except (ImportError, RuntimeError, AttributeError):
        pass  # Learning module not available — degrade gracefully


def _settings_for_workspace(settings: Any, workspace_root: str | Path | None) -> Any:
    if settings is None or not workspace_root:
        return settings
    root = Path(str(workspace_root)).expanduser().resolve()
    try:
        return replace(settings, workspace_root=root)
    except TypeError:
        cloned = copy.copy(settings)
        setattr(cloned, "workspace_root", root)
        return cloned


def build_session_engine(
    base_engine: Any,
    *,
    session_id: str,
    working_memory: Any,
    workspace_root: str | Path | None = None,
    resume_session_id: Optional[str] = None,
) -> Any:
    """Return a per-session engine sharing ``base_engine``'s wired services.

    The returned engine has its own working memory, idempotency ledger, and
    FRESH per-turn subsystems (governance / research ledger / commitment / usage
    / recovery), plus a clean per-turn state slate. This is required because some
    of those subsystems accumulate state across a turn/session (e.g. context
    governance tracks exploration rounds) and must not be shared with the base or
    other sessions, or concurrent turns would trigger each other's nudges.

    Stateless / session-keyed services (LLM, DuckDB stores, registry, and tool
    bridge) are shared. Compression keeps its injected configuration and archive
    wiring, with a fresh instance and an owning-session summarize callback.

    When ``resume_session_id`` is supplied the factory applies the PCD
    cache-aware resume path (5c): if a persisted prefix snapshot exists and
    ``session_resume_cache_policy`` is ``cache_priority`` the engine freezes the
    persisted system prompt / tool schema so the first resumed turn is a provider
    prefix-cache hit. Best-effort: any failure degrades to a normal resume.
    """
    engine = copy.copy(base_engine)  # shallow copy: own __dict__, shared attr refs
    # Rebind delegate components to THIS engine. A shallow copy shares the base
    # engine's delegates by reference, and each delegate holds a back-reference
    # (``self._engine``) that would still point at the base engine — so a
    # per-session engine would silently read the BASE engine's state (settings,
    # task contract, workspace_root, ...) through its delegates. That defeats
    # per-session isolation: the most visible symptom is workspace-relative tool
    # paths resolving against the daemon's default root instead of the session's
    # workspace, so ``file_read`` in a second workspace reports "File not found".
    # Re-bind each delegate onto a copy pointing at this engine, preserving any
    # state injected via ``set_*`` while fixing the back-reference.
    for _attr in (
        "_session_persistence", "_calibration_manager", "_learning_bridge",
        "_skill_dispatcher", "_prompt_assembler",
    ):
        _delegate = getattr(engine, _attr, None)
        if _delegate is not None and hasattr(_delegate, "_engine"):
            _rebound = copy.copy(_delegate)
            _rebound._engine = engine
            setattr(engine, _attr, _rebound)
    # Dispatch owns transient attachments and sensitive description reuse. A
    # shallow copy would share those mutable stores across session engines.
    from leapflow.engine.tool_dispatch_engine import ToolDispatchEngine

    engine._tool_dispatch = ToolDispatchEngine(engine)
    from leapflow.engine.session.primary_inference import PrimaryInference
    from leapflow.engine.session.response_replay import ResponseReplay

    # Nested delegates retain their own engine references too; copying the outer
    # bridge alone would route child inference and replay into the parent session.
    if getattr(engine, "_learning_bridge", None) is not None:
        engine._learning_bridge._primary_inference = PrimaryInference(engine)
    if getattr(engine, "_session_persistence", None) is not None:
        engine._session_persistence._replay = ResponseReplay(engine)
    engine._settings = _settings_for_workspace(
        getattr(base_engine, "_settings", None),
        workspace_root,
    )
    # Fresh per-session substrate (the concurrency-corrupting parts).
    engine._wm = working_memory
    engine._tool_execution_ledger = ToolExecutionLedger()
    # Fresh per-turn subsystems (stateful accumulators): a session engine must not
    # share governance/ledger/usage/recovery with the base or other sessions.
    engine._context_governance_controller = engine._new_governance()
    engine._research_ledger = ResearchLedger()
    engine._prefix_commitment = PrefixCommitmentController()
    engine._usage_tracker = TurnUsageTracker()
    _wire_plugin_stats_sink(engine._usage_tracker)
    engine._recovery_coordinator = RecoveryCoordinator()
    # Guards hold per-turn baselines; a shared instance lets one session's turn
    # start reset the tool-call count another session is enforcing.
    _base_guardrail = getattr(base_engine, "_guardrail", None)
    if _base_guardrail is not None:
        if callable(getattr(_base_guardrail, "fresh", None)):
            engine._guardrail = _base_guardrail.fresh()
        else:
            engine._guardrail = copy.deepcopy(_base_guardrail)
            engine._guardrail.reset()
    engine._last_guardrail_halt = None
    engine._last_context_snapshot = {}
    engine._last_turn_tool_categories = frozenset()
    engine._session_tool_names = frozenset()
    # Clean per-turn state slate (each turn also reassigns these, but a fresh
    # session engine must not inherit the base engine's in-flight state).
    engine._current_session_id = session_id
    engine._current_turn_id = ""
    engine._current_command_id = ""
    engine._active_frame = None
    engine._cancel_requested = False
    engine._active_task = None
    engine._session_turn_count = 0
    engine._child_tasks = set()
    engine._background_tasks = set()
    engine._last_turn_outcome = None
    engine._session_evidence = {}
    engine._completed_history = []
    if getattr(engine, "_learning_bridge", None) is not None:
        engine._learning_bridge._nudge_policy = copy.deepcopy(engine._learning_bridge._nudge_policy)
    _reset_session_context(engine)
    # PCD cache-aware resume (5c): freeze the persisted prefix so the first
    # resumed turn reproduces the committed system prompt / tool schema and hits
    # the provider prefix cache. Best-effort — a missing snapshot, an
    # incompatible store, or a disabled cache policy degrades to a normal resume.
    if resume_session_id:
        try:
            engine.apply_resume_cache_snapshot(str(resume_session_id))
        except Exception:  # noqa: BLE001 - resume freeze is an optimization, never fatal
            logger.debug("session.resume cache snapshot apply failed", exc_info=True)
    return engine


def _reset_session_context(engine: Any) -> None:
    """Discard private prompt substrate before any explicit resume is applied."""
    from leapflow.engine.context.context_compressor import ContextCompressor
    from leapflow.engine.context.context_disclosure import CacheBoundary
    from leapflow.engine.context.context_focus import SessionFocusState
    from leapflow.learning.capability_observation import CapabilityObservationBuffer

    engine._memory_context_snapshot = None
    engine._current_task_contract = None
    engine._focus_state = SessionFocusState()
    engine._last_reference_resolution = None
    engine._frozen_system_prompt = None
    engine._frozen_tool_schema = None
    engine._last_system_prompt = ""
    engine._last_tool_definitions_json = ""
    engine._last_disclosure_level = ""
    engine._last_disclosure_metadata = {}
    engine._current_cache_boundary = CacheBoundary.NONE
    engine._prev_context_posture = "baseline"
    engine._last_context_tokens = 0
    engine._active_capability_plan = None
    engine._active_skill_invocation = None
    engine._capability_observation_buffer = CapabilityObservationBuffer()
    # Copy resolved configuration without rerunning legacy alias/adaptive
    # initialization, which can overwrite live thresholds and their base values.
    config = copy.copy(engine._compressor._config)
    config.enabled_stages = list(config.enabled_stages)
    config.summarize_fn = engine._make_compression_summarize_fn()
    engine._compressor = ContextCompressor(config)


def build_child_session_engine(base_engine: Any, frame: Any) -> Any:
    """Own child prompt/loop state without copying parent evidence or authority."""
    from leapflow.memory.providers.working import (
        WorkingMemoryProvider, resolve_working_memory_max_tokens,
    )

    settings = base_engine._settings
    child = build_session_engine(
        base_engine, session_id=str(base_engine._current_session_id or ""),
        working_memory=WorkingMemoryProvider(max_tokens=resolve_working_memory_max_tokens(
            settings.memory_working_max_tokens, settings.llm_context_length,
        )),
    )
    # Only the delegated goal/context enters the child. Session retrieval and
    # inherited distilled knowledge are not implicit disclosure grants.
    child._memory_context_snapshot = ""
    child._knowledge_store = None
    from leapflow.engine.context.context_compressor import ContextCompressor

    config = child._compressor._config
    config.archive_fn = None  # No inherited parent archive authority.
    frame.compressor = ContextCompressor(config)
    child._install_frame(frame)
    child._session_persistence._bind_child_frame_identity(frame)
    return child
