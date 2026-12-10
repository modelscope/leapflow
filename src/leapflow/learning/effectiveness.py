# Copyright (c) Alibaba, Inc. and its affiliates.
"""Learning effectiveness evaluation — quantifies whether the learning loop is actually learning.

Core question: "Is the system getting better over time, or just accumulating noise?"

Metrics tracked:
- Skill promotion rate: How often do skills advance through tiers
- PatternMiner precision: Ratio of user-accepted to total suggested patterns
- Regression rate: How often do verified skills regress
- Coverage rate: Fraction of user tasks that match a known skill
"""
from __future__ import annotations

import asyncio
import json
import math
import time
import logging
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from leapflow.domain.events import RecordScope
from leapflow.domain.skill_types import SkillOutcomeEvidence

logger = logging.getLogger(__name__)


MAX_RUNTIME_OUTCOME_ROWS = 10000


@runtime_checkable
class RuntimeOutcomeSource(Protocol):
    """Existing terminal evidence, filtered before a bounded read (limit + sentinel)."""

    def load_runtime_outcome_rows(
        self, *, profile_id: str, scope: RecordScope | None,
        since: float, until: float, limit: int,
    ) -> list[tuple[str, str, float, str]]: ...


def validate_runtime_projection(
    profile_id: str, scope: RecordScope | None, since: float, until: float, limit: int,
) -> None:
    """A missing caller never implicitly requests another session's metrics."""
    if (not profile_id or scope is not None and (
            scope.profile_id != profile_id or not scope.workspace_id or not scope.session_id)):
        raise ValueError("Runtime metrics require a complete caller scope or an explicit profile aggregate")
    if (not math.isfinite(since) or not math.isfinite(until) or not 0 <= since <= until
            or type(limit) is not int or not 1 <= limit <= MAX_RUNTIME_OUTCOME_ROWS):
        raise ValueError("Invalid runtime metrics time or row bounds")


@dataclass(frozen=True)
class RuntimeOutcomeMetrics:
    """Durable bounded window, separate from transient discovery/tool counters."""

    window_start_ts: float
    window_end_ts: float
    row_limit: int
    truncated: bool = False
    invalid_rows: int = 0
    executions_total: int = 0
    verified_successes: int = 0
    verified_outcomes: int = 0
    assessed_outcomes: int = 0
    completed: int = 0
    refused: int = 0
    cancelled: int = 0
    failed: int = 0
    satisfied: int = 0
    violated: int = 0
    unknown: int = 0
    document_revisions_observed: int = 0

    def summary(self) -> dict[str, Any]:
        total = max(self.executions_total, 1)
        return {**asdict(self), "available": True, "basis": "durable_terminal_outcomes",
                "success_rate": self.verified_successes / total,
                "verification_coverage": self.verified_outcomes / total,
                "assessment_coverage": self.assessed_outcomes / total}


@dataclass
class LearningMetrics:
    """Quantitative learning effectiveness metrics for a time window."""
    window_start_ts: float = 0.0
    window_end_ts: float = 0.0

    # Skill lifecycle
    skills_created: int = 0
    skills_promoted: int = 0  # Tier advanced
    skills_demoted: int = 0   # Tier regressed
    skills_deactivated: int = 0  # Confidence below threshold

    # PatternMiner
    patterns_discovered: int = 0
    patterns_accepted: int = 0  # User confirmed/used the suggestion
    patterns_rejected: int = 0  # User dismissed

    # Execution quality
    executions_total: int = 0
    executions_successful: int = 0
    regressions_detected: int = 0

    # Coverage
    tasks_matched_skill: int = 0
    tasks_total: int = 0

    @property
    def promotion_rate(self) -> float:
        """Fraction of skills that advanced tier in this window."""
        total = self.skills_created + self.skills_promoted + self.skills_demoted
        return self.skills_promoted / max(total, 1)

    @property
    def pattern_precision(self) -> float:
        """Fraction of discovered patterns accepted by user."""
        total = self.patterns_accepted + self.patterns_rejected
        return self.patterns_accepted / max(total, 1)

    @property
    def success_rate(self) -> float:
        """Execution success rate."""
        return self.executions_successful / max(self.executions_total, 1)

    @property
    def regression_rate(self) -> float:
        """Fraction of executions that triggered regression."""
        return self.regressions_detected / max(self.executions_total, 1)

    @property
    def coverage_rate(self) -> float:
        """Fraction of user tasks matched by existing skills."""
        return self.tasks_matched_skill / max(self.tasks_total, 1)

    def summary(self) -> Dict[str, Any]:
        """Return metrics as a flat dict for logging/audit."""
        return {
            "promotion_rate": round(self.promotion_rate, 3),
            "pattern_precision": round(self.pattern_precision, 3),
            "success_rate": round(self.success_rate, 3),
            "regression_rate": round(self.regression_rate, 3),
            "coverage_rate": round(self.coverage_rate, 3),
            "skills_created": self.skills_created,
            "patterns_discovered": self.patterns_discovered,
            "executions_total": self.executions_total,
        }


class LearningEffectivenessTracker:
    """Tracks learning metrics over rolling time windows.

    Accumulates events and periodically emits metrics summaries
    to audit log for observability.
    """

    def __init__(
        self,
        *,
        window_duration_s: float = 86400.0,  # 24h window
        emit_interval_s: float = 3600.0,     # Emit every hour
    ) -> None:
        self._window_duration = window_duration_s
        self._emit_interval = emit_interval_s
        self._current = LearningMetrics(window_start_ts=time.time())
        self._last_emit_ts = time.time()
        self._history: List[LearningMetrics] = []
        self._runtime: RuntimeOutcomeMetrics | None = None
        self._runtime_available = False

    async def project_runtime_outcomes(
        self, source: RuntimeOutcomeSource, *, profile_id: str,
        scope: RecordScope | None = None, limit: int = 1000, now: float | None = None,
    ) -> RuntimeOutcomeMetrics:
        """Replay persisted winners off-loop; never increment from a delivery/retry.

        Only explicit profile aggregates update the process tracker. Session reads
        return their own immutable snapshot and cannot replace another caller's
        report or leak into a later profile summary. Invalid rows are not success.
        """
        until = time.time() if now is None else now
        since = max(0.0, until - self._window_duration)
        validate_runtime_projection(profile_id, scope, since, until, limit)
        if not isinstance(source, RuntimeOutcomeSource):
            raise TypeError("Durable runtime outcome source unavailable")
        try:
            result = await asyncio.to_thread(self._read_runtime_outcomes, source,
                profile_id=profile_id, scope=scope, since=since, until=until, limit=limit)
        except Exception:
            if scope is None:
                self._runtime_available = False
            raise
        if scope is None and (self._runtime is None or result.window_end_ts >= self._runtime.window_end_ts):
            self._runtime = result
            self._runtime_available = True
        return result

    @staticmethod
    def _read_runtime_outcomes(
        source: RuntimeOutcomeSource, *, profile_id: str, scope: RecordScope | None,
        since: float, until: float, limit: int,
    ) -> RuntimeOutcomeMetrics:
        """Keep both DuckDB and bounded evidence decoding off the event loop."""
        rows = source.load_runtime_outcome_rows(
            profile_id=profile_id, scope=scope, since=since, until=until, limit=limit)
        counts = {name: 0 for name in ("executions_total", "verified_successes", "verified_outcomes",
            "assessed_outcomes", "completed", "refused", "cancelled", "failed", "satisfied",
            "violated", "unknown", "invalid_rows")}
        revisions: set[tuple[str, str]] = set()
        seen: set[str] = set()
        for row_id, skill_id, completed_at, raw in rows[:limit]:
            try:
                outcome = SkillOutcomeEvidence.from_mapping(json.loads(raw))
                invocation = outcome.invocation
                if (row_id != f"invocation:{invocation.invocation_id}" or skill_id != invocation.skill_id
                        or completed_at != outcome.completed_at or not since <= completed_at <= until
                        or invocation.scope.profile_id != profile_id
                        or not invocation.scope.workspace_id or not invocation.scope.session_id
                        or scope is not None and invocation.scope != scope or row_id in seen):
                    raise ValueError("Invalid terminal row identity or ownership")
            except (ValueError, TypeError, KeyError, AttributeError):
                counts["invalid_rows"] += 1
                continue
            seen.add(row_id)
            revisions.add((invocation.skill_id, invocation.document_digest))
            counts["executions_total"] += 1
            counts["verified_successes"] += int(outcome.verified_success)
            counts["verified_outcomes"] += int(outcome.postconditions_verified)
            counts["assessed_outcomes"] += int(outcome.task_status != "unknown")
            counts[outcome.terminal_status] += 1
            counts[outcome.task_status] += 1
        return RuntimeOutcomeMetrics(since, until, limit, truncated=len(rows) > limit,
            document_revisions_observed=len(revisions), **counts)

    def summary(self) -> dict[str, Any]:
        """Keep process events and durable verification explicitly distinct."""
        runtime = self._runtime.summary() if self._runtime is not None else {"available": False}
        if not self._runtime_available:
            runtime = {**runtime, "available": False, "stale": self._runtime is not None}
        return {**self._current.summary(), "runtime_outcomes": runtime}

    # ── Event recording ──

    def record_skill_created(self) -> None:
        self._current.skills_created += 1

    def record_skill_promoted(self) -> None:
        self._current.skills_promoted += 1

    def record_skill_demoted(self) -> None:
        self._current.skills_demoted += 1

    def record_skill_deactivated(self) -> None:
        self._current.skills_deactivated += 1

    def record_pattern_discovered(self) -> None:
        self._current.patterns_discovered += 1

    def record_pattern_accepted(self) -> None:
        self._current.patterns_accepted += 1

    def record_pattern_rejected(self) -> None:
        self._current.patterns_rejected += 1

    def record_execution(self, *, success: bool) -> None:
        self._current.executions_total += 1
        if success:
            self._current.executions_successful += 1

    def record_regression(self) -> None:
        self._current.regressions_detected += 1

    def record_task(self, *, matched_skill: bool) -> None:
        self._current.tasks_total += 1
        if matched_skill:
            self._current.tasks_matched_skill += 1

    # ── Window management ──

    def maybe_emit(self) -> Optional[Dict[str, Any]]:
        """Check if it's time to emit metrics. Returns summary or None."""
        now = time.time()
        if now - self._last_emit_ts < self._emit_interval:
            return None

        self._last_emit_ts = now
        summary = self.summary()
        logger.info("LearningEffectiveness: %s", summary)

        # Rotate window if exceeded
        if now - self._current.window_start_ts >= self._window_duration:
            self._current.window_end_ts = now
            self._history.append(self._current)
            if len(self._history) > 30:  # Keep last 30 windows
                self._history = self._history[-30:]
            self._current = LearningMetrics(window_start_ts=now)

        return summary

    @property
    def current_metrics(self) -> LearningMetrics:
        return self._current

    @property
    def history(self) -> List[LearningMetrics]:
        return self._history
