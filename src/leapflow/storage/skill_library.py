# Copyright (c) Alibaba, Inc. and its affiliates.
"""Persistent skill library and update suggestion store.

Stores distilled skills durably so the active learning system can compare
new observations against the existing skill repertoire.  Follows the same
DuckDB patterns as ``imitation/store.py``.

Extended to support the parameterized Skill framework (P2.1).
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union


from leapflow.domain.events import RecordScope
from leapflow.domain.skill_types import (
    AnchorCandidate,
    DistillationCandidate,
    RecoveryEvent,
    SkillOutcomeEvidence,
)
from leapflow.storage.connection import ConnectionHolder, LocalConnectionHolder
from leapflow.storage.write_buffer import execute_with_retry

if TYPE_CHECKING:
    from leapflow.skills.registry import Skill

logger = logging.getLogger(__name__)


# ── Data models ──


@dataclass
class StoredSkill:
    """A distilled skill persisted in the library."""

    skill_id: str = ""
    title: str = ""
    trigger_phrases: List[str] = field(default_factory=list)
    steps: List[str] = field(default_factory=list)
    parameters: List[Dict[str, str]] = field(default_factory=list)
    pre_conditions: List[str] = field(default_factory=list)
    post_conditions: List[str] = field(default_factory=list)
    app_sequence: List[str] = field(default_factory=list)
    action_names: List[str] = field(default_factory=list)
    source_trajectory_id: str = ""
    source_episode_id: str = ""
    confidence: float = 0.0
    version: int = 1
    status: str = "active"
    created_at: float = 0.0
    updated_at: float = 0.0


@dataclass
class SkillExecution:
    """Records one feedback observation of a stored skill."""

    execution_id: str = ""
    skill_id: str = ""
    trajectory_id: str = ""
    episode_id: str = ""
    similarity_score: float = 0.0
    diff_hash: str = ""
    diff_summary: Dict[str, Any] = field(default_factory=dict)
    verdict: str = ""
    created_at: float = 0.0
    runtime_outcome: Optional[SkillOutcomeEvidence] = None


@dataclass
class SkillUpdateSuggestion:
    """A pending suggestion to update an existing skill."""

    suggestion_id: str = ""
    existing_skill_id: str = ""
    existing_skill_title: str = ""
    new_candidate_json: str = ""
    similarity_score: float = 0.0
    similarity_details: Dict[str, Any] = field(default_factory=dict)
    suggestion_type: str = "update_existing"
    proposed_changes: Dict[str, Any] = field(default_factory=dict)
    status: str = "pending"
    source_trajectory_id: str = ""
    source_episode_id: str = ""
    created_at: float = 0.0
    resolved_at: Optional[float] = None


# ── Store ──


def _suggestion_scope_clause(scope: RecordScope | None) -> tuple[str, list[str]]:
    """Filter private receipts before LIMIT; None is reserved for internal workers."""
    if scope is None:
        return "", []
    # Both journal families carry an exact caller scope in existing JSON fields.
    # Missing/malformed ownership on a private family must not become global.
    public = ("suggestion_type NOT IN ('runtime_refinement', 'media_contribution') "
              "AND NOT json_exists(proposed_changes, '$.runtime_evidence') "
              "AND NOT json_exists(proposed_changes, '$.media_evidence')")
    if not all((scope.profile_id, scope.workspace_id, scope.session_id)):
        return " AND (" + public + ")", []
    owners = []
    present = []
    params = []
    for family in ("runtime_evidence", "media_evidence"):
        exists = f"json_exists(proposed_changes, '$.{family}')"
        present.append(exists)
        fields = []
        for key in ("profile_id", "workspace_id", "session_id"):
            fields.append(f"json_extract_string(proposed_changes, '$.{family}.scope.{key}') = ?")
            params.append(getattr(scope, key))
        owners.append("(NOT " + exists + " OR (" + " AND ".join(fields) + "))")
    private = " AND ".join([
        "(" + " OR ".join(present) + ")",
        *owners,
        "(suggestion_type != 'runtime_refinement' OR " + present[0] + ")",
        "(suggestion_type != 'media_contribution' OR " + present[1] + ")",
    ])
    return " AND (" + public + " OR (" + private + "))", params


class SkillLibraryStore:
    """DuckDB-backed CRUD for the skill library and suggestion queue.

    Accepts ``ConnectionHolder`` (shared) or legacy ``Path``.
    """

    def __init__(
        self,
        source: Union[ConnectionHolder, Path],
        *,
        audit_logger: Optional[Any] = None,
    ) -> None:
        self._owns_holder = isinstance(source, Path)
        if self._owns_holder:
            source = LocalConnectionHolder(source)
        self._holder = source
        self._audit_logger = audit_logger
        self._init_schema()

    @property
    def _con(self) -> Any:
        """Resolve per call, so each thread gets its own cursor.

        See ``LocalConnectionHolder.connection``: the value is thread-specific, so
        caching it puts two threads on one connection and the second blocks inside
        DuckDB until the first query ends -- freezing the event loop when it is one
        of them.
        """
        return self._holder.connection

    def close(self) -> None:
        if self._owns_holder:
            self._holder.close()

    # ── Schema ──

    def _init_schema(self) -> None:
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS leap_skill_library (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                trigger_phrases TEXT,
                steps TEXT,
                parameters TEXT,
                pre_conditions TEXT,
                post_conditions TEXT,
                app_sequence TEXT,
                action_names TEXT,
                source_trajectory_id TEXT,
                source_episode_id TEXT,
                confidence DOUBLE,
                version INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'active',
                created_at DOUBLE NOT NULL,
                updated_at DOUBLE NOT NULL
            )
        """)
        # Extended schema for parameterized skill framework (P2.1)
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS leap_parameterized_skills (
                name TEXT PRIMARY KEY,
                description TEXT NOT NULL,
                parameters TEXT,
                preconditions TEXT,
                postconditions TEXT,
                triggers TEXT,
                source TEXT DEFAULT 'builtin',
                source_trajectory_id TEXT,
                source_episode_id TEXT,
                confidence DOUBLE DEFAULT 1.0,
                version INTEGER DEFAULT 1,
                code TEXT,
                created_at DOUBLE,
                updated_at DOUBLE,
                is_active BOOLEAN DEFAULT TRUE
            )
        """)
        self._con.execute(
            "CREATE INDEX IF NOT EXISTS idx_param_skill_active "
            "ON leap_parameterized_skills(is_active)"
        )
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS leap_skill_suggestion (
                id TEXT PRIMARY KEY,
                existing_skill_id TEXT NOT NULL,
                existing_skill_title TEXT,
                new_candidate_json TEXT NOT NULL,
                similarity_score DOUBLE NOT NULL,
                similarity_details TEXT,
                suggestion_type TEXT NOT NULL,
                proposed_changes TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                source_trajectory_id TEXT,
                source_episode_id TEXT,
                created_at DOUBLE NOT NULL,
                resolved_at DOUBLE
            )
        """)
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS leap_skill_execution (
                id TEXT PRIMARY KEY,
                skill_id TEXT NOT NULL,
                trajectory_id TEXT NOT NULL,
                episode_id TEXT NOT NULL,
                similarity_score DOUBLE NOT NULL,
                diff_hash TEXT NOT NULL,
                diff_summary TEXT,
                verdict TEXT NOT NULL,
                created_at DOUBLE NOT NULL
            )
        """)
        self._con.execute("ALTER TABLE leap_skill_execution ADD COLUMN IF NOT EXISTS runtime_outcome TEXT DEFAULT ''")
        self._con.execute(
            "CREATE INDEX IF NOT EXISTS idx_exec_skill "
            "ON leap_skill_execution(skill_id)"
        )
        self._con.execute(
            "CREATE INDEX IF NOT EXISTS idx_exec_hash "
            "ON leap_skill_execution(diff_hash)"
        )
        self._con.execute(
            "CREATE INDEX IF NOT EXISTS idx_skill_status "
            "ON leap_skill_library(status)"
        )
        self._con.execute(
            "CREATE INDEX IF NOT EXISTS idx_suggestion_status "
            "ON leap_skill_suggestion(status)"
        )

    # ── Skill CRUD ──

    def save_skill(self, skill: StoredSkill) -> None:
        now = time.time()
        execute_with_retry(
            self._con,
            "INSERT OR REPLACE INTO leap_skill_library VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                skill.skill_id,
                skill.title,
                _dumps(skill.trigger_phrases),
                _dumps(skill.steps),
                _dumps(skill.parameters),
                _dumps(skill.pre_conditions),
                _dumps(skill.post_conditions),
                _dumps(skill.app_sequence),
                _dumps(skill.action_names),
                skill.source_trajectory_id,
                skill.source_episode_id,
                skill.confidence,
                skill.version,
                skill.status,
                skill.created_at or now,
                now,
            ],
        )

    def load_skill(self, skill_id: str) -> Optional[StoredSkill]:
        rows = self._con.execute(
            "SELECT * FROM leap_skill_library WHERE id = ?",
            [skill_id],
        ).fetchall()
        return _row_to_skill(rows[0]) if rows else None

    def load_all_active(self) -> List[StoredSkill]:
        rows = self._con.execute(
            "SELECT * FROM leap_skill_library WHERE status = 'active' "
            "ORDER BY updated_at DESC",
        ).fetchall()
        return [_row_to_skill(r) for r in rows]

    def load_skill_by_title(self, title: str) -> Optional[StoredSkill]:
        """Find a stored skill by title (case-insensitive)."""
        rows = self._con.execute(
            "SELECT * FROM leap_skill_library WHERE title ILIKE ? LIMIT 1",
            [title],
        ).fetchall()
        return _row_to_skill(rows[0]) if rows else None

    def update_skill(self, skill: StoredSkill) -> None:
        """Persist an updated skill (caller sets version and fields)."""
        self.save_skill(skill)

    def save_from_candidate(
        self,
        candidate: DistillationCandidate,
        app_sequence: List[str],
        action_names: List[str],
    ) -> StoredSkill:
        now = time.time()
        skill = StoredSkill(
            skill_id=uuid.uuid4().hex[:16],
            title=candidate.title,
            trigger_phrases=list(candidate.trigger_phrases),
            steps=list(candidate.steps),
            parameters=list(candidate.parameters),
            pre_conditions=list(candidate.pre_conditions),
            post_conditions=list(candidate.post_conditions),
            app_sequence=app_sequence,
            action_names=action_names,
            source_trajectory_id=candidate.source_trajectory_id,
            source_episode_id=candidate.source_episode_id,
            confidence=candidate.confidence,
            version=1,
            status="active",
            created_at=now,
            updated_at=now,
        )
        self.save_skill(skill)
        logger.info("skill_library.new id=%s title=%s", skill.skill_id, skill.title)
        return skill

    # ── Suggestion CRUD ──

    def save_suggestion(self, s: SkillUpdateSuggestion) -> None:
        execute_with_retry(
            self._con,
            "INSERT INTO leap_skill_suggestion VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT (id) DO UPDATE SET existing_skill_id=excluded.existing_skill_id, "
            "existing_skill_title=excluded.existing_skill_title, new_candidate_json=excluded.new_candidate_json, "
            "similarity_score=excluded.similarity_score, similarity_details=excluded.similarity_details, "
            "suggestion_type=excluded.suggestion_type, proposed_changes=excluded.proposed_changes, "
            "status=excluded.status, source_trajectory_id=excluded.source_trajectory_id, "
            "source_episode_id=excluded.source_episode_id, resolved_at=excluded.resolved_at "
            "WHERE leap_skill_suggestion.status = 'pending'",
            [
                s.suggestion_id,
                s.existing_skill_id,
                s.existing_skill_title,
                s.new_candidate_json,
                s.similarity_score,
                _dumps(s.similarity_details),
                s.suggestion_type,
                _dumps(s.proposed_changes),
                s.status,
                s.source_trajectory_id,
                s.source_episode_id,
                s.created_at or time.time(),
                s.resolved_at,
            ],
        )

    def load_suggestion(self, suggestion_id: str, *, scope: RecordScope | None = None) -> Optional[SkillUpdateSuggestion]:
        clause, params = _suggestion_scope_clause(scope)
        row = self._con.execute("SELECT * FROM leap_skill_suggestion WHERE id = ?" + clause,
                                [suggestion_id, *params]).fetchone()
        return _row_to_suggestion(row) if row else None

    def document_revisions(self, skill_id: str = "") -> List[SkillUpdateSuggestion]:
        """Accepted revision receipts in the existing suggestion journal."""
        rows = self._con.execute(
            "SELECT * FROM leap_skill_suggestion WHERE status IN ('accepted', 'approved') "
            "AND (? = '' OR existing_skill_id = ?) ORDER BY created_at, id", [skill_id, skill_id],
        ).fetchall()
        return [s for row in rows if (s := _row_to_suggestion(row)).proposed_changes.get("document_revision")]

    def accept_document_revision(self, suggestion_id: str, changes: Dict[str, Any]) -> None:
        """Persist the explicit acceptance before touching published document bytes."""
        connection = self._con
        execute_with_retry(
            connection,
            "UPDATE leap_skill_suggestion SET proposed_changes = ?, status = 'accepted' "
            "WHERE id = ? AND status = 'pending' RETURNING id", [_dumps(changes), suggestion_id],
        )
        row = connection.fetchone()
        if row is None:
            raise ValueError("Suggestion is no longer pending; reload it before accepting")

    def load_pending_suggestions(self, *, limit: int = 20, scope: RecordScope | None = None) -> List[SkillUpdateSuggestion]:
        clause, params = _suggestion_scope_clause(scope)
        rows = self._con.execute(
            "SELECT * FROM leap_skill_suggestion WHERE status = 'pending'" + clause +
            " ORDER BY created_at DESC LIMIT ?", [*params, max(0, int(limit))],
        ).fetchall()
        return [_row_to_suggestion(r) for r in rows]

    def query_suggestions(self, limit: int = 20, *, scope: RecordScope | None = None) -> List[Dict[str, Any]]:
        """Return recent skill update suggestions as plain dicts for display.

        Includes resolved + pending entries (most recent first).  Each dict
        carries the candidate title (parsed from the stored JSON) so callers
        can render a compact pending-suggestions list without rehydrating a
        full :class:`DistillationCandidate`.
        """
        clause, params = _suggestion_scope_clause(scope)
        rows = self._con.execute(
            "SELECT * FROM leap_skill_suggestion WHERE TRUE" + clause +
            " ORDER BY created_at DESC LIMIT ?", [*params, max(0, int(limit))],
        ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            sug = _row_to_suggestion(r)
            candidate_title = ""
            if sug.new_candidate_json:
                try:
                    candidate_title = json.loads(sug.new_candidate_json).get(
                        "title", ""
                    )
                except (json.JSONDecodeError, AttributeError):
                    candidate_title = ""
            out.append({
                "suggestion_id": sug.suggestion_id,
                "candidate_title": candidate_title,
                "existing_skill_id": sug.existing_skill_id,
                "existing_skill_title": sug.existing_skill_title,
                "similarity_score": sug.similarity_score,
                "suggestion_type": sug.suggestion_type,
                "status": sug.status,
                "created_at": sug.created_at,
            })
        return out

    def count_pending(self, *, scope: RecordScope | None = None) -> int:
        clause, params = _suggestion_scope_clause(scope)
        result = self._con.execute(
            "SELECT COUNT(*) FROM leap_skill_suggestion WHERE status = 'pending'" + clause, params,
        ).fetchone()
        return int(result[0]) if result else 0

    def resolve_suggestion(self, suggestion_id: str, status: str, *, scope: RecordScope | None = None) -> None:
        if scope is not None and self.load_suggestion(suggestion_id, scope=scope) is None:
            raise ValueError("Suggestion is unavailable in this caller's scope")
        execute_with_retry(
            self._con,
            "UPDATE leap_skill_suggestion SET status = ?, resolved_at = ? WHERE id = ? "
            "AND (status = 'pending' OR (status = 'accepted' AND ? = 'approved'))",
            [status, time.time(), suggestion_id, status],
        )

    # ── Execution log CRUD ──

    def save_execution(self, execution: SkillExecution) -> None:
        import duckdb

        # Legacy structural observations remain editable. Terminal invocation
        # evidence is append-once and can never be overwritten by a later review.
        conflict = ("DO NOTHING" if execution.runtime_outcome is not None else
                    "DO UPDATE SET skill_id=excluded.skill_id, trajectory_id=excluded.trajectory_id, "
                    "episode_id=excluded.episode_id, similarity_score=excluded.similarity_score, "
                    "diff_hash=excluded.diff_hash, diff_summary=excluded.diff_summary, "
                    "verdict=excluded.verdict, created_at=excluded.created_at "
                    "WHERE leap_skill_execution.runtime_outcome = '' AND leap_skill_execution.verdict <> 'internal_defect'")
        execute_with_retry(
            self._con,
            "INSERT INTO leap_skill_execution "
            "(id, skill_id, trajectory_id, episode_id, similarity_score, diff_hash, diff_summary, verdict, created_at, runtime_outcome) "
            "VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT (id) " + conflict,
            [
                execution.execution_id,
                execution.skill_id,
                execution.trajectory_id,
                execution.episode_id,
                execution.similarity_score,
                execution.diff_hash,
                _dumps(execution.diff_summary),
                execution.verdict,
                execution.created_at or time.time(),
                _dumps(execution.runtime_outcome.to_dict()) if execution.runtime_outcome else "",
            ],
            # DuckDB may detect the same primary key before a competing cursor's
            # commit is visible. Retry only that append-once identity, not other
            # UNIQUE/NOT NULL constraints or ordinary structural updates.
            retry_if=lambda exc: execution.runtime_outcome is not None and (
                isinstance(exc, duckdb.ConstraintException)
                and f'Duplicate key "id: {execution.execution_id}"' in str(exc)
                or isinstance(exc, duckdb.TransactionException)
                and f'duplicate key "{execution.execution_id}"' in str(exc)
            ),
        )

    def save_runtime_outcome(self, outcome: SkillOutcomeEvidence) -> None:
        """Append one terminal revision record without replacing structural verdicts."""
        invocation = outcome.invocation
        existing = self.load_runtime_outcome(invocation.invocation_id, scope=invocation.scope)
        if existing is None:
            self.save_execution(SkillExecution(
                execution_id=f"invocation:{invocation.invocation_id}", skill_id=invocation.skill_id,
                created_at=outcome.completed_at, runtime_outcome=outcome,
            ))
            existing = self.load_runtime_outcome(invocation.invocation_id, scope=invocation.scope)
        # ON CONFLICT success alone is insufficient: the winner must have this
        # exact frozen invocation, including caller, revision and parameters.
        if existing is None or existing.invocation != invocation:
            raise ValueError("Terminal evidence conflicts with the exact invocation identity")

    def load_runtime_outcome(self, invocation_id: str, *, scope: Any) -> Optional[SkillOutcomeEvidence]:
        """Dereference exact terminal evidence only for its originating caller."""
        row = self._con.execute("SELECT runtime_outcome FROM leap_skill_execution WHERE id = ?",
                                [f"invocation:{invocation_id}"]).fetchone()
        if not row or not row[0]:
            return None
        outcome = SkillOutcomeEvidence.from_mapping(json.loads(row[0]))
        if outcome.invocation.invocation_id != invocation_id or outcome.invocation.scope != scope:
            raise ValueError("Runtime outcome invocation does not belong to this caller")
        return outcome

    def load_runtime_outcome_rows(
        self, *, profile_id: str, scope: RecordScope | None,
        since: float, until: float, limit: int,
    ) -> list[tuple[str, str, float, str]]:
        """Read persisted terminal winners, with ownership/time filters before LIMIT.

        The extra row is a truncation sentinel, not an additional assessed outcome.
        TRY_CAST excludes corrupt/legacy ownership rather than leaking it into a
        profile or starving the requested session with foreign recent rows.
        """
        from leapflow.learning.effectiveness import validate_runtime_projection

        validate_runtime_projection(profile_id, scope, since, until, limit)
        clauses = ["json_extract_string(evidence, '$.invocation.scope.profile_id') = ?",
                   "coalesce(json_extract_string(evidence, '$.invocation.scope.workspace_id'), '') <> ''",
                   "coalesce(json_extract_string(evidence, '$.invocation.scope.session_id'), '') <> ''"]
        params: list[Any] = [since, until, profile_id]
        if scope is not None:
            for key in ("workspace_id", "session_id"):
                clauses.append(f"json_extract_string(evidence, '$.invocation.scope.{key}') = ?")
                params.append(getattr(scope, key))
        params.append(limit + 1)
        return self._con.execute(
            "WITH terminal AS (SELECT id, skill_id, created_at, runtime_outcome, "
            "TRY_CAST(runtime_outcome AS JSON) AS evidence FROM leap_skill_execution "
            "WHERE runtime_outcome <> '' AND created_at >= ? AND created_at <= ?) "
            "SELECT id, skill_id, created_at, runtime_outcome FROM terminal WHERE "
            + " AND ".join(clauses) + " ORDER BY created_at DESC, id DESC LIMIT ?",
            params,
        ).fetchall()

    def record_document_defect(self, defect: Any) -> None:
        """Persist only validator-owned structural defects, once per exact digest.

        Runtime/tool failures do not identify a broken procedure. Neither editable
        frontmatter nor a model's proposed correction can freeze a revision.
        """
        from leapflow.skills.injector import DocumentContractDefect

        if not isinstance(defect, DocumentContractDefect):
            raise TypeError("A document validator defect is required")
        execute_with_retry(self._con,
            "INSERT INTO leap_skill_execution "
            "(id, skill_id, trajectory_id, episode_id, similarity_score, diff_hash, diff_summary, verdict, created_at, runtime_outcome) "
            "VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT (id) DO NOTHING",
            [f"document_defect:{defect.skill_id}:{defect.digest}", defect.skill_id, "", "", 0.0,
             defect.digest, _dumps({"source": "document_contract_validator", "reason": str(defect),
                                  "document_digest": defect.digest}), "internal_defect", time.time(), ""],
        )

    def document_maturity(self, skill_id: str, document_digest: str, *, policy: Any = None) -> Dict[str, Any]:
        """Replay durable exact-digest outcomes with the existing lifecycle policy.

        This projection is skill maturity only; it never touches plugin trust,
        content revision, extraction confidence, or downstream approval gates.
        """
        from leapflow.learning.skill_outcome import project_document_maturity

        rows = self._con.execute(
            "SELECT runtime_outcome FROM leap_skill_execution WHERE skill_id = ? AND runtime_outcome <> '' ORDER BY created_at, id",
            [skill_id],
        ).fetchall()
        defects = self._con.execute(
            "SELECT id FROM leap_skill_execution WHERE skill_id = ? AND diff_hash = ? "
            "AND verdict = 'internal_defect' AND runtime_outcome = '' AND id = ?",
            [skill_id, document_digest, f"document_defect:{skill_id}:{document_digest}"],
        ).fetchall()
        return project_document_maturity((row[0] for row in rows), document_digest,
            policy=policy, structural_defect=bool(defects))

    def load_executions(
        self, skill_id: str, *, limit: int = 20
    ) -> List[SkillExecution]:
        rows = self._con.execute(
            "SELECT * FROM leap_skill_execution "
            "WHERE skill_id = ? ORDER BY created_at DESC "
            f"LIMIT {int(limit)}",
            [skill_id],
        ).fetchall()
        return [_row_to_execution(r) for r in rows]

    def count_by_diff_hash(self, skill_id: str, diff_hash: str) -> int:
        result = self._con.execute(
            "SELECT COUNT(*) FROM leap_skill_execution "
            "WHERE skill_id = ? AND diff_hash = ?",
            [skill_id, diff_hash],
        ).fetchone()
        return int(result[0]) if result else 0

    def compute_skill_health(
        self, skill_id: str, *, recent_window: int = 10
    ) -> Dict[str, Any]:
        """Aggregate execution history into a health profile for the skill.

        Returns dict with success_rate, recent_regression_count,
        context_diversity, total_executions. Safe to call on unknown skill_id.
        """
        execs = self.load_executions(skill_id, limit=200)
        if not execs:
            return {
                "success_rate": 0.0,
                "recent_regression_count": 0,
                "context_diversity": 0,
                "total_executions": 0,
            }

        runtime = [e for e in execs if e.runtime_outcome is not None]
        structural = [e for e in execs if e.runtime_outcome is None]
        successes = sum(1 for e in runtime if e.runtime_outcome.verified_success)
        recent = structural[:recent_window]
        regressions = sum(1 for e in recent if e.verdict == "regressed")
        contexts = {
            e.diff_summary.get("app_context", "")
            for e in execs
            if isinstance(e.diff_summary, dict) and e.diff_summary.get("app_context")
        }

        return {
            "success_rate": successes / len(runtime) if runtime else 0.0,
            "verified_successes": successes,
            "verification_coverage": sum(
                e.runtime_outcome.postconditions_verified for e in runtime
            ) / len(runtime) if runtime else 0.0,
            "assessment_coverage": sum(e.runtime_outcome.task_status != "unknown" for e in runtime) / len(runtime) if runtime else 0.0,
            "structural_agreement_rate": sum(e.verdict in ("improved", "unchanged") for e in structural) / len(structural) if structural else 0.0,
            "recent_regression_count": regressions,
            "context_diversity": len(contexts),
            "total_executions": len(execs),
        }

    # ── Parameterized Skill CRUD (P2.1) ──

    def save_parameterized_skill(
        self, skill: Skill, code: Optional[str] = None
    ) -> None:
        """Persist a parameterized Skill to durable storage."""
        now = time.time()
        params_json = _dumps(
            [{"name": p.name, "type": p.type, "required": p.required,
              "default": p.default, "description": p.description}
             for p in skill.parameters]
        )
        execute_with_retry(
            self._con,
            "INSERT OR REPLACE INTO leap_parameterized_skills VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                skill.name,
                skill.description,
                params_json,
                _dumps(skill.preconditions),
                _dumps(skill.postconditions),
                _dumps(skill.triggers),
                skill.metadata.source,
                skill.metadata.source_trajectory_id,
                skill.metadata.source_episode_id,
                skill.metadata.confidence,
                skill.metadata.version,
                code,
                skill.metadata.created_at,
                now,
                True,
            ],
        )
        logger.debug("skill_library.save_parameterized name=%s v%d", skill.name, skill.metadata.version)

    def load_parameterized_skill(self, name: str) -> Optional[Dict[str, Any]]:
        """Load a parameterized skill record by name. Returns raw dict or None."""
        rows = self._con.execute(
            "SELECT * FROM leap_parameterized_skills WHERE name = ?",
            [name],
        ).fetchall()
        if not rows:
            return None
        return _row_to_param_skill(rows[0])

    def load_all_active_parameterized(self) -> List[Dict[str, Any]]:
        """Load all active parameterized skills."""
        rows = self._con.execute(
            "SELECT * FROM leap_parameterized_skills WHERE is_active = TRUE "
            "ORDER BY updated_at DESC",
        ).fetchall()
        return [_row_to_param_skill(r) for r in rows]

    def deactivate_parameterized(self, name: str) -> bool:
        """Soft-delete a parameterized skill. Returns True if it existed."""
        execute_with_retry(
            self._con,
            "UPDATE leap_parameterized_skills SET is_active = FALSE, updated_at = ? "
            "WHERE name = ? AND is_active = TRUE",
            [time.time(), name],
        )
        # Check if row existed
        check = self._con.execute(
            "SELECT 1 FROM leap_parameterized_skills WHERE name = ?", [name]
        ).fetchone()
        return check is not None

    def update_skill_confidence(self, name: str, confidence: float) -> None:
        """Update confidence for a parameterized skill by name."""
        execute_with_retry(
            self._con,
            "UPDATE leap_parameterized_skills "
            "SET confidence = ?, updated_at = ? WHERE name = ?",
            [confidence, time.time(), name],
        )

    def update_parameterized_version(
        self, name: str, new_code: str
    ) -> int:
        """Bump version and update code. Returns new version number."""
        row = self._con.execute(
            "SELECT version FROM leap_parameterized_skills WHERE name = ?",
            [name],
        ).fetchone()
        if row is None:
            raise KeyError(f"Parameterized skill '{name}' not found")
        new_version = row[0] + 1
        execute_with_retry(
            self._con,
            "UPDATE leap_parameterized_skills "
            "SET version = ?, code = ?, updated_at = ? WHERE name = ?",
            [new_version, new_code, time.time(), name],
        )
        return new_version

    def search_parameterized_by_trigger(self, phrase: str) -> List[Dict[str, Any]]:
        """Search active parameterized skills by trigger phrase token overlap."""
        all_active = self.load_all_active_parameterized()
        phrase_tokens = _tokenize_phrase(phrase)
        if not phrase_tokens:
            return all_active

        scored: List[tuple[float, Dict[str, Any]]] = []
        for rec in all_active:
            triggers = rec.get("triggers", [])
            if not triggers:
                continue
            best = 0.0
            for t in triggers:
                t_tokens = _tokenize_phrase(t)
                if t_tokens:
                    overlap = len(phrase_tokens & t_tokens) / min(
                        len(phrase_tokens), len(t_tokens)
                    )
                    best = max(best, overlap)
            if best > 0.0:
                scored.append((best, rec))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [rec for _, rec in scored]

    # ── Audit history query ──

    def query_history(
        self, skill_name: Optional[str] = None, limit: int = 20
    ) -> List[dict]:
        """Recent execution events for a skill (or all skills) from audit log.

        Pulls records prefixed with ``skill.execute`` from the configured
        :class:`AuditLogger` and optionally filters by ``skill`` field.  Returns
        records in descending time order, capped at ``limit``.
        """
        if self._audit_logger is None:
            return []
        # Fetch a generous window to allow post-filtering by skill name.
        raw_limit = max(limit * 5, limit) if skill_name else limit
        try:
            records = self._audit_logger.query(
                event_prefix="skill.execute", limit=raw_limit,
            )
        except Exception as e:
            logger.debug("skill_library.query_history_failed error=%s", e)
            return []

        if skill_name:
            records = [r for r in records if r.get("skill") == skill_name]

        # AuditLogger returns chronological order; reverse for newest-first.
        records = list(reversed(records))
        return records[:limit]


# ── Helpers ──


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _loads(val: Any) -> Any:
    if val is None:
        return []
    if isinstance(val, (list, dict)):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return []
    return []


def _row_to_skill(r: tuple) -> StoredSkill:
    return StoredSkill(
        skill_id=r[0],
        title=r[1],
        trigger_phrases=_loads(r[2]),
        steps=_loads(r[3]),
        parameters=_loads(r[4]),
        pre_conditions=_loads(r[5]),
        post_conditions=_loads(r[6]),
        app_sequence=_loads(r[7]),
        action_names=_loads(r[8]),
        source_trajectory_id=r[9] or "",
        source_episode_id=r[10] or "",
        confidence=r[11] or 0.0,
        version=r[12] or 1,
        status=r[13] or "active",
        created_at=r[14] or 0.0,
        updated_at=r[15] or 0.0,
    )


def _row_to_suggestion(r: tuple) -> SkillUpdateSuggestion:
    return SkillUpdateSuggestion(
        suggestion_id=r[0],
        existing_skill_id=r[1],
        existing_skill_title=r[2] or "",
        new_candidate_json=r[3] or "",
        similarity_score=r[4] or 0.0,
        similarity_details=_loads(r[5]) if r[5] else {},
        suggestion_type=r[6] or "",
        proposed_changes=_loads(r[7]) if r[7] else {},
        status=r[8] or "pending",
        source_trajectory_id=r[9] or "",
        source_episode_id=r[10] or "",
        created_at=r[11] or 0.0,
        resolved_at=r[12],
    )


def _row_to_execution(r: tuple) -> SkillExecution:
    return SkillExecution(
        execution_id=r[0],
        skill_id=r[1],
        trajectory_id=r[2],
        episode_id=r[3],
        similarity_score=r[4] or 0.0,
        diff_hash=r[5] or "",
        diff_summary=_loads(r[6]) if r[6] else {},
        verdict=r[7] or "",
        created_at=r[8] or 0.0,
        runtime_outcome=SkillOutcomeEvidence.from_mapping(json.loads(r[9])) if len(r) > 9 and r[9] else None,
    )


def serialize_candidate(c: DistillationCandidate) -> str:
    return json.dumps({
        "title": c.title,
        "trigger_phrases": c.trigger_phrases,
        "steps": c.steps,
        "parameters": c.parameters,
        "pre_conditions": c.pre_conditions,
        "post_conditions": c.post_conditions,
        "source_trajectory_id": c.source_trajectory_id,
        "source_episode_id": c.source_episode_id,
        "confidence": c.confidence,
        "recovery_events": [
            {"pattern": r.pattern, "trigger_action": r.trigger_action,
             "recovery_action": r.recovery_action, "confidence": r.confidence}
            for r in c.recovery_events
        ],
        "anchor_candidates": [
            {"step_index": a.step_index, "element_label": a.element_label,
             "element_role": a.element_role, "app_bundle_id": a.app_bundle_id}
            for a in c.anchor_candidates
        ],
        "procedure_graph": c.procedure_graph,
        "error_handling": c.error_handling,
    }, ensure_ascii=False)


def deserialize_candidate(raw: str) -> DistillationCandidate:
    d = json.loads(raw)
    recovery_events = [
        RecoveryEvent(**r) for r in d.get("recovery_events", [])
        if isinstance(r, dict)
    ]
    anchor_candidates = [
        AnchorCandidate(**a) for a in d.get("anchor_candidates", [])
        if isinstance(a, dict)
    ]
    return DistillationCandidate(
        title=d.get("title", ""),
        trigger_phrases=d.get("trigger_phrases", []),
        steps=d.get("steps", []),
        parameters=d.get("parameters", []),
        pre_conditions=d.get("pre_conditions", []),
        post_conditions=d.get("post_conditions", []),
        source_trajectory_id=d.get("source_trajectory_id", ""),
        source_episode_id=d.get("source_episode_id", ""),
        confidence=d.get("confidence", 0.0),
        recovery_events=recovery_events,
        anchor_candidates=anchor_candidates,
        procedure_graph=d.get("procedure_graph", ""),
        error_handling=d.get("error_handling", []),
    )


def _row_to_param_skill(r: tuple) -> Dict[str, Any]:
    """Convert a parameterized_skills row to a dict."""
    return {
        "name": r[0],
        "description": r[1],
        "parameters": _loads(r[2]),
        "preconditions": _loads(r[3]),
        "postconditions": _loads(r[4]),
        "triggers": _loads(r[5]),
        "source": r[6] or "builtin",
        "source_trajectory_id": r[7],
        "source_episode_id": r[8],
        "confidence": r[9] or 1.0,
        "version": r[10] or 1,
        "code": r[11],
        "created_at": r[12] or 0.0,
        "updated_at": r[13] or 0.0,
        "is_active": r[14] if r[14] is not None else True,
    }


def _tokenize_phrase(text: str) -> set:
    """Tokenize a phrase for trigger matching."""
    tokens = re.findall(r"[\w\u4e00-\u9fff]+", text.lower())
    return {t for t in tokens if len(t) >= 1}
