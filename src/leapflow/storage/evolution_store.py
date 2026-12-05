# Copyright (c) Alibaba, Inc. and its affiliates.
"""DuckDB persistence for EvolutionMemoryProvider — skill episodes survive restart.

Design:
- Write-behind: buffer episodes in-memory, flush to DuckDB periodically or on shutdown
- Read-through: on initialize, load recent episodes from DuckDB into in-memory provider
- Schema is managed by the shared ordered migration/bootstrap layer
- Episode payloads remain JSON-serialized inside typed skill tables
- Write-retry with jitter for concurrent access

This module does NOT replace EvolutionMemoryProvider — it augments it with persistence.
The provider remains the source-of-truth for hot data; DuckDB is cold storage.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import duckdb

from leapflow.storage.connection import ConnectionHolder, LocalConnectionHolder
from leapflow.storage.schema import ensure_schema
from leapflow.storage.write_buffer import execute_with_retry

logger = logging.getLogger(__name__)


class DuckDBEvolutionStore:
    """Persistent backing store for skill episodes.

    Accepts ``ConnectionHolder`` (shared) or legacy ``Path``.
    """

    def __init__(self, source: Union[ConnectionHolder, Path, str]) -> None:
        self._owns_holder = isinstance(source, (str, Path))
        if self._owns_holder:
            source = LocalConnectionHolder(Path(source))
        self._holder = source
        self._db_path = str(self._holder.db_path)
        ensure_schema(self._conn)

    @property
    def _conn(self) -> Any:
        """Resolve per call, so each thread gets its own cursor.

        See ``LocalConnectionHolder.connection``: the value is thread-specific, so
        caching it puts two threads on one connection and the second blocks inside
        DuckDB until the first query ends -- freezing the event loop when it is one
        of them.
        """
        return self._holder.connection

    def _execute_write(self, sql: str, params: Any = None) -> None:
        execute_with_retry(self._conn, sql, params)

    def save_episode(
        self,
        episode_id: str,
        skill_name: str,
        actions: List[Dict[str, Any]],
        outcome: str,
        reward: float,
        context: Optional[Dict[str, Any]] = None,
        timestamp: Optional[float] = None,
    ) -> bool:
        """Append terminal evidence once; return whether this call inserted it."""
        now = timestamp if timestamp is not None else time.time()
        try:
            self._execute_write(
                """
                INSERT INTO skill_episodes
                    (episode_id, skill_name, actions_json, outcome, reward, context_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (episode_id) DO NOTHING
                RETURNING episode_id
                """,
                [
                    episode_id, skill_name,
                    json.dumps(actions, ensure_ascii=False, default=str),
                    outcome, reward,
                    json.dumps(context or {}, ensure_ascii=False, default=str),
                    now,
                ],
            )
            return self._conn.fetchone() is not None
        except (duckdb.ConstraintException, duckdb.TransactionException) as exc:
            # DuckDB reports commit-time duplicate inserts with either type.
            # Only a duplicate of this durable identity is an idempotent no-op.
            if "duplicate key" in str(exc).lower() and self.get_episode(episode_id) is not None:
                return False
            raise

    def get_episode(self, episode_id: str) -> Optional[Dict[str, Any]]:
        """Read an exact identity, including episodes outside the hydration window."""
        row = self._conn.execute(
            """
            SELECT episode_id, skill_name, actions_json, outcome, reward, context_json, created_at
            FROM skill_episodes WHERE episode_id = ?
            """,
            [episode_id],
        ).fetchone()
        return self._episode_from_row(row) if row is not None else None

    def load_recent_episodes(
        self, *, limit: int = 500, min_reward: float = -1.0
    ) -> List[Dict[str, Any]]:
        """Load recent episodes for in-memory provider hydration."""
        rows = self._conn.execute(
            """
            SELECT episode_id, skill_name, actions_json, outcome, reward, context_json, created_at
            FROM skill_episodes
            WHERE reward >= ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            [min_reward, limit],
        ).fetchall()

        return [self._episode_from_row(row) for row in rows]

    @staticmethod
    def _episode_from_row(row: Any) -> Dict[str, Any]:
        try:
            actions = json.loads(row[2]) if row[2] else []
        except (json.JSONDecodeError, TypeError):
            actions = []
        try:
            context = json.loads(row[5]) if row[5] else {}
        except (json.JSONDecodeError, TypeError):
            context = {}
        return {
            "episode_id": row[0], "skill_name": row[1], "actions": actions,
            "outcome": row[3] or "", "reward": row[4] or 0.0,
            "context": context, "timestamp": row[6] or 0.0,
        }

    def save_pattern(
        self,
        pattern_id: str,
        skill_name: str,
        pattern: Dict[str, Any],
        confidence: float,
        episode_count: int,
    ) -> None:
        """Persist a generalized skill pattern."""
        self._execute_write(
            """
            INSERT INTO skill_patterns
                (pattern_id, skill_name, pattern_json, confidence, episode_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (pattern_id) DO UPDATE SET
                pattern_json = EXCLUDED.pattern_json,
                confidence = EXCLUDED.confidence,
                episode_count = EXCLUDED.episode_count
            """,
            [
                pattern_id, skill_name,
                json.dumps(pattern, ensure_ascii=False, default=str),
                confidence, episode_count, time.time(),
            ],
        )

    def prune_old_episodes(self, *, max_age_days: float = 90.0) -> int:
        """Delete episodes older than max_age_days. Returns count deleted."""
        cutoff = time.time() - (max_age_days * 86400)
        before = self._conn.execute(
            "SELECT COUNT(*) FROM skill_episodes WHERE created_at < ?", [cutoff]
        ).fetchone()[0]
        if before > 0:
            self._execute_write(
                "DELETE FROM skill_episodes WHERE created_at < ?", [cutoff]
            )
        return before

    def episode_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM skill_episodes").fetchone()
        return row[0] if row else 0

    def integrity_check(self) -> bool:
        """Verify DuckDB health by running a probe query."""
        try:
            self._conn.execute("SELECT COUNT(*) FROM skill_episodes").fetchone()
            return True
        except Exception as exc:
            logger.warning("evolution_store: integrity check failed: %s", exc)
            return False

    def close(self) -> None:
        if self._owns_holder:
            try:
                self._holder.close()
            except Exception:
                pass
