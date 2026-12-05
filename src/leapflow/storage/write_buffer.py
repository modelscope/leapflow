# Copyright (c) Alibaba, Inc. and its affiliates.
"""Batched write buffer for DuckDB stores.

High-frequency signal writes to DuckDB benefit from batching:
- Reduces WAL pressure and MVCC overhead
- Provides resilience against transient lock errors
- Flushes on count threshold OR timer, whichever fires first

Each store that does frequent inserts should use ``WriteBuffer`` to
accumulate operations and flush them as a batch.

Additionally provides ``execute_with_retry`` for stores that need
jitter-based retry on individual write operations.
"""
from __future__ import annotations

import logging
import os
import random
import time
from typing import Any, Callable, List, Tuple

import duckdb

from leapflow.storage.duckdb_connect import is_lock_error

logger = logging.getLogger(__name__)

_WRITE_RETRIES = int(os.getenv("LEAPFLOW_DB_WRITE_RETRIES", "10"))
_JITTER_MIN_MS = float(os.getenv("LEAPFLOW_DB_JITTER_MIN_MS", "15"))
_JITTER_MAX_MS = float(os.getenv("LEAPFLOW_DB_JITTER_MAX_MS", "120"))


def execute_with_retry(
    conn: duckdb.DuckDBPyConnection,
    sql: str,
    params: Any = None,
    *,
    retries: int = _WRITE_RETRIES,
    jitter_ms: Tuple[float, float] = (_JITTER_MIN_MS, _JITTER_MAX_MS),
    retry_if: Callable[[Exception], bool] | None = None,
) -> None:
    """Execute an autocommit write with bounded retry on locks or MVCC conflicts.

    Idempotent callers may declare an additional transient conflict predicate.
    Raises the original exception if retries expire or no predicate accepts it.
    """
    for attempt in range(retries):
        try:
            if params:
                conn.execute(sql, params)
            else:
                conn.execute(sql)
            return
        except Exception as exc:
            conflict = isinstance(exc, duckdb.TransactionException) and "conflict" in str(exc).lower()
            retryable = is_lock_error(exc) or conflict or (retry_if is not None and retry_if(exc))
            if retryable and attempt < retries - 1:
                jitter = random.uniform(*jitter_ms) / 1000
                time.sleep(jitter)
                continue
            raise


def transaction_with_retry(
    conn: duckdb.DuckDBPyConnection,
    operation: Callable[[], None],
    *,
    retries: int = _WRITE_RETRIES,
    jitter_ms: Tuple[float, float] = (_JITTER_MIN_MS, _JITTER_MAX_MS),
) -> None:
    """Retry an entire database-only transaction after rolling back an MVCC conflict."""
    for attempt in range(retries):
        conn.execute("BEGIN TRANSACTION")
        try:
            operation()
            conn.execute("COMMIT")
            return
        except Exception as exc:
            conn.execute("ROLLBACK")
            conflict = isinstance(exc, duckdb.TransactionException) and "conflict" in str(exc).lower()
            if not (is_lock_error(exc) or conflict) or attempt == retries - 1:
                raise
            time.sleep(random.uniform(*jitter_ms) / 1000)


_Op = Tuple[str, str, Any]  # (op_tag, sql, params)


class WriteBuffer:
    """Time-and-count gated write buffer.

    Accumulates ``(tag, sql, params)`` tuples and flushes them as a
    batch when either the count threshold or the timer fires.

    Parameters
    ----------
    connection : callable returning duckdb.DuckDBPyConnection
        Resolved on every flush rather than held, because the holder hands out a
        different connection per thread and a buffer flushed from a worker must not
        reuse the event loop's. See ``LocalConnectionHolder.connection``.
    max_count : int
        Flush when the buffer reaches this many operations.
    max_interval_s : float
        Flush when this many seconds have elapsed since the last flush.
    max_capacity : int
        Hard cap on buffer size; oldest entries are dropped when exceeded.
    """

    def __init__(
        self,
        connection: Callable[[], duckdb.DuckDBPyConnection],
        *,
        max_count: int = 100,
        max_interval_s: float = 0.5,
        max_capacity: int = 2000,
    ) -> None:
        self._connection = connection
        self._max_count = max_count
        self._max_interval_s = max_interval_s
        self._max_capacity = max_capacity
        self._buffer: List[_Op] = []
        self._last_flush: float = time.monotonic()

    @property
    def pending(self) -> int:
        return len(self._buffer)

    def append(self, tag: str, sql: str, params: Any = None) -> None:
        """Add an operation to the buffer, flushing if thresholds are met."""
        self._buffer.append((tag, sql, params))
        if len(self._buffer) > self._max_capacity:
            self._buffer.pop(0)
        if self._should_flush():
            self.flush()

    def _should_flush(self) -> bool:
        if len(self._buffer) >= self._max_count:
            return True
        if time.monotonic() - self._last_flush >= self._max_interval_s:
            return True
        return False

    def flush(self) -> int:
        """Execute all buffered operations. Returns count flushed."""
        if not self._buffer:
            return 0

        flushed = 0
        remaining: List[_Op] = []
        connection = self._connection()
        for tag, sql, params in self._buffer:
            try:
                execute_with_retry(connection, sql, params)
                flushed += 1
            except Exception as exc:
                if is_lock_error(exc):
                    logger.warning("write_buffer: transient flush failed for %s: %s", tag, exc)
                    remaining.append((tag, sql, params))
                    continue
                logger.error(
                    "write_buffer: dropping permanent failed op %s: %s",
                    tag,
                    exc,
                )

        self._buffer = remaining
        self._last_flush = time.monotonic()
        if flushed:
            logger.debug("write_buffer: flushed %d ops, %d remaining", flushed, len(remaining))
        return flushed
