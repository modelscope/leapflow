# Copyright (c) Alibaba, Inc. and its affiliates.
"""Recovery audit system — structured logging of all recovery decisions.

Every RecoveryCoordinator.evaluate() call produces an audit entry written
to a JSONL file for post-hoc analysis, debugging, and learning.
"""
from __future__ import annotations

import json
import logging
import time
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Protocol

# Imported at runtime (no import cycle): the audit entry's annotations must stay
# resolvable for typing.get_type_hints() introspection, not just static checks.
from leapflow.engine.recovery.failure_envelope import FailureEnvelope
from leapflow.engine.recovery.recovery_budget import RecoveryBudget
from leapflow.engine.recovery.recovery_decision import RecoveryDecision

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecoveryAuditEntry:
    """Immutable audit record for one recovery decision."""

    timestamp: float
    session_id: str
    turn_id: str | int

    # Input (from FailureEnvelope)
    envelope_id: str
    failure_source: str
    failure_category: str
    failure_code: str
    recoverability: str

    # Decision (from RecoveryDecision)
    decision_id: str
    strategy_key: str
    action: str
    reason: str
    budget_cost: int = 0

    # Budget snapshot
    budget_consumed: int = 0
    budget_remaining: int = 0

    # Outcome (filled async after execution)
    outcome: str = ""           # "success" | "failure" | "timeout" | ""
    outcome_reason: str = ""
    elapsed_ms: float = 0.0

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize to JSON-safe dict. Excludes only trailing optional fields when empty."""
        d = asdict(self)
        # Only strip the optional outcome fields when they are at default/empty
        for key in ("outcome", "outcome_reason"):
            if d.get(key) == "":
                del d[key]
        if d.get("elapsed_ms") == 0.0:
            del d["elapsed_ms"]
        return d


class RecoveryAuditSink(Protocol):
    """Protocol for audit sinks. Allows different backends."""

    def record(self, entry: RecoveryAuditEntry) -> None:
        """Write an audit entry."""
        ...

    def update_outcome(self, decision_id: str, outcome: str,
                       reason: str = "", elapsed_ms: float = 0.0) -> None:
        """Update the outcome of a previously recorded decision."""
        ...


class JsonlAuditSink:
    """JSONL file-based audit sink.

    Writes one JSON line per entry to a .jsonl file.
    Thread-safe via append mode.
    """

    _MAX_IN_MEMORY = 1000  # Default configurable cap

    def __init__(self, path: Path | str | None = None, max_in_memory: int = 1000):
        self._path = Path(path) if path else None
        self._entries: deque[RecoveryAuditEntry] = deque(maxlen=max_in_memory)

    def record(self, entry: RecoveryAuditEntry) -> None:
        """Write entry to JSONL file and in-memory buffer."""
        self._entries.append(entry)
        if self._path:
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry.to_json_dict(), ensure_ascii=False))
                    f.write("\n")
            except OSError as exc:
                logger.warning("Failed to write audit entry: %s", exc)

    def update_outcome(self, decision_id: str, outcome: str,
                       reason: str = "", elapsed_ms: float = 0.0) -> None:
        """Update outcome by writing an update record."""
        update = {
            "type": "outcome_update",
            "decision_id": decision_id,
            "outcome": outcome,
            "outcome_reason": reason,
            "elapsed_ms": elapsed_ms,
            "timestamp": time.time(),
        }
        if self._path:
            try:
                with self._path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(update, ensure_ascii=False))
                    f.write("\n")
            except OSError as exc:
                logger.warning("Failed to write audit outcome: %s", exc)

    @property
    def entries(self) -> list[RecoveryAuditEntry]:
        """In-memory entries (for testing)."""
        return list(self._entries)

    def summary(self) -> dict[str, Any]:
        """Generate summary statistics from in-memory entries."""
        if not self._entries:
            return {"total": 0}
        total = len(self._entries)
        by_strategy: dict[str, int] = {}
        by_action: dict[str, int] = {}
        for e in self._entries:
            by_strategy[e.strategy_key] = by_strategy.get(e.strategy_key, 0) + 1
            by_action[e.action] = by_action.get(e.action, 0) + 1
        return {
            "total": total,
            "by_strategy": by_strategy,
            "by_action": by_action,
        }


def create_audit_entry(
    envelope: "FailureEnvelope",
    decision: "RecoveryDecision",
    budget: "RecoveryBudget",
    session_id: str = "",
    turn_id: str | int = 0,
) -> RecoveryAuditEntry:
    """Factory function to create an audit entry from coordinator outputs.

    Handles attribute access safely for enum values and budget internals.
    """

    return RecoveryAuditEntry(
        timestamp=time.time(),
        session_id=session_id,
        turn_id=turn_id,
        envelope_id=envelope.envelope_id,
        failure_source=envelope.source.value if hasattr(envelope.source, 'value') else str(envelope.source),
        failure_category=envelope.category,
        failure_code=envelope.failure_code,
        recoverability=envelope.recoverability.value if hasattr(envelope.recoverability, 'value') else str(envelope.recoverability),
        decision_id=decision.decision_id,
        strategy_key=decision.strategy_key,
        action=decision.action.value if hasattr(decision.action, 'value') else str(decision.action),
        reason=decision.reason,
        budget_cost=decision.budget_cost,
        budget_consumed=budget._consumed if hasattr(budget, '_consumed') else 0,
        budget_remaining=budget.remaining() if hasattr(budget, 'remaining') else 0,
    )
