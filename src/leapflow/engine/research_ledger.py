# Copyright (c) Alibaba, Inc. and its affiliates.
"""Structured research ledger for long-horizon task state (mechanism 5, W3).

A compact, bounded record of the active task's accumulated findings, open
questions, decisions / excluded paths, and next step. It is re-injected into the
*volatile tail* of every turn (never the cached prefix) so long-task state
survives context compression no matter how much raw history is summarized or
dropped -- the highest-priority guarantee for multi-turn deep work: information
integrity first, compression ratio second.

The ledger is maintained by the agent via the cheap ``research_note`` tool. It
is per-task (reset each turn) and deliberately bounded (per-list cap + per-note
truncation + dedupe) so it stays small and high-signal.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

# Recognized note kinds. ``resolved`` closes a matching open question and files
# it as a finding, so the open-question set reflects only what remains.
LEDGER_KINDS = ("finding", "open_question", "resolved", "decision", "next_step")

_MAX_ITEMS = 32     # per-list cap; keep the most recent (SNR over completeness)
_MAX_CHARS = 600    # per-note cap: one concise paragraph (bounds every-round re-injection)
_MAX_TOTAL_CHARS = 16_000  # total chars across all categories; FIFO eviction from largest bucket


@dataclass
class ResearchLedger:
    """Per-task structured state; bounded and re-injected each turn."""

    max_items: int = _MAX_ITEMS
    max_chars: int = _MAX_CHARS
    max_total_chars: int = _MAX_TOTAL_CHARS

    def __post_init__(self) -> None:
        self._findings: List[str] = []
        self._open_questions: List[str] = []
        self._decisions: List[str] = []
        self._next_step: str = ""
        self._on_change: Optional[Callable[[], None]] = None
        self._provenance: Dict[str, Dict[str, Any]] = {}

    def set_change_listener(self, callback: Optional[Callable[[], None]]) -> None:
        """Install a listener fired after each successful note (e.g. persist)."""
        self._on_change = callback

    def reset(self) -> None:
        """Clear all state at the start of a new task/turn."""
        self._findings.clear()
        self._open_questions.clear()
        self._decisions.clear()
        self._next_step = ""
        self._provenance.clear()

    def note(self, kind: str, text: str, *, source_ids: tuple[str, ...] = (),
             turn_id: str = "", session_id: str = "", workspace_root: str = "") -> bool:
        """Record a structured note. Returns False for invalid kind/empty text."""
        text = (text or "").strip()[: self.max_chars]
        if not text:
            return False
        kind = (kind or "").strip().lower()
        if kind == "finding":
            self._append(self._findings, text)
        elif kind == "open_question":
            self._append(self._open_questions, text)
        elif kind == "resolved":
            self._resolve(text)
        elif kind == "decision":
            self._append(self._decisions, text)
        elif kind == "next_step":
            self._next_step = text
        else:
            return False
        if source_ids or turn_id or session_id or workspace_root:
            self._provenance[text] = {
                "source_ids": [str(source)[:200] for source in source_ids[:16]],
                "turn_id": str(turn_id)[:200], "session_id": str(session_id)[:200],
                "workspace_root": str(workspace_root)[:1024],
                "adopted": True, "verified_fact": False,
            }
        self._enforce_total_capacity()
        if self._on_change is not None:
            self._on_change()
        return True

    def _append(self, bucket: List[str], text: str) -> None:
        if text in bucket:
            bucket.remove(text)          # dedupe: move to most-recent
        bucket.append(text)
        if len(bucket) > self.max_items:  # keep most recent
            del bucket[: len(bucket) - self.max_items]
        self._enforce_total_capacity()

    def _enforce_total_capacity(self) -> None:
        """Evict oldest notes (FIFO) from the largest category until under budget."""
        while self._total_chars() > self.max_total_chars:
            largest = self._largest_bucket()
            if largest:
                largest.pop(0)
                continue
            # No list buckets to evict; truncate next_step as last resort
            if self._next_step:
                self._provenance.pop(self._next_step, None)
                self._next_step = self._next_step[:min(self.max_chars, self.max_total_chars)]
            break
        retained = {*self._findings, *self._open_questions, *self._decisions, self._next_step}
        self._provenance = {key: value for key, value in self._provenance.items() if key in retained}

    def _total_chars(self) -> int:
        notes = [*self._findings, *self._open_questions, *self._decisions, self._next_step]
        # Provenance is context too: budget it before persistence or rendering.
        return sum(len(note) + len(json.dumps(self._provenance[note], ensure_ascii=False))
                   if note in self._provenance else len(note) for note in notes)

    def _largest_bucket(self) -> List[str] | None:
        buckets = [self._findings, self._open_questions, self._decisions]
        non_empty = [b for b in buckets if b]
        if not non_empty:
            return None
        return max(non_empty, key=lambda b: sum(len(n) for n in b))

    def _resolve(self, text: str) -> None:
        low = text.lower()
        for i, question in enumerate(self._open_questions):
            ql = question.lower()
            if low in ql or ql in low:
                self._open_questions.pop(i)
                break
        self._append(self._findings, text)

    @property
    def open_question_count(self) -> int:
        return len(self._open_questions)

    @property
    def is_empty(self) -> bool:
        return not (
            self._findings or self._open_questions or self._decisions or self._next_step
        )

    def _render_note(self, text: str) -> str:
        provenance = self._provenance.get(text, {})
        sources = provenance.get("source_ids", ())
        owner = provenance.get("turn_id", "")
        suffix = "; ".join(part for part in (
            f"sources={', '.join(sources)}" if sources else "",
            f"turn_id={owner}" if owner else "",
        ) if part)
        return f"{text} [{suffix}]" if suffix else text

    def render(self) -> str:
        """Compact, injectable block. Empty ledger renders to an empty string."""
        if self.is_empty:
            return ""
        lines = [
            "## Research Ledger (explicitly adopted task notes; preserve sources, not independently verified facts)"
        ]
        if self._findings:
            lines.append("Findings:")
            lines.extend(f"- {self._render_note(item)}" for item in self._findings)
        if self._open_questions:
            lines.append("Open questions:")
            lines.extend(f"- {self._render_note(item)}" for item in self._open_questions)
        if self._decisions:
            lines.append("Decisions / excluded paths:")
            lines.extend(f"- {self._render_note(item)}" for item in self._decisions)
        if self._next_step:
            lines.append(f"Next step: {self._render_note(self._next_step)}")
        return "\n".join(lines)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "findings": list(self._findings),
            "open_questions": list(self._open_questions),
            "decisions": list(self._decisions),
            "next_step": self._next_step,
            "open_question_count": self.open_question_count,
        }

    def to_state(self) -> Dict[str, Any]:
        """Persistable snapshot (excludes derived counters)."""
        return {
            "findings": list(self._findings),
            "open_questions": list(self._open_questions),
            "decisions": list(self._decisions),
            "next_step": self._next_step,
            "provenance": {key: {**value, "source_ids": list(value["source_ids"])}
                           for key, value in self._provenance.items()},
        }

    def load_state(self, state: Optional[Dict[str, Any]]) -> None:
        """Replace state from a persisted snapshot; does not fire the listener."""
        self.reset()
        if not state:
            return
        self._findings = [str(x)[:self.max_chars] for x in state.get("findings", []) if str(x).strip()][-self.max_items:]
        self._open_questions = [str(x)[:self.max_chars] for x in state.get("open_questions", []) if str(x).strip()][-self.max_items:]
        self._decisions = [str(x)[:self.max_chars] for x in state.get("decisions", []) if str(x).strip()][-self.max_items:]
        self._next_step = str(state.get("next_step", ""))[:self.max_chars]
        self._enforce_total_capacity()
        retained = {*self._findings, *self._open_questions, *self._decisions, self._next_step}
        for text, value in state.get("provenance", {}).items():
            if text in retained and isinstance(value, dict):
                self._provenance[text] = {
                    "source_ids": [str(source)[:200] for source in value.get("source_ids", ())[:16]],
                    "turn_id": str(value.get("turn_id", ""))[:200],
                    "session_id": str(value.get("session_id", ""))[:200],
                    "workspace_root": str(value.get("workspace_root", ""))[:1024],
                    "adopted": True, "verified_fact": False,
                }
        self._enforce_total_capacity()
