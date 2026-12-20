# Copyright (c) Alibaba, Inc. and its affiliates.
"""Plan a semantically complete, duration-bounded spoken prefix of a reply."""
from __future__ import annotations

import math
import re

_SENTENCE_END = "。！？!?；;…"
_CLOSING = "”’\"')）】》」』"
_CLAUSE_END = "，,、：:"
_LIST_MARKER = re.compile(r"(?m)^\s{0,3}(?:#{1,6}\s+|>\s?|[-*+]\s+|\d+[.)]\s+)")
_LINE_SPACE = re.compile(r"[ \t]*\n[ \t]*")


def clean_spoken_text(text: str) -> str:
    """Remove display-only Markdown tokens without adding or inventing words."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _LIST_MARKER.sub("", cleaned)
    cleaned = cleaned.replace("```", " ").replace("**", "").replace("__", "")
    cleaned = cleaned.replace("~~", "").replace("`", "")
    cleaned = _LINE_SPACE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _sentences(text: str) -> list[str]:
    units: list[str] = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        character = text[index]
        if character == "\n":
            unit = text[start:index].strip()
            if unit:
                units.append(unit)
            index += 1
            start = index
            continue
        if character in _SENTENCE_END:
            end = index + 1
            while end < length and (text[end] in _SENTENCE_END or text[end] in _CLOSING):
                end += 1
            unit = text[start:end].strip()
            if unit:
                units.append(unit)
            index = start = end
            continue
        if character == "." and (index + 1 == length or text[index + 1].isspace()):
            end = index + 1
            while end < length and text[end] in _CLOSING:
                end += 1
            unit = text[start:end].strip()
            if unit:
                units.append(unit)
            index = start = end
            continue
        index += 1
    tail = text[start:].strip()
    if tail:
        units.append(tail)
    return units


def _bounded_unit(unit: str, max_chars: int) -> list[str]:
    """Split one oversized sentence at clause boundaries, never mid-clause unless forced."""
    if len(unit) <= max_chars:
        return [unit]
    spans: list[tuple[int, int]] = []
    start = 0
    length = len(unit)
    for index, character in enumerate(unit):
        if character in _CLAUSE_END:
            end = index + 1
            while end < length and unit[end] == " ":
                end += 1
            spans.append((start, end))
            start = end
    if start < length:
        spans.append((start, length))
    pieces: list[str] = []
    group_start: int | None = None
    group_end = 0
    for span_start, span_end in spans:
        if span_end - span_start > max_chars:
            if group_start is not None:
                pieces.append(unit[group_start:group_end].strip())
                group_start = None
            for offset in range(span_start, span_end, max_chars):
                piece = unit[offset:min(offset + max_chars, span_end)].strip()
                if piece:
                    pieces.append(piece)
            continue
        if group_start is None:
            group_start, group_end = span_start, span_end
        elif span_end - group_start <= max_chars:
            group_end = span_end
        else:
            pieces.append(unit[group_start:group_end].strip())
            group_start, group_end = span_start, span_end
    if group_start is not None:
        pieces.append(unit[group_start:group_end].strip())
    return [piece for piece in pieces if piece]


def split_speech_units(text: str, *, max_chars: int) -> list[str]:
    """Split cleaned reply text into complete sentence units bounded by max_chars."""
    if type(max_chars) is not int or max_chars <= 0:
        raise ValueError("speech_max_chars must be a positive integer")
    cleaned = clean_spoken_text(text)
    if not cleaned:
        return []
    units: list[str] = []
    for sentence in _sentences(cleaned):
        units.extend(_bounded_unit(sentence, max_chars))
    return units


def _join_units(units: list[str]) -> str:
    joined = units[0] if units else ""
    for unit in units[1:]:
        if forced_ascii_gap(joined, unit):
            joined = f"{joined} {unit}"
        else:
            joined = f"{joined}{unit}"
    return joined


def forced_ascii_gap(left: str, right: str) -> bool:
    """Add the original English word gap only across ASCII word boundaries."""
    return bool(left and right and left[-1].isascii() and right[0].isascii()
                and not left[-1].isspace() and not right[0].isspace())


class SpeechPrefixPlanner:
    """Select complete semantic units within a measured spoken-duration budget.

    The first chunk is the shortest complete leading unit for fast first audio.
    Later chunks group consecutive units up to a share of the budget so
    synthesis overlaps playback, and actual audio duration is charged after
    every synthesis. Once a chunk would exceed the budget it is rejected and
    planning ends with ``truncated`` true.
    """

    def __init__(self, text: str, *, budget_s: float, max_chars: int) -> None:
        if (type(budget_s) not in (int, float) or not math.isfinite(budget_s)
                or budget_s <= 0):
            raise ValueError("speech_budget_s must be positive and finite")
        self.budget_s = float(budget_s)
        self._units = split_speech_units(text, max_chars=max_chars)
        self._index = 0
        self._offered: tuple[int, int] | None = None
        self._accepted = 0
        self._exhausted = not self._units
        self.spoken_s = 0.0
        self._spoken_chars = 0
        self._seconds_per_char: float | None = None

    @property
    def done(self) -> bool:
        return (self._offered is None and
                (self._exhausted or self._index >= len(self._units)))

    @property
    def truncated(self) -> bool:
        return self._index < len(self._units)

    def next_chunk(self) -> str | None:
        """Offer the next complete semantic chunk, or None when the budget is spent."""
        if self._offered is not None:
            raise RuntimeError("The offered speech chunk must be accepted or rejected first")
        if self._exhausted or self._index >= len(self._units):
            return None
        start = self._index
        if start == 0:
            end = 1
        else:
            end = self._plan_group(start)
            if end <= start:
                self._exhausted = True
                return None
        self._offered = (start, end)
        return _join_units(self._units[start:end])

    def _plan_group(self, start: int) -> int:
        if self._seconds_per_char is None:
            return start + 1
        remaining = max(0.0, self.budget_s - self.spoken_s)
        target = self.budget_s / 3.0
        estimate = 0.0
        end = start
        while end < len(self._units):
            duration = len(self._units[end]) * self._seconds_per_char
            if end > start and estimate + duration > remaining:
                break
            if end == start and duration > remaining:
                return start
            estimate += duration
            end += 1
            if estimate >= target:
                break
        return end

    def accept(self, duration_s: float) -> bool:
        """Charge measured audio duration; reject a later chunk that exceeds the budget."""
        if self._offered is None:
            raise RuntimeError("No speech chunk is currently offered")
        if (type(duration_s) not in (int, float) or not math.isfinite(duration_s)
                or duration_s < 0):
            raise ValueError("Speech chunk duration must be finite and nonnegative")
        start, end = self._offered
        if self._accepted > 0 and self.spoken_s + duration_s > self.budget_s:
            self._offered = None
            self._exhausted = True
            return False
        chars = sum(len(unit) for unit in self._units[start:end])
        self.spoken_s += float(duration_s)
        self._spoken_chars += chars
        if self._spoken_chars:
            self._seconds_per_char = self.spoken_s / self._spoken_chars
        self._index = end
        self._accepted += 1
        self._offered = None
        if self._index >= len(self._units):
            self._exhausted = True
        return True
