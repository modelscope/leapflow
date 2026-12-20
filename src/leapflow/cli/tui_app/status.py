# Copyright (c) Alibaba, Inc. and its affiliates.
"""Status bar for the Application layout.

Hermes-style single-line status rendered via ``FormattedTextControl``::

    ⚡ qwen3-plus │ 38.3K/1M │ [████░░░░░░] 38% │ 12m │ ⏲ 2.1s │ ✓ 12m

All style strings use ``class:status-bar*`` Application style classes
defined in ``app.py``.  The ``StatusBar`` is callable — pass it directly
as the ``text`` argument to ``FormattedTextControl``.
"""

from __future__ import annotations

import shutil
import time
from typing import Any, Callable, Mapping, Optional

from leapflow.cli.tui_app.theme import ResolvedTheme, Theme, detect_theme


def _compact_tokens(n: int) -> str:
    """Format token count with adaptive precision.

    < 1K   → ``0.1K``, ``0.9K``  (1 decimal)
    1–10K  → ``1.2K``, ``9.8K``  (1 decimal)
    10–999K → ``12K``, ``256K``   (integer K)
    ≥ 1M   → ``1M``, ``1.2M``     (compact M)
    """
    if n < 0:
        return "?"
    if n == 0:
        return "0"
    if n < 10_000:
        return f"{n / 1000:.1f}K"
    if n < 1_000_000:
        return f"{n // 1000}K"
    if n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    return f"{n / 1_000_000:.1f}M"


def _format_duration(seconds: float) -> str:
    """Format seconds as compact duration: ``42s``, ``2m``, ``1h23m``."""
    if seconds < 60:
        return f"{int(seconds)}s"
    minutes = int(seconds // 60)
    if minutes < 60:
        return f"{minutes}m"
    hours = minutes // 60
    mins = minutes % 60
    return f"{hours}h{mins}m" if mins else f"{hours}h"


def _progress_bar(pct: float, width: int = 10) -> str:
    """Unicode progress bar: ``████░░░░░░``."""
    filled = int(pct / 100 * width)
    if pct > 0 and filled == 0:
        filled = 1
    filled = min(filled, width)
    return "█" * filled + "░" * (width - filled)


def _format_percent(used: int, total: int) -> str:
    """Format utilization percentage with useful precision at low values."""
    if total <= 0:
        return "0%"
    pct = max(0.0, min(used * 100 / total, 100.0))
    if 0 < pct < 0.1:
        return "<0.1%"
    if 0 < pct < 10:
        return f"{pct:.1f}%"
    return f"{int(pct)}%"


def _truncate(text: str, limit: int) -> str:
    """Return text truncated to a single-cell-safe display budget."""
    if limit <= 1:
        return "…"
    return text if len(text) <= limit else text[: limit - 1] + "…"


class StatusBar:
    """Produces status-bar fragments for ``FormattedTextControl``.

    Updated by the interactive loop; called by the Application on
    every redraw cycle to get fresh fragments.
    """

    def __init__(self, theme: Optional[Theme | ResolvedTheme] = None) -> None:
        self._theme = theme or detect_theme()
        self.mode: str = "idle"
        self.skill_count: int = 0
        self.platform_online: bool = False
        self.model_name: str = ""
        self.session_turns: int = 0
        self.context_used: int = 0
        self.context_max: int = 0
        self.context_state: str = "baseline"
        self.running_tasks: int = 0
        self.queued_tasks: int = 0
        self.daemon_turn_active: int = 0
        self.daemon_turn_max: int = 0
        self.daemon_turn_waiting: int = 0
        self.watch_count: int = 0
        self.alert_count: int = 0
        self.signal_stream_count: int = 0
        self.last_turn_elapsed: float = 0.0
        self._turn_start: float = 0.0
        self._session_start: float = time.monotonic()
        self._display_clock: Callable[[], float] = time.monotonic
        self.distill_phase: str = ""
        self.distill_progress: float = 0.0
        self.realtime_state = ""
        self.realtime_muted = False
        self.realtime_model = ""
        self.realtime_hold_verified: bool | None = None
        self.realtime_barge_in = False

    def update_realtime(self, metadata: Mapping[str, Any], *, session_id: str) -> bool:
        """Accept only the caller's pushed snapshot; absence never acquires media."""
        if "realtime" not in metadata:
            return False
        reported = metadata.get("session_id")
        if reported and reported != session_id:
            return False
        realtime = metadata["realtime"]
        if realtime is None:
            self.realtime_state, self.realtime_model = "", ""
            self.realtime_muted, self.realtime_hold_verified = False, None
            self.realtime_barge_in = False
            return True
        if not isinstance(realtime, Mapping) or realtime.get("session_id") != session_id:
            return False
        state = realtime.get("state")
        if not isinstance(state, str) or state not in {"listening", "processing", "speaking", "holding", "degraded", "closing", "disposed"}:
            return False
        self.realtime_state = state
        self.realtime_muted = realtime.get("muted") is True
        self.realtime_hold_verified = realtime.get("hold_verified") if type(realtime.get("hold_verified")) is bool else None
        self.realtime_barge_in = realtime.get("automatic_barge_in") is True
        model = realtime.get("semantic_model")
        self.realtime_model = str(model.get("model") or model.get("service_id") or "")[:160] if isinstance(model, Mapping) else ""
        if isinstance(model, Mapping) and model.get("role") == "specialist" and self.realtime_model:
            self.realtime_model = "speech:" + self.realtime_model
        return True

    def use_display_clock(self, clock: Callable[[], float]) -> None:
        """Read the displayed session age from ``clock`` (see ``display_clock``)."""
        self._display_clock = clock

    def mark_turn_start(self) -> None:
        """Record start of a new agent turn."""
        self._turn_start = time.monotonic()

    def mark_turn_end(self) -> None:
        """Record end of the agent turn."""
        if self._turn_start > 0:
            self.last_turn_elapsed = time.monotonic() - self._turn_start
            self._turn_start = 0.0

    def __call__(self) -> list[tuple[str, str]]:
        """Called by FormattedTextControl on every Application redraw."""
        parts: list[tuple[str, str]] = []
        width = shutil.get_terminal_size().columns
        compact = width < 72
        narrow = width < 52

        _modes = {
            "idle":      ("class:status-bar",     " ⚡ "),
            "learning":  ("class:status-bar.bad",  " ● "),
            "paused":    ("class:status-bar.warn", " ⏸ "),
            "executing": ("class:status-bar.good", " ▶ "),
            "daemon":    ("class:status-bar.good", " ◆ "),
        }
        style, icon = _modes.get(self.mode, _modes["idle"])
        parts.append((style, icon))

        if self.realtime_state:
            voice_style = "class:status-bar.warn" if self.realtime_state in {"holding", "degraded", "closing"} else "class:status-bar.strong"
            label = f"voice:{self.realtime_state}"
            if self.realtime_muted:
                label += " muted"
            if self.realtime_hold_verified is False:
                label += " hold unverified"
            if self.realtime_model and not compact:
                label += " " + _truncate(self.realtime_model, 16)
            if narrow:
                label = f"voice:{self.realtime_state}"
                if self.realtime_muted:
                    label += " muted"
                if self.realtime_hold_verified is False:
                    label += " !hold"
            parts.extend([(voice_style, label + " "), ("class:status-bar.dim", "│ ")])

        if self.running_tasks or self.queued_tasks:
            if narrow:
                task_text = f"r{self.running_tasks} q{self.queued_tasks} "
            else:
                task_text = f"local:{self.running_tasks}/{self.running_tasks + self.queued_tasks} "
            parts.append(("class:status-bar.strong", task_text))
            parts.append(("class:status-bar.dim", "│ "))

        if self.daemon_turn_max > 0:
            active = max(0, self.daemon_turn_active)
            cap = max(1, self.daemon_turn_max)
            waiting = max(0, self.daemon_turn_waiting)
            daemon_cls = "class:status-bar.warn" if waiting or active >= cap else "class:status-bar.strong"
            if narrow:
                daemon_text = f"d{active}/{cap}"
                if waiting:
                    daemon_text += f"w{waiting}"
                daemon_text += " "
            else:
                daemon_text = f"daemon:{active}/{cap}"
                if waiting:
                    daemon_text += f" waiting:{waiting}"
                daemon_text += " "
            parts.append((daemon_cls, daemon_text))
            parts.append(("class:status-bar.dim", "│ "))

        if self.watch_count or self.alert_count:
            if narrow:
                mon_text = f"◉{self.watch_count}"
                if self.alert_count:
                    mon_text += f"!{self.alert_count}"
                mon_text += " "
            else:
                mon_text = f"◉ {self.watch_count} watch"
                if self.alert_count:
                    mon_text += f" · {self.alert_count} alert"
                mon_text += " "
            mon_cls = "class:status-bar.warn" if self.alert_count else "class:status-bar.strong"
            parts.append((mon_cls, mon_text))
            parts.append(("class:status-bar.dim", "│ "))

        if self.model_name and not narrow:
            model_limit = 12 if compact else 20
            display = _truncate(self.model_name, model_limit)
            parts.append(("class:status-bar.strong", f"{display} "))
            parts.append(("class:status-bar.dim", "│ "))

        if self.context_max > 0:
            used = _compact_tokens(self.context_used)
            total = _compact_tokens(self.context_max)
            pct = min(self.context_used * 100 / self.context_max, 100.0)
            pct_text = _format_percent(self.context_used, self.context_max)
            if narrow:
                parts.append(("class:status-bar", f"{pct_text} "))
            else:
                parts.append(("class:status-bar", f"{used}/{total} "))
                parts.append(("class:status-bar.dim", "│ "))

                bar_cls = "class:status-bar"
                if pct >= 90:
                    bar_cls = "class:status-bar.bad"
                elif pct >= 75:
                    bar_cls = "class:status-bar.warn"
                if compact:
                    parts.append(("class:status-bar", f"{pct_text} "))
                else:
                    bar = _progress_bar(pct)
                    parts.append((bar_cls, f"[{bar}] "))
                    parts.append(("class:status-bar", f"{pct_text} "))
                if self.context_state and self.context_state not in {"baseline", "healthy"}:
                    state_cls = "class:status-bar"
                    if self.context_state in {"converging", "finalizing"}:
                        state_cls = "class:status-bar.warn" if self.context_state == "converging" else "class:status-bar.bad"
                    parts.append(("class:status-bar.dim", "· "))
                    parts.append((state_cls, f"{_truncate(self.context_state, 12)} "))
            parts.append(("class:status-bar.dim", "│ "))

        if self.distill_phase:
            _phase_icons = {
                "segment": "⚗ segment",
                "abstract": "⚗ abstract",
                "intent": "⚗ intent",
                "distill": "⚗ distill",
                "activate": "⚗ activate",
            }
            phase_label = _phase_icons.get(self.distill_phase, f"⚗ {self.distill_phase}")
            parts.append(("class:status-bar.warn", f"{phase_label} "))
            if self.distill_progress > 0:
                pct = int(self.distill_progress * 100)
                parts.append(("class:status-bar", f"{pct}% "))
            parts.append(("class:status-bar.dim", "│ "))

        elapsed = max(0.0, self._display_clock() - self._session_start)
        parts.append(("class:status-bar", f"{_format_duration(elapsed)} "))

        if self.last_turn_elapsed > 0 and not narrow:
            parts.append(("class:status-bar.dim", "│ "))
            if self.last_turn_elapsed < 1.0:
                e_str = f"{self.last_turn_elapsed * 1000:.0f}ms"
            else:
                e_str = f"{self.last_turn_elapsed:.1f}s"
            parts.append(("class:status-bar", f"⏲ {e_str} "))

        if not compact:
            parts.append(("class:status-bar.dim", "│ "))
            parts.append(("class:status-bar.good", f"✓ {_format_duration(elapsed)} "))

        return parts

    def update(
        self,
        *,
        mode: Optional[str] = None,
        skill_count: Optional[int] = None,
        platform_online: Optional[bool] = None,
        model_name: Optional[str] = None,
        session_turns: Optional[int] = None,
        context_used: Optional[int] = None,
        context_max: Optional[int] = None,
        context_state: Optional[str] = None,
        running_tasks: Optional[int] = None,
        queued_tasks: Optional[int] = None,
        daemon_turn_active: Optional[int] = None,
        daemon_turn_max: Optional[int] = None,
        daemon_turn_waiting: Optional[int] = None,
    ) -> None:
        """Selectively update status fields."""
        if mode is not None:
            self.mode = mode
        if skill_count is not None:
            self.skill_count = skill_count
        if platform_online is not None:
            self.platform_online = platform_online
        if model_name is not None:
            self.model_name = model_name
        if session_turns is not None:
            self.session_turns = session_turns
        if context_used is not None:
            self.context_used = context_used
        if context_max is not None:
            self.context_max = context_max
        if context_state is not None:
            self.context_state = context_state
        if running_tasks is not None:
            self.running_tasks = running_tasks
        if queued_tasks is not None:
            self.queued_tasks = queued_tasks
        if daemon_turn_active is not None:
            self.daemon_turn_active = max(0, daemon_turn_active)
        if daemon_turn_max is not None:
            self.daemon_turn_max = max(0, daemon_turn_max)
        if daemon_turn_waiting is not None:
            self.daemon_turn_waiting = max(0, daemon_turn_waiting)

    def update_task_counts(self, *, running: int, queued: int) -> None:
        """Update task counters shown in the status bar."""
        self.running_tasks = max(0, running)
        self.queued_tasks = max(0, queued)

    def update_monitor_counts(
        self, *, watches: Optional[int] = None, alerts: Optional[int] = None
    ) -> None:
        """Update the monitor watch/alert counters shown in the status bar."""
        if watches is not None:
            self.watch_count = max(0, watches)
        if alerts is not None:
            self.alert_count = max(0, alerts)

    def increment_signal_stream(self) -> None:
        """Increment the signal stream event counter (called on each signal.stream push)."""
        self.signal_stream_count += 1
