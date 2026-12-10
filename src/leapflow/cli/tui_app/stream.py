# Copyright (c) Alibaba, Inc. and its affiliates.
"""Streaming LLM output renderer — Application-compatible.

Accumulates streaming token deltas, tracks tool call state, and
renders the final response via Rich Console.  No ``rich.Live`` —
all output flows through ``patch_stdout`` to appear above the
Application layout.

During streaming, the caller updates ``LeapApp.spinner_text`` for
visual feedback (e.g. tool name + elapsed timer).  On finish, the
accumulated response is rendered as Rich Markdown.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rich.text import Text

from leapflow.security.permission_failures import is_permission_failure_payload

_FINAL_RESPONSE_INDENT_SPACES = 4
_FINAL_RESPONSE_MARGIN_TOP = 1
_FINAL_RESPONSE_MARGIN_BOTTOM = 1
_TOOL_INPUT_LIMIT = 96
_TOOL_OUTPUT_LIMIT = 96
_TOOL_PATH_LIMIT = 72
_MIN_THINKING_LENGTH = 20
_MAX_THINKING_DISPLAY = 2000
_TOOL_CONTEXT_TAG_LIMIT = 3
_SYNTHETIC_THINKING_ROUND_RE = re.compile(r"round\s*\d+", re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```(?P<lang>[\w+-]*)\s*\n(?P<body>.*?)\n```", re.DOTALL)
_PYTHON_TRACEBACK_ANGLE_RE = re.compile(
    r'<(string|module|stdin|lambda|listcomp|dictcomp|setcomp|genexpr'
    r'|frozen\b[^>]*|built-in\b[^>]*|ipython[^>]*|cell[^>]*)>'
)
_TOOL_AUDIT_LINE_RE = re.compile(
    r"^\s*(?:·|✓|✗|⊘|↺|📁|📄|✍️?|🧠|🧭|💻|🌐|🧩|🔧|❌)\s+"
    r"[A-Za-z_][\w.-]*(?:\s|$).*",
    re.MULTILINE,
)
_MARKDOWN_LINK_RE = re.compile(r"(?<!!)\[([^\]\n]+)\]\((https?://[^)\s]+)\)")
_JSON_DECODER = json.JSONDecoder()

# How each result tier (``engine.tools.tool_execution.result_tier``) reads in the
# audit line: (glyph, status style, name style, state label). Only a real failure
# is red; a refusal that changed nothing is a warning the model acts on, and a
# call the model or tool reshaped is routine.
_TIER_PRESENTATION: dict[str, tuple[str, str, str, str]] = {
    "failed": ("✗", "leap.error", "leap.error", ""),
    "refused": ("⊘", "leap.warning", "leap.warning", "no effect"),
    "repaired": ("↺", "leap.muted", "leap.tool_name", "self-repair"),
}


def _is_tool_protocol_payload(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("name"), str)
        and isinstance(value.get("arguments"), dict)
    )


def _strip_tool_protocol_fences(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        body = match.group("body").strip()
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return match.group(0)
        return "" if _is_tool_protocol_payload(payload) else match.group(0)

    return _FENCED_BLOCK_RE.sub(replace, text)


def _strip_tool_protocol_json_objects(text: str) -> str:
    pieces: list[str] = []
    cursor = 0
    while True:
        start = text.find("{", cursor)
        if start < 0:
            pieces.append(text[cursor:])
            break
        pieces.append(text[cursor:start])
        try:
            payload, end = _JSON_DECODER.raw_decode(text[start:])
        except json.JSONDecodeError:
            pieces.append(text[start:start + 1])
            cursor = start + 1
            continue
        absolute_end = start + end
        if _is_tool_protocol_payload(payload):
            cursor = absolute_end
            while cursor < len(text) and text[cursor] in " \t\r":
                cursor += 1
            if cursor < len(text) and text[cursor] == "\n":
                cursor += 1
            continue
        pieces.append(text[start:absolute_end])
        cursor = absolute_end
    return "".join(pieces)


def _collapse_blank_lines(text: str) -> str:
    lines = text.splitlines()
    collapsed: list[str] = []
    blank_count = 0
    for line in lines:
        if line.strip():
            blank_count = 0
            collapsed.append(line.rstrip())
            continue
        blank_count += 1
        if blank_count <= 1:
            collapsed.append("")
    return "\n".join(collapsed).strip()


def _ensure_copyable_markdown_links(text: str) -> str:
    """Append visible bare URLs for Markdown links that terminals may not expose."""
    lines: list[str] = []
    for line in text.splitlines():
        lines.append(line)
        visible_line = _MARKDOWN_LINK_RE.sub(lambda match: match.group(1), line)
        appended: set[str] = set()
        for match in _MARKDOWN_LINK_RE.finditer(line):
            url = match.group(2)
            if url in visible_line or url in appended:
                continue
            lines.append(f"复制链接：{url}")
            appended.add(url)
    return "\n".join(lines)


def _escape_traceback_angles(text: str) -> str:
    """Escape angle-bracketed Python identifiers so Markdown won't strip them."""
    return _PYTHON_TRACEBACK_ANGLE_RE.sub(r'`<\1>`', text)


def _sanitize_final_response(text: str) -> str:
    """Remove leaked tool protocol artifacts and keep critical links copyable."""
    without_fences = _strip_tool_protocol_fences(text)
    without_objects = _strip_tool_protocol_json_objects(without_fences)
    without_audit_lines = _TOOL_AUDIT_LINE_RE.sub("", without_objects)
    with_copyable_links = _ensure_copyable_markdown_links(without_audit_lines)
    with_safe_angles = _escape_traceback_angles(with_copyable_links)
    return _collapse_blank_lines(with_safe_angles)


def _normalize_thinking_text(text: str) -> str:
    without_round_markers = _SYNTHETIC_THINKING_ROUND_RE.sub(" ", text)
    lines = [" ".join(line.split()) for line in without_round_markers.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _metadata_text(metadata: dict[str, Any] | None, key: str) -> str:
    if not metadata:
        return ""
    value = metadata.get(key)
    return value if isinstance(value, str) else ("" if value is None else str(value))


def _is_permission_recovery_metadata(metadata: dict[str, Any] | None) -> bool:
    """Return whether metadata represents a manual authorization recovery case."""
    if not metadata or metadata.get("ok", True) is not False:
        return False
    if is_permission_failure_payload(metadata):
        return True
    return bool(
        _metadata_text(metadata, "console_url")
        and (
            metadata.get("missing_scopes")
            or metadata.get("required_scopes")
            or _metadata_text(metadata, "recovery_hint")
        )
    )


def _truncate_detail(text: str, *, limit: int = _TOOL_OUTPUT_LIMIT, keep_tail: bool = False) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    if keep_tail:
        # Failure text names its cause at the end (a traceback's last line), so a
        # head-only cut would leave the user reading "Traceback (most recent call
        # last): File ..." and nothing about what actually went wrong. The head
        # keeps just enough to identify the output; the tail gets the rest so a
        # typical exception line survives intact rather than being cut mid-word.
        head = max(1, (limit - 1) // 4)
        tail = max(1, limit - 1 - head)
        return compact[:head] + "…" + compact[-tail:]
    return compact[: limit - 1] + "…"


def _compact_path(path: str, *, limit: int = _TOOL_PATH_LIMIT) -> str:
    expanded_home = os.path.expanduser("~")
    compact = path.replace(expanded_home, "~", 1) if path.startswith(expanded_home) else path
    if len(compact) <= limit:
        return compact
    parts = compact.split("/")
    if len(parts) > 3:
        compact = "…/" + "/".join(parts[-3:])
    if len(compact) <= limit:
        return compact
    return "…" + compact[-(limit - 1):]


def _looks_like_structured_blob(text: str) -> bool:
    stripped = text.lstrip()
    return stripped.startswith("{") or stripped.startswith("[")


def _context_tags(metadata: dict[str, Any] | None) -> list[str]:
    if not metadata:
        return []
    tags: list[str] = []
    posture = _metadata_text(metadata, "context_posture")
    if posture and posture != "baseline":
        tags.append(posture)
    mode = _metadata_text(metadata, "mode")
    if mode and mode not in {"raw", posture}:
        tags.append(mode)
    disclosure = _metadata_text(metadata, "disclosure_level")
    # CORE is the routine, always-on floor level (static low-risk whitelist);
    # surfacing it on every single turn would be visual noise, so only tag
    # the meaningful escalations (expanded/full) plus any unrecognized value.
    if disclosure and disclosure not in {"core", "minimal"}:
        tags.append(f"disclosure={disclosure}")
    if metadata.get("tool_truncated"):
        tags.append("truncated")
    read_count = metadata.get("read_count")
    if metadata.get("repeat_read") and read_count is not None:
        tags.append(f"repeat×{read_count}")
    elif metadata.get("context_evidence"):
        tags.append("evidence")
    if metadata.get("compression_stages"):
        tags.append("compressed")
    deduped: list[str] = []
    for tag in tags:
        if tag not in deduped:
            deduped.append(tag)
    return deduped[:_TOOL_CONTEXT_TAG_LIMIT]


def _tool_action_detail(metadata: dict[str, Any] | None) -> str:
    if not metadata:
        return ""
    command = _metadata_text(metadata, "command") or _metadata_text(metadata, "cmd")
    if command:
        return f"$ {_truncate_detail(command, limit=_TOOL_INPUT_LIMIT)}"
    path = _metadata_text(metadata, "path")
    pattern = _metadata_text(metadata, "pattern")
    if path and pattern:
        return f"path={_compact_path(path)} pattern={_truncate_detail(pattern, limit=48)}"
    if path:
        return f"path={_compact_path(path)}"
    query = _metadata_text(metadata, "query")
    if query:
        return f"query={_truncate_detail(query, limit=_TOOL_INPUT_LIMIT)}"
    url = _metadata_text(metadata, "url")
    if url:
        return f"url={_truncate_detail(url, limit=_TOOL_INPUT_LIMIT)}"
    return _truncate_detail(_metadata_text(metadata, "args_summary"), limit=_TOOL_INPUT_LIMIT)


def _tool_context_detail(metadata: dict[str, Any] | None) -> str:
    tags = _context_tags(metadata)
    return f"[{' · '.join(tags)}]" if tags else ""


def _result_tier(metadata: dict[str, Any] | None) -> str:
    """The result tier the engine graded, or one inferred from ``ok`` alone."""
    tier = _metadata_text(metadata, "result_tier")
    if tier:
        return tier
    return "failed" if metadata and metadata.get("ok", True) is False else "succeeded"


def _tool_icon(name: str, *, tier: str = "succeeded") -> str:
    presentation = _TIER_PRESENTATION.get(tier)
    if presentation is not None:
        # Subdued glyphs rather than emoji: they still read as clear markers but
        # render in the theme's colors, so one failure or refusal doesn't visually
        # dominate the whole line.
        return presentation[0]
    if name.startswith("file_list"):
        return "📁"
    if name.startswith("file_read"):
        return "📄"
    if name.startswith("file_write") or name.startswith("file_edit"):
        return "✍️"
    if name.startswith("memory"):
        return "🧠"
    if name.startswith("env"):
        return "🧭"
    if name.startswith("shell") or name.startswith("bash"):
        return "💻"
    if name.startswith("web") or name.startswith("browser"):
        return "🌐"
    if name.startswith("skill"):
        return "🧩"
    return "🔧"


def _tool_result_detail(metadata: dict[str, Any] | None) -> str:
    if not metadata:
        return ""
    if metadata.get("already_executed") or metadata.get("duplicate_suppressed") or metadata.get("execution_skipped"):
        return ""
    if metadata.get("ok") is False:
        exit_code = metadata.get("exit_code")
        state: list[str] = []
        label = _TIER_PRESENTATION.get(_result_tier(metadata), ("", "", "", ""))[3]
        if label:
            state.append(label)
        failure_code = _metadata_text(metadata, "failure_code")
        if failure_code:
            state.append(f"code={failure_code}")
        if "retryable" in metadata:
            state.append("retry=yes" if bool(metadata["retryable"]) else "retry=no")
        repeat_count = metadata.get("failure_repeat_count")
        if isinstance(repeat_count, int) and repeat_count > 0:
            state.append(f"repeat={repeat_count}")
        blocked = metadata.get("dependency_blocked")
        if isinstance(blocked, (list, tuple)) and blocked:
            state.append("blocked=" + ",".join(str(item) for item in blocked[:3]))
        retry_after = metadata.get("retry_after_s")
        if isinstance(retry_after, (int, float)) and retry_after > 0:
            state.append(f"cooldown={retry_after:.1f}s")
        prefix = " ".join(state)
        if exit_code is not None:
            prefix = f"{prefix} exit={exit_code}".strip()
        if prefix:
            prefix += " "
        # error_preview first: the tool already clipped it to the informative end
        # of the output, while stderr_preview starts at the top of the dump.
        detail = (
            _metadata_text(metadata, "error_preview")
            or _metadata_text(metadata, "stderr_preview")
            or _metadata_text(metadata, "result_preview")
        )
        suggestion = _metadata_text(metadata, "suggestion") or _metadata_text(metadata, "next_step")
        next_detail = f"Next: {_truncate_detail(suggestion, limit=96)}" if suggestion else ""
        if not (detail or prefix or next_detail):
            return "failed"
        if prefix:
            # Stable state and the next action must not disappear behind a long
            # traceback; trim only the free-form diagnostic portion.
            detail_limit = max(0, _TOOL_OUTPUT_LIMIT - len(prefix) - len(next_detail) - 1)
            detail_part = (
                _truncate_detail(detail, limit=max(1, detail_limit), keep_tail=True)
                if detail and detail_limit > 0 else ""
            )
            return prefix + " ".join(part for part in (detail_part, next_detail) if part)
        if next_detail:
            detail = f"{detail} {next_detail}".strip()
        return _truncate_detail(detail, limit=_TOOL_OUTPUT_LIMIT, keep_tail=True)
    detail = (
        _metadata_text(metadata, "stdout_preview")
        or _metadata_text(metadata, "content_preview")
        or _metadata_text(metadata, "output_preview")
        or _metadata_text(metadata, "result_preview")
    )
    if detail and not _looks_like_structured_blob(detail):
        return _truncate_detail(detail, limit=_TOOL_OUTPUT_LIMIT)
    return ""


if TYPE_CHECKING:
    from leapflow.cli.tui_app.console import LeapConsole


def _format_elapsed(seconds: float) -> str:
    """Format elapsed time as a compact human-readable string."""
    if seconds < 1.0:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds - minutes * 60
    return f"{minutes}m{secs:.0f}s"


@dataclass
class _ActiveTool:
    """One in-flight tool call, tracked independently of its siblings."""

    name: str
    detail: str
    started_at: float


class StreamRenderer:
    """Accumulates streaming output and renders on finish.

    Usage::

        renderer = StreamRenderer(console)
        renderer.start()
        renderer.feed("Hello ")
        renderer.feed("**world**!")
        spinner = renderer.tool_started("shell")   # returns "⚡ shell"
        renderer.tool_finished("shell")             # prints ✓ line
        renderer.finish()                           # prints markdown + label
    """

    def __init__(self, console: "LeapConsole") -> None:
        self._console = console
        self._buffer: str = ""
        self._pending: str = ""
        self._thinking_buffer: str = ""
        self._start_time: float = 0.0
        # Keyed by tool_call_id so a parallel batch tracks each call separately;
        # a single shared slot attributed every line in a batch to whichever call
        # started last and dropped the siblings' lines entirely.
        self._active_tools: dict[str, _ActiveTool] = {}
        self._active_order: list[str] = []
        self._tool_seq: int = 0
        self._tool_history: list[tuple[str, float]] = []
        self._permission_block_reason: str = ""
        self._last_thinking: str = ""

    @property
    def text(self) -> str:
        """Full accumulated response text (committed + pending)."""
        return self._buffer + self._pending

    @property
    def has_output(self) -> bool:
        return bool(self._buffer.strip() or self._pending.strip() or self._thinking_buffer.strip())

    @property
    def elapsed(self) -> float:
        """Seconds since streaming started."""
        return time.monotonic() - self._start_time if self._start_time else 0.0

    @property
    def tool_count(self) -> int:
        return len(self._tool_history)

    @property
    def permission_blocked(self) -> bool:
        return bool(self._permission_block_reason)

    @property
    def permission_block_reason(self) -> str:
        return self._permission_block_reason

    def start(self) -> None:
        """Begin a new streaming session."""
        self._buffer = ""
        self._pending = ""
        self._thinking_buffer = ""
        self._active_tools = {}
        self._active_order = []
        self._tool_seq = 0
        self._tool_history = []
        self._permission_block_reason = ""
        self._last_thinking = ""
        self._start_time = time.monotonic()

    def feed(self, chunk: str) -> None:
        """Append a text chunk to the pending buffer.

        Content is staged in _pending until we know whether this turn
        produces a tool call. If it does, the pending content is discarded
        (it was just preamble). If it's the final turn, pending is flushed
        to _buffer in finish().
        """
        self._pending += chunk

    def set_final_response(self, content: str) -> None:
        """Replace response text while preserving this turn's feedback and timing."""
        self._buffer = content
        self._pending = ""

    def feed_thinking(self, chunk: str) -> None:
        """Append meaningful thinking/reasoning text."""
        text = _normalize_thinking_text(chunk)
        if not text or len(text) < _MIN_THINKING_LENGTH:
            return
        if text == self._last_thinking:
            return
        self._last_thinking = text
        if len(text) > _MAX_THINKING_DISPLAY:
            text = text[:_MAX_THINKING_DISPLAY] + "\n\u2026[continued]"
        # A running tool reports its own stages on this channel; they say what the wait
        # is for, so they are shown at once instead of held until the turn ends.
        if self._active_tools:
            self._console.tool_progress(text)
            return
        if self._thinking_buffer and not self._thinking_buffer.endswith("\n"):
            self._thinking_buffer += "\n"
        self._thinking_buffer += text

    def tool_started(self, name: str, metadata: dict[str, Any] | None = None) -> str:
        """Mark a tool call as started. Returns spinner text for LeapApp.

        Discards any pending content — it was preamble preceding the tool call
        and should not appear in the final answer.
        """
        # Flush thinking ONCE per LLM round: only when this is the first tool
        # in a new batch (no other tools currently active). This shows one
        # thinking panel per round during execution, not per individual tool.
        if not self._active_tools and self._thinking_buffer.strip():
            self._console.thinking(self._thinking_buffer)
            self._thinking_buffer = ""
        self._pending = ""
        metadata = metadata or {}
        tool_name = _metadata_text(metadata, "normalized_tool_name") or name
        key = self._new_tool_key(metadata, tool_name)
        self._active_tools[key] = _ActiveTool(
            name=tool_name,
            detail=_tool_action_detail(metadata),
            started_at=time.monotonic(),
        )
        self._active_order.append(key)
        pending = len(self._active_order)
        if pending > 1:
            # A parallel batch really has N calls running; showing only the last
            # one would under-report the work in flight.
            return f"{_tool_icon(tool_name)} {tool_name} +{pending - 1}"
        return f"{_tool_icon(tool_name)} {tool_name}"

    def _new_tool_key(self, metadata: dict[str, Any], tool_name: str) -> str:
        """Return a unique tracking key for a starting tool call.

        Prefers the engine's ``tool_call_id`` so a completion can find its own
        start inside a parallel batch. Callers that emit no id get a synthetic
        unique key: reusing the tool name would make a second concurrent call to
        the same tool overwrite the first and lose its line.
        """
        call_id = _metadata_text(metadata, "tool_call_id")
        if call_id:
            return call_id
        self._tool_seq += 1
        return f"{tool_name}#{self._tool_seq}"

    def _take_active(self, metadata: dict[str, Any], tool_name: str) -> _ActiveTool | None:
        """Pop the tracked start matching this completion, if any."""
        call_id = _metadata_text(metadata, "tool_call_id")
        key = call_id if call_id in self._active_tools else ""
        if not key:
            # No id match: pair with the oldest in-flight call of the same name,
            # which is the right choice for both sequential and unlabelled calls.
            key = next(
                (
                    candidate
                    for candidate in self._active_order
                    if self._active_tools.get(candidate) is not None
                    and self._active_tools[candidate].name == tool_name
                ),
                "",
            )
        if not key:
            return None
        active = self._active_tools.pop(key, None)
        if key in self._active_order:
            self._active_order.remove(key)
        return active

    def tool_finished(
        self,
        name: str = "",
        output: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Mark a tool call as finished; print one compact audit line."""
        metadata = metadata or {}
        tool_name = (
            _metadata_text(metadata, "normalized_tool_name")
            or name
            or (self._active_tools[self._active_order[-1]].name if self._active_order else "")
        )
        original_tool_name = _metadata_text(metadata, "original_tool_name")
        alias_detail = original_tool_name if original_tool_name and original_tool_name != tool_name else ""
        active = self._take_active(metadata, tool_name)
        if tool_name and metadata.get("ui_hidden"):
            return
        if active is None and tool_name:
            # Correlation failed (a completion with no tracked start). Report it
            # anyway with a zero duration: dropping the line would hide a tool the
            # user's turn actually ran, and silence is the worse failure mode.
            active = _ActiveTool(
                name=tool_name,
                detail=_tool_action_detail(metadata),
                started_at=time.monotonic(),
            )
        if tool_name and active is not None:
            duration = time.monotonic() - active.started_at
            self._tool_history.append((tool_name, duration))
            tier = _result_tier(metadata)
            _glyph, status_style, name_style, _label = _TIER_PRESENTATION.get(
                tier, ("", "leap.tool", "leap.tool_name", "")
            )
            detail_style = status_style if tier in {"failed", "refused"} else "leap.tool"
            action_detail = active.detail or _tool_action_detail(metadata)
            result_detail = _tool_result_detail(metadata) or _truncate_detail(output, limit=_TOOL_OUTPUT_LIMIT)
            line = Text()
            line.append(f"  {_tool_icon(tool_name, tier=tier)} ", style=status_style)
            line.append(tool_name, style=name_style)
            if action_detail:
                line.append("  ", style="leap.tool")
                line.append(action_detail, style="leap.tool")
            if alias_detail:
                line.append("  ", style="leap.tool")
                line.append(f"alias={alias_detail}", style="leap.tool")
            if result_detail:
                line.append(" → ", style=detail_style)
                line.append(result_detail, style=detail_style)
            line.append(f" | {_format_elapsed(duration)}", style="leap.tool")
            self._console.print(line)
            repair = _metadata_text(metadata, "argument_repair")
            if repair and metadata.get("ok", True) is not False:
                repair_line = Text()
                repair_line.append("    ↳ repaired: ", style="leap.muted")
                repair_line.append(_truncate_detail(repair, limit=_TOOL_OUTPUT_LIMIT), style="leap.muted")
                self._console.print(repair_line)
            recovery_hint = _metadata_text(metadata, "recovery_hint")
            recovery_card = getattr(self._console, "permission_recovery_card", None)
            if _is_permission_recovery_metadata(metadata):
                failure_code = _metadata_text(metadata, "failure_code") or "authorization_required"
                capability = _metadata_text(metadata, "capability") or _metadata_text(metadata, "action") or tool_name
                self._permission_block_reason = f"{failure_code}: {capability}"
                if callable(recovery_card):
                    recovery_card(metadata)
            elif recovery_hint:
                recovery_line = Text()
                recovery_line.append("    ↳ recovery: ", style="leap.tool")
                recovery_line.append(_truncate_detail(recovery_hint, limit=_TOOL_OUTPUT_LIMIT), style="leap.tool")
                self._console.print(recovery_line)

    def finish(self, *, command: Any | None = None) -> None:
        """Render all accumulated content to the console."""
        # Flush pending content — if we reached finish() without a tool_start
        # discarding it, the pending content is the final answer.
        self._buffer += self._pending
        self._pending = ""

        if self._thinking_buffer.strip():
            self._console.thinking(self._thinking_buffer)

        answer = _sanitize_final_response(self._buffer)
        if answer:
            answer_label = getattr(self._console, "answer_label", None)
            if callable(answer_label):
                answer_label()
            self._console.markdown(
                answer,
                indent=_FINAL_RESPONSE_INDENT_SPACES,
                margin_top=_FINAL_RESPONSE_MARGIN_TOP,
                margin_bottom=_FINAL_RESPONSE_MARGIN_BOTTOM,
            )

        self._console.response_label(self.elapsed, tool_count=self.tool_count, command=command)
        self._console.newline()
