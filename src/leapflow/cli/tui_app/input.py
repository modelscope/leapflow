# Copyright (c) Alibaba, Inc. and its affiliates.
"""Draft layout and slash-command completion for the TUI input area.

Provides interactive slash-command suggestions for the draft buffer.
The completer keeps command discovery read-only and lightweight: it only uses
the static command registry entries already loaded by the CLI layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import Completer, Completion, ThreadedCompleter
from prompt_toolkit.formatted_text.utils import fragment_list_to_text
from prompt_toolkit.layout import BufferControl, Window
from prompt_toolkit.layout.controls import UIContent
from prompt_toolkit.layout.screen import Char
from prompt_toolkit.utils import get_cwidth

from leapflow.cli.commands.registry import command_action_entries, resolve_command

if TYPE_CHECKING:
    from collections.abc import Iterable

    from prompt_toolkit.document import Document
    from prompt_toolkit.layout.containers import GetLinePrefixCallable


@dataclass(frozen=True)
class DraftInput:
    buffer: Buffer
    window: Window


def wrapped_display_rows(text: str, width: int) -> int:
    """Count wraps by glyph boundaries, like Window does when copying cells."""
    width = max(1, width)
    rows = 1
    used = 0
    for char in text:
        cells = get_cwidth(Char.display_mappings.get(char, char))
        if used + cells > width:
            rows += 1
            used = 0
        used += cells
    return rows


class _DraftContent(UIContent):
    def get_height_for_line(
        self,
        lineno: int,
        width: int,
        get_line_prefix: GetLinePrefixCallable | None,
        slice_stop: int | None = None,
    ) -> int:
        if get_line_prefix is not None or width <= 0:
            return super().get_height_for_line(lineno, width, get_line_prefix, slice_stop)
        text = fragment_list_to_text(self.get_line(lineno))
        if slice_stop is not None:
            # Window passes the cursor column as slice_stop. Include the cell
            # it occupies: at a wrap boundary that cell is on the next row.
            text = text[:slice_stop + 1]
        return wrapped_display_rows(text, width)


class DraftBufferControl(BufferControl):
    """Keep wrapped scrolling in sync with the cells that Window paints.

    prompt_toolkit estimates scroll offsets from ceil(total cells / width).
    A wide glyph that won't fit leaves a gap, so that estimate can leave the
    cursor below the viewport and cause Window to place it at screen (0, 0).
    """

    def create_content(self, width: int, height: int, preview_search: bool = False) -> UIContent:
        content = super().create_content(width, height, preview_search)
        return _DraftContent(
            get_line=content.get_line,
            line_count=content.line_count,
            cursor_position=content.cursor_position,
            menu_position=content.menu_position,
            show_cursor=content.show_cursor,
        )


_MAX_DESCRIPTION_WIDTH = 88


def _truncate_meta(text: str, *, width: int = _MAX_DESCRIPTION_WIDTH) -> str:
    normalized = " ".join(str(text).split())
    if len(normalized) <= width:
        return normalized
    return normalized[: max(0, width - 1)].rstrip() + "…"


_CONFIG_ACTIONS: tuple[tuple[str, str], ...] = (
    ("show", "Show effective config values"),
    ("list", "List keys with values, types, scopes, and descriptions"),
    ("keys", "List writable keys only"),
    ("get", "Show one config value"),
    ("set", "Set one config value"),
    ("unset", "Remove one saved config value"),
    ("sources", "Show config source files"),
    ("llm", "Configure the primary LLM provider"),
    ("secret", "Manage stored secret refs"),
)

_CONFIG_LLM_ACTIONS: tuple[tuple[str, str], ...] = (
    ("show", "Show current LLM configuration"),
    ("set", "Set LLM model, base URL, or API key"),
    ("services", "Manage profile specialist services"),
)

_CONFIG_SERVICE_ACTIONS: tuple[tuple[str, str], ...] = (
    ("show", "Show specialist declarations without endpoint calls"),
    ("prepare", "Verify pinned hub files and installed runtime; never download"),
    ("download", "Explicitly download/resume the selected model snapshot"),
    ("serve", "Start this owner's pinned runtime from complete local artifacts"),
    ("status", "Read model artifacts and exact serving ownership"),
    ("stop", "Stop only this owner's model process after sessions close"),
    ("enable", "Enable future service admission; never start serving"),
    ("disable", "Revoke future admission; never stop external serving"),
    ("set", "Upsert one declaration: set <id> --file <path>"),
    ("unset", "Remove future admission: unset <id>"),
    ("check", "Validate locally; --case checks an approved fixture without execution"),
    ("permissions", "List model consent: permissions [service_id]"),
    ("revoke", "Revoke model consent without disabling: revoke <service_id>"),
)

_CONFIG_LLM_SET_FLAGS: tuple[tuple[str, str], ...] = (
    ("--model", "Model name (e.g. qwen3.7-plus)"),
    ("--base-url", "OpenAI-compatible endpoint URL"),
    ("--api-key", "API key (stored in the local vault)"),
    ("--context-length", "Context window size (tokens)"),
    ("--max-retries", "Max request retries"),
    ("--scope", "Config scope: profile"),
)

_CONFIG_SECRET_ACTIONS: tuple[tuple[str, str], ...] = (
    ("list", "List stored secret refs"),
    ("set", "Store a secret value: set <ref> <value>"),
    ("get", "Read a secret value (add --reveal to show)"),
    ("delete", "Remove a stored secret"),
)


_BOARD_VERBS: tuple[tuple[str, str], ...] = (
    ("templates", "List the available board lenses"),
    ("status", "Show board observations and their ids"),
    ("refresh", "Re-run the session observation now"),
    ("pause", "Pause the session observation"),
    ("resume", "Resume a paused observation"),
    ("stop", "Stop an observation"),
    ("devices", "List the peripherals LeapFlow can see"),
    ("device", "Open one device's page: /board device <id>"),
    ("preview", "Approve and open a live preview: /board preview <id>"),
    ("rescan", "Re-run device discovery (picks up a hot-plug)"),
)
"""Reserved ``/board`` verbs, mirroring the dispatcher's own set.

A second literal list is a drift risk, so a test asserts the two agree rather than
trusting them to: a verb the dispatcher accepts but never offers is undiscoverable, and
one offered but rejected is worse than no completion at all.

The two-token verbs (``device``, ``preview``, and the watch-id controls) are offered
here but their *argument* is not completed -- see ``_board_completions``.
"""


@dataclass(frozen=True)
class ConfigCompletionField:
    """Compact config field metadata used by slash completion."""

    key: str
    description: str
    value_type: str = ""
    value_hint: str = ""
    category: str = ""


class SlashCommandCompleter(Completer):
    """Complete slash commands with display text and descriptions.

    The returned ``Completion`` objects are intentionally prompt_toolkit-native:
    ``display`` renders the left command column and ``display_meta`` renders the
    right description column used by ``CompletionsMenu``.  This gives LeapFlow a
    Hermes-style slash menu without owning a custom focus or scroll state.
    """

    def __init__(
        self,
        commands: Sequence[tuple[str, str]],
        config_fields: Sequence[object] = (),
        board_templates: Sequence[str] = (),
    ) -> None:
        self._commands = tuple(commands)
        self._config_fields = tuple(_normalize_config_field(item) for item in config_fields)
        self._board_templates = tuple(sorted({str(name) for name in board_templates if name}))

    @property
    def commands(self) -> tuple[tuple[str, str], ...]:
        """Return the immutable command catalog used by this completer."""
        return self._commands

    def get_completions(
        self,
        document: "Document",
        complete_event,
    ) -> "Iterable[Completion]":
        text = document.text_before_cursor.lstrip()
        if not text:
            return
        has_slash = text.startswith("/")
        if not has_slash and " " in text:
            return
        if text.startswith("/config "):
            yield from self._config_completions(text)
            return
        if text.startswith("/board "):
            yield from self._board_completions(text)
            return
        if text.startswith("/schedule "):
            yield from self._schedule_completions(text)
            return
        if text.startswith("/host "):
            yield from self._command_action_completions("host", text, "/host ")
            return
        if text.startswith("/voice "):
            yield from self._command_action_completions("voice", text, "/voice ")
            return

        query = text.lstrip("/").lower()
        for command, description in self._commands:
            command_lower = command.lower()
            if query and not command_lower.startswith(query):
                continue
            completion = f"/{command}" if has_slash else command
            yield Completion(
                completion,
                start_position=-len(text),
                display=f"/{command}",
                display_meta=_truncate_meta(description),
            )

    def _board_completions(self, text: str) -> "Iterable[Completion]":
        """Offer the reserved verbs and the installed lenses after ``/board ``.

        Both, not one: the dispatcher accepts a verb *or* a template name in the same
        position and rejects anything else, so offering only half of that vocabulary
        leaves the other half undiscoverable. The lens list is read from the template
        library rather than enumerated, because templates are files an operator can add.
        """
        tail = text[len("/board "):]
        parts = tail.split()
        # A second token is a watch id or a device id: values that live in the running
        # daemon and change while the TUI is open, so a list captured at startup would
        # keep offering something already unplugged. The dispatcher accepts a unique
        # *prefix* instead, which is what makes a long discovered id typeable.
        if len(parts) > 1 or (parts and tail.endswith(" ")):
            return
        prefix = parts[0].lower() if parts else ""
        start = -len(prefix)
        for verb, description in _BOARD_VERBS:
            if prefix and not verb.startswith(prefix):
                continue
            yield Completion(
                verb, start_position=start, display=verb,
                display_meta=_truncate_meta(description),
            )
        for name in self._board_templates:
            if prefix and not name.startswith(prefix):
                continue
            yield Completion(
                name, start_position=start, display=name,
                display_meta=_truncate_meta("Open this lens"),
            )

    _SCHEDULE_VERBS: tuple[tuple[str, str], ...] = (
        ("list", "List active scheduled tasks"),
        ("status", "Show detailed status for one task (mode, runs, history)"),
        ("history", "Show recent execution log entries"),
        ("cancel", "Cancel/disable a scheduled task"),
        ("pause", "Pause a scheduled task (stops firing)"),
        ("resume", "Resume a paused scheduled task"),
        ("edit", "Edit a task's trigger expression"),
        ("run", "Immediately execute a scheduled task (fire once)"),
        ("doctor", "Show scheduler diagnostics and health summary"),
    )

    def _schedule_completions(self, text: str) -> "Iterable[Completion]":
        """Offer subcommands after ``/schedule ``."""
        tail = text[len("/schedule "):]
        parts = tail.split()
        # After the subcommand, the user types a task_id — no static completion.
        if len(parts) > 1 or (parts and tail.endswith(" ")):
            return
        prefix = parts[0].lower() if parts else ""
        start = -len(prefix)
        for verb, description in self._SCHEDULE_VERBS:
            if prefix and not verb.startswith(prefix):
                continue
            yield Completion(
                verb, start_position=start, display=verb,
                display_meta=_truncate_meta(description),
            )

    def _command_action_completions(
        self,
        command_name: str,
        text: str,
        prefix_text: str,
    ) -> "Iterable[Completion]":
        """Offer declared single-token actions for one slash command."""
        command = resolve_command(command_name)
        if command is None:
            return
        tail = text[len(prefix_text):]
        parts = tail.split()
        if len(parts) > 1 or (parts and tail.endswith(" ")):
            return
        prefix = parts[0] if parts else ""
        yield from _complete_pairs(command_action_entries(command), prefix, -len(prefix))

    def _config_completions(self, text: str) -> "Iterable[Completion]":
        tail = text[len("/config "):]
        parts = tail.split()
        ends_space = tail.endswith(" ")
        if not parts:
            yield from _complete_pairs(_CONFIG_ACTIONS, "", 0)
            return

        action = parts[0]
        if len(parts) == 1 and not ends_space:
            yield from _complete_pairs(_CONFIG_ACTIONS, action, -len(action))
            return

        if action in {"show", "get", "set", "unset"}:
            if len(parts) == 1 and ends_space:
                yield from self._config_key_completions("", 0)
                return
            if len(parts) == 2 and not ends_space:
                yield from self._config_key_completions(parts[1], -len(parts[1]))
                return
            if action == "set" and len(parts) == 2 and ends_space:
                yield from self._config_value_completions(parts[1], "", 0)
                return
            if action == "set" and len(parts) == 3 and not ends_space:
                yield from self._config_value_completions(parts[1], parts[2], -len(parts[2]))
                return

        if action == "list":
            if len(parts) == 1 and ends_space:
                yield from self._config_category_completions("", 0)
                return
            if len(parts) == 2 and not ends_space:
                yield from self._config_category_completions(parts[1], -len(parts[1]))
            return

        if action == "llm":
            if len(parts) == 1 and ends_space:
                yield from _complete_pairs(_CONFIG_LLM_ACTIONS, "", 0)
                return
            if len(parts) == 2 and not ends_space:
                yield from _complete_pairs(_CONFIG_LLM_ACTIONS, parts[1], -len(parts[1]))
                return
            if len(parts) >= 2 and parts[1] == "services":
                if len(parts) == 2 and ends_space:
                    yield from _complete_pairs(_CONFIG_SERVICE_ACTIONS, "", 0)
                elif len(parts) == 3 and not ends_space:
                    yield from _complete_pairs(_CONFIG_SERVICE_ACTIONS, parts[2], -len(parts[2]))
                elif len(parts) >= 4 and parts[2] in {"set", "check"}:
                    flag = (("--file", "YAML/JSON declaration file") if parts[2] == "set" else
                            ("--case", "Approved synthetic/recorded JSON fixture"))
                    last = parts[-1]
                    if not ends_space and last.startswith("-"):
                        yield from _complete_pairs((flag,), last, -len(last))
                    elif len(parts) == 4 and ends_space:
                        yield from _complete_pairs((flag,), "", 0)
                return
            if len(parts) >= 2 and parts[1] == "set":
                last = parts[-1]
                if not ends_space and last.startswith("-"):
                    # Completing a flag name.
                    yield from _complete_pairs(_CONFIG_LLM_SET_FLAGS, last, -len(last))
                elif ends_space and not last.startswith("-"):
                    # Finished a value (or bare `set`); offer the next flag. After a
                    # flag token the user needs to type its value, so suggest nothing.
                    yield from _complete_pairs(_CONFIG_LLM_SET_FLAGS, "", 0)
            return

        if action == "secret":
            if len(parts) == 1 and ends_space:
                yield from _complete_pairs(_CONFIG_SECRET_ACTIONS, "", 0)
                return
            if len(parts) == 2 and not ends_space:
                yield from _complete_pairs(_CONFIG_SECRET_ACTIONS, parts[1], -len(parts[1]))
            return

    def _config_key_completions(self, prefix: str, start_position: int) -> "Iterable[Completion]":
        query = prefix.lower()
        for item in self._config_fields:
            if query and not item.key.lower().startswith(query):
                continue
            yield Completion(
                item.key,
                start_position=start_position,
                display=item.key,
                display_meta=_truncate_meta(item.description),
            )

    def _config_category_completions(self, prefix: str, start_position: int) -> "Iterable[Completion]":
        seen: set[str] = set()
        query = prefix.lower()
        for item in self._config_fields:
            category = item.key.split(".", 1)[0]
            if category in seen or (query and not category.startswith(query)):
                continue
            seen.add(category)
            yield Completion(
                category,
                start_position=start_position,
                display=category,
                display_meta=_truncate_meta(f"List {item.category or category} config fields"),
            )

    def _config_value_completions(self, key: str, prefix: str, start_position: int) -> "Iterable[Completion]":
        field = next((item for item in self._config_fields if item.key == key), None)
        if field is None:
            return
        choices = _value_choices(field)
        query = prefix.lower()
        for choice in choices:
            if query and not choice.lower().startswith(query):
                continue
            yield Completion(
                choice,
                start_position=start_position,
                display=choice,
                display_meta=_truncate_meta(field.value_hint or field.description),
            )


def _complete_pairs(pairs: Sequence[tuple[str, str]], prefix: str, start_position: int) -> "Iterable[Completion]":
    query = prefix.lower()
    for value, description in pairs:
        if query and not value.lower().startswith(query):
            continue
        yield Completion(
            value,
            start_position=start_position,
            display=value,
            display_meta=_truncate_meta(description),
        )


def _normalize_config_field(item: object) -> ConfigCompletionField:
    if isinstance(item, ConfigCompletionField):
        return item
    if isinstance(item, dict):
        return ConfigCompletionField(
            key=str(item.get("key") or ""),
            description=str(item.get("description") or ""),
            value_type=str(item.get("type") or item.get("value_type") or ""),
            value_hint=str(item.get("value_hint") or ""),
            category=str(item.get("category") or ""),
        )
    if hasattr(item, "key"):
        return ConfigCompletionField(
            key=str(getattr(item, "key", "")),
            description=str(getattr(item, "description", "")),
            value_type=str(getattr(item, "value_type", "")),
            value_hint=str(getattr(item, "value_hint", "")),
            category=str(getattr(item, "category", "")),
        )
    if isinstance(item, tuple) and len(item) >= 4:
        return ConfigCompletionField(str(item[0]), str(item[1]), str(item[2]), str(item[3]))
    if isinstance(item, tuple) and len(item) >= 2:
        return ConfigCompletionField(str(item[0]), str(item[1]))
    return ConfigCompletionField(str(item), "")


def _value_choices(field: ConfigCompletionField) -> tuple[str, ...]:
    if field.value_type == "bool" or field.value_hint == "true|false":
        return ("true", "false")
    if "|" in field.value_hint and " " not in field.value_hint:
        return tuple(part for part in field.value_hint.split("|") if part)
    return ()


def build_completer(
    commands: Sequence[tuple[str, str]],
    config_fields: Sequence[object] = (),
    board_templates: Sequence[str] = (),
) -> ThreadedCompleter:
    """Create a threaded slash-command completer for the TextArea."""
    return ThreadedCompleter(
        SlashCommandCompleter(
            commands or [], config_fields=config_fields, board_templates=board_templates
        )
    )
