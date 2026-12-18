# Copyright (c) Alibaba, Inc. and its affiliates.
"""Slash-command registry and dispatch.

Single source of truth for all REPL commands.  The registry drives:
- Tab completion (via ``LeapApp``)
- ``/help`` categorized display
- Dispatch in the interactive loop
- Command alias resolution

Adding a new command = appending one ``CommandDef`` to ``COMMAND_REGISTRY``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Literal, Optional, Tuple


class CommandEffect(str, Enum):
    """User-visible impact level for a slash command."""

    READ_ONLY = "read_only"
    SESSION = "session"
    HOST_CONTROL = "host_control"
    EXTERNAL = "external"
    DESTRUCTIVE = "destructive"


class CommandExecution(str, Enum):
    """Execution shape used by the TUI to explain command behavior."""

    INSTANT = "instant"
    SHORT_OPERATION = "short_operation"
    STREAMING = "streaming"
    LONG_RUNNING = "long_running"
    BACKGROUND = "background"


CommandRuntime = Literal["in_process", "daemon"]


@dataclass(frozen=True)
class CommandAction:
    """A discoverable action accepted by a slash command."""

    name: str
    description: str
    aliases: Tuple[str, ...] = ()
    default: bool = False


@dataclass(frozen=True)
class CommandDef:
    """Definition of a single slash command."""

    name: str
    description: str
    category: str
    aliases: Tuple[str, ...] = ()
    args_hint: str = ""
    actions: Tuple[CommandAction, ...] = ()
    client_local: bool = False
    requires_host: bool = False
    requires_llm: bool = False
    effect: CommandEffect = CommandEffect.READ_ONLY
    execution: CommandExecution = CommandExecution.INSTANT

    def supports_runtime(self, runtime: CommandRuntime) -> bool:
        """All commands support all runtimes.

        Client-local commands are handled directly by the TUI without RPC.
        Engine-routed commands are dispatched through daemon RPC in daemon mode.
        """
        return True


def _action_args_hint(actions: Tuple[CommandAction, ...]) -> str:
    """Build a command argument hint from declared actions."""
    return f"[{'|'.join(action.name for action in actions)}]" if actions else ""


HOST_ACTIONS: Tuple[CommandAction, ...] = (
    CommandAction(
        "status",
        "Inspect the CuaDriver connection and operation health",
        default=True,
    ),
    CommandAction(
        "start",
        "Start CuaDriver OS control for this session",
        aliases=("on", "up", "enable"),
    ),
    CommandAction(
        "stop",
        "Stop desktop control; chat and non-OS tools remain available",
        aliases=("off", "down", "disable"),
    ),
    CommandAction(
        "restart",
        "Restart CuaDriver OS control and reset driver health",
    ),
)


VOICE_ACTIONS: Tuple[CommandAction, ...] = (
    CommandAction(
        "start",
        "Start voice mode with the declared local microphone",
        aliases=("enter",),
        default=True,
    ),
    CommandAction("stop", "Stop voice and verify capture disposal and hold", aliases=("close",)),
    CommandAction("mute", "Mute this caller's spoken output"),
    CommandAction("unmute", "Unmute this caller's spoken output"),
    CommandAction("commit", "Commit the current bounded voice input"),
    CommandAction("interrupt", "Interrupt this caller's semantic/output epoch"),
    CommandAction("status", "Show this caller's voice attachment status"),
)


# ── Registry (single source of truth) ────────────────────────────────

COMMAND_REGISTRY: Tuple[CommandDef, ...] = (
    # Session (client_local: handled directly by the TUI without daemon RPC)
    CommandDef("help", "Show available commands", "Session", aliases=("?", "帮助"), client_local=True),
    CommandDef("clear", "Clear screen and reset display", "Session", client_local=True),
    CommandDef("exit", "Quit LeapFlow", "Session", aliases=("quit", "q", "退出"), client_local=True),
    CommandDef("status", "Show session info, model, context, and platform", "Session"),
    CommandDef(
        "host",
        "Inspect or control CuaDriver OS control",
        "Session",
        args_hint=_action_args_hint(HOST_ACTIONS),
        actions=HOST_ACTIONS,
        effect=CommandEffect.HOST_CONTROL,
        execution=CommandExecution.SHORT_OPERATION,
    ),

    # Task Control (client_local: queue state is TUI-side)
    CommandDef("cancel", "Cancel the currently running task", "Task Control", aliases=("abort",), client_local=True, effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("skip", "Skip the current running task and continue the queue", "Task Control", client_local=True, effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("pause", "Pause starting queued tasks", "Task Control", client_local=True, effect=CommandEffect.SESSION, execution=CommandExecution.INSTANT),
    CommandDef("resume", "Resume queued task execution", "Task Control", client_local=True, effect=CommandEffect.SESSION, execution=CommandExecution.INSTANT),
    CommandDef("queue", "Show or clear queued tasks", "Task Control", args_hint="[clear]", client_local=True, effect=CommandEffect.READ_ONLY),
    CommandDef("drop", "Remove a queued task by id", "Task Control", args_hint="<id>", client_local=True, effect=CommandEffect.SESSION),
    CommandDef("attach", "Resume receiving a turn that outlived a lost leapd connection", "Task Control", args_hint="[request_id]", client_local=True, effect=CommandEffect.READ_ONLY, execution=CommandExecution.STREAMING),

    # Chat
    CommandDef("model", "Show or switch active model", "Chat", args_hint="[model_name]", requires_llm=True),
    CommandDef("config", "View or update runtime configuration", "Chat", args_hint="[show|list|keys|sources|get|set|unset|llm|secret] ...", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("usage", "Show token usage for current session", "Chat", requires_llm=True),
    CommandDef("orient", "Show the agent's unified orientation (layered) and pending re-entries", "Chat", effect=CommandEffect.READ_ONLY),

    # Teaching
    CommandDef("teach", "Learn a media source, or start live teaching without arguments", "Teaching", args_hint="[<path-or-url> --goal <text> --skill <name> --workcell <node/cell> --trajectory <id>]", effect=CommandEffect.SESSION, execution=CommandExecution.STREAMING),
    CommandDef("teach import", "Assess and learn from finite media without recording or motion", "Teaching", args_hint="<path-or-url> [--goal <text>] [--skill <name>] [--workcell <node/cell>] [--trajectory <id>]", effect=CommandEffect.SESSION, execution=CommandExecution.STREAMING),
    CommandDef("teach start", "Start teaching mode", "Teaching", args_hint="[goal] [--mode=gui|teleop|kinesthetic] [--leader=<dev> --follower=<dev>] [--device=<dev>]"),
    CommandDef("teach stop", "Stop and distill skill", "Teaching"),
    CommandDef("teach status", "Show distillation progress", "Teaching"),
    CommandDef("teach pause", "Pause recording", "Teaching"),
    CommandDef("teach resume", "Resume recording", "Teaching"),
    CommandDef("teach discard", "Discard current recording", "Teaching"),
    CommandDef("teach skip", "Mark last n steps as noise", "Teaching", args_hint="[n]"),
    CommandDef("annotate", "Add annotation during teaching", "Teaching", args_hint="<text>"),

    # Skills & Tools
    CommandDef("skill", "List all skills", "Skills & Tools", aliases=("skill list",)),
    CommandDef("skill show", "Show skill details", "Skills & Tools", args_hint="<name>"),
    CommandDef("skill review", "Inspect pending skill refinements", "Skills & Tools", args_hint="[suggestion_id]", effect=CommandEffect.READ_ONLY),
    CommandDef("skill approve", "Accept an exact pending skill refinement", "Skills & Tools", args_hint="<suggestion_id>", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("skill reject", "Reject a pending refinement without changing prose", "Skills & Tools", args_hint="<suggestion_id>", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("skill rollback", "Restore an owned archived document revision", "Skills & Tools", args_hint="<name> <revision>", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("skill disable", "Disable a skill", "Skills & Tools", args_hint="<name>"),
    CommandDef("skill delete", "Delete a skill", "Skills & Tools", args_hint="<name>"),
    CommandDef("skill curator", "Show curation report or manage skill lifecycle", "Skills & Tools", args_hint="[sweep|archive|reactivate|pin|unpin] ..."),
    CommandDef("tool", "List available tools", "Skills & Tools"),
    CommandDef("run", "Execute a skill by trigger", "Skills & Tools", args_hint="<trigger>", requires_llm=True, execution=CommandExecution.STREAMING),

    # Hub
    CommandDef("hub push", "Push skill to hub", "Hub", args_hint="<skill>"),
    CommandDef("hub pull", "Pull skill from hub", "Hub", args_hint="<skill>"),
    CommandDef("hub search", "Search hub for skills", "Hub", args_hint="<query>"),

    # Gateway
    CommandDef("gateway", "Show connected platforms and gateway status", "Gateway", effect=CommandEffect.EXTERNAL),

    # App Connector
    CommandDef("app", "List supported external apps or open an app setup guide", "App Connector", args_hint="[platform]"),
    CommandDef("app list", "List supported external apps", "App Connector"),
    CommandDef("app status", "Show App Connector status", "App Connector", args_hint="[platform]"),
    CommandDef("app connect", "Connect a supported external app", "App Connector", args_hint="<platform> [--option value]", effect=CommandEffect.EXTERNAL, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("app disconnect", "Disconnect an external app but keep configuration", "App Connector", args_hint="<platform>", effect=CommandEffect.EXTERNAL, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("app remove", "Remove an app configuration", "App Connector", args_hint="<platform>", effect=CommandEffect.DESTRUCTIVE, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("app events", "Inspect or control an app event source", "App Connector", args_hint="[status|start|stop] <platform>", effect=CommandEffect.EXTERNAL, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("app actions", "List App Connector action domains", "App Connector", args_hint="<platform>"),

    # Plugins (self-management)
    CommandDef("plugin", "List all plugins", "Skills & Tools", aliases=("plugin list",)),
    CommandDef("plugin status", "Show plugin details and trust level", "Skills & Tools", args_hint="<id>"),
    CommandDef("plugin plan", "Show adaptive plugin capability decisions and plans", "Skills & Tools", args_hint="[--latest|--limit <n>]", effect=CommandEffect.READ_ONLY),
    CommandDef("plugin reload", "Hot-reload a plugin (daemon mode, approval required)", "Skills & Tools", args_hint="<id>", requires_host=True, effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("plugin disable", "Disable a plugin (daemon mode, approval required)", "Skills & Tools", args_hint="<id>", requires_host=True, effect=CommandEffect.DESTRUCTIVE, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("plugin enable", "Re-enable a disabled plugin (daemon mode, approval required)", "Skills & Tools", args_hint="<id>", requires_host=True, effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("plugin generate", "Generate and install a plugin from a natural-language description", "Skills & Tools", args_hint="[--preview|--dry-run|--id <id>] <description>", requires_host=True, effect=CommandEffect.SESSION, execution=CommandExecution.LONG_RUNNING),

    # Scheduler — a single namespace; the bare command lists scheduled tasks.
    CommandDef("schedule", "List scheduled tasks", "Scheduler", aliases=("schedule list",), args_hint="[list|status|history|cancel] ...", effect=CommandEffect.READ_ONLY, execution=CommandExecution.INSTANT),
    CommandDef("schedule status", "Show detailed status for one task", "Scheduler", args_hint="<task_id>", effect=CommandEffect.READ_ONLY, execution=CommandExecution.INSTANT),
    CommandDef("schedule history", "Show recent execution log entries", "Scheduler", args_hint="[task_id]", effect=CommandEffect.READ_ONLY, execution=CommandExecution.INSTANT),
    CommandDef("schedule cancel", "Cancel/disable a scheduled task", "Scheduler", args_hint="<task_id>", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("schedule pause", "Pause a scheduled task (stops firing)", "Scheduler", args_hint="<task_id>", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("schedule resume", "Resume a paused scheduled task", "Scheduler", args_hint="<task_id>", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("schedule edit", "Edit a task's trigger expression", "Scheduler", args_hint="<task_id> <trigger_expr>", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("schedule run", "Immediately execute a scheduled task (fire once)", "Scheduler", args_hint="<task_id>", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("schedule doctor", "Show scheduler diagnostics and health summary", "Scheduler", effect=CommandEffect.READ_ONLY, execution=CommandExecution.INSTANT),

    # File Checkpoint
    CommandDef("checkpoint", "List recent file checkpoints for this session", "File Checkpoint", aliases=("checkpoint list",), args_hint="[list]", effect=CommandEffect.READ_ONLY, execution=CommandExecution.INSTANT),
    CommandDef("checkpoint rollback", "Rollback files to a checkpoint snapshot", "File Checkpoint", args_hint="<turn_id>", effect=CommandEffect.DESTRUCTIVE, execution=CommandExecution.SHORT_OPERATION),

    # Board & Monitors (LeapBoard) — one analysis target (current session),
    # rendered through a selectable template lens.
    CommandDef("board", "Analyze the current session, inspect peripherals, or preview a device", "Board", args_hint="[<template> | devices|device <id>|preview <id>|rescan | templates|refresh|pause|resume|stop|status]", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("board signals", "View signal flow health and live event stream", "Board", effect=CommandEffect.READ_ONLY, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("board templates", "List, add, remove, or show board templates", "Board", args_hint="[list|add <path.yaml> [--name id] [--force]|remove <id>|show <id>]", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("board refresh", "Re-analyze the current session (or a watch by id) now", "Board", args_hint="[<id>]", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("board pause", "Pause session analysis (or a watch by id)", "Board", args_hint="[<id>]", effect=CommandEffect.SESSION),
    CommandDef("board resume", "Resume session analysis (or a watch by id)", "Board", args_hint="[<id>]", effect=CommandEffect.SESSION),
    CommandDef("board stop", "Stop the current session (or a watch by id)", "Board", args_hint="[<id>]", effect=CommandEffect.SESSION),
    CommandDef("board status", "Show watch state, recent findings, and templates", "Board"),
    # Peripherals. ``devices``/``rescan`` are read-only observation; ``device`` opens a
    # page; ``preview`` is the one that can prompt, because it establishes the consent a
    # browser cannot obtain for itself.
    CommandDef("board devices", "List the peripherals LeapFlow can see", "Board", effect=CommandEffect.READ_ONLY, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("board device", "Open one device's page (id or unique prefix)", "Board", args_hint="<id>", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("board preview", "Approve and open a live device preview", "Board", args_hint="<id> [channel]", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),
    CommandDef("board rescan", "Re-run device discovery to pick up a hot-plug", "Board", effect=CommandEffect.SESSION, execution=CommandExecution.SHORT_OPERATION),

    # Diagnostics
    CommandDef("doctor", "Run system health diagnostics", "Diagnostics", args_hint="[--fix] [--section <name>]", effect=CommandEffect.READ_ONLY, execution=CommandExecution.SHORT_OPERATION),

    # Session Management
    CommandDef("session", "List or manage conversation sessions", "Session Management", aliases=("session list",), args_hint="[list|archive|pin|unpin|hide|unhide] ...", effect=CommandEffect.SESSION, execution=CommandExecution.INSTANT),
    CommandDef("session archive", "Archive a session", "Session Management", args_hint="<session_id>", effect=CommandEffect.SESSION, execution=CommandExecution.INSTANT),
    CommandDef("session pin", "Pin a session to the top", "Session Management", args_hint="<session_id>", effect=CommandEffect.SESSION, execution=CommandExecution.INSTANT),
    CommandDef("session unpin", "Unpin a session", "Session Management", args_hint="<session_id>", effect=CommandEffect.SESSION, execution=CommandExecution.INSTANT),
    CommandDef("session hide", "Hide a session from default listings", "Session Management", args_hint="<session_id>", effect=CommandEffect.SESSION, execution=CommandExecution.INSTANT),
    CommandDef("session unhide", "Unhide a previously hidden session", "Session Management", args_hint="<session_id>", effect=CommandEffect.SESSION, execution=CommandExecution.INSTANT),

    # Interaction
    CommandDef(
        "btw",
        "Ask a quick side question without affecting the main conversation",
        "Interaction",
        aliases=("aside",),
        args_hint="<question>",
        client_local=False,
        requires_llm=True,
        effect=CommandEffect.READ_ONLY,
        execution=CommandExecution.STREAMING,
    ),
    CommandDef(
        "voice",
        "Start realtime voice with the declared local microphone and control this caller's attachment",
        "Interaction",
        args_hint="[start|stop|mute|unmute|commit|interrupt|status] [device channel sample_rate channels[; device channel codec width height]]",
        actions=VOICE_ACTIONS,
        client_local=True,
        effect=CommandEffect.SESSION,
        execution=CommandExecution.SHORT_OPERATION,
    ),
)

# ── Derived structures ───────────────────────────────────────────────

def _build_lookup() -> Dict[str, CommandDef]:
    lookup: Dict[str, CommandDef] = {}
    for cmd in COMMAND_REGISTRY:
        lookup[cmd.name] = cmd
        for alias in cmd.aliases:
            lookup[alias] = cmd
    return lookup


_COMMAND_LOOKUP = _build_lookup()


def resolve_command(text: str) -> Optional[CommandDef]:
    """Resolve user input to a CommandDef, handling aliases and multi-word commands.

    Tries longest match first: ``skill show foo`` matches ``skill show``
    before ``skill``.
    """
    words = text.strip().lower().split()
    for length in range(min(len(words), 3), 0, -1):
        key = " ".join(words[:length])
        if key in _COMMAND_LOOKUP:
            return _COMMAND_LOOKUP[key]
    return None


def resolve_command_action(command: CommandDef, args: str) -> CommandAction | None:
    """Resolve one declared action, including its aliases, for ``command``."""
    words = args.strip().lower().split()
    if not words:
        return next((action for action in command.actions if action.default), None)
    if len(words) != 1:
        return None
    candidate = words[0]
    return next(
        (
            action
            for action in command.actions
            if candidate == action.name or candidate in action.aliases
        ),
        None,
    )


def command_action_usage(command: CommandDef) -> str:
    """Return the canonical usage form for a command with declared actions."""
    return f"Usage: /{command.name} {_action_args_hint(command.actions)}".rstrip()


def command_action_entries(command: CommandDef) -> Tuple[Tuple[str, str], ...]:
    """Return completion-ready action names and descriptions for ``command``."""
    return tuple((action.name, action.description) for action in command.actions)


def commands_by_category(
    runtime: CommandRuntime | None = None,
    *,
    include_unsupported: bool = True,
) -> Dict[str, List[CommandDef]]:
    """Group commands by category for display."""
    groups: Dict[str, List[CommandDef]] = {}
    for cmd in COMMAND_REGISTRY:
        if runtime is not None and not include_unsupported and not cmd.supports_runtime(runtime):
            continue
        groups.setdefault(cmd.category, []).append(cmd)
    return groups


def completion_entries() -> List[Tuple[str, str]]:
    """Build the completion list for LeapApp's TextArea completer."""
    entries: List[Tuple[str, str]] = []
    for cmd in COMMAND_REGISTRY:
        entries.append((cmd.name, cmd.description))
    return entries
