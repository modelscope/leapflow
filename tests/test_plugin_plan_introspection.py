# Copyright (c) Alibaba, Inc. and its affiliates.
"""Plugin command presentation; plan RPC and persistence live in journey R7."""

from __future__ import annotations

from leapflow.cli.commands.slash_handlers import (
    plugin_generate_start_payload,
    render_command_payload,
)


class _Console:
    def __init__(self) -> None:
        self.printed: list[object] = []
        self.systems: list[str] = []
        self.successes: list[str] = []
        self.warnings: list[str] = []

    def print(self, value: object) -> None:
        self.printed.append(value)

    def system(self, value: str) -> None:
        self.systems.append(value)

    def success(self, value: str) -> None:
        self.successes.append(value)

    def warning(self, value: str) -> None:
        self.warnings.append(value)


def test_plugin_command_renders_registry_and_failed_generation() -> None:
    console = _Console()
    payload = {
        "ok": True,
        "view": "plugin_list",
        "plugin_count": 1,
        "plugins": [
            {
                "plugin_id": "text_utils",
                "category": "general",
                "tool_count": 2,
                "state": "active",
                "generation": 1,
            }
        ],
    }

    render_command_payload(console, payload)

    assert console.printed, "plugin_list should render a Rich table in daemon command path"
    assert console.systems == ["1 plugins registered"]
    failed = {
        "ok": False,
        "view": "plugin_generate",
        "error": "Generation failed: bad schema",
        "steps": [{"name": "generate_attempt_1", "status": "failed", "detail": "bad schema"}],
        "duration_s": 12.5,
    }
    rendered = len(console.printed)
    render_command_payload(console, failed)
    assert len(console.printed) > rendered, "Failed generation must still render stage details"
    assert console.warnings == ["Generation failed: bad schema"]


def test_plugin_generate_start_payload_explains_long_running_steps() -> None:
    payload = plugin_generate_start_payload('generate "new sandbox for windows"')

    assert payload is not None
    assert payload["plugin_id"] == "new_sandbox_windows"
    assert payload["mode"] == "install"
    assert len(payload["steps"]) >= 4
