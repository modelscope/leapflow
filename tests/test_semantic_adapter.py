# Copyright (c) Alibaba, Inc. and its affiliates.
"""SemanticAdapter window-target and element_index addressing.

Drives the real SemanticAdapter over the mock perception/execution adapters
(no object.__new__ shortcuts) to lock the wiring: list_windows supplies
pid/window_id, observe_ui snapshots a window with indexed elements, action
tools resolve element_index against the latest snapshot and address the
driver via element_token, and untargeted calls return structured guidance.
"""

from __future__ import annotations

import pytest

from leapflow.platform.adapters.mock import MockExecutionAdapter, MockPerceptionAdapter
from leapflow.plugins.tool_plugins.desktop_semantic import DesktopSemanticPlugin

pytestmark = pytest.mark.component


def _desktop() -> tuple[DesktopSemanticPlugin, MockExecutionAdapter]:
    execution = MockExecutionAdapter()
    plugin = DesktopSemanticPlugin()
    plugin.bind_runtime(perception=MockPerceptionAdapter(), execution=execution)
    assert plugin.active
    return plugin, execution


async def test_window_discovery_observation_and_actions_share_the_driver_target() -> None:
    plugin, execution = _desktop()
    tools = plugin.get_semantic_handlers()
    windows = await tools["list_windows"]({})
    assert windows["ok"]
    window = windows["windows"][0]
    target = {"pid": window["pid"], "window_id": window["window_id"]}
    assert all(isinstance(value, int) for value in target.values())
    observed = await tools["observe_ui"](target)
    assert observed["ok"]
    assert (observed["pid"], observed["window_id"]) == (target["pid"], target["window_id"])
    assert [element["element_index"] for element in observed["elements"]] == [0, 1, 2, 3]
    assert observed["elements"][3]["selected"] is True
    text = await tools["read_text"]({"element_index": 2})
    assert text["ok"] and text["text"] == "hello"
    clicked = await tools["click"]({"element_index": 0})
    assert clicked["ok"] and "state_after" in clicked
    action = next(record for record in execution.history if record["type"] == "ui_action")
    assert action["node_id"] == "s00000001:0" and action["action"] == "press"
    scrolled = await tools["scroll"]({"direction": "up", "amount": 5})
    assert scrolled["ok"]
    scroll = next(record for record in execution.history if record["type"] == "scroll")
    assert scroll["node_id"] == "" and scroll["direction"] == "up" and scroll["amount"] == 5
    assert (scroll["pid"], scroll["window_id"]) == (target["pid"], target["window_id"])
    met = await tools["wait_until"]({"condition": "Save", "timeout": 1, "poll_interval": 0.5})
    assert met["ok"] and met["met"]


async def test_missing_and_stale_targets_explain_how_to_recover_without_actions() -> None:
    plugin, execution = _desktop()
    tools = plugin.get_semantic_handlers()
    for name, params in (
        ("observe_ui", {}),
        ("scroll", {"direction": "down"}),
        ("wait_until", {"condition": "Save"}),
    ):
        missing = await tools[name](params)
        assert not missing["ok"] and missing["error"] == "missing_window_target", name
        if name == "observe_ui":
            assert "list_windows" in missing["suggestion"]
    screenshot = await tools["screenshot"]({})
    assert not screenshot["ok"] and screenshot["failure_code"] == "window_target_required"
    assert screenshot["retryable"] is False
    missing = await tools["click"]({"element_index": 0})
    assert not missing["ok"] and missing["error"] == "no_snapshot"
    assert execution.history == []
    observed = await tools["observe_ui"]({"pid": 100, "window_id": 1})
    assert observed["ok"]
    stale = await tools["click"]({"element_index": 99})
    assert not stale["ok"] and stale["error"] == "element_not_found: 99"
    assert "observe_ui" in stale["suggestion"]
    assert not any(record["type"] == "ui_action" for record in execution.history)


async def test_app_discovery_activation_and_typing_use_registered_handlers() -> None:
    plugin, execution = _desktop()
    tools = plugin.get_semantic_handlers()
    everything = await tools["list_apps"]({})
    assert [app["name"] for app in everything["apps"]] == ["Mock App"]
    none_match = await tools["list_apps"]({"filter": "absent"})
    assert none_match["apps"] == []
    running = await tools["list_apps"]({"running_only": True})
    app_id = running["apps"][0]["bundle_id"]
    assert [app["bundle_id"] for app in running["apps"]] == ["com.mock.app"]
    switched = await tools["switch_app"]({"app_id": app_id})
    assert switched["ok"] and (switched["pid"], switched["window_id"]) == (100, 1)
    activation = next(record for record in execution.history if record["type"] == "activate_app")
    assert activation["pid"] == switched["pid"]
    typed = await tools["type_text"]({"text": "hello"})
    assert typed["ok"]
    record = next(record for record in execution.history if record["type"] == "type_text")
    assert record == {"type": "type_text", "text": "hello"}


async def test_observation_supplies_human_readable_targets_to_the_policy_describer() -> None:
    plugin, _ = _desktop()
    adapter = plugin._adapter
    assert adapter.describe_element({"element_index": 0}) == ""
    await plugin.get_semantic_handlers()["observe_ui"]({"pid": 100, "window_id": 1})
    assert adapter.describe_element({"element_index": 0}) == "Button Save"
    assert adapter.describe_element({"element_index": 99}) == ""
    assert adapter.describe_element({}) == ""
