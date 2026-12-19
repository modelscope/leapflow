# Copyright (c) Alibaba, Inc. and its affiliates.
"""Tests for the semantic desktop tool schema layer and registration plugin."""

from __future__ import annotations

from leapflow.platform.adapters.mock import MockExecutionAdapter, MockPerceptionAdapter
from leapflow.skills.semantic_adapter import SemanticAdapter
from leapflow.skills.semantic_schema import (
    DESKTOP_CATEGORY,
    SEMANTIC_TOOL_NAMES,
    parse_param_spec,
    semantic_requires_approval,
    semantic_tool_to_openai,
)
from leapflow.skills.tool_types import ToolDefinition
from leapflow.plugins.tool_plugins.desktop_semantic import (
    DesktopSemanticPlugin,
    build_semantic_tool_entries,
)


def _definition(name: str, parameters: dict[str, str] | None = None) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description=f"test {name}",
        parameters=parameters or {"target": "string (required) — element to act on"},
    )


def _adapter() -> SemanticAdapter:
    return SemanticAdapter(perception=object(), execution=object())


def test_parameter_specs_preserve_types_requirements_and_fallbacks() -> None:
    cases = (
        ("string (required) — text to type", "string", True, "text to type"),
        (
            "number (optional, default=30) — max seconds to wait",
            "number",
            False,
            "max seconds to wait",
        ),
        ("boolean — whether to wait", "boolean", False, "whether to wait"),
        ("int (required)", "integer", True, ""),
        ("??? weird", "string", False, "??? weird"),
    )
    for text, kind, required, description in cases:
        spec = parse_param_spec(text)
        assert (spec.type, spec.required, spec.description) == (kind, required, description), text
    assert not parse_param_spec("").required


def test_schema_disclosure_preserves_approval_and_parameter_contracts() -> None:
    mutating = {
        "click",
        "type_text",
        "shortcut",
        "switch_app",
        "open_url",
        "file_open",
        "set_clipboard",
        "scroll",
        "select_text",
        "right_click",
    }
    for name in SEMANTIC_TOOL_NAMES:
        schema = semantic_tool_to_openai(_definition(name))
        assert schema is not None, name
        func = schema["function"]
        assert func["name"] == name
        assert func["parameters"]["properties"]["target"]["type"] == "string"
        assert func["parameters"]["required"] == ["target"]
        meta = schema["x_leapflow"]
        assert meta == {
            "category": DESKTOP_CATEGORY,
            "risk_level": "medium" if name in mutating else "read_only",
            "schema_cost": "high",
            "requires_approval": name in mutating,
            **({"mutates_state": True, "execution_policy": "mutating_once",
                "approval_owner": "handler"} if name == "file_open" else {}),
        }, name
        assert semantic_requires_approval(name) is (name in mutating and name != "file_open"), name
    for name in ("file_list", "gp_shell_run"):
        assert semantic_tool_to_openai(_definition(name)) is None
        assert not semantic_requires_approval(name)


# ── Registration entries (single source of truth) ──────────────────────


def test_registration_covers_disclosed_tools_and_execution_traits() -> None:
    """Executor traits preserved from the original registration site."""
    entries = {e.name: e for e in build_semantic_tool_entries(_adapter())}
    assert set(entries) == SEMANTIC_TOOL_NAMES

    # Mutating UI tools declare mutates_state; click/right_click carry a
    # describer so the policy gate can resolve element_index params.
    assert entries["click"].mutates_state is True
    assert callable(entries["click"].describer)
    assert entries["right_click"].mutates_state is True
    assert callable(entries["right_click"].describer)
    for name in (
        "type_text",
        "shortcut",
        "switch_app",
        "open_url",
        "file_open",
        "set_clipboard",
        "scroll",
        "select_text",
    ):
        assert entries[name].mutates_state is True

    # Observation tools are read-only.
    for name in ("observe_ui", "list_apps", "list_windows", "screenshot"):
        assert entries[name].mutates_state is False

    # Wait tools mutate (clear dedup cache) but are not forward progress.
    for name in ("wait", "wait_until", "wait_until_stable"):
        assert entries[name].mutates_state is True
        assert entries[name].counts_as_progress is False

    # Every entry exposes an async-callable handler.
    for entry in entries.values():
        assert callable(entry.handler)


def test_plugin_lifecycle_keeps_schemas_handlers_and_version_in_sync() -> None:
    plugin = DesktopSemanticPlugin()
    initial_version = plugin.version
    assert not plugin.active
    assert plugin.get_semantic_schemas() == [] and plugin.get_semantic_handlers() == {}
    perception = MockPerceptionAdapter()
    plugin.bind_runtime(perception=perception)
    assert not plugin.active and plugin.version == initial_version
    plugin.bind_runtime(execution=MockExecutionAdapter())
    assert plugin.active and plugin.version > initial_version
    active_version = plugin.version
    schemas = plugin.get_semantic_schemas()
    names = [item["function"]["name"] for item in schemas]
    assert names == sorted(SEMANTIC_TOOL_NAMES)
    assert set(plugin.get_semantic_handlers()) == set(names)
    by_name = {item["function"]["name"]: item for item in schemas}
    assert by_name["click"]["x_leapflow"] == {
        "category": DESKTOP_CATEGORY,
        "risk_level": "medium",
        "schema_cost": "high",
        "requires_approval": True,
    }
    observe = by_name["observe_ui"]
    assert observe["x_leapflow"]["risk_level"] == "read_only"
    assert not observe["x_leapflow"]["requires_approval"]
    assert sorted(observe["function"]["parameters"]["required"]) == ["pid", "window_id"]
    plugin.bind_runtime(perception=None)
    assert not plugin.active and plugin.version > active_version
    assert plugin.get_semantic_schemas() == [] and plugin.get_semantic_handlers() == {}
    offline_version = plugin.version
    plugin.bind_runtime(perception=perception)
    assert plugin.active and plugin.version > offline_version
    assert set(plugin.get_semantic_handlers()) == SEMANTIC_TOOL_NAMES
