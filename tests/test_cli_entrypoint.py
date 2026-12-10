# Copyright (c) Alibaba, Inc. and its affiliates.
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import make_settings


def test_context_constructs_approval_gate_before_initialize(tmp_path) -> None:
    from leapflow.cli.context import Context

    ctx = Context(make_settings(str(tmp_path)), mock_host=True)

    assert hasattr(ctx, "_approval_gate")
    assert hasattr(ctx, "_tui_approval")
    assert not hasattr(ctx, "shortcuts")


def test_shortcut_commands_are_not_registered() -> None:
    from leapflow.cli.commands.registry import commands_by_category, resolve_command

    assert resolve_command("shortcut") is None
    assert resolve_command("shortcut add hello = hi") is None
    assert "Shortcuts" not in commands_by_category()


@pytest.mark.asyncio
async def test_config_slash_updates_model_and_hot_reloads(tmp_path) -> None:
    from leapflow.cli.context import Context
    from leapflow.cli.commands.slash_handlers import command_execute, render_config_payload

    ctx = Context(make_settings(str(tmp_path)), mock_host=True)
    await ctx.initialize()
    try:
        payload = await command_execute(ctx, "config", "llm set --model qwen3.7-plus")

        assert payload["ok"] is True
        assert payload["view"] == "config"
        assert payload["reloaded"] is True
        assert ctx.settings.llm_model == "qwen3.7-plus"
        assert "model: qwen3.7-plus" in ctx.settings.profile_layout.llm_config_path.read_text(encoding="utf-8")
        # The status bar lives in a separate TUI process and can only learn the new
        # model from this payload, so a mutation must echo the runtime values back.
        assert payload["model"] == "qwen3.7-plus"
        assert payload["llm_context_length"] == int(ctx.settings.llm_context_length)
        assert payload["changed_keys"], "the TUI keys its status refresh off changed_keys"

        payload = await command_execute(ctx, "config", "set memory.working_max_tokens 12000")
        assert payload["ok"] is True
        assert payload["reloaded"] is True
        assert ctx.settings.memory_working_max_tokens == 12000

        keys = await command_execute(ctx, "config", "keys")
        assert keys["ok"] is True
        assert "memory.working_max_tokens" in keys["sources"]

        fields = await command_execute(ctx, "config", "list memory")
        assert fields["ok"] is True
        assert fields["mode"] == "list"
        assert any(item["key"] == "memory.working_max_tokens" for item in fields["fields"])
        memory_field = next(item for item in fields["fields"] if item["key"] == "memory.working_max_tokens")
        assert memory_field["type"] == "int"
        assert memory_field["description"]

        detail = await command_execute(ctx, "config", "show memory.working_max_tokens")
        assert detail["ok"] is True
        assert detail["mode"] == "show_detail"
        assert detail["field"]["key"] == "memory.working_max_tokens"
        assert detail["field"]["type"] == "int"
        assert detail["field"]["description"]

        daemon_detail = await command_execute(ctx, "config", "show daemon.max_concurrent_turns")
        assert daemon_detail["ok"] is True
        assert daemon_detail["field"]["value"] == "3"
        assert daemon_detail["field"]["hot_reload"] == "restart-required"
        assert "restart" in daemon_detail["field"]["description"].lower()

        daemon_mutation = await command_execute(ctx, "config", "set daemon.max_concurrent_turns 4")
        assert daemon_mutation["ok"] is True
        assert daemon_mutation["warnings"]
        assert "leap daemon restart" in daemon_mutation["warnings"][0]

        class RecordingConsole:
            def __init__(self) -> None:
                self.rendered: list[object] = []
                self.systems: list[str] = []
                self.warnings: list[str] = []

            def print(self, renderable: object) -> None:
                self.rendered.append(renderable)

            def system(self, message: str) -> None:
                self.systems.append(message)

            def success(self, message: str) -> None:
                self.systems.append(message)

            def warning(self, message: str) -> None:
                self.warnings.append(message)

        console = RecordingConsole()
        render_config_payload(console, fields)  # type: ignore[arg-type]
        render_config_payload(console, detail)  # type: ignore[arg-type]
        render_config_payload(console, daemon_mutation)  # type: ignore[arg-type]
        assert len(console.rendered) == 2
        assert any("/config show <key>" in message for message in console.systems)
        assert any("leap daemon restart" in message for message in console.warnings)
    finally:
        await ctx.cleanup()


def test_config_list_table_adapts_to_terminal_width() -> None:
    from leapflow.cli.commands.slash_handlers import _build_config_list_table

    class Console:
        def __init__(self, width: int) -> None:
            self.width = width

    fields = [
        {
            "key": "memory.working_max_tokens",
            "value": 0,
            "type": "int",
            "scopes": ["profile", "workspace"],
            "hot_reload": "partial",
            "description": "Runtime context budget for working memory before compaction.",
        },
        {
            "key": "visual.track_enabled",
            "value": False,
            "type": "bool",
            "scopes": ["profile"],
            "hot_reload": False,
            "description": "Enable visual perception.",
        },
    ]

    compact = _build_config_list_table(Console(72), fields)
    assert [column.header for column in compact.columns] == ["Key", "Value", "Meta"]
    assert "Description" not in [column.header for column in compact.columns]
    assert "reload:partial" in compact.columns[2]._cells[0]
    assert compact.columns[1]._cells[0] == "0"
    assert compact.columns[1]._cells[1] == "False"

    medium = _build_config_list_table(Console(100), fields)
    assert [column.header for column in medium.columns] == ["Key", "Value", "Type", "Scope", "Reload"]
    assert medium.columns[4]._cells[0] == "partial"
    assert medium.columns[4]._cells[1] == "no"

    full = _build_config_list_table(Console(132), fields)
    assert [column.header for column in full.columns] == ["Key", "Value", "Type", "Scope", "Reload", "Description"]
    assert len(full.columns[1]._cells[0]) <= 48
    assert full.columns[4]._cells[0] == "partial"


@pytest.mark.asyncio
async def test_model_slash_is_config_shortcut(tmp_path) -> None:
    from leapflow.cli.context import Context
    from leapflow.cli.commands.slash_handlers import command_execute

    ctx = Context(make_settings(str(tmp_path)), mock_host=True)
    await ctx.initialize()
    try:
        payload = await command_execute(ctx, "model", "qwen3.7-plus")

        assert payload["ok"] is True
        assert payload["view"] == "model"
        assert payload["requested_model"] == "qwen3.7-plus"
        assert ctx.settings.llm_model == "qwen3.7-plus"
    finally:
        await ctx.cleanup()


@pytest.mark.asyncio
async def test_context_initialize_wires_gateway_approval_gate(tmp_path) -> None:
    from leapflow.cli.context import Context
    import leapflow.tools.gateway_tool as gateway_tool

    ctx = Context(make_settings(str(tmp_path)), mock_host=True)
    await ctx.initialize()
    try:
        assert gateway_tool._approval_gate is ctx._approval_orchestrator
        assert gateway_tool._approval_gate.grants is ctx._approval_orchestrator.grants
    finally:
        await ctx.cleanup()


@pytest.mark.asyncio
async def test_context_initialize_degrades_when_primary_db_is_locked(
    tmp_path,
    monkeypatch,
) -> None:
    from pathlib import Path

    from leapflow.cli.context import Context
    from leapflow.storage.duckdb_connect import DatabaseLockedError
    import leapflow.storage.connection as connection_module

    settings = make_settings(str(tmp_path))
    original_connect = connection_module._lock_aware_connect

    def locked_primary_connect(db_path: Path):
        if Path(db_path) == settings.duckdb_path:
            raise DatabaseLockedError(settings.duckdb_path, RuntimeError("locked"))
        return original_connect(db_path)

    monkeypatch.setattr(
        connection_module,
        "_lock_aware_connect",
        locked_primary_connect,
    )

    ctx = Context(settings, mock_host=True)
    await ctx.initialize()
    try:
        assert ctx.storage_volatile is True
        assert ctx.engine is not None
        assert ctx._db_holder.db_path != settings.duckdb_path
    finally:
        await ctx.cleanup()

def test_config_cli_secret_and_llm_set(monkeypatch, tmp_path, capsys) -> None:
    from leapflow.cli.commands import config as config_module
    from leapflow.config_service import normalize_secret_ref

    settings = make_settings(str(tmp_path))
    monkeypatch.setattr(config_module, "load_config", lambda: settings)

    assert normalize_secret_ref("llm.primary.api_key") == "secret://profile/llm/primary/api_key"
    assert normalize_secret_ref("secret://global/llm/shared/api_key", default_scope="profile") == "secret://global/llm/shared/api_key"
    assert config_module.cmd_config(argparse.Namespace(config_action="secret", secret_action="set", ref="llm.primary.api_key", value="sk-test", scope="profile")) == 0
    assert "secret://profile/llm/primary/api_key" in capsys.readouterr().out

    assert config_module.cmd_config(argparse.Namespace(config_action="secret", secret_action="get", ref="llm.primary.api_key", reveal=False, scope="profile")) == 0
    assert "is set" in capsys.readouterr().out

    assert config_module.cmd_config(argparse.Namespace(config_action="secret", secret_action="get", ref="llm.primary.api_key", reveal=True, scope="profile")) == 0
    assert capsys.readouterr().out.strip() == "sk-test"

    assert config_module.cmd_config(argparse.Namespace(config_action="llm", llm_action="set", api_key=None, ask_api_key=False, base_url=None, model="qwen3.7-plus", context_length=1_000_000, max_retries=None, scope="profile")) == 0
    llm_config = settings.profile_layout.llm_config_path.read_text(encoding="utf-8")
    assert "model: qwen3.7-plus" in llm_config
    assert "context_length: 1000000" in llm_config

    assert config_module.cmd_config(argparse.Namespace(config_action="keys")) == 0
    keys_output = capsys.readouterr().out
    assert "memory.working_max_tokens" in keys_output
    assert "visual.track_enabled" in keys_output
    assert "scheduler.tick_seconds" in keys_output

    assert config_module.cmd_config(argparse.Namespace(config_action="list", category="llm", json=False)) == 0
    list_output = capsys.readouterr().out
    assert "description:" in list_output
    assert "llm.model" in list_output
    assert "Primary LLM model" in list_output

    assert config_module.cmd_config(argparse.Namespace(config_action="show", key="llm.model")) == 0
    show_output = capsys.readouterr().out
    assert "llm.model" in show_output
    assert "value:" in show_output
    assert "description: Primary LLM model" in show_output

    assert config_module.cmd_config(argparse.Namespace(config_action="list", category="visual", json=True)) == 0
    list_json = json.loads(capsys.readouterr().out)
    assert any(item["key"] == "visual.track_enabled" and item["type"] == "bool" for item in list_json)

    assert config_module.cmd_config(argparse.Namespace(config_action="set", key="memory.working_max_tokens", value="12000", scope="profile")) == 0
    assert config_module.cmd_config(argparse.Namespace(config_action="set", key="visual.track_enabled", value="true", scope="profile")) == 0
    assert config_module.cmd_config(argparse.Namespace(config_action="show", key="daemon.max_concurrent_turns")) == 0
    daemon_show = capsys.readouterr().out
    assert "reload: restart-required" in daemon_show
    assert "value: 3" in daemon_show
    assert config_module.cmd_config(argparse.Namespace(config_action="set", key="daemon.max_concurrent_turns", value="4", scope="profile")) == 0
    daemon_set = capsys.readouterr().out
    assert "daemon.max_concurrent_turns" in daemon_set
    assert "leap daemon restart" in daemon_set
    assert config_module.cmd_config(argparse.Namespace(config_action="set", key="llm.api_key", value="sk-workspace", scope="workspace")) == 2
    assert "does not support scope: workspace" in capsys.readouterr().out
    assert config_module.cmd_config(argparse.Namespace(config_action="unset", key="llm.api_key", scope="workspace")) == 2
    assert "does not support scope: workspace" in capsys.readouterr().out
    runtime_config = settings.profile_layout.runtime_config_path.read_text(encoding="utf-8")
    perception_config = settings.profile_layout.perception_config_path.read_text(encoding="utf-8")
    assert "working_max_tokens: 12000" in runtime_config
    assert "track_enabled: true" in perception_config

    assert config_module.cmd_config(argparse.Namespace(config_action="secret", secret_action="list")) == 0
    assert "secret://profile/llm/primary/api_key" in capsys.readouterr().out

    assert config_module.cmd_config(argparse.Namespace(config_action="secret", secret_action="delete", ref="llm.primary.api_key", scope="profile")) == 0
    assert "Deleted" in capsys.readouterr().out

    assert config_module.cmd_config(argparse.Namespace(config_action="secret", secret_action="get", ref="secret://bad/scope", reveal=False, scope="profile")) == 2
    assert "Config error" in capsys.readouterr().out


def test_load_config_degrades_when_workspace_manifest_write_fails(monkeypatch, tmp_path) -> None:
    from leapflow import config as config_module
    from leapflow.layout import CacheLayout

    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "leap-home"))
    monkeypatch.setenv("LEAPFLOW_WORKSPACE_ROOT", str(tmp_path / "workspace"))
    monkeypatch.delenv("LEAPFLOW_LLM_API_KEY", raising=False)

    def fail_workspace_manifest(self, workspace_id, workspace_root):
        raise OSError("unwritable profile cache")

    monkeypatch.setattr(CacheLayout, "write_workspace_manifest", fail_workspace_manifest)

    settings = config_module.load_config()

    assert settings.layout.root == (tmp_path / "leap-home").expanduser()
    assert settings.workspace_root == (tmp_path / "workspace").resolve()


def test_visual_track_defaults_off_without_env(monkeypatch, tmp_path) -> None:
    from leapflow.config import (
        DEFAULT_LLM_BASE_URL,
        DEFAULT_LLM_CONTEXT_LENGTH,
        DEFAULT_LLM_MODEL,
        _build_settings_from_env,
    )
    from leapflow.security.path_sensitivity import configured_path_sensitivity_roots

    monkeypatch.delenv("LEAPFLOW_VISUAL_TRACK_ENABLED", raising=False)
    monkeypatch.delenv("LEAPFLOW_LLM_API_KEY", raising=False)
    monkeypatch.delenv("LEAPFLOW_VLM_API_KEY", raising=False)
    monkeypatch.delenv("LEAPFLOW_LLM_MODEL", raising=False)
    monkeypatch.delenv("LEAPFLOW_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LEAPFLOW_LLM_CONTEXT_LENGTH", raising=False)
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path))

    settings = _build_settings_from_env()

    assert settings.visual_track_enabled is False
    assert settings.has_vlm_credentials is False
    assert settings.llm_context_length == DEFAULT_LLM_CONTEXT_LENGTH
    assert settings.llm_model == DEFAULT_LLM_MODEL == "deepseek-flash"
    assert settings.llm_base_url == DEFAULT_LLM_BASE_URL == "https://api.deepseek.com"
    assert configured_path_sensitivity_roots() == (settings.layout.root.resolve(),)


def test_interactive_auth_hint_is_short_and_actionable() -> None:
    from types import SimpleNamespace
    from leapflow.cli.commands.interactive import _print_auth_setup_hint

    class Console:
        def __init__(self) -> None:
            self.warnings: list[str] = []
            self.systems: list[str] = []

        def warning(self, message: str) -> None:
            self.warnings.append(message)

        def system(self, message: str) -> None:
            self.systems.append(message)

    console = Console()
    rendered = _print_auth_setup_hint(
        console,
        SimpleNamespace(
            has_llm_credentials=False,
            config_warnings=("Missing secret ref: secret://profile/llm/primary/api_key",),
        ),
    )

    assert rendered is True
    assert console.warnings == ["LLM API key is not configured."]
    assert console.systems == [
        "Set it with `leap config secret set secret://profile/llm/primary/api_key` or run `leap config llm key`."
    ]

    console = Console()
    rendered = _print_auth_setup_hint(
        console,
        SimpleNamespace(has_llm_credentials=False, config_warnings=()),
    )

    assert rendered is True
    assert console.warnings == ["LLM API key is not configured."]
    assert console.systems == [
        "Run `leap config llm key` to store the API key, or `leap config llm set --api-key <key>` for scripts."
    ]


def test_profile_name_rejects_path_traversal(monkeypatch, tmp_path) -> None:
    from leapflow.config import _build_settings_from_env

    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LEAPFLOW_PROFILE", "../../escape")

    with pytest.raises(ValueError, match="Invalid LEAPFLOW_PROFILE"):
        _build_settings_from_env()

    assert not (tmp_path.parent / "escape").exists()


def test_context_length_is_exposed_in_config_reference() -> None:
    from leapflow.config import DEFAULT_LLM_CONTEXT_LENGTH

    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")

    assert "llm.context_length" in readme
    assert str(DEFAULT_LLM_CONTEXT_LENGTH) in readme
    assert "Runtime context budget" in readme


def test_build_visual_components_degrades_without_credentials(
    caplog,
    tmp_path,
) -> None:
    from leapflow.cli.context import _build_visual_components

    settings = replace(
        make_settings(str(tmp_path)),
        llm_api_key="",
        vlm_api_key="",
        visual_track_enabled=True,
    )

    with caplog.at_level(logging.WARNING, logger="leapflow.cli.context"):
        perception_session = _build_visual_components(settings, rpc=object())

    assert perception_session is None
    assert any("Visual perception disabled" in record.message for record in caplog.records)


def test_build_visual_components_accepts_vlm_only_credentials(
    monkeypatch,
    tmp_path,
) -> None:
    import leapflow.cli.context as context_module

    captured = {}

    class FakeOpenAIChat:
        def __init__(self, *, api_key: str, base_url: str, model: str) -> None:
            captured["api_key"] = api_key
            captured["base_url"] = base_url
            captured["model"] = model

    monkeypatch.setattr(context_module, "OpenAIChat", FakeOpenAIChat)
    settings = replace(
        make_settings(str(tmp_path)),
        llm_api_key="",
        vlm_api_key="vlm-test-key",
        vlm_base_url="https://vlm.example.invalid/v1",
        vlm_model="vlm-test-model",
        visual_track_enabled=True,
    )

    perception_session = context_module._build_visual_components(settings, rpc=object())

    assert perception_session is not None
    assert captured == {
        "api_key": "vlm-test-key",
        "base_url": "https://vlm.example.invalid/v1",
        "model": "vlm-test-model",
    }


@pytest.mark.asyncio
async def test_context_initialize_degrades_visual_track_without_credentials(
    caplog,
    tmp_path,
) -> None:
    from leapflow.cli.context import Context

    settings = replace(
        make_settings(str(tmp_path)),
        llm_api_key="",
        vlm_api_key="",
        visual_track_enabled=True,
    )

    ctx = Context(settings, mock_host=True)
    with caplog.at_level(logging.WARNING, logger="leapflow.cli.context"):
        await ctx.initialize()
    try:
        assert ctx.perception_session is None
        assert ctx.engine is not None
        assert any("Visual perception disabled" in record.message for record in caplog.records)
    finally:
        await ctx.cleanup()


@pytest.mark.asyncio
async def test_context_hot_reloads_llm_credentials_from_profile_llm_yaml(
    monkeypatch,
    tmp_path,
) -> None:
    from leapflow.cli.context import Context

    data_dir = tmp_path / "leap-home"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(data_dir))
    monkeypatch.delenv("LEAPFLOW_LLM_API_KEY", raising=False)
    monkeypatch.delenv("LEAPFLOW_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LEAPFLOW_LLM_MODEL", raising=False)
    monkeypatch.delenv("LEAPFLOW_LLM_CONTEXT_LENGTH", raising=False)

    settings = replace(
        make_settings(str(data_dir)),
        llm_api_key="",
        llm_base_url="https://old.example.invalid/v1",
        llm_model="old-model",
        llm_context_length=128_000,
        vlm_api_key="",
        visual_track_enabled=False,
    )

    ctx = Context(settings, mock_host=True)
    await ctx.initialize()
    try:
        assert ctx.settings.has_llm_credentials is False
        assert ctx.engine is not None
        assert ctx.engine._settings.has_llm_credentials is False

        settings.profile_layout.llm_config_path.write_text(
            "llm:\n"
            "  api_key: sk-hot-reload\n"
            "  base_url: https://new.example.invalid/v1\n"
            "  model: new-model\n"
            "  context_length: 512000\n",
            encoding="utf-8",
        )

        assert ctx.reload_runtime_config_if_changed() is True
        assert ctx.settings.llm_api_key == "sk-hot-reload"
        assert ctx.settings.llm_base_url == "https://new.example.invalid/v1"
        assert ctx.settings.llm_model == "new-model"
        assert ctx.settings.llm_context_length == 512_000
        assert ctx.engine._settings.llm_api_key == "sk-hot-reload"
        assert ctx.engine._settings.llm_context_length == 512_000
        assert ctx.engine.model_capabilities.resolve("new-model").context_length == 512_000
        assert ctx.engine._settings.has_llm_credentials is True
        assert ctx.intent_classifier.__class__.__name__ == "LLMIntentClassifier"
    finally:
        await ctx.cleanup()


@pytest.mark.asyncio
async def test_context_hot_reloads_llm_credentials_from_workspace_config_yaml(
    monkeypatch,
    tmp_path,
) -> None:
    from leapflow.cli.context import Context

    data_dir = tmp_path / "leap-home"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(data_dir))
    monkeypatch.delenv("LEAPFLOW_LLM_API_KEY", raising=False)
    monkeypatch.delenv("LEAPFLOW_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LEAPFLOW_LLM_MODEL", raising=False)
    monkeypatch.delenv("LEAPFLOW_LLM_CONTEXT_LENGTH", raising=False)

    settings = replace(
        make_settings(str(data_dir)),
        llm_api_key="",
        llm_base_url="https://old.example.invalid/v1",
        llm_model="old-model",
        llm_context_length=128_000,
        vlm_api_key="",
        visual_track_enabled=False,
    )
    workspace_config = tmp_path / ".leapflow" / "config.yaml"
    workspace_config.parent.mkdir(parents=True, exist_ok=True)
    workspace_config.write_text("version: 1\n", encoding="utf-8")

    ctx = Context(settings, mock_host=True)
    await ctx.initialize()
    try:
        assert ctx.settings.has_llm_credentials is False
        workspace_config.write_text(
            "llm:\n"
            "  api_key: sk-yaml-hot-reload\n"
            "  base_url: https://yaml.example.invalid/v1\n"
            "  model: yaml-model\n"
            "  context_length: 640000\n",
            encoding="utf-8",
        )

        assert ctx.reload_runtime_config_if_changed() is True
        assert ctx.settings.llm_api_key == "sk-yaml-hot-reload"
        assert ctx.settings.llm_base_url == "https://yaml.example.invalid/v1"
        assert ctx.settings.llm_model == "yaml-model"
        assert ctx.settings.llm_context_length == 640_000
        assert ctx.engine._settings.llm_api_key == "sk-yaml-hot-reload"
        assert ctx.engine.model_capabilities.resolve("yaml-model").context_length == 640_000
    finally:
        await ctx.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("daemon_mode", [False, True])
async def test_primary_reload_freezes_imports_and_updates_capability_locality_budgets(monkeypatch, tmp_path, daemon_mode):
    import leapflow.plugins as plugins
    from leapflow.cli.context import Context
    from leapflow.learning.media_source import MediaImportLimits
    from leapflow.llm.services.protocol import ServiceError

    monkeypatch.setattr(plugins, "_registry", None)
    monkeypatch.setattr(plugins, "_scoped_registry", None)
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LEAPFLOW_WORKSPACE_ROOT", str(tmp_path))
    settings = replace(make_settings(str(tmp_path / "data")), workspace_root=tmp_path,
        llm_api_key="primary-one,primary-two", llm_base_url="http://127.0.0.1:8080/v1",
        llm_model="primary-original", llm_supports_vision="true", llm_processing_location="local")
    ctx = Context(settings, mock_host=True)
    await ctx.initialize_critical(daemon_mode=daemon_mode)
    tasks = ("demonstration_understanding", "demonstration_composition", "demonstration_alignment")
    operation = await ctx.model_services.acquire_primary_operation(tasks, limits=MediaImportLimits(), charge_request=lambda _: None)
    old_chat, pool = ctx.llm, ctx._llm_credential_pools["primary"]
    old_client = old_chat._get_or_create(0)  # Real lazy construction; no provider request.
    current_client = None
    config = settings.profile_layout.llm_config_path
    try:
        config.write_text("llm:\n  api_key: primary-one,primary-two\n  base_url: http://127.0.0.1:8081/v1\n"
            "  model: primary-replacement\n  context_length: 65536\n  supports_vision: true\n  processing_location: remote\n"
            "learning:\n  media_import:\n    max_output_tokens: 2048\n", encoding="utf-8")
        assert ctx.reload_runtime_config_if_changed()
        assert ctx.llm is not old_chat and ctx._llm_credential_pools["primary"] is pool
        current_client = ctx.llm._get_or_create(0)
        assert not old_client._async.is_closed() and not old_client._sync.is_closed()
        assert ctx.engine._settings is ctx.settings and ctx.engine._settings.llm_processing_location == "remote"
        assert plugins.get_registry().last_bound_deps["settings"] is ctx.settings
        pinned = operation.handle(tasks[0])
        assert pinned.spec.model == "primary-original" and pinned.spec.processing_location == "local"
        assert pinned.spec.limits.max_output_tokens == 16384
        future = await ctx.model_services.acquire_primary_operation(tasks,
            limits=MediaImportLimits.from_settings(ctx.settings), charge_request=lambda _: None)
        try:
            current = future.handle(tasks[0])
            assert current.spec.model == "primary-replacement" and current.spec.base_url.endswith(":8081/v1")
            assert current.spec.processing_location == "remote" and current.spec.limits.max_output_tokens == 2048
        finally:
            await future.aclose()
        unchanged_chat = ctx.llm
        config.write_text(config.read_text().replace("supports_vision: true", "supports_vision: false")
            .replace("processing_location: remote", "processing_location: unknown")
            .replace("max_output_tokens: 2048", "max_output_tokens: 1024"), encoding="utf-8")
        assert ctx.reload_runtime_config_if_changed() and ctx.llm is unchanged_chat
        assert ctx.engine.model_capabilities.resolve(ctx.settings.llm_model).supports_vision is False
        assert ctx.model_services._primary.binding.processing_location == "unknown"
        assert MediaImportLimits.from_settings(ctx.settings).max_output_tokens == 1024
        with pytest.raises(ServiceError):
            pinned.check_result_eligibility()
    finally:
        await operation.aclose()
        assert not old_client._async.is_closed()  # Import disposal cannot close chat.
        await ctx.cleanup()
    assert old_client._async.is_closed() and old_client._sync.is_closed()
    assert current_client._async.is_closed() and current_client._sync.is_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("daemon_mode", [False, True])
async def test_primary_reload_replaces_changed_pool_without_revoking_pinned_work(monkeypatch, tmp_path, daemon_mode):
    import leapflow.plugins as plugins
    from leapflow.cli.context import Context
    from leapflow.learning.media_source import MediaImportLimits

    monkeypatch.setattr(plugins, "_registry", None)
    monkeypatch.setattr(plugins, "_scoped_registry", None)
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LEAPFLOW_WORKSPACE_ROOT", str(tmp_path))
    settings = replace(make_settings(str(tmp_path / "data")), workspace_root=tmp_path,
        llm_api_key="primary-one,primary-two", llm_supports_vision="true", llm_processing_location="local")
    ctx = Context(settings, mock_host=True)
    await ctx.initialize_critical(daemon_mode=daemon_mode)
    tasks = ("demonstration_understanding", "demonstration_composition", "demonstration_alignment")
    operation = await ctx.model_services.acquire_primary_operation(tasks, limits=MediaImportLimits(), charge_request=lambda _: None)
    old_pool = ctx._llm_credential_pools["primary"]
    try:
        settings.profile_layout.llm_config_path.write_text(f"llm:\n  api_key: primary-one,primary-two\n"
            f"  base_url: {settings.llm_base_url}\n  model: {settings.llm_model}\n"
            "  supports_vision: true\n  processing_location: local\n  credential_cooldown_s: 17\n", encoding="utf-8")
        assert ctx.reload_runtime_config_if_changed()
        new_pool = ctx._llm_credential_pools["primary"]
        assert new_pool is not old_pool and new_pool._cooldown_s == 17
        assert ctx.model_services._primary.binding == operation.config.binding
        assert ctx.model_services._primary.pool is new_pool
        assert operation.config.pool is old_pool
        operation.handle(tasks[0]).check_result_eligibility()
        future = await ctx.model_services.acquire_primary_operation(tasks, limits=MediaImportLimits(), charge_request=lambda _: None)
        try:
            assert future.config.pool is new_pool
        finally:
            await future.aclose()
    finally:
        await operation.aclose()
        await ctx.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("daemon_mode", [False, True])
async def test_primary_removal_reload_preserves_specialist_composition(monkeypatch, tmp_path, daemon_mode):
    import leapflow.plugins as plugins
    import yaml
    from leapflow.cli.context import Context
    from leapflow.learning.media_source import MediaImportLimits
    from leapflow.llm.services.protocol import ServiceError

    monkeypatch.setattr(plugins, "_registry", None)
    monkeypatch.setattr(plugins, "_scoped_registry", None)
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LEAPFLOW_WORKSPACE_ROOT", str(tmp_path))
    settings = replace(make_settings(str(tmp_path / "data")), workspace_root=tmp_path,
        llm_supports_vision="true", llm_processing_location="local")
    ctx = Context(settings, mock_host=True)
    await ctx.initialize_critical(daemon_mode=daemon_mode)
    tasks = ("demonstration_understanding", "demonstration_composition", "demonstration_alignment")
    operation = await ctx.model_services.acquire_primary_operation(tasks, limits=MediaImportLimits(), charge_request=lambda _: None)
    document = {"llm": {"api_key": "", "base_url": "", "model": "", "services": {"specialist": {
        "schema_version": 1, "provider": "openai", "base_url": "http://127.0.0.1:8080/v1",
        "model": "isolated-specialist", "task": "decision", "auth": {"mode": "none"}}}}}
    config = settings.profile_layout.llm_config_path
    try:
        config.write_text(yaml.safe_dump(document), encoding="utf-8")
        assert ctx.reload_runtime_config_if_changed()
        assert ctx.model_services._primary is None
        assert ctx.engine._settings is ctx.settings and not ctx.settings.has_llm_credentials
        assert ctx.intent_classifier.__class__.__name__ == "FallbackClassifier"
        assert plugins.get_registry().last_bound_deps["primary_models"] is ctx.model_services
        with pytest.raises(ServiceError):
            operation.handle(tasks[0])
        with pytest.raises(ServiceError, match="configure the primary LLM"):
            await ctx.model_services.acquire_primary_operation(tasks, limits=MediaImportLimits(), charge_request=lambda _: None)
        assert ctx.model_services.describe("specialist")["services"][0]["available"]
        specialist = await ctx.model_services.acquire("specialist")
        try:
            assert specialist.spec.model == "isolated-specialist"
        finally:
            await specialist.aclose()
        chat = ctx.llm
        document["learning"] = {"media_import": {"max_output_tokens": 2048}}
        config.write_text(yaml.safe_dump(document), encoding="utf-8")
        assert ctx.reload_runtime_config_if_changed() and ctx.llm is chat
        assert ctx.model_services._primary is None
        assert MediaImportLimits.from_settings(ctx.settings).max_output_tokens == 2048
    finally:
        await operation.aclose()
        await ctx.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("daemon_mode", [False, True])
@pytest.mark.parametrize("failure", ["primary_validation", "auxiliary_construction", "budget_validation"])
async def test_failed_primary_reload_preserves_binding_and_releases_detached_clients(monkeypatch, tmp_path, daemon_mode, failure):
    import asyncio
    import leapflow.plugins as plugins
    import leapflow.llm.openai_provider as provider
    from leapflow.cli.context import Context

    monkeypatch.setattr(plugins, "_registry", None)
    monkeypatch.setattr(plugins, "_scoped_registry", None)
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LEAPFLOW_WORKSPACE_ROOT", str(tmp_path))
    settings = replace(make_settings(str(tmp_path / "data")), workspace_root=tmp_path,
        llm_api_key="primary-one", llm_base_url="http://127.0.0.1:8080/v1", llm_model="original",
        llm_supports_vision="true", llm_processing_location="local")
    ctx = Context(settings, mock_host=True)
    await ctx.initialize_critical(daemon_mode=daemon_mode)
    old = (ctx.settings, ctx.llm, ctx.model_services._primary)
    clients = []
    original = provider.AsyncOpenAI

    def construct(**options):
        if failure == "auxiliary_construction" and len(clients) == 1:
            raise RuntimeError("Injected auxiliary SDK constructor failure")
        client = original(**options)
        clients.append(client)
        return client

    monkeypatch.setattr(provider, "AsyncOpenAI", construct)
    endpoint = "http://user:password@127.0.0.1:8081/v1" if failure == "primary_validation" else "http://127.0.0.1:8081/v1"
    settings.profile_layout.llm_config_path.write_text(f"llm:\n  api_key: primary-one\n  base_url: {endpoint}\n"
        "  model: replacement\n  aux_model: auxiliary\n  supports_vision: false\n  processing_location: remote\n"
        + ("learning:\n  media_import:\n    max_output_tokens: -1\n" if failure == "budget_validation" else ""), encoding="utf-8")
    try:
        assert not ctx.reload_runtime_config_if_changed()
        assert (ctx.settings, ctx.llm, ctx.model_services._primary) == old
        assert plugins.get_registry().last_bound_deps["settings"] is old[0]
        assert ctx.engine._settings is old[0]
        for _ in range(20):
            if all(client.is_closed() for client in clients):
                break
            await asyncio.sleep(.01)
        assert len(clients) == (1 if failure == "auxiliary_construction" else 0)
        assert all(client.is_closed() for client in clients)
        assert not old[1]._async.is_closed() and not old[1]._sync.is_closed()
    finally:
        await ctx.cleanup()
    assert old[1]._async.is_closed() and old[1]._sync.is_closed()


@pytest.mark.asyncio
async def test_known_model_table_does_not_override_explicit_context_length(
    tmp_path,
) -> None:
    from leapflow.cli.context import Context

    settings = replace(
        make_settings(str(tmp_path)),
        llm_model="qwen3.7-plus",
        llm_context_length=300_000,
        visual_track_enabled=False,
    )

    ctx = Context(settings, mock_host=True)
    await ctx.initialize()
    try:
        assert ctx.engine is not None
        caps = ctx.engine.model_capabilities.resolve("qwen3.7-plus")
        assert caps.context_length == 300_000
        assert caps.supports_thinking is True
    finally:
        await ctx.cleanup()


@pytest.mark.asyncio
async def test_daemon_fallback_initializes_local_interactive_with_real_config(
    monkeypatch,
    tmp_path,
) -> None:
    from leapflow.cli import cli
    from leapflow.cli.helpers import require_initialized
    import leapflow.cli.commands.interactive as interactive_module
    import leapflow.daemon.client as daemon_client

    data_dir = tmp_path / "leap-home"
    events: list[str] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(data_dir))
    monkeypatch.delenv("LEAPFLOW_LLM_API_KEY", raising=False)
    monkeypatch.delenv("LEAPFLOW_VLM_API_KEY", raising=False)
    monkeypatch.delenv("LEAPFLOW_VISUAL_TRACK_ENABLED", raising=False)
    monkeypatch.delenv("LEAPFLOW_LLM_CONTEXT_LENGTH", raising=False)

    async def fake_recover_daemon_client(*args, **kwargs):
        raise daemon_client.DaemonUnavailableError("daemon unavailable")

    async def fake_interactive(ctx, *, resume_id=None) -> int:
        require_initialized(ctx)
        assert resume_id is None
        assert ctx.settings.llm_api_key == ""
        assert ctx.settings.visual_track_enabled is False
        assert ctx.perception_session is None
        events.append("interactive")
        return 0

    monkeypatch.setattr(daemon_client, "recover_daemon_client", fake_recover_daemon_client)
    monkeypatch.setattr(interactive_module, "cmd_interactive", fake_interactive)

    result = await cli._async_daemon_main(
        argparse.Namespace(command="interactive", mock_host=True, resume=None)
    )

    assert result == 0
    assert events == ["interactive"]
    assert (data_dir / "config" / "user.yaml").exists()
    assert (data_dir / "profiles" / "default" / "profile.yaml").exists()
    assert (data_dir / "profiles" / "default" / "config" / "llm.yaml").exists()


@pytest.mark.asyncio
async def test_daemon_runtime_bridge_recovers_and_resumes_session() -> None:
    from leapflow.cli.commands.interactive import _DaemonRuntimeBridge
    from leapflow.daemon.client import DaemonUnavailableError

    class Console:
        def __init__(self) -> None:
            self.warnings: list[str] = []
            self.systems: list[str] = []
            self.successes: list[str] = []

        def warning(self, message: str) -> None:
            self.warnings.append(message)

        def system(self, message: str) -> None:
            self.systems.append(message)

        def success(self, message: str) -> None:
            self.successes.append(message)

    class BrokenClient:
        async def status(self, session_id: str = ""):
            raise DaemonUnavailableError("socket disappeared")

    class RecoveredClient:
        def __init__(self) -> None:
            self.resumed: list[str] = []
            self.status_sessions: list[str] = []

        async def status(self, session_id: str = ""):
            # The client scopes status to its own session; the daemon cannot
            # otherwise know which of several live sessions to describe.
            self.status_sessions.append(session_id)
            return {"pid": 99, "session_id": "sess-1"}

        async def session_resume(self, session_id: str):
            self.resumed.append(session_id)
            return {"found": True, "session_id": session_id}

    class Settings:
        pass

    active_session_id = "sess-1"
    metadata: list[dict] = []
    recovered = RecoveredClient()

    async def factory(settings, *, mock_host: bool = False, status_callback=None):
        if status_callback is not None:
            status_callback("Connected to recovered leapd.")
        return recovered

    bridge = _DaemonRuntimeBridge(
        BrokenClient(),
        Settings(),
        Console(),
        session_id_getter=lambda: active_session_id,
        session_id_setter=lambda value: None,
        metadata_applier=metadata.append,
        client_factory=factory,
    )

    result = await bridge.call(lambda current_client: current_client.status(), description="status")

    assert result == {"pid": 99, "session_id": "sess-1"}
    assert recovered.resumed == ["sess-1"]
    assert metadata == [{"pid": 99, "session_id": "sess-1"}]


def test_leap_default_command_uses_daemon_client(monkeypatch) -> None:
    from leapflow.cli import cli

    captured = {}

    async def fake_daemon_main(args):
        captured["command"] = args.command
        captured["no_daemon"] = args.no_daemon
        return 0

    monkeypatch.setattr(cli, "_async_daemon_main", fake_daemon_main)

    assert cli.main([]) == 0
    assert captured == {"command": "interactive", "no_daemon": False}


def test_leap_no_daemon_initializes_and_runs_interactive(monkeypatch, tmp_path) -> None:
    from leapflow.cli import cli
    from leapflow.cli.helpers import require_initialized
    import leapflow.cli.commands.interactive as interactive_module

    data_dir = tmp_path / "leap-home"
    events: list[str] = []

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(data_dir))
    monkeypatch.delenv("LEAPFLOW_LLM_API_KEY", raising=False)
    monkeypatch.delenv("LEAPFLOW_VLM_API_KEY", raising=False)
    monkeypatch.delenv("LEAPFLOW_VISUAL_TRACK_ENABLED", raising=False)
    monkeypatch.delenv("LEAPFLOW_LLM_CONTEXT_LENGTH", raising=False)

    async def fake_interactive(ctx, *, resume_id=None) -> int:
        require_initialized(ctx)
        assert resume_id is None
        assert ctx.settings.llm_api_key == ""
        assert ctx.settings.visual_track_enabled is False
        assert ctx.settings.has_vlm_credentials is False
        assert ctx.perception_session is None
        assert ctx.engine is not None
        events.append("interactive")
        return 0

    monkeypatch.setattr(interactive_module, "cmd_interactive", fake_interactive)

    assert cli.main(["--no-daemon", "--mock-host"]) == 0
    assert events == ["interactive"]
    assert (data_dir / "config" / "user.yaml").exists()
    assert (data_dir / "profiles" / "default" / "profile.yaml").exists()
    assert (data_dir / "profiles" / "default" / "config" / "llm.yaml").exists()


def test_leap_daemon_restart_routes_to_daemon_command(monkeypatch) -> None:
    from leapflow.cli import cli
    import leapflow.cli.commands.daemon as daemon_module

    captured = {}

    def fake_cmd_daemon(args):
        captured["action"] = args.daemon_action
        return 0

    monkeypatch.setattr(daemon_module, "cmd_daemon", fake_cmd_daemon)

    assert cli.main(["daemon", "restart"]) == 0
    assert captured == {"action": "restart"}


def test_stdin_echo_guard_restores_and_flushes_tty(monkeypatch) -> None:
    from leapflow.cli import cli

    calls = []

    class FakeStdin:
        def isatty(self) -> bool:
            return True

        def fileno(self) -> int:
            return 7

    class FakeTermios:
        ECHO = 8
        TCSADRAIN = 1
        TCIFLUSH = 2
        error = OSError

        @staticmethod
        def tcgetattr(fd):
            calls.append(("get", fd))
            return [0, 0, 0, 15]

        @staticmethod
        def tcsetattr(fd, when, attrs):
            calls.append(("set", fd, when, attrs[3]))

        @staticmethod
        def tcflush(fd, queue):
            calls.append(("flush", fd, queue))

    monkeypatch.setattr(cli.sys, "stdin", FakeStdin())
    monkeypatch.setattr(cli, "termios", FakeTermios)

    with cli._StdinEchoGuard():
        pass

    assert calls == [
        ("get", 7),
        ("set", 7, FakeTermios.TCSADRAIN, 7),
        ("set", 7, FakeTermios.TCSADRAIN, 15),
        ("flush", 7, FakeTermios.TCIFLUSH),
    ]


def test_context_uses_mock_bridge_when_cua_driver_disabled(tmp_path) -> None:
    from leapflow.cli.context import Context
    from leapflow.platform.mock import MockBridge

    settings = replace(make_settings(str(tmp_path)), mock_host=False, use_cua_driver=False)
    ctx = Context(settings, mock_host=False)

    assert isinstance(ctx.rpc, MockBridge)


@pytest.mark.asyncio
async def test_context_initialize_replaces_failed_cua_driver_with_mock(monkeypatch, tmp_path) -> None:
    import leapflow.cli.context as context_module
    from leapflow.platform.mock import MockBridge

    class FailingCuaDriverClient:
        def start(self) -> None:
            raise RuntimeError("cua-driver unavailable")

        def stop(self) -> None:
            raise AssertionError("failed driver should be replaced")

    settings = replace(make_settings(str(tmp_path)), mock_host=False, use_cua_driver=True)
    monkeypatch.setattr(context_module, "CuaDriverClient", FailingCuaDriverClient)

    ctx = context_module.Context(settings, mock_host=False)
    await ctx.initialize()
    try:
        assert isinstance(ctx.rpc, MockBridge)
        assert ctx.engine is not None
    finally:
        await ctx.cleanup()


@pytest.mark.asyncio
async def test_context_cleanup_continues_when_cua_driver_stop_fails(tmp_path) -> None:
    from leapflow.cli.context import Context
    from leapflow.platform.cua_client import CuaDriverClient

    class FailingCuaDriverClient(CuaDriverClient):
        def __init__(self) -> None:
            pass

        def stop(self) -> None:
            raise RuntimeError("stop failed")

    class CloseTracker:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    ctx = Context(make_settings(str(tmp_path)), mock_host=True)
    await ctx.initialize()
    tracker = CloseTracker()
    ctx.rpc = FailingCuaDriverClient()
    ctx.skill_lib = tracker

    await ctx.cleanup()

    assert tracker.closed is True


@pytest.mark.asyncio
async def test_host_doctor_stops_client_when_probe_fails(monkeypatch) -> None:
    from leapflow.cli.commands import host as host_module
    import leapflow.platform.cua_client as cua_module

    calls: list[str] = []

    class FakeSession:
        available_tools = {"get_screen_size": set()}
        capability_version = "test-cap"

        def call_tool_sync(self, name, args, timeout=5.0):
            calls.append(f"probe:{name}")
            raise RuntimeError("probe failed")

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            self._session = FakeSession()

        def start(self) -> None:
            calls.append("start")

        def stop(self) -> None:
            calls.append("stop")

    monkeypatch.setattr(host_module, "_cua_driver_installed", lambda: True)
    monkeypatch.setattr(host_module, "_cua_driver_version", lambda: "test-version")
    monkeypatch.setattr(host_module.shutil, "which", lambda command: "/tmp/cua-driver")
    monkeypatch.setattr(cua_module, "CuaDriverClient", FakeClient)

    result = await host_module._cmd_doctor()

    assert result == 1
    assert calls == ["start", "probe:get_screen_size", "stop"]


@pytest.mark.asyncio
async def test_host_status_reports_daemon_host_backend(monkeypatch, tmp_path, capsys) -> None:
    from conftest import make_settings
    from leapflow.cli.commands import host as host_module
    from leapflow.daemon._transport import get_transport

    class Info:
        pid = 123
        is_healthy = True
        is_running = True
        sock_path = get_transport().readiness_path(tmp_path)

    settings = replace(make_settings(str(tmp_path)), use_cua_driver=True)

    async def fake_fetch(settings_obj):
        return Info(), {
            "host_backend": {
                "backend": "cua-driver",
                "started": True,
                "pid": None,
                "pid_source": "unavailable",
                "command": "/tmp/cua-driver",
                "args": ["mcp"],
                "tools_count": 3,
                "restart_count": 1,
            }
        }, ""

    monkeypatch.setattr(host_module, "load_config", lambda: settings)
    monkeypatch.setattr(host_module, "_fetch_leapd_status", fake_fetch)
    monkeypatch.setattr(host_module, "_read_pid_file", lambda: None)
    monkeypatch.setattr(host_module, "_cua_driver_installed", lambda: True)
    monkeypatch.setattr(host_module, "_cua_driver_version", lambda: "test-version")
    monkeypatch.setattr(host_module.shutil, "which", lambda command: "/tmp/cua-driver")

    assert await host_module._cmd_status() == 0

    output = capsys.readouterr().out
    assert "leapd healthy" in output
    assert "Backend: cua-driver started=True process=MCP-managed" in output
    assert "pid=None" not in output
    assert "Tools: 3 restarts=1" in output


@pytest.mark.asyncio
async def test_daemon_tui_exit_prompt_stops_by_default(monkeypatch, tmp_path) -> None:
    from leapflow.cli.commands import interactive as interactive_module
    import leapflow.daemon.lifecycle as lifecycle_module

    class Client:
        async def status(self):
            return {"pid": 1234}

        async def shutdown(self):
            calls.append("shutdown")

    class Console:
        def __init__(self) -> None:
            self.systems: list[str] = []
            self.warnings: list[str] = []

        def system(self, message: str) -> None:
            self.systems.append(message)

        def warning(self, message: str) -> None:
            self.warnings.append(message)

    class Settings:
        profile_dir = tmp_path
        runtime_dir = tmp_path / "runtime"

    async def yes(prompt: str) -> bool:
        return True

    def record_stop(runtime_dir, **kwargs):
        calls.append((runtime_dir, kwargs))
        return lifecycle_module.StopDaemonResult(pid=1234, stopped=True)

    calls = []
    monkeypatch.setattr(interactive_module, "_ask_yes_no_default_yes", yes)
    monkeypatch.setattr(lifecycle_module, "stop_daemon", record_stop)
    console = Console()

    await interactive_module._prompt_stop_daemon_on_exit(Client(), Settings(), console)

    assert "shutdown" in calls
    assert any(isinstance(call, tuple) and call[0] == tmp_path / "runtime" for call in calls)
    assert "leapd stopped" in console.systems[-1]


@pytest.mark.asyncio
async def test_daemon_tui_exit_prompt_can_keep_daemon(monkeypatch, tmp_path) -> None:
    from leapflow.cli.commands import interactive as interactive_module
    import leapflow.daemon.lifecycle as lifecycle_module

    class Client:
        async def status(self):
            return {"pid": 1234}

    class Console:
        def __init__(self) -> None:
            self.systems: list[str] = []
            self.warnings: list[str] = []

        def system(self, message: str) -> None:
            self.systems.append(message)

        def warning(self, message: str) -> None:
            self.warnings.append(message)

    class Settings:
        profile_dir = tmp_path
        runtime_dir = tmp_path / "runtime"

    def fail_stop(*args, **kwargs):
        raise AssertionError("daemon should be kept running")

    async def no(prompt: str) -> bool:
        return False

    monkeypatch.setattr(interactive_module, "_ask_yes_no_default_yes", no)
    monkeypatch.setattr(lifecycle_module, "stop_daemon", fail_stop)
    console = Console()

    await interactive_module._prompt_stop_daemon_on_exit(Client(), Settings(), console)

    assert any("kept running" in message for message in console.systems)


@pytest.mark.asyncio
async def test_daemon_tui_exit_prompt_keeps_daemon_by_default_for_other_clients(
    monkeypatch,
    tmp_path,
) -> None:
    from leapflow.cli.commands import interactive as interactive_module
    import leapflow.daemon.lifecycle as lifecycle_module

    class Client:
        async def status(self):
            return {"pid": 1234, "connected_clients": 2}

    class Console:
        def __init__(self) -> None:
            self.systems: list[str] = []
            self.warnings: list[str] = []

        def system(self, message: str) -> None:
            self.systems.append(message)

        def warning(self, message: str) -> None:
            self.warnings.append(message)

    class Settings:
        profile_dir = tmp_path
        runtime_dir = tmp_path / "runtime"

    prompts: list[str] = []

    async def default_no(prompt: str) -> bool:
        prompts.append(prompt)
        return False

    def fail_stop(*args, **kwargs):
        raise AssertionError("daemon should be kept running while other clients exist")

    monkeypatch.setattr(interactive_module, "_ask_yes_no_default_no", default_no)
    monkeypatch.setattr(lifecycle_module, "stop_daemon", fail_stop)
    console = Console()

    await interactive_module._prompt_stop_daemon_on_exit(Client(), Settings(), console)

    assert prompts == ["Stop leapd anyway (pid=1234)? [y/N]: "]
    assert any("other Leap client" in message for message in console.systems)
    assert any("kept running" in message for message in console.systems)


@pytest.mark.asyncio
async def test_daemon_tui_exit_stops_all_board_watches(
    monkeypatch,
    tmp_path,
) -> None:
    from leapflow.cli.commands import interactive as interactive_module
    import leapflow.daemon.lifecycle as lifecycle_module

    class Client:
        async def status(self):
            return {"pid": 1234, "connected_clients": 0}

        async def watch_list(self):
            return [
                {"watch_id": "session-watch", "name": "Session", "domain": "session", "state": "armed", "client_coupled": True},
                {"watch_id": "market-watch", "name": "Market", "domain": "finance", "state": "executing", "client_coupled": False},
            ]

        async def watch_stop(self, watch_id: str):
            calls.append(("watch_stop", watch_id))
            return {"watch_id": watch_id, "state": "done"}

        async def shutdown(self):
            calls.append(("shutdown",))

    class Console:
        def __init__(self) -> None:
            self.systems: list[str] = []
            self.warnings: list[str] = []

        def system(self, message: str) -> None:
            self.systems.append(message)

        def warning(self, message: str) -> None:
            self.warnings.append(message)

    class Settings:
        profile_dir = tmp_path
        runtime_dir = tmp_path / "runtime"

    async def yes(prompt: str) -> bool:
        prompts.append(prompt)
        return True

    def record_stop(runtime_dir, **kwargs):
        calls.append(("stop_daemon", runtime_dir, kwargs))
        return lifecycle_module.StopDaemonResult(pid=1234, stopped=True, forced=True)

    calls = []
    prompts: list[str] = []
    monkeypatch.setattr(interactive_module, "_ask_yes_no_default_yes", yes)
    monkeypatch.setattr(lifecycle_module, "stop_daemon", record_stop)
    console = Console()

    await interactive_module._prompt_stop_daemon_on_exit(Client(), Settings(), console)

    # Every active board watch is stopped on exit, regardless of coupling.
    assert ("watch_stop", "session-watch") in calls
    assert ("watch_stop", "market-watch") in calls
    assert any("Stopped 2 board watch(es) on exit." in message for message in console.systems)
    stop_call = next(call for call in calls if call[0] == "stop_daemon")
    assert stop_call[2]["force"] is True
    assert prompts == ["Stop leapd now (pid=1234)? [Y/n]: "]
    assert console.systems[-1] == "leapd stopped (forced with SIGKILL)."



def test_leap_prompt_uses_daemon_chat_route(monkeypatch) -> None:
    from leapflow.cli import cli

    captured = {}

    async def fake_daemon_main(args):
        captured["command"] = args.command
        captured["prompt"] = args.prompt
        return 0

    monkeypatch.setattr(cli, "_async_daemon_main", fake_daemon_main)

    assert cli.main(["hello", "world"]) == 0
    assert captured == {"command": "chat", "prompt": "hello world"}


def test_leap_typo_command_suggests_instead_of_chatting(monkeypatch, capsys) -> None:
    from leapflow.cli import cli

    called = {"chat": False}

    async def fake_daemon_main(args):  # pragma: no cover - must not run
        called["chat"] = True
        return 0

    monkeypatch.setattr(cli, "_async_daemon_main", fake_daemon_main)

    code = cli.main(["deamon", "status"])

    assert code == 2  # usage error, not a chat turn
    assert called["chat"] is False  # never spawned a daemon or asked the LLM
    err = capsys.readouterr().err
    assert "Did you mean 'daemon'" in err
    assert "leap daemon status" in err


def test_leap_typo_suggestion_preserves_leading_global_flags(monkeypatch, capsys) -> None:
    from leapflow.cli import cli

    async def fake_daemon_main(args):  # pragma: no cover - must not run
        return 0

    monkeypatch.setattr(cli, "_async_daemon_main", fake_daemon_main)

    # Replacing only the typo token keeps leading global flags in the suggestion
    # (the old join dropped everything before the command).
    code = cli.main(["--debug", "deamon", "status"])

    assert code == 2
    assert "leap --debug daemon status" in capsys.readouterr().err


def test_leap_long_freetext_near_miss_still_chats(monkeypatch) -> None:
    from leapflow.cli import cli

    captured = {}

    async def fake_daemon_main(args):
        captured["command"] = args.command
        captured["prompt"] = args.prompt
        return 0

    monkeypatch.setattr(cli, "_async_daemon_main", fake_daemon_main)

    # First word is a near-miss of `daemon`, but a full sentence is genuine chat
    # and must not be hijacked by the did-you-mean guard.
    assert cli.main(["deamon", "is", "a", "background", "process"]) == 0
    assert captured == {"command": "chat", "prompt": "deamon is a background process"}


@pytest.mark.asyncio
async def test_teach_start_without_session_returns_structured_error() -> None:
    from types import SimpleNamespace

    from leapflow.cli.commands.slash_handlers import command_execute

    result = await command_execute(SimpleNamespace(session=None), "teach start", "")

    assert result == {"ok": False, "message": "No active session.", "session_mode": "idle"}


@pytest.mark.asyncio
async def test_hub_fallback_message_formats_command_without_literal_strip(monkeypatch) -> None:
    from types import SimpleNamespace

    import leapflow.cli.commands.slash_handlers as slash_handlers

    monkeypatch.setitem(__import__("sys").modules, "leapflow.cli.commands.hub", None)
    result = await slash_handlers._execute_hub(SimpleNamespace(), "hub", "search demo")

    assert result["ok"] is False
    assert "'.strip()'" not in result["message"]
    assert "Hub command '/hub search demo'" in result["message"]


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("mock_host", [False, True])
@pytest.mark.parametrize("flag_position", ["before", "after"])
@pytest.mark.parametrize("explicit", ["", " --trajectory media-" + "a" * 64])
def test_cli_repeatable_media_sources_preserve_options_and_runtime(monkeypatch, local, mock_host, flag_position, explicit):
    from leapflow.cli import cli
    from leapflow.cli.commands.teach import media_prompt_from_args
    from leapflow.learning.media_source import parse_media_command

    captured, runtime = [], []
    async def entry(args):
        captured.append(parse_media_command(media_prompt_from_args(args)))
        runtime.append((args.no_daemon, args.mock_host))
        return 0
    async def wrong_entry(args):
        pytest.fail("media import used the wrong runtime")
    monkeypatch.setenv("LEAPFLOW_DAEMON", "1")
    monkeypatch.setattr(cli, "_async_main", entry if local else wrong_entry)
    monkeypatch.setattr(cli, "_async_daemon_main", wrong_entry if local else entry)
    argv = ["teach", "--from-video", "my file.mp4", "--from-video", "https://example.com/video?a=b&c=d",
            "--goal", "Observe readiness", "--skill", "Readiness lesson", "--workcell", "node/cell"]
    argv.extend(explicit.split())
    flags = (["--no-daemon"] if local else []) + (["--mock-host"] if mock_host else [])
    argv = flags + argv if flag_position == "before" else argv + flags
    assert cli.main(argv) == 0
    assert runtime == [(local, mock_host)]
    assert captured[0].sources == ("my file.mp4", "https://example.com/video?a=b&c=d")
    assert captured[0].goal == "Observe readiness" and captured[0].skill_name == "Readiness lesson"
    assert captured[0].workcell == "node/cell"
    assert captured[0].trajectory_ids == (("media-" + "a" * 64,) if explicit else ())
    assert "accept_partial" not in captured[0].arguments()


@pytest.mark.parametrize("local", [False, True])
def test_cli_retained_only_sources_use_media_route(monkeypatch, local):
    from leapflow.cli import cli
    from leapflow.cli.commands.teach import media_prompt_from_args
    from leapflow.learning.media_source import parse_media_command

    captured = []
    async def entry(args):
        captured.append(parse_media_command(media_prompt_from_args(args)))
        return 0
    async def wrong_entry(args):
        pytest.fail("retained media entered live teaching or the wrong runtime")
    monkeypatch.setenv("LEAPFLOW_DAEMON", "1")
    monkeypatch.setattr(cli, "_async_main", entry if local else wrong_entry)
    monkeypatch.setattr(cli, "_async_daemon_main", wrong_entry if local else entry)
    ids = ("media-" + "a" * 64, "media-" + "b" * 64)
    argv = ["teach", "--trajectory", ids[0], "--trajectory", ids[1], "--skill", "retained lesson"]
    assert cli.main((["--no-daemon"] if local else []) + argv) == 0
    assert captured[0].sources == () and captured[0].trajectory_ids == ids


@pytest.mark.parametrize("argv", [["teach", "--trajectory", "invalid"],
                                  ["teach", "--trajectory", "media-" + "a" * 64, "--timeout", "5"]])
def test_cli_retained_sources_reject_invalid_identity_and_live_options(argv):
    from leapflow.cli import cli

    with pytest.raises(SystemExit) as error:
        cli.main(argv)
    assert error.value.code == 2


@pytest.mark.parametrize("argv", [["teach", "--accept-partial"],
                                  ["teach", "--from-video", "x.mp4", "--accept-partial=false"]])
def test_cli_partial_acceptance_requires_source_and_standalone_flag(argv):
    from leapflow.cli import cli

    with pytest.raises(SystemExit) as error:
        cli.main(argv)
    assert error.value.code == 2


@pytest.mark.component
@pytest.mark.asyncio
async def test_standalone_cli_uses_live_daemon_revision_and_curation_storage():
    import asyncio
    import subprocess
    import sys
    import tempfile
    from types import SimpleNamespace

    from tests._harness.leapd import start_leapd
    from leapflow.evolution.artifact_store import ContentAddressedArtifactStore
    from leapflow.layout import build_layout
    from leapflow.learning.active_learning import SkillMerger
    from leapflow.learning.document import SkillDocument, canonical_metadata
    from leapflow.storage.skill_docs import SkillDocStore
    from leapflow.storage.skill_library import SkillLibraryStore
    from test_skill_document_revisions import suggestion

    with tempfile.TemporaryDirectory(prefix="lfcli-", dir="/tmp") as directory:
        root = Path(directory).resolve()
        profile = build_layout(root / "data").ensure(profile_id="default")
        documents = SkillDocStore(profile.skills_dir)
        library = SkillLibraryStore(profile.duckdb_path)
        documents.bind_revisions(library, ContentAddressedArtifactStore(profile.evolution_artifacts_dir))
        documents.save(SkillDocument("inspect-support", "Observe a support relation",
            instructions=["Observe the object and its support"], postconditions=["The support relation is known"],
            metadata=canonical_metadata({}, skill_id="skill-1", source="learned", revision=1)))
        original = documents.read_content("inspect-support")
        context = SimpleNamespace(doc_store=documents, skill_lib=library)
        try:
            assert SkillMerger(doc_store=documents).apply(suggestion(context), library).version == 2
        finally:
            library.close()
        daemon = await asyncio.to_thread(start_leapd, root=root, llm_base_url="http://127.0.0.1:1/v1",
            extra_env={"LEAPFLOW_LLM_API_KEY": "", "LEAPFLOW_LLM_AUX_API_KEY": "", "LEAPFLOW_VLM_API_KEY": "",
                "LEAPFLOW_HARDWARE_ENABLED": "0", "LEAPFLOW_OBSERVER_AUTO_START": "0",
                "LEAPFLOW_SEMANTIC_EMBEDDING_PROVIDER": "none", "LEAPFLOW_TOOLS_RIPGREP_AUTOINSTALL": "0"})
        workspace = daemon.workspace("owner")

        async def cli_command(*arguments):
            result = await asyncio.to_thread(subprocess.run,
                [sys.executable, "-m", "leapflow", "--mock-host", "skills", *arguments],
                cwd=workspace, env={**daemon.env, "COLUMNS": "160"}, capture_output=True, text=True, timeout=60)
            assert result.returncode == 0, result.stdout + result.stderr + daemon.tail_log()
            assert "volatile" not in result.stderr.lower()
            return result.stdout

        try:
            shown = await cli_command("show", "inspect-support")
            assert "1 → 2 [approved]" in shown
            await cli_command("disable", "inspect-support")
            detail = await daemon.client().command_execute("skill show", "inspect-support")
            assert detail["curation_state"] == "archived"
            assert "archived" in await cli_command("list")
            await cli_command("rollback", "inspect-support", "--revision", "1")
            detail = await daemon.client().command_execute("skill show", "inspect-support")
            assert detail["content"] == original and detail["version"] == 1
            await asyncio.to_thread(daemon.stop)
            daemon = await asyncio.to_thread(start_leapd, root=root, llm_base_url="http://127.0.0.1:1/v1",
                extra_env={key: value for key, value in daemon.env.items() if key.startswith("LEAPFLOW_")})
            detail = await daemon.client().command_execute("skill show", "inspect-support")
            assert detail["content"] == original and detail["curation_state"] == "archived"
            assert "archived" in await cli_command("show", "inspect-support")
        finally:
            await asyncio.to_thread(daemon.stop)


@pytest.mark.component
@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["explicit", "natural"])
@pytest.mark.parametrize("conclusion", ["satisfied", "violated", "unknown"])
async def test_cli_document_runs_use_real_loop_and_terminal_human_evidence(tmp_path, monkeypatch, capsys, selection, conclusion):
    from types import SimpleNamespace
    from test_agent_execution import _OwnedCaptureLLM, _owned_engine
    from leapflow.cli.commands.run import cmd_run
    from leapflow.learning.document import SkillDocument, canonical_metadata
    from leapflow.llm.base import LLMChatResponse, ToolCallInfo
    from leapflow.skills.index import SkillIndex
    from leapflow.skills.injector import SkillInjector
    from leapflow.storage.skill_docs import SkillDocStore
    from leapflow.storage.skill_library import SkillLibraryStore
    from leapflow.utils.terminal_io import TerminalIOProvider

    documents = SkillDocStore(tmp_path / "skills")
    documents.save(SkillDocument("inspect-relation", "Inspect the current relation",
        postconditions=["The desired relation holds"], metadata=canonical_metadata({},
            skill_id="relation-doc", revision=3, source="learned")))
    index = SkillIndex(documents.skills_dir)
    responses = ["Inspection finished"]
    if selection == "natural":
        responses = [LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="describe", name="tool_describe",
            arguments={"tool_name": "skill_activate"})]),
            LLMChatResponse(content="", tool_calls=[ToolCallInfo(id="activate", name="skill_activate",
                arguments={"name": "inspect-relation", "parameters": {"instruction": "object / target"}})]), *responses]
    llm = _OwnedCaptureLLM(responses)
    library = SkillLibraryStore(tmp_path / "library.duckdb")
    engine, semantic = _owned_engine(tmp_path, llm, skill_index=index, skill_library=library,
        skill_injector=SkillInjector(documents.skills_dir, index=index))
    context = SimpleNamespace(engine=engine, registry=engine._registry, skill_index=index,
        session=SimpleNamespace(find_skill_match=lambda *args, **kwargs: None))
    previous = engine._user_outcome_observer
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    answers = iter([conclusion, "actual object / actual target"])
    async def human_prompt(self, message):
        return next(answers)
    monkeypatch.setattr(TerminalIOProvider, "prompt", human_prompt)
    try:
        code = await cmd_run(context, "object / target", "inspect-relation" if selection == "explicit" else None,
            step=False, auto=True)
        assert code == (1 if conclusion == "violated" else 0)
        outcome = engine._last_turn_outcome.skill_outcome
        assert outcome.invocation.revision == 3 and outcome.invocation.name == "inspect-relation"
        assert outcome.invocation.parameters_json == '{"instruction": "object / target"}'
        assert outcome.task_status == conclusion and outcome.verified_success is (conclusion == "satisfied")
        assert outcome.postconditions[0].basis == "user_observed"
        assert engine._user_outcome_observer is previous and engine._active_skill_invocation is None
        assert "Skill outcome" in capsys.readouterr().out
        await engine.drain_background()
        assert len(library.load_executions("relation-doc")) == 1
    finally:
        await engine.drain_background()
        semantic.close()
        library.close()


@pytest.mark.component
@pytest.mark.asyncio
async def test_standalone_cli_invokes_exact_document_in_both_runtime_modes():
    import asyncio
    import subprocess
    import sys
    import tempfile
    from tests._harness.cassette import CassetteStore
    from tests._harness.cassette_proxy import CassetteProxy, Script, answer, tool_call
    from tests._harness.leapd import start_leapd
    from leapflow.layout import build_layout
    from leapflow.learning.document import SkillDocument, canonical_metadata
    from leapflow.storage.skill_docs import SkillDocStore
    from leapflow.storage.skill_library import SkillLibraryStore

    with tempfile.TemporaryDirectory(prefix="lfrun-", dir="/tmp") as directory:
        root = Path(directory).resolve()
        profile = build_layout(root / "data").ensure(profile_id="default")
        documents = SkillDocStore(profile.skills_dir)
        documents.save(SkillDocument("check-time", "Read the current time", instructions=["Read time_get."],
            postconditions=["Time was observed"], metadata=canonical_metadata({}, revision=4,
                skill_id="clock-document", source="learned", requires_tools=["time_get"], dependencies_assessed=True)))
        documents.save(SkillDocument("missing-capability", "Await a declared capability",
            metadata=canonical_metadata({}, revision=1, source="learned",
                requires_tools=["unavailable_observation"], dependencies_assessed=True)))
        documents.save(SkillDocument("disabled-document", "A disabled procedure",
            metadata=canonical_metadata({}, revision=1, source="learned")))
        turns = [tool_call("tool_describe", tool_name="time_get"), tool_call("time_get"), answer("Time observed")]
        blocked = answer("Declared capability unavailable_observation is absent; the requested skill is not activated or executed.")
        with CassetteProxy(CassetteStore(root / "cassettes"), mode="seed", script=Script.of(*turns, blocked, *turns, blocked),
                max_calls=8, max_tokens=140_000) as proxy:
            daemon = await asyncio.to_thread(start_leapd, root=root, llm_base_url=proxy.base_url,
                extra_env={"LEAPFLOW_HARDWARE_ENABLED": "0", "LEAPFLOW_OBSERVER_AUTO_START": "0",
                    "LEAPFLOW_NATIVE_TOOL_CALLING_ENABLED": "1", "LEAPFLOW_SEMANTIC_EMBEDDING_PROVIDER": "none",
                    "LEAPFLOW_TOOLS_RIPGREP_AUTOINSTALL": "0"})
            owner = daemon.workspace("owner")
            foreign = daemon.workspace("foreign")
            env = {**daemon.env, "COLUMNS": "160"}
            async def run_cli(workspace, *arguments):
                return await asyncio.to_thread(subprocess.run,
                    [sys.executable, "-m", "leapflow", "--mock-host", *arguments],
                    cwd=workspace, env=env, capture_output=True, text=True, timeout=60)
            try:
                # Create an actual owned session without model inference.
                _ = [event async for event in daemon.client().engine_chat("/teach import",
                    session_id="cli-owner", workspace_root=str(owner))]
                result = await run_cli(owner, "--resume", "cli-owner", "run", "object / target",
                    "--skill", "check-time", "--auto")
                assert result.returncode == 0, result.stdout + result.stderr + daemon.tail_log()
                assert "revision 4" in result.stdout and "unverified" in result.stdout
                assert "volatile" not in result.stderr.lower()
                detail = await daemon.client().command_execute("skill show", "check-time")
                assert detail["maturity"]["unverified_outcomes"] == 1
                assert detail["maturity"]["verified_successes"] == 0
                for action in ("run", "skills"):
                    arguments = (["run", "--skill", "check-time"] if action == "run"
                                 else ["skills", "review"])
                    refused = await run_cli(foreign, "--resume", "cli-owner", *arguments)
                    assert refused.returncode == 1 and "original workspace" in refused.stdout
                disabled = await daemon.client().command_execute("skill disable", "disabled-document")
                assert disabled["ok"]
                async def assert_refusals(*flags):
                    for name, options in (("missing-document", []), ("disabled-document", []), ("check-time", ["--step"])):
                        refused = await run_cli(owner, *flags, "run", "inspect only", "--skill", name, *options)
                        assert refused.returncode == 1, refused.stdout + refused.stderr
                    before = proxy.stats.call_count
                    unresolved = await run_cli(owner, *flags, "run", "inspect only", "--skill", "missing-capability")
                    assert unresolved.returncode == 0, unresolved.stdout + unresolved.stderr
                    assert "not activated or executed" in unresolved.stdout
                    assert "🔧" not in unresolved.stdout, "A different procedure was substituted during resolution"
                    assert proxy.stats.call_count == before + 1
                    requests = proxy.stats.prompts_containing("Requested skill /missing-capability")
                    assert len(requests) == (2 if flags else 1)
                    assert all("dependency_unavailable" in json.dumps(request["messages"]) for request in requests)
                    assert proxy.stats.call_count == (8 if flags else 4)
                await assert_refusals()
                assert proxy.stats.call_count == 4
                await asyncio.to_thread(daemon.stop)
                daemon = await asyncio.to_thread(start_leapd, root=root, llm_base_url=proxy.base_url,
                    extra_env={key: value for key, value in env.items() if key.startswith("LEAPFLOW_")})
                resumed = await run_cli(owner, "--resume", "cli-owner", "skills", "review")
                assert resumed.returncode == 0, resumed.stdout + resumed.stderr + daemon.tail_log()
                refused = await run_cli(foreign, "--resume", "cli-owner", "skills", "review")
                assert refused.returncode == 1 and "original workspace" in refused.stdout
                await asyncio.to_thread(daemon.stop)
                local = await run_cli(owner, "--no-daemon", "run", "second subject / target", "--skill", "check-time")
                assert local.returncode == 0, local.stdout + local.stderr
                assert "revision 4" in local.stdout and "unverified" in local.stdout
                await assert_refusals("--no-daemon")
                resumed = await run_cli(owner, "--no-daemon", "--resume", "cli-owner", "skills", "review")
                assert resumed.returncode == 0, resumed.stdout + resumed.stderr
                refused = await run_cli(foreign, "--no-daemon", "--resume", "cli-owner", "skills", "review")
                assert refused.returncode == 1 and "original workspace" in refused.stderr
                library = SkillLibraryStore(profile.duckdb_path)
                try:
                    executions = library.load_executions("clock-document")
                    assert len(executions) == 2
                    assert {row.runtime_outcome.invocation.parameters_json for row in executions} == {
                        '{"instruction": "object / target"}', '{"instruction": "second subject / target"}'}
                    assert all(not row.runtime_outcome.verified_success for row in executions)
                    assert all(row.runtime_outcome.invocation.revision == 4 for row in executions)
                finally:
                    library.close()
                assert proxy.stats.call_count == 8 and proxy.stats.upstream_calls == 0
            finally:
                await asyncio.to_thread(daemon.stop)


def _drive_media_cli_terminal(workspace, env, locator, name):
    """Drive only an owned child PTY; approval rendering and decisions stay production-owned."""
    import errno
    import os
    import pty
    import select
    import subprocess
    import sys
    import time

    master, slave = pty.openpty()
    process = None
    output = bytearray()
    answered = 0
    deadline = time.monotonic() + 45
    try:
        process = subprocess.Popen([sys.executable, "-m", "leapflow", "--mock-host", "teach",
            "--from-video", locator, "--goal", "Observe readiness", "--skill", name],
            cwd=workspace, env=env, stdin=slave, stdout=slave, stderr=slave)
        os.close(slave)
        slave = -1
        while True:
            assert time.monotonic() < deadline, output.decode(errors="replace")
            ready, _, _ = select.select([master], [], [], .1)
            if ready:
                try:
                    chunk = os.read(master, 65536)
                except OSError as exc:
                    if exc.errno != errno.EIO:
                        raise
                    break
                if not chunk:
                    break
                output.extend(chunk)
                prompts = output.count(b"Select approval choice:")
                while answered < prompts:
                    os.write(master, b"1\n")  # Choose the rendered Allow once decision.
                    answered += 1
            elif process.poll() is not None:
                break
        return process.wait(timeout=5), output.decode(errors="replace"), answered
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        os.close(master)
        if slave >= 0:
            os.close(slave)


def _inspect_cli_media_imports(daemon, workspace, source_digest, names):
    """Read durable receipts only after leapd releases its single-writer database."""
    from leapflow.evolution.artifact_store import ContentAddressedArtifactStore
    from leapflow.learning.document import SkillDocParser
    from leapflow.learning.task_artifact import validate_pair
    from leapflow.layout import workspace_id_for_path
    from leapflow.storage.skill_docs import SkillDocStore
    from leapflow.storage.trajectory_store import TrajectoryStore

    layout = daemon.profile_layout
    artifacts = ContentAddressedArtifactStore(layout.evolution_artifacts_dir)
    documents = SkillDocStore(layout.skills_dir)
    store = TrajectoryStore(layout.duckdb_path)
    scopes, source_kinds = {}, set()
    try:
        rows = store.list_trajectories(limit=20)
        assert len(rows) == len(names), rows  # No live-teaching recorder trajectory.
        for row in rows:
            trajectory = store.load_trajectory(row["id"])
            assert trajectory.steps == []
            header = trajectory.metadata["demonstration_import"]
            assert header["stage"] == "completed" and header["retained"]
            scope = header["scope"]
            assert scope["profile_id"] == daemon.profile
            assert scope["workspace_id"] == workspace_id_for_path(workspace) and scope["session_id"]
            manifest = json.loads(artifacts.get_bytes(header["manifest"]["artifact_id"], max_bytes=1048576))
            assert manifest["scope"] == manifest["admission"]["scope"] == scope
            assert manifest["retention_consented"] and manifest["admission"]["admitted"]
            assert manifest["source_digest"] == source_digest
            result = json.loads(manifest["result_json"])
            name = result["skill"]["name"]
            assert result["status"] == "draft_saved" and name in names and name not in scopes, result
            content, companion = documents.read_pair(name)
            task = validate_pair(SkillDocParser().parse(content), companion)
            assert task.task_goal == "Observe readiness" and task.content_digest() == result["skill"]["task_digest"]
            views = json.loads(manifest["model_provenance_json"])["inspected_views"]
            assert len(task.references) == len({ref.ref_id for ref in task.references}) == len(views)
            assert len({ref.interval for ref in task.references}) == len(views)
            assert [ref.interval.start_s for ref in task.references] == [view["interval"]["start_s"] for view in views]
            assert "Readiness was observed" in content
            assert str(workspace) not in content and "readiness with spaces.mp4" not in content
            assert manifest["acquisition"]
            source_kinds.update("http" if fact["origin"] else "local" for fact in manifest["acquisition"])
            assert manifest["understanding_json"] and manifest["assessment_json"]
            assert not manifest["alignment_json"]  # A learned draft needs no current workcell.
            episodes = store.load_episodes(trajectory.trajectory_id)
            assert len(episodes) == 1 and episodes[0].semantic_actions
            assert episodes[0].start_idx == episodes[0].end_idx == 0
            scopes[name] = scope
        assert set(scopes) == names and source_kinds == {"local", "http"}
        assert len({scope["session_id"] for scope in scopes.values()}) == len(scopes)
        from leapflow.cache.manager import CacheManager
        assert CacheManager(layout.cache, profile_id=daemon.profile).list_entries(category="media_learning") == []
        return scopes
    finally:
        store.close()


@pytest.mark.component
@pytest.mark.asyncio
async def test_standalone_cli_media_local_and_http_use_real_daemon_and_terminal_consent():
    """Real CLI, decoder, RPC, approvals and storage; only provider semantics are authored."""
    import asyncio
    import hashlib
    import os
    import shutil
    import subprocess
    import tempfile
    import time
    from tests._harness.cassette import CassetteStore
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from tests._harness.cassette_proxy import CassetteProxy, Script, answer
    from tests._harness.leapd import start_leapd
    from tests._harness.media_replay import bind_media_response, structured_input
    from leapflow.learning.media_contract import DemonstrationUnderstandingContract

    if os.name != "posix" or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Standalone media PTY qualification requires POSIX and configured ffmpeg/ffprobe")
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="lfmedia-cli-", dir="/tmp") as directory:
        root = Path(directory).resolve()
        script = Script.of("0.5")  # Auxiliary advisory scores never decide approval.
        interval = {"start_s": "$request:/views/0/interval/start_s", "end_s": "$request:/views/-1/interval/end_s"}
        refs = ["$request:/views/0/evidence_ref", "$request:/views/-1/evidence_ref"]
        claim = {"text": "The indicator is green", "basis": "observed", "evidence_refs": [refs[-1]]}
        response = {
            **{key: "$request:/" + key for key in ("source_digest", "source_interval", "revision",
                "inspected_intervals", "omitted_intervals")},
            "summary": "Readiness changes from red to green", "decision": "learn",
            "reason": "A reusable observation checkpoint", "selected_lesson_ids": ["readiness"],
            "value": .8, "evidence_confidence": .8,
            "roles": [{"role_id": "indicator", "description": "Red/green readiness indicator"}],
            "transitions": [{"transition_id": "ready", "interval": interval, "roles": ["indicator"],
                "before": [{"text": "The indicator is red", "basis": "observed", "evidence_refs": [refs[0]]}],
                "after": [claim], "action": {"text": "Observe readiness", "basis": "inferred", "evidence_refs": refs},
                "effect": claim, "evidence_refs": refs,
                "uncertainties": ["Intervening motion is not continuously observed"]}],
            "lessons": [{"lesson_id": "readiness", "description": "Observe readiness before continuing",
                "kind": "procedure", "interval": interval, "transition_ids": ["ready"],
                "procedure": ["Observe the readiness signal before proceeding"], "evidence_refs": refs,
                "postconditions": ["Readiness was observed"], "evidence_sufficient": True,
                "goal_relevance": "relevant", "novelty": "new"}],
            "task_intent": [{"input_kind": "task", "task_type": "observation", "task_goal": "$request:/goal",
                "clauses": [{"clause_id": "goal", "text": "$request:/goal", "support": "supported", "claim": claim}],
                "subtasks": [{"subtask_id": "observe", "parent_id": "", "depends_on": [], "kind": "observation",
                    "intent": "Observe readiness", "lesson_ids": ["readiness"], "transition_ids": ["ready"],
                    "goal_clause_ids": ["goal"], "checkpoint_ids": ["ready-checked"]}],
                "conditions": [{"condition_id": "ready-checked", "text": "Readiness was observed",
                    "role_id": "indicator", "scope": "checkpoint"}]}],
        }
        lane = "Return only the declared JSON result, not executable instructions.\nResult schema: " + json.dumps(
            DemonstrationUnderstandingContract().schemas()[1], separators=(",", ":"), allow_nan=False)
        script.system_turns[lane] = [answer(json.dumps(response))]
        script.system_turns[""] = [answer("$probe_colors")]
        with CassetteProxy(CassetteStore(root / "cassettes"), mode="seed", script=script,
                max_calls=12, max_tokens=140_000) as proxy:
            raw = []
            bind_media_response(proxy, raw)
            daemon = await asyncio.to_thread(start_leapd, root=root, llm_base_url=proxy.base_url,
                extra_env={"LEAPFLOW_HARDWARE_ENABLED": "0", "LEAPFLOW_OBSERVER_AUTO_START": "0",
                    "LEAPFLOW_LLM_SUPPORTS_VISION": "true", "LEAPFLOW_LLM_PROCESSING_LOCATION": "local",
                    "LEAPFLOW_APPROVAL_BYPASS": "0", "LEAPFLOW_SEMANTIC_EMBEDDING_PROVIDER": "none",
                    "LEAPFLOW_TOOLS_RIPGREP_AUTOINSTALL": "0"})
            workspace = daemon.workspace("owner")
            source = workspace / "readiness with spaces.mp4"
            try:
                encoded = await asyncio.to_thread(subprocess.run, [shutil.which("ffmpeg"), "-hide_banner",
                    "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", "color=c=red:s=64x64:r=5:d=1",
                    "-f", "lavfi", "-i", "color=c=green:s=64x64:r=5:d=1", "-filter_complex",
                    "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(source)], capture_output=True, timeout=15)
                assert encoded.returncode == 0, encoded.stderr.decode()
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                names = ["cli-readiness-local", "cli-readiness-http"]
                payload = source.read_bytes()

                class SourceHandler(BaseHTTPRequestHandler):
                    def do_GET(self):
                        self.send_response(200)
                        self.send_header("Content-Type", "video/mp4")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)

                    def log_message(self, *_args):
                        pass

                server = ThreadingHTTPServer(("127.0.0.1", 0), SourceHandler)
                worker = Thread(target=server.serve_forever, daemon=True)
                worker.start()
                url = f"http://127.0.0.1:{server.server_port}/readiness.mp4"
                try:
                    for locator, name in zip((str(source), url), names, strict=True):
                        code, output, decisions = await asyncio.to_thread(_drive_media_cli_terminal,
                            workspace, {**daemon.env, "COLUMNS": "160", "TERM": "xterm-256color"}, locator, name)
                        assert code == 0, output + daemon.tail_log()
                        assert "Draft saved" in output and "Learning does not actuate hardware" in output, output + daemon.tail_log()
                        assert decisions == (1 if locator == str(source) else 2) and "Action Approval" in output
                        assert "volatile" not in output.lower() and "fallback" not in output.lower()
                finally:
                    server.shutdown()
                    server.server_close()
                    worker.join(timeout=5)
                media = [request for request in raw if request["messages"][0].get("content") == lane]
                # The short 5 fps source is fully sampled; no duplicate-PTS reinspection is needed.
                assert len(media) == 2 and all(request["model"] == "cassette-model" for request in media)
                for request in media:
                    blocks = request["messages"][-1]["content"]
                    data = structured_input(blocks)
                    assert len(blocks) == 2 * len(data["views"]) + 2
                    assert blocks[1] == {"type": "text", "text": "Task instruction:\n" + data["instruction"]}
                    assert len(data["views"]) == 10
                    assert [view["interval"]["start_s"] for view in data["views"]] == [index / 5 for index in range(10)]
                    assert all(block["type"] == "image_url" for block in blocks[3::2])
                    assert not data["overview"]
                assert proxy.stats.upstream_calls == 0 and proxy.stats.call_count <= 12
                assert not proxy.stats.budget_exceeded and not proxy.stats.token_budget_exceeded
                await asyncio.to_thread(daemon.stop)
                scopes = await asyncio.to_thread(_inspect_cli_media_imports, daemon, workspace, digest, set(names))
                daemon = await asyncio.to_thread(start_leapd, root=root, llm_base_url=proxy.base_url,
                    extra_env={key: value for key, value in daemon.env.items() if key.startswith("LEAPFLOW_")})
                for name, scope in scopes.items():
                    detail = await daemon.client().command_execute("skill show", name, session_id=scope["session_id"])
                    assert detail["ok"] and detail["maturity"]["tier"] == "DRAFT", detail
                    assert detail["maturity"]["verified_successes"] == 0
                assert time.monotonic() - started < 120
            finally:
                await asyncio.to_thread(daemon.stop)


@pytest.mark.asyncio
async def test_cli_final_response_preserves_real_renderer_feedback(monkeypatch, capsys):
    from leapflow.cli.commands.chat import render_chat_stream
    from leapflow.cli.tui_app import LeapConsole
    from leapflow.engine import StreamEvent

    labels = []
    original = LeapConsole.response_label
    def capture_label(self, elapsed, **kwargs):
        labels.append((elapsed, kwargs["tool_count"]))
        original(self, elapsed, **kwargs)
    monkeypatch.setattr(LeapConsole, "response_label", capture_label)
    async def events():
        yield StreamEvent(type="tool_start", content="raw-alias", metadata={
            "normalized_tool_name": "inspect", "tool_call_id": "call-1"})
        yield StreamEvent(type="tool_complete", content="raw-alias", metadata={
            "normalized_tool_name": "inspect", "tool_call_id": "call-1", "ok": False,
            "recovery_hint": "Request observation permission"})
        yield StreamEvent(type="thinking", content="An important relation remains unverified.")
        yield StreamEvent(type="chunk", content="Obsolete token answer")
        yield StreamEvent(type="final", content="Authoritative outcome: unknown", metadata={
            "terminal_status": "completed", "task_status": "unknown"})
    assert await render_chat_stream(events()) == 0
    output = capsys.readouterr().out
    assert "Obsolete token answer" not in output
    assert output.count("Authoritative outcome: unknown") == 1
    assert "An important relation remains unverified" in output
    assert "Request observation permission" in output and "inspect" in output
    assert len(labels) == 1 and labels[0][0] > 0 and labels[0][1] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["none", "cancelled", "transport", "cancel_rpc"])
async def test_cli_abandoned_stream_cancels_only_its_request(failure, caplog):
    import asyncio
    from leapflow.cli.commands.chat import cmd_chat_daemon
    from leapflow.daemon.client import DaemonUnavailableError
    from leapflow.engine import StreamEvent

    class Transport:
        request_id = ""
        closed = False
        cancelled = []
        async def engine_chat(self, prompt, **kwargs):
            self.request_id = kwargs["request_id"]
            try:
                yield StreamEvent(type="chunk", content="Partial answer")
                if failure in {"cancelled", "cancel_rpc"}:
                    raise asyncio.CancelledError()
                if failure == "transport":
                    raise DaemonUnavailableError("connection lost")
                yield StreamEvent(type="final", content="Complete answer")
            finally:
                self.closed = True
        async def engine_cancel(self, request_id):
            self.cancelled.append(request_id)
            if failure == "cancel_rpc":
                raise DaemonUnavailableError("cancel connection lost")
            return True
    transport = Transport()
    if failure == "none":
        assert await cmd_chat_daemon(transport, "inspect", False, session_id="own-session") == 0
        assert not transport.cancelled
    else:
        expected = DaemonUnavailableError if failure == "transport" else asyncio.CancelledError
        with pytest.raises(expected):
            await cmd_chat_daemon(transport, "inspect", False, session_id="own-session")
        assert transport.cancelled == [transport.request_id] and transport.request_id
    assert transport.closed
    if failure == "cancel_rpc":
        assert "cli.turn_cancel_unconfirmed" in caplog.text


@pytest.mark.component
@pytest.mark.asyncio
async def test_cli_code_backed_skill_keeps_real_action_boundary(tmp_path, capsys):
    from types import SimpleNamespace
    from test_agent_execution import _OwnedCaptureLLM, _owned_engine
    from leapflow.cli.commands.run import cmd_run
    from leapflow.domain.skill_types import SkillMetadata
    from leapflow.engine.session.session import SessionController, SessionMode
    from leapflow.skills.registry import Skill

    llm = _OwnedCaptureLLM([])
    engine, semantic = _owned_engine(tmp_path, llm)
    calls = []
    async def observe(**params):
        calls.append(params)
        return {"observed": True}
    engine._registry.register(Skill("code-observation", "Read-only authored capability", observe,
        metadata=SkillMetadata(execution_policy="pure_read")))
    session = SessionController(None, engine._registry, action_dispatcher=engine.execute_action)
    context = SimpleNamespace(engine=engine, registry=engine._registry, session=session, llm=llm)
    try:
        assert await cmd_run(context, "", "code-observation", step=False) == 0
        assert len(calls) == 1 and not llm.calls
        assert session.mode is SessionMode.IDLE
        assert json.loads(capsys.readouterr().out)["ok"] is True
        assert engine._active_skill_invocation is None
    finally:
        await engine.drain_background()
        semantic.close()


@pytest.mark.parametrize("options", [["--resume", "session"], ["--timeout", "1"], ["--field", "app:context"]])
def test_cli_media_rejects_live_recorder_options(options):
    from leapflow.cli import cli

    with pytest.raises(SystemExit) as error:
        cli.main(["teach", "--from-video", "x.mp4", *options])
    assert error.value.code == 2
