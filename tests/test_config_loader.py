# Copyright (c) Alibaba, Inc. and its affiliates.
from __future__ import annotations

from leapflow.config_loader import load_config_bundle
from leapflow.layout import build_layout
from leapflow.security.secrets import FernetSecretVault, secret_ref


def test_shipped_llm_defaults_use_deepseek_endpoint_and_full_context(monkeypatch, tmp_path) -> None:
    from leapflow.config import (
        DEFAULT_LLM_BASE_URL,
        DEFAULT_LLM_CONTEXT_LENGTH,
        DEFAULT_LLM_MODEL,
        load_config,
    )
    from leapflow.llm.openai_provider import detect_provider_from_base_url

    for key in ("MODEL", "BASE_URL", "CONTEXT_LENGTH", "API_KEY"):
        monkeypatch.delenv(f"LEAPFLOW_LLM_{key}", raising=False)
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "home"))
    monkeypatch.setenv("LEAPFLOW_WORKSPACE_ROOT", str(tmp_path / "workspace"))
    monkeypatch.setenv("LEAPFLOW_PROFILE", "default")

    settings = load_config()

    assert settings.llm_model == DEFAULT_LLM_MODEL == "deepseek-flash"
    assert settings.llm_base_url == DEFAULT_LLM_BASE_URL == "https://api.deepseek.com"
    assert settings.llm_context_length == DEFAULT_LLM_CONTEXT_LENGTH == 1_000_000
    assert settings.llm_api_key == ""
    assert detect_provider_from_base_url(settings.llm_base_url) == "deepseek"


def test_shipped_llm_defaults_preserve_explicit_profile_and_env(monkeypatch, tmp_path) -> None:
    from leapflow.config import load_config

    for key in ("MODEL", "BASE_URL", "CONTEXT_LENGTH", "API_KEY"):
        monkeypatch.delenv(f"LEAPFLOW_LLM_{key}", raising=False)
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "home"))
    monkeypatch.setenv("LEAPFLOW_WORKSPACE_ROOT", str(tmp_path / "workspace"))
    monkeypatch.setenv("LEAPFLOW_PROFILE", "default")
    profile = build_layout(tmp_path / "home").ensure(profile_id="default")
    original = (
        "llm:\n  model: qwen3.7-plus\n"
        "  base_url: https://dashscope.aliyuncs.com/compatible-mode/v1\n"
        "  context_length: 500000\n"
    )
    profile.llm_config_path.write_text(original, encoding="utf-8")

    settings = load_config()

    assert settings.llm_model == "qwen3.7-plus"
    assert settings.llm_base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert settings.llm_context_length == 500_000
    monkeypatch.setenv("LEAPFLOW_LLM_MODEL", "custom-model")
    monkeypatch.setenv("LEAPFLOW_LLM_BASE_URL", "https://custom.example.invalid/v1")
    monkeypatch.setenv("LEAPFLOW_LLM_CONTEXT_LENGTH", "750000")
    overridden = load_config()
    assert overridden.llm_model == "custom-model"
    assert overridden.llm_base_url == "https://custom.example.invalid/v1"
    assert overridden.llm_context_length == 750_000
    assert profile.llm_config_path.read_text(encoding="utf-8") == original


def test_deepseek_default_wire_and_usage_without_network(monkeypatch, tmp_path) -> None:
    import asyncio
    import json
    from pathlib import Path

    import httpx

    from leapflow.config import _build_settings_from_env
    from leapflow.llm.openai_provider import OpenAIChat

    for key in ("MODEL", "BASE_URL", "CONTEXT_LENGTH"):
        monkeypatch.delenv(f"LEAPFLOW_LLM_{key}", raising=False)
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "home"))
    monkeypatch.setenv("LEAPFLOW_LLM_API_KEY", "test-key")
    settings = _build_settings_from_env()
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads((Path(__file__).parent / "_fixtures/llm_responses/recorded_chat_completion.json")
                          .read_text(encoding="utf-8"))
        body["model"] = settings.llm_model
        body["choices"][0]["message"]["content"] = "ok"
        body["usage"].update(prompt_tokens=100, completion_tokens=2, total_tokens=102,
                             prompt_cache_hit_tokens=80, prompt_cache_miss_tokens=20)
        return httpx.Response(200, json=body)

    async def invoke() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        provider = OpenAIChat(settings.llm_api_key, settings.llm_base_url, settings.llm_model,
                              async_http_client=client)
        try:
            response = await provider.achat(
                [{"role": "user", "content": "Hello"}],
                stream=False, enable_thinking=False,
            )
            assert response.content == "ok"
            assert response.usage["prompt_tokens"] == 100
            assert response.usage["cached_tokens"] == 80
            assert len(requests) == 1
            assert str(requests[0].url) == "https://api.deepseek.com/chat/completions"
            wire = json.loads(requests[0].content)
            assert wire["model"] == "deepseek-flash"
            assert wire["thinking"] == {"type": "disabled"}
        finally:
            await provider.aclose()
        assert client.is_closed

    asyncio.run(invoke())


def test_secret_vault_atomic_save_preserves_existing_file_on_replace_failure(
    monkeypatch, tmp_path
) -> None:
    import leapflow.security.secrets as secrets_module

    vault = FernetSecretVault(tmp_path / "vault.json", tmp_path / "vault.key")
    first_ref = secret_ref("profile", "llm", "primary", "api_key")
    second_ref = secret_ref("profile", "llm", "aux", "api_key")
    vault.set(first_ref, "sk-original", metadata={"owner": "test"})

    def fail_replace(_src, _dst) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(secrets_module.os, "replace", fail_replace)

    try:
        vault.set(second_ref, "sk-new", metadata={"owner": "test"})
    except OSError:
        pass
    else:
        raise AssertionError("vault.set should propagate atomic replace failures")

    assert vault.get(first_ref) == "sk-original"
    assert vault.get(second_ref) is None


def test_config_loader_resolves_profile_secret_refs_without_writing_plaintext(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.delenv("LEAPFLOW_LLM_API_KEY", raising=False)

    layout = build_layout(tmp_path / "leap-home")
    profile_layout = layout.ensure(profile_id="default")
    api_key_ref = secret_ref("profile", "llm", "primary", "api_key")
    vault = FernetSecretVault(profile_layout.secrets.vault_path, profile_layout.secrets.key_path)
    vault.set(api_key_ref, "sk-profile-vault", metadata={"owner": "test"})
    profile_layout.llm_config_path.write_text(
        "llm:\n"
        f"  api_key_ref: {api_key_ref}\n"
        "  base_url: https://vault.example.invalid/v1\n"
        "  model: vault-model\n",
        encoding="utf-8",
    )

    bundle = load_config_bundle(layout, profile_layout, tmp_path)

    assert bundle.env["LEAPFLOW_LLM_API_KEY"] == "sk-profile-vault"
    assert bundle.env["LEAPFLOW_LLM_API_KEY_REF"] == api_key_ref
    assert "sk-profile-vault" not in profile_layout.llm_config_path.read_text(encoding="utf-8")
    assert layout.mcp_servers_path in bundle.watched_paths
    assert layout.workspace_config_path(tmp_path) in bundle.watched_paths

    monkeypatch.setenv("LEAPFLOW_LLM_API_KEY", "sk-process-override")
    overridden = load_config_bundle(layout, profile_layout, tmp_path)

    assert overridden.env["LEAPFLOW_LLM_API_KEY"] == "sk-process-override"


def test_config_loader_warns_on_missing_secret_ref_and_bad_section(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("LEAPFLOW_LLM_API_KEY", raising=False)
    layout = build_layout(tmp_path / "leap-home")
    profile_layout = layout.ensure(profile_id="default")
    missing_ref = secret_ref("profile", "llm", "primary", "missing")
    profile_layout.llm_config_path.write_text(
        f"llm:\n  api_key_ref: {missing_ref}\ncache: invalid-shape\n",
        encoding="utf-8",
    )

    bundle = load_config_bundle(layout, profile_layout, tmp_path)

    assert bundle.env["LEAPFLOW_LLM_API_KEY_REF"] == missing_ref
    assert "LEAPFLOW_LLM_API_KEY" not in bundle.env
    assert any("Missing secret ref" in warning for warning in bundle.warnings)
    assert any("section 'cache' must be a mapping" in warning for warning in bundle.warnings)


def test_mask_secret_reveals_only_a_short_suffix() -> None:
    from leapflow.config_service import _mask_secret

    assert _mask_secret("") == "missing"
    assert _mask_secret("   ") == "missing"
    # Long enough to reveal the last 3 characters as a recognizable hint.
    assert _mask_secret("sk-1234567890abc") == "***abc"
    # Too short to safely reveal any characters.
    assert _mask_secret("short") == "***"
    # Hardened threshold: even an 8-char secret is fully masked (revealing 3 of
    # 8 would expose too much of a short secret).
    assert _mask_secret("12345678") == "***"
    # Never leaks the full value.
    assert "1234567890" not in _mask_secret("sk-1234567890abc")


def test_daemon_log_level_config_chain(monkeypatch, tmp_path) -> None:
    """daemon.log_level flows through all three layers: Settings default,
    env override, and the discoverable config catalog (restart-required)."""
    from conftest import make_settings
    from leapflow.config import _build_settings_from_env
    from leapflow.config_service import _build_field_specs

    # Layer 1: Settings default keeps daemon file logs at INFO.
    settings = make_settings(str(tmp_path))
    assert settings.daemon_log_level == "INFO"

    # Layer 2: catalog exposes the key with restart-required semantics.
    specs = _build_field_specs()
    assert "daemon.log_level" in specs
    spec = specs["daemon.log_level"]
    assert spec.setting_name == "daemon_log_level"

    # Layer 3: LEAPFLOW_DAEMON_LOG_LEVEL overrides (the same channel the
    # config loader uses when flattening daemon.yaml values).
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "home"))
    monkeypatch.setenv("LEAPFLOW_DAEMON_LOG_LEVEL", "DEBUG")
    built = _build_settings_from_env()
    assert built.daemon_log_level == "DEBUG"


def test_turn_cap_config_chain(monkeypatch, tmp_path) -> None:
    """Defaults, YAML flattening, env overrides and the catalog agree on new keys."""
    from conftest import make_settings
    from leapflow.config import _build_settings_from_env
    from leapflow.config_service import _build_field_specs

    defaults = make_settings(str(tmp_path))
    assert defaults.guardrail_max_calls_per_turn == 50
    assert defaults.guardrail_max_calls_per_turn_hard == 150
    assert defaults.guardrail_calls_extension_step == 25
    specs = _build_field_specs()
    values = {
        "max_calls_per_turn": 60,
        "max_calls_per_turn_hard": 180,
        "calls_extension_step": 30,
    }
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "home"))
    layout = build_layout(tmp_path / "home")
    profile = layout.ensure(profile_id="default")
    import yaml
    profile.runtime_config_path.write_text(yaml.safe_dump({"guardrail": values}), encoding="utf-8")
    for name in values:
        monkeypatch.delenv(f"LEAPFLOW_GUARDRAIL_{name.upper()}", raising=False)
    bundle = load_config_bundle(layout, profile, tmp_path)
    for name, value in values.items():
        spec = specs[f"guardrail.{name}"]
        assert spec.setting_name == f"guardrail_{name}"
        assert spec.description
        env = f"LEAPFLOW_GUARDRAIL_{name.upper()}"
        assert bundle.env[env] == str(value)
        monkeypatch.setenv(env, bundle.env[env])
    settings = _build_settings_from_env()
    for name, value in values.items():
        assert getattr(settings, f"guardrail_{name}") == value
    monkeypatch.setenv("LEAPFLOW_GUARDRAIL_MAX_CALLS_PER_TURN_HARD", "200")
    assert _build_settings_from_env().guardrail_max_calls_per_turn_hard == 200


def test_hardware_alert_policy_config_chain(monkeypatch, tmp_path) -> None:
    from leapflow.config import _build_settings_from_env
    from leapflow.config_service import _build_field_specs
    from leapflow.hardware.alert_policy import load_alert_policies
    from leapflow.hardware.registry import HardwareSettings

    raw = '[{"event_kind":"threshold_exceeded","action":"hw_estop"}]'
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "home"))
    monkeypatch.setenv("LEAPFLOW_HARDWARE_ALERT_POLICIES", raw)

    settings = _build_settings_from_env()
    policy = HardwareSettings.from_settings(settings)
    rules = load_alert_policies(policy)

    assert settings.hardware_alert_policies == raw
    assert policy.audit_log_path == str(settings.profile_layout.hardware.audit_log_path)
    assert len(rules) == 1
    assert rules[0].action == "hw_estop"
    assert _build_field_specs()["hardware.alert_policies"].setting_name == (
        "hardware_alert_policies"
    )


def test_logging_setup_is_idempotent_and_redacting(monkeypatch) -> None:
    """Centralized init: one tagged redacting handler on root, re-init only
    adjusts the level and never stacks duplicate handlers."""
    import logging

    from leapflow import logging_setup
    from leapflow.security.redact import RedactingFormatter

    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level
    try:
        for handler in original_handlers:
            root.removeHandler(handler)

        logging_setup.init_logging("INFO")
        owned = [h for h in root.handlers if getattr(h, "_leapflow_log_handler", False)]
        assert len(owned) == 1
        assert isinstance(owned[0].formatter, RedactingFormatter)
        assert root.level == logging.INFO

        # Re-init: level changes, handler count does not.
        logging_setup.init_logging("DEBUG")
        owned_again = [h for h in root.handlers if getattr(h, "_leapflow_log_handler", False)]
        assert owned_again == owned
        assert root.level == logging.DEBUG

        # Unknown level falls back to the surface default, never raises.
        logging_setup.init_logging("NOT-A-LEVEL")
        assert root.level == logging.WARNING
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
        for handler in original_handlers:
            root.addHandler(handler)
        root.setLevel(original_level)


def test_surface_level_policy_cli_quiet_daemon_verbose(tmp_path) -> None:
    """Level policy lives in one place: CLI/TUI defaults quiet (WARNING),
    the daemon surface defaults verbose (INFO) for leapd.log evidence."""
    import logging

    from leapflow import logging_setup

    resolved: list[int] = []

    class _Settings:
        log_level = ""
        daemon_log_level = ""

    original = logging_setup.init_logging
    try:
        logging_setup.init_logging = lambda level, *, default=logging.WARNING: resolved.append(
            logging_setup.resolve_level(level, default=default)
        )
        logging_setup.init_cli_logging(_Settings())
        logging_setup.init_daemon_logging(_Settings())
    finally:
        logging_setup.init_logging = original

    assert resolved == [logging.WARNING, logging.INFO]


def test_daemon_serve_applies_daemon_log_level(monkeypatch, tmp_path) -> None:
    """`leap daemon serve` must configure logging from daemon.log_level so
    INFO field evidence lands in leapd.log (previously nothing configured
    logging in the daemon process and only WARNING+ was emitted)."""
    import asyncio

    from leapflow.cli.commands import daemon as daemon_module

    applied: list[object] = []

    async def fake_serve(settings, *, mock_host=False):
        return 0

    monkeypatch.setattr(
        "leapflow.logging_setup.init_daemon_logging", lambda settings: applied.append(settings)
    )
    monkeypatch.setattr("leapflow.daemon.server.serve_daemon", fake_serve)

    class Settings:
        daemon_log_level = "DEBUG"

    settings = Settings()
    assert asyncio.run(daemon_module._serve(settings, mock_host=True)) == 0
    assert applied == [settings]


def test_planning_settings_config_chain(monkeypatch, tmp_path) -> None:
    """Every planner default has a Settings field, with Boolean env parsing and catalog metadata."""
    from leapflow.config import Settings, _build_settings_from_env
    from leapflow.config_service import _build_field_specs
    from leapflow.hardware.skills.planning import PlanningSettings
    from leapflow.hardware.skills.runtime_settings import SkillRuntimeSettings

    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "home"))
    for name in vars(PlanningSettings()):
        monkeypatch.delenv(f"LEAPFLOW_HARDWARE_SKILLS_PLANNING_{name.upper()}", raising=False)
    built = _build_settings_from_env()
    assert SkillRuntimeSettings.from_settings(built).planning == PlanningSettings()
    specs = _build_field_specs()
    for name, default in vars(PlanningSettings()).items():
        attribute = f"hardware_skills_planning_{name}"
        assert getattr(Settings, attribute) == default
        assert getattr(built, attribute) == default
        assert specs[f"hardware.skills_planning_{name}"].setting_name == attribute
    for raw, expected in (("false", False), ("OFF", False), ("0", False),
                          ("no", False), (" true ", True), ("YES", True),
                          ("1", True), ("on", True)):
        monkeypatch.setenv("LEAPFLOW_HARDWARE_SKILLS_PLANNING_AUTO_VARIANTS", raw)
        loaded = _build_settings_from_env()
        assert loaded.hardware_skills_planning_auto_variants is expected
        assert SkillRuntimeSettings.from_settings(loaded).planning.auto_variants is expected


def test_node_log_config_chain(monkeypatch, tmp_path) -> None:
    """hardware.node_log_* flows env -> Settings and is discoverable in the catalog."""
    from leapflow.config import _build_settings_from_env
    from leapflow.config_service import _build_field_specs

    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "home"))
    monkeypatch.setenv("LEAPFLOW_HARDWARE_NODE_LOG_FILE", str(tmp_path / "node.log"))
    monkeypatch.setenv("LEAPFLOW_HARDWARE_NODE_LOG_MAX_MB", "2")
    monkeypatch.setenv("LEAPFLOW_HARDWARE_NODE_LOG_BACKUPS", "3")
    built = _build_settings_from_env()

    assert built.hardware_node_log_file == str(tmp_path / "node.log")
    assert built.hardware_node_log_level == "INFO"
    assert built.hardware_node_log_max_mb == 2.0
    assert built.hardware_node_log_backups == 3
    specs = _build_field_specs()
    for key in ("file", "level", "max_mb", "backups"):
        assert specs[f"hardware.node_log_{key}"].setting_name == f"hardware_node_log_{key}"


def test_node_logging_appends_rotates_and_keeps_stderr_quiet(tmp_path) -> None:
    """The edge node owns a size-rotated file: a restart appends rather than
    truncating, re-init never stacks handlers, and the console keeps warnings only."""
    import logging
    import logging.handlers

    from leapflow import logging_setup

    class _Settings:
        hardware_node_log_level = "INFO"
        hardware_node_log_file = str(tmp_path / "logs" / "node.log")
        hardware_node_log_max_mb = 0.001  # ~1 KiB, so a few lines rotate
        hardware_node_log_backups = 2

    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level
    try:
        for handler in original_handlers:
            root.removeHandler(handler)
        path = logging_setup.init_node_logging(_Settings())
        assert path == (tmp_path / "logs" / "node.log").resolve()
        logging.getLogger("leapflow.test").info("first run")
        # A second init (a restarted process) keeps one file handler and appends.
        logging_setup.init_node_logging(_Settings())
        files = [h for h in root.handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
        assert len(files) == 1
        logging.getLogger("leapflow.test").info("second run")
        files[0].flush()
        assert "first run" in path.read_text() and "second run" in path.read_text()
        console = [h for h in root.handlers if getattr(h, "_leapflow_log_handler", False)]
        assert console[0].level == logging.WARNING
        for index in range(60):
            logging.getLogger("leapflow.test").info("filler line %03d %s", index, "x" * 40)
        backups = sorted(p.name for p in path.parent.iterdir())
        assert backups == ["node.log", "node.log.1", "node.log.2"]
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
            if isinstance(handler, logging.FileHandler):
                handler.close()
        for handler in original_handlers:
            root.addHandler(handler)
        root.setLevel(original_level)


def test_node_logging_without_a_file_stays_on_stderr() -> None:
    from leapflow import logging_setup

    class _Settings:
        hardware_node_log_file = ""

    import logging

    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level
    try:
        assert logging_setup.init_node_logging(_Settings()) is None
        assert root.level == logging.INFO
    finally:
        for handler in list(root.handlers):
            if handler not in original_handlers:
                root.removeHandler(handler)
        root.setLevel(original_level)


def test_media_import_mapping_and_process_overrides_share_one_typed_value(monkeypatch, tmp_path) -> None:
    import json

    from leapflow.config import load_config
    from leapflow.learning.media_source import MediaImportLimits

    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "home"))
    monkeypatch.setenv("LEAPFLOW_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.delenv("LEAPFLOW_LEARNING_MEDIA_IMPORT", raising=False)
    monkeypatch.delenv("LEAPFLOW_LLM_PROCESSING_LOCATION", raising=False)
    layout = build_layout(tmp_path / "home")
    profile = layout.ensure(profile_id="default")
    profile.runtime_config_path.write_text("learning:\n  media_import:\n    max_output_tokens: 2048\n    max_frames: 12\n", encoding="utf-8")
    profile.llm_config_path.write_text("llm:\n  processing_location: local\n", encoding="utf-8")
    bundle = load_config_bundle(layout, profile, tmp_path)
    assert json.loads(bundle.env["LEAPFLOW_LEARNING_MEDIA_IMPORT"]) == {"max_output_tokens": 2048, "max_frames": 12}
    assert "LEAPFLOW_LEARNING_MEDIA_IMPORT_MAX_OUTPUT_TOKENS" not in bundle.env
    settings = load_config()
    assert MediaImportLimits.from_settings(settings).max_output_tokens == 2048
    assert MediaImportLimits.from_settings(settings).max_frames == 12
    assert "LEAPFLOW_LEARNING_MEDIA_IMPORT" not in __import__("os").environ

    monkeypatch.setenv("LEAPFLOW_LEARNING_MEDIA_IMPORT", '{"max_output_tokens":1024}')
    monkeypatch.setenv("LEAPFLOW_LLM_PROCESSING_LOCATION", "unknown")
    overridden = load_config_bundle(layout, profile, tmp_path)
    assert overridden.values["learning"]["media_import"] == '{"max_output_tokens":1024}'
    assert overridden.values["llm"]["processing_location"] == "unknown"
    settings = load_config()
    assert MediaImportLimits.from_settings(settings).max_output_tokens == 1024
    assert MediaImportLimits.from_settings(settings).max_frames == 28
    assert settings.llm_processing_location == "unknown"


def test_llm_supports_vision_overrides_the_model_table(monkeypatch, tmp_path) -> None:
    """llm.supports_vision flows YAML -> env -> Settings -> model capabilities, so a
    multimodal model the static table misses can still be shown images."""
    from dataclasses import replace
    from types import SimpleNamespace

    from conftest import make_settings
    from leapflow.cli.context import Context
    from leapflow.config import _build_settings_from_env
    from leapflow.config_service import _build_field_specs

    layout = build_layout(tmp_path / "leap-home")
    profile_layout = layout.ensure(profile_id="default")
    profile_layout.llm_config_path.write_text(
        "llm:\n  model: deepseek-flash\n  supports_vision: true\n", encoding="utf-8"
    )
    monkeypatch.delenv("LEAPFLOW_LLM_SUPPORTS_VISION", raising=False)
    bundle = load_config_bundle(layout, profile_layout, tmp_path)
    assert bundle.env["LEAPFLOW_LLM_SUPPORTS_VISION"] == "true"
    assert _build_field_specs()["llm.supports_vision"].setting_name == "llm_supports_vision"

    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "home"))
    for raw, expected in (("true", "true"), ("OFF", "false"), ("maybe", "auto")):
        monkeypatch.setenv("LEAPFLOW_LLM_SUPPORTS_VISION", raw)
        assert _build_settings_from_env().llm_supports_vision == expected

    owner = SimpleNamespace(llm_chain=None)
    owner._effective_llm_context_length = lambda s: Context._effective_llm_context_length(
        owner, s
    )
    base = replace(make_settings(str(tmp_path)), llm_model="deepseek-flash")
    # deepseek-flash is natively multimodal: the table hints so (a probe confirms).
    for value, vision in (("auto", True), ("true", True), ("false", False)):
        settings = replace(base, llm_supports_vision=value)
        registry = Context._build_model_capability_registry(owner, settings)
        assert registry.resolve("deepseek-flash").supports_vision is vision
