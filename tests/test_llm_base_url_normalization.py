# Copyright (c) Alibaba, Inc. and its affiliates.
"""Operators paste the full endpoint from a working curl call as base_url.

The OpenAI SDK always appends ``/chat/completions`` to ``base_url``. Leaving a
pasted endpoint suffix in place produces
``.../v1/chat/completions/chat/completions`` and a gateway 404
``RESOURCE_NOT_FOUND``. These tests pin canonicalization at config load, config
write, and provider construction without network access.
"""

from __future__ import annotations

import httpx
import pytest
import yaml

from leapflow.config_service import ConfigService
from leapflow.llm.openai_provider import OpenAIChat
from leapflow.llm_endpoint import normalize_openai_base_url

FULL_ENDPOINT = "https://routify-pub.alibaba-inc.com/protocol/openai/v1/chat/completions"
ROOT_ENDPOINT = "https://routify-pub.alibaba-inc.com/protocol/openai/v1"


@pytest.mark.parametrize(
    "raw,expected",
    [
        (FULL_ENDPOINT, ROOT_ENDPOINT),
        (FULL_ENDPOINT + "/", ROOT_ENDPOINT),
        ("  " + FULL_ENDPOINT + "  ", ROOT_ENDPOINT),
        (ROOT_ENDPOINT + "/", ROOT_ENDPOINT),
        (ROOT_ENDPOINT, ROOT_ENDPOINT),
        ("https://api.example.com", "https://api.example.com"),
        ("https://api.example.com/", "https://api.example.com"),
        ("", ""),
    ],
)
def test_normalize_openai_base_url(raw: str, expected: str) -> None:
    assert normalize_openai_base_url(raw) == expected


def test_normalize_openai_base_url_is_idempotent() -> None:
    once = normalize_openai_base_url(FULL_ENDPOINT)
    assert normalize_openai_base_url(once) == once


async def test_provider_requests_single_chat_completions_segment() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-6.3-astra",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIChat(
            api_key="sk-test-not-a-real-key",
            base_url=FULL_ENDPOINT,
            model="gpt-6.3-astra",
            max_retries=1,
            async_http_client=client,
        )
        assert provider._base_url == ROOT_ENDPOINT
        response = await provider.achat(
            [{"role": "user", "content": "who are you"}], stream=False
        )
    assert seen == [FULL_ENDPOINT]
    assert response.content == "ok"


@pytest.fixture()
def config_env(tmp_path, monkeypatch):
    home = tmp_path / "leapdata"
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(home))
    monkeypatch.setenv("LEAPFLOW_WORKSPACE_ROOT", str(tmp_path / "workspace"))
    (tmp_path / "workspace").mkdir()
    import leapflow.config as cfg

    previous = getattr(cfg, "_settings_instance", None)
    cfg._settings_instance = None
    try:
        settings = cfg.get_settings()
        yield cfg, settings, ConfigService(settings)
    finally:
        cfg._settings_instance = previous


def test_config_write_stores_canonical_base_url(config_env) -> None:
    _, _, service = config_env
    result = service.configure_llm(
        base_url=FULL_ENDPOINT,
        model="gpt-6.3-astra",
        api_key="sk-test-not-a-real-key",
    )
    assert result.ok and "llm.base_url" in result.changed_keys
    stored = yaml.safe_load(result.path.read_text())["llm"]
    assert stored["base_url"] == ROOT_ENDPOINT


def test_config_load_canonicalizes_existing_full_endpoint(config_env) -> None:
    cfg, settings, _ = config_env
    llm_config = settings.profile_layout.llm_config_path
    llm_config.parent.mkdir(parents=True, exist_ok=True)
    llm_config.write_text(
        yaml.safe_dump({"version": 1, "llm": {"base_url": FULL_ENDPOINT}}),
        encoding="utf-8",
    )
    cfg._settings_instance = None
    reloaded = cfg.get_settings()
    assert reloaded.llm_base_url == ROOT_ENDPOINT
