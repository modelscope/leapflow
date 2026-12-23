# Copyright (c) Alibaba, Inc. and its affiliates.
"""Canonicalization of OpenAI-compatible base URLs."""

from __future__ import annotations

_CHAT_COMPLETIONS_PATH = "/chat/completions"


def normalize_openai_base_url(base_url: str) -> str:
    """Return the API root an OpenAI-compatible SDK client appends paths to.

    Operators commonly paste the full chat endpoint from a working ``curl`` call
    (``https://host/protocol/openai/v1/chat/completions``). The OpenAI SDK always
    appends ``/chat/completions`` to ``base_url``, so leaving that suffix in place
    yields a doubled path (``.../v1/chat/completions/chat/completions``) that
    gateways answer with 404 ``RESOURCE_NOT_FOUND``. Trailing slashes and trailing
    ``/chat/completions`` segments are stripped; root and versioned URLs
    (``https://host/v1``) are returned unchanged. The function is idempotent.
    """
    normalized = (base_url or "").strip().rstrip("/")
    while normalized.lower().endswith(_CHAT_COMPLETIONS_PATH):
        normalized = normalized[: -len(_CHAT_COMPLETIONS_PATH)].rstrip("/")
    return normalized
