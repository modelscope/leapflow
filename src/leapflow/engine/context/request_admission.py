# Copyright (c) Alibaba, Inc. and its affiliates.
"""Direct-call admission configuration; adapter preparation owns final wire shape."""
from __future__ import annotations

from typing import Any

from leapflow.llm.request_budget import RequestPreparer, admit_request


def request_options(engine: Any, provider: Any, messages: list[dict[str, Any]],
                    options: dict[str, Any]) -> dict[str, Any]:
    """Use live session capacity on every call, with an optional adapter contract."""
    options = dict(options)
    capacity = engine.active_context_length
    ratio = engine._settings.context_hard_limit_ratio
    if isinstance(provider, RequestPreparer):
        options.setdefault("_context_length", capacity)
        options.setdefault("_context_margin_ratio", ratio)
    else:
        # Legacy plugins stay direct. Their only available count is the common estimate.
        admit_request(messages, options, context_length=capacity,
                      output_tokens=int(options.get("max_tokens", 0)),
                      tokens_per_image=(engine._model_capabilities.image_token_estimate()
                                                              if engine._model_capabilities is not None else 1600),
                      margin_ratio=ratio)
    return options
