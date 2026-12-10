# Copyright (c) Alibaba, Inc. and its affiliates.
"""Config-driven token cost calculator.

Computes dollar cost from token usage and a pricing overlay loaded through the
layered config system.  Pricing is keyed by exact model name or model family
prefix; resolution tries exact match first, then longest-prefix match.

Design:
- Frozen/stateless helper — no side effects, no network, no caching.
- Graceful degradation: missing pricing → cost unknown (None), never crash.
- Cold-path only: called once per turn summary, not per token.
"""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelPricing:
    """Resolved pricing for one model (per million tokens)."""

    input_per_mtok: float
    output_per_mtok: float
    cached_input_ratio: Optional[float] = None
    cached_input_per_mtok: Optional[float] = None
    cache_creation_per_mtok: Optional[float] = None

    def validate(self) -> bool:
        """Return True if all values are non-negative."""
        return (
            all(math.isfinite(value) and value >= 0 for value in (self.input_per_mtok, self.output_per_mtok))
            and (self.cached_input_ratio is None or 0.0 <= self.cached_input_ratio <= 1.0)
            and all(value is None or math.isfinite(value) and value >= 0
                    for value in (self.cached_input_per_mtok, self.cache_creation_per_mtok))
        )


@dataclass(frozen=True)
class CostResult:
    """Immutable cost computation result."""

    dollar_cost: Optional[float] = None
    input_cost: Optional[float] = None
    output_cost: Optional[float] = None
    cached_input_cost: Optional[float] = None
    cache_creation_cost: Optional[float] = None
    model: str = ""
    pricing_source: str = ""  # "exact", "prefix", or "" if unknown

    @property
    def known(self) -> bool:
        """Whether pricing was resolved and cost is available."""
        return self.dollar_cost is not None


def resolve_pricing(
    model: str,
    pricing_config: Dict[str, Any],
) -> Optional[ModelPricing]:
    """Resolve pricing for a model from the config overlay.

    Resolution order:
    1. Exact model name match (case-insensitive).
    2. Longest prefix match among config keys (e.g. "deepseek" matches
       "deepseek-chat", "deepseek-reasoner").

    Returns None when no pricing entry matches (graceful degradation).
    """
    if not model or not pricing_config:
        return None

    model_lower = model.lower()

    # 1. Exact match
    for key, entry in pricing_config.items():
        if key.lower() == model_lower:
            return _parse_entry(entry)

    # 2. Longest prefix match
    best_key: Optional[str] = None
    best_len: int = 0
    for key in pricing_config:
        key_lower = key.lower()
        if model_lower.startswith(key_lower) and len(key_lower) > best_len:
            best_key = key
            best_len = len(key_lower)

    if best_key is not None:
        return _parse_entry(pricing_config[best_key])

    # 3. Regex match against config keys that look like patterns
    for key, entry in pricing_config.items():
        try:
            if re.search(key, model_lower):
                return _parse_entry(entry)
        except re.error:
            continue

    return None


def compute_cost(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    model: str,
    pricing_config: Dict[str, Any],
    cache_creation_tokens: int = 0,
) -> CostResult:
    """Compute dollar cost for a turn's token usage.

    Pricing handles cached tokens correctly:
    - ``miss_tokens = prompt_tokens - cached_tokens`` charged at full input rate.
    - ``cached_tokens`` charged at ``input_rate * cached_input_ratio``.
    - ``completion_tokens`` charged at the output rate.

    Returns a CostResult with ``dollar_cost=None`` when pricing is unavailable.
    """
    pricing = resolve_pricing(model, pricing_config)
    if pricing is None or not pricing.validate():
        return CostResult(model=model)

    cached = max(0, min(prompt_tokens, cached_tokens))
    created = max(0, min(prompt_tokens - cached, cache_creation_tokens))
    miss_tokens = max(0, prompt_tokens - cached - created)
    read_rate = pricing.cached_input_per_mtok
    if read_rate is None and pricing.cached_input_ratio is not None:
        read_rate = pricing.input_per_mtok * pricing.cached_input_ratio
    if cached and read_rate is None or created and pricing.cache_creation_per_mtok is None:
        return CostResult(model=model)  # Undeclared cache prices are unknown, never discounts.
    input_cost = (miss_tokens / 1_000_000) * pricing.input_per_mtok
    cached_input_cost = (cached / 1_000_000) * (read_rate or 0)
    cache_creation_cost = (created / 1_000_000) * (pricing.cache_creation_per_mtok or 0)
    output_cost = (completion_tokens / 1_000_000) * pricing.output_per_mtok

    total = round(input_cost + cached_input_cost + cache_creation_cost + output_cost, 6)

    # Determine pricing source for diagnostics
    source = ""
    model_lower = model.lower()
    for key in pricing_config:
        if key.lower() == model_lower:
            source = "exact"
            break
    if not source:
        source = "prefix"

    return CostResult(
        dollar_cost=total,
        input_cost=round(input_cost, 6),
        output_cost=round(output_cost, 6),
        cached_input_cost=round(cached_input_cost, 6),
        cache_creation_cost=round(cache_creation_cost, 6),
        model=model,
        pricing_source=source,
    )


def compute_attempt_cost(attempts: Any, pricing_config: Dict[str, Any]) -> CostResult:
    """Account all unique primary, failed, specialist and summarizer attempts once."""
    from leapflow.llm.services.telemetry import normalize_usage

    results: list[CostResult] = []
    seen: set[str] = set()
    for attempt in attempts:
        if attempt.attempt_id in seen:
            continue
        seen.add(attempt.attempt_id)
        usage = normalize_usage(json.loads(attempt.usage_json))
        if not all(type(usage.get(key)) is int for key in ("prompt_tokens", "completion_tokens")):
            return CostResult(pricing_source="attempts")
        scoped = pricing_config.get(attempt.provider, pricing_config)
        if not isinstance(scoped, dict) or "input_per_mtok" in scoped:
            scoped = pricing_config
        result = compute_cost(prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
            cached_tokens=usage.get("cached_tokens", 0), cache_creation_tokens=usage.get("cache_creation_input_tokens", 0),
            model=attempt.model, pricing_config=scoped)
        if not result.known:
            return CostResult(pricing_source="attempts")
        results.append(result)
    if not results:
        return CostResult(pricing_source="attempts")
    totals = {key: round(sum(getattr(result, key) or 0 for result in results), 6) for key in (
        "dollar_cost", "input_cost", "output_cost", "cached_input_cost", "cache_creation_cost")}
    return CostResult(**totals, pricing_source="attempts")


def format_cost(cost: Optional[float]) -> str:
    """Human-readable cost string: '$0.0042' or 'unknown'."""
    if cost is None:
        return "unknown"
    if cost < 0.01:
        return f"${cost:.4f}"
    return f"${cost:.2f}"


def _parse_entry(entry: Any) -> Optional[ModelPricing]:
    """Parse a pricing config entry into a ModelPricing, or None on error."""
    if isinstance(entry, dict):
        try:
            return ModelPricing(
                input_per_mtok=float(entry["input_per_mtok"]),
                output_per_mtok=float(entry["output_per_mtok"]),
                cached_input_ratio=float(entry["cached_input_ratio"]) if "cached_input_ratio" in entry else None,
                cached_input_per_mtok=float(entry["cached_input_per_mtok"]) if "cached_input_per_mtok" in entry else None,
                cache_creation_per_mtok=float(entry["cache_creation_per_mtok"]) if "cache_creation_per_mtok" in entry else None,
            )
        except (KeyError, TypeError, ValueError):
            logger.debug("Invalid pricing entry: %s", entry)
            return None
    return None


__all__ = [
    "CostResult",
    "ModelPricing",
    "compute_cost",
    "compute_attempt_cost",
    "format_cost",
    "resolve_pricing",
]
