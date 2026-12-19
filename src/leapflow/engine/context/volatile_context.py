# Copyright (c) Alibaba, Inc. and its affiliates.
"""Extension contract for dynamic prompt context providers."""

from __future__ import annotations

import logging
from typing import Any, Mapping, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class VolatileContextProvider(Protocol):
    """Render bounded per-turn context outside the stable prompt prefix."""

    @property
    def provider_id(self) -> str:
        """Return a globally unique provider identifier."""
        ...

    @property
    def categories(self) -> frozenset[str]:
        """Return tool categories that make this provider relevant."""
        ...

    def render_volatile_context(
        self,
        *,
        session_id: str,
        disclosure_level: str,
    ) -> str:
        """Return bounded prompt text for the active session and PCD level."""
        ...


@runtime_checkable
class SessionObservationProvider(Protocol):
    """Request-bound admitted observations, not a new instruction or stable prefix."""

    def input_messages(self, *, session_id: str, supports_vision: bool) -> list[dict[str, Any]]: ...


def session_observation_messages(engine: Any) -> list[dict[str, Any]]:
    """Collect optional session inputs with zero I/O; ordinary providers are unchanged."""
    providers = {key: value for key, value in getattr(engine, "_volatile_context_providers", {}).items()
                 if isinstance(value, SessionObservationProvider)}
    if not providers:
        return []
    supports_vision = getattr(engine._settings, "llm_supports_vision", "auto") == "true"
    if getattr(engine._settings, "llm_supports_vision", "auto") == "auto":
        registry = getattr(engine, "_model_capabilities", None)
        model = getattr(getattr(engine, "_llm", None), "model", "") or engine._settings.llm_model
        if registry is not None:
            try:
                supports_vision = bool(registry.resolve(model).supports_vision)
            except Exception:
                logger.debug("Session image capability unavailable", exc_info=True)
    selected = engine._learning_bridge.primary_provider(engine._llm)
    capabilities = getattr(getattr(getattr(selected, "handle", None), "spec", None), "conversation", None)
    if capabilities is not None:
        supports_vision = capabilities.image_input
    result = []
    for key in sorted(providers):
        provider = providers[key]
        messages = provider.input_messages(session_id=str(engine._current_session_id or ""),
                                           supports_vision=supports_vision)
        if not isinstance(messages, list) or any(
                not isinstance(m, Mapping) or m.get("role") not in {"user", "system"} for m in messages):
            raise ValueError("Session observations require user/system messages from an admitted provider")
        result.extend({**message, "_volatile_context": True, "_session_observation": True} for message in messages)
    return result


def render_provider_context(providers: Mapping[str, Any], *, session_id: str, plan: Any) -> str:
    """Render only PCD-relevant plugin text; failure cannot become a turn gate."""
    from leapflow.engine.context.context_disclosure import DisclosureLevel, build_capability_manifests

    if plan.level == DisclosureLevel.CORE:
        return ""
    categories = {m.category for m in build_capability_manifests(plan.tool_definitions) if m.category}
    sections = []
    for key in sorted(providers):
        provider = providers[key]
        if plan.level != DisclosureLevel.FULL and frozenset(getattr(provider, "categories", ()) or ()).isdisjoint(categories):
            continue
        try:
            section = provider.render_volatile_context(session_id=session_id, disclosure_level=plan.level.value)
        except Exception:
            logger.debug("Volatile context provider %s failed", key, exc_info=True)
            continue
        if isinstance(section, str) and section.strip():
            sections.append(section.strip())
    return "\n\n".join(sections)


__all__ = ["SessionObservationProvider", "VolatileContextProvider", "session_observation_messages", "render_provider_context"]
