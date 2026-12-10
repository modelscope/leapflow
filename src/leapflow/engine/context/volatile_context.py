# Copyright (c) Alibaba, Inc. and its affiliates.
"""Extension contract for dynamic prompt context providers."""

from __future__ import annotations

import logging
from typing import Any, Mapping, Protocol, runtime_checkable

from leapflow.engine.context.context_disclosure import DisclosureLevel, PromptAssemblyPlan, build_capability_manifests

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
class TaskScopedVolatileContextProvider(Protocol):
    """Optional declared-resource projection, including relevant CORE conditions."""

    def supports_task_scope(self, *, resource_ids: tuple[str, ...] = (),
                            workcells: tuple[str, ...] = (), entities: tuple[str, ...] = ()) -> bool: ...

    def render_task_context(self, *, session_id: str, disclosure_level: str,
                            resource_ids: tuple[str, ...] = (), workcells: tuple[str, ...] = (),
                            entities: tuple[str, ...] = ()) -> str: ...


def render_provider_context(providers: Mapping[str, Any], plan: PromptAssemblyPlan, *,
                            session_id: str, scope: Mapping[str, tuple[str, ...]]) -> str:
    """Use declared capability/resource matching without enlarging a frozen tool catalog."""
    disclosed = {manifest.category for manifest in build_capability_manifests(plan.tool_definitions)
                 if manifest.category}
    sections = []
    for provider_id in sorted(providers):
        provider = providers[provider_id]
        categories = frozenset(getattr(provider, "categories", ()) or ())
        try:
            scoped = isinstance(provider, TaskScopedVolatileContextProvider)
            active = scoped and any(scope.values()) and provider.supports_task_scope(**scope)
            if not active and (plan.level == DisclosureLevel.CORE or (plan.level != DisclosureLevel.FULL
                    and categories.isdisjoint(disclosed))):
                continue
            kwargs = {"session_id": session_id, "disclosure_level": plan.level.value}
            section = provider.render_task_context(**kwargs, **scope) if scoped else provider.render_volatile_context(**kwargs)
            if isinstance(section, str) and section.strip():
                sections.append(section.strip())
        except Exception:  # noqa: BLE001 - auxiliary dynamic context is never a turn gate
            logger.debug("volatile context provider %s failed", provider_id, exc_info=True)
    return "\n\n".join(sections)


__all__ = ["VolatileContextProvider", "TaskScopedVolatileContextProvider", "render_provider_context"]
