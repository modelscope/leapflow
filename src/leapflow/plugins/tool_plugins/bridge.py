# Copyright (c) Alibaba, Inc. and its affiliates.
"""Bridge plugin — tool search and describe meta-tools.

These meta-tools let the LLM discover and inspect registered tools at runtime
via BM25-based search, without DisclosurePlanner reading user free-form text.
Both tools are read-only, low-cost, and available at PCD CORE level.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List, Optional

from leapflow.plugins.protocol import ToolMetadata

logger = logging.getLogger(__name__)


class BridgePlugin:
    """Bridge tools for LLM-driven capability discovery.

    Provides ``tool_search`` (BM25 search) and ``tool_describe`` (full schema
    inspection) as meta-tools the LLM can call to find and understand available
    tools.  The BM25 index is rebuilt lazily when the catalog changes.
    """

    def __init__(self) -> None:
        self._capability_catalog_provider: Optional[Callable[[], List[Dict[str, Any]]]] = None
        self._index: Any = None  # lazy ToolSearchIndex
        self._index_hash: int = 0

    @property
    def plugin_id(self) -> str:
        return "bridge"

    @property
    def category(self) -> str:
        return "bridge"

    @property
    def dependencies(self) -> list[str]:
        return ["capability_catalog_provider"]

    def bind_runtime(self, **deps: Any) -> None:
        if "capability_catalog_provider" in deps:
            self._capability_catalog_provider = deps["capability_catalog_provider"]

    # ── Internal helpers ──

    def _capability_catalog(self) -> List[Dict[str, Any]]:
        """Resolve the owning frame snapshot before the live discovery fallback."""
        from leapflow.tools.execution_context import current_tool_context

        context = current_tool_context()
        if context is not None and context.capability_catalog is not None:
            return context.capability_catalog()
        if self._capability_catalog_provider is not None:
            try:
                catalog = self._capability_catalog_provider()
            except (RuntimeError, ValueError, TypeError):
                catalog = None
            if catalog:
                return list(catalog)
        from leapflow.plugins import get_registry

        return get_registry().tool_definitions

    def _ensure_index(self) -> Any:
        """Lazily build / rebuild the search index when the catalog changes."""
        from leapflow.engine.tools.tool_search import (
            ToolSearchIndex,
            entries_from_tool_definitions,
        )

        catalog = self._capability_catalog()
        current_hash = hash(json.dumps(catalog, sort_keys=True, default=str))
        if self._index is None or current_hash != self._index_hash:
            entries = entries_from_tool_definitions(catalog)
            idx = ToolSearchIndex()
            idx.rebuild(entries)
            self._index = idx
            self._index_hash = current_hash
        return self._index

    # ── Handlers ──

    async def _tool_search_handler(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Search registered tools by BM25 relevance."""
        query = str(params.get("query") or "").strip()
        if not query:
            return {"ok": False, "error": "query is required"}
        max_results = int(params.get("max_results", 10))
        max_results = max(1, min(max_results, 30))

        try:
            index = self._ensure_index()
            results = index.search(query, max_results=max_results)
        except Exception as exc:
            logger.warning("tool_search index error: %s", exc, exc_info=True)
            return {"ok": False, "error": f"Search index error: {exc}"}

        return {
            "ok": True,
            "query": query,
            "results": results,
            "count": len(results),
            "hint": (
                "Use tool_describe(tool_name=...) to see the full schema "
                "of any result."
            ),
        }

    async def _tool_describe_handler(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Describe a single tool's full schema."""
        tool_name = str(params.get("tool_name") or "").strip()
        if not tool_name:
            return {"ok": False, "error": "tool_name is required"}

        catalog = self._capability_catalog()
        entry_lookups = []
        for td in catalog:
            func = td.get("function", {})
            name = str(func.get("name") or td.get("name") or "")
            metadata = func.get("x_leapflow") or td.get("x_leapflow") or {}
            if name == tool_name:
                observations = []
                if params.get("include_observations") is True:
                    from leapflow.tools.execution_context import current_tool_context

                    context = current_tool_context()
                    reader = context.capability_knowledge if context is not None else None
                    capabilities = list(metadata.get("provides_capabilities", ()))
                    if reader is not None:
                        observations = reader([name, *capabilities])
                return {
                    **({"observations": observations} if params.get("include_observations") is True else {}),
                    "ok": True,
                    "activate_tools": [name],
                    "tool": {
                        "name": name,
                        "description": func.get("description", ""),
                        "parameters": func.get("parameters", {}),
                        "x_leapflow": (
                            func.get("x_leapflow")
                            or td.get("x_leapflow")
                            or {}
                        ),
                    },
                }
            # A catalog can disclose schemas for entries that are not host tools.
            # Mention only lookups declared on this caller's visible tools.
            lookup = metadata.get("catalog_entry_lookup")
            if name and isinstance(lookup, dict):
                parameter, kind = lookup.get("id_parameter"), lookup.get("kind")
                if isinstance(parameter, str) and parameter and isinstance(kind, str) and kind:
                    arguments = json.dumps({parameter: tool_name}, ensure_ascii=False)
                    entry_lookups.append(f"If this is a {kind}, use {name} with {arguments}.")
        result: Dict[str, Any] = {
            "ok": False,
            "error": f"Tool '{tool_name}' not found in the registry.",
        }
        if entry_lookups:
            result["recovery_hint"] = (
                "tool_describe accepts registered tool names, not IDs listed inside another tool's catalog. "
                + " ".join(entry_lookups)
                + " If the lookup tool is not yet callable, describe that tool by name first."
            )
        return result

    # ── Tool metadata ──

    @property
    def tools(self) -> list[ToolMetadata]:
        return [
            ToolMetadata(
                name="tool_search",
                description=(
                    "Search all registered tools by keyword relevance. Returns a "
                    "ranked list of matching tools with name, category, and summary. "
                    "Use this when you need a tool but are unsure of its exact name "
                    "or category."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "Free-text search query describing the capability "
                                "needed."
                            ),
                        },
                        "max_results": {
                            "type": "integer",
                            "description": (
                                "Maximum results to return (default 10, max 30)."
                            ),
                        },
                    },
                    "required": ["query"],
                },
                handler=self._tool_search_handler,
                x_leapflow={
                    "disclosure": "bootstrap",
                    "category": "bridge",
                    "risk_level": "read_only",
                    "schema_cost": "low",
                    "summary": "BM25 search over the tool registry by keyword.",
                    "requires_approval": False,
                },
                provides_capabilities=("bridge.tool_search",),
            ),
            ToolMetadata(
                name="tool_describe",
                description=(
                    "Get the full callable schema of a single tool by exact name. "
                    "Returns the tool's description, parameters, and metadata. "
                    "Activates exactly this schema for the current turn. Known names "
                    "can be described directly; use tool_search only when the name is unknown."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "tool_name": {
                            "type": "string",
                            "description": "Exact tool name to describe.",
                        },
                        "include_observations": {
                            "type": "boolean",
                            "description": "Retrieve scoped historical capability observations for this exact tool (default false).",
                        },
                    },
                    "required": ["tool_name"],
                },
                handler=self._tool_describe_handler,
                x_leapflow={
                    "disclosure": "bootstrap",
                    "category": "bridge",
                    "risk_level": "read_only",
                    "schema_cost": "low",
                    "summary": "Inspect the full schema of a registered tool.",
                    "requires_approval": False,
                },
                provides_capabilities=("bridge.tool_describe",),
            ),
        ]


# Module-level instance for plugin discovery
plugin = BridgePlugin()
