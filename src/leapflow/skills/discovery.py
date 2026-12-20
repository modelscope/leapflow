# Copyright (c) Alibaba, Inc. and its affiliates.
"""Skill discovery tools — exposed to LLM for progressive disclosure.

Provides four tool handlers registered into the unified tool system:
- skills_list:      Layer 1 — compact metadata listing with optional keyword filter
- skill_view:       Layer 2 — full SKILL.md content for a specific skill
- skill_list_files: Layer 3a — list support files in a skill directory
- skill_file_read:  Layer 3b — read individual support file from a skill directory

Module-level configuration pattern: call configure() at startup to inject
SkillIndex and SkillInjector instances without coupling to DI framework.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Module-level references (set by bootstrap via configure())
_skill_index: Optional[Any] = None
_skill_injector: Optional[Any] = None
_skill_registry: Optional[Any] = None
_skill_library: Optional[Any] = None
_skill_view_max_chars: int = 5000  # Configurable cap for skill_view content


def configure(index: Any, injector: Any, *, registry: Any = None, library: Any = None,
              skill_view_max_chars: int = 5000) -> None:
    """Configure module with SkillIndex and SkillInjector instances.

    Called once during CLI context initialization. Both arguments must
    implement the public APIs defined in leapflow.skills.index and
    leapflow.skills.injector respectively.
    """
    global _skill_index, _skill_injector, _skill_registry, _skill_library, _skill_view_max_chars
    _skill_index = index
    _skill_injector = injector
    _skill_registry = registry
    _skill_library = library
    _skill_view_max_chars = skill_view_max_chars
    logger.debug("skill_discovery.configured index=%s injector=%s registry=%s max_chars=%d", type(index).__name__, type(injector).__name__, type(registry).__name__ if registry else 'None', skill_view_max_chars)


# ------------------------------------------------------------------
# Tool handlers (conform to async handler(params: Dict) -> Dict protocol)
# ------------------------------------------------------------------


def _collect_skills(
    query: str = "", category_filter: str = "", source_filter: str = ""
) -> List[Dict[str, Any]]:
    """Enumerate skills from the SkillIndex plus the builtin registry, filtered.

    Shared by ``skills_list`` (the async LLM tool) and ``skill_inventory_summary``
    (sync self-introspection) so both report the exact same inventory.
    """
    skills: List[Dict[str, Any]] = []

    if _skill_index is not None:
        entries = _skill_index.get_entries(include_archived=True)
        if query:
            ql = query.lower()
            entries = [e for e in entries if ql in e.name.lower() or ql in e.description.lower()]
        if category_filter:
            cl = category_filter.lower()
            entries = [e for e in entries if e.category.lower() == cl]
        if source_filter:
            sl = source_filter.lower()
            entries = [e for e in entries if e.source.lower() == sl]
        skills.extend(
            {
                "name": e.name,
                "description": e.description,
                "tags": list(e.tags),
                "category": e.category,
                "source": e.source,
                "skill_id": e.skill_id,
                "revision": e.revision,
                "version": e.revision,
                "confidence": e.confidence,
                "requires_tools": list(e.requires_tools),
                "readiness": e.readiness_error or ("dependencies_declared" if e.dependencies_assessed else "unassessed"),
                "curation_state": e.curation_state,
                "maturity": _entry_maturity(e),
            }
            for e in entries
        )

    # Builtin Python-class skills from the registry (always available)
    if _skill_registry and hasattr(_skill_registry, "list_all"):
        for s in _skill_registry.list_all():
            reg_entry = {
                "name": s.name,
                "description": getattr(s, "description", s.name),
                "tags": [],
                "category": "builtin",
                "source": "builtin",
            }
            if query and query.lower() not in reg_entry["name"].lower() and query.lower() not in reg_entry["description"].lower():
                continue
            if source_filter and source_filter.lower() != "builtin":
                continue
            if category_filter and category_filter.lower() != "builtin":
                continue
            skills.append(reg_entry)

    return skills


def _entry_maturity(entry: Any) -> Dict[str, Any]:
    from leapflow.learning.skill_outcome import document_evidence_status

    try:
        content = (Path(entry.skill_dir) / "SKILL.md").read_bytes()
        return document_evidence_status(_skill_library, entry.skill_id, hashlib.sha256(content).hexdigest())
    except OSError:
        return {"tier": "UNASSESSED", "reason": "Document evidence is unavailable", "approval_exemption": False}


async def skills_list(params: Dict[str, Any]) -> Dict[str, Any]:
    """Layer 1: List available skills with compact metadata.

    Params:
        query (str, optional): Keyword filter applied to name and description.
        category (str, optional): Filter by category.
        source (str, optional): Filter by source ("learned"|"manual"|"hub").

    Returns dict with ok, count, skills[] fields.
    """
    if _skill_index is None:
        return {"ok": False, "error": "Skill index not initialized"}

    # Maturity replay hits durable outcome rows and skill files; keep it off
    # the event loop so status, RPC and audio capture stay responsive.
    skills = await asyncio.to_thread(
        _collect_skills,
        str(params.get("query", "")).strip(),
        str(params.get("category", "")).strip(),
        str(params.get("source", "")).strip(),
    )
    return {"ok": True, "count": len(skills), "skills": skills}


def skill_inventory_summary() -> Dict[str, Any]:
    """Compact, synchronous skills summary for self-introspection.

    Returns ``{available, count, by_source, by_category, names}``. Degrades to
    ``available=False`` when neither a skill index nor a builtin registry is
    wired, so the self_describe capabilities facet can report skills as a
    limitation rather than raising.
    """
    if _skill_index is None and _skill_registry is None:
        return {"available": False, "reason": "skill discovery not initialized"}
    from collections import Counter

    skills = _collect_skills()
    by_source = Counter(s["source"] for s in skills)
    by_category = Counter(s["category"] for s in skills if s.get("category"))
    return {
        "available": True,
        "count": len(skills),
        "by_source": dict(by_source),
        "by_category": dict(by_category),
        "names": sorted(s["name"] for s in skills),
    }


async def skill_view(params: Dict[str, Any]) -> Dict[str, Any]:
    """Layer 2: View full SKILL.md content for a specific skill.

    Params:
        name (str, required): Skill name to look up.

    Returns dict with ok, name, content, path fields.
    """
    if _skill_injector is None:
        return {"ok": False, "error": "Skill injector not initialized"}

    name = str(params.get("name", "")).strip()
    if not name:
        return {"ok": False, "error": "Skill name required"}

    skill_dir = _skill_injector.find_skill_dir(name)
    if skill_dir is None:
        return {"ok": False, "error": f"Skill '{name}' not found"}

    skill_md = skill_dir / "SKILL.md"
    if not skill_md.exists():
        return {"ok": False, "error": f"SKILL.md not found in {skill_dir}"}

    content = skill_md.read_text(encoding="utf-8", errors="replace")
    # Cap content to prevent oversized tool results (configurable)
    max_chars = _skill_view_max_chars
    truncated = len(content) > max_chars
    content_out = content[:max_chars]

    result: Dict[str, Any] = {
        "ok": True,
        "name": name,
        "content": content_out,
        "path": str(skill_dir),
    }
    from leapflow.learning.document import SkillDocParser, leapflow_metadata
    from leapflow.learning.skill_outcome import document_evidence_status

    metadata = leapflow_metadata(SkillDocParser().parse(content).metadata)
    result["revision"] = metadata.get("revision", 1)
    result["maturity"] = await asyncio.to_thread(
        document_evidence_status, _skill_library, str(metadata.get("skill_id", "")),
        hashlib.sha256(content.encode()).hexdigest())
    if truncated:
        result["truncated"] = True
        result["total_chars"] = len(content)

    return result


async def skill_activate(params: Dict[str, Any]) -> Dict[str, Any]:
    """Prepare a document in the calling task; never recursively execute an engine."""
    from leapflow.tools.execution_context import current_tool_context

    context = current_tool_context()
    if context is None or context.activate_skill is None:
        return {"ok": False, "error": "Skill activation requires an active caller task.",
                "side_effect_state": "none"}
    name = params.get("name")
    parameters = params.get("parameters", {})
    if not isinstance(name, str) or not name.strip() or not isinstance(parameters, dict):
        return {"ok": False, "error": "A skill name and parameter mapping are required.",
                "side_effect_state": "none"}
    return await context.activate_skill(name.strip(), str(params.get("instruction", "")), parameters=parameters)


def _validate_relative_path(file_path: str) -> Optional[str]:
    """Validate that *file_path* is relative and does not escape the skill dir.

    Returns an error message string if invalid, or ``None`` if safe.
    """
    if not file_path:
        return "file_path is required"
    # Reject absolute paths (Unix and Windows)
    if file_path.startswith("/") or file_path.startswith("\\"):
        return "Absolute paths are not allowed"
    # Reject any component that walks upward
    parts = PurePosixPath(file_path).parts
    if ".." in parts:
        return "Path traversal ('..') is not allowed"
    return None


async def skill_list_files(params: Dict[str, Any]) -> Dict[str, Any]:
    """Layer 3a: List support files available in a skill directory.

    Params:
        name (str, required): Skill name to look up.

    Returns dict with ok, name, files[] fields.
    """
    if _skill_injector is None:
        return {"ok": False, "error": "Skill injector not initialized"}

    name = str(params.get("name", "")).strip()
    if not name:
        return {"ok": False, "error": "Skill name required"}

    skill_dir = _skill_injector.find_skill_dir(name)
    if skill_dir is None:
        return {"ok": False, "error": f"Skill '{name}' not found"}

    files: List[str] = []
    skill_path = Path(skill_dir)
    for root, _dirs, filenames in os.walk(skill_path):
        root_path = Path(root)
        for fn in sorted(filenames):
            rel = (root_path / fn).relative_to(skill_path)
            files.append(str(rel))

    return {"ok": True, "name": name, "files": sorted(files), "path": str(skill_dir)}


async def skill_file_read(params: Dict[str, Any]) -> Dict[str, Any]:
    """Layer 3b: Read an individual support file from a skill directory.

    Params:
        name (str, required): Skill name to look up.
        file_path (str, required): Relative path within the skill directory.

    Returns dict with ok, name, file_path, content, path fields.
    """
    if _skill_injector is None:
        return {"ok": False, "error": "Skill injector not initialized"}

    name = str(params.get("name", "")).strip()
    if not name:
        return {"ok": False, "error": "Skill name required"}

    file_path = str(params.get("file_path", "")).strip()
    path_err = _validate_relative_path(file_path)
    if path_err:
        return {"ok": False, "error": path_err}

    skill_dir = _skill_injector.find_skill_dir(name)
    if skill_dir is None:
        return {"ok": False, "error": f"Skill '{name}' not found"}

    skill_root = Path(skill_dir).resolve()
    target = (skill_root / file_path).resolve()
    try:
        target.relative_to(skill_root)
    except ValueError:
        return {"ok": False, "error": "Path escapes skill directory"}

    if not target.is_file():
        return {"ok": False, "error": f"File '{file_path}' not found in skill '{name}'"}

    try:
        content = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"ok": False, "error": f"Failed to read file: {exc}"}

    max_chars = _skill_view_max_chars
    truncated = len(content) > max_chars
    content_out = content[:max_chars]

    result: Dict[str, Any] = {
        "ok": True,
        "name": name,
        "file_path": file_path,
        "content": content_out,
        "path": str(target),
    }
    if truncated:
        result["truncated"] = True
        result["total_chars"] = len(content)

    return result
