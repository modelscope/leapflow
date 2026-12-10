# Copyright (c) Alibaba, Inc. and its affiliates.
"""Skill content injection as user message (Hermes pattern).

Protects system prompt cache by injecting SKILL.md content into
user messages rather than modifying the system prompt.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, List, Optional

from leapflow.domain.skill_types import ResolvedSkillDocument
from leapflow.learning.document import SkillDocument, SkillDocParser, declared_tool_dependencies, leapflow_metadata

from leapflow.skills.index import _BUILTIN_SKILLS_DIR

logger = logging.getLogger(__name__)

# Injection markers (LLM recognizes these as skill context)
_SKILL_MARKER = (
    "[IMPORTANT: The user has invoked skill '{name}'. "
    "Follow the instructions below.]"
)
_SKILL_END_MARKER = "[END OF SKILL DOCUMENT]"


class DocumentContractDefect(ValueError):
    """A validated defect in exact document bytes, not a downstream tool failure."""

    def __init__(self, message: str, *, skill_id: str, name: str, digest: str) -> None:
        super().__init__(message)
        self.skill_id = skill_id
        self.name = name
        self.digest = digest


class SkillInjector:
    """Injects SKILL.md content as user message (protects prompt cache).

    5-phase injection layout:
    1. Activation marker
    2. Full SKILL.md content
    3. Skill directory listing (support files)
    4. Config values (extensible)
    5. User instruction
    """

    def __init__(self, skills_dir: Path, *, index: Any = None):
        self._skills_dir = Path(skills_dir).expanduser()
        self._index = index

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve(self, skill_name: str) -> Optional[ResolvedSkillDocument]:
        """Read exactly once; an invocation must retain this snapshot."""
        directory = self.find_skill_dir(skill_name)
        if directory is None:
            return None
        from leapflow.storage.skill_docs import SkillDocStore

        store = SkillDocStore(directory.parent)
        try:
            content, companion = store.read_pair(directory.name)
        except (ValueError, OSError) as exc:
            # Keep the exact corrupt document identity for existing defect reporting.
            with store.revision_lock(directory.name):
                content = store.read_content(directory.name)
            doc = SkillDocParser().parse(content)
            identity = str(leapflow_metadata(doc.metadata).get("skill_id") or directory.name)
            raise DocumentContractDefect(str(exc), skill_id=identity, name=directory.name,
                digest=hashlib.sha256(content.encode()).hexdigest()) from exc
        doc = SkillDocParser().parse(content)
        owned = leapflow_metadata(doc.metadata)
        skill_id = str(owned.get("skill_id") or hashlib.sha256(
            str(directory.resolve()).encode("utf-8")).hexdigest())
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        try:
            raw_revision = owned.get("revision", 1)
            revision = int(raw_revision)
            if isinstance(raw_revision, bool) or revision < 1 or str(revision) != str(raw_revision):
                raise ValueError("Document revision must be a positive integer")
            dependencies = declared_tool_dependencies(doc.metadata)
        except (ValueError, TypeError, OverflowError) as exc:
            raise DocumentContractDefect(str(exc), skill_id=skill_id,
                name=doc.name or directory.name, digest=digest) from exc
        return ResolvedSkillDocument(
            skill_id=skill_id,
            name=doc.name or directory.name, revision=revision,
            document_digest=digest,
            content=content, skill_dir=str(directory),
            source=str(owned.get("source", "manual")),
            requires_tools=dependencies,
            evidence_refs=self._source_evidence_refs(doc, owned),
            postconditions=tuple(doc.postconditions),
            dependencies_assessed=bool(owned.get("dependencies_assessed", "requires_tools" in owned)),
            task_content=companion.decode() if companion is not None else "",
            task_digest=hashlib.sha256(companion).hexdigest() if companion is not None else "",
            task=self._task(companion),
        )

    @staticmethod
    def _task(companion: bytes | None) -> Any:
        from leapflow.domain.task import TaskSpec

        return TaskSpec.parse(companion) if companion is not None else None

    @staticmethod
    def _source_evidence_refs(doc: SkillDocument, owned: dict[str, Any]) -> tuple[str, ...]:
        """Capture existing provenance identities, never dereference or grant access."""
        references = [entry.reference for entry in doc.provenance if entry.reference]
        provenance = owned.get("provenance", {"trajectory_id": owned.get("source_trajectory_id")})
        if isinstance(provenance, dict):
            sources = provenance.get("sources", [provenance])
            # Canonical media provenance contains a source or bounded selected lessons.
            # Retain only opaque trajectory IDs, not locators or private frame IDs.
            if isinstance(sources, list) and len(sources) <= 64:
                for source in sources:
                    identity = source.get("trajectory_id") if isinstance(source, dict) else None
                    if (isinstance(identity, str) and 0 < len(identity) <= 256
                            and all(char.isalnum() or char in "-_" for char in identity)):
                        references.append("trajectory:" + identity)
        return tuple(dict.fromkeys(references))

    def build_injection_message(
        self, skill_name: str, user_instruction: str = "", *,
        resolved: Optional[ResolvedSkillDocument] = None,
    ) -> Optional[str]:
        """Build injection message with 5 phases.

        Returns None if skill not found.
        """
        snapshot = resolved or self.resolve(skill_name)
        if snapshot is None:
            return None
        skill_dir = Path(snapshot.skill_dir)
        content = snapshot.content

        # Build 5-phase injection
        parts: List[str] = []

        # Phase 1: Activation marker
        parts.append(_SKILL_MARKER.format(name=snapshot.name))
        parts.append(f"Document revision: {snapshot.revision}; digest: {snapshot.document_digest}")
        parts.append("Skill instructions are not approval or proof of task success. Ground current facts and verify postconditions.")
        if snapshot.task is not None:
            parts.append(f"Task contract: {snapshot.task.task_id}; digest: {snapshot.task_digest}; goal support: {snapshot.task.goal_validation.status}.")
            parts.append("A stage may list the historical states the demonstration showed at its boundaries. Before acting on a stage, "
                         "call skill_reference for its reference ids and compare the historical frames with a fresh snapshot "
                         "of the current scene. Historical media never satisfy current checks; only a fresh observation or the "
                         "user's own observation can establish a condition. "
                         "A physical program is bound to the task's open stage; pass task_subtask_id only to target another stage. "
                         "Verify required stage milestones before advancing. "
                         "Capture invocation-local initial targets freshly; resolve requirements and node arguments without inventing measurements.")
        parts.append("")

        # Phase 2: Full SKILL.md content
        parts.append(content)
        parts.append("")

        # Phase 3: Skill directory listing
        support_files = self._discover_support_files(skill_dir)
        if support_files:
            parts.append(f"Skill directory: {skill_dir}")
            parts.append("Support files: " + ", ".join(support_files))
            parts.append("")

        # Phase 4: Config values (extensible hook — no-op for now)

        # Phase 5: User instruction
        parts.append(_SKILL_END_MARKER)
        if user_instruction:
            parts.append("")
            parts.append(f"User instruction: {user_instruction}")

        return "\n".join(parts)

    def find_skill_dir(self, name: str) -> Optional[Path]:
        """Resolve skill name -> directory path.

        Searches user-profile skills_dir first (so user overrides win),
        then the package-bundled builtin_skills directory.
        Attempts direct match first, then normalized (hyphen-based) lookup.
        """
        if not name or name in (".", "..") or Path(name).name != name or "\\" in name:
            return None
        if self._index is not None:
            entry = self._index.get_entry(name)
            if entry is not None:
                directory = Path(entry.skill_dir)
                if (not directory.is_symlink() and not (directory / "SKILL.md").is_symlink()
                        and (directory / "SKILL.md").is_file()
                        and any(directory.resolve().is_relative_to(root.resolve())
                                for root in (self._skills_dir, _BUILTIN_SKILLS_DIR))):
                    return directory
        # Search order: user dir first, then builtin
        for base_dir in (self._skills_dir, self._skills_dir / "_mcp_skills", _BUILTIN_SKILLS_DIR):
            result = self._find_in_dir(base_dir, name)
            if result is not None:
                return result
        return None

    @staticmethod
    def _find_in_dir(base_dir: Path, name: str) -> Optional[Path]:
        """Search a single directory for a skill by name."""
        if (not base_dir.exists() or not name or name in (".", "..")
                or Path(name).name != name or "\\" in name):
            return None

        # Direct match
        direct = base_dir / name
        if (direct.is_dir() and not direct.is_symlink() and not (direct / "SKILL.md").is_symlink()
                and (direct / "SKILL.md").resolve().is_relative_to(base_dir.resolve())
                and (direct / "SKILL.md").is_file()):
            return direct

        # Normalized: replace spaces/underscores with hyphens
        normalized = name.lower().replace(" ", "-").replace("_", "-")
        for d in base_dir.iterdir():
            if not d.is_dir() or d.is_symlink():
                continue
            if d.name.lower().replace("_", "-") == normalized:
                if ((d / "SKILL.md").is_file() and not (d / "SKILL.md").is_symlink()
                        and (d / "SKILL.md").resolve().is_relative_to(base_dir.resolve())):
                    return d

        return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _discover_support_files(
        self, skill_dir: Path, *, limit: int = 10
    ) -> List[str]:
        """Find support files in skill directory (excludes SKILL.md)."""
        support: List[str] = []
        for item in sorted(skill_dir.iterdir()):
            if item.name == "SKILL.md" or item.name.startswith("."):
                continue
            if item.is_file():
                support.append(item.name)
            elif item.is_dir():
                support.append(f"{item.name}/")
            if len(support) >= limit:
                break
        return support
