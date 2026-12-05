# Copyright (c) Alibaba, Inc. and its affiliates.
"""Filesystem-based Skill Document store.

Manages skill-name/SKILL.md folders. Documents are discovered by SkillIndex
and activated through SkillInjector in the public unified engine path; this
store never constructs an executor or claims text-only execution succeeded.
"""

from __future__ import annotations

import logging
import os
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, List, Optional

from leapflow.learning.document import (
    SkillDocParser, SkillDocRenderer, SkillDocument, canonical_metadata, leapflow_metadata,
)
from leapflow.storage.bundle_writer import BundleContext, BundleFiles, BundleWriter

logger = logging.getLogger(__name__)

_SKILL_FILENAME = "SKILL.md"


class SkillDocStore:
    """CRUD for SKILL.md folders on the filesystem."""

    def __init__(self, skills_dir: Path) -> None:
        self._dir = skills_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self._renderer = SkillDocRenderer()
        self._parser = SkillDocParser()
        self._bundle_writer = BundleWriter()
        self.revisions: Any = None

    def bind_revisions(self, library: Any, artifacts: Any) -> None:
        """Compose accepted revision recovery with the existing profile stores."""
        from leapflow.learning.document_revision import DocumentRevisionService

        self.revisions = DocumentRevisionService(self, library, artifacts)

    @contextmanager
    def revision_lock(self, name: str) -> Iterator[None]:
        """Serialize publication and acceptance across threads and processes."""
        import fcntl

        folder = self._folder(name)
        folder.mkdir(parents=True, exist_ok=True)
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def read_content(self, name: str) -> str:
        """Read exact document bytes for revision identity, refusing symlinks."""
        path = self._folder(name) / _SKILL_FILENAME
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            return handle.read()

    def _publish_content(self, name: str, content: str, *, overwrite: bool = True) -> Path:
        """Publish exact bytes while the caller holds ``revision_lock``."""
        folder = self._folder(name)
        skill_file = folder / _SKILL_FILENAME
        temporary = folder / f".SKILL.{uuid.uuid4().hex}.tmp"
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            if overwrite:
                os.replace(temporary, skill_file)
            else:
                os.link(temporary, skill_file)
            directory = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)
        return folder

    def _folder(self, name: str) -> Path:
        """Confine all document operations to one non-symlink skill directory."""
        if not name or name in (".", "..") or Path(name).name != name or "\\" in name:
            raise ValueError("Skill name must be a single directory name")
        folder = self._dir / name
        if folder.is_symlink() or not folder.resolve().is_relative_to(self._dir.resolve()):
            raise ValueError("Skill directory escapes the document store")
        return folder

    @property
    def skills_dir(self) -> Path:
        return self._dir

    def save(self, doc: SkillDocument, *, bundle: Optional[BundleFiles] = None,
             overwrite: bool = True) -> Path:
        """Atomically publish a document; imports never replace an existing revision."""
        with self.revision_lock(doc.name):
            folder = self._folder(doc.name)
            previous = self.load(doc.name)
            owned = leapflow_metadata(doc.metadata)
            old_owned = leapflow_metadata(previous.metadata) if previous else {}
            doc.metadata = canonical_metadata(
                doc.metadata,
                skill_id=(old_owned.get("skill_id") if overwrite else None) or owned.get("skill_id") or uuid.uuid4().hex,
            )
            content = self._renderer.render(doc)
            if previous is not None and not overwrite:
                if self._renderer.render(previous) == content:
                    return folder
                raise FileExistsError("A different skill already has this name; select it for evidence review or choose a new name")
            if bundle is not None and not overwrite:
                raise ValueError("Create-only publication supports the canonical document, not a mutable bundle")
            if previous is not None and self.revisions is not None and self.read_content(doc.name) != content:
                raise ValueError("Existing documents require an explicitly accepted revision; use skill suggestions")
            if bundle is not None:
                self._bundle_writer.write_bundle(folder, bundle)
            self._publish_content(doc.name, content, overwrite=overwrite)
        logger.info("doc_store.saved name=%s", doc.name)
        return folder

    def load_bundle_context(self, name: str) -> BundleContext:
        """Scan a skill folder for auxiliary bundle files."""
        folder = self._folder(name)
        return BundleWriter.load_bundle_context(folder)

    def load(self, name: str) -> Optional[SkillDocument]:
        """Load a skill document by name."""
        skill_file = self._folder(name) / _SKILL_FILENAME
        if skill_file.is_symlink():
            raise ValueError("Skill document cannot be a symlink")
        if not skill_file.exists():
            return None
        return self._parser.parse(self.read_content(name))

    def load_all(self) -> List[SkillDocument]:
        """Load all valid skill documents from the store."""
        docs: List[SkillDocument] = []
        if not self._dir.exists():
            return docs
        for name in self.list_names():
            try:
                doc = self.load(name)
                if doc is not None and doc.name:
                    docs.append(doc)
            except (OSError, ValueError, TypeError) as exc:
                logger.debug("doc_store.load_failed folder=%s error=%s", name, exc)
        return docs

    def delete(self, name: str) -> bool:
        """Remove a skill folder. Returns True if it existed."""
        folder = self._folder(name)
        if not folder.exists():
            return False
        import shutil
        shutil.rmtree(folder)
        logger.info("doc_store.deleted name=%s", name)
        return True

    def list_names(self) -> List[str]:
        """List all skill names (folder names containing SKILL.md)."""
        names: List[str] = []
        if not self._dir.exists():
            return names
        for folder in sorted(self._dir.iterdir()):
            if (folder.is_dir() and not folder.is_symlink()
                    and not (folder / _SKILL_FILENAME).is_symlink()
                    and (folder / _SKILL_FILENAME).is_file()):
                names.append(folder.name)
        return names

    def exists(self, name: str) -> bool:
        path = self._folder(name) / _SKILL_FILENAME
        return not path.is_symlink() and path.is_file()

    def load_as_skill(self, name: str, llm: Any = None, **kwargs: Any) -> None:
        """Reject the retired registry-executor API with an actionable migration."""
        raise RuntimeError(f"Document '{name}' must be invoked through the unified engine (/{name}).")

    def load_all_as_skills(self, llm: Any = None, **kwargs: Any) -> None:
        """Document discovery belongs to SkillIndex, not executable registration."""
        raise RuntimeError("Use SkillIndex for document discovery and the unified engine for invocation.")
