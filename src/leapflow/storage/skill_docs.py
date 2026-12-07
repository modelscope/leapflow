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
from leapflow.learning.task_artifact import project_task, validate_pair
from leapflow.domain.task import TASK_FILENAME, TaskSpec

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
        existed = folder.exists()
        folder.mkdir(parents=True, exist_ok=True)
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        except BaseException:
            # A refused first publication leaves no empty skill behind for discovery to trip on.
            if not existed and folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
            raise
        finally:
            os.close(fd)

    def read_content(self, name: str) -> str:
        """Read exact document bytes for revision identity, refusing symlinks."""
        path = self._folder(name) / _SKILL_FILENAME
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            return handle.read()

    def read_pair_unlocked(self, name: str) -> tuple[str, bytes | None]:
        """Caller holds the revision lock; exact bytes, no symlink dereference."""
        content = self.read_content(name)
        doc = self._parser.parse(content)
        companion = None
        if "task_contract" in leapflow_metadata(doc.metadata):
            path = self._folder(name) / TASK_FILENAME
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
                with os.fdopen(fd, "rb") as handle:
                    companion = handle.read(131073)
            except OSError as exc:
                raise ValueError("Declared task companion unavailable; restore the owned pair") from exc
        try:
            validate_pair(doc, companion)
        except ValueError as exc:
            # The companion is the reviewed contract. A Markdown that only lags its projection (an older
            # renderer, or an edit no review accepted) is re-rendered from that contract under the lock,
            # so every reader sees one content and a published skill is never a dead end.
            if "differs from validated task projection" not in str(exc):
                raise
            content = self._renderer.render(project_task(doc, TaskSpec.parse(companion)))
            logger.warning("doc_store.rerendered name=%s: Markdown differed from its task companion", name)
            self._publish_content(name, content)
        return content, companion

    def read_pair(self, name: str) -> tuple[str, bytes | None]:
        with self.revision_lock(name):
            return self.read_pair_unlocked(name)

    def _publish_pair(self, name: str, content: str, companion: bytes | None, *, overwrite: bool = True) -> Path:
        """Recoverable publication: companion first, Markdown commit marker last."""
        validate_pair(self._parser.parse(content), companion)
        if companion is not None:
            self._publish_content(name, companion.decode("utf-8"), filename=TASK_FILENAME)
        return self._publish_content(name, content, overwrite=overwrite)

    def _publish_content(self, name: str, content: str, *, overwrite: bool = True,
                         filename: str = _SKILL_FILENAME) -> Path:
        """Publish exact bytes while the caller holds ``revision_lock``."""
        folder = self._folder(name)
        if filename not in (_SKILL_FILENAME, TASK_FILENAME):
            raise ValueError("Unsupported canonical artifact")
        skill_file = folder / filename
        temporary = folder / f".{filename}.{uuid.uuid4().hex}.tmp"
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
             overwrite: bool = True, task_content: bytes | None = None) -> Path:
        """Atomically publish a document; imports never replace an existing revision."""
        with self.revision_lock(doc.name):
            folder = self._folder(doc.name)
            previous = self._parser.parse(self.read_content(doc.name)) if self.exists(doc.name) else None
            owned = leapflow_metadata(doc.metadata)
            old_owned = leapflow_metadata(previous.metadata) if previous else {}
            doc.metadata = canonical_metadata(
                doc.metadata,
                skill_id=(old_owned.get("skill_id") if overwrite else None) or owned.get("skill_id") or uuid.uuid4().hex,
            )
            content = self._renderer.render(doc)
            validate_pair(doc, task_content)
            if previous is not None and not overwrite:
                if self.read_content(doc.name) == content:
                    # Exact auxiliary retries finish before the canonical commit marker.
                    if bundle is not None:
                        self._bundle_writer.write_bundle(folder, bundle, create_only=True)
                    self._publish_pair(doc.name, content, task_content)
                    return folder
                raise FileExistsError("A different skill already has this name; select it for evidence review or choose a new name")
            if previous is not None and self.revisions is not None and self.read_content(doc.name) != content:
                raise ValueError("Existing documents require an explicitly accepted revision; use skill suggestions")
            if bundle is not None:
                self._bundle_writer.write_bundle(folder, bundle, create_only=not overwrite or previous is not None)
            self._publish_pair(doc.name, content, task_content, overwrite=overwrite)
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
        content, _ = self.read_pair(name)
        return self._parser.parse(content)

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
