# Copyright (c) Alibaba, Inc. and its affiliates.
"""Bundle file I/O — writes auxiliary Knowledge Bundle artifacts alongside SKILL.md.

Each method creates parent directories as needed. All writes are idempotent.
"""

from __future__ import annotations

import logging
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass
class BundleFiles:
    """Auxiliary files to write alongside SKILL.md during save."""

    anchors: Optional[Dict[str, Any]] = None
    meta: Optional[Dict[str, Any]] = None
    recovery_scripts: Dict[str, str] = field(default_factory=dict)
    changelog_entries: List[str] = field(default_factory=list)
    trajectory_summaries: Dict[str, str] = field(default_factory=dict)


@dataclass
class BundleContext:
    """Read-back view of auxiliary bundle files in a skill folder."""

    folder_path: Path = field(default_factory=lambda: Path("."))
    anchors_yaml: str = ""
    meta_yaml: str = ""
    recovery_scripts: List[Path] = field(default_factory=list)
    verification_tests: List[Path] = field(default_factory=list)
    visual_templates: List[Path] = field(default_factory=list)
    has_bundle: bool = False


class BundleWriter:
    """Writes auxiliary Knowledge Bundle files into a skill folder."""

    def write_bundle(self, folder: Path, bundle: BundleFiles, *, create_only: bool = False) -> None:
        """Validate all names first; durable auxiliary writes precede the Markdown marker.

        This is recoverable create-only publication, not atomic multi-file replacement.
        Exact retries are idempotent; no bundle may replace either canonical artifact.
        """
        files: dict[Path, str] = {}
        if bundle.anchors is not None:
            files[Path("resources/anchors.yaml")] = self._yaml(bundle.anchors)
        if bundle.meta is not None:
            files[Path("meta.yaml")] = self._yaml(bundle.meta)
        for name, content in bundle.recovery_scripts.items():
            self._name(name)
            files[Path("scripts") / name] = content
        for identity, summary in bundle.trajectory_summaries.items():
            self._name(identity)
            files[Path("references") / (identity + "_summary.md")] = summary
        if bundle.changelog_entries:
            version = (bundle.meta or {}).get("version", 1)
            block = f"## v{version}\n\n" + "\n".join(f"- {entry}" for entry in bundle.changelog_entries) + "\n\n"
            files[Path("CHANGELOG.md")] = block + (self._existing_changelog(folder) if not create_only else "")
        if any(not isinstance(content, str) for content in files.values()):
            raise ValueError("Bundle content must be text")
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        for relative, content in files.items():
            self._publish(folder, relative, content.encode("utf-8"), create_only=create_only,
                          mode=0o755 if relative.parts[0] == "scripts" else 0o600)

    @staticmethod
    def _name(name: str) -> None:
        if not isinstance(name, str) or not name or name in {".", ".."} or Path(name).name != name or "\\" in name:
            raise ValueError("Bundle names must be single path components")

    @staticmethod
    def _yaml(data: Dict[str, Any]) -> str:
        return yaml.dump(data, default_flow_style=False, allow_unicode=True, sort_keys=False)

    @staticmethod
    def _existing_changelog(folder: Path) -> str:
        try:
            directory = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return ""
        try:
            try:
                fd = os.open("CHANGELOG.md", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
            except FileNotFoundError:
                return ""
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                return handle.read()
        finally:
            os.close(directory)

    @staticmethod
    def _publish(folder: Path, relative: Path, content: bytes, *, create_only: bool, mode: int) -> None:
        directory = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        temporary = ".bundle-" + uuid.uuid4().hex + ".tmp"
        try:
            for component in relative.parts[:-1]:
                try:
                    child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                except FileNotFoundError:
                    os.mkdir(component, 0o700, dir_fd=directory)
                    os.fsync(directory)
                    child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                os.close(directory)
                directory = child
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode, dir_fd=directory)
            try:
                with os.fdopen(fd, "wb") as handle:
                    os.fchmod(handle.fileno(), mode)
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
                if create_only:
                    try:
                        os.link(temporary, relative.name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
                    except FileExistsError:
                        fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
                        with os.fdopen(fd, "rb") as handle:
                            if handle.read(len(content) + 1) != content:
                                raise FileExistsError("Existing bundle differs; use explicit review instead of replacement")
                else:
                    os.replace(temporary, relative.name, src_dir_fd=directory, dst_dir_fd=directory)
            finally:
                try:
                    os.unlink(temporary, dir_fd=directory)
                except FileNotFoundError:
                    pass
                os.fsync(directory)
        finally:
            os.close(directory)

    def write_anchors(self, folder: Path, anchors: Dict[str, Any]) -> None:
        path = folder / "resources" / "anchors.yaml"
        self._write_yaml(path, anchors)

    def write_meta(self, folder: Path, meta: Dict[str, Any]) -> None:
        path = folder / "meta.yaml"
        self._write_yaml(path, meta)

    def write_recovery_script(self, folder: Path, name: str, content: str) -> None:
        path = folder / "scripts" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)

    def write_verification_test(self, folder: Path, step: int, content: str) -> None:
        path = folder / "tests" / f"verify_step_{step}.sh"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)

    def save_visual_template(self, folder: Path, name: str, image_data: bytes) -> None:
        path = folder / "assets" / "visual_templates" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(image_data)

    def save_step_screenshot(self, folder: Path, step: int, image_data: bytes) -> None:
        path = folder / "assets" / "step_states" / f"step_{step}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(image_data)

    def append_changelog(self, folder: Path, version: int, entries: List[str]) -> None:
        path = folder / "CHANGELOG.md"
        block = f"## v{version}\n\n" + "\n".join(f"- {e}" for e in entries) + "\n\n"
        if path.exists():
            existing = path.read_text(encoding="utf-8")
            path.write_text(block + existing, encoding="utf-8")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(block, encoding="utf-8")

    def write_trajectory_summary(self, folder: Path, traj_id: str, summary: str) -> None:
        path = folder / "references" / f"{traj_id}_summary.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(summary, encoding="utf-8")

    @staticmethod
    def load_bundle_context(folder: Path) -> BundleContext:
        """Scan a skill folder for auxiliary bundle files."""
        ctx = BundleContext(folder_path=folder)

        anchors_path = folder / "resources" / "anchors.yaml"
        if anchors_path.exists():
            ctx.anchors_yaml = anchors_path.read_text(encoding="utf-8")
            ctx.has_bundle = True

        meta_path = folder / "meta.yaml"
        if meta_path.exists():
            ctx.meta_yaml = meta_path.read_text(encoding="utf-8")
            ctx.has_bundle = True

        scripts_dir = folder / "scripts"
        if scripts_dir.is_dir():
            ctx.recovery_scripts = sorted(scripts_dir.glob("recover_*"))
            if ctx.recovery_scripts:
                ctx.has_bundle = True

        tests_dir = folder / "tests"
        if tests_dir.is_dir():
            ctx.verification_tests = sorted(tests_dir.glob("verify_*"))
            if ctx.verification_tests:
                ctx.has_bundle = True

        templates_dir = folder / "assets" / "visual_templates"
        if templates_dir.is_dir():
            ctx.visual_templates = sorted(templates_dir.iterdir())
            if ctx.visual_templates:
                ctx.has_bundle = True

        return ctx

    @staticmethod
    def _write_yaml(path: Path, data: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.dump(data, default_flow_style=False, allow_unicode=True, sort_keys=False)
        path.write_text(text, encoding="utf-8")
