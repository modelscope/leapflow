# Copyright (c) Alibaba, Inc. and its affiliates.
"""Strict local model manifests on the existing profile cache.

Only a completed, verified snapshot is published. Failed or cancelled SDK work
keeps resumable files but cannot create readiness. Locks span downloader/serving
ownership across processes; they are not a second model catalog or database.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
from pathlib import Path
from dataclasses import replace
from typing import Any, BinaryIO

from leapflow.domain.model_service import ModelArtifactSpec
from leapflow.layout import CacheLayout
from leapflow.llm.services.protocol import ServiceError, canonical
from leapflow.utils.file_lock import lock_fd


def artifact_identity(spec: ModelArtifactSpec) -> dict[str, Any]:
    return {"source": spec.source, "repository": spec.repository, "revision": spec.revision,
            "required_files": list(spec.required_files), "model_file": spec.model_file,
            "projector_file": spec.projector_file}


def artifact_directory(layout: CacheLayout, spec: ModelArtifactSpec) -> Path:
    digest = hashlib.sha256(canonical(artifact_identity(spec)).encode()).hexdigest()
    return layout.model_artifact_dir(digest)


def lock_artifact(directory: Path) -> BinaryIO:
    """Refuse symlink roots before creating cache files or acquiring ownership."""
    for path in (*reversed(directory.parents), directory):
        if path.is_symlink():
            raise ServiceError("Model cache refuses symlink ancestors", code="model_artifact_invalid")
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / ".owner.lock"
    if lock_path.is_symlink():
        raise ServiceError("Unsafe model ownership lock", code="model_artifact_invalid")
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    handle = os.fdopen(descriptor, "a+b")
    try:
        lock_fd(handle, blocking=False)
    except OSError as exc:
        handle.close()
        if exc.errno not in {errno.EACCES, errno.EAGAIN}:
            raise ServiceError("Model ownership lock could not be acquired", code="model_artifact_invalid") from exc
        raise ServiceError("Snapshot is owned by a downloader or serving process; stop its exact owner first",
                           code="model_busy", recoverable=True) from exc
    return handle


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_files(directory: Path, spec: ModelArtifactSpec, expected: dict[str, Any]) -> list[dict[str, Any]]:
    entries = expected.get("files", [])
    if (expected.get("revision") != spec.revision or not isinstance(entries, list)
            or len(entries) != len(spec.required_files)):
        raise ServiceError("Snapshot metadata is incomplete", code="model_artifact_incomplete")
    if any(not isinstance(entry, dict) or not isinstance(entry.get("name"), str)
           or type(entry.get("size")) is not int or entry["size"] <= 0
           or not isinstance(entry.get("sha256", ""), str) for entry in entries):
        raise ServiceError("Snapshot metadata has invalid file records", code="model_artifact_incomplete")
    by_name = {entry["name"]: entry for entry in entries}
    if set(by_name) != set(spec.required_files):
        raise ServiceError("Snapshot metadata does not match selected files", code="model_artifact_incomplete")
    verified = []
    total = 0
    for name in spec.required_files:
        path = directory / name
        if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()) or not path.is_file():
            raise ServiceError("Required model/projector file is absent or unsafe", code="model_artifact_incomplete")
        size = path.stat().st_size
        total += size
        if size <= 0 or size != by_name[name]["size"] or total > spec.max_bytes:
            raise ServiceError("Snapshot file size differs or exceeds its budget", code="model_artifact_incomplete")
        digest = hash_file(path)
        expected_hash = by_name[name].get("sha256", "")
        if expected_hash and digest != expected_hash:
            raise ServiceError("Snapshot checksum verification failed", code="model_artifact_incomplete")
        verified.append({"name": name, "size": size, "sha256": digest})
    return verified


def read_manifest(directory: Path, spec: ModelArtifactSpec, *, verify: bool = False) -> dict[str, Any]:
    path = directory / "manifest.json"
    if path.is_symlink():
        raise ServiceError("Unsafe model manifest", code="model_artifact_invalid")
    try:
        with path.open("rb") as handle:
            raw = handle.read(65537)
        if len(raw) > 65536:
            raise ValueError("Manifest exceeds bound")
        manifest = json.loads(raw)
        if not isinstance(manifest, dict):
            raise ValueError("Manifest must be an object")
        if (manifest.get("schema_version") != 1 or manifest.get("state") != "complete"
                or manifest.get("identity") != artifact_identity(spec)):
            raise ValueError("Incomplete or mismatched manifest")
        files = manifest.get("files")
        if (manifest.get("revision") != spec.revision or not isinstance(files, list)
                or len(files) != len(spec.required_files)
                or any(not isinstance(item, dict) for item in files)
                or {item.get("name") for item in files} != set(spec.required_files)
                or any(type(item.get("size")) is not int or item["size"] <= 0
                       or not isinstance(item.get("sha256"), str)
                       or not re.fullmatch(r"[a-f0-9]{64}", item["sha256"]) for item in files)):
            raise ValueError("Manifest lacks complete file verification")
        if verify:
            verify_files(directory, spec, manifest)
        return manifest
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ServiceError("No complete model snapshot; explicitly prepare/download the selected files",
                           code="model_artifact_incomplete", recoverable=True) from exc


def publish_manifest(directory: Path, spec: ModelArtifactSpec, metadata: dict[str, Any], *,
                     verified_files: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    files = verified_files if verified_files is not None else verify_files(directory, spec, metadata)
    manifest = {"schema_version": 1, "state": "complete", "identity": artifact_identity(spec),
                "revision": spec.revision, "files": files}
    temporary = directory / ".manifest.pending"
    if temporary.is_symlink():
        raise ServiceError("Unsafe model manifest destination", code="model_artifact_invalid")
    descriptor = os.open(temporary, os.O_CREAT | os.O_TRUNC | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "w") as handle:
        handle.write(canonical(manifest))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, directory / "manifest.json")
    return manifest


def register_manifest(layout: CacheLayout, profile_id: str, directory: Path, manifest: dict[str, Any]) -> None:
    from leapflow.cache.manager import CacheManager

    manager = CacheManager(layout, profile_id=profile_id)
    entries = [replace(manager.build_entry(path=directory / item["name"], scope="profile", category="models",
                                          source=directory.name, syncable=False, owner_component="model_services",
                                          metadata=manifest["identity"]), content_hash=item["sha256"])
               for item in manifest["files"]]
    entries.append(manager.build_entry(path=directory / "manifest.json", scope="profile", category="models",
                                       source=directory.name, syncable=False, owner_component="model_services"))
    manager.register_many(entries)
