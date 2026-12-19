# Copyright (c) Alibaba, Inc. and its affiliates.
"""Governed private, atomic, no-overwrite publication of bounded binary artifacts."""
from __future__ import annotations

import asyncio
import os
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from leapflow.security.actions import ActionDescriptor, ActionEffect, ActionKind
from leapflow.security.path_sensitivity import classify_path_sensitivity
from leapflow.tools.execution_context import (
    check_current_execution, current_tool_context, note_cancellation, require_workspace_access,
)


logger = logging.getLogger(__name__)


class BinaryExportError(Exception):
    """Expected publication failure with observed effect state."""

    def __init__(self, message: str, *, code: str, side_effect_state: str = "none", path: str = "") -> None:
        super().__init__(message)
        self.code, self.side_effect_state, self.path = code, side_effect_state, path
        self.cleanup_failed = False


@dataclass(frozen=True)
class BinaryDestination:
    lexical: Path
    resolved: Path
    parent_identity: tuple[int, int]

    def recheck(self) -> None:
        """Reject redirected parents or an existing target without touching it."""
        check_current_execution()
        if self.lexical.resolve() != self.resolved:
            raise BinaryExportError("Destination changed; request the new path explicitly.", code="path_changed")
        stat = self.resolved.parent.stat()
        if (stat.st_dev, stat.st_ino) != self.parent_identity:
            raise BinaryExportError("Destination parent changed; re-admit the export.", code="path_changed")
        if self.lexical.is_symlink() or os.path.lexists(self.resolved):
            raise BinaryExportError("Destination already exists; choose a new filename. Nothing was overwritten.",
                                    code="file_exists")


def resolve_destination(value: str) -> BinaryDestination:
    """Validate before capture or approval; never create a missing parent."""
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise BinaryExportError("A nonempty local destination path is required.", code="invalid_path")
    lexical = Path(value).expanduser()
    context = current_tool_context()
    if not lexical.is_absolute():
        if context is None:
            raise BinaryExportError("Relative exports require a workspace-bound caller.", code="missing_scope")
        lexical = context.workspace_root / lexical
    resolved = lexical.resolve()
    sensitivity = classify_path_sensitivity(resolved)
    if not sensitivity.writable:
        raise BinaryExportError("This destination is protected managed or system state.", code="path_blocked")
    if not resolved.parent.is_dir():
        raise BinaryExportError("Destination directory does not exist; create or choose a directory first.",
                                code="directory_missing")
    stat = resolved.parent.stat()
    destination = BinaryDestination(lexical, resolved, (stat.st_dev, stat.st_ino))
    destination.recheck()
    return destination


async def authorize_destination(destination: BinaryDestination, gate: Any) -> None:
    """Reuse workspace and file-write descriptors, never a legacy gate fallback."""
    refusal = await require_workspace_access(destination.resolved, operation="binary_export", effect="write")
    if refusal is not None:
        raise BinaryExportError(str(refusal["error"]), code="workspace_access_denied")
    context = current_tool_context()
    gate = context.orchestrator if context is not None and context.orchestrator is not None else gate
    evaluate = getattr(gate, "evaluate", None)
    if not callable(evaluate):
        raise BinaryExportError("Binary export requires a working approval orchestrator.", code="approval_unavailable")
    descriptor = ActionDescriptor(
        kind=ActionKind.FILE_WRITE.value, effect=ActionEffect.WRITE.value,
        summary=f"Save binary artifact to {destination.resolved}",
        detail=f"Publish one private binary file at {destination.resolved}, without overwrite.",
        resource=str(destination.resolved), session_id=context.session_id if context else "",
        metadata={"operation": "binary_export", "overwrite": False},
    )
    if context is not None and context.task_effect_guard is not None:
        refusal = context.task_effect_guard(descriptor)
        if refusal:
            raise BinaryExportError(str(refusal.get("error", "Export is blocked.")), code="effect_blocked")
    try:
        result = await evaluate(descriptor)
    except Exception as error:
        raise BinaryExportError("The export approval gate failed; nothing was written.",
                                code="approval_unavailable") from error
    if not getattr(result, "approved", False):
        raise BinaryExportError(str(getattr(result, "denial_message", "") or
                                    getattr(result, "reason", "") or "Export consent was denied."),
                                code="approval_denied")
    destination.recheck()


def _publish(destination: BinaryDestination, content: bytes) -> dict[str, Any]:
    directory = None
    temporary = f".leapflow-export-{uuid.uuid4().hex}"
    created = published = False
    outcome: dict[str, Any] = {}
    failure: BinaryExportError | None = None
    try:
        directory = os.open(destination.resolved.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        stat = os.fstat(directory)
        if (stat.st_dev, stat.st_ino) != destination.parent_identity:
            raise BinaryExportError("Destination parent changed.", code="path_changed")
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        created = True
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        destination.recheck()
        os.link(temporary, destination.resolved.name, src_dir_fd=directory, dst_dir_fd=directory,
                follow_symlinks=False)
        published = True
        os.fsync(directory)
        if (destination.lexical.resolve() != destination.resolved or
                (destination.resolved.parent.stat().st_dev, destination.resolved.parent.stat().st_ino)
                != destination.parent_identity):
            raise BinaryExportError("File published, but the destination parent changed; verify before continuing.",
                                    code="publication_uncertain", side_effect_state="unknown")
        outcome.update(path=str(destination.resolved), side_effect_state="committed")
        return outcome
    except BinaryExportError as error:
        failure = error
        if published:
            failure.path = str(destination.resolved)
        raise
    except FileExistsError as error:
        failure = BinaryExportError("Destination already exists; choose a new filename. Nothing was overwritten.",
                                    code="file_exists")
        raise failure from error
    except OSError as error:
        failure = BinaryExportError(str(error), code="binary_export_failed",
                                    side_effect_state="committed" if published else "none",
                                    path=str(destination.resolved) if published else "")
        raise failure from error
    finally:
        if directory is not None:
            try:
                if created:
                    os.unlink(temporary, dir_fd=directory)
            except OSError:
                logger.warning("Binary export staging cleanup failed", exc_info=True)
                outcome["cleanup_failed"] = True
                if failure is not None:
                    failure.cleanup_failed = True
            finally:
                try:
                    os.close(directory)
                except OSError:
                    logger.warning("Binary export directory close failed", exc_info=True)
                    outcome["cleanup_failed"] = True
                    if failure is not None:
                        failure.cleanup_failed = True


async def publish_binary(destination: BinaryDestination, content: bytes) -> dict[str, Any]:
    """Settle the native worker on cancellation and retain its actual effects."""
    check_current_execution()
    worker = asyncio.create_task(asyncio.to_thread(_publish, destination, content))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except BinaryExportError:
                break
        try:
            result = worker.result()
            note_cancellation(f"Binary artifact was saved at {result['path']}; publication is committed.")
            if result.get("cleanup_failed"):
                note_cancellation("Binary export staging cleanup is unverified; the published file remains intact.")
        except BinaryExportError as error:
            note_cancellation(f"Binary publication state: {error.side_effect_state}; {error}; path={error.path}")
            if error.cleanup_failed:
                note_cancellation("Binary export staging cleanup is unverified.")
        raise
