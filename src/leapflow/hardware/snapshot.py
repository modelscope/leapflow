# Copyright (c) Alibaba, Inc. and its affiliates.
"""One governed frame acquisition, scoped artifact retention, and optional export."""
from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import time
import uuid
from types import SimpleNamespace
from typing import Any, Callable

import duckdb

from leapflow.hardware.observation_consent import consent_for_observation
from leapflow.hardware.transport import TransportError
from leapflow.tools.binary_export import (
    BinaryExportError, authorize_destination, publish_binary, resolve_destination,
)
from leapflow.tools.execution_context import check_current_execution, current_tool_context, note_cancellation


logger = logging.getLogger(__name__)


def _validate_image(data: bytes, mime: str, width: int, height: int) -> None:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        if image.size != (width, height) or Image.MIME.get(image.format) != mime:
            raise ValueError("Encoded camera dimensions or MIME differ from the declaration")
        image.load()


async def _retain_frame(cache: Any, frame: Any, context: Any, limits: Any, suffix: str) -> Any:
    from leapflow.layout import workspace_id_for_path

    retaining = asyncio.create_task(asyncio.to_thread(cache.persist_session_content, frame.data,
        workspace_id=workspace_id_for_path(context.workspace_root), session_id=context.session_id,
        category="hardware_snapshot", source="hw_snapshot", suffix=suffix,
        expires_at=time.time() + limits.temporary_ttl_s,
        monotonic_deadline=time.monotonic() + limits.temporary_ttl_s,
        max_session_bytes=limits.max_bytes,
        metadata={"kind": "image", "mime": frame.media_type, "width": frame.width,
                  "height": frame.height, "acquisition_time": frame.observed_at,
                  "device_id": frame.device_id, "channel_id": frame.channel_id}))
    try:
        return await asyncio.shield(retaining)
    except asyncio.CancelledError:
        while not retaining.done():
            try:
                await asyncio.shield(retaining)
            except asyncio.CancelledError:
                continue
            except (OSError, RuntimeError, ValueError, duckdb.Error):
                break
        try:
            entry = retaining.result()
            discard = asyncio.create_task(asyncio.to_thread(cache.discard_session_content, entry))
            while not discard.done():
                try:
                    await asyncio.shield(discard)
                except asyncio.CancelledError:
                    continue
            discard.result()
        except (OSError, RuntimeError, ValueError, duckdb.Error):
            logger.warning("Cancelled snapshot retention cleanup failed", exc_info=True)
            note_cancellation("Scoped snapshot retention cleanup is unverified; no export was attempted.")
        raise


async def _release_viewer(broker: Any, device: str, channel: str, viewer: str,
                          timeout: float, result: dict[str, Any]) -> None:
    release = asyncio.create_task(broker.release(device, channel, viewer_id=viewer, reason="snapshot_complete"))
    release.add_done_callback(lambda task: task.exception() if not task.cancelled() else None)
    deadline = time.monotonic() + timeout
    cancelled = False
    try:
        while not release.done():
            try:
                await asyncio.wait_for(asyncio.shield(release), max(0, deadline - time.monotonic()))
            except asyncio.CancelledError:
                cancelled = True
        release.result()
    except (TransportError, OSError, RuntimeError, TimeoutError):
        logger.warning("Snapshot viewer release did not complete", exc_info=True)
        result["cleanup_failed"] = True
        result["cleanup_instruction"] = "Verify the owned snapshot viewer was released; saved files remain intact."
        if cancelled:
            note_cancellation(result["cleanup_instruction"])
    finally:
        if cancelled:
            raise asyncio.CancelledError


class HardwareSnapshot:
    def __init__(self, registry: Any, gate: Callable[[], Any]) -> None:
        self.registry, self.gate = registry, gate

    async def capture(self, device_id: str, channel_id: str, path: str = "") -> dict[str, Any]:
        """Never open another camera or inline pixels into history/audit."""
        context = current_tool_context()
        result: dict[str, Any] = {"ok": False, "captured": False, "side_effect_state": "none"}
        if context is None or not context.session_id:
            return {**result, "error": "Snapshot requires a workspace/session-bound tool caller.",
                    "failure_code": "missing_scope", "retryable": False}
        declared = self.registry.context(device_id)
        channel = declared.channel(channel_id) if declared is not None else None
        if channel is None or channel.representation != "frame":
            return {**result, "error": "Select a live declared frame-capable device/channel from hw_list.",
                    "failure_code": "frame_unavailable", "retryable": False}
        cache = self.registry.evidence_cache
        if cache is None:
            return {**result, "error": "Scoped media evidence storage is unavailable; bind the registry cache.",
                    "failure_code": "evidence_unavailable", "retryable": False}
        from leapflow.config import get_settings
        from leapflow.learning.media_source import MediaImportLimits

        limits = MediaImportLimits.from_settings(get_settings())
        viewer = f"snapshot:{context.session_id}:{uuid.uuid4().hex}"
        acquired = False
        try:
            check_current_execution()
            destination = resolve_destination(path) if path else None
            if destination is not None:
                await authorize_destination(destination, self.gate())
            consent = await consent_for_observation(
                SimpleNamespace(_approval_orchestrator=context.orchestrator or self.gate()),
                self.registry, device_id, channel_id, session_id=context.session_id,
            )
            if consent is not None:
                return {**result, **consent, "failure_code": "approval_denied", "retryable": False}
            check_current_execution()
            if self.registry.context(device_id) is not declared:
                raise BinaryExportError("Device declaration changed; resolve it again.", code="device_changed")
            acquired = True
            frame = await asyncio.wait_for(self.registry.preview_broker.frame(
                device_id, channel_id, viewer_id=viewer), limits.acquisition_timeout_s)
            if frame.device_id != device_id or frame.channel_id != channel_id:
                raise BinaryExportError("Camera returned a frame for another device/channel.", code="frame_identity_mismatch")
            result.update(captured=True, kind="image", acquisition_time=frame.observed_at, device_id=device_id,
                          channel_id=channel_id, width=frame.width, height=frame.height,
                          mime=frame.media_type, byte_count=len(frame.data), sha256=hashlib.sha256(frame.data).hexdigest())
            check_current_execution()
            suffix = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(frame.media_type)
            if not suffix or not frame.data or frame.width <= 0 or frame.height <= 0:
                raise BinaryExportError("Camera returned an invalid encoded image.", code="invalid_frame")
            if len(frame.data) > limits.max_frame_bytes or frame.width * frame.height > limits.max_pixels:
                raise BinaryExportError("Frame exceeds declared runtime evidence bounds.", code="frame_budget")
            await asyncio.to_thread(_validate_image, frame.data, frame.media_type, frame.width, frame.height)
            check_current_execution()
            entry = await _retain_frame(cache, frame, context, limits, suffix)
            result["artifact_id"] = entry.entry_id
            check_current_execution()
            if destination is not None:
                result.update(await publish_binary(destination, frame.data))
            result["ok"] = True
            return result
        except BinaryExportError as error:
            result.update(error=str(error), failure_code=error.code, failure_class="snapshot_export",
                          side_effect_state=error.side_effect_state, retryable=False)
            if error.path:
                result["path"] = error.path
            if error.cleanup_failed:
                result["cleanup_failed"] = True
            return result
        except (TransportError, OSError, ValueError, RuntimeError, TimeoutError, ImportError, duckdb.Error) as error:
            result.update(error=str(error), failure_code=getattr(error, "failure_code", "snapshot_failed"),
                          failure_class="snapshot", retryable=False)
            return result
        finally:
            if acquired:
                await _release_viewer(self.registry.preview_broker, device_id, channel_id, viewer,
                                      limits.acquisition_timeout_s, result)
