# Copyright (c) Alibaba, Inc. and its affiliates.
"""Event bus: handles platform events and routes them to memory/skills.

Pipeline: CuaDriver/Observer → EventBus → Normalizer → EpisodicMemory → (promotion) → SemanticMemory
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Callable, Dict, Optional, TYPE_CHECKING

from leapflow.domain.events import PRE_NORMALIZED_EVENT_PREFIXES, RecordAdmission, RecordNoiseGate, RecordScope, SystemEvent
from leapflow.memory.providers.episodic import EpisodicMemoryProvider
from leapflow.memory.providers.working import WorkingMemoryProvider
from leapflow.platform.normalizer import EventNormalizer
from leapflow.platform.protocol import EventTypes
from leapflow.platform.reorder_buffer import EventReorderBuffer

if TYPE_CHECKING:
    from leapflow.learning.event_consumer import EventConsumer
    from leapflow.privacy.policy import EventPrivacyFilter

logger = logging.getLogger(__name__)

EventCallback = Callable[[SystemEvent], None]

_DEDUP_WINDOW_S = 2.0
_SLOW_SUBSCRIBER_THRESHOLD_S = 0.1


class EventBus:
    """Routes incoming host events through normalization into the memory subsystem.

    Separates raw platform events from semantic processing via EventNormalizer.
    Optional subscribers receive normalized SystemEvents for downstream use (e.g. adapters).
    """

    def __init__(
        self,
        immediate: EpisodicMemoryProvider | None,
        working: WorkingMemoryProvider | None,
        normalizer: Optional[EventNormalizer] = None,
        buffer_size: int = 50,
        flush_interval_s: float = 60.0,
        privacy_filter: Optional["EventPrivacyFilter"] = None,
    ) -> None:
        self._immediate = immediate
        self._working = working
        self._normalizer = normalizer
        self._privacy_filter = privacy_filter
        self._subscribers: Dict[int, EventCallback] = {}
        self._recent_sources: Dict[str, float] = {}
        self._reorder_buffer: Optional[EventReorderBuffer] = None
        self._consumers: list["EventConsumer"] = []
        self._event_buffer: list[SystemEvent] = []
        self._buffer_size = buffer_size
        self._flush_interval_s = flush_interval_s
        self._last_flush_time = time.monotonic()

    def set_normalizer(self, normalizer: EventNormalizer) -> None:
        """Late-bind normalizer (set after VSI handshake resolves the manifest)."""
        self._normalizer = normalizer

    def set_privacy_filter(self, privacy_filter: "EventPrivacyFilter") -> None:
        """Late-bind privacy filter for event ingestion control."""
        self._privacy_filter = privacy_filter

    def subscribe(self, callback: EventCallback, *, scope: Optional[Any] = None) -> None:
        """Register a callback that receives every normalized SystemEvent.

        If *scope* is provided and active, an effect is registered so that
        disposing the scope automatically unsubscribes the callback.
        """
        self._subscribers[id(callback)] = callback
        if scope is not None and getattr(scope, 'is_active', False):
            scope.effect(lambda: self.unsubscribe(callback))

    def unsubscribe(self, callback: EventCallback) -> None:
        """Remove a previously registered callback if present (O(1))."""
        self._subscribers.pop(id(callback), None)

    def enable_reorder(self, settle_s: float = 0.05) -> None:
        """Activate the reorder buffer (call at recording start)."""
        self._reorder_buffer = EventReorderBuffer(settle_s, self._process_event)

    async def disable_reorder(self) -> None:
        """Drain and deactivate the reorder buffer (call at recording stop)."""
        if self._reorder_buffer is not None:
            await self._reorder_buffer.drain()
            self._reorder_buffer = None

    async def handle_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        """Dispatch a server-pushed event, optionally via the reorder buffer."""
        if self._reorder_buffer is not None:
            await self._reorder_buffer.submit(event_type, payload)
        else:
            await self._process_event(event_type, payload)

    async def admit_record(
        self, event_type: str, payload: Dict[str, Any], *, scope: RecordScope,
        dedup_key: str, noise_gate: RecordNoiseGate,
    ) -> RecordAdmission:
        """Use the same admission pipeline without broadcasting private records.

        The caller's receipt is its only delivery. It may be retained in that
        session's evidence index, never global memory, consumers, or subscribers.
        RECORD does not activate a decision loop. No bytes enter this boundary.
        """
        if not all(isinstance(value, str) and 0 < len(value) <= 256
                   for value in (scope.profile_id, scope.workspace_id, scope.session_id, dedup_key, event_type)):
            return RecordAdmission(False, "missing_scope", scope, event_type)
        try:
            encoded = json.dumps(payload, allow_nan=False, ensure_ascii=False)
        except (TypeError, ValueError):
            return RecordAdmission(False, "invalid_metadata", scope, event_type)
        if len(encoded.encode("utf-8")) > 16384 or payload.get("event_class") != "record":
            return RecordAdmission(False, "invalid_record", scope, event_type)
        if not callable(getattr(noise_gate, "should_pass", None)):
            return RecordAdmission(False, "noise_gate_unavailable", scope, event_type)
        receipt = await self._process_event(
            event_type, json.loads(encoded), scope=scope, dedup_key=dedup_key,
            noise_gate=noise_gate,
        )
        assert receipt is not None
        return receipt

    def register_consumer(self, consumer: "EventConsumer") -> None:
        """Register an event consumer for batch event delivery."""
        if consumer not in self._consumers:
            self._consumers.append(consumer)
            logger.info("Registered event consumer: %s", consumer.consumer_id)

    def unregister_consumer(self, consumer_id: str) -> None:
        """Remove a consumer by ID."""
        self._consumers = [
            c for c in self._consumers if c.consumer_id != consumer_id
        ]

    async def flush_consumers(self) -> None:
        """Force flush buffered events to all consumers."""
        if not self._event_buffer or not self._consumers:
            return
        batch = self._event_buffer[:]
        self._event_buffer.clear()
        self._last_flush_time = time.monotonic()
        for consumer in self._consumers:
            if not consumer.enabled:
                continue
            try:
                await consumer.on_events_batch(batch)
            except Exception:
                logger.warning(
                    "Event consumer '%s' failed on batch of %d events",
                    consumer.consumer_id,
                    len(batch),
                    exc_info=True,
                )

    async def shutdown(self) -> None:
        """Flush remaining events and release resources.

        Call this during application cleanup to ensure tail events
        (e.g. PatternMiner batches) are not lost.
        """
        if self._reorder_buffer is not None:
            try:
                await self._reorder_buffer.drain()
            except Exception:
                logger.debug("EventBus reorder drain failed on shutdown", exc_info=True)
            self._reorder_buffer = None
        await self.flush_consumers()
        self._subscribers.clear()
        self._consumers.clear()
        logger.debug("EventBus shutdown complete")

    def _buffer_event(self, event: SystemEvent) -> None:
        """Add event to consumer buffer; schedule flush when threshold is met."""
        self._event_buffer.append(event)
        now = time.monotonic()
        if (
            len(self._event_buffer) >= self._buffer_size
            or now - self._last_flush_time >= self._flush_interval_s
        ):
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self.flush_consumers())
            except RuntimeError:
                # No running loop — skip async flush (will flush on next opportunity)
                pass

    async def _process_event(
        self, event_type: str, payload: Dict[str, Any], *,
        scope: RecordScope | None = None, dedup_key: str = "", noise_gate: RecordNoiseGate | None = None,
    ) -> RecordAdmission | None:
        """Normalize → privacy → scoped admission or ordinary global delivery."""
        normalized = self._normalize(event_type, payload)
        if self._privacy_filter is not None:
            if not self._privacy_filter.should_ingest(
                normalized.event_type, normalized.source, normalized.payload,
            ):
                return RecordAdmission(False, "privacy_refused", scope, event_type) if scope else None

        if scope is not None:
            if normalized.event_type != event_type or normalized.payload.get("event_class") != "record":
                return RecordAdmission(False, "normalization_refused", scope, event_type)
            if noise_gate is None or not noise_gate.should_pass(normalized):
                return RecordAdmission(False, "noise_refused", scope, event_type)
            key = json.dumps([scope.profile_id, scope.workspace_id, scope.session_id, event_type, dedup_key])
            now = time.monotonic()
            previous = self._recent_sources.get(key)
            if previous is not None and now - previous < _DEDUP_WINDOW_S:
                return RecordAdmission(False, "duplicate", scope, event_type)
            sanitized = normalized.payload
            if self._privacy_filter is not None:
                sanitized = self._privacy_filter.redact_payload(event_type, sanitized)
            encoded = json.dumps(sanitized, allow_nan=False, ensure_ascii=False)
            if len(encoded.encode("utf-8")) > 16384:
                return RecordAdmission(False, "invalid_metadata", scope, event_type)
            self._recent_sources[key] = now
            if len(self._recent_sources) > 500:
                self._recent_sources = {
                    k: v for k, v in self._recent_sources.items() if now - v < _DEDUP_WINDOW_S
                }
            return RecordAdmission(True, "admitted", scope, event_type, encoded)

        # Record-only owners reuse admission without constructing agent memory.
        if self._immediate is None or self._working is None:
            raise RuntimeError("Ordinary event delivery requires both memory providers")
        self._ingest_to_memory(normalized)
        self._notify_subscribers(normalized)
        self._buffer_event(normalized)
        return None

    def _normalize(self, event_type: str, payload: Dict[str, Any]) -> SystemEvent:
        if self._normalizer is not None:
            return self._normalizer.normalize(event_type, payload)
        return self._fallback_normalize(event_type, payload)

    def _ingest_to_memory(self, event: SystemEvent) -> None:
        dedup_key = f"{event.event_type}:{event.source}"
        now = time.monotonic()
        last_seen = self._recent_sources.get(dedup_key, 0.0)
        if now - last_seen < _DEDUP_WINDOW_S:
            return
        self._recent_sources[dedup_key] = now
        if len(self._recent_sources) > 500:
            cutoff = now - _DEDUP_WINDOW_S
            self._recent_sources = {
                k: v for k, v in self._recent_sources.items() if v > cutoff
            }

        # Redact sensitive content before persisting
        payload = event.payload
        if self._privacy_filter is not None:
            payload = self._privacy_filter.redact_payload(event.event_type, payload)

        content = _event_to_content(event)
        self._immediate.ingest(
            event.event_type,
            content,
            path=event.source if event.event_type == "fs.change" else None,
            metadata=payload,
        )
        self._working.remember_event(event.event_type, content, payload)

    def _notify_subscribers(self, event: SystemEvent) -> None:
        for cb in list(self._subscribers.values()):
            t0 = time.monotonic()
            try:
                cb(event)
            except Exception:
                logger.error("Event subscriber error", exc_info=True)
            elapsed = time.monotonic() - t0
            if elapsed >= _SLOW_SUBSCRIBER_THRESHOLD_S:
                name = getattr(cb, "__qualname__", repr(cb))
                logger.warning(
                    "Slow event subscriber: %s took %.3fs", name, elapsed,
                )

    def _fallback_normalize(self, event_type: str, payload: Dict[str, Any]) -> SystemEvent:
        """Legacy normalization when no EventNormalizer is configured."""
        import time

        mono_ts = payload.get("_mono_ts")

        if event_type == EventTypes.FS_CHANGE:
            path = str(payload.get("path", ""))
            flags = payload.get("flags", 0)
            action = _infer_fs_action(int(flags))
            normalized: Dict[str, Any] = {"path": path, "action": action, "raw_flags": flags}
            if mono_ts is not None:
                normalized["_mono_ts"] = mono_ts
            return SystemEvent(
                event_type="fs.change",
                source=path,
                payload=normalized,
                timestamp=payload.get("ts", time.time()),
            )
        if event_type == EventTypes.CLIPBOARD_CHANGE:
            text = str(payload.get("text", ""))
            normalized = {"text": text, "char_count": len(text)}
            if mono_ts is not None:
                normalized["_mono_ts"] = mono_ts
            return SystemEvent(
                event_type="clipboard.change",
                source="system.clipboard",
                payload=normalized,
                timestamp=payload.get("change_ts", time.time()),
            )
        if event_type == EventTypes.APP_FOCUS_CHANGE:
            bundle_id = str(payload.get("bundle_id", ""))
            app_name = str(payload.get("app_name", bundle_id))
            normalized = {"bundle_id": bundle_id, "app_name": app_name}
            if mono_ts is not None:
                normalized["_mono_ts"] = mono_ts
            return SystemEvent(
                event_type="app.focus_change",
                source=bundle_id,
                payload=normalized,
                timestamp=time.time(),
            )
        if event_type == EventTypes.UI_ACTION:
            action = str(payload.get("action", "unknown"))
            app_bundle_id = str(payload.get("app_bundle_id", ""))
            # UI_ACTION already spreads the full payload which includes _mono_ts
            return SystemEvent(
                event_type="ui.action",
                source=app_bundle_id,
                payload={"sub_type": action, "app_bundle_id": app_bundle_id, **payload},
                timestamp=payload.get("timestamp", time.time()),
            )
        # Producers on these prefixes emit normalized types already; pass through so
        # downstream subscribers see the original event_type for matching.
        if event_type.startswith(PRE_NORMALIZED_EVENT_PREFIXES):
            return SystemEvent(
                event_type=event_type,
                source=str(payload.get("_platform", payload.get("source", event_type))),
                payload=payload,
                timestamp=payload.get("timestamp", payload.get("ts", time.time())),
            )
        # internal.unmapped spreads the full payload which includes _mono_ts
        return SystemEvent(
            event_type="internal.unmapped",
            source=event_type,
            payload={"_original_type": event_type, **payload},
            timestamp=time.time(),
        )


def _event_to_content(event: SystemEvent) -> str:
    """Produce a human-readable summary string from a normalized event."""
    if event.event_type == "fs.change":
        action = event.payload.get("action", "modified")
        return f"File {action}: {event.source}"
    if event.event_type == "clipboard.change":
        text = str(event.payload.get("text", ""))
        preview = text[:200] + ("..." if len(text) > 200 else "")
        count = event.payload.get("char_count", len(text))
        return f"Clipboard updated ({count} chars): {preview}"
    if event.event_type == "app.focus_change":
        app_name = event.payload.get("app_name", event.source)
        return f"Focus switched to: {app_name} ({event.source})"
    if event.event_type == "intent.signal":
        return f"Intent signal from {event.source}: {event.payload}"
    return f"[{event.event_type}] {event.source}"


def _infer_fs_action(flags: int) -> str:
    """Infer a semantic file action from FSEvent flags (legacy fallback).

    Flag values from macOS CoreServices/FSEvents.h.
    Return values must match keys in domain.trajectory._EVENT_TO_ACTION.
    """
    if flags & 0x00000100:  # kFSEventStreamEventFlagItemCreated
        return "created"
    if flags & 0x00000200:  # kFSEventStreamEventFlagItemRemoved
        return "deleted"
    if flags & 0x00000800:  # kFSEventStreamEventFlagItemRenamed
        return "renamed"
    if flags & (0x00001000 | 0x00000400 | 0x00002000 | 0x00008000):
        return "modified"
    return "modified"
