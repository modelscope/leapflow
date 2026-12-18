# Copyright (c) Alibaba, Inc. and its affiliates.
"""Session-bound node camera evidence inside the existing model-service owner.

The injected source composition owns consent and registry claims. This component
owns only scoped stores, shared-source consumers and selected evidence. It never
executes tools, sends pixels to a client, or starts a process at construction.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict
from typing import Any, Awaitable, Callable

from leapflow.domain.events import RecordScope
from leapflow.domain.media_stream import MediaReference, MediaSource
from leapflow.domain.model_stream import ModelCameraSource
from leapflow.llm.services.protocol import ServiceError
from leapflow.perception.media_context import SessionMediaContext
from leapflow.perception.media_stream import SessionMediaPump, SessionMediaStore


class ModelCameraFusion:
    """One bounded capture set; inference samples it independently of capture."""

    def __init__(self, store: SessionMediaStore, sources: tuple[ModelCameraSource, ...], *,
                 check_admission: Callable[[], None], release: Callable[[], None]) -> None:
        self.store, self.sources = store, sources
        self._check_admission, self._release = check_admission, release
        self.scene = SessionMediaContext(store, local_processing=True)
        self._pumps: list[SessionMediaPump] = []
        self._tasks: set[asyncio.Task[None]] = set()
        self._preparing = asyncio.Lock()
        self._closing = False
        self._disposed = False
        self._close_task: asyncio.Task[None] | None = None
        self._failure: ServiceError | None = None
        self._selected = 0
        self._requests = 0
        self._prepared: tuple[MediaReference, ...] = ()
        self._prepared_at = store.clock()

    def _current(self) -> None:
        self._check_admission()
        if self._closing:
            raise ServiceError("Camera fusion is closing; explicitly start a fresh session", code="media_source_closed")
        if self._failure is not None:
            raise self._failure

    async def open(self, acquire: Callable[[RecordScope, ModelCameraSource], Awaitable[MediaSource]]) -> None:
        streams = []
        # All metadata admissions precede the first camera opener.
        for source in self.sources:
            self._current()
            streams.append(await self.store.open_stream(source.source, source.channel, source.format))
        for source, stream in zip(self.sources, streams):
            self._current()
            capture = await asyncio.wait_for(acquire(self.store.scope, source), self.store.config.operation_timeout_s)
            pump = SessionMediaPump(self.store, stream, capture)
            self._pumps.append(pump)  # Own the result before a revocation check can fail.
            self._current()
        for pump in self._pumps:
            task = asyncio.create_task(pump.run(), name=f"model-camera-{pump.stream_id}")
            self._tasks.add(task)
            task.add_done_callback(self._finished)

    def _finished(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None and not self._closing:
            self._failure = error if isinstance(error, ServiceError) else ServiceError(
                "A selected node camera failed; close and re-admit the session before further inference",
                code="media_source_lost")

    async def prepare(self, *, current: Callable[[], bool]) -> list[dict[str, Any]]:
        self._current()
        if self._preparing.locked():
            raise ServiceError("One camera evidence selection is already active", code="model_busy", recoverable=True)
        async with self._preparing:
            if not current():
                raise ServiceError("Camera instruction was superseded", code="model_capability_removed")
            at = self.store.clock()  # Never compare the Mac's monotonic epoch to this node.
            references = self.scene.select(at)
            if len(references) != len(self.sources):
                raise ServiceError("Wait for fresh evidence from every selected node camera",
                                   code="media_source_unavailable", recoverable=True)
            inputs = await self.scene.prepare(references)
            self._current()
            if not current():
                raise ServiceError("Camera instruction was superseded", code="model_capability_removed")
            with self.scene.bind(at=at, epoch=0, inputs=inputs):
                messages = self.scene.input_messages(session_id=self.store.scope.session_id, supports_vision=True)
            parts = [part for message in messages for part in message["content"]]
            if sum(part["type"] == "image_url" for part in parts) != len(self.sources):
                raise ServiceError("A selected camera expired, restarted or could not encode; no incomplete fusion request sent",
                                   code="media_source_unavailable", recoverable=True)
            self._selected += len(inputs)
            self._requests += 1
            # Only the last complete preparation is retained, without pixels or a
            # claim that queue admission, transmission or inference succeeded.
            self._prepared = references
            self._prepared_at = at
            return messages

    def status(self) -> dict[str, Any]:
        return {"scope": asdict(self.store.scope), "state": "disposed" if self._disposed else
                "cleanup_failed" if self._close_task is not None and self._close_task.done() and not self._disposed else
                "closing" if self._closing else "degraded" if self._failure else "capturing",
                "sources": [asdict(source) for source in self.sources],
                "capture": [pump.status() for pump in self._pumps], "media": self.store.status(),
                "selected_images": self._selected, "prepared_requests": self._requests,
                "evidence_boundary": "prepared_not_provider_consumed",
                "latest_prepared": [self.scene.observation_metadata(ref, at=self._prepared_at) for ref in self._prepared],
                "sampling_fps_limit": self.store.config.provider_fps,
                "alignment": "node_arrival_selection; host_capture_alignment_unknown",
                "failure": self._failure.failure.to_dict() if self._failure else None}

    async def aclose(self) -> None:
        self._closing = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._dispose())
        await asyncio.shield(self._close_task)

    async def _dispose(self) -> None:
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        results = await asyncio.gather(*(asyncio.wait_for(resource.aclose(), self.store.config.operation_timeout_s)
            for resource in (*self._pumps, self.scene, self.store)), return_exceptions=True)
        if any(isinstance(result, BaseException) for result in results):
            raise ServiceError("Node camera cleanup remains unverified; exact session ownership is retained",
                               code="media_cleanup_failed")
        self._prepared = ()
        self._disposed = True
        self._release()


class ModelCameraFusionFactory:
    """Profile-owned local composition, never a second catalog or media daemon."""

    def __init__(self, *, store_factory: Callable[[RecordScope], SessionMediaStore],
                 authorize: Callable[[RecordScope, tuple[ModelCameraSource, ...]], Awaitable[bool]],
                 acquire: Callable[[RecordScope, ModelCameraSource], Awaitable[MediaSource]]) -> None:
        self._store_factory, self._authorize, self._acquire = store_factory, authorize, acquire
        self._sessions: dict[RecordScope, ModelCameraFusion] = {}
        self._opening: set[RecordScope] = set()
        self._closed = False

    async def open(self, *, scope: RecordScope, sources: tuple[ModelCameraSource, ...],
                   check_admission: Callable[[], None]) -> ModelCameraFusion:
        if self._closed or scope in self._sessions or scope in self._opening:
            raise ServiceError("This model session still owns camera admission or cleanup", code="media_busy")
        if (not isinstance(sources, tuple) or not sources
                or any(not isinstance(source, ModelCameraSource) for source in sources)
                or len({(source.source, source.channel) for source in sources}) != len(sources)):
            raise ServiceError("Select distinct typed node camera sources", code="model_invalid_request")
        self._opening.add(scope)
        session = None
        try:
            check_admission()
            if not await self._authorize(scope, sources):
                raise ServiceError("Selected node camera sources were not admitted", code="permission_denied", category="security")
            check_admission()
            if self._closed:
                raise ServiceError("Model camera composition closed during consent", code="model_capability_removed")
            store = self._store_factory(scope)
            if store.scope != scope or len(sources) > store.config.max_streams:
                await store.aclose()
                raise ServiceError("Camera selection exceeds its exact session store", code="model_invalid_request")
            session = ModelCameraFusion(store, sources, check_admission=check_admission,
                release=lambda: self._sessions.pop(scope, None))
            self._sessions[scope] = session
            await session.open(self._acquire)
            check_admission()
            return session
        except BaseException:
            if session is not None:
                await session.aclose()
            raise
        finally:
            self._opening.discard(scope)

    async def close(self, scope: RecordScope) -> None:
        session = self._sessions.get(scope)
        if session is not None:
            await session.aclose()

    async def aclose(self) -> None:
        self._closed = True
        results = await asyncio.gather(*(session.aclose() for session in tuple(self._sessions.values())),
                                       return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result


async def attach_cameras(owner: Any, provider: Any, sources: tuple[ModelCameraSource, ...]) -> None:
    """Reserve exact ownership before an injected node composition can yield."""
    from urllib.parse import urlsplit
    from leapflow.domain.model_stream import ModelCameraSessionFactory
    from leapflow.llm.services.config import is_loopback

    spec, scope = provider.handle.spec, provider.scope
    if (not isinstance(sources, tuple) or not sources
            or any(not isinstance(source, ModelCameraSource) for source in sources)
            or len({(source.source, source.channel) for source in sources}) != len(sources)):
        raise ServiceError("Select distinct typed model camera sources", code="model_invalid_request")
    if (not spec.conversation.image_input or len(sources) > spec.media.max_images
            or spec.processing_location != "local" or not is_loopback(urlsplit(spec.base_url).hostname or "")):
        raise ServiceError("Node camera fusion needs a local image-capable model; remote selection requires its owned media endpoint",
                           code="model_capability_unavailable")
    factory = owner._camera_factory
    if not isinstance(factory, ModelCameraSessionFactory):
        raise ServiceError("Node camera composition is unavailable; configure the owning node runtime", code="model_capability_unavailable")
    if (any(not isinstance(value, str) or not value.strip() or len(value) > 256
            for value in (scope.profile_id, scope.workspace_id, scope.session_id))
            or owner._profile_id and owner._profile_id != scope.profile_id):
        raise ServiceError("Camera fusion requires this profile's exact caller scope", code="permission_denied", category="security")
    key = (spec.service_id, scope)
    if any(existing_scope == scope for _, existing_scope in owner._camera_conversations):
        raise ServiceError("This session still owns model camera admission or cleanup", code="media_busy")
    owner._camera_conversations[key] = provider
    provider._camera_cleanup = lambda: factory.close(scope)
    provider._camera_release = lambda: owner._camera_conversations.pop(key, None)
    task = asyncio.current_task()
    owner._camera_openings.add(task)
    try:
        provider.cameras = await factory.open(scope=scope, sources=sources, check_admission=provider.handle.check_admission)
        provider.handle.check_admission()
    except BaseException:
        # Failed disposal deliberately keeps both the provider and its exact reservation.
        await provider.aclose()
        raise
    finally:
        owner._camera_openings.discard(task)
