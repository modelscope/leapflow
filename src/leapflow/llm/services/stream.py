# Copyright (c) Alibaba, Inc. and its affiliates.
"""Generation-pinned stateful model streams with bounded owned operations."""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import asdict, fields
from typing import Any, Awaitable, Callable, TypeVar

from leapflow.domain.events import RecordScope
from leapflow.domain.media_stream import MediaResolver
from leapflow.domain.model_stream import ManagedModelStream, ModelStreamEvent, ModelStreamInput, ModelStreamLimits
from leapflow.llm.services.protocol import ServiceError

_Result = TypeVar("_Result")
logger = logging.getLogger(__name__)


class ModelStreamHandle:
    """Per-session state; the shared model owner stores no conversation or audio."""

    def __init__(self, owner: Any, spec: Any, factory: Any, contract: Any,
                 scope: RecordScope, limits: ModelStreamLimits, stream: ManagedModelStream,
                 resolver: MediaResolver | None, number: int, revision: int, revocation: int) -> None:
        self._owner, self.spec, self._factory, self.contract = owner, spec, factory, contract
        self.scope, self.limits, self._stream, self._resolver = scope, limits, stream, resolver
        self.generation, self._revision, self._revocation = number, revision, revocation
        self._started = time.monotonic()
        self._closed = False
        self._tasks: set[asyncio.Task[Any]] = set()
        self._send_lock = asyncio.Lock()
        self._receive_lock = asyncio.Lock()
        self._close_task: asyncio.Task[None] | None = None
        self._epoch = 0
        self.input_bytes = 0
        self.output_bytes = 0
        self.usage_tokens = 0

    def check_admission(self) -> None:
        owner = self._owner
        epoch, _ = owner._revocations.get(self.spec.service_id, (0, ""))
        if (self._closed or owner._closed or epoch != self._revocation
                or owner._registry.get_stream_factory(self.spec.provider) is not self._factory
                or owner._registry.stream_revision(self.spec.provider) != self._revision
                or owner.contracts.get(self.spec.task) is not self.contract):
            raise ServiceError("Stream admission revoked; stop the consumer and acquire a fresh stream",
                               service_id=self.spec.service_id, code="model_capability_removed")
        if time.monotonic() - self._started >= self.limits.max_duration_s:
            self.revoke()
            raise ServiceError("Stream duration exhausted; close and explicitly re-admit the session",
                               service_id=self.spec.service_id, code="model_stream_budget")

    def revoke(self) -> None:
        """Immediately invalidate delivery and cancel owned I/O on withdrawal."""
        self._closed = True
        for task in tuple(self._tasks):
            task.cancel()
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
            self._owner._stream_cleanup_tasks.add(self._close_task)
            self._close_task.add_done_callback(self._owner._stream_cleanup_tasks.discard)

    async def _bounded(self, operation: Callable[[], Awaitable[_Result]], *, idle: bool = False) -> _Result:
        self.check_admission()
        if len(self._tasks) >= self.limits.max_inflight:
            raise ServiceError("Stream operation capacity exhausted", code="model_busy")
        task = asyncio.create_task(operation())
        self._tasks.add(task)
        try:
            remaining = self.limits.max_duration_s - (time.monotonic() - self._started)
            result = await asyncio.wait_for(task, remaining if idle else min(remaining, self.limits.operation_timeout_s))
            self.check_admission()
            return result
        except asyncio.TimeoutError as exc:
            raise ServiceError("Stream operation deadline exhausted", code="model_timeout", recoverable=True) from exc
        finally:
            self._tasks.discard(task)

    async def send(self, item: ModelStreamInput) -> None:
        self.check_admission()
        if self._send_lock.locked():
            raise ServiceError("Stream input must be sent in order", code="model_busy")
        try:
            self.contract.validate_input({"kind": item.kind, "epoch": item.epoch})
        except ValueError as exc:
            raise ServiceError("Invalid model stream input", code="model_invalid_request") from exc
        if item.epoch != self._epoch:
            raise ServiceError("Obsolete stream input", code="model_stale_input")
        if item.media is not None:
            if self._resolver is None or item.media.scope != self.scope:
                raise ServiceError("Media requires an owned admitted reference", code="model_invalid_request")
            data = self._resolver.resolve(item.media, scope=self.scope)
            if data != item.payload:
                raise ServiceError("Media payload does not match its admitted reference", code="model_invalid_request")
        elif item.payload:
            raise ServiceError("Unreferenced raw media is not admitted", code="model_invalid_request")
        size = len(item.text.encode()) + len(item.payload)
        if self.input_bytes + size > self.limits.max_input_bytes or size > self.spec.limits.max_request_bytes:
            self.revoke()
            raise ServiceError("Stream input byte budget exhausted", code="model_stream_budget")
        async with self._send_lock:
            self.input_bytes += size
            await self._bounded(lambda: self._stream.send(item))

    async def receive(self) -> ModelStreamEvent:
        if self._receive_lock.locked():
            raise ServiceError("Only one stream output reader is allowed", code="model_busy")
        async with self._receive_lock:
            while True:
                epoch = self._epoch
                try:
                    event = await self._bounded(self._stream.receive, idle=True)
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling() or epoch == self._epoch:
                        raise
                    self.check_admission()
                    continue
                if not isinstance(event, ModelStreamEvent):
                    raise ServiceError("Provider returned an invalid stream event", code="model_invalid_output")
                if event.epoch != self._epoch:
                    continue
                break
        try:
            self.contract.validate_result({"epoch": self._epoch}, {"kind": event.kind, "epoch": event.epoch})
        except ValueError as exc:
            raise ServiceError("Provider returned an invalid stream event", code="model_invalid_output") from exc
        if type(event.usage_tokens) is not int or event.usage_tokens < 0:
            raise ServiceError("Invalid stream usage", code="model_invalid_output")
        size = len(event.text.encode()) + len(event.payload)
        if (size > self.spec.limits.max_response_bytes
                or self.output_bytes + size > self.limits.max_output_bytes
                or self.usage_tokens + event.usage_tokens > self.limits.max_usage_tokens):
            self.revoke()
            raise ServiceError("Stream output budget exhausted", code="model_stream_budget")
        self.output_bytes += size
        self.usage_tokens += event.usage_tokens
        return event

    async def cancel(self, epoch: int) -> None:
        self.check_admission()
        if type(epoch) is not int or epoch <= self._epoch:
            raise ServiceError("Cancellation requires a new action epoch", code="model_stale_input")
        self._epoch = epoch
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._bounded(lambda: self._stream.cancel(epoch))

    def status(self) -> dict[str, Any]:
        return {"scope": asdict(self.scope), "service_id": self.spec.service_id,
                "generation": self.generation, "epoch": self._epoch,
                "input_bytes": self.input_bytes, "output_bytes": self.output_bytes,
                "usage_tokens": self.usage_tokens, "closed": self._closed}

    async def aclose(self) -> None:
        self.revoke()
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        for task in tuple(self._tasks):
            task.cancel()
        await asyncio.gather(*tuple(self._tasks), return_exceptions=True)
        try:
            await asyncio.wait_for(self._stream.aclose(), self.limits.operation_timeout_s)
        finally:
            self._owner._streams.discard(self)


async def acquire_stream(owner: Any, service_id: str, *, scope: RecordScope,
                         limits: ModelStreamLimits, resolver: MediaResolver | None = None,
                         authorize_remote: Callable[[], Awaitable[bool]] | None = None) -> ModelStreamHandle:
    """Use existing spec/task/secret/provider ownership without constructing a chat model."""
    owner._refresh_registry()
    spec = owner._specs.get(service_id)
    if owner._closed or spec is None or not spec.enabled or spec.stream is None:
        raise ServiceError("Configured stream service unavailable", service_id=service_id)
    if not all(isinstance(v, str) and 0 < len(v) <= 256 for v in asdict(scope).values()):
        raise ServiceError("Explicit stream scope required", code="model_invalid_request")
    factory = owner._registry.get_stream_factory(spec.provider)
    contract = owner.contracts.get(spec.task)
    if factory is None or spec.task not in factory.tasks or contract is None:
        raise ServiceError("Registered stream factory/task unavailable", service_id=service_id)
    if any(getattr(limits, f.name) > getattr(spec.stream, f.name) for f in fields(limits)):
        raise ServiceError("Stream limits exceed the configured declaration", code="model_stream_budget")
    capacity = sum(h.spec.service_id == service_id for h in owner._streams)
    capacity += sum(opening[0].service_id == service_id for opening in owner._stream_openings.values())
    if capacity >= spec.limits.max_inflight:
        raise ServiceError("Service stream capacity exhausted", code="model_busy")
    credential = ""
    if spec.auth_ref:
        credential = owner._resolve_secret(spec.auth_ref) if owner._resolve_secret else None
        if not credential:
            raise ServiceError("Stream credential unavailable; repair its vault reference", code="model_auth_unavailable")
    number = owner._number
    revision = owner._registry.stream_revision(spec.provider)
    revocation = owner._revocations.get(service_id, (0, ""))[0]
    # Reserve before consent or factory construction can yield.
    task = asyncio.current_task()
    owner._stream_openings[task] = (spec, factory, contract, revision)
    stream = None
    try:
        if spec.processing_location != "local":
            if not spec.allow_remote or authorize_remote is None or not await authorize_remote():
                raise ServiceError("Remote media processing requires existing egress and source consent", code="model_remote_refused")
        if (owner._closed or owner._revocations.get(service_id, (0, ""))[0] != revocation
                or owner._registry.get_stream_factory(spec.provider) is not factory
                or owner._registry.stream_revision(spec.provider) != revision
                or owner.contracts.get(spec.task) is not contract):
            raise ServiceError("Stream opening revoked", code="model_capability_removed")
        stream = await asyncio.wait_for(factory.create_stream(spec, scope=scope, credential=credential, limits=limits), limits.operation_timeout_s)
        if not isinstance(stream, ManagedModelStream):
            raise ServiceError("Factory did not return a managed stream", code="model_provider_unsupported")
        handle = ModelStreamHandle(owner, spec, factory, contract, scope, limits, stream, resolver,
                                   number, revision, revocation)
        handle.check_admission()
        owner._streams.add(handle)
        return handle
    except BaseException:
        close = getattr(stream, "aclose", None)
        if callable(close):
            async def dispose_partial() -> None:
                try:
                    await asyncio.wait_for(close(), limits.operation_timeout_s)
                except Exception:
                    logger.warning("Partial model stream cleanup failed", exc_info=True)

            cleanup = asyncio.create_task(dispose_partial())
            owner._stream_cleanup_tasks.add(cleanup)
            cleanup.add_done_callback(owner._stream_cleanup_tasks.discard)
            await asyncio.shield(cleanup)
        raise
    finally:
        owner._stream_openings.pop(task, None)
