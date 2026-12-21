# Copyright (c) Alibaba, Inc. and its affiliates.
"""Composition-root helper; service runtime and hardware remain independent ports."""
from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from dataclasses import asdict
from functools import partial
from typing import Any, Awaitable, Callable, Mapping

from leapflow.domain.events import RecordScope
from leapflow.domain.media_stream import MediaFormat, MediaPacket, MediaSource, MediaSourceTransport, MediaStreamConfig
from leapflow.domain.model_stream import ModelCameraSession, ModelCameraSessionFactory, ModelCameraSource
from leapflow.perception.media_stream import SessionMediaStore

from leapflow.domain.effect_scope import EffectScope
from leapflow.llm.services.contracts import TaskContractRegistry
from leapflow.hardware.model_qualification import ManagedModelQualification
from leapflow.hardware.transport import HardwareTransport
from leapflow.hardware.transports.model_service import build_transport
from leapflow.llm.services.protocol import ServiceError, ServiceSpec, StructuredModelClient
from leapflow.security.grants import ApprovalAuditLog


def compose_task_contracts(scope: EffectScope) -> TaskContractRegistry:
    """Compose domain contracts once; plugin withdrawal uses the existing scope."""
    from leapflow.hardware.model_contract import MODEL_TASKS
    from leapflow.hardware.service_contracts import HardwareTaskContract
    from leapflow.learning.flow_alignment import DemonstrationAlignmentContract
    from leapflow.learning.media_contract import DemonstrationCompositionContract, DemonstrationUnderstandingContract
    from leapflow.world_model.specialist_contract import INPUT_SCHEMAS, AdvisoryTaskContract

    from leapflow.domain.model_stream import StreamTaskContract
    from leapflow.llm.services.conversation import ConversationTaskContract

    registry = TaskContractRegistry()
    scope.effect(registry.register(ConversationTaskContract()))
    for task in ("asr", "tts"):
        scope.effect(registry.register(StreamTaskContract(task)))
    scope.effect(registry.register(DemonstrationUnderstandingContract()))
    scope.effect(registry.register(DemonstrationCompositionContract()))
    scope.effect(registry.register(DemonstrationAlignmentContract()))
    for task in sorted(INPUT_SCHEMAS):
        scope.effect(registry.register(AdvisoryTaskContract(task)))
    for task in sorted(MODEL_TASKS):
        scope.effect(registry.register(HardwareTaskContract(task)))
    return registry


def local_service_catalog(settings: Any, specs: tuple[ServiceSpec, ...], *, owner: Any = None) -> dict[str, Any]:
    """Use composed admission without provider construction or endpoint probes."""
    if owner is not None:
        return owner.describe(specs=specs)
    from leapflow.llm.provider_registry import get_default_registry, get_scoped_default_registry
    from leapflow.llm.services.runtime import ModelServiceRuntime

    get_scoped_default_registry()
    with EffectScope("local-model-admission") as scope:
        client = ModelServiceRuntime(get_default_registry(), specs, contracts=compose_task_contracts(scope))
        return client.describe()


def model_transport_factories(client: StructuredModelClient, settings: Any,
                              evidence_store: Callable[[], Any]) -> Mapping[str, Callable[..., HardwareTransport]]:
    """Bind one owner's factory without changing process-global transport registrations."""
    qualification = ManagedModelQualification(evidence_store, ApprovalAuditLog(settings.profile_layout.approval.audit_path))
    return {"model_service": partial(build_transport, model_services=client, qualification=qualification)}


class _HeldMediaSource:
    """Release the existing registry claim only after this consumer has closed."""

    def __init__(self, source: MediaSource, release: Callable[[], Awaitable[bool]], *,
                 check_current: Callable[[], None] | None = None) -> None:
        self.source, self.release = source, release
        self.check_current = check_current
        self._cleanup: asyncio.Task[None] | None = None

    async def read(self) -> MediaPacket:
        if self.check_current is not None:
            self.check_current()
        packet = await self.source.read()
        if self.check_current is not None:
            self.check_current()
        return packet

    async def _close(self) -> None:
        await self.source.aclose()
        await self.release()

    async def aclose(self) -> None:
        if (self._cleanup is None or self._cleanup.done()
                and (self._cleanup.cancelled() or self._cleanup.exception() is not None)):
            self._cleanup = asyncio.create_task(self._close())
        await asyncio.shield(self._cleanup)


def camera_consent_id(scope: RecordScope) -> str:
    """Keep source grants separate across profiles, workspaces and sessions."""
    return "model-camera:" + hashlib.sha256(
        "\x00".join((scope.profile_id, scope.workspace_id, scope.session_id)).encode()).hexdigest()


async def _acquire_context_source(ctx: Any, session_id: str, source: str,
                                  channel: str, format: MediaFormat) -> MediaSource:
    hardware = ctx._hardware_registry
    declaration = hardware.context(source)
    if declaration is None or declaration.transport.kind == "lhp":
        raise ServiceError("Use an admitted node-local media source; remote media needs its own adapter",
                           code="media_capability_unavailable")
    holder = f"realtime:{session_id}:{uuid.uuid4().hex}"
    hardware.hold(source, holder)
    try:
        transport = await hardware.transport(source)
        if hardware.context(source) != declaration:
            raise ServiceError("Source declaration changed during resolution", code="media_source_changed")
        if not isinstance(transport, MediaSourceTransport):
            raise ServiceError("Device has no node-local stream-source capability; use its snapshot path",
                               code="media_capability_unavailable")
        config = MediaStreamConfig.from_json(ctx.settings.realtime_stream)
        max_bytes = config.max_bytes
        if format.modality == "audio":
            max_bytes = min(max_bytes, int(config.reference_ttl_s * format.sample_rate * format.channels * 2))
        capture = await transport.open_media_source(channel, format=format,
            timeout_s=config.operation_timeout_s, max_bytes=max_bytes)
        def current() -> None:
            if hardware.context(source) != declaration:
                raise ServiceError("Source declaration changed; close and re-admit it", code="media_source_changed")
        return _HeldMediaSource(capture, lambda: hardware.release_hold(source, holder), check_current=current)
    except BaseException:
        try:
            await hardware.release_hold(source, holder)
        except Exception as cleanup:
            raise ServiceError("Source disposal is unverified; reconcile the named session before Start",
                               code="media_cleanup_failed", category="external_side_effect",
                               side_effect_state="unknown") from cleanup
        raise


def compose_model_camera_factory(ctx: Any) -> ModelCameraSessionFactory:
    """Bind local model camera composition; construction never opens hardware."""
    from leapflow.llm.services.fusion import ModelCameraFusionFactory
    from leapflow.monitor.signal_noise import SignalNoiseConfig, SignalNoiseGate
    from leapflow.daemon.service import _consent_for_observation

    declarations: dict[RecordScope, dict[str, Any]] = {}
    async def authorize(scope: RecordScope, sources: tuple[ModelCameraSource, ...]) -> bool:
        hardware = ctx._hardware_registry
        if hardware is None:
            raise ServiceError("Node hardware is unavailable", code="media_capability_unavailable")
        snapshot = {source.source: hardware.context(source.source) for source in sources}
        # Feasibility of the whole source set precedes any human attention or capture.
        if any(declaration is None or declaration.transport.kind == "lhp" for declaration in snapshot.values()):
            raise ServiceError("Select admitted cameras local to the model node", code="media_capability_unavailable")
        for source in sources:
            if snapshot[source.source].channel(source.channel) is None:
                raise ServiceError("Selected model camera channel is undeclared", code="media_capability_unavailable")
        # Grants must not cross workspaces even if clients chose identical session IDs.
        consent_id = camera_consent_id(scope)
        # Publish only a digest, never private device paths/transport credentials.
        declaration_digest = hashlib.sha256(json.dumps(
            {name: declaration.to_dict() for name, declaration in snapshot.items()},
            sort_keys=True, allow_nan=False).encode()).hexdigest()
        binding = {"scope": asdict(scope), "sources": [asdict(source) for source in sources],
                   "declarations_sha256": declaration_digest}
        for source in sources:
            refusal = await _consent_for_observation(ctx, hardware, source.source, source.channel,
                                                    session_id=consent_id, approval_binding=binding)
            if refusal is not None:
                raise ServiceError(refusal["error"], code=refusal["code"], category="security")
        if any(hardware.context(name) != declaration for name, declaration in snapshot.items()):
            raise ServiceError("Camera declarations changed during consent", code="media_source_changed")
        declarations[scope] = snapshot
        return True

    async def acquire(scope: RecordScope, source: ModelCameraSource) -> MediaSource:
        snapshot = declarations[scope]
        if ctx._hardware_registry.context(source.source) != snapshot[source.source]:
            raise ServiceError("Camera declaration changed before acquisition", code="media_source_changed")
        return await _acquire_context_source(ctx, scope.session_id, source.source, source.channel, source.format)

    def store(scope: RecordScope) -> SessionMediaStore:
        # The authorization snapshot is only needed across synchronous factory open.
        return SessionMediaStore(scope, ctx.event_bus,
            SignalNoiseGate(SignalNoiseConfig.from_settings(ctx.settings)),
            MediaStreamConfig.from_json(ctx.settings.realtime_stream))

    class CameraFactory(ModelCameraFusionFactory):
        async def open(self, *, scope: RecordScope, sources: tuple[ModelCameraSource, ...],
                       check_admission: Callable[[], None]) -> ModelCameraSession:
            if self._closed or scope in self._sessions or scope in self._opening:
                raise ServiceError("This camera session still owns admission or cleanup", code="media_busy")
            try:
                return await super().open(scope=scope, sources=sources, check_admission=check_admission)
            finally:
                declarations.pop(scope, None)

    return CameraFactory(store_factory=store, authorize=authorize, acquire=acquire)
