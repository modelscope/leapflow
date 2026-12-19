# Copyright (c) Alibaba, Inc. and its affiliates.
"""Generation-pinned specialist calls and optional owned stateful streams."""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Awaitable, Callable, Mapping

from leapflow.domain.events import RecordScope
from leapflow.domain.media_stream import MediaResolver
from leapflow.domain.model_stream import ModelCameraSessionFactory, ModelCameraSource, ModelConversationTransport, ModelMediaAdmission, ModelStreamLimits
from leapflow.llm.services.stream import ModelStreamHandle

import httpx

from leapflow.llm.base import AsyncCloseableProvider, LLMChatResponse, LLMProvider
from leapflow.llm.provider_registry import LLMProviderPlugin, LLMProviderRegistry
from leapflow.security.redact import redact_sensitive_text
from leapflow.domain.effect_scope import EffectScope
from leapflow.llm.services.codec import JsonCodec, ResultRefused, estimate_wire_tokens, strict_wire_schema
from leapflow.llm.services.contracts import RegisteredContract, TaskContract, TaskContractRegistry
from leapflow.llm.services.http_client import build_client
from leapflow.llm.services.telemetry import (
    InferenceAttempt, capture_inference, current_capture, freeze_usage, record_attempt, record_phase,
)
from leapflow.llm.services.protocol import (
    PrimaryOperation, ServiceCodec, ServiceError, ServiceSpec, StructuredResult, Validator, canonical,
)

logger = logging.getLogger(__name__)
SecretResolver = Callable[[str], str | None]
ClientFactory = Callable[[ServiceSpec], httpx.AsyncClient]
_wire_refusal: contextvars.ContextVar[Exception | None] = contextvars.ContextVar("model_wire_refusal", default=None)
# Below this a squeezed structured answer would truncate; refuse the request instead.
MIN_OUTPUT_TOKENS = 4096


def _provider_failure(exc: Exception, service_id: str) -> ServiceError | None:
    """Classify transport/SDK failures by type, never by model-generated message text."""
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, ServiceError):
            return cause
        cause = cause.__cause__
    if isinstance(exc, httpx.TransportError):
        return ServiceError("Model connection failed; check the endpoint", service_id=service_id,
                            code="model_connection_failed", recoverable=True)
    if type(exc).__module__.split(".")[0] in {"openai", "anthropic"}:
        status = getattr(exc, "status_code", None)
        retryable = status in {408, 429, 500, 502, 503, 504} or type(exc).__name__ in {
            "APIConnectionError", "APITimeoutError",
        }
        # SDK error bodies may contain request data. Retain only the bounded,
        # redacted diagnostic message, never headers, URLs or the complete body.
        body = getattr(exc, "body", None)
        error = body.get("error", body) if isinstance(body, dict) else None
        message = error.get("message", "") if isinstance(error, dict) else ""
        reason = " ".join(redact_sensitive_text(message, force=True).split())[:240] if isinstance(message, str) else ""
        logger.warning("Model provider failure service=%s status=%s error_type=%s reason=%s",
                       service_id, status, type(exc).__name__, reason)
        return ServiceError("Model provider refused or could not complete the request; check configuration",
                            service_id=service_id, code="model_provider_failed", recoverable=retryable,
                            reason=reason)
    return None


@dataclass(frozen=True)
class _Construction:
    plugin: LLMProviderPlugin
    provider_revision: int
    codec: ServiceCodec
    codec_revision: int
    contract: RegisteredContract


@dataclass
class _Generation:
    spec: ServiceSpec
    number: int
    codec: ServiceCodec
    provider: LLMProvider
    client: httpx.AsyncClient
    semaphore: asyncio.Semaphore
    provider_revision: int
    contract: RegisteredContract
    codec_revision: int
    revocation_epoch: int = 0
    references: int = 0
    admitted: int = 0
    revoked: str = ""
    closed: bool = False
    primary_epoch: int | None = None
    primary_credential: str = field(default="", repr=False)
    primary_credential_epoch: int = 0

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            await self.provider.aclose()  # Managed contract verified at construction.
        finally:
            await self.client.aclose()


class ModelServiceRuntime:
    """One profile owner; catalog reads are cached and never perform network I/O.

    Call state lives on each handle, not in this shared owner. Configuration and
    provider registry changes affect future acquisition only, except disable/removal
    which irreversibly revoke existing admission and result delivery. Releasing the last
    handle closes the generation's clients; the owner closes all remaining handles
    at shutdown, after physical consumers have stopped. This existing orchestrator
    exceeds the file soft limit because primary/specialist generations share one
    admission and accounting boundary; camera lifecycle is delegated to fusion.py.
    """

    def __init__(self, registry: LLMProviderRegistry, specs: tuple[ServiceSpec, ...] = (), *,
                 resolve_secret: SecretResolver | None = None,
                 client_factory: ClientFactory = build_client,
                 revision: object = None,
                 contracts: TaskContractRegistry | None = None,
                 cache_layout: Any = None, profile_id: str = "",
                 camera_factory: ModelCameraSessionFactory | None = None) -> None:
        self._registry = registry
        self._specs = {spec.service_id: spec for spec in specs}
        self._resolve_secret = resolve_secret
        self._client_factory = client_factory
        self._revision = revision
        self._registry_version = registry.version
        self._number = 1
        self._codecs: dict[str, ServiceCodec] = {"json.v1": JsonCodec()}
        self._codec_revisions = {"json.v1": JsonCodec.revision}
        self._contract_scope = EffectScope("model-task-contracts")
        if contracts is None:
            from leapflow.llm.services.composition import compose_task_contracts
            contracts = compose_task_contracts(self._contract_scope)
        self.contracts = contracts
        self._contract_version = contracts.version
        self._generations: dict[tuple[str, int], _Generation] = {}
        # Persist revocation even after the last handle releases its generation.
        self._revocations: dict[str, tuple[int, str]] = {}
        self._handles: set[ModelServiceHandle] = set()
        self._streams: set[ModelStreamHandle] = set()
        self._camera_factory = camera_factory
        self._media_admission: ModelMediaAdmission | None = None
        self._camera_conversations: dict[tuple[str, RecordScope], Any] = {}
        self._camera_openings: set[asyncio.Task[Any]] = set()
        self._stream_openings: dict[asyncio.Task[Any], tuple[ServiceSpec, Any, Any, int]] = {}
        self._stream_cleanup_tasks: set[asyncio.Task[None]] = set()
        self._stream_generations: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self._stream_generation_closures: dict[tuple[Any, ...], asyncio.Task[None]] = {}
        self._contract_scope.effect(registry.subscribe_stream_changes(self._revoke_streams))
        self._contract_scope.effect(contracts.subscribe_changes(self._revoke_streams))
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None
        self._primary: Any = None
        self._primary_epoch = 0
        self._primary_credential_revocations: dict[str, int] = {}
        self._cache_layout, self._profile_id = cache_layout, profile_id
        from leapflow.llm.services.serving import ModelDeployment

        self._deployment = ModelDeployment(self)

    def bind_camera_factory(self, factory: ModelCameraSessionFactory) -> None:
        """Bind once after hardware/approval composition, without opening any device."""
        if self._closed or self._camera_factory is not None or not isinstance(factory, ModelCameraSessionFactory):
            raise ServiceError("Camera composition must be bound once on an open model owner", code="model_busy")
        self._camera_factory = factory

    def bind_media_admission(self, admission: ModelMediaAdmission) -> None:
        """Bind a setup-only consent route on this owner, never on global providers."""
        if self._closed or self._media_admission is not None or not isinstance(admission, ModelMediaAdmission):
            raise ServiceError("Media admission must be bound once on an open model owner", code="model_busy")
        self._media_admission = admission

    @classmethod
    def from_settings(cls, settings: Any, *, include_primary: bool = True,
                      **primary_dependencies: Any) -> ModelServiceRuntime:
        """Compose a profile owner without endpoint I/O or credential materialization."""
        from leapflow.llm.provider_registry import get_default_registry, get_scoped_default_registry
        from leapflow.security.secrets import ScopedSecretResolver

        # Discover once at composition and adopt provider fibers. Never rediscover
        # from acquire(): a deliberately removed capability must stay unavailable.
        primary = cls.prepare_primary(settings, **primary_dependencies) if include_primary else None
        get_scoped_default_registry()
        resolver = ScopedSecretResolver(settings.layout, settings.profile_layout)
        owner = cls(get_default_registry(), settings.llm_services, resolve_secret=resolver.get,
                    revision=cls.secret_revision(settings), cache_layout=settings.profile_layout.cache,
                    profile_id=settings.profile_layout.profile_id)
        owner.publish_primary(primary)
        return owner

    @staticmethod
    def secret_revision(settings: Any) -> object:
        from leapflow.config_loader import config_signature

        profile, shared = settings.profile_layout.secrets, settings.layout.global_secrets
        return config_signature((profile.vault_path, profile.key_path, shared.vault_path, shared.key_path))

    @staticmethod
    def prepare_primary(settings: Any, **dependencies: Any) -> Any:
        """Prepare an optional primary snapshot; explicit configurations remain validated."""
        from leapflow.llm.services.primary import PrimaryConfiguration

        if not any(value.strip() for value in (settings.llm_base_url, settings.llm_model, settings.llm_api_key)):
            return None
        return PrimaryConfiguration.from_settings(settings, **dependencies)

    def publish_primary(self, config: Any) -> None:
        if self._closed:
            raise RuntimeError("Model service owner is closed")
        if config == self._primary:
            # Public identity equality deliberately excludes private dependencies.
            # Future imports must still receive a newly prepared credential pool.
            self._primary = config
            return
        old_keys = set(self._primary.credentials) if self._primary is not None else set()
        new_keys = set(config.credentials) if config is not None else set()
        for credential in old_keys - new_keys:
            self._primary_credential_revocations[credential] = self._primary_credential_revocations.get(credential, 0) + 1
        if config is None or not new_keys or config.binding.vision_mode == "false":
            self._primary_epoch += 1
        self._primary = config

    async def acquire_primary_operation(self, tasks: tuple[str, ...], *, limits: Any,
                                        charge_request: Callable[[int], None]) -> PrimaryOperation:
        """Pin every task before construction yields; no service discovery or failover."""
        from leapflow.llm.services.primary import PrimaryModelOperation

        self._refresh_registry()
        config, epoch = self._primary, self._primary_epoch
        if self._closed or config is None:
            raise ServiceError("Primary multimodal model is unavailable; configure the primary LLM before visual learning")
        if config.binding.vision_mode == "false":
            raise ServiceError("Primary multimodal model is unavailable; qualify its image capability")
        credential = config.select_credential()
        credential_epoch = self._primary_credential_revocations.get(credential, 0)
        specs = tuple(config.spec(task, limits) for task in tasks)
        contracts = tuple(self.contracts.get(task) for task in tasks)
        if any(contract is None or contract.classification != "read_only" for contract in contracts):
            raise ServiceError("A primary learning task contract is unavailable")
        if not tasks or len(set(tasks)) != len(tasks):
            raise ServiceError("Primary acquisition requires distinct registered tasks")
        bases = tuple(self._construction(spec, contract) for spec, contract in zip(specs, contracts))
        self._number += 1
        number = self._number
        handles: dict[str, ModelServiceHandle] = {}
        try:
            for spec, basis in zip(specs, bases):
                generation = await self._construct(spec, credential=credential, basis=basis,
                                                   number=number, wire_profile=config.binding.wire_profile)
                generation.primary_epoch = epoch
                generation.primary_credential = credential
                generation.primary_credential_epoch = credential_epoch
                self._generations[(spec.service_id, number)] = generation
                generation.references += 1
                handle = ModelServiceHandle(self, generation)
                handle.charge_request = charge_request
                generation.client.event_hooks.setdefault("request", []).append(handle._charge_wire_request)
                handles[spec.task] = handle
                self._handles.add(handle)
                handle.check_admission()
            return PrimaryModelOperation(config, handles)
        except BaseException:
            await PrimaryModelOperation(config, handles).aclose()
            raise

    def register_codec(self, name: str, codec: ServiceCodec) -> Callable[[], None]:
        """Return undo for the registering plugin's existing EffectScope."""
        if self._closed or name in self._codecs or not isinstance(codec, ServiceCodec):
            raise ValueError("Codec registration requires a unique name and a live codec")
        self._codecs[name] = codec
        self._number += 1
        self._codec_revisions[name] = self._number

        def undo() -> None:
            if self._codecs.get(name) is codec:
                del self._codecs[name]
                self._number += 1

        return undo

    def register_contract(self, contract: TaskContract) -> Callable[[], None]:
        """Registration undo is owned by the caller's plugin EffectScope."""
        if self._closed:
            raise ValueError("Task registration requires a live service owner")
        return self.contracts.register(contract)

    def admission_problem(self, spec: ServiceSpec) -> str:
        """Single composed capability check for runtime, CLI, and chat; no I/O."""
        if self._closed:
            return "owner_closed"
        if spec.stream is not None:
            factory = self._registry.get_stream_factory(spec.provider)
            if factory is None or spec.task not in factory.tasks:
                return "stream_factory_unavailable"
            return "" if self.contracts.get(spec.task) is not None else "contract_unavailable"
        if self._registry.get_plugin(spec.provider) is None:
            return "provider_unavailable"
        codec = self._codecs.get(spec.codec)
        if codec is None:
            return "codec_unavailable"
        contract = self.contracts.get(spec.task)
        if contract is None:
            return "contract_unavailable"
        if spec.provider == "anthropic" and "seed" in spec.declaration().get("request_options", {}):
            return "provider_options_unsupported"
        if spec.output == "json_schema" and isinstance(codec, JsonCodec):
            try:
                strict_wire_schema(contract.schemas()[1])
            except ValueError:
                return "strict_schema_unrepresentable"
        return ""

    def publish(self, specs: tuple[ServiceSpec, ...], *, revision: object = None) -> bool:
        """Atomically publish a previously validated immutable snapshot without probing."""
        if self._closed:
            raise RuntimeError("Model service owner is closed")
        updated = {spec.service_id: spec for spec in specs}
        if updated == self._specs and revision == self._revision:
            return False
        for name in self._specs:
            current = updated.get(name)
            if current is None or not current.enabled:
                epoch, _ = self._revocations.get(name, (0, ""))
                self._revocations[name] = (epoch + 1, "model_service_disabled" if current is not None
                                          else "model_capability_removed")
        for generation in self._generations.values():
            if generation.primary_epoch is not None:
                continue
            current = updated.get(generation.spec.service_id)
            if not generation.revoked and (current is None or not current.enabled):
                generation.revoked = "model_service_disabled" if current is not None else "model_capability_removed"
        self._deployment.revoke(updated)
        self._specs, self._revision = updated, revision
        self._number += 1
        self._revoke_streams()
        return True

    def _revoke_streams(self) -> None:
        from leapflow.llm.services.stream import retire_stream_generations

        retire_stream_generations(self)
        for task, (spec, factory, contract, revision) in tuple(self._stream_openings.items()):
            current = self._specs.get(spec.service_id)
            if (self._closed or current is None or not current.enabled
                    or self._registry.get_stream_factory(spec.provider) is not factory
                    or self._registry.stream_revision(spec.provider) != revision
                    or self.contracts.get(spec.task) is not contract):
                task.cancel()
        for handle in tuple(self._streams):
            try:
                handle.check_admission()
            except ServiceError:
                handle.revoke()

    async def acquire_stream(self, service_id: str, *, scope: RecordScope,
                             limits: ModelStreamLimits | None = None,
                             resolver: MediaResolver | None = None,
                             authorize_remote: Callable[[], Awaitable[bool]] | None = None) -> ModelStreamHandle:
        from leapflow.llm.services.stream import acquire_stream

        spec = self._specs.get(service_id)
        if spec is None or spec.stream is None:
            raise ServiceError("Service has no declared streaming capability", service_id=service_id)
        return await acquire_stream(self, service_id, scope=scope, limits=limits or spec.stream,
                                    resolver=resolver, authorize_remote=authorize_remote)

    def _refresh_registry(self) -> None:
        if self._registry_version != self._registry.version:
            self._registry_version = self._registry.version
            self._number += 1
        if self._contract_version != self.contracts.version:
            self._contract_version = self.contracts.version
            self._number += 1

    def describe(self, service_id: str = "", *, specs: tuple[ServiceSpec, ...] | None = None) -> dict[str, Any]:
        """Describe configuration availability, not live endpoint health or session usage."""
        self._refresh_registry()
        catalog = []
        entries = self._specs if specs is None else {spec.service_id: spec for spec in specs}
        for name, spec in sorted(entries.items()):
            if service_id and name != service_id:
                continue
            provider_available = (self._registry.get_stream_factory(spec.provider) is not None
                                  if spec.stream is not None else self._registry.get_plugin(spec.provider) is not None)
            problem = self.admission_problem(spec)
            contract = self.contracts.get(spec.task)
            available = spec.enabled and not problem
            catalog.append({"id": name, "provider": spec.provider, "model": spec.model,
                            "task": spec.task, "codec": spec.codec, "identity_mode": spec.identity_mode,
                            "processing_location": spec.processing_location,
                            "media": spec.media.to_dict(), "stream": asdict(spec.stream) if spec.stream else None,
                            "conversation": asdict(spec.conversation) if spec.conversation else None,
                            "configured": True, "enabled": spec.enabled,
                            "provider_available": provider_available, "available": available, "usable": available,
                            "unavailable_reason": "disabled" if not spec.enabled else problem,
                            "capability_problem": problem,
                            "generation": self._number, "codec_revision": self._codec_revisions.get(spec.codec),
                            "contract_revision": contract.revision if contract else None,
                            "contract_generation": contract.number if contract else None,
                            "classification": contract.classification if contract else None,
                            "capability_description": contract.description if contract else None,
                            "input_schema": contract.schemas()[0] if contract else None,
                            "output_schema": contract.schemas()[1] if contract else None,
                            "health": "not_probed", "deployment": self._deployment.describe(name),
                            "artifact": asdict(spec.artifact) if spec.artifact else None,
                            "runtime": asdict(spec.runtime) if spec.runtime else None,
                            "media_endpoint": asdict(spec.media_endpoint) if spec.media_endpoint else None})
        return {"services": catalog, "generation": self._number}

    async def model_operation(self, operation: str, service_id: str) -> dict[str, Any]:
        """Explicit lifecycle action; never invoked by acquisition or daemon startup."""
        if operation == "stop" and any(handle.spec.service_id == service_id for handle in (*self._handles, *self._streams)):
            raise ServiceError("Close the service's active sessions before stopping its owned process", code="model_busy")
        return await self._deployment.operate(operation, service_id)

    async def acquire_conversation(self, service_id: str, *, scope: RecordScope,
                                   authorize_remote: Callable[[], Awaitable[bool]] | None = None,
                                   camera_sources: tuple[ModelCameraSource, ...] = ()) -> Any:
        """Acquire on this catalog; nonlocal media needs explicit destination consent."""
        from leapflow.llm.services.config import is_loopback
        from leapflow.llm.services.conversation import ConversationProvider
        from urllib.parse import urlsplit

        handle = await self.acquire(service_id)
        try:
            spec = handle.spec
            if spec.conversation is None or spec.output != "conversation":
                raise ServiceError("Select a declared conversational model service", service_id=service_id)
            destination = spec.media_endpoint.url if spec.media_endpoint and spec.media_endpoint.mode == "connect" else spec.base_url
            if not is_loopback(urlsplit(destination).hostname or "") or spec.processing_location != "local":
                if not spec.allow_remote or authorize_remote is None or not await authorize_remote():
                    raise ServiceError("Conversational media destination is not admitted", code="permission_denied", category="security")
                if self._specs.get(service_id) != spec:
                    raise ServiceError("Conversational destination changed during consent", code="model_capability_removed")
            handle.check_admission()
            provider = ConversationProvider(handle, scope, authorize_remote=authorize_remote)
            if spec.media_endpoint is not None and spec.media_endpoint.mode == "connect":
                from leapflow.llm.services.media import attach_media_client

                await attach_media_client(self, provider, camera_sources)
            elif camera_sources:
                from leapflow.llm.services.fusion import attach_cameras

                await attach_cameras(self, provider, camera_sources)
            return provider
        except BaseException:
            if not any(provider.handle is handle for provider in self._camera_conversations.values()):
                await handle.aclose()
            raise

    async def acquire(self, service_id: str) -> ModelServiceHandle:
        """Acquire a pinned provider/codec snapshot; construction does not call the endpoint."""
        self._refresh_registry()
        spec = self._specs.get(service_id)
        if self._closed or spec is None:
            raise ServiceError("Service unavailable; use config llm services show/set", service_id=service_id)
        if spec.stream is not None:
            raise ServiceError("Stateful services require acquire_stream, not stateless invoke", service_id=service_id)
        if not spec.enabled:
            raise ServiceError("Service is disabled; use config llm services enable to admit new calls",
                               service_id=service_id, code="model_service_disabled")
        problem = self.admission_problem(spec)
        if problem:
            raise ServiceError(f"Service admission refused ({problem}); select a registered compatible capability/output mode",
                               service_id=service_id)
        key = (service_id, self._number)
        generation = self._generations.get(key)
        if generation is None:
            generation = await self._construct(spec)
            # Construction has no awaits on success; acquisitions cannot interleave.
            self._generations[key] = generation
        generation.references += 1
        handle = ModelServiceHandle(self, generation)
        self._handles.add(handle)
        return handle

    def _construction(self, spec: ServiceSpec, contract: RegisteredContract | None = None) -> _Construction:
        problem = self.admission_problem(spec)
        if problem:
            raise ServiceError(f"Service admission refused ({problem})", service_id=spec.service_id)
        return _Construction(self._registry.get_plugin(spec.provider),
                             self._registry.provider_revision(spec.provider), self._codecs[spec.codec],
                             self._codec_revisions[spec.codec], contract or self.contracts.get(spec.task))

    async def _construct(self, spec: ServiceSpec, *, credential: str | None = None,
                         basis: _Construction | None = None, number: int | None = None,
                         wire_profile: str = "generic") -> _Generation:
        basis = basis or self._construction(spec)
        api_key = credential or "no-auth"
        if credential is None and spec.auth_ref:
            api_key = self._resolve_secret(spec.auth_ref) if self._resolve_secret else None
            if not api_key:
                raise ServiceError("Service credential unavailable; repair its vault reference",
                                   service_id=spec.service_id, code="model_auth_unavailable")
        client = self._client_factory(spec)
        try:
            provider = basis.plugin.create_provider({
                "api_key": api_key, "base_url": spec.base_url, "model": spec.model,
                "max_retries": 1, "timeout_s": spec.limits.deadline_s,
                "max_tokens": spec.limits.max_output_tokens, "wire_profile": wire_profile,
                "async_http_client": client,
            })
            if not isinstance(provider, AsyncCloseableProvider):
                raise ServiceError("Provider does not support owned async clients", service_id=spec.service_id,
                                   code="model_provider_unsupported")
        except (ImportError, LookupError, ValueError) as exc:
            await client.aclose()
            raise ServiceError("Provider cannot be constructed; check SDK and declaration",
                               service_id=spec.service_id) from exc
        except Exception:
            await client.aclose()
            raise
        return _Generation(spec, self._number if number is None else number, basis.codec, provider, client,
                           asyncio.Semaphore(spec.limits.max_inflight),
                           basis.provider_revision, basis.contract, basis.codec_revision,
                           self._revocations.get(spec.service_id, (0, ""))[0])

    async def _release(self, handle: ModelServiceHandle) -> None:
        self._handles.discard(handle)
        generation = handle._generation
        generation.references -= 1
        if generation.references == 0:
            self._generations.pop((generation.spec.service_id, generation.number), None)
            await generation.close()

    async def aclose(self) -> None:
        """Cancel outstanding advisory calls, then release every owned connection."""
        self._closed = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close_handles())
        await asyncio.shield(self._close_task)

    async def _close_handles(self) -> None:
        openings = (*tuple(self._stream_openings), *tuple(self._camera_openings))
        for task in openings:
            task.cancel()
        await asyncio.gather(*openings, return_exceptions=True)
        await self._deployment.close_media()
        # Camera consumers must dispose before their generation or serving child.
        camera_results = await asyncio.gather(*(provider.aclose() for provider in tuple(self._camera_conversations.values())),
                                              return_exceptions=True)
        for result in camera_results:
            if isinstance(result, BaseException):
                raise result
        if self._camera_factory is not None:
            await self._camera_factory.aclose()
        results = await asyncio.gather(*(handle.aclose() for handle in (*self._handles, *self._streams)),
                                       return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                logger.warning("Model service cleanup failed", exc_info=(type(result), result, result.__traceback__))
        from leapflow.llm.services.stream import close_stream_generations

        await close_stream_generations(self)
        await self._deployment.aclose()
        self._contract_scope.dispose()


class ModelServiceHandle:
    """A consumer's immutable admission snapshot and cancellation ownership."""

    def __init__(self, owner: ModelServiceRuntime, generation: _Generation) -> None:
        self._owner = owner
        self._generation = generation
        self.charge_request: Callable[[int], None] | None = None
        self.conversation_transport: ModelConversationTransport | None = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None

    @property
    def spec(self) -> ServiceSpec:
        return self._generation.spec

    @property
    def generation(self) -> int:
        return self._generation.number

    @property
    def contract(self) -> RegisteredContract:
        return self._generation.contract

    @property
    def codec_revision(self) -> int:
        return self._generation.codec_revision

    async def chat(self, messages: list[dict[str, Any]], **options: Any) -> LLMChatResponse:
        from leapflow.llm.services.conversation import chat

        return await chat(self, messages, options)

    async def invoke(self, request: Mapping[str, Any], schema: Mapping[str, Any], *,
                     validate: Validator | None = None) -> StructuredResult:
        if self.spec.conversation is not None:
            raise ServiceError("Conversational output requires the session chat path", code="model_invalid_request")
        call_id = uuid.uuid4().hex
        request, feedback, passes, last_reason = dict(request), "", 0, ""
        with capture_inference(provider_accounting=False) as capture:
            # A refused answer is shown its reason and validated again like the first. A repair that
            # comes back as broken JSON says nothing about the content, so it earns one more
            # pass; so does one that trips a different rule, because that is progress. The same
            # semantic refusal twice is the model's considered answer and stands.
            while True:
                try:
                    result = await self._invoke_bounded(request, schema, validate=validate, call_id=call_id,
                                                        attempt_offset=self.spec.limits.attempts * passes)
                    break
                except ServiceError as exc:
                    if (validate is None or exc.failure.code != "model_invalid_output"
                            or not exc.failure.recoverable or passes >= 3
                            or passes and exc.reason == last_reason):
                        raise
                    last_reason = exc.reason
                    passes += 1
                    feedback = f"{feedback} | {exc.reason}" if feedback else exc.reason
                    request = {**request, "_result_feedback": feedback,
                               "_refused_result": exc.refused_result if isinstance(exc.refused_result, Mapping) else None}
        return replace(result, call_id=call_id, attempts=tuple(capture.attempts))

    async def _invoke_bounded(self, request: Mapping[str, Any], schema: Mapping[str, Any], *,
                              validate: Validator | None, call_id: str, attempt_offset: int = 0) -> StructuredResult:
        start = time.monotonic()
        gen = self._generation
        if self._closed or gen.closed:
            raise ServiceError("Service handle closed; acquire a new snapshot", service_id=self.spec.service_id)
        self.check_admission()
        if gen.admitted >= self.spec.limits.max_inflight + self.spec.limits.max_queue:
            raise ServiceError("Service busy; wait for the admitted request to finish",
                               service_id=self.spec.service_id, code="model_busy", recoverable=True)
        gen.admitted += 1
        task = asyncio.create_task(self._invoke(request, schema, validate, start, call_id, attempt_offset))
        self._tasks.add(task)
        try:
            result = await asyncio.wait_for(task, timeout=self.spec.limits.deadline_s)
            self.check_admission()
            return result
        except asyncio.TimeoutError as exc:
            raise ServiceError("Model deadline exhausted; check latency or increase the declared budget",
                               service_id=self.spec.service_id, code="model_timeout", recoverable=True) from exc
        finally:
            self._tasks.discard(task)
            gen.admitted -= 1

    def check_admission(self) -> None:
        """Refuse revoked snapshots, including after a later re-enable; never preempt CUDA."""
        if self._closed or self._generation.closed:
            raise ServiceError("Service handle closed; acquire a new snapshot", service_id=self.spec.service_id)
        self.check_result_eligibility()

    def check_result_eligibility(self) -> None:
        """Check delivery after owned cleanup, without reopening a closed handle."""
        if (self._generation.primary_epoch is not None
                and (self._generation.primary_epoch != self._owner._primary_epoch
                     or self._generation.primary_credential_epoch != self._owner._primary_credential_revocations.get(
                         self._generation.primary_credential, 0))):
            raise ServiceError("Primary image or credential admission was revoked; retry with a fresh configuration",
                               service_id=self.spec.service_id, code="model_capability_removed")
        epoch, reason = self._owner._revocations.get(self.spec.service_id, (0, ""))
        revoked = self._generation.revoked or (reason if epoch != self._generation.revocation_epoch else "")
        if revoked:
            raise ServiceError("Service admission was revoked; use config llm services show/enable and acquire a fresh handle",
                               service_id=self.spec.service_id, code=revoked)
        if self._owner._closed:
            raise ServiceError("Service owner closed; result delivery refused", service_id=self.spec.service_id)
        if (self._owner._registry.get_plugin(self.spec.provider) is None
                or self._owner._registry.provider_revision(self.spec.provider) != self._generation.provider_revision
                or self._owner._codecs.get(self.spec.codec) is not self._generation.codec
                or self._owner._codec_revisions.get(self.spec.codec) != self._generation.codec_revision
                or self._owner.contracts.get(self.spec.task) is not self._generation.contract):
            raise ServiceError("Pinned service capability was removed or replaced; stop and re-admit the consumer",
                               service_id=self.spec.service_id, code="model_capability_removed")

    async def _invoke(self, request: Mapping[str, Any], schema: Mapping[str, Any],
                      validate: Validator | None, start: float, call_id: str, attempt_offset: int = 0) -> StructuredResult:
        spec, gen = self.spec, self._generation
        async with gen.semaphore:
            queue_ms = (time.monotonic() - start) * 1000
            record_phase("queue_ms", queue_ms)
            encoding_started = time.monotonic()
            self.check_admission()
            try:
                # Bound input before expensive provider shaping/decoding; worker results
                # are discarded on cancellation and can never become action chunks.
                if len(canonical(request).encode()) > spec.limits.max_request_bytes:
                    raise ValueError("request exceeds byte budget")
                messages, options = await asyncio.to_thread(gen.codec.encode, spec, request, schema)
            except ValueError as exc:
                raise ServiceError("Invalid or oversized model request", service_id=spec.service_id,
                                   code="model_invalid_request") from exc
            finally:
                encoding_ms = (time.monotonic() - encoding_started) * 1000
                record_phase("encoding_ms", encoding_ms)
            self.check_admission()
            response = await self._call(messages, options, call_id, attempt_offset)
            self.check_admission()
            validation_started = time.monotonic()
            refused: Mapping[str, Any] | None = None
            try:
                payload = await asyncio.to_thread(gen.codec.decode, spec, response, schema)
                self.check_admission()
                refused = payload
                if validate is not None:
                    await asyncio.to_thread(validate, payload)
                    self.check_admission()
                encoded = canonical(payload)
                if len(encoded.encode()) > spec.limits.max_response_bytes:
                    raise ValueError("decoded result exceeds byte budget")
            except ValueError as exc:
                # The validator's own reason is fixed contract text or a schema path,
                # never private response text; truncation cannot be repaired by feedback.
                refused = exc.result if isinstance(exc, ResultRefused) else refused
                reason = f"{type(exc).__name__}: {exc}"[:240]
                if isinstance(exc, json.JSONDecodeError) and exc.msg == "Extra data":
                    # Classify, never quote: prose after the object is commentary, a second
                    # value is an ambiguous answer. Either way the log says which occurred.
                    trailing = response.content[exc.pos:].lstrip()
                    reason += f"; trailing content: {len(trailing)} chars, " \
                              f"{'another JSON value' if trailing[:1] in '{[' else 'non-JSON text'}"
                truncated = response.finish_reason in {"length", "max_tokens"}
                # Describe bounded transport status, never log private response text.
                logger.warning("Model result rejected service=%s finish=%s error_type=%s text_chars=%d reasoning_chars=%d reason=%s",
                               spec.service_id, response.finish_reason, type(exc).__name__,
                               len(response.content), len(response.thinking_content or ""), reason)
                detail = ("Model output was truncated; narrow the selected lesson or configure an admitted output allowance"
                          if truncated else
                          "Model output was filtered; use an allowed source or clarify the requested lesson"
                          if response.finish_reason == "content_filter" else
                          "Model result was refused by its task contract")
                raise ServiceError(f"{detail} ({reason})", service_id=spec.service_id, code="model_invalid_output",
                                   recoverable=not truncated, refused_result=refused, reason=reason) from exc
            finally:
                validation_ms = (time.monotonic() - validation_started) * 1000
                record_phase("validation_ms", validation_ms)
            self.check_admission()
            if time.monotonic() - start >= spec.limits.deadline_s:
                raise asyncio.TimeoutError()
            return StructuredResult(encoded, spec.service_id, gen.number, response.model or spec.model,
                                    spec.identity_mode, (time.monotonic() - start) * 1000,
                                    freeze_usage(response.usage),
                                    timing_json=canonical({"queue_ms": queue_ms, "encoding_ms": encoding_ms,
                                        "validation_ms": validation_ms}))

    async def probe(self, messages: list[dict[str, Any]], options: dict[str, Any]) -> LLMChatResponse:
        """Owned synthetic capability request; caller authorizes the pinned endpoint."""
        self.check_admission()
        if self._generation.primary_epoch is None:
            raise ServiceError("Only an owned primary operation may probe image capability")
        gen = self._generation
        if gen.admitted >= self.spec.limits.max_inflight + self.spec.limits.max_queue:
            raise ServiceError("Primary probe queue is full", code="model_busy", recoverable=True)
        gen.admitted += 1

        async def queued_probe() -> LLMChatResponse:
            async with gen.semaphore:
                with capture_inference(provider_accounting=False):
                    return await self._call(messages, options, uuid.uuid4().hex)

        task = asyncio.create_task(queued_probe())
        self._tasks.add(task)
        try:
            result = await asyncio.wait_for(task, timeout=self.spec.limits.deadline_s)
            self.check_admission()
            return result
        finally:
            gen.admitted -= 1
            self._tasks.discard(task)

    def _admit_wire(self, messages: list[dict[str, Any]], options: dict[str, Any]) -> None:
        """Admit the wire request; the output allowance may shrink to fit the context."""
        if self._generation.primary_epoch is None:
            return
        declaration = self.spec.declaration()["primary_binding"]
        size = len(canonical({"model": self.spec.model, "messages": messages, **options}).encode())
        if size > self.spec.limits.max_request_bytes:
            raise ServiceError("Encoded primary request exceeds its byte limit", code="model_invalid_request")
        input_tokens, images = estimate_wire_tokens(messages, options, declaration["tokens_per_image"])
        # Use the shared text estimate and declared image cost, never base64 length.
        output = options.get("max_tokens", self.spec.limits.max_output_tokens)
        if type(output) is not int or not 0 < output <= self.spec.limits.max_output_tokens:
            raise ServiceError("Primary output allowance exceeds its admitted limit", code="model_invalid_request")
        if images > self.spec.media.max_images:
            raise ServiceError("Primary request exceeds its image-slot limit", code="model_invalid_request")
        estimated = input_tokens + output
        context = declaration["context_length"]
        if estimated > context:
            # The output allowance yields to the context before the request is refused: whatever
            # room remains is still a usable answer, while a refusal here is not user-fixable.
            room = context - (estimated - output)
            if room >= MIN_OUTPUT_TOKENS:
                logger.info("Primary output allowance reduced to fit the context task=%s output_tokens=%d",
                            self.spec.task, room)
                options["max_tokens"] = room
                return
            logger.warning("Primary context refused task=%s text_tokens=%d image_tokens=%d output_tokens=%d",
                           self.spec.task, input_tokens - images * declaration["tokens_per_image"],
                           images * declaration["tokens_per_image"], output)
            for message in messages:
                content = message.get("content")
                if message.get("role") == "user" and isinstance(content, list):
                    for part in content:
                        if part.get("type") == "text":
                            try:
                                body = json.loads(part["text"])
                            except (ValueError, TypeError):
                                continue
                            if isinstance(body, dict):
                                logger.warning("Primary context field sizes task=%s bytes=%s", self.spec.task,
                                               {name: len(canonical(value).encode()) for name, value in body.items()})
            raise ServiceError(
                f"Primary request plus output reserve exceeds its context budget "
                f"(task {self.spec.task}, estimated {estimated}, limit {declaration['context_length']}); "
                f"narrow the supplied context",
                code="model_invalid_request")

    async def _charge_wire_request(self, request: httpx.Request) -> None:
        """Charge the actual SDK-shaped bytes for every transmission before transport."""
        try:
            self.check_admission()
            content = await request.aread()
            if len(content) > self.spec.limits.max_request_bytes:
                raise ServiceError("Encoded primary request exceeds its byte limit", code="model_invalid_request")
            if self.charge_request is not None:
                self.charge_request(len(content))
        except Exception as exc:
            # SDKs may wrap request-hook refusals as connection failures. Preserve
            # this call's local authority/defect without enabling provider recovery.
            _wire_refusal.set(exc)
            raise

    async def _call(self, messages: list[dict[str, Any]], options: dict[str, Any],
                    call_id: str, attempt_offset: int = 0) -> LLMChatResponse:
        for attempt in range(self.spec.limits.attempts):
            self.check_admission()
            self._admit_wire(messages, options)
            started = time.monotonic()
            refusal_token = _wire_refusal.set(None)
            try:
                response = (await self.conversation_transport.chat(messages, options) if self.conversation_transport is not None
                            else await self._generation.provider.achat(messages, stream=False, **options))
            except asyncio.CancelledError:
                self._record_attempt(call_id, attempt + attempt_offset, started, status="cancelled")
                raise
            except Exception as exc:
                self._record_attempt(call_id, attempt + attempt_offset, started, status="failed", error_type=type(exc).__name__)
                refusal = _wire_refusal.get()
                if refusal is not None:
                    raise refusal from exc
                self.check_admission()
                failure = _provider_failure(exc, self.spec.service_id)
                if failure is None:
                    raise  # Local defects preserve their traceback and never retry.
                if not failure.failure.recoverable or attempt + 1 == self.spec.limits.attempts:
                    raise failure from exc
                await asyncio.sleep(min(0.1 * 2 ** min(attempt, 6), 1.0))
            else:
                self._record_attempt(call_id, attempt + attempt_offset, started, status="returned", response=response)
                self.check_admission()
                if len(canonical(asdict(response)).encode()) > self.spec.limits.max_response_bytes:
                    raise ServiceError("Model response exceeds its admitted byte bound", code="model_invalid_output")
                return response
            finally:
                _wire_refusal.reset(refusal_token)
        raise AssertionError("positive attempt budget exhausted without a result")

    def _record_attempt(self, call_id: str, attempt: int, started: float, *,
                        status: Any, response: LLMChatResponse | None = None, error_type: str = "") -> None:
        try:
            capture = current_capture()
            elapsed_ms = (time.monotonic() - started) * 1000
            record_phase("network_inference_ms", elapsed_ms)
            record_attempt(InferenceAttempt(
                call_id=call_id, attempt_id=f"{call_id}:{attempt + 1}",
                source="primary" if self.spec.conversation is not None else "specialist",
                provider=self.spec.provider, model=(response.model if response else None) or self.spec.model,
                status=status, elapsed_ms=elapsed_ms,
                usage_json=freeze_usage(response.usage if response else None),
                service_id=self.spec.service_id, generation=self.generation,
                declaration_digest=hashlib.sha256(canonical(asdict(self.spec)).encode()).hexdigest(),
                contract_revision=self.contract.revision, codec_revision=self.codec_revision,
                **({"scope": capture.scope, "task_id": capture.task_id,
                    "tool_call_id": capture.tool_call_id} if capture else {}), error_type=error_type,
            ))
        except Exception:  # noqa: BLE001 - telemetry is outside provider classification
            logger.warning("Model attempt telemetry failed", exc_info=True)

    async def aclose(self) -> None:
        self._closed = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self.conversation_transport is not None:
            await self.conversation_transport.aclose()
        await self._owner._release(self)
