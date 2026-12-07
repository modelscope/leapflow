# Copyright (c) Alibaba, Inc. and its affiliates.
"""Private primary configuration and finite, generation-owned multimodal operations.

Credentials never enter domain declarations. This module composes existing clients,
contracts, capability resolution and budgets; it owns no separate persistent store.
"""
from __future__ import annotations

import asyncio
import hashlib
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Mapping
from urllib.parse import urlsplit

from leapflow.domain.model_service import PrimaryModelBinding, ServiceLimits, ServiceMedia, ServiceSpec
from leapflow.llm.services.config import is_loopback
from leapflow.llm.services.protocol import ServiceError, canonical
from leapflow.llm.vision_capability import VisionCapability, VisionVerdictStore, verdicts_path

if TYPE_CHECKING:
    from leapflow.llm.services.runtime import ModelServiceHandle


@dataclass(frozen=True)
class PrimaryConfiguration:
    binding: PrimaryModelBinding
    credential: str = field(repr=False)
    pool: Any = field(default=None, repr=False, compare=False)
    vision: VisionCapability = field(default=None, repr=False, compare=False)

    @property
    def credentials(self) -> tuple[str, ...]:
        """Private admissible keys, never a domain or catalog value."""
        return tuple(key.strip() for key in self.credential.split(",") if key.strip())

    @classmethod
    def from_settings(cls, settings: Any, *, pool: Any = None,
                      vision: VisionCapability | None = None) -> PrimaryConfiguration:
        from leapflow.llm.model_capabilities import ModelCapabilityRegistry
        from leapflow.llm.openai_provider import detect_provider_from_base_url
        from leapflow.llm.provider_chain import parse_credential_pools, parse_provider_configs

        endpoint = settings.llm_base_url.rstrip("/")
        parts = urlsplit(endpoint)
        if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username
                or parts.password or parts.query or parts.fragment):
            raise ValueError("Primary endpoint must be an explicit credential-free HTTP(S) URL")
        parts.port
        location = getattr(settings, "llm_processing_location", "unknown")
        if location not in {"local", "remote", "unknown"}:
            raise ValueError("Primary processing locality must be local, remote or unknown")
        mode = str(getattr(settings, "llm_supports_vision", "auto")).lower()
        if mode not in {"auto", "true", "false"}:
            raise ValueError("Primary image capability must be auto, true or false")
        caps = ModelCapabilityRegistry().resolve(settings.llm_model)
        configs = parse_provider_configs(settings.llm_api_key, endpoint, settings.llm_model,
                                         primary_context_length=settings.llm_context_length)
        if pool is None:
            pool = parse_credential_pools(configs, cooldown_s=settings.llm_credential_cooldown_s).get("primary")
        resolver = vision or VisionCapability(store=VisionVerdictStore(verdicts_path(settings)), mode=mode)
        binding = PrimaryModelBinding("openai", endpoint, settings.llm_model,
            detect_provider_from_base_url(endpoint), location, mode,
            max(1, settings.llm_context_length), caps.max_output_tokens, caps.tokens_per_image)
        return cls(binding, settings.llm_api_key.strip(), pool, resolver)

    def select_credential(self) -> str:
        from leapflow.llm.provider_chain import AllCredentialsExhausted

        if not self.credentials or not self.binding.model:
            raise ServiceError("Configure the primary multimodal LLM before visual learning", code="model_auth_unavailable")
        try:
            return self.pool.acquire() if self.pool is not None else self.credentials[0]
        except AllCredentialsExhausted as exc:
            raise ServiceError("Primary credentials are unavailable; wait or repair their configuration",
                               code="model_auth_unavailable") from exc

    def spec(self, task: str, limits: Any) -> ServiceSpec:
        binding = self.binding
        output = min(limits.max_output_tokens, binding.max_output_tokens, max(1, binding.context_length - 1))
        bounds = ServiceLimits(deadline_s=limits.analysis_timeout_s, max_output_tokens=output)
        declaration = {"primary_binding": asdict(binding), "schema_version": 1,
                       "configuration_revision": hashlib.sha256(canonical(asdict(binding)).encode()).hexdigest(),
                       "auth": {"mode": "primary"}, "request_options": {"temperature": 0}}
        return ServiceSpec("@primary:" + task, binding.provider, binding.base_url, binding.model, task,
            processing_location=binding.processing_location,
            allow_remote=not is_loopback(urlsplit(binding.base_url).hostname), limits=bounds,
            media=ServiceMedia(max_images=0 if binding.vision_mode == "false" else 16),
            declaration_json=canonical(declaration))


class PrimaryModelOperation:
    """One import's isolated handles; cleanup never touches the chat provider."""

    def __init__(self, config: PrimaryConfiguration, handles: Mapping[str, ModelServiceHandle]) -> None:
        self.config = config
        self.handles = MappingProxyType(dict(handles))
        self._qualified: bool | None = None
        self._close_task: asyncio.Task[None] | None = None

    def handle(self, task: str) -> ModelServiceHandle:
        handle = self.handles[task]
        handle.check_admission()
        return handle

    async def qualify_images(self, probe: Callable[..., Awaitable[Any]]) -> bool:
        handle = next(iter(self.handles.values()))
        handle.check_admission()
        if self._qualified is not None:
            return self._qualified
        binding = self.config.binding
        generation = handle._generation
        qualification_key = "primary:" + hashlib.sha256(canonical([
            asdict(binding), generation.primary_epoch, generation.provider_revision,
            generation.codec_revision, type(generation.provider).__module__,
            type(generation.provider).__qualname__, handle.codec_revision,
        ]).encode()).hexdigest()
        # An operator declaration enables image admission; only a successful probe
        # establishes support for this exact configured provider/codec generation.
        result = await self.config.vision.sees_images(generation.provider, binding.model,
            hint=False, mode="false" if binding.vision_mode == "false" else "auto",
            qualification_key=qualification_key, call_provider=probe)
        for selected in self.handles.values():
            selected.check_admission()
        # Qualification is operation state, not a change to the admitted declaration.
        # Mutating the spec here invalidates already-retained analysis fingerprints.
        self._qualified = result
        return result

    async def aclose(self) -> None:
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        cancelled = False
        while not self._close_task.done():
            try:
                await asyncio.shield(self._close_task)
            except asyncio.CancelledError:
                cancelled = True
        self._close_task.result()
        if cancelled:
            raise asyncio.CancelledError()

    async def _close(self) -> None:
        results = await asyncio.gather(*(handle.aclose() for handle in self.handles.values()), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
