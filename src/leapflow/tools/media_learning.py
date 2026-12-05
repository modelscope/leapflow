# Copyright (c) Alibaba, Inc. and its affiliates.
"""Late-bound media-learning composition, snapshotted for each owning tool call."""
from __future__ import annotations

import asyncio
from typing import Any

from leapflow.learning.media_source import MediaResolverRegistry, MediaSourceError


class MediaLearningTool:
    def __init__(self) -> None:
        self.dependencies: dict[str, Any] = {}
        self._operations: set[Any] = set()
        self._claims: set[str] = set()
        self._closed = False

    def bind_runtime(self, **dependencies: Any) -> None:
        self.dependencies.update(dependencies)
        self._closed = False

    async def aclose(self) -> None:
        self._closed = True
        await asyncio.gather(*(operation.aclose() for operation in tuple(self._operations)))

    async def learn_from_media(self, sources: list[Any], goal: str = "", skill_name: str = "",
                               workcell: str = "", accept_partial: bool = False) -> dict[str, Any]:
        from leapflow.cache.manager import CacheManager
        from leapflow.learning.alignment_catalog import CallerAlignmentCatalog
        from leapflow.learning.doc_generator import EvidenceSkillDocGenerator
        from leapflow.learning.flow_alignment import GovernedFlowAligner
        from leapflow.learning.learnability import DefaultLearnabilityAssessor
        from leapflow.learning.media_analysis import GovernedDemonstrationAnalyzer
        from leapflow.learning.media_evidence import OwnedMediaEvidence
        from leapflow.learning.media_import import FiniteMediaImporter
        from leapflow.learning.media_source import HttpMediaResolver, LocalMediaResolver, MediaImportLimits
        from leapflow.perception.video.media import FFmpegMediaDecoder
        from leapflow.tools.model_tools import ModelTools

        required = ("settings", "model_services", "event_bus", "trajectory_store", "artifact_store", "doc_store", "skill_index")
        deps = dict(self.dependencies)
        if self._closed or any(deps.get(key) is None for key in required):
            failure = MediaSourceError("learning_unavailable", "Media-learning dependencies are unavailable; finish runtime initialization and retry")
            return failure.to_result()
        settings = deps["settings"]
        adapters = deps.get("media_source_resolvers")
        if adapters is not None and not isinstance(adapters, MediaResolverRegistry):
            return MediaSourceError("learning_unavailable", "The configured media source adapter registry is invalid").to_result()
        resolvers = {"local": LocalMediaResolver(), "http": HttpMediaResolver(settings)}
        if adapters is not None:
            resolvers = adapters.snapshot(resolvers)
        limits = MediaImportLimits.from_settings(settings)
        cache = CacheManager(settings.profile_layout.cache, profile_id=settings.profile)
        evidence = OwnedMediaEvidence(deps["artifact_store"], deps["trajectory_store"], deps["event_bus"], settings,
                                      max_manifest_bytes=limits.max_manifest_bytes)
        decoder = FFmpegMediaDecoder()
        consultation = ModelTools()
        consultation.settings, consultation.client = settings, deps["model_services"]
        consultation.gate = deps.get("model_approval_gate")
        analyzer = GovernedDemonstrationAnalyzer(evidence, decoder, consultation, cache, DefaultLearnabilityAssessor(), limits)
        operation = FiniteMediaImporter(settings=settings, resolvers=resolvers,
            decoder=decoder, evidence=evidence, analyzer=analyzer, aligner=GovernedFlowAligner(evidence, consultation, cache, limits),
            catalog_factory=lambda: CallerAlignmentCatalog(limits), models=deps["model_services"], cache=cache,
            documents=deps["doc_store"], generator=EvidenceSkillDocGenerator(), index=deps["skill_index"], claims=self._claims,
            primary_models=deps.get("primary_models"))
        self._operations.add(operation)
        try:
            return await operation.learn_from_media(sources, goal, skill_name, workcell, accept_partial)
        finally:
            self._operations.discard(operation)
            await consultation.aclose()
