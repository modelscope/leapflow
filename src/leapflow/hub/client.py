# Copyright (c) Alibaba, Inc. and its affiliates.
"""Hub client facade — routes operations to the appropriate backend.

Provides a unified interface for all Hub operations, delegating to
backend-specific implementations based on hub_type configuration.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from typing import Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    # hub.sync imports HubClient, so this stays annotation-only to avoid a cycle.
    from leapflow.hub.sync import SyncPlan
    from leapflow.hub.federated import FederatedHubRouter, FederatedSearchResult
    from leapflow.hub.model_artifact import ModelArtifactBackend

from leapflow.hub.protocol import (
    HubBackend,
    PushResult,
    SkillBundle,
    SkillManifest,
    SkillSourceTag,
    SkillSummary,
    UserInfo,
    VersionConflictError,
    Visibility,
)

logger = logging.getLogger(__name__)


# ─── Sync Plan ───────────────────────────────────────────────────────────────


class ClientSyncPlan:
    """Lightweight sync plan for HubClient.sync_skills() preview.

    Distinct from leapflow.hub.sync.SyncPlan (full engine-level plan).
    """

    def __init__(
        self,
        to_push: Optional[List[SkillManifest]] = None,
        to_pull: Optional[List[SkillSummary]] = None,
        conflicts: Optional[List[str]] = None,
    ):
        self.to_push: List[SkillManifest] = to_push or []
        self.to_pull: List[SkillSummary] = to_pull or []
        self.conflicts: List[str] = conflicts or []

    @property
    def is_empty(self) -> bool:
        """Return True if no sync actions are needed."""
        return not self.to_push and not self.to_pull and not self.conflicts

    def __repr__(self) -> str:
        return (
            f"SyncPlan(push={len(self.to_push)}, "
            f"pull={len(self.to_pull)}, "
            f"conflicts={len(self.conflicts)})"
        )


# ─── HubClient Facade ────────────────────────────────────────────────────────


class HubClient:
    """Central hub access point with backend registry and routing.

    Backend selection is driven by hub_type parameter (from config or explicit).
    Backends are registered lazily via factory callables to avoid import errors
    for uninstalled SDKs.
    """

    _registry: Dict[str, Callable[[], HubBackend]] = {}

    @classmethod
    def register(cls, hub_type: str, factory: Callable[[], HubBackend]) -> None:
        """Register a backend factory.

        Args:
            hub_type: Backend identifier (e.g. 'modelscope', 'local').
            factory: Callable that creates a backend instance when invoked.
        """
        cls._registry[hub_type] = factory
        logger.debug("Registered hub backend: %s", hub_type)

    @classmethod
    def available_backends(cls) -> List[str]:
        """Return list of registered backend type names."""
        return list(cls._registry.keys())

    def __init__(
        self,
        hub_type: str = "modelscope",
        default_owner: str = "",
        default_visibility: str = "private",
        repo_prefix: str = "leapflow-",
        search_sources: str = "",
    ):
        """Initialize HubClient with config-driven defaults.

        Args:
            hub_type: Which backend to use for operations.
            default_owner: Default owner/org for repo_id construction.
            default_visibility: Default visibility for new repos.
            repo_prefix: Prefix prepended to skill names in repo_id construction.
            search_sources: Comma-separated backend names for multi-source search.
        """
        self._hub_type = hub_type
        self._default_owner = default_owner
        self._default_visibility = Visibility(default_visibility)
        self._repo_prefix = repo_prefix
        self._search_sources: List[str] = [
            s.strip() for s in (search_sources or hub_type).split(",") if s.strip()
        ]
        self._backend: Optional[HubBackend] = None
        self._backend_cache: Dict[str, HubBackend] = {}
        self._federated: Optional[FederatedHubRouter] = None

    @property
    def hub_type(self) -> str:
        """Return the active hub type."""
        return self._hub_type

    @property
    def backend(self) -> HubBackend:
        """Lazily instantiate the active backend.

        Raises:
            ValueError: If the requested hub_type is not registered.
            ImportError: If the backend SDK is not available.
        """
        if self._backend is None:
            factory = self._registry.get(self._hub_type)
            if factory is None:
                available = ", ".join(self._registry.keys()) or "(none)"
                raise ValueError(
                    f"Unknown hub backend: '{self._hub_type}'. "
                    f"Available: {available}"
                )
            self._backend = factory()
            logger.info("Initialized hub backend: %s", self._hub_type)
        return self._backend

    def _build_repo_id(self, skill_name: str) -> str:
        """Construct repo_id from owner, prefix and skill name.

        Format: {owner}/{repo_prefix}{skill_name}
        """
        prefix = f"{self._default_owner}/" if self._default_owner else ""
        return f"{prefix}{self._repo_prefix}{skill_name}"

    # ─── Identifier Routing ────────────────────────────────────────────────

    # Protocol prefixes that route to specific backends.
    _IDENTIFIER_PREFIXES: Dict[str, str] = {
        "github://": "github",
        "hf://": "huggingface",
        "ms://": "modelscope",
        "git://": "git",
    }

    def _route_identifier(self, identifier: str) -> Tuple[str, str]:
        """Route an identifier to the appropriate backend.

        Returns (backend_name, normalized_identifier).
        Supports prefix-based routing (github://, hf://, ms://) and
        URL-based inference (https:// -> git backend).
        """
        for prefix, backend_name in self._IDENTIFIER_PREFIXES.items():
            if identifier.startswith(prefix):
                return backend_name, identifier[len(prefix):]
        if identifier.startswith("http"):
            return "git", identifier
        return self._hub_type, identifier

    def _get_backend_for(self, backend_name: str) -> HubBackend:
        """Get or create a backend instance by name (cached)."""
        if backend_name == self._hub_type:
            return self.backend
        if backend_name in self._backend_cache:
            return self._backend_cache[backend_name]
        factory = self._registry.get(backend_name)
        if factory is None:
            raise ValueError(f"Unknown hub backend: '{backend_name}'")
        instance = factory()
        self._backend_cache[backend_name] = instance
        return instance

    def model_backend(self, source: str) -> "ModelArtifactBackend":
        """Resolve the same registered backend without treating weights as skills."""
        from leapflow.hub.model_artifact import ModelArtifactBackend

        backend = self._get_backend_for(source)
        if not isinstance(backend, ModelArtifactBackend):
            raise ValueError(f"Hub backend '{source}' has no model artifact capability")
        return backend

    # ─── Public API ──────────────────────────────────────────────────────────

    async def push(
        self,
        bundle: SkillBundle,
        skill_name: str | None = None,
        repo_id: str | None = None,
        visibility: Visibility | None = None,
        *,
        force: bool = False,
    ) -> PushResult:
        """Push a skill bundle to the remote hub.

        Args:
            bundle: Complete skill package to upload.
            skill_name: Skill name (used to construct repo_id if repo_id not given).
            repo_id: Explicit repo_id (overrides auto-construction).
            visibility: Repository visibility (defaults to client default).
            force: Skip version conflict check if True.

        Returns:
            PushResult with published version and URL.

        Raises:
            VersionConflictError: If remote has same or newer version (unless force=True).
        """
        if repo_id is None:
            name = skill_name or bundle.manifest.name
            repo_id = self._build_repo_id(name)

        vis = visibility or self._default_visibility

        if not force:
            conflict = await self._check_push_conflict(repo_id, bundle.manifest.version)
            if conflict:
                raise VersionConflictError(conflict)

        return await self.backend.push_skill(bundle, repo_id, vis)

    async def _check_push_conflict(self, repo_id: str, local_version: str) -> str | None:
        """Check if remote already has same or newer version."""
        try:
            versions = await self.backend.get_skill_versions(repo_id)
            if not versions:
                return None
            latest = versions[0]
            if self._version_gte(latest.version, local_version):
                return (
                    f"Remote already has v{latest.version} "
                    f"(pushing v{local_version}). "
                    f"Increment version or use force=True."
                )
        except Exception:
            return None  # Repo doesn't exist yet or network error
        return None

    @staticmethod
    def _version_gte(remote: str, local: str) -> bool:
        """Check if remote version >= local version (semver comparison)."""
        def _parse(v: str):
            v = v.lstrip("vV")
            parts = v.split(".")
            return tuple(int(p) for p in parts if p.isdigit())
        try:
            return _parse(remote) >= _parse(local)
        except (ValueError, IndexError):
            return remote >= local  # Fallback to string comparison

    async def pull(
        self,
        repo_id: str,
        version: str | None = None,
    ) -> SkillBundle:
        """Pull a skill bundle from the remote hub.

        Supports identifier routing: github://owner/repo, hf://owner/repo, etc.
        Pulled bundles are automatically tagged for Progressive Trust:
        source_tag is set to HUB and tier is clamped to DRAFT (1).

        Args:
            repo_id: Repository identifier (may include protocol prefix).
            version: Specific version (None = latest).

        Returns:
            Complete SkillBundle with trust metadata applied.
        """
        backend_name, normalized = self._route_identifier(repo_id)
        backend = self._get_backend_for(backend_name)
        bundle = await backend.pull_skill(normalized, version)
        return self._apply_hub_trust(bundle, backend_name)

    @staticmethod
    def _apply_hub_trust(bundle: SkillBundle, backend_name: str) -> SkillBundle:
        """Ensure a pulled bundle carries Hub Progressive Trust metadata.

        Sets source_tag to 'hub' and clamps tier to DRAFT (1) so the skill
        enters the trust pipeline at the lowest level.
        """
        manifest = bundle.manifest
        new_tier = min(manifest.tier, 1)  # DRAFT is the ceiling for hub pulls
        updated_manifest = replace(
            manifest,
            source_tag=SkillSourceTag.HUB.value,
            tier=new_tier,
            hub_type=backend_name,
        )
        return replace(bundle, manifest=updated_manifest)

    async def search(
        self,
        query: str,
        owner: str | None = None,
    ) -> List[SkillSummary]:
        """Search for skills on the remote hub.

        Args:
            query: Free-text search query.
            owner: Filter by owner/organization.

        Returns:
            List of matching skill summaries.
        """
        return await self.backend.list_remote_skills(owner=owner, query=query)

    async def search_all(
        self,
        query: str,
        owner: str | None = None,
    ) -> List[SkillSummary]:
        """Search across all configured search sources in parallel.

        Queries each backend in ``search_sources`` concurrently and merges
        results with deduplication (by name, prefer first occurrence).

        Args:
            query: Free-text search query.
            owner: Optional owner filter (applied to all backends).

        Returns:
            Merged and deduplicated list of skill summaries.
        """

        async def _query_one(backend_name: str) -> List[SkillSummary]:
            try:
                backend = self._get_backend_for(backend_name)
                return await backend.list_remote_skills(owner=owner, query=query)
            except Exception as exc:
                logger.warning("Search failed for backend '%s': %s", backend_name, exc)
                return []

        tasks = [_query_one(name) for name in self._search_sources]
        all_results = await asyncio.gather(*tasks)

        # Merge: flatten + deduplicate by name (first occurrence wins)
        seen: set = set()
        merged: List[SkillSummary] = []
        for result_list in all_results:
            if isinstance(result_list, list):
                for s in result_list:
                    if s.name not in seen:
                        seen.add(s.name)
                        merged.append(s)
        return merged

    async def sync_skills(
        self,
        local_skills: List[SkillManifest],
        remote_owner: str | None = None,
    ) -> SyncPlan:
        """Compute a sync plan between local and remote skills.

        Compares local skill manifests with remote listings to determine
        what needs to be pushed, pulled, or resolved as conflicts.

        Args:
            local_skills: List of locally available skill manifests.
            remote_owner: Owner to filter remote skills.

        Returns:
            SyncPlan describing required actions.
        """
        owner = remote_owner or self._default_owner
        remote_skills = await self.backend.list_remote_skills(owner=owner)

        # Build lookup maps
        local_by_name = {s.name: s for s in local_skills}
        remote_by_name = {s.name: s for s in remote_skills}

        to_push: List[SkillManifest] = []
        to_pull: List[SkillSummary] = []
        conflicts: List[str] = []

        # Skills only local → push
        for name, local in local_by_name.items():
            if name not in remote_by_name:
                to_push.append(local)
            else:
                # Both exist — compare versions
                remote = remote_by_name[name]
                if local.version != remote.version:
                    conflicts.append(name)

        # Skills only remote → pull
        for name, remote in remote_by_name.items():
            if name not in local_by_name:
                to_pull.append(remote)

        return ClientSyncPlan(to_push=to_push, to_pull=to_pull, conflicts=conflicts)

    # ─── Federated Search ─────────────────────────────────────────────────

    def _get_or_create_federated(self) -> FederatedHubRouter:
        """Lazily build a FederatedHubRouter populated with all registered backends."""
        if self._federated is not None:
            return self._federated

        from leapflow.hub.federated import FederatedHubRouter

        router = FederatedHubRouter()
        for hub_type in self._search_sources:
            try:
                backend = self._get_backend_for(hub_type)
                router.add_backend(hub_type, backend)
            except ValueError:
                logger.warning(
                    "Federated search: backend '%s' not available — skipped",
                    hub_type,
                )
        self._federated = router
        return router

    async def federated_search(
        self,
        query: str,
        owner: str | None = None,
    ) -> FederatedSearchResult:
        """Search across ALL registered backends via FederatedHubRouter.

        Creates or reuses a FederatedHubRouter populated with every backend
        listed in ``search_sources``.  Results are deduplicated and sorted.

        Args:
            query: Free-text search query.
            owner: Optional owner/org filter.

        Returns:
            FederatedSearchResult with merged, deduplicated summaries.
        """
        router = self._get_or_create_federated()
        return await router.search(query, owner=owner)

    # ─── Authentication ───────────────────────────────────────────────────

    async def login(self) -> UserInfo:
        """Authenticate with the hub backend.

        Returns:
            Authenticated user info.
        """
        return await self.backend.authenticate()

    async def whoami(self) -> UserInfo:
        """Get current authenticated user info.

        Returns:
            Current user info.
        """
        return await self.backend.authenticate()


# ─── Default Backend Registration ────────────────────────────────────────────


def _register_defaults() -> None:
    """Register built-in backend factories."""

    # Local backend — always available
    def _local_factory() -> HubBackend:
        from leapflow.hub.backends.local import LocalBackend

        return LocalBackend()  # type: ignore[return-value]

    HubClient.register("local", _local_factory)

    # ModelScope backend — available if SDK installed
    def _modelscope_factory() -> HubBackend:
        from leapflow.hub.backends.modelscope import ModelScopeBackend

        return ModelScopeBackend()  # type: ignore[return-value]

    HubClient.register("modelscope", _modelscope_factory)

    # HuggingFace backend — available if huggingface-hub installed
    def _huggingface_factory() -> HubBackend:
        from leapflow.hub.backends.huggingface import HuggingFaceBackend

        return HuggingFaceBackend()  # type: ignore[return-value]

    HubClient.register("huggingface", _huggingface_factory)

    # GitHub backend — available if httpx installed (standard dep)
    def _github_factory() -> HubBackend:
        from leapflow.hub.backends.github import GitHubBackend

        return GitHubBackend()  # type: ignore[return-value]

    HubClient.register("github", _github_factory)


_register_defaults()
