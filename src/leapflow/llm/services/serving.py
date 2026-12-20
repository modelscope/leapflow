# Copyright (c) Alibaba, Inc. and its affiliates.
"""Artifact acquisition and exact process ownership delegated by ModelServiceRuntime.

This is not another catalog: immutable declarations, secret resolution and lifecycle
belong to the injected profile owner. No process, device, download or directory is
opened at construction. Externally managed endpoints are never stopped by this
owner. Explicit authenticated nonloopback binds still start a node-local child.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import platform
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlsplit

import httpx

from leapflow.domain.model_service import ServiceSpec
from leapflow.llm.services.artifact import (
    artifact_directory, artifact_identity, hash_file, lock_artifact,
    publish_manifest, read_manifest, register_manifest, verify_files,
)
from leapflow.llm.services.config import is_loopback
from leapflow.llm.services.protocol import ServiceError
from leapflow.utils.process_group import create_owned_process, read_bounded_pipe, reap_owned_process


def _runtime_environment() -> dict[str, str]:
    """Keep platform libraries/devices, not ambient runtime arguments or hub keys."""
    return {key: value for key, value in os.environ.items()
            if not key.startswith("LLAMA_ARG_") and key not in {"LLAMA_API_KEY", "HF_TOKEN"}}


@dataclass
class _OwnedServer:
    spec: ServiceSpec
    process: asyncio.subprocess.Process
    lock: BinaryIO
    ready: bool = False


class ModelDeployment:
    """A cohesive process/resource component of the existing profile owner."""

    def __init__(self, owner: Any) -> None:
        self._owner = owner
        self._servers: dict[str, _OwnedServer] = {}
        self._stops: dict[str, asyncio.Task[None]] = {}
        self._operations: dict[str, asyncio.Task[Any]] = {}
        self._states: dict[str, dict[str, Any]] = {}
        self._media: dict[str, Any] = {}

    def describe(self, service_id: str) -> dict[str, Any]:
        server = self._servers.get(service_id)
        return {**self._states.get(service_id, {"artifact_state": "not_checked"}),
                "operation": "in_progress" if service_id in self._operations else "idle",
                "process_owner": "owned" if server else "external_or_not_started",
                "pid": server.process.pid if server else None,
                "serving": bool(server and server.ready and server.process.returncode is None),
                "exit_code": server.process.returncode if server else None,
                "endpoint_probed": False, "model_conformance": "not_qualified",
                "media_endpoint": self._media[service_id].status() if service_id in self._media else None}

    def _current(self, spec: ServiceSpec) -> None:
        if self._owner._closed or self._owner._specs.get(spec.service_id) != spec or not spec.enabled:
            raise ServiceError("Model declaration was disabled, replaced or owner closed; re-admit explicitly",
                               service_id=spec.service_id, code="model_capability_removed")

    def _directory(self, spec: ServiceSpec) -> Path:
        if spec.artifact is None or self._owner._cache_layout is None:
            raise ServiceError("Declare an artifact and use a profile cache owner", code="model_artifact_unavailable")
        return artifact_directory(self._owner._cache_layout, spec.artifact)

    def _backend(self, spec: ServiceSpec) -> tuple[Any, str]:
        from leapflow.hub.client import HubClient

        ref = spec.artifact.auth_ref
        token = self._owner._resolve_secret(ref) if ref and self._owner._resolve_secret else ""
        if ref and not token:
            raise ServiceError("Model hub credential unavailable; repair its vault reference", code="model_auth_unavailable")
        try:
            backend = HubClient(hub_type=spec.artifact.source).model_backend(spec.artifact.source)
        except (ImportError, ValueError) as exc:
            raise ServiceError("Model hub SDK/capability unavailable; install the configured optional hub SDK explicitly",
                               code="model_artifact_unavailable") from exc
        return backend, token or ""

    async def operate(self, operation: str, service_id: str) -> dict[str, Any]:
        spec = self._owner._specs.get(service_id)
        if (operation not in {"prepare", "download", "serve", "status", "stop"}
                or spec is None and not (operation == "stop" and (service_id in self._servers or service_id in self._operations))):
            raise ServiceError("Use prepare/download/serve/status/stop with one catalog service ID")
        if operation == "stop":
            pending = self._operations.get(service_id)
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            if service_id in self._media:
                await self._media[service_id].aclose()
                self._media.pop(service_id)
            await self._stop(service_id)
            return {"ok": True, "service_id": service_id, **self.describe(service_id)}
        if operation == "status":
            if spec.artifact is not None:
                try:
                    manifest = await asyncio.to_thread(read_manifest, self._directory(spec), spec.artifact)
                    self._states[service_id] = {"artifact_state": "complete", "manifest": manifest}
                except ServiceError:
                    self._states[service_id] = {"artifact_state": "incomplete"}
            return {"ok": True, "service_id": service_id, **self.describe(service_id)}
        self._current(spec)
        if service_id in self._operations:
            raise ServiceError("Model lifecycle operation already in progress", code="model_busy", recoverable=True)
        task = asyncio.current_task()
        self._operations[service_id] = task
        try:
            if operation == "serve":
                if spec.media_endpoint is not None and spec.media_endpoint.mode == "connect":
                    raise ServiceError("Media clients cannot launch node processes; serve on the owning node", code="model_runtime_external")
                result = await self._serve(spec) if spec.runtime is not None else {}
                if spec.media_endpoint is not None and spec.media_endpoint.mode == "serve":
                    from leapflow.llm.services.media import ModelMediaServer

                    existing = self._media.get(service_id)
                    if existing is not None and existing.spec != spec:
                        raise ServiceError("Stop the previous owned media endpoint before replacement", code="model_busy")
                    if existing is None:
                        endpoint = ModelMediaServer(self._owner, spec)
                        self._media[service_id] = endpoint
                        try:
                            await endpoint.start()
                        except BaseException:
                            await endpoint.aclose()
                            self._media.pop(service_id)
                            await self._stop(service_id)
                            raise
                    result = {**result, **self.describe(service_id)}
                elif spec.runtime is None:
                    raise ServiceError("Endpoint is externally managed; this owner cannot start/stop it", code="model_runtime_external")
            else:
                result = await self._snapshot(spec, operation)
            self._current(spec)
            return {"ok": True, "service_id": service_id, **result,
                    "operation": operation, "operation_state": "idle"}
        finally:
            if self._operations.get(service_id) is task:
                self._operations.pop(service_id)

    async def _snapshot(self, spec: ServiceSpec, operation: str) -> dict[str, Any]:
        directory = self._directory(spec)
        lock = lock_artifact(directory)
        try:
            if operation == "download":
                try:
                    manifest = await asyncio.to_thread(read_manifest, directory, spec.artifact, verify=True)
                except ServiceError:
                    manifest = None
                if manifest is not None:
                    self._states[spec.service_id] = {"artifact_state": "complete", "manifest": manifest}
                    return {"cached": True, **self.describe(spec.service_id)}
            backend, token = self._backend(spec)
            if operation == "prepare":
                metadata = await backend.prepare_model(spec.artifact, token=token)
                runtime = await self._prepare_runtime(spec) if spec.runtime else {"engine": "external"}
                self._current(spec)
                return {"identity": artifact_identity(spec.artifact), "metadata": metadata, "runtime": runtime,
                        "downloaded": False, "serving_started": False, "model_conformance": "not_qualified"}
            self._states[spec.service_id] = {"artifact_state": "downloading"}
            metadata = await backend.download_model(spec.artifact, directory, token=token)
            files = await asyncio.to_thread(verify_files, directory, spec.artifact, metadata)
            self._current(spec)
            # No await between the final admission check and atomic publication.
            manifest = publish_manifest(directory, spec.artifact, metadata, verified_files=files)
            self._states[spec.service_id] = {"artifact_state": "complete", "manifest": manifest}
            await asyncio.to_thread(register_manifest, self._owner._cache_layout, self._owner._profile_id, directory, manifest)
            return {"cached": False, **self.describe(spec.service_id)}
        except BaseException:
            if self._states.get(spec.service_id, {}).get("artifact_state") == "downloading":
                self._states[spec.service_id] = {"artifact_state": "incomplete"}
            raise
        finally:
            lock.close()

    async def _runtime_version(self, spec: ServiceSpec) -> str:
        process = await create_owned_process(spec.runtime.executable, "--version", env=_runtime_environment(),
                                             stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        readers = [asyncio.create_task(read_bounded_pipe(pipe, 32768))
                   for pipe in (process.stdout, process.stderr)]
        try:
            async with asyncio.timeout(spec.runtime.startup_timeout_s):
                stdout, stderr = await asyncio.gather(*readers)
                await process.wait()
            if process.returncode:
                raise ServiceError("Serving runtime version probe failed", code="model_runtime_mismatch")
            return (stdout + stderr).decode("utf-8", errors="replace")
        except BufferError as exc:
            raise ServiceError("Serving runtime version output exceeds its bound", code="model_runtime_mismatch") from exc
        finally:
            await reap_owned_process(process, *readers)

    async def _prepare_runtime(self, spec: ServiceSpec) -> dict[str, Any]:
        runtime = spec.runtime
        path = Path(runtime.executable)
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ServiceError("Install the compatible runtime explicitly; prepare never changes packages", code="model_runtime_unavailable")
        digest = await asyncio.to_thread(hash_file, path)
        if digest.lower() != runtime.executable_sha256.lower():
            raise ServiceError("Installed serving executable differs from its pinned digest", code="model_runtime_mismatch")
        if runtime.engine != "llama.cpp":
            if runtime.working_directory and not Path(runtime.working_directory).is_dir():
                raise ServiceError("Declared runtime working directory is missing", code="model_runtime_unavailable")
            # A launcher script reports its own engine identity; only llama.cpp has the
            # upstream `--version` format whose build/source can be compared here.
            return {"engine": runtime.engine, "executable_sha256": digest, "source_revision": runtime.source_revision,
                    "reported_version": "", "build": None,
                    "machine": platform.machine(), "platform": platform.system(),
                    "free_storage_bytes": shutil.disk_usage(path.parent).free,
                    "cuda_jetpack_compatibility": "requires_node_conformance"}
        version = await self._runtime_version(spec)
        # Releases print semver before '(build N, commit HASH)'; older nightlies
        # print 'version: N (HASH)' or 'bN-HASH'. Semver is not a build count.
        build = (re.search(r"\bbuild\s+([0-9]+)\b", version)
                 or re.search(r"\bversion:\s*([0-9]+)\s+\(", version)
                 or re.search(r"\bb([0-9]+)-[a-fA-F0-9]{7,40}\b", version))
        revisions = re.findall(r"(?<![A-Za-z0-9])[a-fA-F0-9]{7,40}(?![A-Za-z0-9])", version)
        source_matches = any(runtime.source_revision.lower().startswith(revision.lower()) for revision in revisions)
        if not build or int(build.group(1)) < runtime.minimum_build or not source_matches:
            raise ServiceError("Serving runtime build/source does not match the pinned compatible revision", code="model_runtime_mismatch")
        return {"engine": runtime.engine, "executable_sha256": digest, "source_revision": runtime.source_revision,
                "reported_version": version.strip()[:512], "build": int(build.group(1)),
                "machine": platform.machine(), "platform": platform.system(),
                "free_storage_bytes": shutil.disk_usage(path.parent).free,
                "cuda_jetpack_compatibility": "requires_node_conformance"}

    def _serving_environment(self, spec: ServiceSpec) -> tuple[dict[str, str], dict[str, str]]:
        """Resolve one vault credential for the child and single-hop health probes."""
        parts = urlsplit(spec.base_url)
        if parts.scheme != "http" or not parts.hostname or parts.path not in {"", "/v1"}:
            raise ServiceError("Owned llama.cpp requires an explicit HTTP bind endpoint with an optional /v1 path",
                               code="model_runtime_endpoint_unsupported")
        if not is_loopback(parts.hostname) and not (spec.allow_remote and spec.auth_ref):
            raise ServiceError("Nonloopback owned serving requires explicit allow_remote and a vault credential",
                               code="model_runtime_endpoint_unsupported")
        # Never inherit unrelated keys or an ambient key-file override into this owner.
        environment = _runtime_environment()
        headers = {}
        if spec.auth_ref:
            try:
                token = self._owner._resolve_secret(spec.auth_ref) if self._owner._resolve_secret else None
            except Exception:
                raise ServiceError("Serving credential unavailable; repair its vault reference",
                                   code="model_auth_unavailable") from None
            if not isinstance(token, str) or not token or not token.isascii() or any(c.isspace() or ord(c) < 33 for c in token):
                raise ServiceError("Serving credential unavailable or invalid; repair its vault reference",
                                   code="model_auth_unavailable")
            environment["LLAMA_API_KEY"] = token
            headers["Authorization"] = f"Bearer {token}"
        return environment, headers

    async def _serve(self, spec: ServiceSpec) -> dict[str, Any]:
        if spec.runtime is None:
            raise ServiceError("Endpoint is externally managed; this owner cannot start/stop it", code="model_runtime_external")
        existing = self._servers.get(spec.service_id)
        if spec.service_id in self._stops:
            raise ServiceError("Owned process cleanup is still in progress", code="model_busy")
        if existing:
            if existing.process.returncode is None:
                if existing.spec != spec:
                    raise ServiceError("Serving a previous declaration; stop the owned process before replacement", code="model_busy")
                return self.describe(spec.service_id)
            await self._stop(spec.service_id)
        parts = urlsplit(spec.base_url)
        environment, headers = self._serving_environment(spec)
        directory = self._directory(spec)
        lock = lock_artifact(directory)
        server = None
        try:
            await asyncio.to_thread(read_manifest, directory, spec.artifact, verify=True)
            runtime = await self._prepare_runtime(spec)
            self._current(spec)
            port = parts.port or 80
            # Do not treat an unrelated live endpoint as this process's readiness.
            async with httpx.AsyncClient(trust_env=False, timeout=1.0, headers=headers,
                                         follow_redirects=False) as client:
                try:
                    await client.get(f"http://{parts.netloc}/health")
                except httpx.TransportError:
                    pass
                else:
                    raise ServiceError("Endpoint already responds; leave its external owner untouched", code="model_busy")
            command = self._runtime_command(spec, directory, parts.hostname, port)
            spawn_options: dict[str, Any] = {}
            if spec.runtime.working_directory:
                spawn_options["cwd"] = spec.runtime.working_directory
            process = await create_owned_process(*command, env=environment, stdin=asyncio.subprocess.DEVNULL,
                                                 stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                                                 **spawn_options)
            server = _OwnedServer(spec, process, lock)
            self._servers[spec.service_id] = server
            async with asyncio.timeout(spec.runtime.startup_timeout_s):
                async with httpx.AsyncClient(trust_env=False, timeout=1.0, headers=headers,
                                             follow_redirects=False) as client:
                    while process.returncode is None:
                        self._current(spec)
                        try:
                            response = await client.get(f"http://{parts.netloc}/health")
                        except httpx.TransportError:
                            response = None
                        if response is not None and response.status_code == 200:
                            await asyncio.sleep(0.05)
                            self._current(spec)
                            if process.returncode is not None:
                                break
                            server.ready = True
                            return {**self.describe(spec.service_id), "runtime": runtime, "endpoint_probed": True}
                        await asyncio.sleep(0.1)
            raise ServiceError("Owned serving process exited before readiness", code="model_runtime_failed")
        except BaseException:
            if server is not None:
                await self._stop(spec.service_id)
            else:
                lock.close()
            raise

    def _runtime_command(self, spec: ServiceSpec, directory: Path, host: str, port: int) -> list[str]:
        """Build the declared launch vector: llama.cpp's fixed flags or expanded arguments."""
        runtime = spec.runtime
        if runtime.engine != "llama.cpp":
            values = {
                "artifact_dir": str(directory), "context_size": str(runtime.context_size),
                "executable": runtime.executable, "gpu_layers": str(runtime.gpu_layers),
                "host": host, "model": spec.model, "model_path": str(directory / spec.artifact.model_file),
                "port": str(port), "projector_path": str(directory / spec.artifact.projector_file) if spec.artifact.projector_file else "",
                "source_revision": runtime.source_revision, "working_directory": runtime.working_directory,
            }
            return [runtime.executable, *runtime.expand_arguments(values)]
        command = [runtime.executable, "--model", str(directory / spec.artifact.model_file),
                   "--host", host, "--port", str(port), "--ctx-size", str(runtime.context_size),
                   "--n-gpu-layers", str(runtime.gpu_layers), "--alias", spec.model, "--no-webui", "--offline"]
        if spec.artifact.projector_file:
            command.extend(["--mmproj", str(directory / spec.artifact.projector_file)])
        if spec.conversation is not None:
            if spec.conversation.tool_output:
                command.append("--jinja")
            if not spec.conversation.thinking:
                command.extend(["--reasoning", "off"])
        return command

    async def _stop(self, service_id: str) -> None:
        task = self._stops.get(service_id)
        if task is None:
            task = asyncio.create_task(self._finish_stop(service_id))
            self._stops[service_id] = task
        try:
            await asyncio.shield(task)
        finally:
            if task.done() and self._stops.get(service_id) is task:
                self._stops.pop(service_id)

    async def _finish_stop(self, service_id: str) -> None:
        server = self._servers.get(service_id)
        if server is None:
            return
        process = server.process
        server.ready = False
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), server.spec.runtime.stop_timeout_s)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                try:
                    await asyncio.wait_for(process.wait(), server.spec.runtime.stop_timeout_s)
                except TimeoutError as exc:
                    raise ServiceError("Owned model process exit remains unverified; ownership is retained",
                                       code="model_runtime_cleanup_failed", side_effect_state="unknown") from exc
        server.lock.close()
        self._servers.pop(service_id, None)

    def revoke(self, updated: dict[str, ServiceSpec]) -> None:
        """Cancel in-progress work; disable never signals an external/owned server."""
        for name, task in tuple(self._operations.items()):
            if updated.get(name) != self._owner._specs.get(name):
                task.cancel()

    async def close_media(self) -> None:
        """Drain session capture before closing model handles or serving children."""
        for name, endpoint in tuple(self._media.items()):
            await endpoint.aclose()
            self._media.pop(name)

    async def aclose(self) -> None:
        await self.close_media()
        pending = tuple(self._operations.values())
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for name in tuple(self._servers):
            await self._stop(name)
        await asyncio.gather(*tuple(self._stops.values()))
