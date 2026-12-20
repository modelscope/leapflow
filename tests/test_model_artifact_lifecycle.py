# Copyright (c) Alibaba, Inc. and its affiliates.
"""Hermetic SDK mapping, real cache ownership and owned subprocess lifecycle."""
import asyncio
import hashlib
import inspect
import json
import os
import socket
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import httpx
import pytest

from leapflow.domain.model_service import ModelArtifactSpec, OwnedModelRuntimeSpec, ServiceSpec
from leapflow.hub.model_artifact import run_model_worker, selected_metadata
from leapflow.layout import CacheLayout
from leapflow.llm.provider_registry import LLMProviderRegistry
from leapflow.llm.services.artifact import artifact_directory, hash_file, lock_artifact, publish_manifest, read_manifest
from leapflow.llm.services.config import parse_services
from leapflow.llm.services.protocol import ServiceError
from leapflow.llm.services.runtime import ModelServiceRuntime


FILES = {"model.gguf": b"model", "projector.gguf": b"projector"}


def artifact(source="huggingface"):
    return ModelArtifactSpec(source, "publisher/omni", "a" * 40, tuple(FILES), "model.gguf", "projector.gguf")


def metadata(spec):
    return {"revision": spec.revision, "files": [{"name": name, "size": len(content),
                                               "sha256": hashlib.sha256(content).hexdigest()}
                                              for name, content in FILES.items()]}


def model_owner(tmp_path, *, spec=None, resolve_secret=None):
    spec = spec or ServiceSpec("omni", "openai", "http://127.0.0.1:8080/v1", "omni", "decision", artifact=artifact())
    return ModelServiceRuntime(LLMProviderRegistry(), (spec,), cache_layout=CacheLayout(tmp_path / "cache"),
                               profile_id="test", resolve_secret=resolve_secret)


@pytest.mark.parametrize("source", ["huggingface", "modelscope"])
def test_snapshot_sdk_signatures_and_exact_model_selection(monkeypatch, tmp_path, source):
    spec = artifact(source)
    calls = []
    sdk = ModuleType("huggingface_hub" if source == "huggingface" else "modelscope_hub")
    if source == "huggingface":
        class Api:
            def __init__(self, *, token):
                assert token == "ephemeral"

            def model_info(self, repository, *, revision, files_metadata):
                assert (repository, revision, files_metadata) == (spec.repository, spec.revision, True)
                return SimpleNamespace(sha=revision, siblings=[SimpleNamespace(rfilename=name, size=len(data),
                    lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())) for name, data in FILES.items()])

        def snapshot_download(*, repo_id, repo_type, revision, local_dir, allow_patterns, max_workers, token, etag_timeout):
            calls.append((repo_id, repo_type, revision, local_dir, allow_patterns, max_workers, token, etag_timeout))
            return local_dir

        sdk.HfApi, sdk.snapshot_download = Api, snapshot_download
        monkeypatch.setitem(sys.modules, "huggingface_hub", sdk)
        from leapflow.hub.backends.huggingface import model_snapshot_operation
    else:
        class Api:
            def __init__(self, *, token):
                assert token == "ephemeral"

            def list_repo_files(self, repository, *, repo_type, revision):
                assert (repository, repo_type, revision) == (spec.repository, "model", spec.revision)
                return [SimpleNamespace(path=name, size=len(data), is_dir=False,
                    sha256=hashlib.sha256(data).hexdigest()) for name, data in FILES.items()]

        def snapshot_download(*, model_id, revision, local_dir, allow_file_pattern, max_workers, token, continue_on_error):
            calls.append((model_id, "model", revision, local_dir, allow_file_pattern, max_workers, token, continue_on_error))
            assert continue_on_error is False
            return local_dir

        sdk.HubApi = Api
        compat = ModuleType("modelscope_hub.compat")
        compat.snapshot_download = snapshot_download
        monkeypatch.setitem(sys.modules, "modelscope_hub", sdk)
        monkeypatch.setitem(sys.modules, "modelscope_hub.compat", compat)
        from leapflow.hub.backends.modelscope import model_snapshot_operation
    prepared = model_snapshot_operation("prepare", spec, str(tmp_path), token="ephemeral")
    assert prepared == metadata(spec) and not calls
    assert model_snapshot_operation("download", spec, str(tmp_path), token="ephemeral") == prepared
    assert calls[0][:7] == (spec.repository, "model", spec.revision, str(tmp_path), list(FILES), 4, "ephemeral")


@pytest.mark.parametrize("source", ["huggingface", "modelscope"])
def test_installed_sdk_signature_and_metadata_contract(monkeypatch, tmp_path, source):
    """Bind actual installed SDK signatures, replacing only external hub operations."""
    spec = artifact(source)
    sdk = pytest.importorskip("huggingface_hub" if source == "huggingface" else "modelscope_hub")
    if source == "huggingface":
        snapshot_module, api_type, method_name = sdk, sdk.HfApi, "model_info"
        answer = SimpleNamespace(sha=spec.revision, siblings=[SimpleNamespace(rfilename=name, size=len(data),
            lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())) for name, data in FILES.items()])
        from leapflow.hub.backends.huggingface import model_snapshot_operation
    else:
        snapshot_module = pytest.importorskip("modelscope_hub.compat")
        api_type, method_name = sdk.HubApi, "list_repo_files"
        answer = [sdk.FileInfo(path=name, size=len(data), sha256=hashlib.sha256(data).hexdigest())
                  for name, data in FILES.items()]
        from leapflow.hub.backends.modelscope import model_snapshot_operation
    metadata_signature = inspect.signature(getattr(api_type, method_name))
    download_signature = inspect.signature(snapshot_module.snapshot_download)
    calls = []

    def selected(self, *args, **kwargs):
        metadata_signature.bind(self, *args, **kwargs)
        assert args == (spec.repository,) and kwargs["revision"] == spec.revision
        return answer

    def downloaded(**kwargs):
        download_signature.bind(**kwargs)
        calls.append(kwargs)
        assert kwargs["revision"] == spec.revision and kwargs["max_workers"] == spec.max_workers
        assert kwargs["token"] == "ephemeral-contract-token"
        return kwargs["local_dir"]

    monkeypatch.setattr(api_type, method_name, selected)
    monkeypatch.setattr(snapshot_module, "snapshot_download", downloaded)
    prepared = model_snapshot_operation("prepare", spec, str(tmp_path), token="ephemeral-contract-token")
    assert prepared == metadata(spec) and not calls
    assert model_snapshot_operation("download", spec, str(tmp_path), token="ephemeral-contract-token") == prepared
    assert len(calls) == 1
    if source == "modelscope":
        assert calls[0]["continue_on_error"] is False


def test_artifact_admission_and_manifest_completion(tmp_path):
    spec = artifact()
    for revision in ("main", "master", "latest", "v1"):
        with pytest.raises(ValueError):
            replace(spec, revision=revision)
    for names in (("../model.gguf",), ("*.gguf",), ("/model.gguf",)):
        with pytest.raises(ValueError):
            replace(spec, required_files=names, model_file=names[0], projector_file="")
    with pytest.raises(ValueError):
        selected_metadata(spec, [{"name": "model.gguf", "size": 5}])
    with pytest.raises(ValueError):
        selected_metadata(replace(spec, max_bytes=1), metadata(spec)["files"])
    directory = artifact_directory(CacheLayout(tmp_path), spec)
    lock = lock_artifact(directory)
    try:
        with pytest.raises(ServiceError, match="owned"):
            lock_artifact(directory)
        with pytest.raises(ServiceError):
            publish_manifest(directory, spec, metadata(spec))
        assert not (directory / "manifest.json").exists()
        for name, content in FILES.items():
            (directory / name).write_bytes(content)
        manifest = publish_manifest(directory, spec, metadata(spec))
        assert read_manifest(directory, spec, verify=True) == manifest
        (directory / "projector.gguf").write_bytes(b"corruptor")
        with pytest.raises(ServiceError, match="checksum"):
            read_manifest(directory, spec, verify=True)
    finally:
        lock.close()


def test_catalog_parses_artifacts_without_acquisition(tmp_path):
    data = {"schema_version": 1, "provider": "openai", "base_url": "http://127.0.0.1:8080/v1",
            "model": "omni", "task": "decision", "auth": {"mode": "none"},
            "artifact": {**asdict(artifact()), "required_files": list(FILES)}}
    spec = parse_services({"omni": data})[0]
    owner = model_owner(tmp_path, spec=spec)
    assert spec.artifact == artifact()
    assert owner.describe()["services"][0]["deployment"]["artifact_state"] == "not_checked"
    assert not (tmp_path / "cache").exists()


class DownloadBackend:
    def __init__(self, *, partial=False, block=False):
        self.partial, self.block = partial, block
        self.downloads = 0
        self.entered = asyncio.Event()

    async def prepare_model(self, spec, *, token=""):
        return metadata(spec)

    async def download_model(self, spec, destination, *, token=""):
        self.downloads += 1
        (destination / "model.gguf").write_bytes(FILES["model.gguf"])
        self.entered.set()
        if self.block:
            await asyncio.Event().wait()
        if not self.partial:
            (destination / "projector.gguf").write_bytes(FILES["projector.gguf"])
        return metadata(spec)


@pytest.mark.asyncio
async def test_fresh_cached_partial_and_resumed_download(monkeypatch, tmp_path):
    from leapflow.hub.client import HubClient

    owner = model_owner(tmp_path)
    backend = DownloadBackend(partial=True)
    monkeypatch.setattr(HubClient, "model_backend", lambda self, source: backend)
    try:
        prepared = await owner.model_operation("prepare", "omni")
        assert prepared["downloaded"] is False and backend.downloads == 0
        assert prepared["operation"] == "prepare" and prepared["operation_state"] == "idle"
        with pytest.raises(ServiceError):
            await owner.model_operation("download", "omni")
        directory = artifact_directory(owner._cache_layout, artifact())
        assert not (directory / "manifest.json").exists()
        backend.partial = False
        result = await owner.model_operation("download", "omni")
        assert result["artifact_state"] == "complete" and not result["cached"]
        assert result["operation"] == "download" and result["operation_state"] == "idle"
        assert (await owner.model_operation("download", "omni"))["cached"]
        assert backend.downloads == 2
        assert (await owner.model_operation("status", "omni"))["model_conformance"] == "not_qualified"
    finally:
        await owner.aclose()


@pytest.mark.live
@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("LEAPFLOW_MODEL_SNAPSHOT_SMOKE"), reason="explicit real snapshot smoke only")
async def test_real_selected_snapshot_and_cached_sdk_retry(tmp_path):
    """Opt-in selected model download; no inference, devices, or active profile mutation."""
    declaration = json.loads(Path(os.environ["LEAPFLOW_MODEL_SNAPSHOT_SMOKE"]).read_text())
    spec = parse_services({"omni": declaration})[0]
    root = Path(os.getenv("LEAPFLOW_MODEL_SMOKE_ROOT", str(tmp_path)))
    owner = model_owner(root, spec=spec)
    try:
        prepared = await owner.model_operation("prepare", "omni")
        assert not prepared["downloaded"] and not prepared["serving_started"]
        result = await owner.model_operation("download", "omni")
        assert result["artifact_state"] == "complete" and not result["serving"]
        directory = artifact_directory(owner._cache_layout, spec.artifact)
        manifest = await asyncio.to_thread(read_manifest, directory, spec.artifact, verify=True)
        assert manifest["revision"] == spec.artifact.revision
        assert {item["name"] for item in manifest["files"]} == set(spec.artifact.required_files)
        assert (await owner.model_operation("download", "omni"))["cached"]
        # Exercise the real SDK's local-file retry separately from owner cache reuse.
        lock = lock_artifact(directory)
        try:
            metadata = await run_model_worker(spec.artifact.source, "download", spec.artifact, directory)
            await asyncio.to_thread(read_manifest, directory, spec.artifact, verify=True)
            assert metadata["revision"] == manifest["revision"]
        finally:
            lock.close()
        assert not owner._handles and not owner._deployment._servers
        print(json.dumps({"source": spec.artifact.source, "repository": spec.artifact.repository,
                          "revision": manifest["revision"], "files": manifest["files"],
                          "cache": str(directory), "serving": False}))
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_cancel_and_disable_never_publish_readiness(monkeypatch, tmp_path):
    from leapflow.hub.client import HubClient

    backend = DownloadBackend(block=True)
    monkeypatch.setattr(HubClient, "model_backend", lambda self, source: backend)
    owner = model_owner(tmp_path)
    task = asyncio.create_task(owner.model_operation("download", "omni"))
    await backend.entered.wait()
    assert (await owner.model_operation("status", "omni"))["operation"] == "in_progress"
    await owner.model_operation("stop", "omni")
    assert task.cancelled()
    directory = artifact_directory(owner._cache_layout, artifact())
    assert not (directory / "manifest.json").exists()
    lock_artifact(directory).close()
    backend.block = False
    owner.publish((replace(owner._specs["omni"], enabled=False),))
    with pytest.raises(ServiceError, match="disabled"):
        await owner.model_operation("download", "omni")
    await owner.aclose()


@pytest.mark.asyncio
async def test_sdk_worker_cancellation_reaps_actual_process(monkeypatch, tmp_path):
    spawn = asyncio.create_subprocess_exec
    processes = []

    async def blocked(*args, **kwargs):
        process = await spawn(sys.executable, "-c", "import sys,time;sys.stdin.read();time.sleep(60)", **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", blocked)
    task = asyncio.create_task(run_model_worker("huggingface", "download", artifact(), tmp_path))
    while not processes:
        await asyncio.sleep(.001)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert processes[0].returncode is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("remote,authenticated", [(False, False), (False, True), (True, True)])
async def test_serve_uses_only_verified_local_artifacts_and_exact_owner(monkeypatch, tmp_path, remote, authenticated):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    runtime = OwnedModelRuntimeSpec("llama.cpp", sys.executable, hash_file(Path(sys.executable)), "b" * 40)
    host = "192.0.2.10" if remote else "127.0.0.1"
    secret = "ephemeral-serving-test-key" if authenticated else ""
    spec = ServiceSpec("omni", "openai", f"http://{host}:{port}/v1", "omni", "decision",
                       auth_ref="secret://profile/model/omni" if authenticated else "",
                       allow_remote=remote, artifact=artifact(), runtime=runtime)
    owner = model_owner(tmp_path, spec=spec, resolve_secret=lambda ref: secret)
    monkeypatch.setenv("LLAMA_API_KEY", "unrelated-ambient-key")
    monkeypatch.setenv("LLAMA_ARG_API_KEY_FILE", "/unrelated/ambient/key-file")
    for key in ("LLAMA_ARG_HF_REPO", "LLAMA_ARG_MODEL_URL", "LLAMA_ARG_MMPROJ_URL",
                "LLAMA_ARG_MCP_SERVERS_JSON", "LLAMA_ARG_MEDIA_PATH", "LLAMA_ARG_NO_OFFLINE",
                "LLAMA_ARG_FUTURE_OPTION", "HF_TOKEN"):
        monkeypatch.setenv(key, "unrelated-ambient-value")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/declared/platform/libraries")
    client_factory = httpx.AsyncClient
    probes = []

    async def local_probe(request):
        probes.append((request.url.host, request.headers.get("authorization", "")))
        # Adapt only external I/O: the real child below listens on a hermetic socket.
        request.url = request.url.copy_with(host="127.0.0.1")

    def probe_client(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        return client_factory(**kwargs, event_hooks={"request": [local_probe]})

    monkeypatch.setattr(httpx, "AsyncClient", probe_client)
    directory = artifact_directory(owner._cache_layout, spec.artifact)
    directory.mkdir(parents=True)
    for name, content in FILES.items():
        (directory / name).write_bytes(content)
    spawn = asyncio.create_subprocess_exec
    processes, commands = [], []

    async def executable(*args, **kwargs):
        environment = kwargs.get("env", os.environ)
        assert not any(key.startswith("LLAMA_ARG_") for key in environment)
        assert "HF_TOKEN" not in environment
        assert environment["CUDA_VISIBLE_DEVICES"] == "0"
        assert environment["LD_LIBRARY_PATH"] == "/declared/platform/libraries"
        if "--version" in args:
            assert "LLAMA_API_KEY" not in environment
            return await spawn(sys.executable, "-c", "print('version: 12359 (bbbbbbb)')", **kwargs)
        commands.append(args)
        assert environment.get("LLAMA_API_KEY", "") == secret
        assert "--offline" in args
        script = ("import os;from http.server import HTTPServer,BaseHTTPRequestHandler;"
                  "key=os.environ.get('LLAMA_API_KEY','');"
                  "assert not any(k.startswith('LLAMA_ARG_') for k in os.environ);"
                  "assert 'HF_TOKEN' not in os.environ;"
                  "H=type('H',(BaseHTTPRequestHandler,),{'do_GET':lambda s:"
                  "(s.send_response(200 if s.headers.get('Authorization','')=="
                  "('Bearer '+key if key else '') else 401),s.end_headers()),"
                  "'log_message':lambda *a:None});"
                  f"HTTPServer(('127.0.0.1',{port}),H).serve_forever()")
        process = await spawn(sys.executable, "-c", script, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", executable)
    try:
        with pytest.raises(ServiceError):
            await owner.model_operation("serve", "omni")
        assert not processes  # Merely having files never authorizes serving.
        publish_manifest(directory, spec.artifact, metadata(spec.artifact))
        result = await owner.model_operation("serve", "omni")
        assert result["serving"] and result["process_owner"] == "owned"
        assert result["operation"] == "serve" and result["operation_state"] == "idle"
        assert "--mmproj" in commands[0] and "--model" in commands[0]
        assert commands[0][commands[0].index("--host") + 1] == host
        assert probes and all(probe == (host, f"Bearer {secret}" if secret else "") for probe in probes)
        if secret:
            assert secret not in repr(commands) and secret not in repr(result)
            assert secret not in repr(owner.describe())
        other = model_owner(tmp_path, spec=spec, resolve_secret=lambda ref: secret)
        with pytest.raises(ServiceError, match="owned"):
            await other.model_operation("serve", "omni")
        await other.model_operation("stop", "omni")
        assert processes[0].returncode is None
        await other.aclose()
        assert (await owner.model_operation("serve", "omni"))["pid"] == processes[0].pid
    finally:
        await owner.aclose()
    assert processes[0].returncode is not None
    lock_artifact(directory).close()


@pytest.mark.asyncio
@pytest.mark.parametrize("allow_remote,auth_ref,token,code", [
    (False, "secret://profile/model/omni", "valid-key", "model_runtime_endpoint_unsupported"),
    (True, "", "valid-key", "model_runtime_endpoint_unsupported"),
    (True, "secret://profile/model/omni", None, "model_auth_unavailable"),
    (True, "secret://profile/model/omni", "invalid\nkey", "model_auth_unavailable"),
])
async def test_remote_serve_refuses_missing_authority_before_acquisition(tmp_path, allow_remote, auth_ref, token, code):
    runtime = OwnedModelRuntimeSpec("llama.cpp", sys.executable, hash_file(Path(sys.executable)), "b" * 40)
    spec = ServiceSpec("omni", "openai", "http://192.0.2.10:8080/v1", "omni", "decision",
                       allow_remote=allow_remote, auth_ref=auth_ref, artifact=artifact(), runtime=runtime)
    owner = model_owner(tmp_path, spec=spec, resolve_secret=lambda ref: token)
    try:
        with pytest.raises(ServiceError) as failure:
            await owner.model_operation("serve", "omni")
        assert failure.value.failure.code == code
        assert not (tmp_path / "cache").exists() and not owner._deployment._servers
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_serving_resolver_failure_is_redacted_before_acquisition(tmp_path):
    def broken(ref):
        raise ValueError("credential-material-must-not-leak")

    runtime = OwnedModelRuntimeSpec("llama.cpp", sys.executable, hash_file(Path(sys.executable)), "b" * 40)
    spec = ServiceSpec("omni", "openai", "http://127.0.0.1:8080/v1", "omni", "decision",
                       auth_ref="secret://profile/model/omni", artifact=artifact(), runtime=runtime)
    owner = model_owner(tmp_path, spec=spec, resolve_secret=broken)
    try:
        with pytest.raises(ServiceError) as failure:
            await owner.model_operation("serve", "omni")
        assert failure.value.failure.code == "model_auth_unavailable"
        assert "credential-material" not in str(failure.value)
        assert failure.value.__suppress_context__ and not (tmp_path / "cache").exists()
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_failed_start_releases_snapshot_and_cancels_owner(monkeypatch, tmp_path):
    spawn = asyncio.create_subprocess_exec
    processes = []
    runtime = OwnedModelRuntimeSpec("llama.cpp", sys.executable, hash_file(Path(sys.executable)), "b" * 40,
                                   startup_timeout_s=.1)
    spec = ServiceSpec("omni", "openai", "http://127.0.0.1:1/v1", "omni", "decision", artifact=artifact(), runtime=runtime)
    owner = model_owner(tmp_path, spec=spec)
    directory = artifact_directory(owner._cache_layout, spec.artifact)
    directory.mkdir(parents=True)
    for name, content in FILES.items():
        (directory / name).write_bytes(content)
    publish_manifest(directory, spec.artifact, metadata(spec.artifact))

    async def executable(*args, **kwargs):
        if "--version" in args:
            return await spawn(sys.executable, "-c", "print('version: 12359 (bbbbbbb)')", **kwargs)
        process = await spawn(sys.executable, "-c", "import time;time.sleep(60)", **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", executable)
    with pytest.raises(TimeoutError):
        await owner.model_operation("serve", "omni")
    assert processes[0].returncode is not None
    lock_artifact(directory).close()
    await owner.aclose()


@pytest.mark.parametrize("raw", [b"[]", b"null", b"42", b'{"schema_version":1,"state":"complete"}'])
def test_malformed_manifest_is_typed_unavailable(tmp_path, raw):
    (tmp_path / "manifest.json").write_bytes(raw)
    with pytest.raises(ServiceError) as failure:
        read_manifest(tmp_path, artifact())
    assert failure.value.failure.code == "model_artifact_incomplete"


def test_portable_lock_contention_closes_descriptor(monkeypatch, tmp_path):
    import errno
    import leapflow.llm.services.artifact as module

    handles = []
    def windows_contention(handle, *, blocking):
        assert blocking is False
        handles.append(handle)
        raise PermissionError(errno.EACCES, "busy")

    monkeypatch.setattr(module, "lock_fd", windows_contention)
    with pytest.raises(ServiceError) as failure:
        lock_artifact(tmp_path)
    assert failure.value.failure.code == "model_busy" and handles[0].closed


@pytest.mark.asyncio
async def test_cancel_during_worker_spawn_retains_and_reaps_child(monkeypatch, tmp_path):
    spawn = asyncio.create_subprocess_exec
    entered, release = asyncio.Event(), asyncio.Event()
    processes = []

    async def delayed(*args, **kwargs):
        process = await spawn(sys.executable, "-c", "import time;time.sleep(60)", **kwargs)
        processes.append(process)
        entered.set()
        await release.wait()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed)
    task = asyncio.create_task(run_model_worker("huggingface", "download", artifact(), tmp_path))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    assert processes[0].returncode is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["huggingface", "modelscope"])
@pytest.mark.parametrize("operation", ["download", "serve"])
async def test_repeated_cancel_after_spawn_retains_operation_until_reaping(monkeypatch, tmp_path, source, operation):
    """Actual child and cache owners; only the external exit-confirmation boundary waits."""
    pytest.importorskip("huggingface_hub" if source == "huggingface" else "modelscope_hub")
    import leapflow.hub.model_artifact as worker
    import leapflow.llm.services.serving as serving

    spawn = asyncio.create_subprocess_exec
    reading, reaping, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    processes, native_waits = [], []
    runtime = OwnedModelRuntimeSpec("llama.cpp", sys.executable, hash_file(Path(sys.executable)), "b" * 40)
    spec = ServiceSpec("omni", "openai", "http://127.0.0.1:1/v1", "unused", "decision", artifact=artifact(source),
                       runtime=runtime if operation == "serve" else None)
    owner, other = model_owner(tmp_path, spec=spec), model_owner(tmp_path, spec=spec)
    directory = artifact_directory(owner._cache_layout, spec.artifact)
    if operation == "serve":
        directory.mkdir(parents=True)
        for name, content in FILES.items():
            (directory / name).write_bytes(content)
        publish_manifest(directory, spec.artifact, metadata(spec.artifact))

    async def acquired(*args, **kwargs):
        process = await spawn(sys.executable, "-c", "import time;time.sleep(60)", **kwargs)
        processes.append(process)
        wait = process.wait
        native_waits.append(wait)

        async def confirm_exit():
            reaping.set()
            await release.wait()
            return await wait()

        process.wait = confirm_exit
        return process

    read = worker.read_bounded_pipe

    async def observe_read(*args):
        reading.set()
        return await read(*args)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", acquired)
    monkeypatch.setattr(worker, "read_bounded_pipe", observe_read)
    monkeypatch.setattr(serving, "read_bounded_pipe", observe_read)
    task = asyncio.create_task(owner.model_operation(operation, "omni"))
    try:
        await asyncio.wait_for(reading.wait(), 2)
        task.cancel()
        await asyncio.wait_for(reaping.wait(), 2)
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not task.done(), "Repeated cancellation abandoned unconfirmed process reaping"
            assert owner._deployment._operations.get("omni") is task
            for candidate in (owner, other):
                with pytest.raises(ServiceError) as failure:
                    await candidate.model_operation(operation, "omni")
                assert failure.value.failure.code == "model_busy"
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert processes[0].returncode is not None
        assert not owner._deployment._operations and not owner._deployment._servers
        assert (directory / "manifest.json").exists() == (operation == "serve")
        lock_artifact(directory).close()
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        for process, wait in zip(processes, native_waits):
            if process.returncode is None:
                process.kill()
            await wait()
        await owner.aclose()
        await other.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["huggingface", "modelscope"])
@pytest.mark.parametrize("operation", ["download", "serve"])
async def test_repeated_cancel_during_owned_spawn_retains_exact_operation_and_cache(monkeypatch, tmp_path, source, operation):
    """Real owners/cache/children, substituting only the external SDK process boundary."""
    pytest.importorskip("huggingface_hub" if source == "huggingface" else "modelscope_hub")
    spawn = asyncio.create_subprocess_exec
    entered, release = asyncio.Event(), asyncio.Event()
    processes = []
    runtime = OwnedModelRuntimeSpec("llama.cpp", sys.executable, hash_file(Path(sys.executable)), "b" * 40)
    spec = ServiceSpec("omni", "openai", "http://127.0.0.1:1/v1", "unused", "decision", artifact=artifact(source),
                       runtime=runtime if operation == "serve" else None)
    owner, other = model_owner(tmp_path, spec=spec), model_owner(tmp_path, spec=spec)
    directory = artifact_directory(owner._cache_layout, spec.artifact)
    if operation == "serve":
        directory.mkdir(parents=True)
        for name, content in FILES.items():
            (directory / name).write_bytes(content)
        publish_manifest(directory, spec.artifact, metadata(spec.artifact))

    async def delayed(*args, **kwargs):
        process = await spawn(sys.executable, "-c", "import time;time.sleep(60)", **kwargs)
        processes.append(process)
        entered.set()
        await release.wait()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed)
    task = asyncio.create_task(owner.model_operation(operation, "omni"))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not task.done(), "Repeated cancellation must not abandon the pending owned child"
            assert owner._deployment._operations.get("omni") is task
            assert processes[0].returncode is None
            with pytest.raises(ServiceError) as failure:
                await other.model_operation(operation, "omni")
            assert failure.value.failure.code == "model_busy"
            with pytest.raises(ServiceError) as failure:
                await owner.model_operation(operation, "omni")
            assert failure.value.failure.code == "model_busy"
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert processes[0].returncode is not None
        assert not owner._deployment._operations
        assert (directory / "manifest.json").exists() == (operation == "serve")
        state = (await owner.model_operation("status", "omni"))["artifact_state"]
        assert state == ("complete" if operation == "serve" else "incomplete")
        assert not owner._deployment._servers
        lock_artifact(directory).close()
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        for process in processes:
            if process.returncode is None:
                process.kill()
            await process.wait()
        await owner.aclose()
        await other.aclose()


@pytest.mark.parametrize("version, expected", [
    ("version: 1.0.0-dev (build 12359, commit b1b770d90d94cad9e9ea5b993bdbc383a522fb28)", 12359),
    ("version: 0.8.0 (build 11960, commit b1b770d)", 11960),
    ("version: 12359 (b1b770d)", 12359),
    ("b12359-b1b770d", 12359),
    ("version: 1.0.0-dev (build 11959, commit b1b770d)", None),
    ("version: 1.0.0-dev (build 12359, commit deadbee)", None),
    ("version: 1.0.0-dev (build 12359, commit ab1b770d)", None),
    ("version: 12359.1.0 (b1b770d)", None),
])
async def test_runtime_accepts_actual_upstream_semver_and_exact_source(monkeypatch, tmp_path, version, expected):
    """Use upstream's actual build-info format and retain legacy nightly support."""
    spawn = asyncio.create_subprocess_exec
    runtime = OwnedModelRuntimeSpec("llama.cpp", sys.executable, hash_file(Path(sys.executable)),
                                   "b1b770d90d94cad9e9ea5b993bdbc383a522fb28")
    owner = model_owner(tmp_path, spec=ServiceSpec("omni", "openai", "http://127.0.0.1:1/v1", "omni", "decision",
                                                 artifact=artifact(), runtime=runtime))
    processes = []

    async def executable(*args, **kwargs):
        process = await spawn(sys.executable, "-c", f"print({version!r})", **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", executable)
    try:
        if expected is None:
            with pytest.raises(ServiceError) as failure:
                await owner._deployment._prepare_runtime(owner._specs["omni"])
            assert failure.value.failure.code == "model_runtime_mismatch"
        else:
            prepared = await owner._deployment._prepare_runtime(owner._specs["omni"])
            assert prepared["build"] == expected
        assert all(process.returncode is not None for process in processes)
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_version_probe_reads_split_output_and_bounds_oversize(monkeypatch, tmp_path):
    spawn = asyncio.create_subprocess_exec
    processes = []
    runtime = OwnedModelRuntimeSpec("llama.cpp", sys.executable, hash_file(Path(sys.executable)), "b" * 40,
                                   startup_timeout_s=2)
    owner = model_owner(tmp_path, spec=ServiceSpec("omni", "openai", "http://127.0.0.1:1/v1", "omni", "decision",
                                                 artifact=artifact(), runtime=runtime))
    script = "import sys,time;print('version:',flush=True);time.sleep(.02);print('12359 (bbbbbbb)')"

    async def executable(*args, **kwargs):
        process = await spawn(sys.executable, "-c", script, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", executable)
    try:
        prepared = await owner._deployment._prepare_runtime(owner._specs["omni"])
        assert prepared["build"] == 12359
        script = "import sys,time;sys.stdout.write('x'*32769);sys.stdout.flush();time.sleep(60)"
        with pytest.raises(ServiceError) as failure:
            await owner._deployment._prepare_runtime(owner._specs["omni"])
        assert failure.value.failure.code == "model_runtime_mismatch"
        assert all(process.returncode is not None for process in processes)
    finally:
        await owner.aclose()


def test_generic_runtime_declaration_and_placeholders(tmp_path):
    """Non-llama engines are data: validated launch arguments plus an optional working directory."""
    runtime = {"engine": "openai_bridge", "executable": str(Path(sys.executable)), "executable_sha256": "a" * 64,
               "source_revision": "b" * 40, "arguments": ["--port", "{port}", "--alias", "{model}"],
               "working_directory": str(tmp_path)}
    data = {"schema_version": 1, "provider": "openai", "base_url": "http://127.0.0.1:8080/v1", "model": "omni",
            "task": "decision", "auth": {"mode": "none"},
            "artifact": {**asdict(artifact()), "required_files": list(FILES)}, "runtime": runtime}
    spec = parse_services({"omni": data})[0]
    assert spec.runtime.arguments == ("--port", "{port}", "--alias", "{model}")
    assert spec.declaration()["runtime"]["arguments"] == ["--port", "{port}", "--alias", "{model}"]
    assert spec.runtime.expand_arguments({"port": "9000", "model": "m"}) == ("--port", "9000", "--alias", "m")
    for invalid in ({**runtime, "arguments": []}, {**runtime, "arguments": ["{unknown}"]},
                    {**runtime, "arguments": ["{port:04d}"]}, {**runtime, "arguments": ["{model.real}"]},
                    {**runtime, "arguments": "--port {port}"}, {**runtime, "arguments": ["{port"]},
                    {**runtime, "working_directory": "relative/dir"}, {**runtime, "engine": "Bad Engine"},
                    {**runtime, "arguments": ["--x"] * 65}):
        with pytest.raises(ValueError):
            parse_services({"omni": {**data, "runtime": invalid}})


@pytest.mark.asyncio
async def test_generic_runtime_launches_declared_command_in_working_directory(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    dump = tmp_path / "launch.json"
    launcher = tmp_path / "bridge"
    launcher.write_text(f"""#!{sys.executable}
import json, os, sys
from http.server import HTTPServer, BaseHTTPRequestHandler
if "--version" in sys.argv:
    sys.exit(2)
json.dump({{"argv": sys.argv[1:], "cwd": os.getcwd()}}, open({str(dump)!r}, "w"))
port = int(sys.argv[sys.argv.index("--port") + 1])
H = type("H", (BaseHTTPRequestHandler,), {{"do_GET": lambda s: (s.send_response(200), s.end_headers()),
                                          "log_message": lambda *a: None}})
HTTPServer(("127.0.0.1", port), H).serve_forever()
""")
    launcher.chmod(0o755)
    runtime = OwnedModelRuntimeSpec(
        "openai_bridge", str(launcher), hash_file(launcher), "b" * 40, context_size=4096, gpu_layers=12,
        startup_timeout_s=5, stop_timeout_s=5,
        arguments=("--model-path", "{model_path}", "--artifact-dir", "{artifact_dir}", "--port", "{port}",
                   "--alias", "{model}", "--ctx", "{context_size}", "--ngl", "{gpu_layers}",
                   "--cwd", "{working_directory}"),
        working_directory=str(tmp_path))
    spec = ServiceSpec("omni", "openai", f"http://127.0.0.1:{port}/v1", "MiniCPM-o-4_5", "decision",
                       artifact=artifact(), runtime=runtime)
    owner = model_owner(tmp_path, spec=spec)
    directory = artifact_directory(owner._cache_layout, spec.artifact)
    directory.mkdir(parents=True)
    for name, content in FILES.items():
        (directory / name).write_bytes(content)
    publish_manifest(directory, spec.artifact, metadata(spec.artifact))
    try:
        with pytest.raises(ServiceError) as failure:
            await owner._deployment._prepare_runtime(replace(owner._specs["omni"], runtime=replace(
                runtime, working_directory=str(tmp_path / "missing"))))
        assert failure.value.failure.code == "model_runtime_unavailable"
        result = await owner.model_operation("serve", "omni")
        assert result["serving"] and result["runtime"]["engine"] == "openai_bridge"
        assert result["runtime"]["build"] is None
        launched = json.loads(dump.read_text())
        assert launched["cwd"] == str(tmp_path)
        assert launched["argv"] == ["--model-path", str(directory / "model.gguf"), "--artifact-dir", str(directory),
                                    "--port", str(port), "--alias", "MiniCPM-o-4_5", "--ctx", "4096",
                                    "--ngl", "12", "--cwd", str(tmp_path)]
    finally:
        await owner.aclose()

