# Copyright (c) Alibaba, Inc. and its affiliates.
"""Neutral model snapshots, separate from skill serialization.

SDK work runs in a connection-owned subprocess: cancellation stops the downloader,
not merely the coroutine waiting for a non-cancellable SDK thread. No SDK import or
acquisition occurs when the hub or model-service catalog is composed.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from leapflow.domain.model_service import ModelArtifactSpec
from leapflow.llm.services.protocol import ServiceError
from leapflow.utils.process_group import create_owned_process, read_bounded_pipe, reap_owned_process


@runtime_checkable
class ModelArtifactBackend(Protocol):
    async def prepare_model(self, spec: ModelArtifactSpec, *, token: str = "") -> dict[str, Any]: ...

    async def download_model(self, spec: ModelArtifactSpec, destination: Path, *, token: str = "") -> dict[str, Any]: ...


async def run_model_worker(source: str, operation: str, spec: ModelArtifactSpec,
                           destination: Path | None = None, *, token: str = "") -> dict[str, Any]:
    """Stop and reap exactly the worker started by this invocation on every exit."""
    from dataclasses import asdict

    process = await create_owned_process(
        sys.executable, "-m", "leapflow.hub.model_artifact",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(spec.download_timeout_s):
            assert process.stdin is not None and process.stdout is not None
            process.stdin.write(json.dumps({"source": source, "operation": operation,
                                           "spec": asdict(spec), "destination": str(destination or ""),
                                           "token": token}).encode())
            await process.stdin.drain()
            process.stdin.close()
            raw = await read_bounded_pipe(process.stdout, 65536)
            await process.wait()
            if process.returncode:
                raise ServiceError("Model hub operation failed; check SDK, access, pinned revision and files",
                                   code="model_artifact_unavailable", recoverable=True)
            result = json.loads(raw)
            if not isinstance(result, dict) or not result.get("ok"):
                raise ServiceError("Model hub returned invalid metadata", code="model_artifact_invalid")
            return result
    except BufferError as exc:
        raise ServiceError("Model hub metadata exceeds its bound", code="model_artifact_invalid") from exc
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ServiceError("Model hub returned malformed bounded metadata", code="model_artifact_invalid") from exc
    except TimeoutError as exc:
        raise ServiceError("Model hub deadline exhausted; retry explicitly to resume verified files",
                           code="model_artifact_timeout", recoverable=True) from exc
    finally:
        await reap_owned_process(process)


def selected_metadata(spec: ModelArtifactSpec, entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Refuse absent quantizations/projectors or unknown/oversized selected files."""
    selected = {entry["name"]: entry for entry in entries if entry["name"] in spec.required_files}
    if set(selected) != set(spec.required_files):
        raise ValueError("Required model/projector files unavailable; conversion must be explicit")
    if any(type(entry["size"]) is not int or entry["size"] <= 0 for entry in selected.values()):
        raise ValueError("Required files have invalid or unknown sizes")
    if sum(entry["size"] for entry in selected.values()) > spec.max_bytes:
        raise ValueError("Selected model exceeds the declared storage budget")
    return {"revision": spec.revision, "files": [selected[name] for name in spec.required_files]}


def _worker() -> None:
    """Private subprocess entry; credentials exist only in memory and stdin."""
    try:
        data = json.loads(sys.stdin.buffer.read(65537))
        spec = ModelArtifactSpec(**{**data["spec"], "required_files": tuple(data["spec"]["required_files"])})
        source = data["source"]
        # Keep SDK progress/log output out of the bounded metadata channel.
        with contextlib.redirect_stdout(sys.stderr):
            if source == "huggingface":
                from leapflow.hub.backends.huggingface import model_snapshot_operation
            elif source == "modelscope":
                from leapflow.hub.backends.modelscope import model_snapshot_operation
            else:
                raise ValueError("Unsupported model artifact source")
            result = model_snapshot_operation(data["operation"], spec, data["destination"], token=data["token"])
        sys.stdout.write(json.dumps({"ok": True, **result}))
    except Exception:
        # SDK exceptions can contain credentials and signed URLs; never serialize them.
        sys.exit(2)


if __name__ == "__main__":
    _worker()
