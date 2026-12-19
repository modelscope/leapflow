# Copyright (c) Alibaba, Inc. and its affiliates.
"""Optional SDK boundary tests drive actual runtime/generation/stream ownership."""
import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from leapflow.domain.events import RecordScope
from leapflow.domain.media_stream import MediaFormat, MediaReference
from leapflow.domain.model_service import ModelStreamLimits, ServiceSpec
from leapflow.domain.model_stream import ModelStreamInput
from leapflow.llm.provider_registry import LLMProviderRegistry
from leapflow.llm.services import qwen_asr
from leapflow.llm.services.protocol import ServiceError
from leapflow.llm.services.runtime import ModelServiceRuntime

SCOPE = RecordScope("profile", "workspace", "session")
PCM = b"\0\1" * 320


class Resolver:
    def resolve(self, reference, *, scope):
        assert scope == reference.scope
        return PCM


def media(epoch=0):
    reference = MediaReference(SCOPE, "microphone", "pcm", "stream", epoch, 0, "source",
        MediaFormat("audio", "pcm_s16le", sample_rate=16000, channels=1), "buffer", len(PCM),
        1, 1, 100, "admitted", duration_s=.02)
    return ModelStreamInput("media", epoch, media=reference, payload=PCM)


def owner(tmp_path, *, timeout=1):
    registry = LLMProviderRegistry()
    registry.register_stream_factory(qwen_asr.QwenASRStreamFactory())
    spec = ServiceSpec("asr", "mlx-qwen3-asr", "http://localhost", str(tmp_path), "asr",
                       processing_location="local", stream=ModelStreamLimits(operation_timeout_s=timeout))
    return ModelServiceRuntime(registry, (spec,)), registry


def result(**changes):
    return SimpleNamespace(**{"text": "拍照并打开 /tmp/photo.png", "language": "Chinese",
        "finish_reason": "eos", "truncated": False, "chunks": [{"generated_tokens": 12}], **changes})


@pytest.mark.asyncio
async def test_session_is_shared_across_attachments_but_buffers_are_not(tmp_path, monkeypatch):
    loads = []
    threads = []
    def load(path):
        loads.append(path)
        threads.append(threading.get_ident())
        return object()
    def decode(*args):
        threads.append(threading.get_ident())
        assert args[1] == PCM and args[2] == 16000
        return result()
    monkeypatch.setattr(qwen_asr, "_load_session", load)
    monkeypatch.setattr(qwen_asr, "_decode", decode)
    runtime, _ = owner(tmp_path)
    assert not loads
    first = await runtime.acquire_stream("asr", scope=SCOPE, resolver=Resolver())
    await first.send(media())
    await first.send(ModelStreamInput("commit", 0))
    event = await first.receive()
    assert event.text == result().text and event.language == "Chinese" and event.attempt_id
    assert event.usage_tokens == 12 and event.committed
    await first.aclose()
    # An unrelated catalog revision must not reload an unchanged service.
    runtime._number += 1
    second = await runtime.acquire_stream("asr", scope=replace(SCOPE, session_id="other"))
    await second.send(ModelStreamInput("commit", 0))
    assert (await second.receive()).kind == "completed"
    assert first.generation == second.generation
    await runtime.aclose()
    assert len(loads) == 1 and len(set(threads)) == 1
    assert not runtime._streams and not runtime._stream_generations


@pytest.mark.asyncio
async def test_interrupt_keeps_native_slot_and_disposal_until_actual_drain(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(qwen_asr, "_load_session", lambda path: object())
    def decode(*args):
        entered.set()
        assert release.wait(3)
        return result()
    monkeypatch.setattr(qwen_asr, "_decode", decode)
    runtime, registry = owner(tmp_path, timeout=.05)
    handle = await runtime.acquire_stream("asr", scope=SCOPE, resolver=Resolver())
    try:
        await handle.send(media())
        commit = asyncio.create_task(handle.send(ModelStreamInput("commit", 0)))
        assert await asyncio.to_thread(entered.wait, 1)
        await handle.cancel(1)
        assert commit.done()
        await handle.send(media(1))
        with pytest.raises(ServiceError) as busy:
            await handle.send(ModelStreamInput("commit", 1))
        assert busy.value.failure.code == "model_busy"
        registry.unregister_stream_factory("mlx-qwen3-asr")
        with pytest.raises(ServiceError) as pending:
            await handle.aclose()
        assert pending.value.failure.code == "model_cleanup_pending"
        assert handle in runtime._streams and not handle.status()["cleanup_complete"]
        assert runtime._stream_generations
    finally:
        release.set()
        await runtime.aclose()
    assert handle.status()["cleanup_complete"] and not runtime._streams
    assert not runtime._stream_generations


@pytest.mark.asyncio
async def test_cancelled_load_is_retained_and_reused_without_second_native_load(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []
    def load(path):
        calls.append(path)
        entered.set()
        assert release.wait(3)
        return object()
    monkeypatch.setattr(qwen_asr, "_load_session", load)
    runtime, _ = owner(tmp_path)
    try:
        acquisition = asyncio.create_task(runtime.acquire_stream("asr", scope=SCOPE))
        assert await asyncio.to_thread(entered.wait, 1)
        acquisition.cancel()
        with pytest.raises(asyncio.CancelledError):
            await acquisition
        assert runtime._stream_generations and not runtime._stream_openings
        again = asyncio.create_task(runtime.acquire_stream("asr", scope=SCOPE))
        await asyncio.sleep(.01)
        assert len(calls) == 1
        release.set()
        await again
    finally:
        release.set()
        await runtime.aclose()
    assert not runtime._stream_generations


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [{"truncated": True}, {"text": 3}, {"finish_reason": "length"},
    {"finish_reason": "mixed"}, {"finish_reason": "repetition"}, {"chunks": None},
    {"chunks": [{}]}, {"chunks": [{"generated_tokens": True}]},
    {"chunks": [{"generated_tokens": -1}]}, {"chunks": "malformed"}])
async def test_rejects_truncation_and_malformed_results(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(qwen_asr, "_load_session", lambda path: object())
    monkeypatch.setattr(qwen_asr, "_decode", lambda *args: result(**bad))
    runtime, _ = owner(tmp_path)
    try:
        handle = await runtime.acquire_stream("asr", scope=SCOPE, resolver=Resolver())
        await handle.send(media())
        with pytest.raises(ServiceError) as failure:
            await handle.send(ModelStreamInput("commit", 0))
        assert failure.value.failure.code == "model_invalid_output"
    finally:
        await runtime.aclose()


def test_missing_model_and_optional_sdk_are_actionable(tmp_path, monkeypatch):
    runtime, _ = owner(tmp_path)
    spec = runtime._specs["asr"]
    with pytest.raises(ServiceError):
        qwen_asr.QwenASRStreamFactory().create_generation(replace(spec, model="remote/model"))
    import builtins
    original = builtins.__import__
    def absent(name, *args, **kwargs):
        if name == "mlx_qwen3_asr":
            raise ImportError("optional dependency intentionally absent")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", absent)
    with pytest.raises(ServiceError) as failure:
        qwen_asr._load_session(str(tmp_path))
    assert failure.value.failure.code == "model_capability_unavailable"


def test_incomplete_local_directory_never_enters_sdk_resolver(tmp_path, monkeypatch):
    import sys
    calls = []
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr", SimpleNamespace(Session=lambda **kwargs: calls.append(kwargs)))
    with pytest.raises(ServiceError) as failure:
        qwen_asr._load_session(str(tmp_path))
    assert failure.value.failure.code == "model_capability_unavailable" and not calls
