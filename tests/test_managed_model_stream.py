# Copyright (c) Alibaba, Inc. and its affiliates.
"""Stateful streams use real provider/task registries and runtime ownership."""
import asyncio
from dataclasses import replace

import pytest

from leapflow.domain.events import RecordScope
from leapflow.domain.model_service import ModelStreamLimits, ServiceSpec
from leapflow.domain.model_stream import ModelStreamEvent, ModelStreamInput
from leapflow.llm.provider_registry import LLMProviderRegistry
from leapflow.llm.services.protocol import ServiceError
from leapflow.llm.services.runtime import ModelServiceRuntime


class Stream:
    def __init__(self):
        self.events = asyncio.Queue()
        self.closed = False
        self.epoch = 0

    async def send(self, item):
        await self.events.put(ModelStreamEvent("completed", item.epoch))

    async def receive(self):
        return await self.events.get()

    async def cancel(self, epoch):
        self.epoch = epoch

    async def aclose(self):
        self.closed = True


class Factory:
    provider_id = "test-stream"
    tasks = ("tts",)

    def __init__(self, *, block=False, malformed=False):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.block = block
        self.malformed = malformed
        self.instances = []

    async def create_stream(self, spec, *, scope, credential, limits):
        self.entered.set()
        if self.block:
            await self.release.wait()
        stream = object() if self.malformed else Stream()
        self.instances.append(stream)
        return stream


def runtime(*, factory=None, limits=None, remote=False, capacity=1):
    registry = LLMProviderRegistry()
    factory = factory or Factory()
    registry.register_stream_factory(factory)
    spec = ServiceSpec("speech", factory.provider_id, "http://localhost", "configured", "tts",
        stream=limits or ModelStreamLimits(), processing_location="remote" if remote else "local",
        allow_remote=remote)
    spec = replace(spec, limits=replace(spec.limits, max_inflight=capacity))
    owner = ModelServiceRuntime(registry, (spec,))
    return owner, registry, factory


SCOPE = RecordScope("profile", "workspace", "session")


@pytest.mark.asyncio
async def test_local_synthesis_acknowledges_job_before_playback_paced_drain(monkeypatch):
    import io
    import sys
    import wave
    from leapflow.llm.services.local_audio import EspeakStream

    audio = io.BytesIO()
    with wave.open(audio, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(b"\0" * (640 * 20))
    spawn = asyncio.create_subprocess_exec
    async def executable(*args, **kwargs):
        script = "import sys;sys.stdin.buffer.read();sys.stdout.buffer.write(bytes.fromhex(" + repr(audio.getvalue().hex()) + "))"
        return await spawn(sys.executable, "-c", script, **kwargs)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", executable)

    class LocalFactory(Factory):
        async def create_stream(self, spec, *, scope, credential, limits):
            stream = EspeakStream(sys.executable, "test", limits)
            self.instances.append(stream)
            return stream
    limits = ModelStreamLimits(operation_timeout_s=.1)
    owner, _, factory = runtime(factory=LocalFactory(), limits=limits)
    handle = await owner.acquire_stream("speech", scope=SCOPE)
    try:
        await handle.send(ModelStreamInput("text", 0, text="A longer response"))
        assert factory.instances[0]._job is not None
        with pytest.raises(ServiceError) as busy:
            await handle.send(ModelStreamInput("text", 0, text="No unbounded job queue"))
        assert busy.value.failure.code == "model_busy"
        chunks = []
        while True:
            event = await asyncio.wait_for(handle.receive(), 1)
            if event.kind == "completed":
                break
            chunks.append(event.payload)
            await asyncio.sleep(len(event.payload) / 32000)
        assert b"".join(chunks) == b"\0" * (640 * 20)
        assert len(chunks) == 20 and not handle.status()["closed"]
    finally:
        await owner.aclose()
    assert factory.instances[0].closed and factory.instances[0]._process is None
    assert factory.instances[0]._job is None


@pytest.mark.asyncio
async def test_local_synthesis_cancels_owned_job_and_delivers_typed_failure():
    from leapflow.llm.services.local_audio import EspeakStream
    stream = EspeakStream("/nonexistent/leapflow-synthesizer", "test", ModelStreamLimits())
    try:
        await stream.send(ModelStreamInput("text", 0, text="hello"))
        with pytest.raises(ServiceError) as failure:
            await asyncio.wait_for(stream.receive(), 1)
        assert failure.value.failure.code == "model_provider_failed"
        entered = asyncio.Event()
        async def synthesize(item):
            entered.set()
            await asyncio.Event().wait()
        stream._synthesize = synthesize
        await stream.send(ModelStreamInput("text", 0, text="cancel"))
        await entered.wait()
        await stream.cancel(1)
        assert stream._job is None and stream._events.empty()
    finally:
        await stream.aclose()


@pytest.mark.asyncio
async def test_stream_scope_epoch_capacity_and_cleanup():
    owner, registry, factory = runtime()
    handle = await owner.acquire_stream("speech", scope=SCOPE)
    try:
        with pytest.raises(ServiceError):
            await owner.acquire("speech")
        with pytest.raises(ServiceError) as error:
            await owner.acquire_stream("speech", scope=replace(SCOPE, session_id="other"))
        assert error.value.failure.code == "model_busy"
        await handle.send(ModelStreamInput("text", 0, text="hello"))
        assert (await handle.receive()).kind == "completed"
        await handle.cancel(1)
        with pytest.raises(ServiceError):
            await handle.send(ModelStreamInput("text", 0, text="obsolete"))
        assert handle.status()["scope"]["session_id"] == "session"
    finally:
        await owner.aclose()
    assert factory.instances[0].closed and not owner._streams and not owner._stream_openings


@pytest.mark.asyncio
async def test_withdrawal_cancels_pending_reader_and_removes_delivery():
    owner, registry, factory = runtime()
    handle = await owner.acquire_stream("speech", scope=SCOPE)
    reader = asyncio.create_task(handle.receive())
    await asyncio.sleep(0)
    registry.unregister_stream_factory(factory.provider_id)
    with pytest.raises(asyncio.CancelledError):
        await reader
    with pytest.raises(ServiceError) as error:
        await handle.send(ModelStreamInput("text", 0, text="late"))
    assert error.value.failure.code == "model_capability_removed"
    await owner.aclose()
    assert factory.instances[0].closed


@pytest.mark.asyncio
async def test_withdrawal_cancels_factory_opening_and_releases_reservation():
    factory = Factory(block=True)
    owner, registry, _ = runtime(factory=factory)
    opening = asyncio.create_task(owner.acquire_stream("speech", scope=SCOPE))
    await factory.entered.wait()
    registry.unregister_stream_factory(factory.provider_id)
    with pytest.raises(asyncio.CancelledError):
        await opening
    assert not owner._stream_openings and not owner._streams
    await owner.aclose()


@pytest.mark.asyncio
async def test_invalid_factory_preserves_typed_failure():
    owner, _, _ = runtime(factory=Factory(malformed=True))
    with pytest.raises(ServiceError) as error:
        await owner.acquire_stream("speech", scope=SCOPE)
    assert error.value.failure.code == "model_provider_unsupported"
    assert not owner._stream_openings
    await owner.aclose()


@pytest.mark.asyncio
async def test_partial_stream_drain_retains_capacity_after_cleanup_timeout():
    release = asyncio.Event()
    closed = asyncio.Event()

    class Partial:
        async def aclose(self):
            await release.wait()
            closed.set()

    class PartialFactory(Factory):
        async def create_stream(self, spec, *, scope, credential, limits):
            return Partial()

    owner, _, _ = runtime(factory=PartialFactory(),
                          limits=ModelStreamLimits(operation_timeout_s=.01))
    try:
        with pytest.raises(ServiceError) as error:
            await owner.acquire_stream("speech", scope=SCOPE)
        assert error.value.failure.code == "model_provider_unsupported"
        assert len(owner._streams) == 1 and not closed.is_set()
        with pytest.raises(ServiceError) as busy:
            await owner.acquire_stream("speech", scope=SCOPE)
        assert busy.value.failure.code == "model_busy"
        release.set()
        await asyncio.wait_for(closed.wait(), 1)
        await asyncio.sleep(0)
        assert not owner._streams
    finally:
        release.set()
        await owner.aclose()


@pytest.mark.asyncio
async def test_budget_exhaustion_closes_and_raw_input_never_reaches_factory():
    owner, _, factory = runtime(limits=ModelStreamLimits(max_input_bytes=4))
    handle = await owner.acquire_stream("speech", scope=SCOPE)
    with pytest.raises(ServiceError) as error:
        await handle.send(ModelStreamInput("text", 0, payload=b"raw"))
    assert error.value.failure.code == "model_invalid_request"
    with pytest.raises(ServiceError) as error:
        await handle.send(ModelStreamInput("text", 0, text="too long"))
    assert error.value.failure.code == "model_stream_budget"
    await owner.aclose()
    assert factory.instances[0].closed


@pytest.mark.asyncio
async def test_remote_consent_is_required_and_capacity_reserved_during_wait():
    owner, registry, factory = runtime(remote=True)
    with pytest.raises(ServiceError) as error:
        await owner.acquire_stream("speech", scope=SCOPE)
    assert error.value.failure.code == "model_remote_refused"
    entered = asyncio.Event()
    release = asyncio.Event()

    async def consent():
        entered.set()
        await release.wait()
        return True

    opening = asyncio.create_task(owner.acquire_stream("speech", scope=SCOPE, authorize_remote=consent))
    await entered.wait()
    with pytest.raises(ServiceError) as error:
        await owner.acquire_stream("speech", scope=SCOPE, authorize_remote=consent)
    assert error.value.failure.code == "model_busy"
    registry.unregister_stream_factory(factory.provider_id)
    with pytest.raises(asyncio.CancelledError):
        await opening
    assert not factory.instances
    await owner.aclose()
