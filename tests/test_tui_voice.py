# Copyright (c) Alibaba, Inc. and its affiliates.
"""Explicit composer controls, connection ownership, and real local/RPC sessions."""
import asyncio
from contextlib import AsyncExitStack
from pathlib import Path

import pytest
from prompt_toolkit.document import Document

from leapflow.cli.tui_app.app import LeapApp
from leapflow.cli.tui_app.console import LeapConsole
from leapflow.cli.tui_app.status import StatusBar
from leapflow.cli.tui_app.theme import _LIGHT, resolve_theme
from leapflow.cli.tui_app.voice import VoiceController, audio_selection
from leapflow.domain.media_stream import MediaStreamConfig
from leapflow.engine import StreamEvent


def ui(tmp_path):
    theme = resolve_theme(_LIGHT, terminal_bg="#FFFFFF")
    console = LeapConsole(theme)
    status = StatusBar(theme)
    app = LeapApp(console=console, theme=theme, status=status, history_path=tmp_path / "history")
    return app, console, status


async def wait_for(predicate):
    async with asyncio.timeout(5):
        while not predicate():
            await asyncio.sleep(.01)


class Endpoint:
    def __init__(self):
        self.events = asyncio.Queue()
        self.calls = []
        self.closed = asyncio.Event()
        self.state = {"session_id": "a", "state": "listening", "muted": False,
                      "disposed": False, "hold_verified": True}

    async def realtime_attach(self, **kwargs):
        self.calls.append(("start", kwargs))
        try:
            while True:
                yield await self.events.get()
        finally:
            self.closed.set()

    async def realtime_control(self, sid, workspace, action):
        self.calls.append((action, sid, workspace))
        if action == "close":
            self.state.update(disposed=True, state="disposed", replaceable=self.state.get("replaceable", True))
        elif action in {"mute", "unmute"}:
            self.state["muted"] = action == "mute"
        return {"ok": self.state.get("failure") is None, "realtime": dict(self.state)}


@pytest.mark.parametrize("text", ["", "mic pcm", "mic pcm 0 1", "mic pcm 16000 0", "mic pcm NaN 1", "x " * 5])
def test_explicit_audio_selection_rejects_incomplete_format(text):
    with pytest.raises(ValueError):
        audio_selection(text)


@pytest.mark.parametrize("text", [
    "mic pcm 24000 1;", "mic pcm 24000 1; cam rgb rgb24 0 720",
    "mic pcm 24000 1; cam rgb rgb24 1280 NaN", "mic pcm 24000 1; cam rgb",
    "mic pcm 24000 1; mic pcm rgb24 1280 720",
    "mic pcm 24000 1; cam rgb rgb24 1280 720; cam rgb rgb24 640 480",
])
def test_optional_camera_selection_rejects_incomplete_or_duplicate_sources(text):
    with pytest.raises(ValueError):
        audio_selection(text)


def test_optional_camera_selection_preserves_exact_formats_and_configured_capacity():
    text = "mic pcm 24000 1; global rgb rgb24 1280 720; wrist rgb rgb24 640 480"
    selected = audio_selection(text, max_streams=3)
    assert selected["source"] == "mic" and selected["format"]["sample_rate"] == 24000
    assert [(source["source"], source["format"]["width"]) for source in selected["sources"]] == [
        ("global", 1280), ("wrist", 640)]
    with pytest.raises(ValueError, match="budget"):
        audio_selection(text, max_streams=2)


def test_voice_command_is_registered_client_local_with_declared_actions() -> None:
    from leapflow.cli.commands.registry import (
        command_action_usage,
        completion_entries,
        resolve_command,
        resolve_command_action,
    )
    from leapflow.cli.commands.router import CommandRouter

    command = resolve_command("voice")
    assert command is not None and command.client_local is True
    assert [action.name for action in command.actions] == [
        "start", "stop", "mute", "unmute", "commit", "interrupt", "status"]
    assert command_action_usage(command) == (
        "Usage: /voice [start|stop|mute|unmute|commit|interrupt|status]")
    assert resolve_command_action(command, "").name == "start"
    assert resolve_command_action(command, "enter").name == "start"
    assert resolve_command_action(command, "close").name == "stop"
    assert dict(completion_entries())["voice"] == command.description
    invocation = CommandRouter("daemon").parse("/voice mute")
    assert invocation is not None and invocation.command.name == "voice"
    assert invocation.args == "mute"


def _offered(completer, text):
    return [item.text for item in completer.get_completions(Document(text, len(text)), None)]


def _wire_voice(app, controller, runtime="in_process"):
    from leapflow.cli.commands.router import CommandRouter

    router = CommandRouter(runtime)

    def control(text: str) -> bool:
        invocation = router.parse(text)
        if invocation is None or invocation.command.name != "voice":
            return False
        return controller.dispatch(invocation.args)

    app._on_control = control
    return control


def test_voice_slash_completion_offers_declared_actions_only():
    from leapflow.cli.tui_app.input import SlashCommandCompleter

    completer = SlashCommandCompleter([("voice", "Voice")])
    assert _offered(completer, "/voice ") == [
        "start", "stop", "mute", "unmute", "commit", "interrupt", "status"]
    assert _offered(completer, "/voice m") == ["mute"]
    assert _offered(completer, "/voice start ") == []


@pytest.mark.asyncio
async def test_voice_slash_enters_mode_preserves_draft_and_never_enters_task_queue(tmp_path, monkeypatch):
    app, console, status = ui(tmp_path)
    printed = []
    monkeypatch.setattr(console, "system", printed.append)
    endpoint = Endpoint()
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path),
        apply_metadata=lambda meta: status.update_realtime(meta, session_id="a"))
    _wire_voice(app, controller)
    draft = Document("typed draft 中文\nsecond line", cursor_position=5)
    app._input_area.buffer.document = draft
    app.submit_text("/voice")
    await wait_for(lambda: app._observation_input is not None)
    assert not endpoint.calls and app._pending_input.qsize() == 0
    app.submit_text("/voice mute")
    await wait_for(lambda: "Finish the open prompt" in " ".join(printed))
    assert not endpoint.calls and controller.active is False
    app.submit_text("microphone pcm 24000 1")
    await wait_for(lambda: bool(endpoint.calls))
    assert app._input_area.buffer.document == draft
    assert app._pending_input.qsize() == 0
    assert endpoint.calls[0][1]["format"]["sample_rate"] == 24000
    app.submit_text("/voice mute")
    await wait_for(lambda: endpoint.state["muted"] and not controller._actions)
    assert app._input_area.buffer.document == draft
    assert "Voice muted." in printed
    assert app._placeholder_text().startswith("Voice · /voice stop · /voice unmute")
    await controller.aclose()
    assert endpoint.closed.is_set() and not controller.active


@pytest.mark.asyncio
async def test_voice_slash_explicit_start_controls_and_stop(tmp_path, monkeypatch):
    app, console, status = ui(tmp_path)
    printed = []
    monkeypatch.setattr(console, "system", printed.append)
    endpoint = Endpoint()
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path),
        apply_metadata=lambda meta: status.update_realtime(meta, session_id="a"))
    _wire_voice(app, controller)
    app.submit_text("/voice start microphone pcm 24000 1")
    await wait_for(lambda: bool(endpoint.calls))
    assert app._observation_input is None and app._pending_input.qsize() == 0
    app.submit_text("/voice start microphone pcm 24000 1")
    await wait_for(lambda: "Voice is already active" in " ".join(printed))
    assert len(endpoint.calls) == 1
    app.submit_text("/voice mute")
    await wait_for(lambda: endpoint.state["muted"] and not controller._actions)
    assert app._placeholder_text().endswith("/voice unmute · /voice commit · /voice interrupt")
    app.submit_text("/voice unmute")
    await wait_for(lambda: not endpoint.state["muted"] and not controller._actions)
    assert "Voice unmuted." in printed
    app.submit_text("/voice commit")
    await wait_for(lambda: "Voice commit admitted; bounded input queued for the semantic turn." in printed)
    app.submit_text("/voice interrupt")
    await wait_for(lambda: "Voice interrupted; hold verified." in printed)
    app.submit_text("/voice status")
    await wait_for(lambda: any(line.startswith("Voice status: listening") for line in printed))
    app.submit_text("/voice stop")
    await wait_for(lambda: not controller.active)
    assert endpoint.closed.is_set()
    assert status.realtime_state == "disposed"
    assert not app._placeholder_text().startswith("Voice ·")
    app.submit_text("/voice status")
    await wait_for(lambda: "Voice is not active. Use /voice start to enter voice mode." in printed)
    assert [call[0] for call in endpoint.calls] == [
        "start", "mute", "unmute", "commit", "interrupt", "status", "close"]


@pytest.mark.asyncio
async def test_voice_slash_rejects_invalid_action_or_extra_arguments(tmp_path, monkeypatch):
    app, console, _ = ui(tmp_path)
    warnings = []
    monkeypatch.setattr(console, "warning", warnings.append)
    endpoint = Endpoint()
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path), apply_metadata=lambda _: None)
    _wire_voice(app, controller)
    app.submit_text("/voice deploy")
    app.submit_text("/voice mute extra")
    assert warnings == [
        "Usage: /voice [start|stop|mute|unmute|commit|interrupt|status]",
        "Usage: /voice [start|stop|mute|unmute|commit|interrupt|status]",
    ]
    assert not endpoint.calls and not controller._actions and not controller.active


@pytest.mark.parametrize("role", ["specialist", None])
def test_voice_status_labels_specialist_without_replacing_primary(tmp_path, role):
    _, _, status = ui(tmp_path)
    status.model_name = "primary-model"
    model = {"model": "audio-model", "primary": {"model": "primary-model"}}
    if role:
        model["role"] = role
    assert status.update_realtime({"session_id": "a", "realtime": {
        "session_id": "a", "state": "listening", "semantic_model": model}}, session_id="a")
    assert status.model_name == "primary-model"
    assert status.realtime_model == ("speech:audio-model" if role else "audio-model")
    assert not status.update_realtime({"session_id": "b", "realtime": {
        "session_id": "b", "state": "listening", "semantic_model": {"model": "foreign"}}}, session_id="a")
    assert "foreign" not in status.realtime_model


@pytest.mark.asyncio
@pytest.mark.parametrize("revision_budget", [2, 64])
async def test_revisions_are_in_place_bounded_and_committed_once(tmp_path, monkeypatch, revision_budget):
    app, console, _ = ui(tmp_path)
    endpoint = Endpoint()
    printed = []
    monkeypatch.setattr(console, "system", printed.append)
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path), apply_metadata=lambda _: None,
        config=MediaStreamConfig(max_revision_ids=revision_budget))
    def revision(number, text, committed=False):
        return StreamEvent("status", text, metadata={"utterance_id": "one", "revision": number,
                                                    "committed": committed, "realtime_transcript": True})
    controller._transcript(revision(1, "hello"))
    controller._transcript(revision(2, "hello again"))
    controller._transcript(revision(1, "stale"))
    assert app.spinner_text == "Heard: hello again" and not printed
    controller._transcript(revision(3, "committed", True))
    controller._transcript(revision(4, "duplicate", True))
    assert printed == ["You (voice): committed"]
    app.agent_running = True
    app.spinner_text = "typed tool"
    controller._transcript(StreamEvent("status", "voice", metadata={"utterance_id": "two", "revision": 1}))
    assert app.spinner_text == "typed tool"
    for index in range(100):
        controller._transcript(StreamEvent("status", "", metadata={"utterance_id": str(index), "revision": 1}))
    assert len(controller._revisions) == revision_budget
    assert list(controller._revisions) == [str(index) for index in range(100 - revision_budget, 100)]


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["interrupted", "error"])
async def test_voice_terminal_discards_unfinished_rendering_and_clears_spinner(tmp_path, monkeypatch, terminal):
    from leapflow.cli.tui_app.stream import StreamRenderer

    app, console, _ = ui(tmp_path)
    endpoint = Endpoint()
    notices, errors, rendered, renderers = [], [], [], []
    monkeypatch.setattr(console, "system", notices.append)
    monkeypatch.setattr(console, "error", errors.append)
    original_start = StreamRenderer.start
    original_finish = StreamRenderer.finish

    def start(renderer):
        if renderer not in renderers:
            renderers.append(renderer)
        return original_start(renderer)

    def finish(renderer):
        rendered.append(renderer.text)
        return original_finish(renderer)

    monkeypatch.setattr(StreamRenderer, "start", start)
    monkeypatch.setattr(StreamRenderer, "finish", finish)
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path), apply_metadata=lambda _: None)
    await controller.start(audio_selection("microphone pcm 16000 1"))
    try:
        await wait_for(lambda: bool(renderers))
        await endpoint.events.put(StreamEvent("tool_start", "time_get", metadata={"session_id": "a"}))
        await endpoint.events.put(StreamEvent("chunk", "Unfinished old answer", metadata={"session_id": "a"}))
        await wait_for(lambda: bool(app.spinner_text) and bool(renderers[0].text))
        metadata = {"session_id": "a", "realtime": dict(endpoint.state)}
        if terminal == "interrupted":
            metadata["realtime_turn_terminal"] = "interrupted"
        await endpoint.events.put(StreamEvent("status" if terminal == "interrupted" else "error",
            "The old turn stopped.", metadata=metadata))
        await wait_for(lambda: "The old turn stopped." in notices + errors)
        assert not app.spinner_text and not renderers[0].text and not renderers[0]._active_tools
        assert not rendered, "Interrupted prose must never be rendered as a completed answer"
        await endpoint.events.put(StreamEvent("chunk", "Fresh answer", metadata={"session_id": "a"}))
        await endpoint.events.put(StreamEvent("final", "Fresh answer", metadata={"session_id": "a"}))
        await wait_for(lambda: bool(rendered))
        assert rendered == ["Fresh answer"] and controller.active
    finally:
        await controller.aclose()


@pytest.mark.asyncio
async def test_ignored_voice_input_renders_dim_notice_without_user_transcript(tmp_path, monkeypatch):
    app, console, _ = ui(tmp_path)
    endpoint = Endpoint()
    notices, calls = [], []

    def system(message, **kwargs):
        calls.append((message, kwargs))
        notices.append(message)

    monkeypatch.setattr(console, "system", system)
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path), apply_metadata=lambda _: None)
    await controller.start(audio_selection("microphone pcm 16000 1"))
    try:
        await wait_for(lambda: bool(endpoint.calls))
        app.spinner_text = "Heard: A cough."
        await endpoint.events.put(StreamEvent("status",
            "Voice input ignored (non-speech vocal sound); no turn started.", metadata={
                "session_id": "a", "realtime_input_ignored": True,
                "ignore_reason": "non_speech_vocal", "utterance_id": "u1", "revision": 1,
                "utterance_kind": "non_speech_vocal", "speech_present": False,
                "addressed_to_assistant": False, "confidence": 0.99}))
        await wait_for(lambda: bool(notices))
        assert notices == ["Voice input ignored (non-speech vocal sound); no turn started."]
        assert calls == [(notices[0], {})], "Ignored input must use the default dim system style"
        assert not app.spinner_text
        assert not any(line.startswith("You (voice):") for line in notices)
        await endpoint.events.put(StreamEvent("status", "Hello.", metadata={
            "session_id": "a", "realtime_transcript": True, "utterance_id": "u2",
            "revision": 1, "committed": True}))
        await wait_for(lambda: any(line.startswith("You (voice): Hello.") for line in notices))
    finally:
        await controller.aclose()


@pytest.mark.asyncio
async def test_foreign_metadata_and_lost_receipts_never_reattach(tmp_path, monkeypatch):
    app, console, _ = ui(tmp_path)
    monkeypatch.setattr(console, "error", lambda _: None)
    endpoint = Endpoint()
    applied = []
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path), apply_metadata=applied.append)
    await controller.start(audio_selection("microphone pcm 24000 1"))
    await endpoint.events.put(StreamEvent("status", "foreign", metadata={"session_id": "b"}))
    await wait_for(lambda: controller._task.done())
    assert not applied and controller.active and len(endpoint.calls) == 1
    with pytest.raises(ValueError, match="still owns"):
        await controller.start(audio_selection("microphone pcm 24000 1"))
    endpoint.state["session_id"] = "b"
    with pytest.raises(ValueError, match="Foreign"):
        await controller.control("mute")
    assert not applied
    endpoint.state["session_id"] = "a"
    endpoint.state["hold_verified"] = False
    with pytest.raises(ValueError, match="unverified"):
        await controller.aclose()
    assert controller.active
    endpoint.state["hold_verified"] = True
    await controller.aclose()
    assert not controller.active


@pytest.mark.asyncio
async def test_degraded_attachment_with_clean_disposal_still_stops_and_releases_owner(tmp_path, monkeypatch):
    app, console, _ = ui(tmp_path)
    printed = []
    monkeypatch.setattr(console, "system", printed.append)
    monkeypatch.setattr(console, "error", lambda _: None)
    endpoint = Endpoint()
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path), apply_metadata=lambda _: None)
    await controller.start(audio_selection("microphone pcm 24000 1"))
    await wait_for(lambda: bool(endpoint.calls))
    endpoint.state.update(state="degraded",
                          failure={"code": "realtime_turn_failed", "side_effect_state": "none"})
    await controller.handle("stop")
    assert not controller.active
    assert endpoint.calls[-1][0] == "close"
    assert any(line.startswith("Voice stopped;") for line in printed)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["cleanup_failed", "replaceable", "unknown_effect"])
async def test_disposed_receipt_does_not_release_unreplaceable_voice_owner(tmp_path, failure, monkeypatch):
    app, console, _ = ui(tmp_path)
    monkeypatch.setattr(console, "error", lambda _: None)
    endpoint = Endpoint()
    draft = Document("preserved draft 中文\nsecond line", cursor_position=8)
    app._input_area.buffer.document = draft
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path), apply_metadata=lambda _: None)
    selection = audio_selection("microphone pcm 24000 1")
    await controller.start(selection)
    await wait_for(lambda: bool(endpoint.calls))
    if failure == "cleanup_failed":
        endpoint.state["cleanup_failed"] = True
    elif failure == "replaceable":
        endpoint.state["replaceable"] = False
    else:
        endpoint.state.update(replaceable=False, failure={"side_effect_state": "unknown"})
    try:
        with pytest.raises(ValueError, match="unverified"):
            await controller.aclose()
        assert controller.active and endpoint.closed.is_set()
        assert app._input_area.buffer.document == draft and app._pending_input.qsize() == 0
        with pytest.raises(ValueError, match="still owns"):
            await controller.start(selection)
    finally:
        endpoint.state.update(cleanup_failed=False, replaceable=True)
        await controller.aclose()
    assert not controller.active


@pytest.mark.asyncio
async def test_explicit_voice_restart_after_loss_keeps_draft_and_does_not_replay(tmp_path, monkeypatch):
    app, console, _ = ui(tmp_path)
    monkeypatch.setattr(console, "error", lambda _: None)
    endpoints = [Endpoint(), Endpoint()]
    current = [endpoints[0]]
    draft = Document("typed work 中文\nnew line", cursor_position=3)
    app._input_area.buffer.document = draft
    controller = VoiceController(lambda: current[0], app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path), apply_metadata=lambda _: None)
    selection = audio_selection("microphone pcm 24000 1")
    await controller.start(selection)
    await endpoints[0].events.put(StreamEvent("status", "foreign", metadata={"session_id": "b"}))
    await wait_for(lambda: controller._task.done())
    assert controller.active and len(endpoints[0].calls) == 1
    await controller.aclose()
    current[0] = endpoints[1]
    await controller.start(selection)
    await wait_for(lambda: bool(endpoints[1].calls))
    try:
        assert endpoints[1].calls == [("start", {"session_id": "a", "workspace_root": str(tmp_path), **selection})]
        assert app._input_area.buffer.document == draft and app._pending_input.qsize() == 0
    finally:
        await controller.aclose()


async def _blocking_voice_surface(tmp_path, monkeypatch):
    from test_daemon_realtime import Provider as MicrophoneProvider, service_fixture
    from test_session_factory import _EchoLLM
    from leapflow.daemon.service import RuntimeLeapService
    from leapflow.hardware.context import Channel, HardwareContext, TransportRef
    import leapflow.daemon.realtime as realtime

    class Devices(MicrophoneProvider):
        def discover(self):
            return (*super().discover(), *(HardwareContext(name, transport=TransportRef("mock"), channels=(
                Channel("rgb", "read", representation="frame", privacy="environment"),))
                for name in ("global", "wrist")))
    service, owner, _, _, memory = await service_fixture(tmp_path, monkeypatch, hardware_provider=Devices())
    entered = {text: asyncio.Event() for text in ("alpha", "bravo")}
    release = asyncio.Event()

    class BlockingPrimary(_EchoLLM):
        async def achat(self, messages, **kwargs):
            for message in reversed(messages):
                if message.get("role") == "user" and message.get("content") in entered:
                    entered[message["content"]].set()
                    await release.wait()
                    break
            return await super().achat(messages, **kwargs)

    service.context.engine._llm = BlockingPrimary()
    # The production service borrows, rather than initializes a second Context.
    service = RuntimeLeapService(service.context.settings, context=service.context, auto_start_deferred=False)
    sources = []
    class Source:
        def __init__(self):
            self.closed = False
        async def read(self):
            await asyncio.Event().wait()
        async def aclose(self):
            self.closed = True
    async def acquire(*args):
        source = Source()
        sources.append(source)
        return source
    monkeypatch.setattr(realtime, "_acquire_context_source", acquire)  # Device I/O boundary only.
    return service, owner, memory, sources, entered, release


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["local", "rpc"])
@pytest.mark.parametrize("interrupt", ["user", "media_gap"])
async def test_two_voice_controllers_use_real_named_sessions_and_cleanup(tmp_path, monkeypatch, mode, interrupt):
    from dataclasses import replace
    from test_daemon_rpc import _short_tempdir, _start_server
    from test_realtime_session import transcript
    from leapflow.daemon.client import DaemonClient
    from leapflow.daemon._transport import get_transport
    import tempfile

    service, owner, memory, sources, entered, release = await _blocking_voice_surface(tmp_path, monkeypatch)
    controllers = []
    try:
        async with AsyncExitStack() as stack:
            if mode == "rpc":
                root = stack.enter_context(tempfile.TemporaryDirectory(prefix="lfd-", dir=_short_tempdir()))
                server, task, runtime_dir = await _start_server(Path(root), service, stream_heartbeat_s=.02)
                async def stop():
                    await server.stop()
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                stack.push_async_callback(stop)
                endpoints = [DaemonClient(get_transport().readiness_path(runtime_dir)) for _ in range(2)]
            else:
                endpoints = [service, service]
            statuses, notices, answers = [], {}, {}
            for sid, endpoint in zip(("a", "b"), endpoints):
                app, console, status = ui(tmp_path / sid)
                statuses.append(status)
                notices[sid], answers[sid] = [], []
                monkeypatch.setattr(console, "system", notices[sid].append)
                monkeypatch.setattr(console, "markdown", lambda text, sid=sid, **kwargs: answers[sid].append(text))
                controller = VoiceController(lambda endpoint=endpoint: endpoint, app=app, console=console,
                    session_id=lambda sid=sid: sid, workspace_root=str(tmp_path / sid),
                    apply_metadata=lambda meta, status=status, sid=sid: status.update_realtime(meta, session_id=sid))
                controllers.append(controller)
                stack.push_async_callback(controller.aclose)
                before_inventory = len(sources)
                await controller._show_sources()
                assert len(sources) == before_inventory and not controller.active
                await controller.start(audio_selection(
                    "microphone pcm 16000 1; global rgb rgb24 1280 720; wrist rgb rgb24 640 480"))
                await wait_for(lambda: status.realtime_state == "listening")
            await wait_for(lambda: all(status.realtime_state == "listening" for status in statuses))
            assert len(sources) == 6
            a, b = [service._session_registry.get(sid).realtime for sid in ("a", "b")]
            await a.accept_transcript(transcript("a-one", "alpha"))
            await b.accept_transcript(transcript("b-one", "bravo"))
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered.values())), 5)
            if interrupt == "user":
                await controllers[0].control("interrupt")
            else:
                a.store.discontinue(a.audio.stream_id, "audio_overflow")
            await wait_for(lambda: any("Voice turn interrupted" in text for text in notices["a"]))
            assert a.action_epoch == 1 and b.action_epoch == 0
            assert not any("Voice turn interrupted" in text for text in notices["b"])
            assert b.status()["state"] == "processing" and not answers["a"]
            release.set()
            await wait_for(lambda: bool(answers["b"]))
            assert answers["b"] == ["bravo"]
            await wait_for(lambda: b.status()["state"] == "listening")
            await controllers[1].control("status")
            await a.accept_transcript(replace(transcript("a-two", "fresh alpha"), epoch=1))
            await wait_for(lambda: bool(answers["a"]))
            assert answers["a"] == ["fresh alpha"]
            await controllers[0].control("mute")
            await controllers[0].aclose()
            assert statuses[0].realtime_state == "disposed"
            assert statuses[1].realtime_state == "listening" and not b.status()["closed"]
            assert controllers[1].request_task_stop()
            cleanup = controllers[1]._cleanup
            assert controllers[1].request_task_stop() and controllers[1]._cleanup is cleanup
            await wait_for(lambda: not controllers[1].active)
            assert b.status()["disposed"] and b.status()["hold_verified"]
        assert all(source.closed for source in sources)
        assert not controllers[0].active and not controllers[1].active
    finally:
        release.set()
        if service._session_registry is not None:
            await service._session_registry.drain_background()
        await owner.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["normal", "setup", "body", "cleanup", "cancelled"])
async def test_borrowed_session_surface_restores_real_context_on_every_exit(tmp_path, outcome):
    from conftest import make_settings
    from test_session_factory import _build_base_engine, _EchoLLM
    from leapflow.cli.context import Context
    from leapflow.cli.commands.interactive import _interactive_session_surface
    from leapflow.daemon.service import RuntimeLeapService

    ctx = Context(make_settings(str(tmp_path)), mock_host=True)
    base, memory = _build_base_engine(str(tmp_path), _EchoLLM())
    ctx.engine = base
    app, _, _ = ui(tmp_path)
    previous, _, _ = ui(tmp_path / "previous")
    ctx.set_approval_handler(previous.request_approval)
    runtime = RuntimeLeapService(ctx.settings, context=ctx, auto_start_deferred=False)
    session = await runtime._ensure_session_registry(base).acquire("a", tmp_path)
    session.engine.set_user_outcome_observer(previous)
    try:
        try:
            with _interactive_session_surface(ctx, session.engine, app):
                assert ctx.engine is session.engine and ctx.engine is not base
                assert ctx._tui_approval._handler == app.request_approval
                assert session.engine._user_outcome_observer is app
                if outcome == "setup":
                    raise RuntimeError("setup failed")
                try:
                    if outcome == "body":
                        raise RuntimeError("body failed")
                    if outcome == "cancelled":
                        raise asyncio.CancelledError
                finally:
                    if outcome == "cleanup":
                        raise RuntimeError("cleanup failed")
        except (RuntimeError, asyncio.CancelledError):
            assert outcome != "normal"
        assert ctx.engine is base
        assert ctx._tui_approval._handler == previous.request_approval
        assert session.engine._user_outcome_observer is previous
        assert runtime._session_registry.get("a") is session
    finally:
        await runtime._session_registry.drain_background()
        await ctx.model_services.aclose()
        memory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("foreign", ["status", "resume", "none"])
async def test_typed_reconnect_keeps_voice_owner_and_refuses_foreign_identity(tmp_path, foreign, monkeypatch):
    from leapflow.cli.commands.interactive import _DaemonRuntimeBridge

    app, console, _ = ui(tmp_path)
    monkeypatch.setattr(console, "system", lambda _: None)
    monkeypatch.setattr(console, "warning", lambda _: None)
    monkeypatch.setattr(console, "success", lambda _: None)
    endpoint = Endpoint()
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path), apply_metadata=lambda _: None)
    metadata, identities = [], []
    class Recovered:
        async def status(self, sid):
            return {"session_id": "foreign" if foreign == "status" else sid}
        async def session_resume(self, sid):
            return {"found": True, "session_id": "foreign" if foreign == "resume" else sid}
    recovered = Recovered()
    async def factory(*args, **kwargs):
        return recovered
    bridge = _DaemonRuntimeBridge(endpoint, object(), console, session_id_getter=lambda: "a",
        session_id_setter=identities.append, metadata_applier=metadata.append, client_factory=factory)
    await controller.start(audio_selection("microphone pcm 24000 1"))
    await wait_for(lambda: bool(endpoint.calls))
    try:
        if foreign == "none":
            await bridge.recover("typed connection lost")
            assert identities == ["a"]
        else:
            with pytest.raises(ValueError, match="Foreign session"):
                await bridge.recover("typed connection lost")
            assert not identities
        assert metadata == ([] if foreign == "status" else [{"session_id": "a"}])
        assert controller.active and controller._owner[0] is endpoint
        assert len(endpoint.calls) == 1 and endpoint.calls[0][0] == "start"
    finally:
        await controller.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "disabled", "malformed"])
async def test_source_discovery_failure_never_acquires_and_keeps_draft(tmp_path, failure, monkeypatch):
    app, console, _ = ui(tmp_path)
    messages = []
    monkeypatch.setattr(console, "system", messages.append)
    class Inventory(Endpoint):
        async def hardware_inventory(self):
            if failure == "timeout":
                await asyncio.Event().wait()
            return {"ok": failure != "disabled", "devices": None if failure == "malformed" else []}
        async def hardware_device(self, device=""):
            raise AssertionError("No device to describe")
    endpoint = Inventory()
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path), apply_metadata=lambda _: None,
        config=MediaStreamConfig(operation_timeout_s=.01))
    draft = Document("draft 中文", cursor_position=3)
    app._input_area.buffer.document = draft
    await controller._show_sources()
    assert not endpoint.calls and not controller.active
    assert app._input_area.buffer.document == draft and app._pending_input.qsize() == 0
    assert any("unavailable" in message for message in messages)


@pytest.mark.asyncio
async def test_voice_start_auto_selects_unique_local_microphone_with_configured_format(tmp_path, monkeypatch):
    app, console, status = ui(tmp_path)
    printed = []
    monkeypatch.setattr(console, "system", printed.append)
    class Inventory(Endpoint):
        def __init__(self):
            super().__init__()
            self.described = []
        async def hardware_inventory(self):
            return {"ok": True, "devices": [
                {"device_id": "microphone_0_macbook_pro", "device_class": "microphone", "transport_kind": "media"},
                {"device_id": "node_mic", "device_class": "microphone", "transport_kind": "lhp"},
                {"device_id": "camera_0_macbook_pro", "device_class": "camera", "transport_kind": "media"},
            ]}
        async def hardware_device(self, device=""):
            self.described.append(device)
            return {"ok": True, "channels": [{"channel_id": "level.dbfs", "direction": "read"}]}
    endpoint = Inventory()
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path),
        apply_metadata=lambda meta: status.update_realtime(meta, session_id="a"),
        config=MediaStreamConfig(audio_sample_rate=16000, audio_channels=1))
    _wire_voice(app, controller)
    draft = Document("typed draft 中文\nsecond line", cursor_position=5)
    app._input_area.buffer.document = draft
    app.submit_text("/voice start")
    await wait_for(lambda: bool(endpoint.calls))
    assert app._observation_input is None and app._pending_input.qsize() == 0
    assert app._input_area.buffer.document == draft
    assert endpoint.described == ["microphone_0_macbook_pro"]
    assert endpoint.calls[0] == ("start", {
        "session_id": "a", "workspace_root": str(tmp_path),
        "source": "microphone_0_macbook_pro", "channel": "level.dbfs",
        "format": {"modality": "audio", "codec": "pcm_s16le", "width": 0, "height": 0,
                   "sample_rate": 16000, "channels": 1}})
    assert any("Voice starting microphone_0_macbook_pro.level.dbfs (16000 Hz, 1 ch)" in line
               for line in printed)
    realtime = {"session_id": "a", "state": "listening", "muted": False}
    await endpoint.events.put(StreamEvent("status", "Realtime attachment active",
        metadata={"session_id": "a", "realtime": realtime}))
    await wait_for(lambda: any("Voice listening — speak naturally" in line for line in printed))
    await endpoint.events.put(StreamEvent("status", "", metadata={"session_id": "a", "realtime": dict(realtime)}))
    await asyncio.sleep(.05)
    assert sum("Voice listening" in line for line in printed) == 1
    await controller.aclose()


@pytest.mark.asyncio
async def test_voice_start_reports_no_local_microphone_without_prompting(tmp_path, monkeypatch):
    app, console, _ = ui(tmp_path)
    printed = []
    monkeypatch.setattr(console, "system", printed.append)
    class Inventory(Endpoint):
        def __init__(self):
            super().__init__()
            self.described = []
        async def hardware_inventory(self):
            return {"ok": True, "devices": [
                {"device_id": "microphone_0_macbook_pro", "device_class": "microphone", "transport_kind": "lhp"},
                {"device_id": "microphone_write", "device_class": "microphone", "transport_kind": "media"},
                {"device_id": "camera_0_macbook_pro", "device_class": "camera", "transport_kind": "media"},
            ]}
        async def hardware_device(self, device=""):
            self.described.append(device)
            return {"ok": True, "channels": [{"channel_id": "level.dbfs", "direction": "write"}]}
    endpoint = Inventory()
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path), apply_metadata=lambda _: None)
    _wire_voice(app, controller)
    app.submit_text("/voice start")
    await wait_for(lambda: any("No declared local microphone is available" in line for line in printed))
    assert app._observation_input is None and not endpoint.calls and not controller.active
    assert endpoint.described == ["microphone_write"]


@pytest.mark.asyncio
async def test_voice_start_with_multiple_local_microphones_prompts_for_explicit_choice(tmp_path, monkeypatch):
    app, console, _ = ui(tmp_path)
    printed = []
    monkeypatch.setattr(console, "system", printed.append)
    class Inventory(Endpoint):
        async def hardware_inventory(self):
            return {"ok": True, "devices": [
                {"device_id": "mic_a", "device_class": "microphone", "transport_kind": "media"},
                {"device_id": "mic_b", "device_class": "microphone", "transport_kind": "media"},
            ]}
        async def hardware_device(self, device=""):
            assert device in {"mic_a", "mic_b"}
            return {"ok": True, "channels": [{"channel_id": "level.dbfs", "direction": "read"}]}
    endpoint = Inventory()
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path), apply_metadata=lambda _: None)
    _wire_voice(app, controller)
    draft = Document("draft 中文", cursor_position=4)
    app._input_area.buffer.document = draft
    app.submit_text("/voice start")
    await wait_for(lambda: app._observation_input is not None)
    assert not endpoint.calls and not controller.active
    assert any("Multiple local microphones" in line for line in printed)
    assert any("Declared source mic_a (local): level.dbfs" in line for line in printed)
    assert app._pending_input.qsize() == 0
    app.submit_text("mic_b level.dbfs 16000 1")
    await wait_for(lambda: bool(endpoint.calls))
    assert app._input_area.buffer.document == draft
    assert endpoint.calls[0][1]["source"] == "mic_b" and endpoint.calls[0][1]["format"]["sample_rate"] == 16000
    await controller.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["inventory", "device"])
async def test_voice_start_inventory_failure_falls_back_to_explicit_prompt_without_capture(
        tmp_path, monkeypatch, failure):
    app, console, _ = ui(tmp_path)
    printed = []
    monkeypatch.setattr(console, "system", printed.append)
    class Inventory(Endpoint):
        async def hardware_inventory(self):
            if failure == "inventory":
                return {"ok": False, "code": "hardware_disabled"}
            return {"ok": True, "devices": [
                {"device_id": "mic_a", "device_class": "microphone", "transport_kind": "media"}]}
        async def hardware_device(self, device=""):
            return {"ok": False, "code": "unknown_device"}
    endpoint = Inventory()
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path), apply_metadata=lambda _: None)
    _wire_voice(app, controller)
    app.submit_text("/voice start")
    await wait_for(lambda: app._observation_input is not None)
    assert not endpoint.calls and not controller.active
    expected = "unavailable" if failure == "inventory" else "inspect declaration"
    assert any(expected in line for line in printed)
    app.submit_text("mic_a level.dbfs 24000 1")
    await wait_for(lambda: bool(endpoint.calls))
    assert endpoint.calls[0][1]["source"] == "mic_a"
    await controller.aclose()


@pytest.mark.asyncio
async def test_inventory_lists_readwrite_channels_without_acquisition(tmp_path, monkeypatch):
    app, console, _ = ui(tmp_path)
    messages = []
    monkeypatch.setattr(console, "system", messages.append)
    class Inventory(Endpoint):
        async def hardware_inventory(self):
            return {"ok": True, "devices": [{"device_id": "camera", "transport_kind": "mock"}]}
        async def hardware_device(self, device=""):
            assert device == "camera"
            return {"ok": True, "channels": [
                {"channel_id": "rgb", "direction": "readwrite"},
                {"channel_id": "gain", "direction": "write"}]}
    endpoint = Inventory()
    controller = VoiceController(lambda: endpoint, app=app, console=console,
        session_id=lambda: "a", workspace_root=str(tmp_path), apply_metadata=lambda _: None)
    await controller._show_sources()
    assert any("camera (local): rgb" in message for message in messages)
    assert not any("gain" in message for message in messages)
    assert not endpoint.calls and not controller.active


def _escape(app):
    from types import SimpleNamespace
    from prompt_toolkit.keys import Keys

    event = SimpleNamespace(current_buffer=app._input_area.buffer)
    app._app.key_bindings.get_bindings_for_keys((Keys.Escape,))[-1].handler(event)


def _speaking(app, status, *, barge_in=False):
    status.update_realtime({"session_id": "a", "realtime": {
        "session_id": "a", "state": "speaking", "muted": False,
        "automatic_barge_in": barge_in}}, session_id="a")


def test_escape_while_voice_speaking_interrupts_only_empty_draft(tmp_path):
    app, _, status = ui(tmp_path)
    controls = []
    app._on_control = lambda text: controls.append(text) or True
    _speaking(app, status)
    assert "Esc to interrupt" in app._placeholder_text()
    assert "speak or Esc" not in app._placeholder_text()
    _speaking(app, status, barge_in=True)
    assert "speak or Esc to interrupt" in app._placeholder_text()
    _escape(app)
    assert controls == ["/voice interrupt"] and app._input_area.buffer.text == ""
    app._input_area.buffer.document = Document("typed draft")
    _escape(app)
    assert controls == ["/voice interrupt"]
    assert app._input_area.buffer.text == ""


def test_escape_falls_through_when_voice_interrupt_is_not_handled(tmp_path):
    app, _, status = ui(tmp_path)
    controls = []
    app._on_control = lambda text: controls.append(text) or False
    _speaking(app, status)
    _escape(app)
    assert controls == ["/voice interrupt"] and app._input_area.buffer.text == ""
    status.update_realtime({"session_id": "a", "realtime": {
        "session_id": "a", "state": "listening", "muted": False}}, session_id="a")
    assert "Esc" not in app._placeholder_text()
    _escape(app)
    assert controls == ["/voice interrupt"]


def test_escape_keeps_completion_and_approval_precedence_over_voice_interrupt(tmp_path):
    from types import SimpleNamespace
    from prompt_toolkit.keys import Keys

    app, _, status = ui(tmp_path)
    controls = []
    app._on_control = lambda text: controls.append(text) or True
    _speaking(app, status)
    cancelled = []
    fake_buffer = SimpleNamespace(text="", complete_state=object(), cancel_completion=lambda: cancelled.append(True))
    handler = app._app.key_bindings.get_bindings_for_keys((Keys.Escape,))[-1].handler
    handler(SimpleNamespace(current_buffer=fake_buffer))
    assert cancelled == [True] and controls == []
    denied = []
    app._approval_modal = SimpleNamespace(deny=lambda: denied.append(True))
    _escape(app)
    assert denied == [True] and controls == []
