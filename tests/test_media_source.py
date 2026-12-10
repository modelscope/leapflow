# Copyright (c) Alibaba, Inc. and its affiliates.
"""Finite acquisition contracts; external transport and human surfaces only."""
from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import contextmanager
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from leapflow.domain.events import RecordScope
from leapflow.layout import workspace_id_for_path
from leapflow.learning.media_source import (
    HttpMediaResolver, LocalMediaResolver, MediaImportLimits, MediaResolverRegistry, MediaSource,
    MediaSourceError, MediaSourceResolver, redacted_locator,
)
from leapflow.security.approval import ApprovalDecision
from leapflow.security.orchestrator import ApprovalOrchestrator
from leapflow.tools.execution_context import ToolExecutionContext, reset_tool_context, set_tool_context
from leapflow.tools.web_fetch import FetchOutcome, TransportFailure


class Human:
    def __init__(self, decision=ApprovalDecision.DENY, delay=0):
        self.decision = decision
        self.delay = delay
        self.requests = []

    async def request_approval(self, request):
        self.requests.append(request)
        await asyncio.sleep(self.delay)
        return self.decision


@contextmanager
def caller(path, *, session="session-a", human=None):
    context = ToolExecutionContext.from_strings(workspace_root=str(path), session_id=session,
                                               task_id="task-a", orchestrator=ApprovalOrchestrator(human) if human else None)
    token = set_tool_context(context)
    try:
        yield RecordScope("default", workspace_id_for_path(path), session)
    finally:
        reset_tool_context(token)


class Transport:
    name = "boundary"

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def available(self):
        return True

    async def fetch(self, request):
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return replace(response, final_url=request.url)


def response(body=b"private-video", mime="video/mp4", status=200, location="", truncated=False):
    return FetchOutcome(status, "", mime, body, truncated, "boundary", 1, location)


def resolver(transport, **settings):
    return HttpMediaResolver(SimpleNamespace(web_transport="httpx", web_max_redirects=3,
                                            web_user_agent="", web_private_targets=settings.get("private", "approval")),
                             transport=transport)


def test_adapter_registration_validates_conflicts_and_idempotent_withdrawal():
    adapters = MediaResolverRegistry()
    default = LocalMediaResolver()
    assert adapters.snapshot({"local": default}) == {"local": default}
    undo = adapters.register("local", default)
    pinned = adapters.snapshot({"local": default})["local"]
    assert isinstance(pinned, MediaSourceResolver) and pinned is not default
    with pytest.raises(ValueError, match="already registered"):
        adapters.register("local", default)
    with pytest.raises(ValueError):
        adapters.register("retained", default)
    with pytest.raises(TypeError):
        adapters.register("http", object())
    undo()
    replacement = adapters.register("local", default)
    undo()  # An old undo cannot withdraw a replacement registration.
    assert adapters.snapshot({"local": default})["local"] is not pinned
    replacement()
    replacement()
    assert adapters.snapshot({"local": default}) == {"local": default}


@pytest.mark.asyncio
async def test_withdrawn_adapter_refuses_late_acquisition_without_fallback(tmp_path):
    entered, release = asyncio.Event(), asyncio.Event()
    transport = Transport(response())
    underlying = resolver(transport)

    class Delayed:
        async def resolve(self, *args, **kwargs):
            result = await underlying.resolve(*args, **kwargs)
            entered.set()
            await release.wait()
            return result

    adapters = MediaResolverRegistry()
    undo = adapters.register("http", Delayed())
    pinned = adapters.snapshot({"http": underlying})["http"]
    with caller(tmp_path) as scope:
        running = asyncio.create_task(pinned.resolve(MediaSource.parse("https://93.184.216.34/demo"),
            scope=scope, limits=MediaImportLimits()))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            undo()
            adapters.register("http", underlying)
            release.set()
            with pytest.raises(MediaSourceError) as error:
                await running
            assert error.value.failure.failure_code == "source_adapter_unavailable"
            with pytest.raises(MediaSourceError):
                await pinned.resolve(MediaSource.parse("https://93.184.216.34/demo"), scope=scope, limits=MediaImportLimits())
            assert len(transport.requests) == 1
        finally:
            release.set()
            await asyncio.gather(running, return_exceptions=True)


@pytest.mark.asyncio
async def test_registered_adapter_obeys_human_wait_and_terminal_target_refusal(tmp_path):
    adapters = MediaResolverRegistry()
    transport = Transport(response())
    undo = adapters.register("http", resolver(transport))
    pinned = adapters.snapshot({})["http"]
    human = Human(ApprovalDecision.ALLOW_ONCE, delay=0.02)
    with caller(tmp_path, human=human) as scope:
        result = await pinned.resolve(MediaSource.parse("http://127.0.0.1/demo"), scope=scope,
            limits=MediaImportLimits(acquisition_timeout_s=0.01))
        assert result.content and len(human.requests) == 1
    undo()
    transport = Transport(response(status=302, location="http://127.0.0.1/derived"), response())
    adapters.register("http", resolver(transport))
    denied = Human()
    with caller(tmp_path, human=denied) as scope:
        with pytest.raises(MediaSourceError) as error:
            await adapters.snapshot({})["http"].resolve(MediaSource.parse("https://93.184.216.34/demo"),
                scope=scope, limits=MediaImportLimits())
        assert "Do not" in str(error.value)
    assert len(transport.requests) == len(denied.requests) == 1


@pytest.mark.parametrize("value", ["", "data:video/mp4;xx", "file:///tmp/x", "ftp://x/a", {"locator": "x", "oops": True},
                                    {"locator": "x", "start_s": 0}, {"locator": "x", "start_s": True, "end_s": 1},
                                    {"locator": "x", "start_s": 2, "end_s": 1}, {"locator": "x", "video_index": -1}])
def test_invalid_source_contract(value):
    with pytest.raises(MediaSourceError):
        MediaSource.parse(value)


def test_exact_interval_and_secret_redaction():
    source = MediaSource.parse({"locator": "https://user:password@93.184.216.34/video?signature=secret#x", "start_s": 2, "end_s": 3})
    assert source.interval.start_s == 2
    assert "secret" not in repr(source)
    assert redacted_locator(source.locator) == "https://93.184.216.34/video"
    assert redacted_locator("http://[::1]:8080/a?token=x") == "http://[::1]:8080/a"


@pytest.mark.asyncio
@pytest.mark.parametrize("daemon_mode", [False, True])
async def test_source_adapter_owner_is_bound_in_both_context_modes(tmp_path, monkeypatch, daemon_mode):
    import leapflow.plugins as plugins
    from leapflow.cli.context import Context
    from leapflow.config import load_config

    monkeypatch.setattr(plugins, "_registry", None)
    monkeypatch.setattr(plugins, "_scoped_registry", None)
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LEAPFLOW_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("LEAPFLOW_HARDWARE_ENABLED", "false")
    context = Context(load_config(), mock_host=True)
    try:
        adapters = context.media_source_resolvers
        assert isinstance(adapters, MediaResolverRegistry)
        registry = plugins.get_registry()
        assert registry.last_bound_deps["media_source_resolvers"] is adapters
        await context.initialize_critical(daemon_mode=daemon_mode)
        plugin = registry.get_plugin("media_learning")
        assert plugin._behavior.dependencies["media_source_resolvers"] is adapters
        context._bind_model_services()
        assert registry.last_bound_deps["media_source_resolvers"] is adapters
    finally:
        await context.cleanup()


@pytest.mark.asyncio
async def test_local_owned_input_is_bounded_and_does_not_create_workspace_state(tmp_path):
    target = tmp_path / "demonstration with spaces.mp4"
    target.write_bytes(b"same-content")
    with caller(tmp_path) as scope:
        local = LocalMediaResolver()
        assert isinstance(local, MediaSourceResolver)
        result = await local.resolve(MediaSource.parse(target.name), scope=scope, limits=MediaImportLimits())
        assert result.scope == scope
        assert result.content_digest == hashlib.sha256(b"same-content").hexdigest()
        assert "same-content" not in repr(result)
        assert list(tmp_path.iterdir()) == [target]
        with pytest.raises(MediaSourceError) as error:
            await local.resolve(MediaSource.parse(target.name), scope=scope, limits=MediaImportLimits(max_bytes=2))
        assert error.value.failure.failure_code == "invalid_media"
        with pytest.raises(MediaSourceError):
            await local.resolve(MediaSource.parse(target.name), scope=replace(scope, session_id="foreign"), limits=MediaImportLimits())
    with pytest.raises(MediaSourceError):
        await local.resolve(MediaSource.parse(str(target)), scope=scope, limits=MediaImportLimits())


@pytest.mark.asyncio
async def test_local_external_path_obeys_real_approval_and_denial(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = tmp_path / "demo.mp4"
    target.write_bytes(b"content")
    deny = Human()
    with caller(workspace, human=deny) as scope:
        with pytest.raises(MediaSourceError) as error:
            await LocalMediaResolver().resolve(MediaSource.parse(str(target)), scope=scope, limits=MediaImportLimits())
        assert error.value.failure.source.value == "security"
        assert "Do not" in str(error.value)
        assert len(deny.requests) == 1
    allow = Human(ApprovalDecision.ALLOW_ONCE)
    with caller(workspace, human=allow) as scope:
        result = await LocalMediaResolver().resolve(MediaSource.parse(str(target)), scope=scope, limits=MediaImportLimits())
        assert result.content == b"content"
        assert len(allow.requests) == 1


@pytest.mark.asyncio
async def test_url_page_alternatives_preserve_exact_source_and_redacted_chain(tmp_path):
    page = b'<video><source src="bad.m3u8" type="application/vnd.apple.mpegurl"><source src="../clip?token=private" type="video/mp4"></video>'
    transport = Transport(response(page, "text/html"), response())
    with caller(tmp_path) as scope:
        result = await resolver(transport).resolve(MediaSource.parse("https://93.184.216.34/page/demo?key=secret"), scope=scope, limits=MediaImportLimits())
    assert len(transport.requests) == 2
    assert transport.requests[1].url == "https://93.184.216.34/clip?token=private"
    assert all(request.require_identity for request in transport.requests)
    assert result.content == b"private-video"
    assert [fact.locator for fact in result.acquisition] == ["https://93.184.216.34/page/demo", "https://93.184.216.34/clip"]
    assert "private" not in str(asdict(result.acquisition[1]))


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect", [False, True])
async def test_http_byte_budget_includes_page_and_redirect_bodies(tmp_path, redirect):
    page = b'<video src="clip.mp4"></video>'
    redirect_body = b"redirect-body" if redirect else b""
    media = b"private-video"
    outcomes = ([response(redirect_body, status=302, location="/page")] if redirect else [])
    transport = Transport(*outcomes, response(page, "text/html"), response(media))
    maximum = len(redirect_body) + len(page) + len(media)
    with caller(tmp_path) as scope:
        result = await resolver(transport).resolve(MediaSource.parse("https://93.184.216.34/start"),
            scope=scope, limits=MediaImportLimits(max_bytes=maximum))
    assert result.content == media
    assert result.acquisition_bytes == maximum
    assert [request.max_bytes for request in transport.requests] == (
        [maximum, maximum - len(redirect_body), len(media)] if redirect else [maximum, len(media)])

    transport = Transport(*outcomes, response(page, "text/html"), response(media))
    with caller(tmp_path) as scope:
        with pytest.raises(MediaSourceError) as error:
            await resolver(transport).resolve(MediaSource.parse("https://93.184.216.34/start"),
                scope=scope, limits=MediaImportLimits(max_bytes=maximum - 1))
    assert error.value.failure.failure_code == "source_truncated"
    assert transport.requests[-1].max_bytes == len(media) - 1


@pytest.mark.asyncio
async def test_exhausted_page_budget_stops_before_derived_target(tmp_path):
    page = b'<video src="clip.mp4"></video>'
    transport = Transport(response(page, "text/html"), response())
    with caller(tmp_path) as scope:
        with pytest.raises(MediaSourceError) as error:
            await resolver(transport).resolve(MediaSource.parse("https://93.184.216.34/page"),
                scope=scope, limits=MediaImportLimits(max_bytes=len(page)))
    assert error.value.failure.failure_code == "source_budget"
    assert len(transport.requests) == 1


@pytest.mark.asyncio
async def test_derived_internal_target_refused_before_fetch_and_without_shared_gate(tmp_path, monkeypatch):
    from leapflow.tools import web_fetch
    shared_human = Human(ApprovalDecision.ALLOW_ONCE)
    monkeypatch.setattr(web_fetch, "_approval_gate", ApprovalOrchestrator(shared_human))
    transport = Transport(response(b'<video src="http://127.0.0.1/private"></video>', "text/html"))
    with caller(tmp_path) as scope:
        with pytest.raises(MediaSourceError) as error:
            await resolver(transport).resolve(MediaSource.parse("https://93.184.216.34/page"), scope=scope, limits=MediaImportLimits())
    assert error.value.failure.category == "security"
    assert len(transport.requests) == 1
    assert not shared_human.requests


@pytest.mark.asyncio
async def test_redirect_reclassified_and_gate_denial_is_terminal(tmp_path):
    transport = Transport(response(status=302, location="http://127.0.0.1/video"))
    human = Human(ApprovalDecision.DENY)
    with caller(tmp_path, human=human) as scope:
        with pytest.raises(MediaSourceError) as error:
            await resolver(transport).resolve(MediaSource.parse("https://93.184.216.34/video"), scope=scope, limits=MediaImportLimits())
    assert "Do not" in str(error.value)
    assert len(transport.requests) == 1
    assert len(human.requests) == 1


@pytest.mark.asyncio
async def test_client_refusal_does_not_failover_or_consume_error_page(tmp_path):
    for status in (403, 429, 206):
        transport = Transport(response(status=status), response())
        with caller(tmp_path) as scope:
            with pytest.raises(MediaSourceError):
                await resolver(transport).resolve(MediaSource.parse("https://93.184.216.34/demo.mp4"), scope=scope, limits=MediaImportLimits())
        assert len(transport.requests) == 1


@pytest.mark.asyncio
async def test_different_videos_ask_and_selection_is_explicit(tmp_path):
    page = b'<video src="one.mp4"></video><video src="two.mp4"></video>'
    transport = Transport(response(page, "text/html"))
    with caller(tmp_path) as scope:
        with pytest.raises(MediaSourceError) as error:
            await resolver(transport).resolve(MediaSource.parse("https://93.184.216.34/page"), scope=scope, limits=MediaImportLimits())
    assert error.value.choices == ("video_index=0", "video_index=1")
    assert len(transport.requests) == 1
    transport = Transport(response(page, "text/html"), response())
    with caller(tmp_path) as scope:
        await resolver(transport).resolve(MediaSource.parse({"locator": "https://93.184.216.34/page", "video_index": 1}), scope=scope, limits=MediaImportLimits())
    assert transport.requests[-1].url.endswith("/two.mp4")


@pytest.mark.asyncio
@pytest.mark.parametrize("video_index", [None, 1])
async def test_repeated_declarative_video_is_not_a_material_source_choice(tmp_path, video_index):
    page = (b'<video src="one.mp4?token=private"></video>'
            b'<video src="https://93.184.216.34/one.mp4?token=private"></video>')
    transport = Transport(response(page, "text/html"), response())
    source = {"locator": "https://93.184.216.34/page"}
    if video_index is not None:
        source["video_index"] = video_index
    with caller(tmp_path) as scope:
        result = await resolver(transport).resolve(MediaSource.parse(source), scope=scope, limits=MediaImportLimits())
    assert result.content == b"private-video"
    assert len(transport.requests) == 2
    assert transport.requests[-1].url == "https://93.184.216.34/one.mp4?token=private"


@pytest.mark.asyncio
async def test_page_choices_preserve_original_indices_after_duplicate_references(tmp_path):
    page = b'<video src="one.mp4"></video><video src="one.mp4"></video><video src="two.mp4"></video>'
    transport = Transport(response(page, "text/html"))
    with caller(tmp_path) as scope:
        with pytest.raises(MediaSourceError) as error:
            await resolver(transport).resolve(MediaSource.parse("https://93.184.216.34/page"), scope=scope, limits=MediaImportLimits())
    assert error.value.choices == ("video_index=0", "video_index=2")
    assert len(transport.requests) == 1


@pytest.mark.asyncio
async def test_malformed_page_reference_is_a_typed_source_failure(tmp_path):
    transport = Transport(response(b'<video src="https://[invalid?token=private"></video>', "text/html"))
    with caller(tmp_path) as scope:
        with pytest.raises(MediaSourceError) as error:
            await resolver(transport).resolve(MediaSource.parse("https://93.184.216.34/page"), scope=scope, limits=MediaImportLimits())
    assert error.value.failure.failure_code == "invalid_source"
    assert "private" not in str(error.value)
    assert len(transport.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome,code", [(response(truncated=True), "source_truncated"),
                                           (response(b"not-video", "application/json"), "unsupported_source"),
                                           (response(b'<script src="player.js"></script>', "text/html"), "unsupported_source"),
                                           (response(b"#EXTM3U", "application/vnd.apple.mpegurl"), "unsupported_source"),
                                           (TransportFailure("tls_error", "secret URL details", retryable=False), "tls_error")])
async def test_unavailable_is_retrieval_failure_not_semantic_skip(tmp_path, outcome, code):
    transport = Transport(outcome)
    with caller(tmp_path) as scope:
        with pytest.raises(MediaSourceError) as error:
            await resolver(transport).resolve(MediaSource.parse("https://93.184.216.34/source?token=secret"), scope=scope, limits=MediaImportLimits())
    assert error.value.failure.failure_code == code
    assert "secret" not in str(error.value)
    assert error.value.failure.side_effect_state.value == "none"


@pytest.mark.asyncio
async def test_human_approval_wait_does_not_consume_acquisition_budget(tmp_path):
    human = Human(ApprovalDecision.ALLOW_ONCE, delay=0.02)
    transport = Transport(response())
    with caller(tmp_path, human=human) as scope:
        result = await resolver(transport).resolve(MediaSource.parse("http://127.0.0.1/demo"), scope=scope,
                                                   limits=MediaImportLimits(acquisition_timeout_s=0.01))
    assert result.content
    assert len(human.requests) == 1


@pytest.mark.asyncio
async def test_concurrent_acquisition_preserves_caller_scope(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    right.mkdir()
    (left / "demo.mp4").write_bytes(b"left")
    (right / "demo.mp4").write_bytes(b"right")
    shared = LocalMediaResolver()

    async def acquire(workspace, session):
        with caller(workspace, session=session) as scope:
            return await shared.resolve(MediaSource.parse("demo.mp4"), scope=scope, limits=MediaImportLimits())

    a, b = await asyncio.gather(acquire(left, "a"), acquire(right, "b"))
    assert (a.content, a.scope.session_id) == (b"left", "a")
    assert (b.content, b.scope.session_id) == (b"right", "b")
    assert a.scope.workspace_id != b.scope.workspace_id


@pytest.mark.asyncio
async def test_strict_httpx_caps_absent_length_and_refuses_compression(monkeypatch):
    import httpx
    from leapflow.tools.web_fetch import FetchRequest, HttpxTransport
    original = httpx.AsyncClient

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"1234"
            yield b"5678"

    def client_for(headers):
        async def serve(request):
            assert request.headers["accept-encoding"] == "identity"
            return httpx.Response(200, headers=headers, stream=Stream())
        return lambda **kwargs: original(**kwargs, transport=httpx.MockTransport(serve))

    monkeypatch.setattr(httpx, "AsyncClient", client_for({"content-type": "video/mp4"}))
    outcome = await HttpxTransport().fetch(FetchRequest("https://93.184.216.34/demo", 1, 6, "test", True))
    assert outcome.body == b"123456"
    assert outcome.truncated
    monkeypatch.setattr(httpx, "AsyncClient", client_for({"content-type": "video/mp4", "content-encoding": "gzip"}))
    with pytest.raises(TransportFailure) as error:
        await HttpxTransport().fetch(FetchRequest("https://93.184.216.34/demo", 1, 6, "test", True))
    assert error.value.error_type == "unsupported_encoding"


@pytest.mark.asyncio
async def test_strict_transport_cannot_follow_ungoverned_target(tmp_path):
    class Following(Transport):
        async def fetch(self, request):
            return replace(response(), final_url="http://127.0.0.1/private")

    with caller(tmp_path) as scope:
        with pytest.raises(MediaSourceError) as error:
            await resolver(Following()).resolve(MediaSource.parse("https://93.184.216.34/video"), scope=scope, limits=MediaImportLimits())
    assert error.value.failure.failure_code == "transport_contract"


@pytest.mark.asyncio
async def test_strict_curl_overflow_terminates_and_drains_process(monkeypatch):
    import sys
    from leapflow.tools.web_fetch import CurlTransport, FetchRequest
    original = asyncio.create_subprocess_exec
    processes = []

    async def spawn(*argv, **kwargs):
        process = await original(sys.executable, "-c", "import sys; sys.stdout.write('x' * 1000000)", **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(CurlTransport, "available", lambda self: True)
    with pytest.raises(TransportFailure) as error:
        await asyncio.wait_for(CurlTransport().fetch(FetchRequest("https://93.184.216.34/video", 1, 64, "test", True)), 2)
    assert error.value.error_type == "too_large"
    assert processes[0].returncode is not None


@pytest.mark.parametrize("prefix", ["/teach", "/teach import", "  /TEACH import"])
@pytest.mark.parametrize("explicit", ["", " --trajectory media-" + "a" * 64])
def test_source_command_preserves_quoted_data_and_roundtrips(prefix, explicit):
    from leapflow.learning.media_source import parse_media_command

    # Source and retained-trajectory selection remain explicit command data.
    command = parse_media_command(prefix + ' "demo with spaces.mp4" "https://example.com/v?token=secret&a=1" '
                                  '--goal "Observe readiness" --skill "Readiness lesson" --workcell node/cell'
                                  + explicit)
    assert command.sources == ("demo with spaces.mp4", "https://example.com/v?token=secret&a=1")
    assert command.goal == "Observe readiness" and command.skill_name == "Readiness lesson"
    assert command.trajectory_ids == (("media-" + "a" * 64,) if explicit else ())
    assert "accept_partial" not in command.arguments()
    assert parse_media_command(command.slash_text()) == command
    assert "secret" not in repr(command)


@pytest.mark.parametrize("text", ["/teach import", '/teach "unclosed', "/teach x --goal",
                                      "/teach x --unknown y", "/teach x --skill a --skill b",
                                      "/teach x --accept-partial --accept-partial", "/teach x --accept-partial=true",
                                      "/teach x --accept-partial=false", "/teach --accept-partial"])
def test_source_command_malformed_inputs_are_typed(text):
    from leapflow.learning.media_source import parse_media_command

    with pytest.raises(MediaSourceError) as error:
        parse_media_command(text)
    assert error.value.failure.failure_code == "invalid_command"
    result = json.loads(json.dumps(error.value.to_result()))
    assert result["failure"]["source"] == "tool"
    assert result["failure"]["recoverability"] == "user_fixable"
    assert result["failure"]["side_effect_state"] == "none"


@pytest.mark.parametrize("separator", [" ", "="])
def test_retained_command_is_explicit_validated_and_roundtrips(separator):
    from leapflow.learning.media_source import parse_media_command

    ids = ("media-" + "a" * 64, "media-" + "b" * 64)
    command = parse_media_command(f'/teach import --trajectory{separator}{ids[0]} "demo with spaces.mp4" '
                                 f'--trajectory{separator}{ids[1]} --goal "Observe readiness"')
    assert command.trajectory_ids == ids
    assert command.arguments()["sources"] == ["demo with spaces.mp4", *({"trajectory_id": value} for value in ids)]
    assert parse_media_command(command.slash_text()) == command
    retained_only = parse_media_command(f"/teach import --trajectory {ids[0]}")
    assert retained_only.arguments()["sources"] == [{"trajectory_id": ids[0]}]
    positional = parse_media_command(f"/teach import -- --trajectory {ids[0]}")
    assert positional.sources == ("--trajectory", ids[0]) and not positional.trajectory_ids
    assert MediaSource.parse(positional.sources[1]).kind == "local"


@pytest.mark.parametrize("value", ["media-" + "A" * 64, "media-short", "file.mp4", "https://example.com/x"])
def test_retained_command_rejects_non_owned_identity(value):
    from leapflow.learning.media_source import parse_media_command

    with pytest.raises(MediaSourceError) as error:
        parse_media_command(f"/teach import --trajectory {value}")
    assert error.value.failure.failure_code == "invalid_source"


def test_option_like_filename_cannot_reinterpret_a_positional_source():
    from leapflow.learning.media_source import MediaLearningCommand, parse_media_command

    command = MediaLearningCommand(("--accept-partial", "-source.mp4"))
    assert parse_media_command(command.slash_text()) == command
    assert command.sources == ("--accept-partial", "-source.mp4")
    assert not command.trajectory_ids


@pytest.mark.parametrize("category, source", [("validation", "tool"), ("security", "security"), ("privacy", "security")])
def test_failure_result_preserves_typed_envelope_and_owning_session(tmp_path, category, source):
    from leapflow.engine.recovery.failure_envelope import FailureSource

    with caller(tmp_path, session="owning-session"):
        error = MediaSourceError("source_ambiguous", "Select a supported source", category=category,
                                 choices=("video_index=0", "video_index=2"))
    assert isinstance(error.failure.source, FailureSource)
    result = json.loads(json.dumps(error.to_result()))
    assert result["failure_code"] == "source_ambiguous"
    assert result["failure"]["source"] == source
    assert result["failure"]["context"]["session_id"] == "owning-session"
    assert result["failure"]["context"]["tool_name"] == "learn_from_media"
    assert result["choices"] == ["video_index=0", "video_index=2"]
    assert result["hardware_actuated"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("name, args", [("teach import", ""), ("teach", '"unclosed'), ("teach", "x --unknown y")])
async def test_malformed_slash_source_result_is_rpc_serializable_without_live_session(name, args):
    from leapflow.cli.commands.slash_handlers import _execute_teach

    result = await _execute_teach(SimpleNamespace(), name, args)
    payload = json.loads(json.dumps(result))
    assert payload["ok"] is False and payload["failure_code"] == "invalid_command"
    assert payload["message"] == payload["error"]
    assert payload["failure"]["side_effect_state"] == "none"
    assert payload["hardware_actuated"] is False


@pytest.mark.parametrize("text", ["/teach", "/teach start task", "/teach stop", "/teach status", "/teach pause",
                                      "/teach resume", "/teach discard", "/teach skip 2", "Learn this video: https://example.com/x"])
def test_source_command_leaves_live_controls_and_natural_language_alone(text):
    from leapflow.learning.media_source import parse_media_command

    assert parse_media_command(text) is None
