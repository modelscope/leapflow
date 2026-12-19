# Copyright (c) Alibaba, Inc. and its affiliates.
"""Bounded session media inside the model owner, not LHP or Board authority.

One authenticated WebSocket owns one exact caller and its node-local cameras.
Committed host audio and returned PCM use binary frames; provider base64 remains
request-local. Capture continues during inference and tool execution on the host.
The endpoint never executes tools, opens microphones, or persists media.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import json
import logging
import struct
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from typing import Any, Iterator
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientSession, ClientTimeout, TraceConfig, WSMsgType, web

from leapflow.domain.events import RecordScope
from leapflow.domain.media_stream import MediaFormat
from leapflow.domain.model_stream import ModelCameraSource
from leapflow.llm.base import LLMChatResponse, LLMResponseAudio, ToolCallInfo
from leapflow.llm.services.conversation import bind_conversation
from leapflow.llm.services.protocol import ServiceError

logger = logging.getLogger(__name__)


def _slots(value: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Only declared audio fields may carry binary data; no generic object codec."""
    for message in value.get("messages", []):
        for part in message.get("content", []) if isinstance(message.get("content"), list) else ():
            if isinstance(part, dict) and part.get("type") == "input_audio":
                yield part["input_audio"]
    audio = value.get("result", {}).get("audio")
    if audio is not None:
        yield audio


def pack(value: dict[str, Any], limit: int) -> bytes:
    """Detached metadata plus bounded binary audio; never mutate caller history."""
    try:
        detached = json.loads(json.dumps(value, allow_nan=False))
        blobs = []
        for slot in _slots(detached):
            payload = base64.b64decode(slot["data"], validate=True)
            if not payload or len(blobs) >= 16:
                raise ValueError("invalid audio count/size")
            slot["data"] = {"binary": len(blobs)}
            blobs.append(payload)
        header = json.dumps({"v": 1, "body": detached, "sizes": [len(b) for b in blobs]},
                            separators=(",", ":"), allow_nan=False).encode()
        if 4 + len(header) + sum(map(len, blobs)) > limit:
            raise ValueError("media frame exceeds bound")
        return struct.pack("!I", len(header)) + header + b"".join(blobs)
    except (ValueError, TypeError, KeyError, AttributeError, binascii.Error) as exc:
        raise ServiceError("Invalid or oversized binary media frame", code="model_invalid_request") from exc


def unpack(frame: bytes, limit: int) -> dict[str, Any]:
    """Reject truncation, undeclared blobs, malformed indices and nonfinite JSON."""
    try:
        if not isinstance(frame, bytes) or not 4 < len(frame) <= limit:
            raise ValueError("invalid media frame length")
        length = struct.unpack("!I", frame[:4])[0]
        if not 0 < length <= len(frame) - 4:
            raise ValueError("invalid header length")
        header = json.loads(frame[4:4 + length], parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        if not isinstance(header, dict) or set(header) != {"v", "body", "sizes"} or type(header["v"]) is not int or header["v"] != 1:
            raise ValueError("unsupported frame")
        sizes, body = header["sizes"], header["body"]
        if (not isinstance(body, dict) or not isinstance(sizes, list) or len(sizes) > 16
                or any(type(size) is not int or size <= 0 for size in sizes)
                or sum(sizes) != len(frame) - 4 - length):
            raise ValueError("invalid blob lengths")
        offset, slots = 4 + length, list(_slots(body))
        if len(slots) != len(sizes):
            raise ValueError("undeclared audio")
        for index, (slot, size) in enumerate(zip(slots, sizes)):
            if slot["data"] != {"binary": index}:
                raise ValueError("invalid binary slot")
            slot["data"] = base64.b64encode(frame[offset:offset + size]).decode()
            offset += size
        return body
    except (ValueError, TypeError, KeyError, AttributeError, UnicodeError, struct.error) as exc:
        raise ServiceError("Malformed binary session media", code="model_invalid_request") from exc


def credential(owner: Any, spec: Any) -> str:
    try:
        token = owner._resolve_secret(spec.auth_ref) if owner._resolve_secret and spec.auth_ref else None
    except Exception:
        token = None
    if (not isinstance(token, str) or not token or not token.isascii()
            or any(character.isspace() or ord(character) < 33 for character in token)):
        raise ServiceError("Media authentication unavailable; repair the vault reference", code="model_auth_unavailable")
    return token


def _scope(value: Any, profile: str) -> RecordScope:
    if (not isinstance(value, dict) or set(value) != {"profile_id", "workspace_id", "session_id"}
            or any(not isinstance(item, str) or not item.strip() or len(item) > 256
                   or any(ord(c) < 32 for c in item) for item in value.values())
            or profile and value["profile_id"] != profile):
        raise ServiceError("Media requires the owning profile and exact caller scope", code="permission_denied", category="security")
    return RecordScope(**value)


def _sources(value: Any, maximum: int) -> tuple[ModelCameraSource, ...]:
    try:
        if not isinstance(value, list) or len(value) > maximum:
            raise ValueError("invalid camera count")
        sources = tuple(ModelCameraSource(item["source"], item["channel"], MediaFormat(**item["format"]))
                        for item in value if isinstance(item, dict) and set(item) == {"source", "channel", "format"})
        if len(sources) != len(value) or len({(s.source, s.channel) for s in sources}) != len(sources):
            raise ValueError("invalid camera set")
        return sources
    except (KeyError, TypeError, ValueError) as exc:
        raise ServiceError("Select distinct declared node cameras", code="model_invalid_request") from exc


class ModelMediaServer:
    """Explicitly started resource of ModelDeployment; construction is non-acquiring."""

    def __init__(self, owner: Any, spec: Any) -> None:
        self.owner, self.spec = owner, spec
        self.runner: web.AppRunner | None = None
        self.connections: set[web.WebSocketResponse] = set()
        self.handlers: set[asyncio.Task[Any]] = set()
        self.scopes: set[RecordScope] = set()
        self.closing = False
        self.failures: list[BaseException] = []
        self._cleanup: asyncio.Task[None] | None = None

    def current(self) -> None:
        if self.closing or self.owner._closed or self.owner._specs.get(self.spec.service_id) != self.spec or not self.spec.enabled:
            raise ServiceError("Media declaration/owner changed; close and explicitly re-admit", code="model_capability_removed")

    async def start(self) -> None:
        self.current()
        credential(self.owner, self.spec)
        application = web.Application(client_max_size=self.spec.limits.max_request_bytes)
        application.router.add_get("/session", self.session)
        self.runner = web.AppRunner(application, access_log=None, shutdown_timeout=self.spec.limits.deadline_s)
        await self.runner.setup()
        parts = urlsplit(self.spec.media_endpoint.url)
        try:
            await web.TCPSite(self.runner, parts.hostname, parts.port).start()
        except BaseException:
            await self.runner.cleanup()
            raise

    def status(self) -> dict[str, Any]:
        return {"state": "cleanup_failed" if self.failures else "closing" if self.closing else "serving",
                "sessions": len(self.scopes), "native_duplex": False, "protocol": "leapflow-session-media.v1",
                "model_conformance": "not_qualified"}

    async def session(self, request: web.Request) -> web.StreamResponse:
        # Authenticate BEFORE WebSocket admission, profile parsing or any capture.
        self.current()
        if not hmac.compare_digest(request.headers.get("Authorization", "").encode("utf-8"),
                                   f"Bearer {credential(self.owner, self.spec)}".encode("ascii")):
            raise web.HTTPUnauthorized()
        if len(self.connections) >= self.spec.media_endpoint.max_sessions:
            raise web.HTTPServiceUnavailable()
        ws = web.WebSocketResponse(max_msg_size=self.spec.limits.max_request_bytes, compress=False, heartbeat=10)
        self.connections.add(ws)
        task = asyncio.current_task()
        self.handlers.add(task)
        provider, scope = None, None
        try:
            await ws.prepare(request)
            async with asyncio.timeout(self.spec.limits.deadline_s):
                opening = await ws.receive()
            if opening.type != WSMsgType.BINARY:
                raise ServiceError("Binary session admission required", code="model_invalid_request")
            body = unpack(opening.data, self.spec.limits.max_request_bytes)
            if set(body) != {"kind", "scope", "sources", "model"} or body["kind"] != "open" or body["model"] != self.spec.model:
                raise ServiceError("Session/model identity mismatch", code="model_invalid_request")
            scope = _scope(body["scope"], self.owner._profile_id)
            if scope in self.scopes:
                scope = None  # A rejected caller must not release the incumbent.
                raise ServiceError("Exact media session still owns capture/cleanup", code="media_busy")
            sources = _sources(body["sources"], self.spec.media.max_images)
            self.scopes.add(scope)
            async def send(value: dict[str, Any]) -> None:
                self.current()
                async with asyncio.timeout(self.spec.limits.deadline_s):
                    await ws.send_bytes(pack(value, self.spec.limits.max_response_bytes))
            async def receive() -> dict[str, Any]:
                # Human decisions are liveness-bound, not inference-deadline-bound.
                frame = await ws.receive()
                self.current()
                if frame.type != WSMsgType.BINARY:
                    raise ServiceError("Source consent connection closed", code="permission_denied", category="security")
                return unpack(frame.data, self.spec.limits.max_request_bytes)
            admission = self.owner._media_admission
            async with admission.route(scope, send=send, receive=receive) if admission is not None else nullcontext():
                provider = await self.owner.acquire_conversation(self.spec.service_id, scope=scope, camera_sources=sources)
            self.current()
            await send({"kind": "ready", "model": self.spec.model,
                        "capabilities": asdict(self.spec.conversation), "status_refresh": True,
                        "exact_text_speech": (self.spec.conversation.audio_output
                                              and self.spec.conversation.audio_output_mode == "speech"),
                        "status": provider.status()})
            async with asyncio.timeout(self.spec.media_endpoint.max_duration_s):
                await self._exchange(ws, provider, request.headers["Authorization"])
        except ServiceError as exc:
            if ws.prepared and not ws.closed:
                await ws.send_bytes(pack({"kind": "error", "code": exc.failure.code}, self.spec.limits.max_response_bytes))
        except (TimeoutError, ConnectionError):
            pass
        finally:
            try:
                if provider is not None:
                    await provider.aclose()
                # Acquisition may retain a provider after failed camera disposal.
                if scope is not None:
                    if any(s == scope for _, s in self.owner._camera_conversations):
                        raise ServiceError("Node admission cleanup retained capture ownership", code="media_cleanup_failed")
                    self.scopes.discard(scope)
                if not ws.closed:
                    await ws.send_bytes(pack({"kind": "disposed"}, self.spec.limits.max_response_bytes))
            except Exception as exc:
                if not self.failures:
                    self.failures.append(exc)
                if not ws.closed:
                    await ws.send_bytes(pack({"kind": "cleanup_failed"}, self.spec.limits.max_response_bytes))
            finally:
                await ws.close()
                self.connections.discard(ws)
                self.handlers.discard(task)
        return ws

    async def _exchange(self, ws: web.WebSocketResponse, provider: Any, authorization: str) -> bool:
        running: asyncio.Task[None] | None = None
        observing: asyncio.Task[None] | None = None
        last_id = last_status_id = 0
        try:
            async for frame in ws:
                if frame.type != WSMsgType.BINARY:
                    raise ServiceError("Binary session frames required", code="model_invalid_request")
                body = unpack(frame.data, self.spec.limits.max_request_bytes)
                if body == {"kind": "close"}:
                    return True  # Revocation must not prevent exact owned cleanup.
                self.current()
                if not hmac.compare_digest(authorization, f"Bearer {credential(self.owner, self.spec)}"):
                    raise ServiceError("Media credential was revoked", code="permission_denied", category="security")
                provider.handle.check_admission()
                kind, identity = body.get("kind"), body.get("id")
                if (kind == "status" and set(body) == {"kind", "id"}
                        and type(identity) is int and identity > last_status_id):
                    # Read the already-owned pumps; no preparation, inference or acquisition.
                    # This lane never changes the active chat/cancel identity.
                    last_status_id = identity
                    if observing is None or observing.done():
                        if observing is not None:
                            await observing
                        observing = asyncio.create_task(self._observe(ws, provider, identity))
                elif (kind == "cancel" and set(body) == {"kind", "id"}
                        and type(identity) is int and identity == last_id and identity > 0):
                    if running is not None:
                        running.cancel()
                        await asyncio.gather(running, return_exceptions=True)
                        running = None
                    await ws.send_bytes(pack({"kind": "cancelled", "id": identity}, self.spec.limits.max_response_bytes))
                elif kind in {"chat", "speech"} and type(identity) is int and identity > last_id:
                    if running is not None and not running.done():
                        raise ServiceError("One active media inference per session", code="model_busy")
                    if running is not None:
                        await running  # Consume failures before replacing work.
                    if kind == "chat":
                        valid = set(body) == {"kind", "id", "messages", "options"} and isinstance(body["options"], dict)
                    else:
                        valid = (set(body) == {"kind", "id", "text"} and isinstance(body["text"], str)
                                 and bool(body["text"].strip()))
                    if not valid:
                        raise ServiceError("Complete declared media request required", code="model_invalid_request")
                    last_id = identity
                    running = asyncio.create_task(self._respond(ws, provider, body, authorization))
                else:
                    raise ServiceError("Obsolete/unsupported session control", code="model_invalid_request")
            return False
        finally:
            tasks = [task for task in (running, observing) if task is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _observe(self, ws: web.WebSocketResponse, provider: Any, identity: int) -> None:
        try:
            # A stalled observer send must not occupy the control reader or build a queue.
            async with asyncio.timeout(min(.25, self.spec.limits.deadline_s)):
                self.current()
                provider.handle.check_admission()
                await ws.send_bytes(pack({"kind": "status", "id": identity,
                    "status": provider.status()}, self.spec.limits.max_response_bytes))
        except (TimeoutError, ConnectionError, ServiceError):
            pass  # The caller's observation deadline reports cached status; chat remains independent.

    async def _respond(self, ws: web.WebSocketResponse, provider: Any, body: dict[str, Any], authorization: str) -> None:
        try:
            # The host requests speech through the existing facade; node normalizes
            # it without playing audio or gaining tool authority.
            if body["kind"] == "speech":
                from leapflow.llm.services.voice import ConversationalVoiceSpecialist

                event = await ConversationalVoiceSpecialist(provider).synthesize(body["text"], output_epoch=0,
                    current=lambda: not self.closing and not ws.closed)
                result = LLMChatResponse(content=body["text"], inference_call_id=event.utterance_id,
                    audio=LLMResponseAudio(base64.b64encode(event.payload).decode(), event.sample_rate, event.channels))
            else:
                options = body["options"]
                speech = options.get("modalities") == ["text", "audio"]
                with bind_conversation(provider, current=lambda: not self.closing and not ws.closed,
                                       audio_sink=(lambda _: None) if speech else None):
                    result = await provider.achat(body["messages"], **options)
            self.current()
            if not hmac.compare_digest(authorization, f"Bearer {credential(self.owner, self.spec)}"):
                raise ServiceError("Media credential was revoked", code="permission_denied", category="security")
            await ws.send_bytes(pack({"kind": "result", "id": body["id"], "result": asdict(result),
                                      "status": provider.status()}, self.spec.limits.max_response_bytes))
        except ServiceError as exc:
            await ws.send_bytes(pack({"kind": "error", "id": body["id"], "failure": exc.failure.to_dict(),
                                      "code": exc.failure.code}, self.spec.limits.max_response_bytes))
        except Exception:
            # Unknown Python failures are local defects, never provider recovery.
            # Resolve the caller promptly without leaking private exception text.
            logger.exception("Node media response failed service=%s", self.spec.service_id)
            failure = ServiceError("Node media internal defect; inspect node logs before retrying",
                                   code="internal_defect", category="internal_defect", service_id=self.spec.service_id)
            await ws.send_bytes(pack({"kind": "error", "id": body["id"], "failure": failure.failure.to_dict(),
                                      "code": failure.failure.code}, self.spec.limits.max_response_bytes))

    async def aclose(self) -> None:
        self.closing = True
        if self._cleanup is None:
            self._cleanup = asyncio.create_task(self._dispose())
        await asyncio.shield(self._cleanup)

    async def _dispose(self) -> None:
        await asyncio.gather(*(ws.close() for ws in tuple(self.connections)))
        try:
            async with asyncio.timeout(self.spec.limits.deadline_s):
                await asyncio.gather(*tuple(self.handlers), return_exceptions=True)
        except TimeoutError as exc:
            raise ServiceError("Node media cleanup deadline exhausted; ownership retained", code="media_cleanup_failed") from exc
        if self.failures or self.scopes:
            raise ServiceError("Node media cleanup remains unverified; ownership retained", code="media_cleanup_failed")
        if self.runner is not None:
            await self.runner.cleanup()


class ModelMediaClient:
    """Per-handle transport; no retries, global state, microphone or camera bytes."""

    def __init__(self, handle: Any, scope: RecordScope) -> None:
        self.handle, self.scope = handle, scope
        self.client: ClientSession | None = None
        self.ws: Any = None
        self.reader: asyncio.Task[None] | None = None
        self.pending: asyncio.Future[dict[str, Any]] | None = None
        self.cancel_ack: asyncio.Future[None] | None = None
        self.identity = 0
        self.node_status: dict[str, Any] = {}
        self.status_refresh = False
        self.exact_text_speech = False
        self.status_identity = 0
        self.status_pending: asyncio.Future[dict[str, Any]] | None = None
        self.status_lock = asyncio.Lock()
        self.status_received_at: float | None = None
        self.status_attempt_at: float | None = None
        self.status_round_trip_s: float | None = None
        self.status_error = ""
        self.sources: tuple[ModelCameraSource, ...] = ()
        self.closed = False
        self.closing = False
        self.disposed = False
        self.admission_received = False
        self.close_ack: asyncio.Future[dict[str, Any]] | None = None
        self._cleanup: asyncio.Task[None] | None = None
        self.lock = asyncio.Lock()

    async def open(self, sources: tuple[ModelCameraSource, ...]) -> None:
        self.sources = sources
        spec = self.handle.spec
        trace = TraceConfig()
        async def refuse_redirect(*_: Any) -> None:
            raise ServiceError("Media endpoint redirected; explicitly configure and authorize its destination", code="permission_denied", category="security")
        trace.on_request_redirect.append(refuse_redirect)
        self.client = ClientSession(timeout=ClientTimeout(total=None, sock_connect=spec.limits.deadline_s),
                                    trust_env=False, trace_configs=[trace])
        try:
            async with asyncio.timeout(spec.limits.deadline_s):
                self.ws = await self.client.ws_connect(spec.media_endpoint.url.rstrip("/") + "/session",
                    headers={"Authorization": f"Bearer {credential(self.handle._owner, spec)}"}, compress=0,
                    max_msg_size=spec.limits.max_response_bytes, heartbeat=10)
                await self.ws.send_bytes(pack({"kind": "open", "scope": asdict(self.scope),
                    "sources": [asdict(source) for source in sources], "model": spec.model}, spec.limits.max_request_bytes))
            body = await self._receive_setup()
            asked: set[str] = set()
            while body.get("kind") == "source_consent":
                await self._source_consent(body, asked)
                body = await self._receive_setup()
            self.admission_received = body.get("kind") == "ready"
            if body.get("kind") == "error":
                # Refusal alone is not cleanup evidence: acquisition may have
                # partially opened cameras before failing.
                receipt = await self._receive_setup()
                if receipt.get("kind") != "disposed":
                    raise ServiceError("Node admission cleanup unverified; ownership retained", code="media_cleanup_failed")
                self.disposed = True
                raise ServiceError("Node media admission refused; inspect source consent/configuration", code=body.get("code", "permission_denied"))
            if body.get("kind") != "ready" or body.get("model") != spec.model:
                raise ServiceError("Node media identity mismatch", code="model_identity_mismatch")
            status = self._node_status(body.get("status"))
            capabilities = body.get("capabilities")
            if not isinstance(capabilities, dict):
                raise ServiceError("Complete node capabilities required", code="model_invalid_output")
            for key, value in asdict(spec.conversation).items():
                actual = capabilities.get(key)
                if isinstance(value, bool) and value and actual is not True:
                    raise ServiceError("Node does not support the selected session modalities", code="model_capability_unavailable")
                if key == "audio_language" and value and actual != value:
                    raise ServiceError("Node speech language differs from the selected declaration",
                                       code="model_capability_unavailable")
            self._publish_status(status)
            self.status_refresh = body.get("status_refresh") is True
            self.exact_text_speech = body.get("exact_text_speech") is True
            self.reader = asyncio.create_task(self._read())
        except BaseException:
            if self.admission_received and self.reader is None:
                self.reader = asyncio.create_task(self._read())
            await self.aclose()
            raise

    async def _source_consent(self, body: dict[str, Any], asked: set[str]) -> None:
        """Evaluate a selected node camera on the caller's existing host orchestrator."""
        from leapflow.llm.services.composition import camera_consent_id
        from leapflow.security.actions import ActionDescriptor, ActionKind
        from leapflow.tools.execution_context import current_tool_context

        try:
            if set(body) != {"kind", "scope", "approval"} or body["scope"] != asdict(self.scope):
                raise ValueError("wrong consent scope")
            approval = body["approval"]
            pending = approval["pending_id"]
            action = ActionDescriptor.from_dict(approval["metadata"]["action"])
            device, channel = action.metadata.get("device_id"), action.metadata.get("channel_id")
            if (not isinstance(pending, str) or not pending or len(pending) > 256 or pending in asked
                    or len(asked) >= len(self.sources) or action.kind != ActionKind.DEVICE_READ.value
                    or action.effect != "read" or action.session_id != camera_consent_id(self.scope)
                    or (device, channel) not in {(source.source, source.channel) for source in self.sources}
                    or action.metadata.get("privacy") not in {"environment", "personal"}):
                raise ValueError("unselected or duplicate source consent")
            asked.add(pending)
            # Never accept arbitrary remote policy flags, paths or prompt detail.
            node_binding = action.metadata["approval_binding"]
            digest = node_binding["declarations_sha256"]
            if (set(node_binding) != {"scope", "sources", "declarations_sha256"}
                    or node_binding["scope"] != asdict(self.scope)
                    or node_binding["sources"] != [asdict(source) for source in self.sources]
                    or not isinstance(digest, str) or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)):
                raise ValueError("unbound source declarations")
            origin = urlsplit(self.handle.spec.media_endpoint.url)
            binding = {"service_id": self.handle.spec.service_id, "model": self.handle.spec.model,
                       "origin": f"{origin.scheme}://{origin.netloc}", **node_binding,
                       "privacy": action.metadata["privacy"]}
            descriptor = ActionDescriptor.device(kind=ActionKind.DEVICE_READ.value,
                device_id=device, channel_id=channel, quantity="image", location=binding["origin"],
                reversible=True, metadata={"privacy": action.metadata["privacy"], "approval_binding": binding})
            if (action.metadata.get("consent_scope") == "local-environment:camera"
                    and action.metadata["privacy"] == "environment"):
                descriptor = replace(descriptor, resource="observation:local-environment:camera")
            descriptor = replace(descriptor, session_id=camera_consent_id(self.scope))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ServiceError("Node source consent is not bound to this selection", code="permission_denied", category="security") from exc
        from leapflow.layout import workspace_id_for_path

        context = current_tool_context()
        gate = (context.orchestrator if context is not None and context.session_id == self.scope.session_id
                and workspace_id_for_path(context.workspace_root) == self.scope.workspace_id else None)
        decision = await self._decide_source(gate, descriptor)
        self.handle.check_admission()
        async with asyncio.timeout(self.handle.spec.limits.deadline_s):
            await self.ws.send_bytes(pack({"kind": "source_consent", "pending_id": pending,
                                          "decision": decision}, self.handle.spec.limits.max_request_bytes))

    async def _decide_source(self, gate: Any, descriptor: Any) -> str:
        """Disconnect ends the real prompt; human wait never uses model deadlines."""
        if gate is None or not callable(getattr(gate, "evaluate", None)):
            return "deny"
        async def evaluate() -> str:
            try:
                result = await gate.evaluate(descriptor)
            except Exception:
                logger.exception("Host source consent gate failed")
                return "deny"
            # The host alone owns reusable grants; the node gets one admission.
            return "allow_once" if result.approved else "deny"

        decision = asyncio.create_task(evaluate())
        disconnected = asyncio.create_task(self.ws.receive())
        try:
            done, _ = await asyncio.wait({decision, disconnected}, return_when=asyncio.FIRST_COMPLETED)
            if disconnected in done:
                raise ServiceError("Source consent connection ended; no capture admitted", code="model_connection_lost")
            return decision.result()
        finally:
            for task in (decision, disconnected):
                task.cancel()
            await asyncio.gather(decision, disconnected, return_exceptions=True)

    async def _receive_setup(self) -> dict[str, Any]:
        async with asyncio.timeout(self.handle.spec.limits.deadline_s):
            return await self._receive()

    def _node_status(self, value: Any) -> dict[str, Any]:
        """Validate every result before publishing status, speech or tool proposals."""
        spec = self.handle.spec
        expected = asdict(self.scope)
        if (not isinstance(value, dict) or value.get("scope") != expected
                or value.get("model") != spec.model or value.get("service_id") != spec.service_id):
            raise ServiceError("Node media identity mismatch; no result admitted", code="model_identity_mismatch")
        cameras = value.get("node_cameras")
        if cameras is not None and (not isinstance(cameras, dict) or cameras.get("scope") != expected):
            raise ServiceError("Node camera scope mismatch; no result admitted", code="model_identity_mismatch")
        try:
            actual = _sources(cameras.get("sources"), spec.media.max_images) if cameras is not None else ()
        except ServiceError as exc:
            raise ServiceError("Node camera selection is incomplete; no result admitted",
                               code="model_identity_mismatch") from exc
        if actual != self.sources:
            raise ServiceError("Node camera selection mismatch; no result admitted", code="model_identity_mismatch")
        if cameras is not None and "media" in cameras:
            media = cameras["media"]
            if not isinstance(media, dict) or media.get("scope") != expected:
                raise ServiceError("Node camera media scope mismatch; no result admitted", code="model_identity_mismatch")
        return value

    async def _receive(self) -> dict[str, Any]:
        frame = await self.ws.receive()
        if frame.type != WSMsgType.BINARY:
            raise ServiceError("Node media connection lost; explicitly restart session", code="model_connection_lost")
        return unpack(frame.data, self.handle.spec.limits.max_response_bytes)

    async def _read(self) -> None:
        try:
            while not self.closed:
                body = await self._receive()
                if self.close_ack is not None and body.get("kind") in {"disposed", "cleanup_failed"}:
                    if self.status_pending is not None and not self.status_pending.done():
                        self.status_pending.set_exception(ServiceError("Media observation ended", code="model_connection_lost"))
                    if not self.close_ack.done():
                        self.close_ack.set_result(body)
                    if self.pending is not None and not self.pending.done():
                        self.pending.set_exception(ServiceError(
                            "Node media session closed; no pending result admitted", code="model_connection_lost"))
                    return
                if body.get("kind") == "status":
                    if (set(body) != {"kind", "id", "status"} or type(body.get("id")) is not int
                            or not 0 < body["id"] <= self.status_identity):
                        if self.status_pending is not None and not self.status_pending.done():
                            self.status_pending.set_exception(ServiceError(
                                "Unexpected node observation", code="model_invalid_output"))
                        continue
                    if (body["id"] == self.status_identity and self.status_pending is not None
                            and not self.status_pending.done()):
                        self.status_pending.set_result(body["status"])
                    continue  # A timed-out observation can never become a chat result.
                if self.pending is None or type(body.get("id")) is not int or body["id"] != self.identity:
                    raise ServiceError("Unexpected/obsolete node response", code="model_invalid_output")
                if body.get("kind") == "cancelled" and self.cancel_ack is not None:
                    if not self.cancel_ack.done():
                        self.cancel_ack.set_result(None)
                elif not self.pending.done():
                    self.pending.set_result(body)
        except (ServiceError, ClientError, ConnectionError, TimeoutError) as exc:
            self.closed = True
            if self.status_pending is not None and not self.status_pending.done():
                self.status_pending.set_exception(exc)
            if self.pending is not None and not self.pending.done():
                self.pending.set_exception(exc)
            if self.cancel_ack is not None and not self.cancel_ack.done():
                self.cancel_ack.set_exception(exc)
            if self.close_ack is not None and not self.close_ack.done():
                self.close_ack.set_exception(exc)

    async def chat(self, messages: list[dict[str, Any]], options: dict[str, Any]) -> LLMChatResponse:
        return await self._request({"kind": "chat", "messages": messages, "options": options})

    async def synthesize(self, text: str) -> LLMChatResponse:
        if not self.exact_text_speech:
            raise ServiceError("Node has no admitted exact-text speech interface", code="model_capability_unavailable")
        response = await self._request({"kind": "speech", "text": text})
        if response.content != text or response.tool_calls or response.audio is None:
            raise ServiceError("Node returned an invalid exact-text speech result", code="model_invalid_output")
        return response

    async def _request(self, request: dict[str, Any]) -> LLMChatResponse:
        if self.closed or self.closing or self.lock.locked():
            raise ServiceError("Media session closed or busy; explicitly restart or replace pending input", code="model_busy")
        async with self.lock:
            self.handle.check_admission()
            self.identity += 1
            self.pending = asyncio.get_running_loop().create_future()
            try:
                frame = pack({**request, "id": self.identity}, self.handle.spec.limits.max_request_bytes)
                if self.handle.charge_request is not None:
                    self.handle.charge_request(len(frame))
                await self.ws.send_bytes(frame)
                body = await asyncio.shield(self.pending)
                if self.closing or self.closed:
                    raise ServiceError("Node media session closed; no result admitted", code="model_connection_lost")
                if body.get("kind") == "error":
                    failure = body.get("failure", {})
                    raise ServiceError("Node media inference refused; inspect model/source status",
                        code=body.get("code", "model_invalid_output"), category=failure.get("category", "capability_unavailable"),
                        recoverable=failure.get("recoverable") is True, service_id=self.handle.spec.service_id,
                        side_effect_state=failure.get("side_effect_state", "unknown"))
                if body.get("kind") != "result":
                    raise ServiceError("Complete node inference result required", code="model_invalid_output")
                status = self._node_status(body.get("status"))
                result = dict(body["result"])
                result["tool_calls"] = [ToolCallInfo(**call) for call in result.get("tool_calls", [])]
                if result.get("audio") is not None:
                    result["audio"] = LLMResponseAudio(**result["audio"])
                response = LLMChatResponse(**result)
                self._publish_status(status)
                return response
            except asyncio.CancelledError:
                # Drain cancellation before accepting a new request; capture stays
                # live on the node. No motor operation exists on this endpoint.
                cancellation = asyncio.create_task(self._cancel_pending(self.identity))
                while not cancellation.done():
                    try:
                        await asyncio.shield(cancellation)
                    except asyncio.CancelledError:
                        continue
                cancellation.result()
                raise
            except (ValueError, TypeError, KeyError) as exc:
                raise ServiceError("Malformed node conversational output", code="model_invalid_output") from exc
            except (ClientError, ConnectionError) as exc:
                await self.aclose()
                raise ServiceError("Node media connection lost; explicitly restart session", code="model_connection_lost") from exc
            finally:
                if self.cancel_ack is not None and self.cancel_ack.done():
                    self.cancel_ack.exception()
                self.cancel_ack = None
                if self.pending is not None and self.pending.done():
                    self.pending.exception()  # Consume a raced disconnect/refusal.
                self.pending = None

    async def _cancel_pending(self, identity: int) -> None:
        """Retain exact request acknowledgments through repeated caller cancellation."""
        try:
            async with asyncio.timeout(self.handle.spec.limits.deadline_s):
                self.cancel_ack = asyncio.get_running_loop().create_future()
                await self.ws.send_bytes(pack({"kind": "cancel", "id": identity}, self.handle.spec.limits.max_request_bytes))
                await asyncio.shield(self.cancel_ack)
        except (TimeoutError, ClientError, ConnectionError, ServiceError):
            await self.aclose()

    def _publish_status(self, status: dict[str, Any], *, started: float | None = None) -> None:
        self.node_status = status
        self.status_received_at = time.monotonic()
        self.status_round_trip_s = self.status_received_at - started if started is not None else None
        self.status_error = ""

    async def refresh_status(self, *, timeout_s: float = .25) -> None:
        """One bounded observer lane, independent of semantic work and cancellation.

        Concurrent viewers coalesce, and cached status remains explicitly aged.
        A caller cancellation abandons only its observation, never capture/chat.
        The default budget is half the Board's balanced delivery interval.
        """
        budget = min(timeout_s, self.handle.spec.limits.deadline_s)
        now = time.monotonic()
        if (not 0 < budget < float("inf") or not self.status_refresh or self.closed or self.closing
                or self.status_lock.locked()
                or self.status_attempt_at is not None and now - self.status_attempt_at < budget):
            return
        async with self.status_lock:
            self.status_attempt_at = now
            self.status_identity += 1
            self.status_pending = asyncio.get_running_loop().create_future()
            try:
                self.handle.check_admission()
                async with asyncio.timeout(budget):
                    await self.ws.send_bytes(pack({"kind": "status", "id": self.status_identity},
                                                 self.handle.spec.limits.max_request_bytes))
                    status = self._node_status(await asyncio.shield(self.status_pending))
                self.handle.check_admission()
                if not self.closed and not self.closing:
                    self._publish_status(status, started=now)
            except TimeoutError:
                self.status_error = "model_timeout"
            except (ServiceError, ClientError, ConnectionError) as exc:
                self.status_error = exc.failure.code if isinstance(exc, ServiceError) else "model_connection_lost"
            finally:
                if self.status_pending.done():
                    self.status_pending.exception()
                else:
                    self.status_pending.cancel()
                self.status_pending = None

    def status(self) -> dict[str, Any]:
        return {"state": "disposed" if self.disposed else "cleanup_failed" if self._cleanup is not None and self._cleanup.done()
                    else "closing" if self.closing else "connection_lost" if self.closed else "connected",
                "protocol": "leapflow-session-media.v1",
                "scope": asdict(self.scope), "node": self.node_status, "native_duplex": False,
                "status_observation": "cached_node_snapshot", "status_refresh": self.status_refresh,
                "status_age_s": max(0.0, time.monotonic() - self.status_received_at)
                    if self.status_received_at is not None else None,
                "status_round_trip_s": self.status_round_trip_s, "status_error": self.status_error}

    async def aclose(self) -> None:
        self.closing = True
        if self._cleanup is None:
            self._cleanup = asyncio.create_task(self._dispose())
        await asyncio.shield(self._cleanup)

    async def _dispose(self) -> None:
        try:
            if self.ws is not None and not self.disposed and self.reader is None:
                raise ServiceError("Node admission disposal receipt unavailable; ownership retained", code="media_cleanup_failed")
            if self.reader is not None:
                if self.closed or self.ws.closed or self.reader.done():
                    raise ServiceError("Node media disposal receipt unavailable; reconcile before replacement", code="media_cleanup_failed")
                self.close_ack = asyncio.get_running_loop().create_future()
                async with asyncio.timeout(self.handle.spec.limits.deadline_s):
                    await self.ws.send_bytes(pack({"kind": "close"}, self.handle.spec.limits.max_request_bytes))
                    receipt = await asyncio.shield(self.close_ack)
                if receipt.get("kind") != "disposed":
                    raise ServiceError("Node camera disposal failed; ownership retained", code="media_cleanup_failed")
            self.disposed = True
        except (ClientError, ConnectionError, TimeoutError) as exc:
            raise ServiceError("Node media cleanup unverified; ownership retained", code="media_cleanup_failed") from exc
        finally:
            self.closed = True
            if self.ws is not None:
                await self.ws.close()
            if self.reader is not None:
                self.reader.cancel()
                await asyncio.gather(self.reader, return_exceptions=True)
            if self.client is not None:
                await self.client.close()


async def attach_media_client(owner: Any, provider: Any, sources: tuple[ModelCameraSource, ...]) -> None:
    """Reserve exact caller before network admission; failed disposal keeps ownership."""
    _scope(asdict(provider.scope), owner._profile_id)
    _sources([asdict(source) for source in sources], provider.handle.spec.media.max_images)
    key = (provider.handle.spec.service_id, provider.scope)
    if any(scope == provider.scope for _, scope in owner._camera_conversations):
        raise ServiceError("This media session still owns admission/cleanup", code="media_busy")
    owner._camera_conversations[key] = provider
    client = ModelMediaClient(provider.handle, provider.scope)
    provider.handle.conversation_transport = client
    provider._camera_release = lambda: owner._camera_conversations.pop(key, None)
    task = asyncio.current_task()
    owner._camera_openings.add(task)
    try:
        try:
            await client.open(sources)
        except (ClientError, ConnectionError, TimeoutError) as exc:
            raise ServiceError("Node media unavailable; check endpoint and explicitly restart", code="model_connection_lost") from exc
        provider.handle.check_admission()
    except BaseException:
        await provider.aclose()
        raise
    finally:
        owner._camera_openings.discard(task)
