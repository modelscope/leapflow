# Copyright (c) Alibaba, Inc. and its affiliates.
"""Client-owned voice connection on the existing session RPC/turn surface.

Construction is non-acquiring. Start is explicit; a failed/lost connection is
never reattached automatically. Raw media belongs to the admitted endpoint,
not this UI controller. Both local service and daemon client use this port.
"""
from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import asdict
from typing import Any, AsyncIterator, Awaitable, Callable, Protocol, runtime_checkable

from leapflow.domain.media_stream import MediaFormat, MediaStreamConfig
from leapflow.engine import StreamEvent
from leapflow.cli.tui_app.stream import StreamRenderer


@runtime_checkable
class VoiceEndpoint(Protocol):
    def realtime_attach(self, *, session_id: str, workspace_root: str, source: str,
                        channel: str, format: dict[str, Any],
                        sources: list[dict[str, Any]] | None = None) -> AsyncIterator[Any]: ...

    async def realtime_control(self, session_id: str = "", workspace_root: str = "",
                               action: str = "status") -> dict[str, Any]: ...


@runtime_checkable
class VoiceInventory(Protocol):
    """Optional declaration-only discovery on the existing hardware read surface."""

    async def hardware_inventory(self) -> dict[str, Any]: ...
    async def hardware_device(self, device: str = "") -> dict[str, Any]: ...


def audio_selection(text: str, *, max_streams: int = MediaStreamConfig().max_streams) -> dict[str, Any]:
    """Parse explicit audio and optional local video formats, never infer sources."""
    selections = text.split(";")
    if len(selections) > max_streams:
        raise ValueError("Selected sources exceed the configured stream budget")
    parts = selections[0].split()
    if len(parts) != 4 or any(len(part) > 256 for part in parts):
        raise ValueError("Enter device channel sample_rate channels, e.g. microphone level 24000 1")
    source, channel, rate, channels = parts
    format = MediaFormat("audio", "pcm_s16le", sample_rate=int(rate), channels=int(channels))
    selection = {"source": source, "channel": channel, "format": asdict(format)}
    sources = []
    identities = {(source, channel)}
    for extra in selections[1:]:
        parts = extra.split()
        if len(parts) != 5 or any(len(part) > 256 for part in parts):
            raise ValueError("Append ; device channel codec width height for each local camera")
        device, plane, codec, width, height = parts
        if (device, plane) in identities:
            raise ValueError("Select each device/channel only once")
        identities.add((device, plane))
        video = MediaFormat("video", codec, width=int(width), height=int(height))
        sources.append({"source": device, "channel": plane, "format": asdict(video)})
    if sources:
        selection["sources"] = sources
    return selection


class VoiceController:
    """One bounded connection, its exact caller, and ordinary text/tool rendering."""

    def __init__(self, endpoint: Callable[[], VoiceEndpoint], *, app: Any, console: Any,
                 session_id: Callable[[], str], workspace_root: str,
                 apply_metadata: Callable[[dict[str, Any]], None],
                 human_request: Callable[[StreamEvent], Awaitable[None]] | None = None,
                 config: MediaStreamConfig | None = None) -> None:
        self._endpoint, self._app, self._console = endpoint, app, console
        self._session_id, self._workspace = session_id, workspace_root
        self._apply_metadata, self._human_request = apply_metadata, human_request
        self._config = config or MediaStreamConfig()
        self._task: asyncio.Task[None] | None = None
        self._cleanup: asyncio.Task[None] | None = None
        self._owner: tuple[VoiceEndpoint, str, str] | None = None
        self._lock = asyncio.Lock()
        self._revisions: dict[str, tuple[int, bool]] = {}
        self._muted = False

    @property
    def active(self) -> bool:
        return self._owner is not None

    async def start(self, selection: dict[str, Any]) -> None:
        async with self._lock:
            if self.active or self._cleanup is not None and not self._cleanup.done():
                raise ValueError("Voice still owns this connection; stop and verify disposal before Start")
            endpoint, sid, workspace = self._endpoint(), self._session_id(), self._workspace
            if not sid or not workspace:
                raise ValueError("Voice requires this client's named session and workspace")
            self._owner = endpoint, sid, workspace
            self._revisions.clear()
            self._cleanup = None
            self._task = asyncio.create_task(self._read(endpoint, sid, workspace, selection))

    async def _read(self, endpoint: VoiceEndpoint, sid: str, workspace: str,
                    selection: dict[str, Any]) -> None:
        renderer = StreamRenderer(self._console)
        renderer.start()
        received = False
        try:
            async with aclosing(endpoint.realtime_attach(session_id=sid, workspace_root=workspace,
                                                        **selection)) as events:
                async for raw in events:
                    event = raw if isinstance(raw, StreamEvent) else StreamEvent(
                        raw.event_type, raw.content, metadata=raw.metadata)
                    metadata = event.metadata or {}
                    if metadata.get("session_id") not in (None, "", sid):
                        raise ValueError("Foreign voice response refused")
                    realtime = metadata.get("realtime")
                    if isinstance(realtime, dict) and realtime.get("session_id") != sid:
                        raise ValueError("Foreign voice status refused")
                    received = True
                    self._apply_metadata(metadata)
                    if isinstance(realtime, dict):
                        self._muted = realtime.get("muted") is True
                    if metadata.get("realtime_transcript"):
                        self._transcript(event)
                    elif event.type == "chunk":
                        renderer.feed(event.content)
                    elif event.type == "thinking":
                        renderer.feed_thinking(event.content)
                    elif event.type == "tool_start":
                        self._set_spinner(renderer.tool_started(event.content, metadata))
                    elif event.type == "tool_complete":
                        renderer.tool_finished(event.content, metadata=metadata)
                    elif event.type == "final":
                        renderer.set_final_response(event.content)
                        renderer.finish()
                        renderer.start()
                        self._set_spinner("")
                    elif event.type in {"approval_request", "outcome_request"}:
                        if self._human_request is None:
                            raise ValueError("Voice human request has no routed UI; close and re-admit")
                        await self._human_request(event)
                    elif event.type == "error":
                        self._console.error(event.content)
                    elif event.type == "status" and event.content:
                        self._console.system(event.content)
                    self._app.invalidate()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            from leapflow.llm.services.protocol import ServiceError
            from leapflow.daemon.client import DaemonRpcError

            failure = exc.failure.to_dict() if isinstance(exc, ServiceError) else (
                exc.data.get("failure", {}) if isinstance(exc, DaemonRpcError) and isinstance(exc.data, dict) else {})
            if (not received and isinstance(failure, dict) and failure.get("side_effect_state") == "none"
                    and failure.get("code") in {"media_invalid_attachment", "media_capability_unavailable", "consent_required"}):
                self._owner = None  # Explicit pre-admission refusal, not transport loss.
            self._console.error(f"Voice stopped: {exc}. Check endpoint and cleanup status, then Start explicitly.")
        finally:
            self._set_spinner("")
            self._app.invalidate()
            # Keep ownership after a lost connection until explicit close/status
            # reconciles it. Disconnect is not evidence of powered hold/disposal.

    def _set_spinner(self, text: str) -> None:
        if not self._app.agent_running:
            self._app.spinner_text = text

    def _transcript(self, event: StreamEvent) -> None:
        metadata = event.metadata or {}
        utterance, revision = metadata.get("utterance_id"), metadata.get("revision")
        if not isinstance(utterance, str) or len(utterance) > 256 or type(revision) is not int:
            return
        previous = self._revisions.get(utterance)
        if previous is not None and (previous[1] or revision <= previous[0]):
            return
        if previous is None and len(self._revisions) >= self._config.max_revision_ids:
            self._revisions.pop(next(iter(self._revisions)))
        committed = metadata.get("committed") is True
        self._revisions[utterance] = revision, committed
        if committed:
            self._console.system(f"You (voice): {event.content}")
            self._set_spinner("")
        else:
            self._set_spinner(f"Heard: {event.content[:160]}")

    async def control(self, action: str) -> dict[str, Any]:
        owner = self._owner
        if owner is None:
            raise ValueError("Start voice before controlling this attachment")
        endpoint, sid, workspace = owner
        result = await endpoint.realtime_control(sid, workspace, action)
        state = result.get("realtime")
        if (result.get("session_id") not in (None, "", sid)
                or state is not None and (not isinstance(state, dict) or state.get("session_id") != sid)):
            raise ValueError("Foreign voice control response refused")
        self._apply_metadata({**result, "session_id": sid})
        realtime = result.get("realtime")
        if isinstance(realtime, dict):
            self._muted = realtime.get("muted") is True
        self._app.invalidate()
        return result

    async def toggle_mute(self) -> None:
        await self.control("unmute" if self._muted else "mute")

    async def _close(self) -> None:
        try:
            result = await self.control("close")
            state = result.get("realtime")
            if (result.get("ok") is not True or not isinstance(state, dict) or state.get("disposed") is not True
                    or state.get("hold_verified") is not True or state.get("cleanup_failed") is True
                    or state.get("replaceable") is not True):
                raise ValueError("Voice cleanup/hold remains unverified; reconcile before Start")
            self._owner = None
        finally:
            if self._task is not None:
                self._task.cancel()
                await asyncio.gather(self._task, return_exceptions=True)

    def request_task_stop(self) -> bool:
        """Stop intake and request verified hold outside the serial typed-task queue."""
        if self._owner is None:
            return False
        if self._cleanup is None or self._cleanup.done():
            self._cleanup = asyncio.create_task(self._close())
            self._cleanup.add_done_callback(self._task_stop_finished)
            self._console.system("Voice stop requested; capture disposal and powered hold are pending.")
        return True

    def _task_stop_finished(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            self._console.error("Voice stop was cancelled; reconcile the named session before Start.")
        elif (error := task.exception()) is not None:
            self._console.error(f"Voice stop remains unverified: {error}. Do not resume physical work.")
        else:
            self._console.system("Voice intake stopped; disposal and owned hold verified. Start explicitly to listen again.")
        self._app.invalidate()

    async def aclose(self) -> None:
        if self._owner is None:
            return
        if self._cleanup is None or self._cleanup.done():
            self._cleanup = asyncio.create_task(self._close())
        await asyncio.shield(self._cleanup)

    async def _show_sources(self) -> None:
        """Describe bounded inventory without probing, rescan, capture or selection."""
        endpoint = self._endpoint()
        if not isinstance(endpoint, VoiceInventory):
            self._console.system("Source inventory unavailable; inspect declarations with /config and hardware inventory.")
            return
        try:
            async with asyncio.timeout(self._config.operation_timeout_s):
                inventory = await endpoint.hardware_inventory()
                if inventory.get("ok") is not True or not isinstance(inventory.get("devices"), list):
                    raise ValueError("No admitted hardware inventory")
                devices = inventory["devices"]
                if not devices:
                    self._console.system("No admitted media devices; configure a local microphone before Start.")
                # This is a presentation cap, not a source admission limit.
                for device in devices[:16]:
                    identity = device.get("device_id") if isinstance(device, dict) else None
                    if not isinstance(identity, str) or not identity:
                        continue
                    location = "node-local only" if device.get("transport_kind") == "lhp" else "local"
                    view = await endpoint.hardware_device(identity)
                    channels = view.get("channels", []) if view.get("ok") is True else []
                    names = [str(channel["channel_id"])[:256] for channel in channels[:16]
                             if isinstance(channel, dict) and channel.get("direction") in {"read", "readwrite"}
                             and isinstance(channel.get("channel_id"), str)]
                    self._console.system(f"Declared source {identity[:256]} ({location}): {', '.join(names) or 'inspect declaration'}")
                if len(devices) > 16:
                    self._console.system("More devices are available through hardware inventory.")
        except asyncio.CancelledError:
            raise
        except Exception:
            self._console.system("Source inventory unavailable; inspect endpoint/declarations before Start.")
        self._console.system("Formats and capture capability are checked on Start. Jetson cameras use realtime.stream node_cameras; they stay on the model node.")

    async def handle(self, action: str) -> None:
        """Composer key controls, separate from the serial task queue."""
        try:
            if action == "toggle":
                if self.active:
                    await self.aclose()
                elif not self._app.agent_running:
                    await self._show_sources()
                    answer = await self._app._request_observation_input(
                        "Voice Start — device channel sample_rate channels (e.g. microphone level 24000 1). "
                        "Optional local cameras: ; device channel codec width height. "
                        "Escape cancels; no capture before admission.")
                    if answer:
                        await self.start(audio_selection(answer, max_streams=self._config.max_streams))
                else:
                    self._console.system("Finish or cancel the current typed task before Voice Start.")
            elif action == "mute":
                await self.toggle_mute()
            elif action in {"commit", "interrupt"}:
                await self.control(action)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._console.error(f"Voice control failed: {exc}. Inspect the named session before retrying.")
