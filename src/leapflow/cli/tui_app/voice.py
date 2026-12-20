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

from leapflow.cli.commands.registry import command_action_usage, resolve_command, resolve_command_action
from leapflow.domain.media_stream import MediaFormat, MediaStreamConfig
from leapflow.domain.voice_turn import VOICE_IGNORE_LABELS
from leapflow.engine import StreamEvent
from leapflow.cli.tui_app.stream import StreamRenderer
from leapflow.hardware.media import MICROPHONE


VOICE_HINT = (
    "Voice: /voice start listens with the declared local microphone · /voice stop · "
    "/voice mute · /voice unmute · /voice commit · Esc interrupts a reply · "
    "/voice interrupt"
)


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
        self._actions: set[asyncio.Task[None]] = set()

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
        announced_listening = False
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
                    if event.type == "error" or metadata.get("realtime_turn_terminal") == "interrupted":
                        # Discard unfinished prose; never finish it as a successful answer.
                        renderer.start()
                        self._set_spinner("")
                    if metadata.get("realtime_input_ignored"):
                        self._input_ignored(metadata)
                    elif metadata.get("realtime_transcript"):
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
                    if (not announced_listening and isinstance(realtime, dict)
                            and realtime.get("state") == "listening"):
                        announced_listening = True
                        if realtime.get("muted") is True:
                            self._console.system(
                                "Voice listening but muted; use /voice unmute to speak, or /voice stop to end.")
                        else:
                            interrupt = ("Speak over a reply or press Esc to interrupt it."
                                         if realtime.get("automatic_barge_in") is True
                                         else "Press Esc to interrupt a reply.")
                            self._console.system(
                                "Voice listening — speak naturally; pause to send, or /voice commit. "
                                f"{interrupt} /voice stop ends voice.")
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

    def _input_ignored(self, metadata: dict[str, Any]) -> None:
        label = VOICE_IGNORE_LABELS.get(metadata.get("ignore_reason"), "non-speech input")
        self._console.system(f"Voice input ignored ({label}); no turn started.")
        self._set_spinner("")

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

    def request(self, action: str, selection: str = "") -> None:
        """Schedule one explicit slash action outside the serial task queue."""
        if any(not task.done() for task in self._actions):
            self._console.system("Voice control is pending; wait for the current action to finish.")
            return
        task = asyncio.create_task(self.handle(action, selection))
        self._actions.add(task)
        task.add_done_callback(self._actions.discard)

    def dispatch(self, args: str) -> bool:
        """Parse and schedule one `/voice ...` slash command."""
        command = resolve_command("voice")
        if command is None:
            self._console.warning("Voice commands are unavailable in this client.")
            return True
        words = args.strip().split(maxsplit=1)
        action = resolve_command_action(command, words[0] if words else "")
        selection = words[1].strip() if len(words) > 1 else ""
        if action is None or (selection and action.name != "start"):
            self._console.warning(command_action_usage(command))
            self._console.system("Use Tab after `/voice ` to choose an action.")
            return True
        if self._app.prompt_busy:
            self._console.system("Finish the open prompt or press Escape before using /voice.")
            return True
        self.request(action.name, selection)
        return True

    def _require_active(self) -> bool:
        if self._owner is None:
            self._console.system("Voice is not active. Use /voice start to enter voice mode.")
            return False
        return True

    async def _enter(self, selection: str) -> None:
        if self._owner is not None:
            cleanup = self._cleanup
            if cleanup is not None and cleanup.done():
                self._console.error("Voice stop remains unverified; reconcile this attachment before /voice start.")
            else:
                self._console.system("Voice is already active. Use /voice stop to end this attachment.")
            return
        if self._app.agent_running:
            self._console.system("Finish or cancel the current typed task before /voice start.")
            return
        if selection:
            await self.start(audio_selection(selection, max_streams=self._config.max_streams))
            return
        candidates = await self._declared_microphones()
        if candidates is not None:
            if len(candidates) == 1:
                source, channel = candidates[0]
                audio_format = self._config.audio_format()
                self._console.system(
                    f"Voice starting {source}.{channel} ({audio_format.sample_rate} Hz, "
                    f"{audio_format.channels} ch); approve any permission prompts.")
                await self.start({
                    "source": source,
                    "channel": channel,
                    "format": asdict(audio_format),
                })
                return
            if not candidates:
                self._console.system(
                    "No declared local microphone is available. Check local media declarations and "
                    "hardware.media_audio_devices, or name a source explicitly: "
                    "/voice start device channel sample_rate channels.")
                return
            self._console.system(
                "Multiple local microphones are declared; choose one explicitly with "
                "/voice start device channel sample_rate channels.")
        await self._show_sources()
        answer = await self._app._request_observation_input(
            "Voice Start — device channel sample_rate channels (e.g. microphone level 24000 1). "
            "Optional local cameras: ; device channel codec width height. "
            "Escape cancels; no capture before admission.")
        if answer:
            await self.start(audio_selection(answer, max_streams=self._config.max_streams))

    async def _stop(self) -> None:
        if self._owner is None:
            self._console.system("Voice is not active.")
            return
        await self.aclose()
        self._console.system(
            "Voice stopped; capture disposal and owned hold verified. "
            "Use /voice start to listen again.")

    async def _set_muted(self, muted: bool) -> None:
        if not self._require_active():
            return
        result = await self.control("mute" if muted else "unmute")
        state = result.get("realtime")
        actual = state.get("muted") is True if isinstance(state, dict) else muted
        self._console.system("Voice muted." if actual else "Voice unmuted.")

    async def _status(self) -> None:
        if not self._require_active():
            return
        result = await self.control("status")
        state = result.get("realtime")
        if not isinstance(state, dict):
            self._console.system("Voice status is unavailable; check the endpoint before retrying.")
            return
        parts = [
            str(state.get("state") or "unknown"),
            "muted" if state.get("muted") is True else "unmuted",
        ]
        hold = state.get("hold_verified")
        if hold is True:
            parts.append("hold verified")
        elif hold is False:
            parts.append("hold unverified")
        self._console.system("Voice status: " + " · ".join(parts))

    async def _close(self) -> None:
        try:
            result = await self.control("close")
            state = result.get("realtime")
            # ``ok`` is only failure-history presence; release ownership from the
            # verified disposal/hold/replaceable receipt so a degraded attachment
            # with no possible side effect can still be explicitly stopped.
            if (not isinstance(state, dict) or state.get("disposed") is not True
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

    async def _declared_microphones(self) -> list[tuple[str, str]] | None:
        """Return readable (device, channel) pairs for declared local microphones.

        ``None`` means discovery was unavailable, so the caller keeps the explicit
        declaration prompt; an empty list is a successful inventory with no local
        microphone. Node-local LHP devices are excluded because capture happens here.
        """
        endpoint = self._endpoint()
        if not isinstance(endpoint, VoiceInventory):
            return None
        try:
            async with asyncio.timeout(self._config.operation_timeout_s):
                inventory = await endpoint.hardware_inventory()
                if (not isinstance(inventory, dict) or inventory.get("ok") is not True
                        or not isinstance(inventory.get("devices"), list)):
                    return None
                candidates: list[tuple[str, str]] = []
                for device in inventory["devices"]:
                    if (not isinstance(device, dict) or device.get("device_class") != MICROPHONE
                            or device.get("transport_kind") == "lhp"):
                        continue
                    identity = device.get("device_id")
                    if not isinstance(identity, str) or not identity or len(identity) > 256:
                        continue
                    view = await endpoint.hardware_device(identity)
                    if (not isinstance(view, dict) or view.get("ok") is not True
                            or not isinstance(view.get("channels"), list)):
                        return None
                    for channel in view["channels"]:
                        name = channel.get("channel_id") if isinstance(channel, dict) else None
                        if (isinstance(name, str) and name and len(name) <= 256
                                and channel.get("direction") in {"read", "readwrite"}):
                            candidates.append((identity, name))
                return candidates
        except asyncio.CancelledError:
            raise
        except Exception:
            return None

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

    async def handle(self, action: str, selection: str = "") -> None:
        """Execute one explicit /voice action outside the serial task queue."""
        try:
            if action == "start":
                await self._enter(selection)
            elif action == "stop":
                await self._stop()
            elif action == "mute":
                await self._set_muted(True)
            elif action == "unmute":
                await self._set_muted(False)
            elif action in {"commit", "interrupt"}:
                if self._require_active():
                    result = await self.control(action)
                    state = result.get("realtime")
                    if action == "commit":
                        self._console.system("Voice commit admitted; bounded input queued for the semantic turn.")
                    else:
                        verified = isinstance(state, dict) and state.get("hold_verified") is True
                        self._console.system("Voice interrupted; hold verified." if verified
                                             else "Voice interrupt requested.")
            elif action == "status":
                await self._status()
            else:
                raise ValueError("Use /voice start, stop, mute, unmute, commit, interrupt or status")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._console.error(f"Voice control failed: {exc}. Inspect the named session before retrying.")
