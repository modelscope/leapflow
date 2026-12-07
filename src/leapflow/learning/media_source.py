# Copyright (c) Alibaba, Inc. and its affiliates.
"""Finite, caller-scoped media acquisition; no recorder, model, or hardware access.

Acquired bytes are temporary owned input, not retained evidence or permission to
send them to a model. Admission, retention and destination consent are separate
stages of the learning operation. HTTP policy and redirects use the web seam.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import shlex
import stat
import time
from dataclasses import dataclass, field, replace
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, runtime_checkable
from urllib.parse import urljoin, urlsplit, urlunsplit

from leapflow.domain.demonstration import SourceInterval
from leapflow.domain.events import RecordScope
from leapflow.engine.recovery.failure_envelope import (
    FailureContext, FailureEnvelope, FailureSource, Recoverability, SideEffectState,
)
from leapflow.layout import workspace_id_for_path
from leapflow.llm.services.protocol import ActiveCallBudget
from leapflow.security.actions import ActionDescriptor, ActionEffect, ActionKind
from leapflow.security.path_sensitivity import classify_path_sensitivity
from leapflow.tools.execution_context import (
    ToolExecutionContext, current_tool_context, require_workspace_access, resolve_workspace_path,
)
from leapflow.tools.web_fetch import (
    DEFAULT_USER_AGENT, FetchAccessError, FetchRequest, FetchTrace, WebTransport,
    _gate_target, governed_fetch, transports_for,
)


@dataclass(frozen=True)
class MediaImportLimits:
    """One configurable acquisition/decoding envelope, shared by all sources."""

    max_sources: int = 4
    max_bytes: int = 512 * 1024 * 1024
    max_duration_s: float = 600.0
    acquisition_timeout_s: float = 120.0
    probe_timeout_s: float = 15.0
    max_page_bytes: int = 1024 * 1024
    max_media_refs: int = 16
    max_pixels: int = 4096 * 4096
    # A 12-frame coarse overview, a 12-frame dense re-inspection of transitions the overview
    # could not observe, and a 4-frame refinement reserve for one source.
    max_frames: int = 28
    max_frame_bytes: int = 1024 * 1024
    max_clip_bytes: int = 8 * 1024 * 1024
    max_clip_s: float = 60.0
    analysis_timeout_s: float = 300.0
    # Four coarse assessments, four dense re-inspections, four novelty comparisons and one joint selection.
    max_model_calls: int = 13
    # The primary model's declared capability remains the effective output ceiling.
    max_output_tokens: int = 16384
    temporary_ttl_s: float = 1800.0
    max_manifest_bytes: int = 524288
    max_compared_skills: int = 8
    max_capabilities: int = 128
    max_catalog_reads: int = 16

    def __post_init__(self) -> None:
        for name, definition in self.__dataclass_fields__.items():
            value = getattr(self, name)
            expected = int if isinstance(definition.default, int) else (int, float)
            if type(value) not in ((expected,) if expected is int else expected) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"media import {name} must be a finite positive number of the declared type")
        if self.acquisition_timeout_s > 120:
            raise ValueError("media acquisition timeout exceeds the shared HTTP ceiling")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> MediaImportLimits:
        if not isinstance(values, Mapping) or set(values) - set(cls.__dataclass_fields__):
            raise ValueError("Unknown media import settings")
        return cls(**values)

    @classmethod
    def from_json(cls, value: str) -> MediaImportLimits:
        try:
            values = json.loads(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("learning.media_import must be a JSON bounds object") from exc
        return cls.from_mapping(values)

    @classmethod
    def from_settings(cls, settings: Any) -> MediaImportLimits:
        return cls.from_json(getattr(settings, "learning_media_import", "{}"))


@dataclass(frozen=True)
class MediaSource:
    locator: str = field(repr=False)
    kind: str
    interval: SourceInterval | None = None
    video_index: int | None = None

    @classmethod
    def parse(cls, value: str | Mapping[str, Any]) -> MediaSource:
        if isinstance(value, str):
            values: Mapping[str, Any] = {"locator": value}
        elif isinstance(value, Mapping) and not set(value) - {"locator", "trajectory_id", "start_s", "end_s", "video_index"}:
            values = value
        else:
            raise MediaSourceError("invalid_source", "Supply a local path or HTTP(S) locator with an optional exact interval")
        retained = values.get("trajectory_id")
        if retained is not None and ("locator" in values or "video_index" in values or not isinstance(retained, str)
                                     or not retained.startswith("media-") or len(retained) != 70
                                     or any(c not in "0123456789abcdef" for c in retained[6:])):
            raise MediaSourceError("invalid_source", "Use an exact owned trajectory_id, without a source locator")
        locator = retained if retained is not None else values.get("locator")
        if not isinstance(locator, str) or not locator.strip() or len(locator) > 8192 or any(ord(c) < 32 for c in locator):
            raise MediaSourceError("invalid_source", "Source locator is missing or malformed")
        locator = locator.strip()
        try:
            parts = urlsplit(locator)
        except ValueError:
            raise MediaSourceError("invalid_source", "Source URL is malformed") from None
        if retained is not None:
            kind = "retained"
        elif parts.scheme.lower() in ("http", "https"):
            if not parts.hostname:
                raise MediaSourceError("invalid_source", "Source URL requires a host")
            kind = "http"
        elif "://" in locator or parts.scheme.lower() in ("data", "file", "javascript"):
            raise MediaSourceError("unsupported_source", "Only local files and HTTP(S) sources are supported")
        else:
            kind = "local"
        interval = None
        if "start_s" in values or "end_s" in values:
            if not {"start_s", "end_s"} <= set(values) or any(type(values[key]) not in (int, float) for key in ("start_s", "end_s")):
                raise MediaSourceError("invalid_interval", "Provide both numeric start_s and end_s in original source seconds")
            try:
                interval = SourceInterval(values["start_s"], values["end_s"])
            except ValueError:
                raise MediaSourceError("invalid_interval", "Source interval must be finite, nonnegative, and ordered") from None
            if interval.start_s == interval.end_s:
                raise MediaSourceError("invalid_interval", "Select a nonempty source interval")
        index = values.get("video_index")
        if index is not None and (type(index) is not int or index < 0):
            raise MediaSourceError("invalid_source", "video_index must be a nonnegative integer")
        return cls(locator, kind, interval, index)


@dataclass(frozen=True)
class MediaLearningCommand:
    """Explicit command data; no natural-language intent classification."""

    sources: tuple[str, ...] = field(repr=False)
    goal: str = ""
    skill_name: str = ""
    workcell: str = ""
    # A draft is supervised and non-executable; incomplete alignment is published with its gaps.
    accept_partial: bool = True
    trajectory_ids: tuple[str, ...] = field(default=(), repr=False)

    def arguments(self) -> dict[str, Any]:
        return {"sources": [*self.sources, *({"trajectory_id": value} for value in self.trajectory_ids)], "goal": self.goal,
                "skill_name": self.skill_name, "workcell": self.workcell,
                "accept_partial": self.accept_partial}

    def slash_text(self) -> str:
        words = ["/teach", "import", "--", *self.sources]
        # Options precede the explicit end-of-options marker, so even a source
        # whose filename starts with a hyphen survives the round-trip.
        for flag, value in (("--goal", self.goal), ("--skill", self.skill_name), ("--workcell", self.workcell)):
            if value:
                words[2:2] = [flag, value]
        if self.accept_partial:
            words.insert(2, "--accept-partial")
        for trajectory_id in reversed(self.trajectory_ids):
            words[2:2] = ["--trajectory", trajectory_id]
        return shlex.join(words)


def parse_media_command(text: str) -> MediaLearningCommand | None:
    """Parse the reserved slash protocol only, preserving quoted source/options."""
    head = text.strip().split(maxsplit=1)
    if not head or head[0].lower() != "/teach" or len(head) == 1:
        return None
    first = head[1].split(maxsplit=1)[0].lower()
    if first in {"start", "stop", "pause", "resume", "discard", "skip", "status"}:
        return None
    try:
        words = shlex.split(head[1])
    except ValueError:
        raise MediaSourceError("invalid_command", "Close quoted paths and option values before importing") from None
    if words and words[0].lower() == "import":
        words = words[1:]
    options: dict[str, Any] = {}
    sources: list[str] = []
    trajectory_ids: list[str] = []
    flags = {"--goal": "goal", "--skill": "skill_name", "--workcell": "workcell"}
    positional = False
    cursor = 0
    while cursor < len(words):
        word = words[cursor]
        cursor += 1
        if not positional and word == "--":
            positional = True
            continue
        if not positional and word.startswith("--"):
            flag, separator, value = word.partition("=")
            if flag == "--accept-partial":
                if separator or "accept_partial" in options:
                    raise MediaSourceError("invalid_command", "Use --accept-partial once, without a value")
                options["accept_partial"] = True
                continue
            if flag != "--trajectory" and (flag not in flags or flags[flag] in options):
                raise MediaSourceError("invalid_command", "Use --trajectory for retained sources; --goal, --skill, --workcell and --accept-partial may each appear once")
            if not separator:
                if cursor == len(words) or words[cursor].startswith("--"):
                    raise MediaSourceError("invalid_command", "Each import option needs a quoted value")
                value = words[cursor]
                cursor += 1
            if not value.strip():
                raise MediaSourceError("invalid_command", "Import option values cannot be empty")
            if flag == "--trajectory":
                MediaSource.parse({"trajectory_id": value})
                trajectory_ids.append(value)
            else:
                options[flags[flag]] = value
        else:
            MediaSource.parse(word)
            sources.append(word)
    if not sources and not trajectory_ids:
        raise MediaSourceError("invalid_command", "Usage: /teach import <path-or-url> or --trajectory <owned-id> [--goal <text>] [--skill <name>] [--workcell <node/cell>] [--accept-partial]")
    return MediaLearningCommand(tuple(sources), trajectory_ids=tuple(trajectory_ids), **options)


def redacted_locator(locator: str) -> str:
    """Acquisition facts exclude userinfo, query strings and fragments."""
    parts = urlsplit(locator)
    if parts.scheme.lower() not in ("http", "https"):
        return "<local-media>"
    host = parts.hostname or ""
    host = f"[{host}]" if ":" in host else host
    try:
        port = parts.port
    except ValueError:
        return "<invalid-url>"
    authority = f"{host}:{port}" if port else host
    return urlunsplit((parts.scheme.lower(), authority, parts.path or "/", "", ""))


@dataclass(frozen=True)
class AcquisitionFact:
    locator: str
    origin: str
    category: str
    acquired_at: float


@dataclass(frozen=True)
class AcquiredMedia:
    """Private input; only an admission/retention stage can publish a reference."""

    scope: RecordScope
    source_kind: str
    content_digest: str
    content_type: str
    content: bytes = field(repr=False, compare=False)
    acquisition: tuple[AcquisitionFact, ...] = ()
    interval: SourceInterval | None = None
    # Zero preserves direct/legacy adapters; governed chains report all received bodies.
    acquisition_bytes: int = 0


class MediaSourceError(Exception):
    """Typed expected refusal, safe for the ordinary recovery/tool boundary."""

    def __init__(self, code: str, message: str, *, category: str = "validation", choices: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        context = current_tool_context()
        self.failure = FailureEnvelope.create(
            source=FailureSource.SECURITY if category in ("security", "privacy") else FailureSource.TOOL,
            category=category, failure_class="media_source", failure_code=code, message=message,
            recoverability=Recoverability.USER_FIXABLE, side_effect_state=SideEffectState.NONE,
            context=FailureContext(tool_name="learn_from_media", session_id=context.session_id if context else ""),
        )
        self.choices = choices

    def to_result(self) -> dict[str, Any]:
        """Preserve typed recovery semantics as JSON-safe tool/RPC data."""
        from dataclasses import asdict

        failure = {**asdict(self.failure), "source": self.failure.source.value,
                   "recoverability": self.failure.recoverability.value,
                   "side_effect_state": self.failure.side_effect_state.value}
        return {"ok": False, "error": str(self), "failure": failure,
                "failure_code": self.failure.failure_code, "hardware_actuated": False,
                **({"choices": list(self.choices)} if self.choices else {})}


@runtime_checkable
class MediaSourceResolver(Protocol):
    """Resolve one exact source under caller policy and the shared acquisition budget.

    Adapters must use governed file/HTTP access for every target. Refusal is terminal;
    this contract grants no retention, model egress, or execution authority.
    """

    async def resolve(self, source: MediaSource, *, scope: RecordScope, limits: MediaImportLimits,
                      budget: ActiveCallBudget | None = None) -> AcquiredMedia: ...


class MediaResolverRegistry:
    """Profile-runtime adapter overrides; registrations belong to plugin scopes.

    Defaults are supplied per call, so settings are never captured at import time.
    One explicit override per source kind wins; competing registrations are refused.
    Withdrawal revokes pending acquisitions without retrying through another adapter.
    """

    def __init__(self) -> None:
        self._registered: dict[str, _RegisteredMediaResolver] = {}

    def register(self, kind: str, resolver: MediaSourceResolver) -> Callable[[], None]:
        if kind not in ("local", "http"):
            raise ValueError("Media adapters accept only local or HTTP(S) sources")
        if not isinstance(resolver, MediaSourceResolver) or not callable(resolver.resolve):
            raise TypeError("Media adapter must satisfy MediaSourceResolver")
        if kind in self._registered:
            raise ValueError(f"A media adapter is already registered for {kind}")
        registration = _RegisteredMediaResolver(self, kind, resolver)
        self._registered[kind] = registration

        def withdraw() -> None:
            if self._registered.get(kind) is registration:
                self._registered.pop(kind)

        return withdraw

    def snapshot(self, defaults: Mapping[str, MediaSourceResolver]) -> dict[str, MediaSourceResolver]:
        """Pin adapter identities for an operation; later registration cannot replace them."""
        return {**defaults, **self._registered}


class _RegisteredMediaResolver:
    def __init__(self, registry: MediaResolverRegistry, kind: str, resolver: MediaSourceResolver) -> None:
        self.registry, self.kind, self.resolver = registry, kind, resolver

    def _check(self) -> None:
        if self.registry._registered.get(self.kind) is not self:
            raise MediaSourceError("source_adapter_unavailable", "The selected source adapter was withdrawn; explicitly retry after configuration")

    async def resolve(self, source: MediaSource, *, scope: RecordScope, limits: MediaImportLimits,
                      budget: ActiveCallBudget | None = None) -> AcquiredMedia:
        _caller(scope)
        self._check()
        active = budget or ActiveCallBudget(limits.acquisition_timeout_s)
        result = await active.run(self.resolver.resolve(source, scope=scope, limits=limits,
            budget=ActiveCallBudget(active.remaining)))
        self._check()
        return result


def _caller(scope: RecordScope) -> ToolExecutionContext:
    context = current_tool_context()
    if (context is None or not context.task_id or not scope.profile_id or not scope.session_id
            or context.session_id != scope.session_id or workspace_id_for_path(context.workspace_root) != scope.workspace_id):
        raise MediaSourceError("missing_ownership", "Media learning requires its active owning workspace/session", category="privacy")
    return context


async def _approve(context: ToolExecutionContext, action: ActionDescriptor) -> None:
    evaluate = getattr(context.orchestrator, "evaluate", None)
    if not callable(evaluate):
        raise MediaSourceError("approval_unavailable", "This source needs an interactive approval route", category="security")
    try:
        result = await evaluate(action)
    except Exception:  # noqa: BLE001 - a broken gate must not permit evidence access
        raise MediaSourceError("approval_unavailable", "Source approval failed; nothing was acquired", category="security") from None
    if not getattr(result, "approved", False):
        raise MediaSourceError("approval_denied", str(getattr(result, "denial_message", "") or
                               "The user did not consent. Do not retry or use another tool."), category="security")


def _read_regular(path: Path, maximum: int) -> bytes:
    """Pin approved ancestors and reject changed, nonregular, or oversized input."""
    directory = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parts[1:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= maximum:
                raise MediaSourceError("invalid_media", "Source must be a nonempty regular file within the byte budget")
            content = handle.read(maximum + 1)
            after = os.fstat(handle.fileno())
            if (len(content) != before.st_size or len(content) > maximum or
                    (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
                raise MediaSourceError("source_changed", "Source changed while reading; retry with a stable file")
            return content
    finally:
        os.close(directory)


class LocalMediaResolver:
    async def resolve(self, source: MediaSource, *, scope: RecordScope, limits: MediaImportLimits,
                      budget: ActiveCallBudget | None = None) -> AcquiredMedia:
        context = _caller(scope)
        if source.kind != "local":
            raise MediaSourceError("unsupported_source", "Local resolver requires a file source")
        path = resolve_workspace_path(source.locator)
        sensitivity = classify_path_sensitivity(path)
        # Binary text-read refusal does not prohibit declared video decoding.
        if not sensitivity.readable and sensitivity.category != "binary_file":
            raise MediaSourceError("source_blocked", "This path is not permitted as media input", category="security")
        refusal = await require_workspace_access(path, operation="learn_from_media")
        if refusal:
            raise MediaSourceError("source_blocked", str(refusal["error"]), category="security")
        if sensitivity.requires_approval:
            await _approve(context, ActionDescriptor(
                kind=ActionKind.FILE_READ.value, effect=ActionEffect.READ.value,
                summary="Read selected sensitive media", detail="Read one bounded local media input; no retention or model transfer is authorized.",
                resource=str(path), session_id=scope.session_id, turn_id=context.task_id,
                metadata={"sensitivity_category": sensitivity.category, "tool": "learn_from_media"},
            ))
        try:
            active = budget or ActiveCallBudget(limits.acquisition_timeout_s)
            content = await active.run(asyncio.to_thread(_read_regular, path, limits.max_bytes))
        except TimeoutError:
            raise MediaSourceError("source_timeout", "Local source acquisition exceeded its budget", category="retrieval") from None
        except OSError:
            raise MediaSourceError("source_unavailable", "Source is missing, inaccessible, or changed; provide a stable readable file", category="retrieval") from None
        return AcquiredMedia(scope, "local", hashlib.sha256(content).hexdigest(), "application/octet-stream", content,
                             (AcquisitionFact("<local-media>", "", "local", time.time()),), source.interval)


class _PageMedia(HTMLParser):
    """Bounded standard declarative references; never scripts, crawling or embeds."""

    def __init__(self, maximum: int) -> None:
        super().__init__(convert_charrefs=True)
        self.maximum = maximum
        self.groups: list[list[tuple[str, str]]] = []
        self.current: int | None = None
        self.metadata: list[tuple[str, str]] = []
        self.count = 0

    def _add(self, group: list[tuple[str, str]], locator: str, mime: str = "") -> None:
        if not locator:
            return
        self.count += 1
        if self.count > self.maximum:
            raise MediaSourceError("source_budget", "Page exposes too many media references; provide a direct video URL")
        group.append((locator, mime.lower().split(";")[0]))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "video":
            self.groups.append([])
            self.current = len(self.groups) - 1
            self._add(self.groups[self.current], values.get("src") or "", values.get("type") or "")
        elif tag == "source" and self.current is not None:
            self._add(self.groups[self.current], values.get("src") or "", values.get("type") or "")
        elif tag == "meta" and (values.get("property") or values.get("name") or "").lower() in ("og:video", "og:video:url", "og:video:secure_url", "twitter:player:stream"):
            self._add(self.metadata, values.get("content") or "")

    def handle_endtag(self, tag: str) -> None:
        if tag == "video":
            self.current = None


class HttpMediaResolver:
    def __init__(self, settings: Any, *, transport: WebTransport | None = None,
                 supported_mimes: tuple[str, ...] = ("video/mp4", "video/webm")) -> None:
        self.settings = settings
        self.transport = transport
        self.supported_mimes = supported_mimes

    async def _fetch(self, locator: str, context: ToolExecutionContext, limits: MediaImportLimits,
                     budget: ActiveCallBudget) -> FetchTrace:
        async def gate(target: Any) -> dict[str, Any] | None:
            if (target.is_internal or target.has_credentials) and not callable(getattr(context.orchestrator, "evaluate", None)):
                return {"ok": False, "error": "Sensitive source needs the caller's interactive approval route", "error_type": "blocked_target"}
            return await _gate_target(target, self.settings, url=redacted_locator(locator), gate=context.orchestrator)
        chain = (self.transport,) if self.transport else transports_for(str(getattr(self.settings, "web_transport", "auto")))
        available = next((item for item in chain if item.available()), None)
        if available is None:
            raise MediaSourceError("transport_unavailable", "No configured HTTP transport is available; provide a local video", category="retrieval")
        try:
            trace = await governed_fetch(FetchRequest(locator, limits.acquisition_timeout_s, limits.max_bytes,
                                         str(getattr(self.settings, "web_user_agent", "") or DEFAULT_USER_AGENT), True),
                                         self.settings, transport=available, gate_target=gate, budget=budget)
        except FetchAccessError as exc:
            code = str(exc.payload.get("error_type", "source_unavailable"))
            code = "source_truncated" if code == "too_large" else code
            message = str(exc.payload["error"]) if code == "blocked_target" else f"Source acquisition failed ({code}); provide a supported direct URL or local video"
            raise MediaSourceError(code, message, category="security" if code == "blocked_target" else "retrieval") from None
        outcome = trace.outcome
        if outcome.truncated or len(outcome.body) > limits.max_bytes:
            raise MediaSourceError("source_truncated", "Partial or oversized downloads cannot be analyzed", category="retrieval")
        if outcome.status != 200 or not outcome.body:
            raise MediaSourceError("source_unavailable", f"Source returned HTTP {outcome.status}; login, DRM and partial responses are unsupported", category="retrieval")
        return trace

    def _select_url(self, trace: FetchTrace, source: MediaSource, limits: MediaImportLimits) -> str:
        if len(trace.outcome.body) > limits.max_page_bytes:
            raise MediaSourceError("source_budget", "Page exceeds the bounded media-reference budget; provide a direct video URL")
        parser = _PageMedia(limits.max_media_refs)
        parser.feed(trace.outcome.body.decode("utf-8", errors="replace"))
        groups = [group for group in parser.groups if group]
        if not groups and parser.metadata:
            groups = [parser.metadata]
        if not groups:
            raise MediaSourceError("unsupported_source", "No declarative video found; JavaScript, login, DRM and manifests require a configured adapter or direct video")
        # Only identical declared target sets establish duplicate references.
        # Keep original indices for explicit selection; titles and thumbnails
        # cannot establish equivalence, and this does not fetch another target.
        distinct: dict[frozenset[str], int] = {}
        try:
            for position, group in enumerate(groups):
                targets = frozenset(urljoin(trace.outcome.final_url, url) for url, _ in group)
                distinct.setdefault(targets, position)
        except ValueError:
            raise MediaSourceError("invalid_source", "Page contains a malformed media reference; provide a supported direct video URL") from None
        index = source.video_index
        if len(distinct) > 1 and index is None:
            raise MediaSourceError("source_ambiguous", "Page exposes different videos; select video_index or a direct URL",
                                   choices=tuple(f"video_index={i}" for i in distinct.values()))
        if index is not None and index >= len(groups):
            raise MediaSourceError("invalid_source", "Selected video_index does not exist on this page")
        selected = next((url for url, mime in groups[index or 0] if mime in self.supported_mimes or not mime), None)
        if selected is None:
            raise MediaSourceError("unsupported_source", "No declared format is supported by the configured decoder/model")
        return urljoin(trace.outcome.final_url, selected)

    async def resolve(self, source: MediaSource, *, scope: RecordScope, limits: MediaImportLimits,
                      budget: ActiveCallBudget | None = None) -> AcquiredMedia:
        context = _caller(scope)
        if source.kind != "http":
            raise MediaSourceError("unsupported_source", "HTTP resolver requires an HTTP(S) source")
        budget = budget or ActiveCallBudget(limits.acquisition_timeout_s)
        try:
            trace = await self._fetch(source.locator, context, limits, budget)
            traces = [trace]
            if trace.outcome.content_type.split(";")[0].lower() in ("text/html", "application/xhtml+xml"):
                selected = self._select_url(trace, source, limits)
                remaining = limits.max_bytes - trace.received_bytes
                if remaining <= 0:
                    raise MediaSourceError("source_budget", "Page acquisition exhausted the source byte budget; provide a direct video URL")
                trace = await self._fetch(selected, context, replace(limits, max_bytes=remaining), budget)
                traces.append(trace)
            mime = trace.outcome.content_type.split(";")[0].lower()
            if mime not in (*self.supported_mimes, "application/octet-stream", "binary/octet-stream", ""):
                raise MediaSourceError("unsupported_source", "Response is not a supported media container; provide a direct supported video")
        except TimeoutError:
            raise MediaSourceError("source_timeout", "Media acquisition exceeded its active-work deadline", category="retrieval") from None
        facts = tuple(AcquisitionFact(redacted_locator(target.url), target.origin, target.category, time.time())
                      for item in traces for target in item.targets)
        content = trace.outcome.body
        return AcquiredMedia(scope, "http", hashlib.sha256(content).hexdigest(), mime, content, facts, source.interval,
                             acquisition_bytes=sum(item.received_bytes for item in traces))
