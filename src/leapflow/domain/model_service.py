# Copyright (c) Alibaba, Inc. and its affiliates.
"""Immutable service configuration values, safe during Settings bootstrap."""
from __future__ import annotations

import json
import math
import re
import string
from pathlib import PurePosixPath
from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class ServiceLimits:
    deadline_s: float = 5.0
    attempts: int = 1
    max_inflight: int = 1
    max_queue: int = 0
    max_request_bytes: int = 8388608
    max_response_bytes: int = 2097152
    max_output_tokens: int = 1024


@dataclass(frozen=True)
class ModelStreamLimits:
    """Declared lifetime and operation budgets for stateful services."""

    max_duration_s: float = 600.0
    operation_timeout_s: float = 5.0
    max_input_bytes: int = 32 * 1024 * 1024
    max_output_bytes: int = 8 * 1024 * 1024
    max_inflight: int = 2
    max_usage_tokens: int = 100000

    def __post_init__(self) -> None:
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) or v <= 0
               for v in (self.max_duration_s, self.operation_timeout_s)):
            raise ValueError("stream deadlines must be positive and finite")
        if any(type(v) is not int or v <= 0 for v in (
            self.max_input_bytes, self.max_output_bytes, self.max_inflight, self.max_usage_tokens,
        )):
            raise ValueError("stream resource budgets must be positive integers")


@dataclass(frozen=True)
class ServiceMedia:
    """Declared per-request media capacity by kind; defaults keep image-only services unchanged."""

    max_images: int = 16
    max_videos: int = 0

    def __post_init__(self) -> None:
        for value, maximum in ((self.max_images, 16), (self.max_videos, 4)):
            if type(value) is not int or not 0 <= value <= maximum:
                raise ValueError("Service media capacity is outside the admitted bounds")

    def capacity(self, kind: str) -> int:
        return {"image": self.max_images, "video": self.max_videos}.get(kind, 0)

    def to_dict(self) -> dict[str, int]:
        return {"max_images": self.max_images, "max_videos": self.max_videos}


@dataclass(frozen=True)
class PrimaryModelBinding:
    """Secret-free configuration shared by all tasks of a primary-model operation."""

    provider: str
    base_url: str
    model: str
    wire_profile: str
    processing_location: str
    vision_mode: str
    context_length: int
    max_output_tokens: int
    tokens_per_image: int


@dataclass(frozen=True)
class ModelArtifactSpec:
    """Explicit immutable hub snapshot selection; never a moving branch or glob."""

    source: str
    repository: str
    revision: str
    required_files: tuple[str, ...]
    model_file: str
    projector_file: str = ""
    auth_ref: str = ""
    max_workers: int = 4
    max_bytes: int = 16 * 1024 * 1024 * 1024
    download_timeout_s: float = 3600.0

    def __post_init__(self) -> None:
        if self.source not in {"huggingface", "modelscope"}:
            raise ValueError("artifact.source must be huggingface or modelscope")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", self.repository):
            raise ValueError("artifact.repository must be an owner/repository identity")
        if not re.fullmatch(r"[a-fA-F0-9]{40}|[a-fA-F0-9]{64}", self.revision):
            raise ValueError("artifact.revision must be an explicit immutable commit digest")
        if not isinstance(self.required_files, tuple) or not 1 <= len(self.required_files) <= 32:
            raise ValueError("artifact.required_files must select 1-32 exact files")
        if len(set(self.required_files)) != len(self.required_files):
            raise ValueError("artifact.required_files must be unique")
        for name in self.required_files:
            if (not isinstance(name, str) or not name or len(name) > 512
                    or PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts
                    or any(c in name for c in "\\*?[]\x00") or str(PurePosixPath(name)) != name
                    or any(part.startswith(".") for part in PurePosixPath(name).parts)
                    or name == "manifest.json"):
                raise ValueError("artifact file names must be exact relative repository paths")
        if self.model_file not in self.required_files or self.projector_file and self.projector_file not in self.required_files:
            raise ValueError("model and projector must be selected required files")
        if type(self.max_workers) is not int or not 1 <= self.max_workers <= 32:
            raise ValueError("artifact.max_workers must be 1-32")
        if type(self.max_bytes) is not int or self.max_bytes <= 0:
            raise ValueError("artifact.max_bytes must be positive")
        if (isinstance(self.download_timeout_s, bool) or not isinstance(self.download_timeout_s, (float, int))
                or not math.isfinite(self.download_timeout_s) or self.download_timeout_s <= 0):
            raise ValueError("artifact.download_timeout_s must be positive and finite")
        if self.auth_ref and not re.fullmatch(r"secret://(?:profile|global)/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", self.auth_ref):
            raise ValueError("artifact.auth_ref must name a vault entry")


_RUNTIME_PLACEHOLDERS = frozenset({
    "artifact_dir", "context_size", "executable", "gpu_layers", "host",
    "model", "model_path", "port", "projector_path", "source_revision", "working_directory",
})


@dataclass(frozen=True)
class OwnedModelRuntimeSpec:
    """Locally installed, digest-pinned executable. Preparation never installs it.

    `llama.cpp` keeps its built-in server command line. Any other engine is an
    OpenAI-compatible launcher whose explicit `arguments` are expanded from the
    declared artifact/endpoint placeholders, so expert backends stay data, not code.
    """

    engine: str
    executable: str
    executable_sha256: str
    source_revision: str
    context_size: int = 32768
    gpu_layers: int = 99
    startup_timeout_s: float = 120.0
    stop_timeout_s: float = 10.0
    minimum_build: int = 11960
    arguments: tuple[str, ...] = ()
    working_directory: str = ""

    def __post_init__(self) -> None:
        if (not isinstance(self.engine, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,31}", self.engine)
                or not isinstance(self.executable, str)
                or not self.executable.startswith("/") or "\x00" in self.executable):
            raise ValueError("runtime requires a bounded engine identifier and an absolute installed executable")
        if not re.fullmatch(r"[a-fA-F0-9]{64}", self.executable_sha256):
            raise ValueError("runtime.executable_sha256 must be a SHA-256 digest")
        if not re.fullmatch(r"[a-fA-F0-9]{40}", self.source_revision):
            raise ValueError("runtime.source_revision must pin the actual runtime source")
        if type(self.context_size) is not int or self.context_size <= 0 or type(self.gpu_layers) is not int or self.gpu_layers < 0:
            raise ValueError("runtime context and GPU budgets are invalid")
        if type(self.minimum_build) is not int or self.minimum_build <= 0:
            raise ValueError("runtime.minimum_build must be positive")
        for value in (self.startup_timeout_s, self.stop_timeout_s):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("runtime deadlines must be positive and finite")
        if not isinstance(self.arguments, tuple) or len(self.arguments) > 64:
            raise ValueError("runtime.arguments must be a tuple of up to 64 launch arguments")
        for argument in self.arguments:
            if not isinstance(argument, str) or "\x00" in argument or len(argument) > 4096:
                raise ValueError("runtime.arguments must be bounded argument strings")
            for _, field_name, format_spec, conversion in string.Formatter().parse(argument):
                if field_name is not None and (field_name not in _RUNTIME_PLACEHOLDERS or format_spec or conversion):
                    raise ValueError("runtime.arguments may only reference declared placeholder names")
        if self.engine != "llama.cpp" and not self.arguments:
            raise ValueError("non-llama.cpp runtimes require explicit launch arguments")
        if (not isinstance(self.working_directory, str) or "\x00" in self.working_directory
                or self.working_directory and not self.working_directory.startswith("/")):
            raise ValueError("runtime.working_directory must be an absolute path or empty")

    def expand_arguments(self, values: Mapping[str, str]) -> tuple[str, ...]:
        """Substitute the declared placeholder set into the launch argument vector."""
        if set(values) - _RUNTIME_PLACEHOLDERS:
            raise ValueError("runtime placeholder values must use the declared names")
        return tuple(argument.format(**values) for argument in self.arguments)


@dataclass(frozen=True)
class ConversationCapabilities:
    """Explicit endpoint capabilities, not inferred from a model's name."""

    audio_input: bool = False
    image_input: bool = False
    tool_output: bool = False
    thinking: bool = False
    context_length: int = 32768
    audio_output: bool = False
    audio_voice: str = ""
    audio_output_mode: str = "chat"
    audio_language: str = ""

    def __post_init__(self) -> None:
        if any(type(value) is not bool for value in (
            self.audio_input, self.image_input, self.tool_output, self.thinking, self.audio_output,
        )):
            raise ValueError("conversation capabilities must be booleans")
        if type(self.context_length) is not int or self.context_length <= 0:
            raise ValueError("conversation context_length must be a positive token budget")
        if (not isinstance(self.audio_voice, str) or len(self.audio_voice) > 128
                or self.audio_output and not self.audio_voice.strip()
                or any(ord(character) < 32 for character in self.audio_voice)):
            raise ValueError("native conversational audio requires a bounded declared voice")
        if (not isinstance(self.audio_output_mode, str) or self.audio_output_mode not in {"chat", "speech"}
                or self.audio_output_mode == "speech" and not self.audio_output):
            raise ValueError("audio_output_mode requires chat, or explicit same-model speech output")
        if (not isinstance(self.audio_language, str) or self.audio_language and (
                len(self.audio_language) != 2 or not all("a" <= character <= "z" for character in self.audio_language)
                or self.audio_output_mode != "speech")):
            raise ValueError("audio_language requires a lowercase ISO 639-1 code and explicit speech rendering")


@dataclass(frozen=True)
class ModelMediaEndpointSpec:
    """Explicit session-bound media bind/connect within the existing model owner."""

    mode: str
    url: str
    max_sessions: int = 2
    max_duration_s: float = 600.0

    def __post_init__(self) -> None:
        from urllib.parse import urlsplit

        if self.mode not in {"serve", "connect"} or not isinstance(self.url, str):
            raise ValueError("media_endpoint requires serve/connect and an explicit URL")
        parts = urlsplit(self.url)
        if (parts.scheme not in {"http", "https"} or not parts.hostname
                or parts.username or parts.password or parts.query or parts.fragment
                or parts.path not in {"", "/"} or not parts.port):
            raise ValueError("media_endpoint.url requires an HTTP(S) origin with an explicit port")
        if self.mode == "serve" and parts.scheme != "http":
            raise ValueError("Owned media binds use HTTP on a protected network or behind TLS termination")
        if type(self.max_sessions) is not int or self.max_sessions <= 0:
            raise ValueError("media_endpoint.max_sessions must be positive")
        if (type(self.max_duration_s) not in (int, float)
                or not math.isfinite(self.max_duration_s) or self.max_duration_s <= 0):
            raise ValueError("media_endpoint.max_duration_s must be positive and finite")


@dataclass(frozen=True)
class ServiceSpec:
    service_id: str
    provider: str
    base_url: str
    model: str
    task: str
    codec: str = "json.v1"
    output: str = "json_text"
    auth_ref: str = ""
    processing_location: str = "unknown"
    allow_remote: bool = False
    identity_mode: str = "unverified"
    limits: ServiceLimits = field(default_factory=ServiceLimits)
    declaration_json: str = "{}"
    enabled: bool = True
    media: ServiceMedia = field(default_factory=ServiceMedia)
    stream: ModelStreamLimits | None = None
    artifact: ModelArtifactSpec | None = None
    runtime: OwnedModelRuntimeSpec | None = None
    conversation: ConversationCapabilities | None = None
    media_endpoint: ModelMediaEndpointSpec | None = None

    def declaration(self) -> dict[str, Any]:
        """Return a detached, secret-reference-only declaration."""
        return {**json.loads(self.declaration_json), "media": self.media.to_dict()}
