# Copyright (c) Alibaba, Inc. and its affiliates.
"""Neutral voice-turn values; recognition evidence is not execution authority."""
from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable, Iterator

from leapflow.domain.events import RecordScope

VOICE_UTTERANCE_KINDS = frozenset({"speech", "non_speech_vocal", "noise", "silence_or_unintelligible"})
VOICE_IGNORE_LABELS = {
    "non_speech_vocal": "non-speech vocal sound",
    "noise": "background noise",
    "silence_or_unintelligible": "silence or unintelligible audio",
    "empty": "empty transcript",
}


@dataclass(frozen=True)
class VoiceTranscript:
    """Specialist perception; recognition fields are evidence, not execution authority."""

    text: str
    utterance_id: str
    revision: int
    input_epoch: int
    action_epoch: int
    scope: RecordScope
    service_id: str = ""
    generation: int = 0
    attempt_id: str = ""
    language: str = ""
    utterance_kind: str = "speech"
    speech_present: bool = True
    addressed_to_assistant: bool = True
    confidence: float | None = None

    def __post_init__(self) -> None:
        if self.utterance_kind not in VOICE_UTTERANCE_KINDS:
            raise ValueError(f"Unsupported voice utterance kind: {self.utterance_kind!r}")
        if type(self.speech_present) is not bool or type(self.addressed_to_assistant) is not bool:
            raise TypeError("Voice perception flags must be boolean")
        if self.confidence is not None and (
                isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float))
                or not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0):
            raise ValueError("Voice transcription confidence must be between 0 and 1")

    @property
    def admission_refusal(self) -> str:
        """Return the typed reason this input must not start a semantic turn."""
        if self.utterance_kind != "speech":
            return self.utterance_kind
        if not self.speech_present:
            return "silence_or_unintelligible"
        if not any(character.isalnum() for character in self.text):
            return "empty"
        return ""

    @property
    def admissible(self) -> bool:
        return not self.admission_refusal


@dataclass(frozen=True)
class VoiceBinding:
    transcript: VoiceTranscript
    current: Callable[[], bool]


_voice: ContextVar[VoiceBinding | None] = ContextVar("admitted_voice_turn", default=None)


@contextmanager
def bind_voice(transcript: VoiceTranscript, *, current: Callable[[], bool]) -> Iterator[None]:
    """Bind only the owning request; no shared provider or session mutation."""
    token = _voice.set(VoiceBinding(transcript, current))
    try:
        yield
    finally:
        _voice.reset(token)


def current_voice(scope: RecordScope | None = None) -> VoiceBinding | None:
    binding = _voice.get()
    return binding if binding is not None and (scope is None or binding.transcript.scope == scope) else None

# Persisted in session history, working memory, chat events, and the Task
# Contract for spoken turns whose audio is request-local. It must never read
# as an instruction to the model; the current turn carries the actual audio.
VOICE_TURN_MARKER = "[voice message]"
