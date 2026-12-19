# Copyright (c) Alibaba, Inc. and its affiliates.
"""Neutral persisted marker for admitted voice turns without a transcript."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable, Iterator

from leapflow.domain.events import RecordScope


@dataclass(frozen=True)
class VoiceTranscript:
    """Admitted spoken input; recognition provenance is not execution authority."""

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
