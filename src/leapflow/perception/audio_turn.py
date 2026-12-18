# Copyright (c) Alibaba, Inc. and its affiliates.
"""Bounded sample-timed VAD boundaries; no transcript or intent heuristics."""
from __future__ import annotations

from collections import deque
import math

from leapflow.domain.media_stream import MediaStreamConfig


class AudioTurnGate:
    """Keep only short preroll while idle; return admitted speech to its owner."""

    def __init__(self, config: MediaStreamConfig) -> None:
        self._start_frames = math.ceil(config.vad_start_s * 100)
        self._end_frames = math.ceil(config.vad_silence_s * 100)
        self._preroll: deque[bytes] = deque(maxlen=max(
            self._start_frames, math.ceil(config.vad_preroll_s * 100)))
        self._voiced = self._silent = 0
        self.active = False

    def feed(self, pcm: bytes, voiced: bool) -> tuple[bool, tuple[bytes, ...], bool]:
        """Input is one normalized 10-ms frame; output never owns an entire turn."""
        if not self.active:
            self._preroll.append(pcm)
            self._voiced = self._voiced + 1 if voiced else 0
            if self._voiced < self._start_frames:
                return False, (), False
            self.active = True
            frames = tuple(self._preroll)
            self._preroll.clear()
            return True, frames, False
        self._silent = 0 if voiced else self._silent + 1
        ended = self._silent >= self._end_frames
        if ended:
            self.reset()
        return False, (pcm,), ended

    def reset(self) -> None:
        self._preroll.clear()
        self._voiced = self._silent = 0
        self.active = False

    def status(self) -> dict[str, object]:
        return {"speech_active": self.active, "preroll_bytes": sum(map(len, self._preroll)),
                "onset_frames": self._voiced, "silence_frames": self._silent}
