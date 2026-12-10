# Copyright (c) Alibaba, Inc. and its affiliates.
"""Frame-owned provider response replay, independent of visible answer rendering."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from leapflow.llm.replay import ProviderReplay, REPLAY_KEY, attach_replay

if TYPE_CHECKING:
    from leapflow.engine.engine import AgentEngine


class ResponseReplay:
    """The existing active frame owns pending transport data, never the provider."""

    def __init__(self, engine: AgentEngine) -> None:
        self._engine = engine

    def capture(self, replay: ProviderReplay | None) -> None:
        frame = self._engine._active_frame
        if frame is not None:
            if replay is None:
                frame.metadata.pop(REPLAY_KEY, None)
            else:
                frame.metadata[REPLAY_KEY] = replay

    def message(self, content: str, *, consume: bool = False) -> dict[str, Any]:
        frame = self._engine._active_frame
        replay = frame.metadata.get(REPLAY_KEY) if frame is not None else None
        result = attach_replay({"role": "assistant", "content": content}, replay)
        if consume:
            self.capture(None)
        return result
