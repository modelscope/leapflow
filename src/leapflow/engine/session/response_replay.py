# Copyright (c) Alibaba, Inc. and its affiliates.
"""Frame-owned provider response replay, independent of visible answer rendering."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Callable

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

    def callback(self) -> Callable[[ProviderReplay | None], None]:
        """Bind the original frame so delayed completion cannot affect another turn."""
        owner = self._engine._active_frame
        def accept(replay: ProviderReplay | None) -> None:
            if self._engine._active_frame is owner:
                self.capture(replay)
        return accept

    @staticmethod
    def stored_message(row: Any) -> dict[str, Any]:
        """Restore canonical wire history, not the public transcript projection."""
        metadata = row.metadata or {}
        message = {"role": row.role, "content": row.content, "_source_message_id": row.message_id}
        if REPLAY_KEY in metadata:
            message[REPLAY_KEY] = metadata[REPLAY_KEY]
        if row.tool_calls_json:
            message["tool_calls"] = json.loads(row.tool_calls_json)
        if row.tool_call_id:
            message["tool_call_id"] = row.tool_call_id
        if row.role == "tool" and row.tool_name:
            message["name"] = row.tool_name
        if metadata.get("pinned_evidence"):
            message["_pinned_evidence"] = True
        for key in ("_compressed_summary", "source_message_ids"):
            if key in metadata:
                message[key if key.startswith("_") else "_" + key] = metadata[key]
        if metadata.get("turn_id"):
            message["_turn_id"] = metadata["turn_id"]
        if metadata.get("message_kind"):
            message["_message_kind"] = metadata["message_kind"]
        return message

    def message(self, content: str, *, consume: bool = False) -> dict[str, Any]:
        frame = self._engine._active_frame
        replay = frame.metadata.get(REPLAY_KEY) if frame is not None else None
        result = attach_replay({"role": "assistant", "content": content}, replay)
        if consume:
            self.capture(None)
        return result
