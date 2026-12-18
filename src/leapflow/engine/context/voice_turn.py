# Copyright (c) Alibaba, Inc. and its affiliates.
"""Request-local voice turn assembly for conversational primary models.

A spoken turn is admitted as ``input_audio`` content that belongs in the
current user message itself, without a text placeholder or a second
observation message. These helpers keep that merge independent of prompt
compression, PCD disclosure, and provider cache strategy.
"""
from __future__ import annotations

from typing import Any, Iterable

from leapflow.domain.voice_turn import VOICE_TURN_MARKER

# Volatile guidance for a bound conversational (voice) primary. It stays
# outside the stable system prefix so the template remains byte-stable.
VOICE_REPLY_GUIDANCE = (
    "Voice reply mode: the latest user message is the user's spoken request. "
    "Listen to the audio and answer what was actually asked, in the language the user spoke "
    "unless they ask to switch languages. Do not transcribe the audio, describe the task, "
    "or reply with a fixed self-introduction; answer identity, capability, and hardware "
    "questions directly and truthfully based on your offered tools. Reply in one to three "
    "short, plain sentences with no Markdown, headings, lists, code fences, or emoji. "
    "Call tools only when they are actually needed."
)


def partition_observation_inputs(
    inputs: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate request-local voice-turn inputs from ordinary observations."""
    voice: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    for message in inputs:
        (voice if message.get("_voice_turn") else observations).append(message)
    return voice, observations


def merge_voice_turn_messages(
    messages: list[dict[str, Any]],
    voice_inputs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Replace the current user turn with admitted spoken content parts.

    The persisted marker is not a model instruction; the merged audio parts
    carry the actual request. A later continuation prompt is never replaced
    because the marker (or an already-merged turn) is matched first.
    """
    if not voice_inputs:
        return messages
    parts: list[dict[str, Any]] = []
    for message in voice_inputs:
        content = message.get("content")
        if isinstance(content, list):
            parts.extend(content)
        elif content:
            parts.append({"type": "text", "text": str(content)})
    merged = list(messages)
    target: int | None = None
    for index in range(len(merged) - 1, -1, -1):
        message = merged[index]
        if message.get("role") == "user" and (
            message.get("content") == VOICE_TURN_MARKER or message.get("_voice_turn")
        ):
            target = index
            break
    if target is None:
        for index in range(len(merged) - 1, -1, -1):
            message = merged[index]
            if message.get("role") == "user" and not isinstance(message.get("content"), list):
                target = index
                break
    turn = {
        "role": "user",
        "content": parts,
        "_volatile_context": True,
        "_voice_turn": True,
    }
    if target is None:
        return [*merged, turn]
    merged[target] = turn
    return merged
