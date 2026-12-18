# Copyright (c) Alibaba, Inc. and its affiliates.
"""Token cost of one ``input_audio`` content part, estimated from duration.

An admitted speech utterance arrives base64-encoded, and counting the encoded
string as text inflated a one-second prompt by tens of thousands of tokens --
enough to trip the context-critical gate on the first conversational turn. The
provider bills audio by duration, not by wire size, so the estimate reads the
WAV header from a small base64 prefix and derives seconds from the data chunk.
Unknown or malformed audio keeps a bounded flat estimate; the encoded payload
length is never treated as prompt text.
"""

from __future__ import annotations

import base64
import binascii
import math
import struct
from typing import Any, Optional

DEFAULT_AUDIO_TOKENS = 256
_AUDIO_TOKENS_PER_SECOND = 25
_AUDIO_FRAME_OVERHEAD_TOKENS = 16
_MIN_AUDIO_TOKENS = 32
_MAX_AUDIO_TOKENS = 4096
_HEADER_B64_CHARS = 512
_AUDIO_PART_TYPES = frozenset({"input_audio"})


def audio_part_tokens(part: Any) -> int:
    """Estimated prompt tokens of one ``input_audio``-style content part."""
    slot = _slot(part)
    if slot is None:
        return DEFAULT_AUDIO_TOKENS
    encoded = slot.get("data")
    if not isinstance(encoded, str) or not encoded:
        return 0
    decoded_bytes = _decoded_size(encoded)
    header = _decode_prefix(encoded)
    duration = _wav_duration(header, decoded_bytes) if header else None
    if duration is None:
        return DEFAULT_AUDIO_TOKENS
    tokens = math.ceil(duration * _AUDIO_TOKENS_PER_SECOND) + _AUDIO_FRAME_OVERHEAD_TOKENS
    return max(_MIN_AUDIO_TOKENS, min(_MAX_AUDIO_TOKENS, tokens))


def _slot(part: Any) -> Optional[dict[str, Any]]:
    if not isinstance(part, dict) or part.get("type") not in _AUDIO_PART_TYPES:
        return None
    slot = part.get("input_audio")
    return slot if isinstance(slot, dict) else None


def _decoded_size(encoded: str) -> int:
    padding = encoded[-2:].count("=")
    return max(0, len(encoded) * 3 // 4 - padding)


def _decode_prefix(encoded: str) -> bytes:
    prefix = encoded[:_HEADER_B64_CHARS]
    prefix += "=" * (-len(prefix) % 4)
    try:
        return base64.b64decode(prefix, validate=False)
    except (binascii.Error, ValueError):
        return b""


def _wav_duration(header: bytes, decoded_bytes: int) -> Optional[float]:
    if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        return None
    byte_rate = 0
    offset = 12
    while offset + 8 <= len(header):
        chunk_id = header[offset:offset + 4]
        size = struct.unpack_from("<I", header, offset + 4)[0]
        body = offset + 8
        if chunk_id == b"fmt " and len(header) >= body + 16:
            _audio_format, _channels, _rate, byte_rate = struct.unpack_from("<HHII", header, body)
        if chunk_id == b"data" and byte_rate > 0:
            available = min(size, max(0, decoded_bytes - body))
            if available <= 0:
                return None
            return available / byte_rate
        offset = body + size + (size % 2)
    return None
