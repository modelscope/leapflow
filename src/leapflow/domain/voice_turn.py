# Copyright (c) Alibaba, Inc. and its affiliates.
"""Neutral persisted marker for admitted voice turns without a transcript."""
from __future__ import annotations

# Persisted in session history, working memory, chat events, and the Task
# Contract for spoken turns whose audio is request-local. It must never read
# as an instruction to the model; the current turn carries the actual audio.
VOICE_TURN_MARKER = "[voice message]"
