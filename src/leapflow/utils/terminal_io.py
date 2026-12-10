# Copyright (c) Alibaba, Inc. and its affiliates.
"""Terminal-based IOProvider for interactive CLI confirmation."""

from __future__ import annotations

import asyncio
import sys

from leapflow.domain.skill_types import UserObservationRequest, UserObservationResponse


class TerminalIOProvider:
    """IOProvider implementation using stdin/stdout for CLI interaction.

    Implements the IOProvider protocol defined in confirmation.py,
    enabling CONFIRM and STEP level confirmations in terminal sessions.
    """

    async def prompt(self, message: str) -> str:
        """Display message and read user input asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: input(message).strip()
        )

    async def display(self, message: str) -> None:
        """Display a message to the user."""
        print(message, flush=True)

    async def observe_outcome(self, request: UserObservationRequest) -> UserObservationResponse:
        """Ask for an actual condition/subject; unattended runs stay unknown."""
        status = "unknown"
        subject = request.subject
        if sys.stdin.isatty():
            await self.display(f"Task observation (not approval): {request.condition}")
            try:
                answer = await self.prompt("Observed result [satisfied/violated/unknown]: ")
                if answer in ("satisfied", "violated"):
                    status = answer
                    if not subject:
                        subject = await self.prompt("Identify the actual subject/object and target: ")
                    if not subject.strip() or len(subject) > 4096:
                        status, subject = "unknown", request.subject
            except (EOFError, KeyboardInterrupt):
                status = "unknown"
        return UserObservationResponse(request.request_id, request.invocation.invocation_id,
            request.invocation.scope, request.condition, subject, status)
