# Copyright (c) Alibaba, Inc. and its affiliates.
"""Cross-platform process-group termination.

POSIX process groups and Windows job objects play the same role: a
membership inherited by child processes, so the whole tree spawned behind
a shell can be terminated at once. Killing only the direct child leaves
its descendants running as orphans.

Usage::

    group = ProcessGroup()
    proc = subprocess.Popen(cmd, start_new_session=True)  # POSIX makes it a group leader
    group.attach(proc.pid)
    ...
    group.terminate(signal.SIGTERM)

On POSIX ``attach`` records the target's process group and ``terminate``
signals every member. On Windows ``attach`` assigns the process to a job
object (descendants inherit membership automatically) and ``terminate``
kills every member; there is no graceful equivalent there, so the signal
argument is accepted for API parity only.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import sys
from typing import Any

logger = logging.getLogger(__name__)


async def create_owned_process(*args: str, **kwargs: Any) -> asyncio.subprocess.Process:
    """Reap an acquired child even if cancellation lands before spawn returns.

    Shielding acquisition alone is insufficient: a cancelled caller would lose the
    eventual process handle. The cleanup task owns that handle through final exit.
    """
    acquisition = asyncio.create_task(asyncio.create_subprocess_exec(*args, **kwargs))
    try:
        return await asyncio.shield(acquisition)
    except asyncio.CancelledError:
        async def cleanup() -> None:
            try:
                process = await acquisition
            except OSError:
                return
            await reap_owned_process(process)

        pending = asyncio.create_task(cleanup())
        while not pending.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(pending)
        pending.result()
        raise


async def reap_owned_process(process: asyncio.subprocess.Process, *readers: asyncio.Task[Any]) -> None:
    """Drain exact child/readers before propagating even repeated caller cancellation."""
    async def cleanup() -> None:
        for reader in readers:
            reader.cancel()
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
        await asyncio.gather(*readers, return_exceptions=True)
        await process.wait()

    pending = asyncio.create_task(cleanup())
    cancelled: asyncio.CancelledError | None = None
    while not pending.done():
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError as exc:
            cancelled = exc
    pending.result()
    if cancelled is not None:
        raise cancelled


async def read_bounded_pipe(reader: asyncio.StreamReader, limit: int) -> bytes:
    """Read through EOF or one byte beyond the limit, never a partial pipe read."""
    try:
        await reader.readexactly(limit + 1)
    except asyncio.IncompleteReadError as exc:
        return exc.partial
    raise BufferError("Process output exceeds its byte bound")


if sys.platform == "win32":
    import ctypes

    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_TERMINATE = 0x0001

    class ProcessGroup:
        """Process group backed by a Windows job object."""

        def __init__(self) -> None:
            self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            self._handle = self._kernel32.CreateJobObjectW(None, None)
            self._attached = False
            if not self._handle:
                raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")

        def attach(self, pid: int) -> bool:
            """Assign a process to the job; its descendants inherit membership."""
            kernel32 = self._kernel32
            proc = kernel32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
            if not proc:
                logger.debug("process group: cannot open pid=%s", pid)
                return False
            try:
                ok = bool(kernel32.AssignProcessToJobObject(self._handle, proc))
                self._attached = self._attached or ok
                return ok
            finally:
                kernel32.CloseHandle(proc)

        def terminate(self, sig: int = signal.SIGTERM) -> bool:
            """Terminate every job member (always forced on Windows)."""
            if not self._handle or not self._attached:
                return False
            ok = bool(self._kernel32.TerminateJobObject(self._handle, 1))
            self._kernel32.CloseHandle(self._handle)
            self._handle = None
            return ok

else:

    class ProcessGroup:
        """Process group backed by the POSIX pgid (set via start_new_session)."""

        def __init__(self) -> None:
            self._pgid: int | None = None

        def attach(self, pid: int) -> bool:
            """Record the target's current process group."""
            try:
                self._pgid = os.getpgid(pid)
                return True
            except OSError:
                logger.debug("process group: cannot resolve pgid for pid=%s", pid)
                return False

        def terminate(self, sig: int = signal.SIGTERM) -> bool:
            """Signal every member of the recorded process group."""
            if self._pgid is None:
                return False
            try:
                os.killpg(self._pgid, sig)
                self._pgid = None
                return True
            except OSError:
                return False
