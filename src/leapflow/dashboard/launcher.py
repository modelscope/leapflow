# Copyright (c) Alibaba, Inc. and its affiliates.
"""Dashboard launcher: token/URL/state helpers, browser open, and server spawn.

The dashboard runs as a separate view-client process (like the TUI). This module
owns the client-side concerns: a per-session access token, the localhost URL,
a small discovery state file under the profile runtime dir, opening the default
browser, and spawning the server when it is not already running. It has no web
dependency itself so it stays importable everywhere.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import time
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

from leapflow.dashboard import instances
from leapflow.dashboard.revision import board_revision
from leapflow.utils.file_lock import lock_fd, unlock_fd

logger = logging.getLogger(__name__)

_STATE_FILE = "dashboard.json"
_SERVER_LOG_FILE = "dashboard-server.log"
_SERVER_LOG_MAX_BYTES = 256 * 1024
_SERVER_LOG_TAIL_LINES = 5


def aiohttp_available() -> bool:
    """Return True when ``aiohttp`` is importable.

    ``aiohttp`` ships as a core dependency, so this only guards against a
    broken or partial install rather than an intentionally omitted extra.
    """
    import importlib.util

    return importlib.util.find_spec("aiohttp") is not None


def generate_token() -> str:
    """Return a fresh URL-safe access token for the local dashboard."""
    return secrets.token_urlsafe(32)


def state_path(settings: Any) -> Path:
    layout = getattr(settings, "profile_layout", None)
    if layout is not None:
        try:
            return layout.dashboard_state_path
        except Exception:
            pass
    return Path(settings.runtime_dir) / _STATE_FILE


def server_log_path(settings: Any) -> Path:
    """Path of the detached server's captured stdout/stderr.

    The server is spawned without a terminal, so its startup evidence (init
    logging mirrors stderr, plus any traceback before logging exists) must land
    somewhere durable; a failed start reports the tail of this file.
    """
    return state_path(settings).with_name(_SERVER_LOG_FILE)


def load_state(settings: Any) -> Optional[dict[str, Any]]:
    """Load the dashboard discovery state, or None when absent/invalid."""
    path = state_path(settings)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def write_state(settings: Any, state: dict[str, Any]) -> None:
    """Persist the dashboard discovery state under the profile runtime dir."""
    path = state_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state), encoding="utf-8")


def clear_state(settings: Any, *, pid: Optional[int] = None) -> None:
    """Best-effort removal of dashboard discovery state.

    With ``pid`` the state is removed only while it still names that process: a
    server shutting down must not erase the state its successor already published.
    """
    if pid is not None:
        state = load_state(settings)
        if state is not None and int(state.get("pid") or 0) != pid:
            return
    try:
        state_path(settings).unlink(missing_ok=True)
    except OSError:
        logger.debug("dashboard: failed to clear discovery state", exc_info=True)


def server_owner(settings: Any) -> str:
    """Identity a board server reports so ``leap board stop`` can attribute it.

    The resolved discovery-state path: unique per profile *and* per data dir, which a
    profile name alone is not (tests and sandboxes run the default profile elsewhere).
    """
    path = state_path(settings)
    try:
        return str(path.resolve())
    except OSError:
        return str(path)


def _host_for_bind(bind: str) -> str:
    return "127.0.0.1" if bind in ("", "0.0.0.0") else bind


def build_url(bind: str, port: int, token: str, path: str = "/") -> str:
    """Build a token-scoped localhost dashboard URL."""
    if not path.startswith("/"):
        path = "/" + path
    suffix = f"?token={token}" if token else ""
    return f"http://{_host_for_bind(bind)}:{port}{path}{suffix}"


def build_view_url(
    bind: str,
    port: int,
    token: str,
    *,
    template: str = "",
    device: str = "",
    channel: str = "",
    session_id: str = "",
    workspace_root: str = "",
    runtime_key: str = "",
) -> str:
    """Build a token-scoped URL that selects a board template and optional target.

    The template is the primary view dimension: the server renders the current session
    through the named template (default when omitted). ``device``/``channel`` name a
    drill-down target for the lenses that have one, and are the same parameters
    ``DashboardIntent.from_params`` reads on the other side.

    Single owner of the query contract so every entry point -- ``leap board``,
    ``/board``, a deep link printed in the TUI -- lands on the intended view. Values are
    percent-encoded because a device id is discovered rather than authored: a name with
    a space or an ampersand would otherwise truncate the query silently and open the
    wrong page.
    """
    url = build_url(bind, port, token)
    for key, value in (("template", template), ("device", device), ("channel", channel),
                       ("session_id", session_id), ("workspace_root", workspace_root),
                       ("runtime_key", runtime_key)):
        if value:
            url += f"&{key}={quote(str(value), safe='')}"
    return url


def is_port_open(host: str, port: int, timeout: float = 0.3) -> bool:
    """Return True when a TCP connect to (host, port) succeeds quickly."""
    try:
        with socket.create_connection((_host_for_bind(host), int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def _local_probe_opener() -> Any:
    """An HTTP opener for loopback probes that never routes through a proxy.

    ``urllib`` reads proxy settings from the OS (macOS ``scutil``) and from
    ``*_proxy`` environment variables, and neither macOS's default bypass list
    (``*.local``, ``169.254/16``) nor a typical rule-based local proxy exempts
    loopback: the proxy answers the probe with 502/403 while the dashboard
    server itself answers fine on a direct connection. The failure surfaces as
    "did not become ready in time" on every ``/board`` even though the spawned
    server is healthy, and each attempt spawns one more orphan server.
    """
    import urllib.request

    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def probe_token(bind: str, port: int, token: str, *, timeout: float = 0.6) -> bool:
    """Return True when the server on (bind, port) actually accepts ``token``.

    A reachable port is not enough: a stale discovery-state token (server
    restarted with a new token, port reused, or a leftover instance) would make
    the browser land on ``missing or invalid token``. This probes the real
    server so callers only ever trust a token that works.
    """
    import urllib.error

    if not token:
        return False
    try:
        with _local_probe_opener().open(  # noqa: S310 - fixed localhost URL
            build_url(bind, port, token), timeout=timeout
        ) as response:
            return 200 <= int(getattr(response, "status", 200)) < 400
    except urllib.error.HTTPError:
        return False  # 401 -> token rejected by the running server
    except OSError:
        return False


def fetch_server_info(bind: str, port: int, token: str, *, timeout: float = 0.8) -> Optional[dict[str, Any]]:
    """Fetch the running dashboard server's own build/staleness self-report.

    Best-effort: this is a diagnostic side-channel (``/board status`` and
    ``leap daemon status`` use it to warn a developer that the *separate*
    long-lived web server process has not picked up a recent source change),
    never a hard dependency — any failure (server down, wrong token, bad JSON,
    old server predating this endpoint) returns None rather than raising.
    """
    import json
    import urllib.error

    if not token:
        return None
    try:
        with _local_probe_opener().open(  # noqa: S310 - fixed localhost URL
            build_url(bind, port, token, path="/api/server-info"), timeout=timeout
        ) as response:
            if not (200 <= int(getattr(response, "status", 200)) < 400):
                return None
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError, UnicodeDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def server_running(settings: Any) -> Optional[dict[str, Any]]:
    """Return live dashboard state when a server accepts the stored token, else None.

    Validates the token (not just port reachability) so a stale/mismatched
    discovery state never yields a URL the server would reject.
    """
    state = load_state(settings)
    if not state:
        return None
    port = int(state.get("port") or 0)
    bind = str(state.get("bind") or settings.dashboard_bind)
    token = str(state.get("token") or "")
    if port and is_port_open(bind, port) and probe_token(bind, port, token):
        return state
    return None


def server_is_stale(state: dict[str, Any]) -> bool:
    """Return whether a reachable Board belongs to a different content generation.

    A missing endpoint remains inconclusive -- it may be a foreign service or a transient
    start -- but a Board that answers ``/api/server-info`` without a revision is an older
    Board generation and is replaced. This makes Python, templates and static assets move
    together instead of letting one long-lived process serve a mixed generation.
    """
    info = fetch_server_info(
        str(state.get("bind") or "127.0.0.1"),
        int(state.get("port") or 0),
        str(state.get("token") or ""),
    )
    if info is None:
        return False
    if info.get("stale") is True:
        return True
    running_revision = str(info.get("revision") or "")
    if not running_revision:
        return True
    return running_revision != board_revision()

def open_in_browser(url: str) -> bool:
    """Open ``url`` in the default browser; return False on headless failure."""
    try:
        return bool(webbrowser.open(url, new=2))
    except Exception:  # noqa: BLE001 - headless/no-DISPLAY environments
        logger.debug("dashboard: webbrowser.open failed", exc_info=True)
        return False


def _find_free_port(bind: str, start: int, *, span: int = 20) -> int:
    """Return the first free port at or above ``start`` (falls back to ``start``)."""
    for candidate in range(start, start + span):
        if not is_port_open(bind, candidate):
            return candidate
    return start


def _prepare_server_log(path: Path) -> int:
    """Return the offset this spawn's output starts at, trimming an oversized log."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > _SERVER_LOG_MAX_BYTES:
            path.unlink(missing_ok=True)
        return path.stat().st_size if path.exists() else 0
    except OSError:
        logger.debug("dashboard: cannot prepare server log", exc_info=True)
        return 0


def _read_log_tail(path: Path, start_offset: int, *, max_bytes: int = 800) -> str:
    """Best-effort tail of what one spawn wrote, never raising from a failure path."""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            end = handle.tell()
            handle.seek(max(start_offset if 0 <= start_offset <= end else 0, end - max_bytes))
            data = handle.read()
    except OSError:
        return ""
    lines = [line.strip() for line in data.decode("utf-8", errors="replace").splitlines()]
    return "\n".join(line for line in lines if line)[-_SERVER_LOG_TAIL_LINES * 200:]


def _startup_failure(message: str, log_path: Path, start_offset: int) -> RuntimeError:
    """A failure that names itself: the child's own output explains why."""
    tail = _read_log_tail(log_path, start_offset)
    if tail:
        return RuntimeError(f"{message}; server output:\n{tail}\n(log: {log_path})")
    return RuntimeError(f"{message} (no output; log: {log_path})")


def _terminate_child(proc: subprocess.Popen) -> None:
    """Stop a spawned server that never became ready so a failure cannot orphan it.

    The child is detached (new session), so without this a timed-out readiness
    check leaves it running forever: occupying its port and serving a token that
    was never published, accumulating one dead-weight server per failed attempt.
    """
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
    except OSError:
        logger.debug("dashboard: failed to stop an unready server pid=%s", proc.pid, exc_info=True)


def _pid_is_dashboard_server(state: dict[str, Any]) -> bool:
    """Confirm the pid recorded in ``state`` is our dashboard server before signaling it.

    Guards against PID reuse: a recorded pid may since belong to an unrelated process.
    Either proof suffices -- the server answering with that pid on the recorded token,
    or the process carrying the board server's argv. This used to require ``psutil``,
    which minimal installs lack; without it nothing was ever verified, so every stale
    server was abandoned on its port and its replacement took the next one.
    """
    pid = int(state.get("pid") or 0)
    if pid <= 0:
        return False
    return instances.server_answers_as(state) or instances.pid_is_board_server(pid)


def _retire_stale_server(settings: Any) -> None:
    """Best-effort retire a stale dashboard server recorded in discovery state.

    Called only after ``server_running`` rejected the state (dead server or a
    token the server no longer accepts) or found it stale. Stops the recorded pid
    *only when it is verifiably our dashboard server* (guarding against PID reuse);
    otherwise it leaves the process alone and lets ``ensure_server`` pick a free
    port. Always drops the stale state file.
    """
    state = load_state(settings)
    if not state:
        return
    port = int(state.get("port") or 0)
    pid = int(state.get("pid") or 0)
    if pid > 0 and _pid_is_dashboard_server(state):
        result = instances.stop_process(pid, port=port)
        if not result.stopped:
            logger.warning("dashboard: could not retire stale server pid=%s: %s", pid, result.detail)
    clear_state(settings)


@contextmanager
def _server_lifecycle_lock(settings: Any, *, wait_s: float) -> Iterator[None]:
    """Serialize shared-profile start/stop transactions, including child readiness.

    The stable lock inode stays separate from discovery state, which is replaced
    or removed. File close releases ownership even if a launching client crashes.
    Async callers run this bounded wait in their existing worker thread.
    """
    path = state_path(settings).with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as handle:
        deadline = time.monotonic() + max(0.0, wait_s)
        while True:
            try:
                lock_fd(handle, blocking=False)
                break
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN}:
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError("LeapBoard startup is busy; retry /board runtime.") from exc
                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        try:
            yield
        finally:
            unlock_fd(handle)


def stop_servers(
    settings: Any, *, everything: bool = False,
) -> tuple[list[instances.StopResult], list[instances.BoardServerProcess]]:
    """Stop this profile's board servers -- the recorded one and any it lost track of.

    Returns ``(results, left_running)``. A server is this profile's when it reports
    this profile's owner, or is the recorded pid and reports no other owner. Servers
    of other profiles, and ones that cannot be attributed (built before the owner
    field, or not answering), are left running and returned so the caller can name
    them; ``everything`` stops every board server of the current user instead.
    """
    with _server_lifecycle_lock(settings, wait_s=8.0):
        return _stop_servers_locked(settings, everything=everything)


def _stop_servers_locked(
    settings: Any, *, everything: bool,
) -> tuple[list[instances.StopResult], list[instances.BoardServerProcess]]:
    """Stop attributed servers while the profile's lifecycle lock is held."""
    owner = server_owner(settings)
    state = load_state(settings) or {}
    recorded = int(state.get("pid") or 0)
    results: list[instances.StopResult] = []
    left: list[instances.BoardServerProcess] = []
    seen: set[int] = set()
    for server in instances.discover_board_servers():
        seen.add(server.pid)
        ours = server.owner == owner or (server.pid == recorded and not server.owner)
        if everything or ours:
            results.append(instances.stop_process(server.pid, port=server.port))
        else:
            left.append(server)
    # Where processes cannot be listed (Windows without psutil) the recorded server
    # is still stoppable on the strength of its own token-authenticated answer.
    if recorded > 0 and recorded not in seen and instances.server_answers_as(state):
        results.append(instances.stop_process(recorded, port=int(state.get("port") or 0)))
    if not recorded or all(r.stopped for r in results if r.pid == recorded):
        clear_state(settings)
    return results, left


def ensure_server(settings: Any, *, wait_s: float = 8.0) -> dict[str, Any]:
    """Return running dashboard state, spawning a detached server if needed.

    Reuses an existing server only when it accepts the stored token **and** is running
    the current source. Otherwise it retires the stale one, picks a free port, and spawns
    a fresh server whose token is verified before its state is published. Raises
    RuntimeError when the optional web dependency is missing so callers can surface an
    install hint.

    The staleness check is not cosmetic. This process is long-lived and separately
    launched, and it reads board templates from disk on every render -- so an old server
    serves *new* templates with *old* builder code. A template that asks for data the old
    builder never supplies renders nothing at all, which is how the hardware board became
    a bare title that survived every reopen, because reuse was unconditional.
    """
    # Every TUI shares this profile's server; read-check-retire-spawn must be one
    # transaction or simultaneous opens can cross-kill children or collide on a port.
    with _server_lifecycle_lock(settings, wait_s=wait_s):
        return _ensure_server_locked(settings, wait_s=wait_s)


def _ensure_server_locked(settings: Any, *, wait_s: float) -> dict[str, Any]:
    """Recheck and publish discovery state under the shared lifecycle lock."""
    existing = server_running(settings)
    if existing and not server_is_stale(existing):
        return existing
    if not aiohttp_available():
        raise RuntimeError(
            "The dashboard web server requires 'aiohttp', which ships with LeapFlow. "
            "Reinstall it with: pip install aiohttp"
        )

    # A prior server may be dead-but-recorded, alive with a token we can no longer
    # prove, or alive but older than the code it is serving. Retire it so a fresh,
    # trusted server can take over cleanly.
    if existing:
        logger.info("dashboard: replacing a server that predates the current source")
    _retire_stale_server(settings)
    return _spawn_verified_server(settings, wait_s=wait_s)


def _spawn_verified_server(settings: Any, *, wait_s: float = 8.0) -> dict[str, Any]:
    """Spawn a detached board server, prove it answers our token, publish its state.

    Separate from ``ensure_server`` so the *decision* (reuse or replace) can be read and
    tested apart from the mechanics of getting a process up.
    """
    token = generate_token()
    bind = str(getattr(settings, "dashboard_bind", "127.0.0.1"))
    preferred = int(getattr(settings, "dashboard_port", 8765))
    port = preferred if not is_port_open(bind, preferred) else _find_free_port(bind, preferred)
    cmd = [
        sys.executable, "-m", "leapflow", "board", "--serve",
        "--token", token, "--port", str(port), "--bind", bind,
    ]
    creationflags = 0
    start_new_session = True
    if os.name == "nt":  # pragma: no cover - platform specific
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        start_new_session = False
    # The child has no terminal; its stderr (init logging, tracebacks) is the only
    # startup evidence and lands here so a failed start can explain itself.
    log_path = server_log_path(settings)
    log_offset = _prepare_server_log(log_path)
    with open(log_path, "ab") as log_file:
        proc = subprocess.Popen(  # noqa: S603 - trusted, fixed argv
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=start_new_session,
            creationflags=creationflags,
        )

    try:
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            # Token-aware readiness: a mere open port could be a foreign/stale server.
            if probe_token(bind, port, token):
                break
            if proc.poll() is not None:
                raise _startup_failure(
                    "dashboard server exited before becoming ready", log_path, log_offset
                )
            time.sleep(0.15)
        else:
            raise _startup_failure(
                "dashboard server did not become ready in time", log_path, log_offset
            )
    except BaseException:
        _terminate_child(proc)
        raise

    state = {
        "port": port,
        "bind": bind,
        "token": token,
        "pid": proc.pid,
        "revision": board_revision(),
        "url": build_url(bind, port, token),
    }
    write_state(settings, state)
    return state


__all__ = [
    "aiohttp_available",
    "generate_token",
    "state_path",
    "server_log_path",
    "load_state",
    "write_state",
    "clear_state",
    "server_owner",
    "stop_servers",
    "build_url",
    "build_view_url",
    "is_port_open",
    "probe_token",
    "fetch_server_info",
    "server_running",
    "open_in_browser",
    "ensure_server",
]
