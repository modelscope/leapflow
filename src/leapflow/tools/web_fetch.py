# Copyright (c) Alibaba, Inc. and its affiliates.
"""web_fetch — first-class read-only HTTP access for the agent loop.

Without this tool the only way to read a URL is ``shell_run`` with a hand-written
``curl | python3 -c`` pipeline. That path is classified ``external_side_effect``,
so a plain GET picks up side-effect batch stopping, session-scoped deduplication,
and "this may already have taken effect" retry guidance — none of which describe
reading a web page. Worse, HTTP failures surface as whatever the improvised
pipeline printed (typically a Python traceback) instead of a status code.

``web_fetch`` is therefore declared ``read_only``: retries are safe, the batch
gate does not fire, and failures come back as structured status information.

Two transports exist and both are load-bearing. httpx is the default (async
native, structured status/headers). curl is the fallback for environments where
the Python TLS stack cannot complete a handshake that the system curl can — most
commonly corporate TLS interception, where certifi lacks the intercepting CA but
the system trust store has it. curl is invoked with an argv list, never through a
shell, so the quoting and injection hazards of the pipeline it replaces are gone.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Mapping, Protocol, runtime_checkable
from urllib.parse import urljoin, urlsplit

from leapflow.llm.services.protocol import ActiveCallBudget
from leapflow.security.network import NetworkTarget, UrlRejected, classify_url
from leapflow.tools import web_cache
from leapflow.tools.web_extract import (
    KIND_BINARY,
    KIND_HTML,
    KIND_JSON,
    decode_json,
    extract_html,
    kind_for_content_type,
    select_path,
)

logger = logging.getLogger(__name__)

# A browser-style default: many CDNs answer 429/403 to curl's or a library's own
# user agent, which turns an ordinary read into a failure the model then has to
# debug. Overridable through `web.user_agent` for deployments that need to
# identify themselves honestly.
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_DEFAULT_ACCEPT = (
    "text/html,application/xhtml+xml,application/xml;q=0.9,"
    "application/json;q=0.9,text/plain;q=0.8,*/*;q=0.5"
)
_RETRY_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
# Statuses that mean "this client was refused" rather than "this resource does not
# exist". Observed against a real CDN edge: the same URL with the same user agent
# answers 429 intermittently, and which transport is refused varies between runs,
# so the refusal is not attributable to the user agent alone. Retrying the same
# transport is one lever; handing the request to the next transport is another,
# and it costs a single extra attempt. Anything outside this set is reported as-is.
_FAILOVER_STATUSES = frozenset({403, 429})
_MAX_RETRY_SLEEP_S = 8.0
# Ceilings on what a single tool call may request, independent of the configured
# defaults: the model can raise timeout/max_bytes per call, and these bound how
# far. Config sets the normal value; these stop one call from monopolizing a turn.
_MAX_TIMEOUT_S = 120.0
_MAX_BYTES_CEILING = 20_000_000

# Module-level gate, installed by the CLI/daemon exactly like the shell and
# config gates. ``requires_approval`` in the tool's x_leapflow block only informs
# capability disclosure and does not gate execution, so the handler must consult
# this explicitly.
_approval_gate: Any = None


def set_web_approval_gate(gate: Any) -> None:
    """Install the approval gate consulted before a sensitive fetch."""
    global _approval_gate
    _approval_gate = gate


def get_web_approval_gate() -> Any:
    """Return the installed web approval gate (or ``None``)."""
    return _approval_gate


@dataclass(frozen=True)
class FetchRequest:
    """One outbound single-hop read, fully resolved from params plus settings."""

    url: str
    timeout_s: float
    max_bytes: int
    user_agent: str
    require_identity: bool = False


@dataclass(frozen=True)
class FetchOutcome:
    """A raw single-hop transport result, before content extraction.

    ``location`` carries the redirect target when the status is 3xx. Transports
    deliberately do not follow redirects themselves: each hop is a new egress
    target that must be classified and gated again, which only the orchestrator
    can do.
    """

    status: int
    final_url: str
    content_type: str
    body: bytes
    truncated: bool
    transport: str
    elapsed_ms: int
    location: str = ""


class TransportUnavailable(RuntimeError):
    """Raised when a transport cannot run in this environment."""


class TransportFailure(RuntimeError):
    """Raised when a request failed before any HTTP status was received."""

    def __init__(self, error_type: str, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.retryable = retryable


@runtime_checkable
class WebTransport(Protocol):
    """Performs one bounded HTTP read."""

    name: str

    def available(self) -> bool:
        """Whether this transport can run in the current environment."""
        ...

    async def fetch(self, request: FetchRequest) -> FetchOutcome:
        """Perform the read, raising ``TransportFailure`` on connection errors."""
        ...


def _headers(request: FetchRequest) -> dict[str, str]:
    # No Accept-Language: pinning one would silently bias which localized version
    # of a page the agent reads, and the right language is the user's, not ours.
    return {
        "User-Agent": request.user_agent,
        "Accept": _DEFAULT_ACCEPT,
        **({"Accept-Encoding": "identity"} if request.require_identity else {}),
    }


class HttpxTransport:
    """Default transport: async-native with structured status and headers."""

    name = "httpx"

    def available(self) -> bool:
        try:
            import httpx  # noqa: F401
        except ImportError:
            return False
        return True

    async def fetch(self, request: FetchRequest) -> FetchOutcome:
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - guarded by available()
            raise TransportUnavailable("httpx is not installed") from exc

        started = time.monotonic()
        try:
            async with httpx.AsyncClient(
                # Never auto-follow: a redirect can point at loopback or cloud
                # metadata, and a hop the egress gate never saw is a hole in it.
                follow_redirects=False,
                timeout=request.timeout_s,
            ) as client:
                async with client.stream("GET", request.url, headers=_headers(request)) as response:
                    if (request.require_identity
                            and response.headers.get("content-encoding", "identity").lower() not in ("", "identity")):
                        raise TransportFailure("unsupported_encoding", "Media retrieval requires an uncompressed response", retryable=False)
                    declared_length = response.headers.get("content-length", "")
                    chunks: list[bytes] = []
                    size = 0
                    truncated = False
                    # Streamed rather than read whole: the byte cap must hold even
                    # when the server sends no Content-Length.
                    async for chunk in response.aiter_bytes():
                        remaining = request.max_bytes - size
                        if remaining <= 0:
                            truncated = True
                            break
                        if len(chunk) > remaining:
                            chunks.append(chunk[:remaining])
                            truncated = True
                            break
                        chunks.append(chunk)
                        size += len(chunk)
                    if (request.require_identity and declared_length.isdecimal() and not truncated
                            and int(declared_length) != len(b"".join(chunks))):
                        raise TransportFailure("partial_response", "Response does not match its declared byte length", retryable=False)
                    return FetchOutcome(
                        status=response.status_code,
                        final_url=str(response.url),
                        content_type=response.headers.get("content-type", ""),
                        body=b"".join(chunks),
                        truncated=truncated,
                        transport=self.name,
                        elapsed_ms=int((time.monotonic() - started) * 1000),
                        location=response.headers.get("location", ""),
                    )
        except httpx.TimeoutException as exc:
            raise TransportFailure(
                "timeout", f"Request timed out after {request.timeout_s}s", retryable=True
            ) from exc
        except httpx.ConnectError as exc:
            raise TransportFailure("connect_error", str(exc), retryable=True) from exc
        except httpx.HTTPError as exc:
            raise TransportFailure("transport_error", f"{type(exc).__name__}: {exc}", retryable=True) from exc


class CurlTransport:
    """Fallback transport using the system curl through an argv list.

    Earns its place two ways. The Python and system TLS stacks fail differently —
    behind TLS-intercepting proxies curl trusts the injected CA through the OS
    store while httpx (certifi) rejects it — and a CDN that refuses one client
    with 429 frequently serves the other, so the chain has a second thing to try.
    Invoked with ``create_subprocess_exec`` and an argv list, so no shell parses
    the URL.
    """

    name = "curl"
    # curl exit codes worth naming; anything else becomes a generic failure.
    _EXIT_ERRORS = {
        6: ("dns_error", False),
        7: ("connect_error", True),
        28: ("timeout", True),
        35: ("tls_error", False),
        47: ("too_many_redirects", False),
        60: ("tls_error", False),
        63: ("too_large", False),
    }

    def available(self) -> bool:
        import shutil

        return shutil.which("curl") is not None

    async def fetch(self, request: FetchRequest) -> FetchOutcome:
        if not self.available():
            raise TransportUnavailable("curl is not installed")
        # The sentinel separates the body from curl's --write-out metadata on one
        # stream, avoiding a temp file for the body. Split from the right so a
        # body that happens to contain the token cannot shift the metadata.
        sentinel = f"--leapflow-{uuid.uuid4().hex}--"
        argv = [
            "curl", "--silent", "--show-error",
            *(["--header", "Accept-Encoding: identity"] if request.require_identity else ["--compressed"]),
            # No --location: redirects are followed by the orchestrator so each
            # hop is re-classified against the egress gate. %{redirect_url} still
            # reports where curl would have gone.
            "--max-time", str(int(max(1, request.timeout_s))),
            "--max-filesize", str(request.max_bytes),
            "--user-agent", request.user_agent,
            "--header", f"Accept: {_DEFAULT_ACCEPT}",
            "--write-out",
            f"{sentinel}%{{http_code}}\t%{{content_type}}\t%{{url_effective}}\t%{{redirect_url}}",
            request.url,
        ]
        started = time.monotonic()
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.DEVNULL,
            )
            if request.require_identity:
                stdout, stderr = await asyncio.wait_for(
                    _bounded_process_output(proc, request.max_bytes + 16384), request.timeout_s,
                )
            else:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=request.timeout_s + 5,
                )
        except asyncio.TimeoutError as exc:
            raise TransportFailure(
                "timeout", f"curl exceeded {request.timeout_s}s", retryable=True
            ) from exc
        except OSError as exc:
            raise TransportUnavailable(f"curl could not be started: {exc}") from exc
        finally:
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                if request.require_identity:
                    async def drain(stream: Any) -> None:
                        while await stream.read(65536):
                            pass
                    await asyncio.gather(drain(proc.stdout), drain(proc.stderr), proc.wait())
                else:
                    await proc.wait()

        elapsed_ms = int((time.monotonic() - started) * 1000)
        if proc.returncode != 0:
            error_type, retryable = self._EXIT_ERRORS.get(
                proc.returncode or 0, ("transport_error", True)
            )
            detail = stderr.decode(errors="replace").strip() or f"curl exit {proc.returncode}"
            raise TransportFailure(error_type, detail, retryable=retryable)

        marker = stdout.rfind(sentinel.encode())
        if marker < 0:
            raise TransportFailure(
                "transport_error", "curl produced no status metadata", retryable=True
            )
        body = stdout[:marker]
        meta = stdout[marker + len(sentinel.encode()):].decode(errors="replace").split("\t")
        status = int(meta[0]) if meta and meta[0].strip().isdigit() else 0
        content_type = meta[1] if len(meta) > 1 else ""
        final_url = meta[2].strip() if len(meta) > 2 else request.url
        location = meta[3].strip() if len(meta) > 3 else ""
        truncated = len(body) > request.max_bytes
        return FetchOutcome(
            status=status,
            final_url=final_url or request.url,
            content_type=content_type,
            body=body[: request.max_bytes],
            truncated=truncated,
            transport=self.name,
            elapsed_ms=elapsed_ms,
            location=location,
        )


async def _bounded_process_output(proc: Any, limit: int) -> tuple[bytes, bytes]:
    """Bound media subprocess output even without a declared response size."""
    async def consume(stream: Any, cap: int) -> bytes:
        chunks = []
        size = 0
        while chunk := await stream.read(min(65536, cap - size + 1)):
            size += len(chunk)
            if size > cap:
                raise TransportFailure("too_large", "Media transport exceeded its byte budget", retryable=False)
            chunks.append(chunk)
        return b"".join(chunks)

    body = asyncio.create_task(consume(proc.stdout, limit))
    errors = asyncio.create_task(consume(proc.stderr, 16384))
    try:
        result = await asyncio.gather(body, errors)
        await proc.wait()
        return result[0], result[1]
    finally:
        for task in (body, errors):
            if not task.done():
                task.cancel()
        await asyncio.gather(body, errors, return_exceptions=True)


def transports_for(preference: str) -> tuple[WebTransport, ...]:
    """Return the transport chain honoring the configured preference."""
    httpx_transport = HttpxTransport()
    curl_transport = CurlTransport()
    if preference == "httpx":
        return (httpx_transport,)
    if preference == "curl":
        return (curl_transport,)
    return tuple(t for t in (httpx_transport, curl_transport) if t.available())


def _auditable_url(target: NetworkTarget) -> str:
    """Return the URL with its query, fragment, and userinfo removed.

    The approval prompt and the audit log both persist an action's detail, and a
    query string routinely carries API keys or signed tokens. Origin plus path is
    enough for a human to judge the request and for the audit trail to be useful,
    so the secret-bearing parts never get written down.
    """
    path = urlsplit(target.url).path or "/"
    return f"{target.origin}{path}"


async def _approve_fetch(target: NetworkTarget, *, gate: Any = None) -> str:
    """Return a denial reason, or ``""`` when the fetch may proceed.

    Fails closed when no gate is installed: an internal target reachable without
    review would let the model read the daemon socket's HTTP neighbors, the local
    dashboard, or cloud instance metadata. The grant is keyed on the origin, so
    approving one page trusts the host for the session rather than only that URL.
    """
    gate = _approval_gate if gate is None else gate
    if gate is None:
        return (
            f"{target.origin} resolves to a {target.category} address and needs approval, "
            "but no approval gate is available in this session. Ask the user to fetch it "
            "manually or run this in an interactive session."
        )
    try:
        from leapflow.security.actions import ActionDescriptor

        action = ActionDescriptor.network_fetch(
            _auditable_url(target),
            origin=target.origin,
            metadata={"tool": "web_fetch", **target.to_metadata()},
        )
        result = await gate.evaluate(action)
    except Exception:  # noqa: BLE001 - a broken gate must not become an open door
        logger.warning("web_fetch: approval evaluation failed; denying", exc_info=True)
        return "Fetch denied: the approval gate could not be consulted."

    if getattr(result, "approved", False):
        return ""
    return str(
        getattr(result, "denial_message", "")
        or getattr(result, "reason", "")
        or f"Fetch denied by approval gate: {target.origin}"
    )


def _decode_text(
    body: bytes, content_type: str, *, preferred_encoding: str = ""
) -> str:
    """Decode a body using an approved override, then the declared charset."""
    encodings = [preferred_encoding] if preferred_encoding else []
    match = re.search(r"charset=([\w\-]+)", content_type or "", re.IGNORECASE)
    if match and match.group(1).lower() not in {item.lower() for item in encodings}:
        encodings.append(match.group(1))
    encodings += ["utf-8", "latin-1"]
    for encoding in encodings:
        try:
            return body.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return body.decode("utf-8", errors="replace")


def _retry_delay(attempt: int) -> float:
    return min(_MAX_RETRY_SLEEP_S, 0.5 * (2 ** attempt))


async def _attempt(
    transport: WebTransport, request: FetchRequest, max_retries: int
) -> tuple[FetchOutcome | None, TransportFailure | None]:
    """Run one transport with bounded retries.

    Returns the outcome, or the failure that ended the attempts. Retrying at all
    is only safe because the tool is read-only; an unrecoverable failure (bad TLS,
    too many redirects) is not retried.
    """
    last_failure: TransportFailure | None = None
    for attempt in range(max_retries + 1):
        try:
            outcome = await transport.fetch(request)
        except TransportUnavailable:
            return None, last_failure
        except TransportFailure as failure:
            last_failure = failure
            if not failure.retryable or attempt >= max_retries:
                return None, failure
            await asyncio.sleep(_retry_delay(attempt))
            continue
        if outcome.status in _RETRY_STATUSES and attempt < max_retries:
            await asyncio.sleep(_retry_delay(attempt))
            continue
        return outcome, None
    return None, last_failure


async def _run_transports(
    request: FetchRequest, preference: str, max_retries: int
) -> FetchOutcome:
    """Fetch through the transport chain, failing over when a client is refused.

    Two escalation paths, deliberately distinct: a *failure* (no HTTP response)
    moves to the next transport, and a *client-rejection status* does too, since a
    refusal that is intermittent per client often clears on the other stack.
    Everything else is returned as-is — an ordinary 404 is the answer, not
    something to re-ask a second transport.
    """
    chain = [item for item in transports_for(preference) if item.available()]
    if not chain:
        raise TransportUnavailable(
            "No usable HTTP transport: install httpx (`pip install httpx`) or curl."
        )
    last_failure: TransportFailure | None = None
    last_outcome: FetchOutcome | None = None
    for index, transport in enumerate(chain):
        outcome, failure = await _attempt(transport, request, max_retries)
        if failure is not None:
            last_failure = failure
            continue
        if outcome is None:
            continue
        last_outcome = outcome
        if outcome.status in _FAILOVER_STATUSES and index + 1 < len(chain):
            logger.info(
                "web_fetch: %s refused with %d; trying %s",
                transport.name,
                outcome.status,
                chain[index + 1].name,
            )
            continue
        return outcome
    if last_outcome is not None:
        return last_outcome
    if last_failure is not None:
        raise last_failure
    raise TransportUnavailable("No usable HTTP transport for this request.")


def _redact(text: str) -> str:
    try:
        from leapflow.security.redact import redact_sensitive_text

        return redact_sensitive_text(text, force=True)
    except ImportError:  # pragma: no cover - redaction ships with the package
        return text


def _settings() -> Any:
    from leapflow.config import get_settings

    return get_settings()


async def _gate_target(
    target: NetworkTarget, settings: Any, *, url: str, gate: Any = None,
) -> Dict[str, Any] | None:
    """Return a refusal payload when this target may not be reached.

    Applied to every hop, not just the first: a public URL that redirects to
    loopback or cloud metadata would otherwise reach it with the gate having only
    ever seen the public address.
    """
    if not (target.is_internal or target.has_credentials):
        return None
    mode = str(getattr(settings, "web_private_targets", "approval") or "approval").lower()
    if mode == "allow":
        return None
    if mode == "deny":
        return {
            "ok": False,
            "error": (
                f"{target.origin} resolves to a {target.category} address and this "
                "profile is configured to refuse internal targets "
                "(`web.private_targets=deny`)."
            ),
            "error_type": "blocked_target",
            "retryable": False,
            "target_category": target.category,
            "url": url,
            "blocked_url": target.url,
        }
    denial = await _approve_fetch(target, gate=gate)
    if not denial:
        return None
    return {
        "ok": False,
        "error": denial,
        "error_type": "blocked_target",
        "retryable": False,
        "requires_approval": True,
        "target_category": target.category,
        "url": url,
        "blocked_url": target.url,
    }


@dataclass(frozen=True)
class FetchTrace:
    """Single governed acquisition, with non-persistent raw target facts."""

    target: NetworkTarget
    outcome: FetchOutcome
    targets: tuple[NetworkTarget, ...]
    from_cache: bool = False
    received_bytes: int = 0


class FetchAccessError(Exception):
    """Retrieval refused or unavailable; callers must not bypass this result."""

    def __init__(self, payload: Dict[str, Any]) -> None:
        super().__init__(str(payload.get("error", "Retrieval failed")))
        self.payload = payload


async def governed_fetch(
    request: FetchRequest, settings: Any, *,
    transport: WebTransport | None = None,
    gate_target: Callable[[NetworkTarget], Awaitable[Dict[str, Any] | None]] | None = None,
    use_cache: bool = False,
    budget: ActiveCallBudget | None = None,
) -> FetchTrace:
    """Neutral bounded read with per-hop classification and policy enforcement.

    An explicitly supplied transport makes one attempt, never a client-refusal
    failover. Evidence callers disable cache and supply the caller's approval
    route. Ordinary web reads retain their configured retry/transport defaults.
    """
    if request.max_bytes <= 0 or not 0 < request.timeout_s <= _MAX_TIMEOUT_S:
        raise FetchAccessError({"ok": False, "error": "Invalid acquisition budget", "error_type": "invalid_budget", "retryable": False})
    current = request.url
    targets: list[NetworkTarget] = []
    maximum = max(0, int(getattr(settings, "web_max_redirects", 5)))
    active = budget or ActiveCallBudget(request.timeout_s)
    received_bytes = 0
    for hop in range(maximum + 1):
        remaining_bytes = request.max_bytes - received_bytes if request.require_identity else request.max_bytes
        if remaining_bytes <= 0:
            raise FetchAccessError({"ok": False, "error": "Acquisition byte budget exhausted before the next target",
                                    "error_type": "too_large", "retryable": False})
        try:
            target = await active.run(classify_url(current))
        except UrlRejected as exc:
            raise FetchAccessError({"ok": False, "error": exc.detail, "error_type": exc.reason,
                                    "retryable": exc.reason == "dns_error", "url": request.url,
                                    "blocked_url": current if current != request.url else ""}) from exc
        # Consent waits are outside the active-work deadline.
        refusal = (await gate_target(target) if gate_target else
                   await _gate_target(target, settings, url=request.url))
        if refusal is not None:
            if hop:
                refusal = {**refusal, "error": f"Redirected to {target.origin}, which was refused: {refusal['error']}",
                           "redirect_chain": [*(item.url for item in targets), current]}
            raise FetchAccessError(refusal)
        targets.append(target)
        if hop == 0 and use_cache:
            cached = await active.run(asyncio.to_thread(web_cache.read, request.url, settings))
            # Old cache entries do not preserve intermediate redirect targets.
            # Re-fetch those chains rather than treating cached bytes as access.
            if cached is not None and cached.final_url == current:
                outcome = FetchOutcome(cached.status, cached.final_url, cached.content_type,
                                       cached.body, cached.truncated, cached.transport, cached.elapsed_ms)
                return FetchTrace(target, outcome, tuple(targets), True)
        hop_request = replace(request, url=current, max_bytes=remaining_bytes)
        try:
            if transport is not None:
                outcome = await active.run(transport.fetch(hop_request))
            else:
                outcome = await active.run(_run_transports(hop_request,
                    str(settings.web_transport or "auto").lower(), max(0, int(settings.web_max_retries))))
        except TransportUnavailable as exc:
            raise FetchAccessError({"ok": False, "error": str(exc), "error_type": "transport_unavailable",
                                    "retryable": False, "url": request.url}) from exc
        except TransportFailure as exc:
            raise FetchAccessError({"ok": False, "error": str(exc), "error_type": exc.error_type,
                                    "retryable": exc.retryable, "url": request.url, "origin": target.origin}) from exc
        if transport is not None and urlsplit(outcome.final_url)._replace(
            fragment="", path=urlsplit(outcome.final_url).path or "/",
        ) != urlsplit(current)._replace(fragment="", path=urlsplit(current).path or "/"):
            raise FetchAccessError({"ok": False, "error": "Transport followed an ungoverned target",
                                    "error_type": "transport_contract", "retryable": False})
        if request.require_identity and (outcome.truncated or len(outcome.body) > remaining_bytes):
            raise FetchAccessError({"ok": False, "error": "Partial or oversized acquisition response",
                                    "error_type": "too_large", "retryable": False})
        received_bytes += len(outcome.body)
        if not (300 <= outcome.status < 400 and outcome.location):
            return FetchTrace(target, outcome, tuple(targets), received_bytes=received_bytes)
        following = urljoin(current, outcome.location)
        if following in {item.url for item in targets}:
            raise FetchAccessError({"ok": False, "error": "Redirect loop while fetching source",
                                    "error_type": "redirect_loop", "retryable": False,
                                    "url": request.url, "redirect_chain": [item.url for item in targets]})
        current = following
    raise FetchAccessError({"ok": False, "error": f"Exceeded {maximum} redirects while fetching source",
                            "error_type": "too_many_redirects", "retryable": False, "url": request.url,
                            "redirect_chain": [*(item.url for item in targets), current]})


async def web_fetch(params: Dict[str, Any]) -> Dict[str, Any]:
    """Read a URL and return extracted, context-sized content."""
    url = str(params.get("url") or "").strip()
    if not url:
        return {"ok": False, "error": "web_fetch requires 'url'.", "retryable": True}
    if "://" not in url:
        url = f"https://{url}"

    settings = _settings()
    try:
        timeout_s = min(float(params.get("timeout") or settings.web_timeout_s), _MAX_TIMEOUT_S)
    except (TypeError, ValueError):
        timeout_s = float(settings.web_timeout_s)
    try:
        max_bytes = min(int(params.get("max_bytes") or settings.web_max_bytes), _MAX_BYTES_CEILING)
    except (TypeError, ValueError):
        max_bytes = int(settings.web_max_bytes)
    encoding = str(params.get("encoding") or "").strip().lower()
    if encoding not in {"", "gb18030"}:
        return {
            "ok": False,
            "error": "web_fetch encoding override must be 'gb18030'",
            "error_type": "invalid_encoding",
            "retryable": False,
        }
    request = FetchRequest(url, timeout_s, max_bytes, str(settings.web_user_agent or DEFAULT_USER_AGENT))
    try:
        trace = await governed_fetch(request, settings, use_cache=True)
    except FetchAccessError as exc:
        return exc.payload
    except TimeoutError:
        return {"ok": False, "error": "Acquisition deadline exceeded", "error_type": "timeout", "retryable": True}
    result = _build_result(params, trace.target, trace.outcome, settings, from_cache=trace.from_cache)
    if len(trace.targets) > 1:
        result["redirect_chain"] = [item.url for item in trace.targets]
    return result


def _build_result(
    params: Mapping[str, Any],
    target: NetworkTarget,
    outcome: FetchOutcome,
    settings: Any,
    *,
    from_cache: bool = False,
) -> Dict[str, Any]:
    """Shape a transport outcome into the tool's structured result."""
    result: Dict[str, Any] = {
        "ok": 200 <= outcome.status < 300,
        "status": outcome.status,
        "url": target.url,
        "final_url": outcome.final_url,
        "content_type": outcome.content_type,
        "bytes": len(outcome.body),
        "truncated": outcome.truncated,
        "transport": outcome.transport,
        "elapsed_ms": outcome.elapsed_ms,
        "origin": target.origin,
    }
    if from_cache:
        result["from_cache"] = True
    kind = kind_for_content_type(outcome.content_type)
    result["kind"] = kind

    preferred_encoding = str(params.get("encoding") or "")
    if not result["ok"]:
        # An HTTP error is the answer, not a crash: name the status and let the
        # model decide, with a body excerpt because error pages explain why.
        excerpt = ""
        if kind != KIND_BINARY:
            excerpt = _redact(
                _decode_text(
                    outcome.body,
                    outcome.content_type,
                    preferred_encoding=preferred_encoding,
                )
            )[:600]
        result["error"] = f"HTTP {outcome.status} from {target.origin}"
        result["error_type"] = "http_error"
        result["retryable"] = outcome.status in _RETRY_STATUSES
        if excerpt.strip():
            result["body_excerpt"] = excerpt
        return result

    stored: Path | None = None
    if not from_cache:
        stored = web_cache.write(
            target.url,
            outcome.body,
            status=outcome.status,
            final_url=outcome.final_url,
            content_type=outcome.content_type,
            truncated=outcome.truncated,
            transport=outcome.transport,
            elapsed_ms=outcome.elapsed_ms,
            origin=target.origin,
            # A URL with a query string or credentials can itself be the secret.
            sensitive=bool(target.has_credentials or urlsplit(target.url).query),
            settings=settings,
        )

    body_text = _decode_text(
        outcome.body,
        outcome.content_type,
        preferred_encoding=preferred_encoding,
    )
    if str(params.get("extract") or "").lower() == "raw_text":
        result["text"] = _redact(body_text)
        return result

    if kind == KIND_BINARY:
        # Binary never enters the transcript. When it was cached, hand back the
        # path so file-oriented tools can take over instead of a dead end.
        result["text"] = ""
        if stored is None and from_cache:
            stored = web_cache.cached_path(target.url, settings)
        if stored is not None:
            result["cache_path"] = str(stored)
            result["note"] = (
                "Binary content is not returned inline; it is saved at cache_path for "
                "a file-oriented tool to handle."
            )
        else:
            result["note"] = (
                "Binary content is not returned inline. Re-request with a text or JSON "
                "endpoint, or ask the user how this file should be handled."
            )
        return result

    if kind == KIND_JSON:
        data, error = decode_json(body_text)
        if error:
            # Declared JSON that does not parse: report it as a content problem
            # with the real status attached, never as an opaque failure.
            result["ok"] = False
            result["error"] = error
            result["error_type"] = "invalid_json"
            result["retryable"] = False
            result["body_excerpt"] = _redact(body_text)[:600]
            return result
        select = str(params.get("select") or "").strip()
        if select:
            value, select_error = select_path(data, select)
            if select_error:
                result["ok"] = False
                result["error"] = select_error
                result["error_type"] = "invalid_selector"
                result["retryable"] = True
                result["available_top_level_keys"] = (
                    sorted(data)[:20] if isinstance(data, dict) else []
                )
                return result
            result["select"] = select
            result["data"] = value
        else:
            result["data"] = data
        return result

    if kind == KIND_HTML:
        extracted = extract_html(
            body_text,
            url=outcome.final_url or target.url,
            prefer=str(getattr(settings, "web_extractor", "auto") or "auto").lower(),
        )
        result["title"] = extracted.title
        result["text"] = _redact(extracted.text)
        result["extractor"] = extracted.extractor
        if extracted.links:
            result["links"] = [{"text": text, "url": link} for text, link in extracted.links]
        if not extracted.text.strip():
            result["note"] = (
                "No readable text could be extracted; the page may render its content "
                "with JavaScript."
            )
        return result

    result["text"] = _redact(body_text)[: int(getattr(settings, "web_max_bytes", 2_000_000))]
    return result


__all__ = [
    "DEFAULT_USER_AGENT",
    "CurlTransport",
    "FetchOutcome",
    "FetchRequest",
    "FetchTrace",
    "FetchAccessError",
    "governed_fetch",
    "HttpxTransport",
    "TransportFailure",
    "TransportUnavailable",
    "WebTransport",
    "get_web_approval_gate",
    "set_web_approval_gate",
    "transports_for",
    "web_fetch",
]
