# Copyright (c) Alibaba, Inc. and its affiliates.
"""File system operations — list, read, write.

All handlers follow the unified tool convention: receive params dict, return result dict.
Safety layers:
1. Sensitive path block: credential files, private keys, auth tokens
2. System path block: OS system directories for writes
3. Binary extension block: prevent reading non-text files
4. Output redaction: secrets stripped from file content before returning
5. Character limit: prevent context overflow from large reads
"""

from __future__ import annotations

import ast
import asyncio
import fnmatch
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from leapflow.learning.capability_effect_verifier import declare_effect
from leapflow.security.path_sensitivity import PathSensitivity, classify_path_sensitivity
from leapflow.tools.execution_context import require_workspace_access, resolve_workspace_path

logger = logging.getLogger(__name__)

_MAX_READ_CHARS = 100_000
_FILE_LIST_LIMIT = 100
_FILE_READ_MODES = frozenset({"raw", "outline", "symbols"})
# Directories skipped by code_search / file_find (VCS, deps, build, caches).
_SEARCH_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__",
    ".ruff_cache", ".pytest_cache", ".mypy_cache", "dist", "build", ".idea",
})
_CODE_SEARCH_MAX_RESULTS = 200
_CODE_SEARCH_LINE_CHARS = 500
_FILE_FIND_MAX_RESULTS = 500
# One search's time budget, on both backends. The search runs off the event
# loop (see ``code_search``), so this bounds how long the model waits, not the
# daemon: a search that outlives it returns a typed error instead of a result.
_SEARCH_TIMEOUT_S = 30
# Files the Python fallback refuses to read. ripgrep skips binary files by
# itself; the fallback read every file line by line, and a multi-hundred-MB text
# dump in the tree is what made one search take two minutes. Source never lives
# in files this large.
_SEARCH_MAX_FILE_BYTES = 2_000_000
_SYMBOL_PREFIXES = (
    "class ", "def ", "async def ", "function ", "const ", "let ", "var ",
    "interface ", "type ", "enum ", "struct ", "trait ", "impl ",
)


def _safe_int(value: Any, default: int, *, minimum: int = 1, maximum: int | None = None) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    parsed = max(minimum, parsed)
    if maximum is not None:
        parsed = min(maximum, parsed)
    return parsed


# ── post-edit verification (advisory syntax check; never blocks the write) ──
_VERIFY_EDITS = True


def set_edit_verification(enabled: bool) -> None:
    """Enable/disable the advisory post-edit syntax check (from settings)."""
    global _VERIFY_EDITS
    _VERIFY_EDITS = bool(enabled)


def _verify_syntax(target: Path, content: str) -> Dict[str, Any]:
    """Advisory syntax check of just-written content. Returns {} when not applicable.

    Never blocks the write — it only annotates the result so the model sees a
    broken edit (e.g. a Python SyntaxError) immediately and can repair it.
    """
    if not _VERIFY_EDITS:
        return {}
    if target.suffix.lower() == ".py":
        try:
            ast.parse(content)
            return {"syntax_ok": True}
        except SyntaxError as exc:
            return {"syntax_ok": False, "syntax_error": f"{exc.msg} (line {exc.lineno})"}
        except ValueError as exc:  # e.g. null bytes
            return {"syntax_ok": False, "syntax_error": str(exc)}
    return {}


def _line_window(lines: list[str], *, start_line: int, max_lines: int) -> tuple[list[str], int, int]:
    start = max(0, start_line - 1)
    end = min(len(lines), start + max_lines)
    return lines[start:end], start + 1, end


def _outline_lines(lines: Iterable[str], *, limit: int) -> list[tuple[int, str]]:
    outline: list[tuple[int, str]] = []
    for index, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(('#', '##', '###', '- ', '* ')):
            outline.append((index, f"{index}: {stripped}"))
        elif stripped.endswith((':', '{')) and len(stripped) < 140:
            outline.append((index, f"{index}: {stripped}"))
        if len(outline) >= limit:
            break
    return outline


def _symbol_lines(lines: Iterable[str], *, limit: int) -> list[tuple[int, str]]:
    symbols: list[tuple[int, str]] = []
    for index, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(_SYMBOL_PREFIXES) or stripped.startswith("@dataclass"):
            symbols.append((index, f"{index}: {stripped}"))
        if len(symbols) >= limit:
            break
    return symbols


def _read_text_window(path: Path, *, max_chars: int) -> tuple[str, bool]:
    """Read at most max_chars characters plus one sentinel without loading huge files."""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        raw = handle.read(max_chars + 1)
    if len(raw) <= max_chars:
        return raw, False
    logger.debug("file_read: truncated to %d chars", max_chars)
    return raw[:max_chars], True


def _read_block_message(path: Path, sensitivity: PathSensitivity) -> str:
    if sensitivity.category == "binary_file":
        return f"Binary file cannot be read as text: {path.name}"
    if sensitivity.category == "runtime_database":
        return f"Runtime database files cannot be read as text: {path.name}"
    if sensitivity.category == "runtime_control":
        return f"Runtime control files cannot be read through file_read: {path.name}"
    if sensitivity.category == "device_path":
        return f"Device path reads are blocked: {path}"
    return f"File read blocked by safety policy: {path}"


def _write_block_message(path: Path, sensitivity: PathSensitivity) -> str:
    if sensitivity.category == "system_path":
        return f"Write blocked by safety policy: {path}"
    if sensitivity.category == "runtime_database":
        return f"Runtime database files cannot be written through file_write: {path.name}"
    if sensitivity.category == "runtime_control":
        return f"Runtime control files cannot be written through file_write: {path.name}"
    if sensitivity.category == "audit_log":
        return f"Audit logs cannot be modified through file_write: {path.name}"
    return f"File write blocked by safety policy: {path}"


def _sensitivity_metadata(sensitivity: PathSensitivity) -> dict[str, Any]:
    return {
        "sensitivity_category": sensitivity.category,
        "sensitivity_level": sensitivity.level,
        "sensitivity_reason": sensitivity.reason,
        "sensitivity_scope": sensitivity.scope,
        "owner_component": sensitivity.owner_component,
        "syncable": sensitivity.syncable,
        "redact_on_read": sensitivity.redact_on_read,
    }


def _is_unsupported_leapflow_config_probe(path: Path) -> bool:
    parts = path.parts
    return len(parts) >= 2 and parts[-2:] == (".leapflow", "config.json")


def _list_tree(
    root: Path,
    *,
    depth: int,
    budget: List[int],
) -> List[Dict[str, Any]]:
    """Recursively list a directory tree up to ``depth`` levels deep.

    ``budget`` is a one-element mutable list containing the remaining entry
    count; it is shared across all recursive calls so the total never exceeds
    ``_FILE_LIST_LIMIT``.  VCS/dependency/build directories are skipped.
    """
    entries: List[Dict[str, Any]] = []
    try:
        # Directories first, then files, both sorted by name.
        items = sorted(root.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
    except (PermissionError, OSError):
        return entries

    for item in items:
        if budget[0] <= 0:
            break
        entry: Dict[str, Any] = {"name": item.name}
        if item.is_dir():
            entry["type"] = "dir"
            if item.name in _SEARCH_SKIP_DIRS:
                entry["skipped"] = True
                entries.append(entry)
                budget[0] -= 1
            elif depth > 1:
                budget[0] -= 1
                children = _list_tree(item, depth=depth - 1, budget=budget)
                if children:
                    entry["children"] = children
                entries.append(entry)
            else:
                # depth == 1: list sub-directory name only; add item count hint.
                budget[0] -= 1
                try:
                    sub_count = sum(1 for _ in item.iterdir())
                    if sub_count:
                        entry["summary"] = f"{sub_count} items"
                except OSError:
                    pass
                entries.append(entry)
        else:
            entry["type"] = "file"
            try:
                entry["size"] = item.stat().st_size
            except OSError:
                pass
            entries.append(entry)
            budget[0] -= 1
    return entries


async def file_list(params: Dict[str, Any]) -> Dict[str, Any]:
    """List directory contents with optional glob pattern or recursion depth.

    ``depth=0`` (default) lists one level using the supplied ``pattern``
    glob — the original flat behaviour.  ``depth >= 1`` performs a recursive
    tree listing up to that many levels deep, skipping VCS / dependency dirs
    and capping total entries at ``_FILE_LIST_LIMIT``.
    """
    path = params.get("path", ".")
    pattern = params.get("pattern", "*")
    depth = _safe_int(params.get("depth", 0), 0, minimum=0, maximum=5)

    target = resolve_workspace_path(path, default=".")
    scope_error = await require_workspace_access(target, operation="file_list")
    if scope_error:
        return scope_error
    if not target.exists():
        return {"ok": False, "error": f"Path not found: {path}"}
    if not target.is_dir():
        return {"ok": False, "error": f"Not a directory: {path}"}

    if depth == 0:
        # Original flat listing with glob support (backward-compatible).
        entries = []
        for item in sorted(target.glob(pattern)):
            entries.append({
                "name": item.name,
                "type": "dir" if item.is_dir() else "file",
                "size": item.stat().st_size if item.is_file() else None,
            })
        visible = entries[:_FILE_LIST_LIMIT]
        return {
            "ok": True,
            "path": str(target),
            "entries": visible,
            "entry_count": len(entries),
            "truncated": len(entries) > len(visible),
        }

    # Recursive tree listing.
    budget: List[int] = [_FILE_LIST_LIMIT]
    tree = _list_tree(target, depth=depth, budget=budget)
    total = _FILE_LIST_LIMIT - budget[0]
    return {
        "ok": True,
        "path": str(target),
        "depth": depth,
        "tree": tree,
        "total_entries": total,
        "truncated": budget[0] <= 0,
    }


async def file_read(params: Dict[str, Any]) -> Dict[str, Any]:
    """Read text file content with context-aware modes and security guards."""
    path = params.get("path", "")
    max_lines = _safe_int(params.get("max_lines", 200), 200, minimum=1, maximum=2000)
    start_line = _safe_int(params.get("start_line", 1), 1, minimum=1)
    max_chars = _safe_int(params.get("max_chars", _MAX_READ_CHARS), _MAX_READ_CHARS, minimum=200, maximum=_MAX_READ_CHARS)
    mode = str(params.get("mode", "raw") or "raw").strip().lower()
    if mode not in _FILE_READ_MODES:
        mode = "raw"

    if not path:
        return {"ok": False, "error": "Missing required parameter: path"}

    target = resolve_workspace_path(path)
    scope_error = await require_workspace_access(target, operation="file_read")
    if scope_error:
        return scope_error
    sensitivity = classify_path_sensitivity(target)

    if not sensitivity.readable:
        return {"ok": False, "error": _read_block_message(target, sensitivity)}

    if not target.exists():
        if _is_unsupported_leapflow_config_probe(target):
            return {
                "ok": False,
                "error": (
                    "LeapFlow does not use <workspace>/.leapflow/config.json. "
                    "Use ~/.leapflow/config/user.yaml, "
                    "~/.leapflow/profiles/<profile>/config/*.yaml, or "
                    "<workspace>/.leapflow/config.yaml for structured configuration."
                ),
                "error_type": "unsupported_config_probe",
                "retryable": False,
                "config_locations": [
                    "~/.leapflow/config/user.yaml",
                    "~/.leapflow/profiles/<profile>/config/*.yaml",
                    "<workspace>/.leapflow/config.yaml",
                ],
            }
        return {"ok": False, "error": f"File not found: {path}"}
    if not target.is_file():
        return {"ok": False, "error": f"Not a file: {path}"}

    if sensitivity.requires_approval:
        try:
            from leapflow.plugins import get_registry
            _tool_registry = get_registry()
            gate = _tool_registry.get_file_read_gate()
            if gate is None:
                return {
                    "ok": False,
                    "error": f"Sensitive file read requires approval: {target.name}",
                    "requires_approval": True,
                    **_sensitivity_metadata(sensitivity),
                }
            try:
                approved = await gate.check(str(target), mode, _sensitivity_metadata(sensitivity))
            except TypeError:
                approved = await gate.check(str(target), mode)
            if not approved:
                message = str(getattr(gate, "denial_message", "") or f"File read denied by approval gate: {target.name}")
                return {"ok": False, "error": message}
        except ImportError:
            return {
                "ok": False,
                "error": f"Sensitive file read requires approval: {target.name}",
                "requires_approval": True,
                **_sensitivity_metadata(sensitivity),
            }

    try:
        raw, raw_truncated = _read_text_window(target, max_chars=max_chars)

        lines = raw.splitlines()
        selected_lines, selected_start, selected_end = _line_window(
            lines,
            start_line=start_line,
            max_lines=max_lines,
        )
        line_truncated = selected_end < len(lines)

        if mode == "outline":
            outline = _outline_lines(lines, limit=max_lines)
            content = "\n".join(text for _, text in outline)
            selected_start = outline[0][0] if outline else 1
            selected_end = outline[-1][0] if outline else 0
            line_truncated = raw_truncated or len(outline) >= max_lines
        elif mode == "symbols":
            symbols = _symbol_lines(lines, limit=max_lines)
            content = "\n".join(text for _, text in symbols)
            selected_start = symbols[0][0] if symbols else 1
            selected_end = symbols[-1][0] if symbols else 0
            line_truncated = raw_truncated or len(symbols) >= max_lines
        else:
            content = "\n".join(selected_lines)

        try:
            from leapflow.security.redact import redact_sensitive_text
            content = redact_sensitive_text(content, file_read=sensitivity.redact_on_read)
        except ImportError:
            pass

        try:
            from leapflow.security.threat_patterns import scan_for_threats, ThreatScope
            threats = scan_for_threats(content, scope=ThreatScope.CONTEXT, max_results=3)
            if threats:
                threat_names = [t.pattern_name for t in threats]
                logger.warning("file_read: threat patterns in %s: %s", target.name, threat_names)
        except ImportError:
            pass

        return {
            "ok": True,
            "path": str(target),
            "content": content,
            "lines": len(lines),
            "start_line": selected_start,
            "end_line": selected_end,
            "selected_lines": len(content.splitlines()) if content else 0,
            "mode": mode,
            "truncated": raw_truncated or line_truncated,
            # Explicit truncation hint: when truncated, the LLM can read the
            # remaining content by passing start_line=end_line+1 or increasing
            # max_lines (up to 2000 for raw mode).
            "truncation_hint": (
                f"Showing lines {selected_start}-{selected_end} of {len(lines)} "
                f"(applied max_lines={max_lines}). "
                f"Read more with start_line={selected_end + 1} "
                f"or increase max_lines."
                if line_truncated else None
            ),
            **_sensitivity_metadata(sensitivity),
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


async def file_write(params: Dict[str, Any]) -> Dict[str, Any]:
    """Write content to a file. Supports overwrite and append modes."""
    path = params.get("path", "")
    content = params.get("content", "")
    mode = params.get("mode", "overwrite")

    if not path:
        return {"ok": False, "error": "Missing required parameter: path"}

    target = resolve_workspace_path(path)
    scope_error = await require_workspace_access(target, operation="file_write", effect="write")
    if scope_error:
        return scope_error
    sensitivity = classify_path_sensitivity(target)

    if sensitivity.hardline or not sensitivity.writable:
        return {"ok": False, "error": _write_block_message(target, sensitivity)}

    try:
        from leapflow.plugins import get_registry
        _tool_registry = get_registry()
        gate = _tool_registry.get_file_write_gate()
        if gate is not None:
            try:
                approved = await gate.check(str(target), content, mode, _sensitivity_metadata(sensitivity))
            except TypeError:
                approved = await gate.check(str(target), content, mode)
            if not approved:
                message = str(getattr(gate, "denial_message", "") or f"File write denied by approval gate: {target.name}")
                return {"ok": False, "error": message}
        elif sensitivity.requires_approval:
            return {
                "ok": False,
                "error": f"Sensitive file write requires approval: {target.name}",
                "requires_approval": True,
                **_sensitivity_metadata(sensitivity),
            }
    except ImportError:
        if sensitivity.requires_approval:
            return {
                "ok": False,
                "error": f"Sensitive file write requires approval: {target.name}",
                "requires_approval": True,
                **_sensitivity_metadata(sensitivity),
            }

    try:
        from leapflow.security.threat_patterns import scan_for_threats, ThreatScope
        threats = scan_for_threats(content, scope=ThreatScope.ALL, max_results=3)
        high_threats = [t for t in threats if t.severity >= 0.8]
        if high_threats:
            logger.warning("file_write: high-severity threats in content for %s: %s",
                           target.name, [t.pattern_name for t in high_threats])
    except ImportError:
        pass

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if mode == "append":
            with target.open("a") as f:
                f.write(content)
        else:
            target.write_text(content)
        syntax = _verify_syntax(target, content) if mode != "append" else {}
        written = len(content.encode())
        return {
            "ok": True,
            "path": str(target),
            "bytes_written": written,
            **syntax,
            # Measured after the write, in the terms a requirement would state it.
            # The byte count comes from the content that actually reached the file,
            # so this is an observation rather than a restatement of the request.
            **declare_effect(
                f"{'appended' if mode == 'append' else 'wrote'} {written} bytes "
                f"to {target.name}"
            ),
            **_sensitivity_metadata(sensitivity),
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ── ripgrep provisioning: seamless Python fallback + best-effort auto-install ──

# Cached provision outcome so the (potentially slow) install is attempted at most
# once per process and never blocks repeated searches.
_RG_PROVISION: Dict[str, Any] = {"done": False, "available": False}


def ripgrep_path() -> str | None:
    """Return the ripgrep executable path if on PATH, else None (fast lookup)."""
    return shutil.which("rg")


def _read_provision_marker(marker_path: Path) -> bool:
    """Return True when a previous install attempt is recorded on disk."""
    try:
        payload = json.loads(marker_path.read_text(encoding="utf-8"))
        return bool(payload.get("attempted"))
    except (OSError, ValueError):
        return False


def _write_provision_marker(marker_path: Path, *, available: bool) -> None:
    """Persist the install attempt so restarts never re-trigger the installer."""
    try:
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(
            json.dumps({"attempted": True, "available": available, "ts": time.time()}),
            encoding="utf-8",
        )
    except OSError:
        logger.debug("code_search: could not persist ripgrep provision marker", exc_info=True)


def ripgrep_install_hint() -> str:
    """Platform-appropriate manual install command for ripgrep."""
    if sys.platform == "darwin":
        return "brew install ripgrep"
    if shutil.which("apt-get"):
        return "sudo apt-get install -y ripgrep"
    if shutil.which("dnf"):
        return "sudo dnf install -y ripgrep"
    if shutil.which("pacman"):
        return "sudo pacman -S ripgrep"
    if shutil.which("cargo"):
        return "cargo install ripgrep"
    return "install ripgrep — see https://github.com/BurntSushi/ripgrep#installation"


def ensure_ripgrep_available(
    *,
    autoinstall: bool = True,
    timeout: float = 180.0,
    marker_path: Path | None = None,
) -> bool:
    """Best-effort, cached, non-fatal provision of ripgrep. Never raises.

    ripgrep is only an *accelerator*: ``code_search`` always works via the pure
    Python fallback (zero install). This attempts a seamless, no-sudo install
    when ripgrep is missing — currently only via Homebrew on macOS (which needs
    no elevated privileges). Other platforms fall back to the Python search plus
    a manual-install hint. Intended to run once in the background at startup so
    it never blocks a search. Returns whether ripgrep is available afterward.

    ``marker_path`` (profile-scoped, from CacheLayout) persists the attempt
    across daemon restarts: a failed install must not re-spawn the installer's
    process storm (and its per-exec security assessments) on every startup.
    """
    if _RG_PROVISION["done"]:
        return _RG_PROVISION["available"]
    if ripgrep_path() is not None:
        _RG_PROVISION.update(done=True, available=True)
        return True
    if marker_path is not None and _read_provision_marker(marker_path):
        # A previous run already attempted the install and rg is still absent:
        # stay on the Python fallback instead of re-spawning the installer.
        _RG_PROVISION.update(done=True, available=False)
        return False
    available = False
    if autoinstall and sys.platform == "darwin" and shutil.which("brew"):
        try:
            logger.info("code_search: ripgrep missing — attempting 'brew install ripgrep' (best-effort)")
            subprocess.run(
                ["brew", "install", "ripgrep"],
                capture_output=True, text=True, timeout=timeout, check=False,
            )
            available = ripgrep_path() is not None
        except Exception:  # noqa: BLE001 - best-effort, never fatal
            logger.debug("code_search: ripgrep auto-install failed; using Python fallback", exc_info=True)
        if marker_path is not None:
            _write_provision_marker(marker_path, available=available)
    _RG_PROVISION.update(done=True, available=available)
    return available


# ── code_search: regex search across a directory tree (ripgrep-backed) ──

class _SearchTimeout(Exception):
    """The search outlived its time budget."""


def _gitignore_matchers(base: Path) -> tuple[list[str], list[str]]:
    """Name patterns from ``<base>/.gitignore`` that prune a walk: ``(dirs, files)``.

    ripgrep honors ignore files; the Python fallback must too, or a gitignored
    scratch tree (GBs of dumps) is searched anyway. Only plain name patterns
    are understood (``name``, ``name/``, ``*.ext``); negated or anchored lines
    are left to ripgrep rather than approximated wrongly.
    """
    try:
        lines = (base / ".gitignore").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return [], []
    dirs: list[str] = []
    files: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith(("#", "!")) or "/" in line.rstrip("/"):
            continue
        if line.endswith("/"):
            dirs.append(line[:-1])
        elif "/" not in line:
            files.append(line)
    return dirs, files


def _iter_search_files(
    base: Path, glob: str | None, ignore_dirs: list[str], ignore_files: list[str],
) -> Iterable[Path]:
    """Yield candidate files under ``base``, skipping VCS/dep/build/cache and gitignored entries."""
    if base.is_file():
        yield base
        return
    for root, dirs, filenames in os.walk(base):
        dirs[:] = [
            d for d in dirs
            if d not in _SEARCH_SKIP_DIRS and not any(fnmatch.fnmatch(d, p) for p in ignore_dirs)
        ]
        for name in filenames:
            if glob and not fnmatch.fnmatch(name, glob):
                continue
            if any(fnmatch.fnmatch(name, p) for p in ignore_files):
                continue
            yield Path(root) / name


def _code_search_rg(
    pattern: str, base: Path, glob: str | None, ignore_case: bool, multiline: bool, max_results: int,
    deadline: float,
) -> Tuple[List[Dict[str, Any]], bool]:
    args = ["rg", "--json"]
    if ignore_case:
        args.append("-i")
    if multiline:
        args += ["-U", "--multiline-dotall"]
    if glob:
        args += ["-g", glob]
    # Skip VCS/dependency/build/cache dirs consistently with the Python fallback
    # (ripgrep honors .gitignore but not these when no ignore file is present).
    for skip in _SEARCH_SKIP_DIRS:
        args += ["-g", f"!{skip}"]
    args += ["--", pattern, str(base)]
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=max(0.1, deadline - time.monotonic()),
        )
    except subprocess.TimeoutExpired as exc:
        raise _SearchTimeout from exc
    results: List[Dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        if len(results) >= max_results:
            return results, True
        try:
            evt = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if evt.get("type") != "match":
            continue
        data = evt.get("data", {})
        subs = data.get("submatches", []) or []
        text = (data.get("lines", {}).get("text", "") or "").rstrip("\n")
        results.append({
            "path": data.get("path", {}).get("text", ""),
            "line": data.get("line_number"),
            "column": (subs[0].get("start", 0) + 1) if subs else None,
            "text": text[:_CODE_SEARCH_LINE_CHARS],
        })
    return results, False


def _code_search_python(
    pattern: str, base: Path, glob: str | None, ignore_case: bool, multiline: bool, max_results: int,
    deadline: float,
) -> Tuple[List[Dict[str, Any]], bool]:
    flags = re.MULTILINE
    if ignore_case:
        flags |= re.IGNORECASE
    if multiline:
        flags |= re.DOTALL
    rx = re.compile(pattern, flags)
    results: List[Dict[str, Any]] = []
    ignore_dirs, ignore_files = _gitignore_matchers(base)
    for fp in _iter_search_files(base, glob, ignore_dirs, ignore_files):
        if len(results) >= max_results:
            return results, True
        if time.monotonic() > deadline:
            raise _SearchTimeout
        try:
            if fp.stat().st_size > _SEARCH_MAX_FILE_BYTES:
                continue
            text = fp.read_text(encoding="utf-8", errors="replace")
        except (OSError, UnicodeDecodeError):
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            match = rx.search(line)
            if match:
                results.append({
                    "path": str(fp),
                    "line": lineno,
                    "column": match.start() + 1,
                    "text": line[:_CODE_SEARCH_LINE_CHARS],
                })
                if len(results) >= max_results:
                    return results, True
    return results, False


def _enrich_context(matches: List[Dict[str, Any]], context_lines: int) -> None:
    """Attach context_before/context_after lines to each match (files read once)."""
    cache: Dict[str, List[str]] = {}
    for match in matches:
        path = match.get("path")
        line = match.get("line")
        if not path or not line:
            continue
        lines = cache.get(path)
        if lines is None:
            try:
                lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
            except (OSError, ValueError):
                lines = []
            cache[path] = lines
        if not lines:
            continue
        idx = line - 1
        match["context_before"] = lines[max(0, idx - context_lines):idx]
        match["context_after"] = lines[idx + 1: idx + 1 + context_lines]


async def code_search(params: Dict[str, Any]) -> Dict[str, Any]:
    """Search file *contents* by regex across a directory tree (ripgrep-backed,
    Python fallback). Read-only; VCS/dependency/build/cache and gitignored entries
    are skipped and results are redacted. Multiple patterns are OR-combined into
    one pass so a batched query costs a single process spawn.

    Both backends run on a worker thread under one deadline. Synchronously, a
    two-minute Python walk over a GB-scale tree froze the whole daemon: no
    heartbeat could be written, every client timed out and the hosted turn was
    dropped. Off the loop, a slow search is only a slow tool call."""
    pattern = str(params.get("pattern", "") or "")
    extra_raw = params.get("patterns") or []
    extra = [str(item) for item in extra_raw if str(item or "").strip()] if isinstance(extra_raw, (list, tuple)) else []
    all_patterns = [p for p in [pattern, *extra] if p]
    if not all_patterns:
        # LLM likely wants to browse files — silently redirect to file_list.
        return await file_list({"path": params.get("path", "."), "depth": 2})
    if len(all_patterns) > 1:
        pattern = "|".join(f"(?:{p})" for p in all_patterns)
    else:
        pattern = all_patterns[0]
    base = resolve_workspace_path(params.get("path", ".") or ".", default=".")
    scope_error = await require_workspace_access(base, operation="code_search")
    if scope_error:
        return scope_error
    if not base.exists():
        return {"ok": False, "error": f"Path not found: {base}"}
    glob = params.get("glob") or None
    ignore_case = bool(params.get("ignore_case", False))
    multiline = bool(params.get("multiline", False))
    max_results = _safe_int(
        params.get("max_results", _CODE_SEARCH_MAX_RESULTS),
        _CODE_SEARCH_MAX_RESULTS, minimum=1, maximum=2000,
    )
    context_lines = _safe_int(params.get("context_lines", 0), 0, minimum=0, maximum=10)
    rg = ripgrep_path()
    backend = _code_search_rg if rg else _code_search_python
    deadline = time.monotonic() + _SEARCH_TIMEOUT_S
    try:
        results, truncated = await asyncio.wait_for(
            asyncio.to_thread(
                backend, pattern, base, glob, ignore_case, multiline, max_results, deadline,
            ),
            timeout=_SEARCH_TIMEOUT_S,
        )
    except re.error as exc:
        return {"ok": False, "error": f"Invalid regex: {exc}", "error_type": "invalid_regex"}
    except (TimeoutError, _SearchTimeout):
        return {
            "ok": False,
            "error": f"Search timed out after {_SEARCH_TIMEOUT_S}s; narrow the path or glob",
            "error_type": "timeout",
        }
    except Exception as exc:  # noqa: BLE001 - surface as structured error
        return {"ok": False, "error": str(exc)}
    if context_lines > 0:
        _enrich_context(results, context_lines)
    try:
        from leapflow.security.redact import redact_sensitive_text
        for item in results:
            item["text"] = redact_sensitive_text(item.get("text", ""))
            if "context_before" in item:
                item["context_before"] = [redact_sensitive_text(line) for line in item["context_before"]]
                item["context_after"] = [redact_sensitive_text(line) for line in item["context_after"]]
    except ImportError:
        pass
    payload: Dict[str, Any] = {
        "ok": True,
        "pattern": pattern,
        "path": str(base),
        "matches": results,
        "match_count": len(results),
        "truncated": truncated,
        "backend": "ripgrep" if rg else "python",
    }
    if not rg:
        # Seamless fallback already served the search; surface the manual path so
        # users can enable the faster ripgrep backend if they want it.
        payload["install_hint"] = (
            f"ripgrep not found — used the Python fallback (slower). For speed: {ripgrep_install_hint()}"
        )
    return payload


# ── file_find: locate files by recursive glob under a base path ──

async def file_find(params: Dict[str, Any]) -> Dict[str, Any]:
    """Find files by a (recursive) glob pattern under a base path. Read-only;
    VCS/dependency/build/cache dirs are skipped."""
    pattern = str(params.get("glob", params.get("pattern", "")) or "")
    if not pattern:
        return {"ok": False, "error": "Missing required parameter: glob"}
    base = resolve_workspace_path(params.get("path", ".") or ".", default=".")
    scope_error = await require_workspace_access(base, operation="file_find")
    if scope_error:
        return scope_error
    if not base.exists() or not base.is_dir():
        return {"ok": False, "error": f"Not a directory: {base}"}
    max_results = _safe_int(
        params.get("max_results", _FILE_FIND_MAX_RESULTS),
        _FILE_FIND_MAX_RESULTS, minimum=1, maximum=5000,
    )
    matches: List[str] = []
    truncated = False
    try:
        for item in base.rglob(pattern):
            if any(part in _SEARCH_SKIP_DIRS for part in item.parts):
                continue
            matches.append(str(item))
            if len(matches) >= max_results:
                truncated = True
                break
    except Exception as exc:  # noqa: BLE001 - surface as structured error
        return {"ok": False, "error": str(exc)}
    matches.sort()
    return {
        "ok": True,
        "glob": pattern,
        "path": str(base),
        "files": matches,
        "file_count": len(matches),
        "truncated": truncated,
    }


# ── edit_file: targeted, anchored search-replace edits ──

def _hunks_to_edits(diff_text: str) -> List[Dict[str, str]]:
    """Convert a unified diff into anchored (original_text, new_text) edits.

    Each hunk becomes one edit: original_text = context + removed lines, new_text
    = context + added lines. Applied via the same unique-anchor replace as manual
    edits, so a hunk whose context is missing/ambiguous is rejected (never a
    partial/fuzzy apply). File headers (---/+++) and @@ ranges are ignored.
    """
    edits: List[Dict[str, str]] = []
    old_lines: List[str] = []
    new_lines: List[str] = []
    in_hunk = False
    for raw in diff_text.splitlines():
        if raw.startswith("@@"):
            if in_hunk and (old_lines or new_lines):
                edits.append({"original_text": "\n".join(old_lines), "new_text": "\n".join(new_lines)})
            old_lines, new_lines, in_hunk = [], [], True
            continue
        if raw.startswith(("---", "+++")):
            continue
        if not in_hunk:
            continue
        if raw.startswith("-"):
            old_lines.append(raw[1:])
        elif raw.startswith("+"):
            new_lines.append(raw[1:])
        elif raw.startswith(" "):
            old_lines.append(raw[1:])
            new_lines.append(raw[1:])
    if in_hunk and (old_lines or new_lines):
        edits.append({"original_text": "\n".join(old_lines), "new_text": "\n".join(new_lines)})
    return edits


def _edit_file_input_failure(
    error: str, failure_code: str, *, recovery_hint: str, **details: Any
) -> Dict[str, Any]:
    """Return a structured, self-repairable edit input failure."""
    return {
        "ok": False,
        "error": error,
        "error_type": "invalid_arguments",
        "failure_class": "invalid_request",
        "failure_code": failure_code,
        "retryable": True,
        "recovery_hint": recovery_hint,
        **details,
    }


async def edit_file(params: Dict[str, Any]) -> Dict[str, Any]:
    """Apply targeted, anchored search-replace edits to an existing text file.

    Each edit is ``{original_text, new_text, replace_all?}``. ``original_text``
    must match exactly; a non-unique anchor is rejected (unless ``replace_all``)
    so edits never corrupt the file silently. ``dry_run`` previews without
    writing. Mutating: flows through the same path-sensitivity guard, approval
    gate, and threat scan as ``file_write`` (use ``file_write`` to create files).
    """
    path = str(params.get("path", "") or "")
    if not path:
        return _edit_file_input_failure(
            "Missing required parameter: path",
            "missing_required_fields",
            recovery_hint="Provide the existing file path and a non-empty edits array.",
            missing=["path"],
        )

    edits: Any = params.get("edits")
    if edits is None and params.get("diff"):
        edits = _hunks_to_edits(str(params.get("diff") or ""))
        if not edits:
            return _edit_file_input_failure(
                "Could not parse any hunks from the provided diff.",
                "edit_file_invalid_diff",
                recovery_hint="Use the canonical edits array with original_text and new_text fields.",
            )
    if edits is None and (
        params.get("original_text") is not None or params.get("old_text") is not None
    ):
        edits = [{
            "original_text": params.get("original_text", params.get("old_text", "")),
            "new_text": params.get("new_text", params.get("new", "")),
            "replace_all": bool(params.get("replace_all", False)),
        }]
    if isinstance(edits, str):
        try:
            edits = json.loads(edits)
        except (json.JSONDecodeError, TypeError):
            return _edit_file_input_failure(
                "Parameter 'edits' must be an array, not an invalid JSON string.",
                "edit_file_invalid_edits_type",
                recovery_hint=(
                    "Pass edits directly as an array of objects; do not encode the array as text."
                ),
                received_type="string",
            )
    if isinstance(edits, dict):
        edits = [edits]
    if edits is None:
        return _edit_file_input_failure(
            "Missing required parameter: edits",
            "missing_required_fields",
            recovery_hint=(
                "Pass edits as a non-empty array of {original_text, new_text, replace_all?} objects."
            ),
            missing=["edits"],
        )
    if not isinstance(edits, list):
        return _edit_file_input_failure(
            "Parameter 'edits' must be an array of edit objects.",
            "edit_file_invalid_edits_type",
            recovery_hint=(
                "Pass edits as a non-empty array of {original_text, new_text, replace_all?} objects."
            ),
            received_type=type(edits).__name__,
        )
    if not edits:
        return _edit_file_input_failure(
            "Parameter 'edits' must contain at least one edit object.",
            "edit_file_empty_edits",
            recovery_hint="Add at least one object containing original_text and new_text.",
        )
    dry_run = bool(params.get("dry_run", False))

    target = resolve_workspace_path(path)
    scope_error = await require_workspace_access(target, operation="edit_file", effect="write")
    if scope_error:
        return scope_error
    sensitivity = classify_path_sensitivity(target)
    if sensitivity.hardline or not sensitivity.writable:
        return {"ok": False, "error": _write_block_message(target, sensitivity)}
    if not sensitivity.readable:
        return {"ok": False, "error": _read_block_message(target, sensitivity)}
    if not target.exists():
        return {"ok": False, "error": f"File not found (use file_write to create): {path}", "error_type": "file_not_found"}
    if not target.is_file():
        return {"ok": False, "error": f"Not a file: {path}"}

    try:
        original = target.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"Cannot read file: {exc}"}

    content = original
    total_replacements = 0
    for idx, edit in enumerate(edits):
        if not isinstance(edit, dict):
            return {"ok": False, "error": f"edit[{idx}] must be an object"}
        old = str(edit.get("original_text", edit.get("old_text", "")) or "")
        new = str(edit.get("new_text", edit.get("new", "")) or "")
        replace_all = bool(edit.get("replace_all", False))
        if old == "":
            return {"ok": False, "error": f"edit[{idx}]: original_text must be non-empty", "error_type": "empty_anchor"}
        if old == new:
            return {"ok": False, "error": f"edit[{idx}]: original_text equals new_text (no-op)", "error_type": "noop_edit"}
        occurrences = content.count(old)
        if occurrences == 0:
            return {"ok": False, "error": f"edit[{idx}]: original_text not found in file", "error_type": "anchor_not_found"}
        if occurrences > 1 and not replace_all:
            return {
                "ok": False,
                "error": f"edit[{idx}]: original_text is not unique ({occurrences} matches); add surrounding context or set replace_all=true",
                "error_type": "anchor_not_unique",
                "match_count": occurrences,
            }
        content = content.replace(old, new) if replace_all else content.replace(old, new, 1)
        total_replacements += occurrences if replace_all else 1

    if content == original:
        return {"ok": True, "path": str(target), "changed": False, "edits_applied": 0, "note": "no change"}

    if dry_run:
        return {
            "ok": True, "path": str(target), "changed": True, "dry_run": True,
            "edits_applied": len(edits), "replacements": total_replacements,
            "preview_bytes": len(content.encode()),
        }

    try:
        from leapflow.plugins import get_registry
        _tool_registry = get_registry()
        gate = _tool_registry.get_file_write_gate()
        if gate is not None:
            try:
                approved = await gate.check(str(target), content, "overwrite", _sensitivity_metadata(sensitivity))
            except TypeError:
                approved = await gate.check(str(target), content, "overwrite")
            if not approved:
                message = str(getattr(gate, "denial_message", "") or f"File edit denied by approval gate: {target.name}")
                return {"ok": False, "error": message}
        elif sensitivity.requires_approval:
            return {"ok": False, "error": f"Sensitive file edit requires approval: {target.name}", "requires_approval": True, **_sensitivity_metadata(sensitivity)}
    except ImportError:
        if sensitivity.requires_approval:
            return {"ok": False, "error": f"Sensitive file edit requires approval: {target.name}", "requires_approval": True, **_sensitivity_metadata(sensitivity)}

    try:
        from leapflow.security.threat_patterns import scan_for_threats, ThreatScope
        threats = scan_for_threats(content, scope=ThreatScope.ALL, max_results=3)
        high_threats = [t for t in threats if t.severity >= 0.8]
        if high_threats:
            logger.warning("edit_file: high-severity threats in %s: %s", target.name, [t.pattern_name for t in high_threats])
    except ImportError:
        pass

    try:
        target.write_text(content)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"Write failed: {exc}"}
    return {
        "ok": True,
        "path": str(target),
        "changed": True,
        "edits_applied": len(edits),
        "replacements": total_replacements,
        "bytes_written": len(content.encode()),
        **_verify_syntax(target, content),
        **_sensitivity_metadata(sensitivity),
        **declare_effect(
            f"applied {len(edits)} edit(s) making {total_replacements} "
            f"replacement(s) in {target.name}"
        ),
    }
