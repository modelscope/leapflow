# Copyright (c) Alibaba, Inc. and its affiliates.
"""The narrow port through which one tool runs its declared child tools.

A composite tool (an execution recipe) never calls raw handlers or services:
each child call goes back through the session's ordinary tool dispatch, so it
keeps argument validation, the execution ledger, action evidence, interceptors,
governance and post-processing. The port is carried by the per-call tool
execution context and is valid only while its parent invocation runs.

A tool declares the children it may invoke in ``x_leapflow["child_tools"]``.
During one child dispatch the child's name is admitted through an
invocation-scoped overlay; the primary model's active tool set, schemas and
prefix commitment are never touched. Under the legacy admission policy the
overlay has no effect because every catalog tool is already admitted.

A composite also declares in ``x_leapflow["timeout_s"]`` the budget its children
may spend in one invocation, so the engine never cuts it off with a default
sized for single tools; each child still runs under its own budget.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterable, Iterator, Mapping, Protocol, runtime_checkable

CHILD_TOOLS_KEY = "child_tools"
TIMEOUT_KEY = "timeout_s"

_child_admission: ContextVar[frozenset[str]] = ContextVar(
    "leapflow_child_admission", default=frozenset()
)


@runtime_checkable
class ToolInvoker(Protocol):
    """Run one declared child tool through the caller's ordinary dispatch."""

    async def invoke(
        self, name: str, arguments: Mapping[str, Any], *, call_id: str
    ) -> Mapping[str, Any]: ...


def _metadata(definition: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """A tool definition's ``x_leapflow`` declaration (OpenAI shape or bare function)."""
    function = definition.get("function", definition) if isinstance(definition, Mapping) else None
    metadata = function.get("x_leapflow") if isinstance(function, Mapping) else None
    return metadata if isinstance(metadata, Mapping) else {}


def declared_child_tools(definition: Mapping[str, Any] | None) -> frozenset[str]:
    """The child tool names a tool definition (OpenAI shape or bare function) declares."""
    if not isinstance(definition, Mapping):
        return frozenset()
    names = _metadata(definition).get(CHILD_TOOLS_KEY)
    if not isinstance(names, (list, tuple, frozenset, set)):
        return frozenset()
    return frozenset(str(name) for name in names if isinstance(name, str) and name)


def declared_timeout(definition: Mapping[str, Any] | None) -> float | None:
    """The positive finite whole-invocation budget a tool declares, else ``None``."""
    value = _metadata(definition).get(TIMEOUT_KEY)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return None
    return float(value)


def current_child_admission() -> frozenset[str]:
    """Names admitted for the child dispatch currently in progress (usually empty)."""
    return _child_admission.get()


@contextmanager
def admit_children(names: Iterable[str]) -> Iterator[None]:
    """Admit *names* for the duration of one child dispatch only."""
    token = _child_admission.set(frozenset(names))
    try:
        yield
    finally:
        _child_admission.reset(token)
