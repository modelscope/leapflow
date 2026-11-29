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
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterable, Iterator, Mapping, Protocol, runtime_checkable

CHILD_TOOLS_KEY = "child_tools"

_child_admission: ContextVar[frozenset[str]] = ContextVar(
    "leapflow_child_admission", default=frozenset()
)


@runtime_checkable
class ToolInvoker(Protocol):
    """Run one declared child tool through the caller's ordinary dispatch."""

    async def invoke(
        self, name: str, arguments: Mapping[str, Any], *, call_id: str
    ) -> Mapping[str, Any]: ...


def declared_child_tools(definition: Mapping[str, Any] | None) -> frozenset[str]:
    """The child tool names a tool definition (OpenAI shape or bare function) declares."""
    if not isinstance(definition, Mapping):
        return frozenset()
    function = definition.get("function", definition)
    metadata = function.get("x_leapflow") if isinstance(function, Mapping) else None
    names = metadata.get(CHILD_TOOLS_KEY) if isinstance(metadata, Mapping) else None
    if not isinstance(names, (list, tuple, frozenset, set)):
        return frozenset()
    return frozenset(str(name) for name in names if isinstance(name, str) and name)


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
