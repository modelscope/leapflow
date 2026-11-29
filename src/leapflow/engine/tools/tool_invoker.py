# Copyright (c) Alibaba, Inc. and its affiliates.
"""Caller-bound :class:`ToolInvoker` adapter over the session's ordinary dispatch.

The adapter adds no inference, approval policy, recovery coordinator or provider
knowledge. It only decides whether one child call is admissible for its parent
invocation, gives the child a stable parent-derived call ID, admits the child's
name for that one dispatch, and keeps a small record of every child it started,
so a cancelled parent still reports which children may have taken effect.

Admission of a child requires all of:

- the parent invocation is still live (``close()`` has not been called);
- the child is not the parent itself and declares no children of its own;
- the parent declared the child in ``x_leapflow["child_tools"]``;
- the child is present in the frame catalog (a restricted subframe that lacks
  it gets the existing ``capability_unavailable`` envelope before any effect);
- the child call ID is well formed and not reused within the invocation.
"""
from __future__ import annotations

import asyncio
import copy
import re
from dataclasses import asdict
from typing import Any, Awaitable, Callable, Iterable, Mapping

from leapflow.domain.tool_invoker import admit_children, declared_child_tools

Dispatch = Callable[[dict[str, Any], str], Awaitable[Mapping[str, Any]]]
"""``(tool_call, tool_call_id) -> result``; the session's ledgered tool dispatch."""

Catalog = Callable[[], Iterable[Mapping[str, Any]]]
"""The tool definitions visible in the producing frame."""

_CALL_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def _definition_name(definition: Mapping[str, Any]) -> str:
    function = definition.get("function", definition)
    return str(function.get("name") or "") if isinstance(function, Mapping) else ""


def _execution_policy(definition: Mapping[str, Any]) -> str:
    function = definition.get("function", definition)
    metadata = function.get("x_leapflow") if isinstance(function, Mapping) else None
    return str(metadata.get("execution_policy") or "") if isinstance(metadata, Mapping) else ""


class ScopedToolInvoker:
    """Run declared child tools of one parent invocation through ordinary dispatch."""

    def __init__(
        self,
        *,
        dispatch: Dispatch,
        catalog: Catalog,
        parent_name: str,
        parent_call_id: str,
        declared: Iterable[str],
        session_id: str = "",
    ) -> None:
        self._dispatch = dispatch
        self._catalog = catalog
        self._parent_name = parent_name
        self._parent_call_id = parent_call_id or f"{parent_name}-call"
        self._declared = frozenset(declared)
        self._session_id = session_id
        self._closed = False
        self._used: set[str] = set()
        self._children: list[dict[str, Any]] = []

    @classmethod
    def for_parent(
        cls,
        definition: Mapping[str, Any] | None,
        *,
        dispatch: Dispatch,
        catalog: Catalog,
        parent_call_id: str,
        session_id: str = "",
    ) -> ScopedToolInvoker | None:
        """An invoker for a parent that declares children, otherwise ``None``."""
        declared = declared_child_tools(definition)
        if not declared or definition is None:
            return None
        return cls(
            dispatch=dispatch, catalog=catalog, parent_name=_definition_name(definition),
            parent_call_id=parent_call_id, declared=declared, session_id=session_id,
        )

    @property
    def declared(self) -> frozenset[str]:
        return self._declared

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """End the parent invocation; later child calls are refused before any effect."""
        self._closed = True

    def children(self) -> tuple[dict[str, Any], ...]:
        """A detached record of every child started by this invocation."""
        return tuple(copy.deepcopy(child) for child in self._children)

    async def invoke(
        self, name: str, arguments: Mapping[str, Any], *, call_id: str
    ) -> Mapping[str, Any]:
        definition, refusal = self._admit(name, call_id)
        if refusal is not None:
            return refusal
        child_id = f"{self._parent_call_id}/{call_id}"
        self._used.add(call_id)
        child: dict[str, Any] = {"call_id": child_id, "tool": name, "status": "running"}
        self._children.append(child)
        try:
            with admit_children((name,)):
                result = await self._dispatch(
                    {"name": name, "arguments": dict(arguments)}, child_id
                )
        except asyncio.CancelledError:
            # A cancelled child is never an unexecuted one: unless it is a pure
            # read, its effect is unknown and the caller must not assume otherwise.
            child["status"] = "cancelled"
            child["side_effect_state"] = (
                "none" if _execution_policy(definition) == "read_only" else "unknown"
            )
            raise
        except Exception as exc:
            child["status"] = "failed"
            child["side_effect_state"] = "unknown"
            child["error"] = str(exc)[:200]
            raise
        shaped = dict(result) if isinstance(result, Mapping) else {
            "ok": False, "error": f"Child tool {name!r} returned a non-mapping result",
        }
        child["status"] = "succeeded" if shaped.get("ok", True) is not False else "failed"
        for key in ("side_effect_state", "execution_status", "run_id", "failure_code"):
            if shaped.get(key) not in (None, ""):
                child[key] = shaped[key]
        return shaped

    def _admit(
        self, name: str, call_id: str
    ) -> tuple[Mapping[str, Any], Mapping[str, Any] | None]:
        if self._closed:
            return {}, self._refused(name, "child_invoker_expired",
                                     "The parent invocation has ended; child calls are no longer admitted.")
        if name == self._parent_name:
            return {}, self._refused(name, "child_recursion", "A tool cannot invoke itself.")
        if name not in self._declared:
            return {}, self._refused(
                name, "child_undeclared",
                f"Tool {self._parent_name!r} does not declare child tool {name!r}.")
        if not isinstance(call_id, str) or not _CALL_ID.match(call_id) or call_id in self._used:
            return {}, self._refused(
                name, "child_call_id_invalid",
                "Each child call needs a distinct ID of letters, digits and _.:- (max 64).")
        definition = next(
            (item for item in self._catalog() if _definition_name(item) == name), None
        )
        if definition is None:
            return {}, self._refused(
                name, "capability_unavailable",
                f"Tool '{name}' is not loaded in this frame.", category="capability_unavailable")
        if declared_child_tools(definition):
            return {}, self._refused(
                name, "child_nesting_unsupported", "Composite tools cannot be nested.")
        return definition, None

    def _refused(
        self, name: str, code: str, message: str, *, category: str = "child_invocation_refused"
    ) -> dict[str, Any]:
        from leapflow.engine.recovery.failure_envelope import (
            FailureContext, FailureEnvelope, FailureSource, Recoverability,
        )

        envelope = FailureEnvelope.create(
            source=FailureSource.TOOL, category=category, failure_class="invalid_request",
            failure_code=code, message=message, recoverability=Recoverability.NON_RECOVERABLE,
            context=FailureContext(tool_name=name, session_id=self._session_id),
        )
        return {
            "ok": False, "error_type": category, "failure_envelope": asdict(envelope),
            "failure_code": code, "failure_class": "invalid_request", "error": message,
            "recoverable": False, "counts_as_failure": False, "side_effect_state": "none",
            "parent_tool": self._parent_name,
        }
