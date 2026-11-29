# Copyright (c) Alibaba, Inc. and its affiliates.
"""The caller-bound ToolInvoker port: admission, child identity, overlay and expiry."""
from __future__ import annotations

import asyncio
from typing import Any, Mapping

import pytest

from leapflow.domain.tool_invoker import (
    ToolInvoker,
    admit_children,
    current_child_admission,
    declared_child_tools,
)
from leapflow.engine.tools.tool_invoker import ScopedToolInvoker


def _definition(name: str, *, policy: str = "", children: tuple[str, ...] = ()) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if policy:
        metadata["execution_policy"] = policy
    if children:
        metadata["child_tools"] = list(children)
    function: dict[str, Any] = {"name": name, "description": name, "parameters": {"type": "object"}}
    if metadata:
        function["x_leapflow"] = metadata
    return {"type": "function", "function": function}


PARENT = _definition("recipe", policy="external_side_effect", children=("act", "advise", "nested", "gone"))
CATALOG = [
    PARENT,
    _definition("act", policy="external_side_effect"),
    _definition("advise", policy="read_only"),
    _definition("nested", children=("act",)),
]


class _Dispatch:
    def __init__(self, result: Mapping[str, Any] | None = None, *, block: asyncio.Event | None = None) -> None:
        self.calls: list[tuple[dict[str, Any], str, frozenset[str]]] = []
        self.result = dict(result or {"ok": True, "side_effect_state": "committed", "run_id": "r1"})
        self.block = block

    async def __call__(self, tool_call: dict[str, Any], tool_call_id: str) -> Mapping[str, Any]:
        self.calls.append((tool_call, tool_call_id, current_child_admission()))
        if self.block is not None:
            await self.block.wait()
        return self.result


def _invoker(dispatch: _Dispatch, catalog: list[dict[str, Any]] | None = None) -> ScopedToolInvoker:
    invoker = ScopedToolInvoker.for_parent(
        PARENT, dispatch=dispatch, catalog=lambda: list(catalog if catalog is not None else CATALOG),
        parent_call_id="call-7", session_id="s1",
    )
    assert invoker is not None
    return invoker


def test_port_is_a_runtime_checkable_protocol() -> None:
    assert isinstance(_invoker(_Dispatch()), ToolInvoker)
    assert getattr(ToolInvoker, "_is_runtime_protocol", False)


def test_declared_children_are_read_from_tool_metadata() -> None:
    assert declared_child_tools(PARENT) == {"act", "advise", "nested", "gone"}
    assert declared_child_tools(PARENT["function"]) == {"act", "advise", "nested", "gone"}
    assert declared_child_tools(_definition("plain")) == frozenset()
    assert declared_child_tools(None) == frozenset()
    assert ScopedToolInvoker.for_parent(_definition("plain"), dispatch=_Dispatch(), catalog=list,
                                        parent_call_id="c") is None


@pytest.mark.asyncio
async def test_child_runs_through_dispatch_with_parent_derived_id_and_scoped_admission() -> None:
    dispatch = _Dispatch()
    invoker = _invoker(dispatch)

    result = await invoker.invoke("act", {"x": 1}, call_id="phase-1")

    assert result["ok"] is True
    (tool_call, child_id, admitted), = dispatch.calls
    assert tool_call == {"name": "act", "arguments": {"x": 1}}
    assert child_id == "call-7/phase-1"
    assert admitted == {"act"}, "only the dispatched child is admitted, only during its dispatch"
    assert current_child_admission() == frozenset()
    assert invoker.children() == ({"call_id": "call-7/phase-1", "tool": "act", "status": "succeeded",
                                   "side_effect_state": "committed", "run_id": "r1"},)


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "call_id", "code"), [
    ("undeclared", "c1", "child_undeclared"),
    ("recipe", "c1", "child_recursion"),
    ("gone", "c1", "capability_unavailable"),
    ("nested", "c1", "child_nesting_unsupported"),
    ("act", "bad id with spaces", "child_call_id_invalid"),
    ("act", "", "child_call_id_invalid"),
])
async def test_inadmissible_children_are_refused_before_any_dispatch(name: str, call_id: str, code: str) -> None:
    dispatch = _Dispatch()

    result = await _invoker(dispatch).invoke(name, {}, call_id=call_id)

    assert result["ok"] is False and result["failure_code"] == code
    assert result["side_effect_state"] == "none"
    assert result["failure_envelope"]["failure_code"] == code
    assert dispatch.calls == []


@pytest.mark.asyncio
async def test_child_absent_from_a_restricted_frame_catalog_is_unavailable() -> None:
    dispatch = _Dispatch()
    invoker = _invoker(dispatch, catalog=[PARENT, _definition("advise", policy="read_only")])

    result = await invoker.invoke("act", {}, call_id="phase-1")

    assert result["error_type"] == "capability_unavailable"
    assert dispatch.calls == []


@pytest.mark.asyncio
async def test_child_call_ids_are_distinct_within_one_invocation() -> None:
    dispatch = _Dispatch()
    invoker = _invoker(dispatch)

    await invoker.invoke("act", {}, call_id="phase-1")
    again = await invoker.invoke("act", {"other": True}, call_id="phase-1")

    assert again["failure_code"] == "child_call_id_invalid"
    assert len(dispatch.calls) == 1


@pytest.mark.asyncio
async def test_an_ended_parent_invocation_admits_no_further_children() -> None:
    dispatch = _Dispatch()
    invoker = _invoker(dispatch)
    invoker.close()

    result = await invoker.invoke("act", {}, call_id="phase-1")

    assert invoker.closed and result["failure_code"] == "child_invoker_expired"
    assert dispatch.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "state"), [("act", "unknown"), ("advise", "none")])
async def test_cancelled_child_is_retained_with_its_possible_effect(name: str, state: str) -> None:
    block = asyncio.Event()
    dispatch = _Dispatch(block=block)
    invoker = _invoker(dispatch)
    task = asyncio.create_task(invoker.invoke(name, {}, call_id="phase-1"))
    while not dispatch.calls:
        await asyncio.sleep(0)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    (child,) = invoker.children()
    assert child["status"] == "cancelled" and child["side_effect_state"] == state
    assert current_child_admission() == frozenset()


def test_admission_overlay_is_scoped_and_nests() -> None:
    assert current_child_admission() == frozenset()
    with admit_children(["a"]):
        assert current_child_admission() == {"a"}
        with admit_children(["b"]):
            assert current_child_admission() == {"b"}
        assert current_child_admission() == {"a"}
    assert current_child_admission() == frozenset()
