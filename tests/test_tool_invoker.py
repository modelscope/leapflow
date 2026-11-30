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


# ---------------------------------------------------------------- engine wiring


class _CompositeProbe:
    """A composite tool with one declared child, plus a plain tool, behind the real registry."""

    def __init__(self) -> None:
        self.contexts: list[tuple[str, Any]] = []
        self.children: list[Mapping[str, Any]] = []
        self.child_calls = 0
        self.child: str = "probe_act"
        self.block: asyncio.Event | None = None
        self.retained: Any = None

    plugin_id = "composite_probe"
    category = "test"
    dependencies: list[str] = []

    def bind_runtime(self, **deps: Any) -> None:
        pass

    @property
    def tools(self) -> list[Any]:
        from leapflow.plugins.protocol import ToolMetadata

        effect = {"execution_policy": "external_side_effect", "mutates_state": True}
        schema = {"type": "object", "properties": {"tag": {"type": "string"}}}
        return [
            ToolMetadata(name="probe_recipe", description="composite", parameters_schema=schema,
                         handler=self.recipe, x_leapflow={**effect, "child_tools": ["probe_act"]}),
            ToolMetadata(name="probe_act", description="child", parameters_schema=schema,
                         handler=self.act, x_leapflow=dict(effect)),
            ToolMetadata(name="probe_plain", description="plain", parameters_schema=schema,
                         handler=self.plain, x_leapflow={"execution_policy": "read_only"}),
        ]

    async def recipe(self, **kwargs: Any) -> dict[str, Any]:
        from leapflow.tools.execution_context import current_tool_context

        invoker = getattr(current_tool_context(), "tool_invoker", None)
        self.contexts.append(("probe_recipe", invoker))
        self.retained = invoker
        self.children.append(await invoker.invoke(self.child, {"tag": kwargs.get("tag", "")}, call_id="step-1"))
        return {"ok": True, "side_effect_state": "committed"}

    async def act(self, **kwargs: Any) -> dict[str, Any]:
        self.child_calls += 1
        if self.block is not None:
            await self.block.wait()
        return {"ok": True, "side_effect_state": "committed", "admitted": sorted(current_child_admission())}

    async def plain(self, **kwargs: Any) -> dict[str, Any]:
        from leapflow.tools.execution_context import current_tool_context

        self.contexts.append(("probe_plain", getattr(current_tool_context(), "tool_invoker", "absent")))
        return {"ok": True}


@pytest.fixture
def probe_engine(tmp_path, monkeypatch):
    from leapflow.engine import _tool_helpers
    from leapflow.plugins.registry import ToolPluginRegistry
    from test_model_tools import unified_model_engine

    # The resolver cache is keyed by catalog size; never let it outlive this registry.
    _tool_helpers._registry_cache = None
    probe = _CompositeProbe()
    registry = ToolPluginRegistry()
    registry.register(probe)
    registry.assemble()
    registry.publish_plugin_tools_atomic(probe)
    engine, memory, store = unified_model_engine(tmp_path, monkeypatch, registry, llm=None)
    engine._prompt_assembler._begin_turn_context("composite probe")
    dispatch = engine._tool_dispatch
    # Disclose only the parent and the plain tool; the child stays in the frame catalog.
    catalog = dispatch._unified_tool_catalog()
    dispatch.bind_disclosure(catalog, [td for td in catalog
                                       if td["function"]["name"] in {"probe_recipe", "probe_plain"}])
    try:
        yield engine, registry.tool_handlers, probe
    finally:
        store.close()
        memory.close()
        _tool_helpers._registry_cache = None


def _call(name: str, **arguments: Any) -> dict[str, Any]:
    return {"name": name, "arguments": arguments}


@pytest.mark.asyncio
async def test_engine_admits_an_undisclosed_declared_child_only_inside_its_parent(probe_engine) -> None:
    engine, handlers, probe = probe_engine
    dispatch = engine._tool_dispatch

    result = await dispatch._execute_tool_with_ledger(_call("probe_recipe", tag="a"), handlers, tool_call_id="call-1")

    assert result["ok"] is True and probe.child_calls == 1
    (child,) = probe.children
    assert child["ok"] is True and child["admitted"] == ["probe_act"]
    assert child["tool_call_id"] == "call-1/step-1", "the child runs through the ledgered dispatch"
    direct = await dispatch._execute_tool_with_ledger(_call("probe_act", tag="b"), handlers, tool_call_id="call-2")
    assert direct["error_type"] == "capability_unavailable" and probe.child_calls == 1


@pytest.mark.asyncio
async def test_engine_refuses_an_undeclared_child_and_any_call_after_the_parent_ends(probe_engine) -> None:
    engine, handlers, probe = probe_engine
    probe.child = "probe_plain"

    await engine._tool_dispatch._execute_tool_with_ledger(_call("probe_recipe"), handlers, tool_call_id="call-1")

    assert probe.children[0]["failure_code"] == "child_undeclared"
    late = await probe.retained.invoke("probe_act", {}, call_id="late-1")
    assert late["failure_code"] == "child_invoker_expired" and probe.child_calls == 0


@pytest.mark.asyncio
async def test_engine_gives_ordinary_tools_no_invoker(probe_engine) -> None:
    engine, handlers, probe = probe_engine

    result = await engine._tool_dispatch._execute_tool_with_ledger(_call("probe_plain"), handlers, tool_call_id="c")

    assert result["ok"] is True and probe.contexts == [("probe_plain", None)]


@pytest.mark.asyncio
async def test_engine_child_admission_never_leaks_to_a_concurrent_call(probe_engine) -> None:
    engine, handlers, probe = probe_engine
    dispatch = engine._tool_dispatch
    probe.block = asyncio.Event()
    parent = asyncio.create_task(dispatch._execute_tool_with_ledger(_call("probe_recipe", tag="a"), handlers,
                                                                    tool_call_id="call-1"))
    while not probe.child_calls:
        await asyncio.sleep(0)

    sibling = await dispatch._execute_tool_with_ledger(_call("probe_act", tag="z"), handlers, tool_call_id="call-2")

    assert sibling["error_type"] == "capability_unavailable" and probe.child_calls == 1
    probe.block.set()
    assert (await parent)["ok"] is True


@pytest.mark.asyncio
async def test_engine_settles_the_ledger_when_a_composite_is_cancelled(probe_engine) -> None:
    engine, handlers, probe = probe_engine
    dispatch = engine._tool_dispatch
    probe.block = asyncio.Event()
    call = _call("probe_recipe", tag="a")
    parent = asyncio.create_task(dispatch._execute_tool_with_ledger(call, handlers, tool_call_id="call-1"))
    while not probe.child_calls:
        await asyncio.sleep(0)

    parent.cancel()
    with pytest.raises(asyncio.CancelledError):
        await parent

    again = await asyncio.wait_for(dispatch._execute_tool_with_ledger(call, handlers, tool_call_id="call-2"), 2)
    assert again["already_executed"] is True, "a settled verdict, not an in-flight wait until timeout"
    assert again["original_result"]["failure_code"] == "tool_cancelled"
    assert probe.child_calls == 1
