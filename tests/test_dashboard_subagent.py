# Copyright (c) Alibaba, Inc. and its affiliates.
"""Core subagent snapshots and RPC remain supported without a Board page."""
from __future__ import annotations

import pytest

from leapflow.engine.subagent import (
    SubagentConfig,
    SubagentManager,
    SubagentResult,
)


# ── get_active_state structure ────────────────────────────────────────────


class StubExecutor:
    """Executor that returns immediately with a controlled result."""

    async def execute_subagent(self, config: SubagentConfig) -> SubagentResult:
        return SubagentResult(
            session_id="sub_test123",
            goal=config.goal,
            summary="Done.",
            status="completed",
            elapsed_s=1.5,
            tool_calls=3,
        )


class FailingExecutor:
    """Executor that always fails."""

    async def execute_subagent(self, config: SubagentConfig) -> SubagentResult:
        return SubagentResult(
            session_id="sub_fail456",
            goal=config.goal,
            summary="Boom",
            status="failed",
            elapsed_s=0.5,
            tool_calls=0,
            error="test_error",
        )


def test_get_active_state_empty():
    """A fresh manager returns the expected empty structure."""
    mgr = SubagentManager(max_depth=2, max_concurrent=3)
    state = mgr.get_active_state()

    assert isinstance(state, dict)
    assert "active" in state and "recent" in state and "stats" in state and "config" in state
    assert state["active"] == []
    assert state["recent"] == []
    assert state["stats"]["total_delegated"] == 0
    assert state["stats"]["completed"] == 0
    assert state["stats"]["failed"] == 0
    assert state["stats"]["avg_duration"] == 0.0
    assert state["stats"]["success_rate"] == 0.0
    assert state["config"]["max_depth"] == 2
    assert state["config"]["max_concurrent"] == 3


@pytest.mark.asyncio
async def test_get_active_state_after_completion():
    """After a successful delegation, stats and recent are updated."""
    mgr = SubagentManager(executor=StubExecutor(), max_depth=2, max_concurrent=3)
    config = SubagentConfig(goal="test task", depth=0)
    result = await mgr.delegate(config)

    assert result.status == "completed"
    state = mgr.get_active_state()
    assert state["stats"]["total_delegated"] == 1
    assert state["stats"]["completed"] == 1
    assert state["stats"]["failed"] == 0
    assert state["stats"]["success_rate"] == 1.0
    assert state["stats"]["avg_duration"] > 0
    assert len(state["recent"]) == 1
    assert state["recent"][0]["status"] == "completed"
    assert state["recent"][0]["goal"] == "test task"
    assert state["active"] == []  # completed, no longer active


@pytest.mark.asyncio
async def test_get_active_state_after_failure():
    """After a failed delegation, stats reflect the failure."""
    mgr = SubagentManager(executor=FailingExecutor(), max_depth=2, max_concurrent=3)
    config = SubagentConfig(goal="fail task", depth=0)
    result = await mgr.delegate(config)

    assert result.status == "failed"
    state = mgr.get_active_state()
    assert state["stats"]["total_delegated"] == 1
    assert state["stats"]["completed"] == 0
    assert state["stats"]["failed"] == 1
    assert state["stats"]["success_rate"] == 0.0
    assert len(state["recent"]) == 1
    assert state["recent"][0]["status"] == "failed"
    assert state["recent"][0].get("error") == "test_error"


@pytest.mark.asyncio
async def test_get_active_state_mixed():
    """Multiple delegations update stats correctly."""
    mgr = SubagentManager(executor=StubExecutor(), max_depth=2, max_concurrent=3)
    await mgr.delegate(SubagentConfig(goal="task 1", depth=0))
    await mgr.delegate(SubagentConfig(goal="task 2", depth=0))

    state = mgr.get_active_state()
    assert state["stats"]["total_delegated"] == 2
    assert state["stats"]["completed"] == 2
    assert len(state["recent"]) == 2
    # Recent is newest-first
    assert state["recent"][0]["goal"] == "task 2"
    assert state["recent"][1]["goal"] == "task 1"


# ── Daemon RPC registration ──────────────────────────────────────────────


def test_subagent_state_rpc_registered():
    """subagent.state is registered in the daemon METHOD_REGISTRY."""
    from leapflow.daemon.protocol import METHOD_REGISTRY

    assert "subagent.state" in METHOD_REGISTRY
    assert METHOD_REGISTRY["subagent.state"] == "subagent_state"
