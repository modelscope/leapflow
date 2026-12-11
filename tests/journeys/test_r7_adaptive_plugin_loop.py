# Copyright (c) Alibaba, Inc. and its affiliates.
"""R7 — adaptive plugin closed loop through a real daemon.

Phases: a declared missing dependency is resolved and acquired through the real
proposal, generation, validation, and single frozen installation approval path.
The original operation reactivates its document and uses the new tool without
another user prompt. Satisfied resolution is an audited no-op, and governed
disable retires the isolated fixture plugin.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests._harness.cassette_proxy import ScriptedTurn, answer, scripted, tool_call
from tests._harness.journey import JourneyFactory
from tests._harness.leapd import await_for, start_leapd
from tests._harness.media_replay import bind_media_response

SUBJECT_PATHS = (
    "src/leapflow/plugins/",
    "src/leapflow/learning/capability_observation.py",
    "src/leapflow/storage/capability_plan_store.py",
    "src/leapflow/daemon/",
    "src/leapflow/engine/skill_dispatcher.py",
    "src/leapflow/skills/discovery.py",
    "src/leapflow/cli/commands/slash_handlers.py",
)

# The journey exercises daemon/plugin mutation wiring rather than model quality.
LIVE_SIGNAL = False

SESSION = "r7-adaptive-loop"
PLUGIN_ID = "json_pretty_loop_e2e"
TOOL_NAME = "json_pretty_loop_e2e"

PLUGIN_CODE = """from __future__ import annotations

import json
from typing import Any

from leapflow.plugins.protocol import ToolMetadata


async def json_pretty_loop_e2e(text: str = "", **kwargs: Any) -> dict[str, Any]:
    payload = text or kwargs.get("payload") or "{}"
    try:
        parsed = json.loads(str(payload))
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "content": json.dumps(parsed, ensure_ascii=False, indent=2, sort_keys=True)}


class JsonPrettyLoopE2EPlugin:
    @property
    def plugin_id(self) -> str:
        return "json_pretty_loop_e2e"

    @property
    def category(self) -> str:
        return "formatting"

    @property
    def dependencies(self) -> list[str]:
        return []

    @property
    def tools(self) -> list[ToolMetadata]:
        return [
            ToolMetadata(
                name="json_pretty_loop_e2e",
                description="Pretty-print JSON for the adaptive closed-loop journey.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "JSON text to format"}
                    },
                },
                handler=json_pretty_loop_e2e,
                x_leapflow={
                    "category": "formatting",
                    "risk_level": "read_only",
                    "schema_cost": "low",
                    "requires_approval": False,
                },
                provides_capabilities=("json.pretty",),
            )
        ]

    def bind_runtime(self, **deps: Any) -> None:
        return None


plugin = JsonPrettyLoopE2EPlugin()
"""


async def _drive_with_auto_approval(
    client: Any,
    message: str,
    *,
    session_id: str,
    workspace: str,
) -> list[Any]:
    events: list[Any] = []
    async for event in client.engine_chat(message, session_id=session_id, workspace_root=workspace):
        events.append(event)
        if event.type == "approval_request":
            approval = (event.metadata or {}).get("approval") or {}
            pending_id = str(approval.get("pending_id") or "")
            assert pending_id, f"approval event lacked pending_id: {event.metadata}"
            await client.approval_resolve(pending_id, "allow_once", reason="r7 adaptive loop")
    return events


async def _plugin_ids(client: Any) -> set[str]:
    payload = await client.command_execute("plugin list", session_id=SESSION)
    assert payload.get("ok") is True, f"/plugin list failed: {payload}"
    return {str(item.get("plugin_id")) for item in payload.get("plugins") or []}


@pytest.mark.asyncio
async def test_r7_adaptive_plugin_closed_loop(journeys: JourneyFactory) -> None:
    script = scripted(
        tool_call("tool_describe", tool_name="plugin_propose"),
        tool_call(
            "plugin_propose",
            requested_capability=TOOL_NAME,
            plugin_id=PLUGIN_ID,
            proposed_tools=[TOOL_NAME],
            evidence={
                "requirements": [
                    {
                        "capability": TOOL_NAME,
                        "metadata": {"required_tool": TOOL_NAME},
                        "evidence": "Declared r7-workflow dependency",
                    }
                ]
            },
        ),
        ScriptedTurn(
            tool_calls=tuple(
                {"name": "tool_describe", "arguments": {"tool_name": name}}
                for name in ("plugin_generate", "plugin_install", "skill_activate")
            )
        ),
        tool_call("plugin_generate", proposal_id="CURRENT_PROPOSAL"),
        tool_call("plugin_install", proposal_id="CURRENT_PROPOSAL", version_label="r7"),
        ScriptedTurn(
            tool_calls=(
                {
                    "name": "skill_activate",
                    "arguments": {
                        "name": "r7-workflow",
                        "instruction": "Format the original sample JSON.",
                    },
                },
            )
        ),
        ScriptedTurn(
            tool_calls=tuple(
                {"name": "tool_describe", "arguments": {"tool_name": name}}
                for name in (TOOL_NAME, "plugin_propose")
            )
        ),
        ScriptedTurn(
            tool_calls=(
                {"name": TOOL_NAME, "arguments": {"text": '{"b":2,"a":1}'}},
                {"name": "plugin_propose", "arguments": {"requested_capability": "json.pretty"}},
            )
        ),
        answer("Formatted JSON; live resolution is satisfied without another acquisition."),
    )
    script.system_turns[""] = [answer(PLUGIN_CODE)]
    journey = journeys(
        "r7_adaptive_plugin_loop",
        script=script,
        skill_tools={"r7-workflow": (TOOL_NAME,)},
        deadline_s=120.0,
        max_llm_calls=12,
        max_llm_tokens=220_000,
    )
    raw_requests: list[dict[str, Any]] = []
    if not journey.is_live:
        bind_media_response(journey.proxy, raw_requests)
    workspace = journey.workspace("adaptive")
    client = journey.client(timeout_s=180.0)

    with journey.phase("baseline: plugin is absent"):
        assert PLUGIN_ID not in await _plugin_ids(client)

    with journey.phase(
        "one operation: acquire, approve, reactivate and use the missing dependency"
    ):
        events = await _drive_with_auto_approval(
            client,
            '/r7-workflow Format {"b":2,"a":1}; resolve its declared dependency and continue this task.',
            session_id=SESSION,
            workspace=str(workspace),
        )
        proposed = next(
            event
            for event in events
            if event.type == "tool_complete" and event.content == "plugin_propose"
        )
        assert proposed.metadata.get("ok") is True, proposed.metadata
        detail = await client.session_execution_detail(
            SESSION, proposed.metadata["idempotency_key"], workspace_root=str(workspace)
        )
        proposal = detail["execution"]["result"]
        assert proposal["ok"] and proposal["resolution"]["unmet"], proposal
        assert proposal["lifecycle_proposal_id"] and proposal["proposal"]["plugin_id"] == PLUGIN_ID
        generated = next(
            event
            for event in events
            if event.type == "tool_complete" and event.content == "plugin_generate"
        )
        assert generated.metadata.get("ok") is True, generated.metadata
        detail = await client.session_execution_detail(
            SESSION, generated.metadata["idempotency_key"], workspace_root=str(workspace)
        )
        assert (
            detail["execution"]["result"]["lifecycle_proposal_id"]
            == proposal["lifecycle_proposal_id"]
        )
        installed = next(
            event
            for event in events
            if event.type == "tool_complete" and event.content == "plugin_install"
        )
        assert installed.metadata.get("ok") is True, installed.metadata
        detail = await client.session_execution_detail(
            SESSION, installed.metadata["idempotency_key"], workspace_root=str(workspace)
        )
        assert detail["execution"]["result"]["ok"] is True, detail["execution"]["result"]
        assert sum(event.type == "approval_request" for event in events) == 1, events
        assert PLUGIN_ID in await await_for(
            lambda: _plugin_ids(client), timeout_s=10.0, what="installed plugin visible in registry"
        )

        reactivated = next(
            event
            for event in events
            if event.type == "tool_complete" and event.content == "skill_activate"
        )
        assert reactivated.metadata.get("ok") is True, reactivated.metadata
        completed_tools = [event.content for event in events if event.type == "tool_complete"]
        assert (
            completed_tools.index("plugin_install")
            < completed_tools.index("skill_activate")
            < completed_tools.index(TOOL_NAME)
        )
        assert any(
            event.type == "tool_complete"
            and event.content == TOOL_NAME
            and (event.metadata or {}).get("ok") is True
            for event in events
        ), events

    with journey.phase("reinforcement: satisfied live resolution records no duplicate acquisition"):
        completed = next(
            event
            for event in reversed(events)
            if event.type == "tool_complete" and event.content == "plugin_propose"
        )
        assert completed.metadata.get("ok") is True, json.dumps(completed.metadata, default=str)
        detail = await client.session_execution_detail(
            SESSION, completed.metadata["idempotency_key"], workspace_root=str(workspace)
        )
        noop = detail["execution"]["result"]
        assert noop["ok"] and noop["action"] == "no_op" and noop["next_actions"] == [], noop
        assert sum(event.type == "approval_request" for event in events) == 1, events
        assert (
            sum(
                event.type == "tool_complete" and event.content == "plugin_generate"
                for event in events
            )
            == 1
        )
        assert (
            sum(
                event.type == "tool_complete" and event.content == "plugin_install"
                for event in events
            )
            == 1
        )

    with journey.phase("introspection: real decisions reach the command RPC"):
        history = await client.command_execute("plugin plan", "--limit 50", session_id=SESSION)
        latest = await client.command_execute("plugin plan", "--latest", session_id=SESSION)
        assert history.get("ok") and history["view"] == "plugin_plan", history
        assert latest.get("ok") and latest["latest"] == history["records"][0], latest
        assert latest["records"] == [latest["latest"]]
        resolutions = [
            resolution
            for record in history["records"]
            for resolution in record.get("resolutions", [])
        ]
        assert any(
            resolution["requirement"]["capability"] == TOOL_NAME and resolution["unmet"]
            for resolution in resolutions
        ), resolutions
        assert any(
            (resolution.get("selected") or {}).get("candidate", {}).get("tool_name") == TOOL_NAME
            and not resolution["unmet"]
            for resolution in resolutions
        ), resolutions

    with journey.phase(
        "restart: installation and decision history persist without another acquisition"
    ):
        journey.daemon.stop()
        restarted = start_leapd(
            root=journey.daemon.data_dir.parent,
            llm_base_url=journey.proxy.base_url,
            llm_model=journey.daemon.env["LEAPFLOW_LLM_MODEL"],
            profile=journey.daemon.profile,
            extra_env={"LEAPFLOW_HARDWARE_ENABLED": "0"},
        )
        journey.daemon.process = restarted.process
        fresh = restarted.client()
        restored = await fresh.command_execute("plugin plan", "--limit 50", session_id=SESSION)
        assert restored.get("ok"), restored
        # Background trajectory evaluation may use the same provider during shutdown.
        # Unchanged durable decisions, not total inference count, rule out reacquisition.
        assert restored["records"] == history["records"], restored
        assert PLUGIN_ID in await _plugin_ids(fresh)

    with journey.phase("disable: registry strategy removes the plugin from selection"):
        disabled = await fresh.command_execute(
            "plugin disable",
            PLUGIN_ID,
            session_id=SESSION,
            on_stream_event=lambda event: _approve_event(fresh, event),
        )
        assert disabled.get("ok") is True, f"disable failed: {disabled}"
        assert PLUGIN_ID not in await _plugin_ids(fresh)

    journey.finish()


async def _approve_event(client: Any, event: Any) -> None:
    if event.type != "approval_request":
        return
    approval = (event.metadata or {}).get("approval") or {}
    pending_id = str(approval.get("pending_id") or "")
    assert pending_id, f"approval event lacked pending_id: {event.metadata}"
    await client.approval_resolve(pending_id, "allow_once", reason="r7 adaptive loop")
