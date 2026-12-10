# Copyright (c) Alibaba, Inc. and its affiliates.
"""Progressive declarations through the owning turn's ordinary child tool port.

No hardware transport or readiness action occurs here. Optional scene reads use
only declared passive contracts through the caller's governed child tool port.
Unavailable and compact/legacy contracts remain limitations, not guesses.
"""
from __future__ import annotations

import uuid
from typing import Any, Mapping, Protocol, runtime_checkable

from leapflow.domain.demonstration import DemonstrationUnderstanding, EvidenceLimits, ObservationRefinement
from leapflow.learning.flow_alignment import AlignmentTopology, LiveAlignmentView, passive_observation, project_topology
from leapflow.learning.media_analysis import MediaAnalysisBudget
from leapflow.learning.media_source import MediaImportLimits, MediaSourceError
from leapflow.llm.services.protocol import canonical
from leapflow.tools.execution_context import current_tool_context


@runtime_checkable
class AlignmentCatalog(Protocol):
    async def snapshot(self, understanding: DemonstrationUnderstanding, *, workcell: str,
                       budget: MediaAnalysisBudget) -> AlignmentTopology: ...
    async def expand(self, topology: AlignmentTopology, references: tuple[str, ...], *,
                     budget: MediaAnalysisBudget) -> AlignmentTopology: ...
    async def observe(self, topology: AlignmentTopology, refinement: ObservationRefinement, *,
                      budget: MediaAnalysisBudget) -> LiveAlignmentView: ...


class CallerAlignmentCatalog:
    def __init__(self, limits: MediaImportLimits) -> None:
        self.limits = limits
        self._tools: tuple[Mapping[str, Any], ...] = ()
        self._full_tools: dict[str, Mapping[str, Any]] = {}
        self._cells: dict[str, dict[str, Any]] = {}

    async def _read(self, name: str, arguments: dict[str, Any], budget: MediaAnalysisBudget) -> Mapping[str, Any]:
        context = current_tool_context()
        if context is None or context.tool_invoker is None:
            raise MediaSourceError("catalog_unavailable", "Capability inspection requires the active caller's governed tool port")
        if budget.remaining_reads <= 0:
            raise MediaSourceError("analysis_budget", "Relevant catalog disclosure exhausted the import read budget")
        budget.remaining_reads -= 1
        result = await budget.work.run(context.tool_invoker.invoke(name, arguments, call_id=uuid.uuid4().hex))
        if not result.get("ok"):
            raise MediaSourceError(str(result.get("failure_code") or "catalog_unavailable"),
                                   str(result.get("error") or "Capability declarations are unavailable"),
                                   category=str(result.get("failure_class") or "capability_unavailable"))
        return result

    async def observe(self, topology: AlignmentTopology, refinement: ObservationRefinement, *,
                      budget: MediaAnalysisBudget) -> LiveAlignmentView:
        capability, arguments = passive_observation(topology, refinement)
        if budget.remaining_frames <= 0:
            raise MediaSourceError("analysis_budget", "No shared live frame budget remains")
        result = await self._read(capability.tool_id, {"workcell": capability.workcell,
            "skill": capability.skill_id, "args": arguments, "intent": refinement.question}, budget)
        evidence = result.get("evidence") or {}
        if evidence.get("status") != "retained" or evidence.get("kind") != "image":
            raise MediaSourceError("evidence_unavailable", "The passive read produced no admitted caller-owned image")
        try:
            context_json = canonical(result.get("result") or {})
            if len(context_json.encode()) > self.limits.max_manifest_bytes:
                raise ValueError("Snapshot diagnostics exceed the bounded context")
            budget.admit_media("image", evidence["size_bytes"])
            return LiveAlignmentView("live_" + evidence["observation_id"], evidence["artifact_id"], capability.workcell,
                evidence["observed_at"], evidence["expires_at"], evidence["observation_id"], context_json=context_json)
        except (KeyError, TypeError, ValueError) as exc:
            raise MediaSourceError("invalid_evidence", "Passive image export has invalid bounded provenance") from exc

    def _project(self, workcell: str, limitations: tuple[str, ...]) -> AlignmentTopology:
        return project_topology(self._tools, tuple(self._cells.values()), selected_workcell=workcell,
            limitations=limitations, limits=EvidenceLimits(max_items=self.limits.max_capabilities,
                max_bytes=self.limits.max_manifest_bytes, max_text_chars=self.limits.max_manifest_bytes))

    async def snapshot(self, understanding: DemonstrationUnderstanding, *, workcell: str,
                       budget: MediaAnalysisBudget) -> AlignmentTopology:
        context = current_tool_context()
        if context is None or context.capability_catalog is None:
            raise MediaSourceError("catalog_unavailable", "No caller-qualified capability catalog is bound")
        self._full_tools = {}
        catalog = {str(item.get("function", item).get("name") or ""): item
                   for item in context.capability_catalog()}
        if "" in catalog:
            raise MediaSourceError("catalog_invalid", "A live tool declaration has no exact name")
        # Reuse ordinary ranked retrieval, never classify tasks by actor/verb names.
        if "tool_search" in catalog:
            result = await self._read("tool_search", {"query": understanding.summary,
                "max_results": min(30, self.limits.max_capabilities)}, budget)
            names = {str(item.get("name") or "") for item in result.get("results", ())}
            if not names <= catalog.keys():
                raise MediaSourceError("catalog_invalid", "Capability search returned a foreign tool ID")
            names.update(name for name in ("hw_skill_list", "hw_skill_run") if name in catalog)
            catalog = {name: entry for name, entry in catalog.items() if name in names}
            self._full_tools = dict(catalog)
            cards = {str(item.get("name") or ""): str(item.get("summary") or "")
                     for item in result.get("results", ())}
            # Ranked cards identify candidates; argument schemas are disclosed only
            # for referenced chains. Keep the host envelope for node contracts.
            catalog = {name: entry if name == "hw_skill_run" else {"function": {
                **entry.get("function", entry),
                "description": cards.get(name) or entry.get("function", entry).get("description", ""),
                "parameters": None}} for name, entry in catalog.items()}
            limitations = ("Only bounded task-relevant cards were compared; selected tool contracts require expansion",)
        elif len(catalog) > self.limits.max_capabilities:
            raise MediaSourceError("analysis_budget", "Catalog exceeds the import budget; narrow available capabilities")
        else:
            limitations = ("Ranked task-relevant retrieval is unavailable; only the bounded supplied catalog was compared",)
        self._tools = tuple(catalog.values())
        self._cells = {}
        if "hw_skill_list" in catalog:
            result = await self._read("hw_skill_list", {}, budget)
            for cell in result.get("workcells", ()):
                identity = str(cell.get("workcell") or "")
                if not identity or identity in self._cells:
                    raise MediaSourceError("catalog_invalid", "Workcell IDs are missing or duplicate")
                if not workcell or workcell == identity:
                    self._cells[identity] = dict(cell)
            limitations += tuple("Unavailable capability node: " + str(item.get("node") or item.get("node_id") or "unknown")
                                 for item in result.get("unavailable", ()))
        if workcell and workcell not in self._cells:
            raise MediaSourceError("workcell_unavailable", "The selected workcell is unavailable; no substitute was selected")
        return self._project(workcell, limitations)

    async def expand(self, topology: AlignmentTopology, references: tuple[str, ...], *,
                     budget: MediaAnalysisBudget) -> AlignmentTopology:
        eligible = {item.reference: item for item in topology.capabilities}
        if not set(references) <= eligible.keys():
            raise MediaSourceError("catalog_invalid", "Selected capability detail is outside the compared catalog")
        selected_tools = {eligible[ref].tool_id for ref in references
                          if not eligible[ref].workcell and not eligible[ref].contract_complete}
        self._tools = tuple(self._full_tools.get(str(item.get("function", item).get("name") or ""), item)
                            if str(item.get("function", item).get("name") or "") in selected_tools else item
                            for item in self._tools)
        wanted = sorted({(eligible[ref].workcell, eligible[ref].skill_id) for ref in references
                         if eligible[ref].workcell and not eligible[ref].contract_complete})
        for workcell, skill in wanted:
            result = await self._read("hw_skill_list", {"node": workcell.split("/", 1)[0], "skill": skill}, budget)
            selected = [item for item in result.get("workcells", ()) if item.get("workcell") == workcell]
            if len(selected) != 1:
                raise MediaSourceError("catalog_changed", "Selected workcell disappeared during contract disclosure")
            detail = dict(selected[0])
            old = self._cells[workcell]
            cards = {item["skill_id"]: item for item in old.get("skills", ())}
            cards.update({item["skill_id"]: item for item in detail.get("skills", ())})
            detail["skills"] = list(cards.values())
            self._cells[workcell] = detail
        refreshed = self._project(topology.selected_workcell, topology.limitations)
        if any(not item.contract_complete for item in refreshed.capabilities if item.reference in references):
            return self._project(topology.selected_workcell,
                (*topology.limitations, "Selected host projections omit authoritative node contracts; feasibility remains unassessed"))
        return refreshed
