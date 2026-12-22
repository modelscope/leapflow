# Copyright (c) Alibaba, Inc. and its affiliates.
"""Per-frame execution state for the agent OODA loop (W4-M1).

An ``AgentLoopFrame`` bundles everything that must be *fresh and isolated* for a
single loop frame. The top-level turn is depth 0; each delegated subagent will
run a deeper frame with its own budget, governance, ledger, commitment, usage
tracker, recovery coordinator, and compressor. Shared, cross-frame services
(LLM, settings, stores, working memory) deliberately do NOT live here -- they
belong in ``AgentLoopServices`` (introduced in M2 alongside the runner).

M1 introduces the value object and its pure depth-governance / tool-filter
helpers only. The runner that consumes a frame (M2/M3) and the child-frame
factory (M4) land in later, separately reviewed steps -- this keeps M1
zero-risk: no engine wiring, no runtime import of the bundled subsystems.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, Literal, Optional, Set

from leapflow.domain.events import RecordScope
from leapflow.domain.skill_types import ResolvedSkillDocument, SkillInvocation, SkillOutcomeEvidence

if TYPE_CHECKING:  # imported lazily; never required at runtime for the value object
    from leapflow.engine.budget import IterationBudget
    from leapflow.engine.context.context_compressor import ContextCompressor
    from leapflow.engine.context.context_control import ContextGovernanceController
    from leapflow.engine.prefix_commitment import PrefixCommitmentController
    from leapflow.engine.recovery.recovery_coordinator import RecoveryCoordinator
    from leapflow.engine.research_ledger import ResearchLedger
    from leapflow.engine.session.task_continuation import TaskContinuation, TerminalRecovery
    from leapflow.engine.recovery.turn_recovery import TurnRecoveryState
    from leapflow.engine.turn_usage import TurnUsageTracker
    from leapflow.engine.tools.tool_execution import ToolExecutionRecord


@dataclass(frozen=True)
class TurnOutcome:
    """Captured visible result; never inferred later from a historical transcript."""

    scope: RecordScope
    workspace_root: str
    turn_id: str
    command_id: str
    request: str
    final_answer: str
    status: Literal["completed", "refused", "cancelled", "failed"]
    executions: tuple[ToolExecutionRecord, ...] = ()
    usage_json: str = "{}"
    context_json: str = "{}"
    skill_invocation: Optional[SkillInvocation] = None
    skill_outcome: Optional[SkillOutcomeEvidence] = None
    task_state: str = ""
    recovery_key: str = ""


@dataclass
class AgentLoopFrame:
    """Isolated per-frame state for one OODA loop (top-level turn or subagent).

    Carries every mutable per-turn subsystem so the same loop can run the
    top-level turn (root frame) or a recursive subagent (a deeper frame with
    fresh subsystems) without cross-frame contamination. Mutable: per-turn
    fields such as ``last_context_snapshot`` are reassigned during the loop.
    """

    user_text: str
    depth: int = 0
    output_sink: Any = None
    # Per-frame subsystems. Optional so the value object and its pure helpers are
    # testable in isolation; the engine constructs frames with all populated.
    budget: "Optional[IterationBudget]" = None
    governance: "Optional[ContextGovernanceController]" = None
    ledger: "Optional[ResearchLedger]" = None
    commitment: "Optional[PrefixCommitmentController]" = None
    usage_tracker: "Optional[TurnUsageTracker]" = None
    recovery: "Optional[TurnRecoveryState]" = None
    compressor: "Optional[ContextCompressor]" = None
    recovery_coordinator: "Optional[RecoveryCoordinator]" = None
    recovery_budget: Optional[Any] = None
    # Per-turn observability / continuity state, reassigned during the loop.
    last_context_snapshot: Dict[str, Any] = field(default_factory=dict)
    last_turn_tool_categories: FrozenSet[str] = frozenset()
    # Progress-gated continuation state (P0): a fingerprint of task progress
    # (ledger findings/questions/decisions + governance evidence/sources) and a
    # count of consecutive rounds without progress. Drives budget extension vs
    # convergence so a productive long task continues while a stalled one stops.
    progress_marker: tuple = ()
    stalled_rounds: int = 0
    # Fingerprints (tool name + canonical arguments) of the successful actions
    # executed this turn. The research/evidence marker only sees file and shell
    # evidence, so without this an execution task (hardware skill runs, writes,
    # app actions) that advances every round reads as stalled.
    executed_calls: Set[str] = field(default_factory=set)
    # Whether the most recent round ran a new successful action (see
    # ``executed_calls``); lets execution progress outweigh a research ledger that
    # already reports no open questions.
    execution_progress: bool = False
    # ``None`` tool_filter means "all tools available"; a set restricts to it.
    tool_filter: Optional[FrozenSet[str]] = None
    enable_thinking: bool = False
    parent_session_id: Optional[str] = None
    # Per-turn identity carried on the frame so a turn's state is fully
    # self-contained (foundation for per-turn concurrency isolation). Populated
    # at frame build; ``_cancel_requested`` is intentionally NOT here — it is a
    # cross-frame signal that must propagate into a running child.
    session_id: str = ""
    turn_id: str = ""
    command_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    skill_invocation: Optional[SkillInvocation] = None
    skill_document: Optional[ResolvedSkillDocument] = None
    terminal_recovery: Optional[TerminalRecovery] = None
    recovery_target: Optional[TaskContinuation] = None
    continuation_context: str = ""
    dismiss_continuation: bool = False

    @property
    def is_root(self) -> bool:
        """Whether this is the top-level (user-facing) frame."""
        return self.depth == 0

    @property
    def child_depth(self) -> int:
        """Depth a child frame spawned from this one would have."""
        return self.depth + 1

    def can_delegate(self, max_depth: int) -> bool:
        """Whether this frame may spawn a child within the depth budget.

        A child at ``child_depth`` is only permitted while it stays strictly
        below ``max_depth`` (depth 0 -> child 1 allowed when max_depth >= 2).
        """
        return self.child_depth < max_depth

    def allows_tool(self, name: str) -> bool:
        """Whether a tool name is permitted in this frame's filter."""
        return self.tool_filter is None or name in self.tool_filter
