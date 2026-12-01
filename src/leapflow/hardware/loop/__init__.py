# Copyright (c) Alibaba, Inc. and its affiliates.
"""Bounded OODA frames for hardware tasks: observe, orient, decide, act, feedback.

A host-side library used by recipe plugins. It is not exposed to the model as
a tool: a loop the model could author would widen the approval surface, while a
declared loop runs inside one envelope the model asked for once.
"""
from leapflow.hardware.loop.contract import (
    Attempt,
    ChildCall,
    Decision,
    LoopBudget,
    LoopError,
    LoopHalt,
    LoopSpec,
    Note,
    Progress,
    RunOutcome,
    parse_budget,
)
from leapflow.hardware.loop.deciders import Decider, NativeDecider, PolicyDecider, ServiceDecider
from leapflow.hardware.loop.supervisor import Cycle, LoopResult, LoopSupervisor, aggregate_effect
from leapflow.hardware.loop.verifiers import GripperEmpty, confirm_goal

__all__ = [
    "Attempt", "ChildCall", "Cycle", "Decision", "Decider", "GripperEmpty", "LoopBudget", "LoopError",
    "LoopHalt", "LoopResult", "LoopSpec", "LoopSupervisor", "NativeDecider", "Note", "PolicyDecider",
    "Progress", "RunOutcome", "ServiceDecider", "aggregate_effect", "confirm_goal", "parse_budget",
]
