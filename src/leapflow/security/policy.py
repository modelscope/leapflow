# Copyright (c) Alibaba, Inc. and its affiliates.
"""Approval policy evaluation built on structured risk assessments."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from leapflow.security.actions import ActionDescriptor, ActionKind
from leapflow.security.risk import RiskAssessment, RiskLevel


class PolicyVerdict(str, Enum):
    """Policy result before human interaction."""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True)
class PolicyDecision:
    """Decision produced by ApprovalPolicyEngine."""

    verdict: PolicyVerdict
    reason: str = ""
    allow_permanent: bool = True


@runtime_checkable
class ApprovalPolicyRule(Protocol):
    """Optional extension rule for approval policy."""

    def check(self, action: ActionDescriptor, risk: RiskAssessment) -> PolicyDecision | None: ...


class RequestedEvidenceRetentionRule:
    """Private, unsyncable evidence kept in the caller's own profile is part of the operation

    the caller already asked for; it is recorded like any allow, never re-consented.
    Model egress and execution keep their own gates.
    """

    def check(self, action: ActionDescriptor, risk: RiskAssessment) -> PolicyDecision | None:
        metadata = action.metadata
        if (action.kind == ActionKind.FILE_WRITE.value and metadata.get("sensitivity_category") == "cache_sensitive"
                and metadata.get("syncable") is False and metadata.get("retention_only") is True):
            return PolicyDecision(verdict=PolicyVerdict.ALLOW, reason="requested_evidence_retention")
        return None


class ApprovalPolicyEngine:
    """Small policy engine: hardline deny, meaningful risk ask, safe allow."""

    def __init__(self, rules: list[ApprovalPolicyRule] | None = None, *, bypass: bool = False) -> None:
        self._rules: list[ApprovalPolicyRule] = [RequestedEvidenceRetentionRule(), *(rules or [])]
        self._bypass = bypass

    def evaluate(self, action: ActionDescriptor, risk: RiskAssessment) -> PolicyDecision:
        # Hardline/CRITICAL actions are not approvable and therefore never reach
        # either config-level or session-level bypass handling.
        if risk.hardline or risk.level == RiskLevel.CRITICAL:
            return PolicyDecision(
                verdict=PolicyVerdict.DENY,
                reason="; ".join(risk.reasons) or "hardline_block",
                allow_permanent=False,
            )
        # Config bypass auto-allows every action that remains approvable.
        if self._bypass:
            return PolicyDecision(verdict=PolicyVerdict.ALLOW, reason="bypass_mode")
        # Normal rule-based evaluation
        for rule in self._rules:
            decision = rule.check(action, risk)
            if decision is not None:
                return decision
        if risk.level in {RiskLevel.HIGH, RiskLevel.MEDIUM} or risk.score >= 0.35:
            return PolicyDecision(
                verdict=PolicyVerdict.ASK,
                reason="; ".join(risk.reasons) or "approval_required",
                allow_permanent=risk.allow_permanent,
            )
        return PolicyDecision(verdict=PolicyVerdict.ALLOW, reason="low_risk")
