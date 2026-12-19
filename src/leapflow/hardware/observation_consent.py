# Copyright (c) Alibaba, Inc. and its affiliates.
"""Shared declared-channel observation consent for RPC and tool callers."""
from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from leapflow.security.actions import ActionDescriptor, ActionKind

logger = logging.getLogger(__name__)


def observation_consent_scope(context: Any, channel: Any) -> str:
    """Group only declared local/environment media into reusable session grants."""
    if str(getattr(context, "location", "") or "") != "local":
        return ""
    if str(getattr(channel, "privacy", "") or "") != "environment":
        return ""
    device_class = str(getattr(context, "device_class", "") or "")
    if device_class not in {"camera", "microphone"}:
        return ""
    return f"local-environment:{device_class}"


async def consent_for_observation(
    ctx: Any, registry: Any, device: str, channel: str, *, session_id: str = "",
    existing_only: bool = False, approval_binding: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve the live channel before the existing orchestrator; fail closed."""
    context = registry.context(device)
    target = context.channel(channel) if context is not None else None
    if target is None:
        return {"ok": False, "code": "unknown_channel", "device": device, "channel": channel,
                "error": f"No declared channel {device}.{channel}."}
    if not target.is_privacy_gated:
        return None
    gate = getattr(ctx, "_approval_orchestrator", None)
    if gate is None:
        return {"ok": False, "code": "consent_required", "device": device, "channel": channel,
                "error": "No approval gate is installed, so this preview was refused. This is a configuration fault, not a decision you made."}
    descriptor = ActionDescriptor.device(
        kind=ActionKind.DEVICE_READ.value, device_id=device, channel_id=channel,
        quantity=target.quantity, unit=target.unit, location=getattr(context, "location", ""),
        reversible=True, metadata={"privacy": target.privacy, "representation": target.representation,
            **({"approval_binding": approval_binding} if approval_binding is not None else {})},
    )
    descriptor = replace(descriptor, session_id=session_id)
    consent_scope = observation_consent_scope(context, target)
    if consent_scope:
        descriptor = replace(descriptor, resource=f"observation:{consent_scope}",
                             metadata={**descriptor.metadata, "consent_scope": consent_scope})
    try:
        if existing_only:
            check = getattr(gate, "has_existing_grant", None)
            if callable(check) and check(descriptor):
                return None
            return {"ok": False, "code": "consent_required", "device": device, "channel": channel,
                    "error": "No existing consent for this task. Request preview through the existing approval path."}
        result = await gate.evaluate(descriptor)
    except Exception:
        logger.error("Observation approval gate failed", exc_info=True)
        return {"ok": False, "code": "consent_required", "device": device, "channel": channel,
                "error": "The approval gate failed while assessing this preview, so it was refused."}
    if getattr(result, "approved", False):
        return None
    message = getattr(result, "denial_message", "") or getattr(result, "reason", "")
    return {"ok": False, "code": "consent_required", "device": device, "channel": channel,
            "error": str(message or f"Observing {device}.{channel} needs consent, and it was not given.")}
