# Copyright (c) Alibaba, Inc. and its affiliates.
"""Per-ID specialist onboarding through the existing configuration control plane."""
from __future__ import annotations

import asyncio
import re
from typing import Any

from leapflow.llm.services.config import declarations, parse_services
from leapflow.llm.services.protocol import ServiceError, canonical
from leapflow.tools import config_tools
from leapflow.tools.execution_context import current_tool_context
from leapflow.tools.model_fixture import check_inline_fixture
from leapflow.tools.model_tools import failure_payload


_LIMITATIONS = [
    "Configuration and API checks do not qualify physical execution or native model semantics.",
    "Primary chat model and credentials are unchanged; stop affects only this owner's serving process.",
    "Inline checks are text-only. Use model_query with owned session artifact IDs for images.",
]


def _validate(args: dict[str, Any]) -> tuple[str, str, dict[str, Any] | None]:
    if not isinstance(args, dict) or set(args) - {"operation", "service_id", "declaration", "case"}:
        raise ValueError("Use operation, service_id, declaration or case; paths and scopes are not accepted")
    if len(canonical(args).encode("utf-8")) > 65536:
        raise ValueError("Model service configuration input exceeds 64 KiB")
    operation, service_id = args.get("operation"), args.get("service_id", "")
    if operation not in {"show", "set", "unset", "check", "enable", "disable", "prepare", "download", "serve", "status", "stop"}:
        raise ValueError("Unsupported model catalog or lifecycle operation")
    if not isinstance(service_id, str) or (service_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", service_id)):
        raise ValueError("Use a catalog service ID, not a path")
    if operation in {"set", "unset", "enable", "disable", "prepare", "download", "serve", "status", "stop"} or "case" in args:
        if not service_id:
            raise ValueError("This operation requires exactly one service_id")
    if ("declaration" in args) != (operation == "set"):
        raise ValueError("Only set accepts and requires a declaration")
    if "case" in args and operation != "check":
        raise ValueError("Only check accepts an explicitly supplied inline case")
    validated = None
    if operation == "set":
        specs = parse_services({service_id: args["declaration"]})
        status = config_tools._service().model_service_admission(specs)["services"][0]
        problem = status["capability_problem"]
        if problem:
            raise ServiceError(f"Service admission refused ({problem}); choose a registered compatible capability/output mode",
                               service_id=service_id, code="model_provider_unavailable" if problem == "provider_unavailable"
                               else "model_invalid_configuration")
        validated = declarations(specs)[service_id]
    return operation, service_id, validated


async def _check_inline(service_id: str, case: Any) -> dict[str, Any]:
    context = current_tool_context()
    if context is None or not context.session_id or not callable(getattr(context.orchestrator, "evaluate", None)):
        raise ServiceError("Inline API check requires an active governed session", code="permission_denied", category="security")
    owner = getattr(config_tools._context_ref, "model_services", None)
    owned = owner is None
    if owned:
        from dataclasses import replace
        from leapflow.llm.services.runtime import ModelServiceRuntime

        settings = config_tools._active_settings()
        specs = parse_services(await asyncio.to_thread(config_tools._service().model_services))
        owner = ModelServiceRuntime.from_settings(replace(settings, llm_services=specs))
    try:
        return await check_inline_fixture(owner, service_id, case, gate=context.orchestrator)
    finally:
        if owned:
            await owner.aclose()


async def _publish_saved(service: Any, mutation: Any, operation: str, service_id: str) -> dict[str, Any]:
    """Report durable commit separately from fallible runtime/read-back publication."""
    result = {"ok": mutation.ok, "saved": bool(mutation.ok), "operation": operation,
              "service_id": service_id, "changed_keys": list(mutation.changed_keys),
              "scope": "profile", "side_effect_state": "committed" if mutation.ok and mutation.changed_keys else "none",
              "endpoint_probed": False, "physical_authority": False, "limitations": _LIMITATIONS}
    reloaded = config_tools._reload_after_write()
    try:
        effective = await asyncio.to_thread(service.model_services)
        owner = getattr(config_tools._context_ref, "model_services", None)
        runtime = owner.describe(service_id) if owner is not None else None
        generation = runtime.get("generation") if runtime is not None else None
        runtime_service = runtime["services"][0] if runtime and runtime["services"] else None
    except (ValueError, OSError, RuntimeError):
        return {**result, "session_reloaded": reloaded, "read_back_status": "unavailable",
                "generation": None, "effective_enabled": None,
                "runtime_publication_confirmed": False, "retryable": False,
                "next_step": "The change was saved. Verify durable configuration and runtime status before making another change."}
    declaration = effective.get(service_id)
    matches = ((declaration is None and runtime_service is None) or
               (declaration is not None and runtime_service is not None
                and declaration.get("enabled", True) == runtime_service["enabled"]))
    published = bool(reloaded and runtime is not None and matches)
    return {**result, "declaration": declaration, "session_reloaded": reloaded,
            "read_back_status": "pass", "generation": generation,
            "effective_enabled": runtime_service["enabled"] if published and runtime_service else None,
            "runtime_publication_confirmed": published,
            "next_step": ("Read back and run a local check; API checks require a supplied case and consent."
                          if published else "The change was saved; runtime reload is not confirmed. Reload at idle before querying the specialist.")}


async def _lifecycle(operation: str, service_id: str) -> dict[str, Any]:
    from leapflow.security.actions import ActionDescriptor, ActionEffect, ActionKind

    owner = getattr(config_tools._context_ref, "model_services", None)
    if owner is None:
        raise ServiceError("A persistent profile model owner is required; use the running TUI/daemon", code="model_owner_unavailable")
    if operation == "status":
        return await owner.model_operation(operation, service_id)
    context = current_tool_context()
    gate = context.orchestrator if context is not None else None
    if context is None or not context.session_id or not callable(getattr(gate, "evaluate", None)):
        raise ServiceError("Model lifecycle changes require a turn-routed approval orchestrator", code="permission_denied", category="security")
    server = owner._deployment._servers.get(service_id)
    pending = owner._deployment._operations.get(service_id)
    spec = owner._specs.get(service_id) or (server.spec if server is not None and operation == "stop" else None)
    if spec is None or operation in {"prepare", "download", "serve"} and not spec.artifact:
        raise ServiceError("Declare the pinned model artifact before preparation/download/serve", code="model_artifact_unavailable")
    if operation == "serve":
        from pathlib import Path
        from leapflow.llm.services.artifact import hash_file, read_manifest

        if spec.runtime is None:
            raise ServiceError("Endpoint is externally managed", code="model_runtime_external")
        path = Path(spec.runtime.executable)
        if not path.is_file() or await asyncio.to_thread(hash_file, path) != spec.runtime.executable_sha256:
            raise ServiceError("Install the pinned runtime explicitly before serving", code="model_runtime_unavailable")
        await asyncio.to_thread(read_manifest, owner._deployment._directory(spec), spec.artifact, verify=True)
    network = operation in {"prepare", "download"}
    if network:
        from importlib.util import find_spec

        module = "huggingface_hub" if spec.artifact.source == "huggingface" else "modelscope_hub"
        if find_spec(module) is None:
            raise ServiceError("Install the configured optional hub SDK explicitly", code="model_artifact_unavailable")
    origin = ("https://huggingface.co" if spec.artifact.source == "huggingface" else "https://modelscope.cn") if network else ""
    descriptor = ActionDescriptor(
        kind=ActionKind.NETWORK_FETCH.value if network else ActionKind.RUNTIME_CONFIGURE.value,
        effect=ActionEffect.WRITE.value if operation == "download" else ActionEffect.READ.value if network else ActionEffect.CONFIGURE.value,
        summary=f"Model {operation}: {service_id}", detail=f"config_model_service {operation} {service_id}",
        resource=origin if network else f"llm.services.{service_id}", session_id=context.session_id, turn_id=context.task_id,
        metadata={"tool": "config_model_service", "operation": operation, "service_id": service_id,
                  "human_review": operation == "download",
                  "artifact_revision": spec.artifact.revision if spec.artifact else "",
                  "repository": spec.artifact.repository if spec.artifact else "", "scope": "profile",
                  "approval_binding": {"purpose": "model_lifecycle", "profile_id": owner._profile_id,
                      "operation": operation, "service_id": service_id,
                      "source": spec.artifact.source if spec.artifact else "",
                      "repository": spec.artifact.repository if spec.artifact else "",
                      "revision": spec.artifact.revision if spec.artifact else "",
                      "required_files": list(spec.artifact.required_files) if spec.artifact else [],
                      "max_bytes": spec.artifact.max_bytes if spec.artifact else 0,
                      "runtime_digest": spec.runtime.executable_sha256 if spec.runtime else "",
                      "pid": server.process.pid if server else None}},
    )
    try:
        verdict = await gate.evaluate(descriptor)
    except Exception as exc:
        raise ServiceError("Model lifecycle approval unavailable", code="permission_denied", category="security") from exc
    if not verdict.approved:
        return failure_payload(ServiceError(verdict.denial_message or verdict.reason, code="permission_denied", category="security")) | {
            "blocks_approval": True, "llm_instruction": "STOP: Do not retry or reroute the denied model lifecycle operation."}
    if operation == "stop":
        if (owner._deployment._servers.get(service_id) is not server
                or owner._deployment._operations.get(service_id) is not pending):
            raise ServiceError("Model ownership changed while awaiting consent; recheck status", code="model_capability_removed")
    elif owner._specs.get(service_id) != spec:
        raise ServiceError("Model declaration changed while awaiting consent; re-admit explicitly", code="model_capability_removed")
    return await owner.model_operation(operation, service_id)


async def config_model_service_handler(args: dict[str, Any]) -> dict[str, Any]:
    """Discover, approve and mutate one specialist; never edit the primary model."""
    try:
        operation, service_id, declaration = await asyncio.to_thread(_validate, args)
        service = config_tools._service()
        if operation in {"prepare", "download", "serve", "status", "stop"}:
            return await _lifecycle(operation, service_id)
        if operation == "check":
            if "case" in args:
                return await _check_inline(service_id, args["case"])
            return {**await asyncio.to_thread(service.check_model_services, service_id), "limitations": _LIMITATIONS}
        catalog = await asyncio.to_thread(service.model_services)
        if service_id and operation != "set" and service_id not in catalog:
            raise ValueError("Unknown model service; use show to discover catalog IDs")
        if operation == "show":
            return {"ok": True, "scope": "profile", "services": {service_id: catalog[service_id]} if service_id else catalog,
                    "endpoint_probed": False, "limitations": _LIMITATIONS}
        denial = await config_tools._approve_write(
            f"llm.services.{service_id}", scope="profile", secret=False, hot_reload="yes",
            tool="config_model_service", service_id=service_id,
            declaration_keys=tuple(sorted(declaration or {})), require_route=True, operation=operation)
        if denial:
            result = failure_payload(ServiceError(denial, service_id=service_id, code="permission_denied", category="security"))
            return {**result, "blocks_approval": True, "llm_instruction":
                    "STOP: Do not retry the denied configuration change or pursue it through another tool."}
        if operation in {"enable", "disable"}:
            mutation = await asyncio.to_thread(service.set_model_service_enabled, service_id, operation == "enable")
        elif operation == "set":
            mutation = await asyncio.to_thread(service.set_model_service, service_id, declaration)
        else:
            mutation = await asyncio.to_thread(service.unset_model_service, service_id)
        return await _publish_saved(service, mutation, operation, service_id)
    except ServiceError as exc:
        return failure_payload(exc)
    except (ValueError, TypeError, RecursionError):
        # Avoid echoing potentially credential-bearing malformed declarations.
        return failure_payload(ServiceError("Invalid model service input; use show and the declared bounded schema",
                                            code="model_invalid_configuration", category="validation")) | {"retryable": True}
    except OSError:
        return failure_payload(ServiceError("Configuration was not saved; inspect storage permissions or contention",
                                            code="config_storage_unavailable", recoverable=True))
