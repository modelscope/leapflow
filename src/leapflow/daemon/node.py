# Copyright (c) Alibaba, Inc. and its affiliates.
"""Local model control on the existing node owner; no agent or second registry.

The ordinary profile RPC and model configuration commands are reused. LHP remains
hardware-only, and the model-owned binary endpoint opens only on explicit serve.
Source consent travels on its exact setup connection through the same coordinator
as command RPC; neither the Board nor model output gains action authority.
"""
from __future__ import annotations

import asyncio
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict
from typing import Any, AsyncIterator, Awaitable, Callable
from types import SimpleNamespace

from leapflow.config_service import ConfigMutationResult, ConfigService
from leapflow.daemon.approval_coordinator import ApprovalCoordinator, _DaemonApprovalGate
from leapflow.daemon.approval_route import approval_route
from leapflow.daemon.lifecycle import DaemonLock, cleanup_runtime_dir
from leapflow.daemon.server import UnixRpcServer
from leapflow.domain.events import RecordScope
from leapflow.llm.services.composition import compose_model_camera_factory
from leapflow.llm.services.protocol import ServiceError
from leapflow.platform.event_bus import EventBus
from leapflow.security.approval import SessionAwareGate
from leapflow.security.grants import ApprovalAuditLog, JsonApprovalGrantStore
from leapflow.security.orchestrator import ApprovalOrchestrator
from leapflow.security.policy import ApprovalPolicyEngine


class NodeModelControl:
    """One registry and model owner, exposing only profile model configuration."""

    def __init__(self, settings: Any, registry: Any, models: Any, build: Any) -> None:
        from leapflow.hardware.risk import build_risk_classifier

        self.settings, self.registry, self.models, self.build = settings, registry, models, build
        self._approval_coordinator = ApprovalCoordinator()
        layout = settings.profile_layout.approval
        self.context = SimpleNamespace(settings=settings, _hardware_registry=registry, event_bus=EventBus(None, None),
            _approval_orchestrator=ApprovalOrchestrator(
                SessionAwareGate(_DaemonApprovalGate(self._approval_coordinator)),
                risk_classifier=build_risk_classifier(registry),
                policy=ApprovalPolicyEngine(bypass=settings.approval_bypass),
                grants=JsonApprovalGrantStore(layout.grants_path), audit=ApprovalAuditLog(layout.audit_path)))
        models.bind_camera_factory(compose_model_camera_factory(self.context))
        models.bind_media_admission(self)

    async def status(self, session_id: str = "") -> dict[str, Any]:
        # There is no node conversation engine; never adopt or report another caller.
        return {"ok": True, "role": "hardware_node", "build": self.build.to_dict(),
                "session_id": None, "models": self.models.describe(),
                "device_count": len(self.registry.contexts()), "realtime": None}

    async def command_execute(self, name: str, args: str = "", session_id: str = "",
                              workspace_root: str = "") -> dict[str, Any]:
        from leapflow.cli.commands.model_service_config import (
            execute_lifecycle, execute_service_config, parse_service_arguments)
        from leapflow.llm.services.config import parse_services
        from leapflow.utils.shell_lex import split_args

        try:
            tokens = split_args(args)
            if name != "config" or tokens[:2] != ["llm", "services"]:
                raise ValueError("This node owns model configuration only; use the host for agent commands")
            parsed = parse_service_arguments(tokens[2:])
            config = ConfigService(self.settings, hardware_registry=self.registry, model_services=self.models)
            if parsed.service_action in {"prepare", "download", "serve", "status", "stop"}:
                declarations = await asyncio.to_thread(config.model_services)
                self.models.publish(parse_services(declarations))
                result = await execute_lifecycle(self.settings, parsed, client=self.models)
            else:
                result = await asyncio.to_thread(execute_service_config, config, parsed)
                if isinstance(result, ConfigMutationResult):
                    declarations = await asyncio.to_thread(config.model_services)
                    self.models.publish(parse_services(declarations))
                    result = {**asdict(result), "path": str(result.path) if result.path else None}
            return {"ok": result.get("ok", True), "view": "config", "mode": "model_services", "result": result}
        except ValueError as exc:
            return {"ok": False, "view": "config", "message": str(exc)}

    async def approval_resolve(self, pending_id: str, decision: str, reason: str = "") -> dict[str, Any]:
        return await self._approval_coordinator.resolve(pending_id, decision, reason)

    async def approval_status(self) -> dict[str, Any]:
        return self._approval_coordinator.get_status()

    async def shutdown(self, *, reason: str = "node stopping", requested_by: dict[str, Any] | None = None) -> None:
        # The RPC server signals the runtime only after delivering this receipt.
        return None

    @asynccontextmanager
    async def route(self, scope: RecordScope, *, send: Callable[[dict[str, Any]], Awaitable[None]],
                    receive: Callable[[], Awaitable[dict[str, Any]]]) -> AsyncIterator[None]:
        """Relay only this setup's source prompts; disconnect terminally denies them."""
        request_id = "model-admission:" + uuid.uuid4().hex
        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)
        coordinator = self._approval_coordinator
        coordinator.register_route(request_id)
        token = approval_route.set((queue, request_id))

        async def relay() -> None:
            while True:
                chunk = await queue.get()
                approval = chunk.metadata["approval"]
                await send({"kind": "source_consent", "scope": asdict(scope), "approval": approval})
                reply = await receive()
                if (set(reply) != {"kind", "pending_id", "decision"} or reply["kind"] != "source_consent"
                        or reply["pending_id"] != approval["pending_id"]
                        or reply["decision"] not in {"allow_once", "allow_session", "deny"}):
                    raise ServiceError("Source consent reply does not belong to this setup", code="permission_denied", category="security")
                # Reusable consent belongs to the host's exact selected-set grant.
                # Never cache a broader node grant that could skip host admission.
                decision = "deny" if reply["decision"] == "deny" else "allow_once"
                await coordinator.resolve(approval["pending_id"], decision)

        task = asyncio.create_task(relay(), name=request_id)
        def failed(done: asyncio.Task[None]) -> None:
            if not done.cancelled() and done.exception() is not None:
                coordinator.deny_for_queue(queue, reason="media_setup_disconnected")
        task.add_done_callback(failed)
        try:
            yield
            if task.done() and not task.cancelled():
                task.result()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            coordinator.deny_for_queue(queue, reason="media_setup_ended")
            coordinator.unregister_route(request_id)
            approval_route.reset(token)


@asynccontextmanager
async def node_model_control(settings: Any, registry: Any, models: Any, build: Any,
                             stop: asyncio.Event) -> AsyncIterator[NodeModelControl]:
    """Use leapd's profile socket/lock in the node process, never another owner."""
    lock = DaemonLock(settings.runtime_dir / "leapd.lock")
    if not lock.acquire():
        raise ServiceError("Another profile RPC owner is running; drain it before starting this node", code="model_owner_unavailable")
    rpc = task = None
    try:
        service = NodeModelControl(settings, registry, models, build)
        rpc = UnixRpcServer(service, sock_path=settings.runtime_dir / "leapd.sock",
                            runtime_dir=settings.runtime_dir, on_shutdown=stop.set)
        await rpc.start()
        task = asyncio.create_task(rpc.serve_forever(), name="node-model-control")
        def ended(done: asyncio.Task[None]) -> None:
            if not done.cancelled():
                stop.set()
        task.add_done_callback(ended)
        yield service
        if task.done() and not task.cancelled():
            task.result()
    finally:
        async def drain() -> None:
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        async with AsyncExitStack() as cleanup:
            # All closers run even if RPC drain or runtime cleanup fails. Retain
            # the profile lock until socket/task cleanup has actually finished.
            cleanup.callback(lock.release)
            cleanup.callback(cleanup_runtime_dir, settings.runtime_dir)
            cleanup.push_async_callback(drain)
            if rpc is not None:
                cleanup.push_async_callback(rpc.stop)
