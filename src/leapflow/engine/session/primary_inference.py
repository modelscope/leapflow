# Copyright (c) Alibaba, Inc. and its affiliates.
"""Direct primary inference with session-owned replay and attempt accounting."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, AsyncIterator

from leapflow.domain.events import RecordScope
from leapflow.layout import workspace_id_for_path
from leapflow.llm.request_budget import RequestPreparer
from leapflow.llm.services.telemetry import (
    InferenceCapture, ProviderAttempt, current_capture, new_call_id, use_inference_capture,
)

if TYPE_CHECKING:
    from leapflow.engine.engine import AgentEngine

logger = logging.getLogger(__name__)


class PrimaryInference:
    """Read live engine state, but bind replay callbacks to the calling frame."""

    def __init__(self, engine: AgentEngine) -> None:
        self._engine = engine

    def capture(self) -> InferenceCapture:
        engine = self._engine
        contract = engine._current_task_contract
        scope = RecordScope(str(engine._settings.profile or ""),
            workspace_id_for_path(Path(contract.workspace_root if contract else engine._settings.workspace_root)),
            str(engine._current_session_id or ""))
        parent = current_capture()
        owned = parent if parent is not None and parent.scope == scope else None
        return InferenceCapture(scope=scope, task_id=contract.task_id if contract else owned.task_id if owned else "",
            tool_call_id=owned.tool_call_id if owned else "", sink=engine._usage_tracker)

    async def call(self, provider: Any, messages: list[dict[str, Any]], *,
                   inference_tool_call_id: str | None = None, **options: Any) -> Any:
        from leapflow.engine.context.request_admission import request_options

        options = request_options(self._engine, provider, messages, options)
        replay = self._engine._session_persistence._replay
        accept = replay.callback()
        if inference_tool_call_id is None:
            accept(None)
            if isinstance(provider, RequestPreparer):
                options["_on_replay"] = accept
        capture = self.capture()
        if inference_tool_call_id is not None:
            capture.tool_call_id = inference_tool_call_id
        response = None
        failure: BaseException | None = None
        with use_inference_capture(capture):
            fallback = ProviderAttempt(new_call_id(), 1, str(getattr(provider, "active_provider_name", "")),
                                       str(getattr(provider, "model", "")), accounting_level="call_boundary")
            try:
                response = await provider.achat(messages, **options)
                return response
            except BaseException as exc:
                failure = exc
                raise
            finally:
                if not capture.attempts:
                    if response is not None:
                        fallback.response(response)
                    fallback.__exit__(type(failure) if failure else None, failure, None)
                if response is not None and inference_tool_call_id is None:
                    original = getattr(response, "replay", None)
                    if original is not None:
                        accept(original)
                await self._engine._learning_bridge._retain_primary_capture(capture)

    async def stream(self, provider: Any, messages: list[dict[str, Any]], *,
                     accounting: dict[str, Any], **options: Any) -> AsyncIterator[str]:
        from leapflow.engine.context.request_admission import request_options

        options = request_options(self._engine, provider, messages, options)
        accept = self._engine._session_persistence._replay.callback()
        accept(None)
        if isinstance(provider, RequestPreparer):
            options["_on_replay"] = accept
        capture = self.capture()
        with use_inference_capture(capture):
            fallback = ProviderAttempt(new_call_id(), 1, str(getattr(provider, "active_provider_name", "")),
                                       str(getattr(provider, "model", "")), accounting_level="call_boundary")
        stream = None
        failure: BaseException | None = None
        try:
            with use_inference_capture(capture):
                stream = provider.achat_stream(messages, **options).__aiter__()
            while True:
                with use_inference_capture(capture):
                    try:
                        chunk = await stream.__anext__()
                    except StopAsyncIteration:
                        break
                yield chunk
        except BaseException as exc:
            failure = exc
            raise
        finally:
            try:
                with use_inference_capture(capture):
                    close = getattr(stream, "aclose", None)
                    if callable(close):
                        await close()
            except BaseException as exc:
                if failure is None:
                    failure = exc
                    raise
                logger.warning("Provider stream cleanup failed after terminal failure", exc_info=True)
            finally:
                if not capture.attempts:
                    fallback.__exit__(type(failure) if failure else None, failure, None)
                try:
                    last = capture.attempts[-1]
                    accounting.update(usage=json.loads(last.usage_json), model=last.model,
                                      inference_call_id=last.call_id)
                except Exception:  # noqa: BLE001 - metadata cannot change stream completion
                    logger.warning("Streaming usage metadata unavailable", exc_info=True)
                await self._engine._learning_bridge._retain_primary_capture(capture)
