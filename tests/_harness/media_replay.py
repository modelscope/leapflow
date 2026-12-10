# Copyright (c) Alibaba, Inc. and its affiliates.
"""Resolve symbolic evidence references only at the synthetic provider boundary.

Cassettes retain symbols, not stale random cache IDs. The adapter reads IDs from
actual tool results or explicitly selected references in the requesting model's
own prompt; it cannot retain media,
grant consent, bypass ownership, or call a production tool. Live providers are
never wrapped. Raw traffic is captured for byte-parity assertions in tests only.
"""
from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import replace
from typing import Any

from tests._harness.cassette import CassetteResponse
from tests._harness.cassette_proxy import CassetteProxy


def _result_texts(message: dict[str, Any]) -> list[str]:
    """Read tool JSON or explicit selections; production still validates ownership."""
    content = message.get("content")
    if not isinstance(content, str):
        return []
    if message.get("role") == "tool":
        candidates = [content]
    elif message.get("role") == "user":
        candidates = [line.removeprefix("Selected retained artifacts: ") for line in content.splitlines()
                      if line.startswith("Selected retained artifacts: ")]
    elif message.get("role") == "assistant" and "[Tool Evidence —" in content:
        candidates = [line.removeprefix("- hw_skill_run: ") for line in content.splitlines()
                      if line.startswith("- hw_skill_run: ")]
    else:
        return []
    return candidates


def _message_results(message: dict[str, Any]) -> list[Any]:
    results = []
    for candidate in _result_texts(message):
        try:
            results.append(json.loads(candidate))
        except ValueError:
            continue
    return results


def _references(value: Any, result: dict[str, str]) -> None:
    if isinstance(value, dict):
        if value.get("kind") in ("image", "video") and isinstance(value.get("artifact_id"), str):
            result[value["kind"]] = value["artifact_id"]
        for item in value.values():
            _references(item, result)
    elif isinstance(value, list):
        for item in value:
            _references(item, result)


def _stable_capture(result: Any) -> bool:
    """Normalize retained capture telemetry, not geometry, verdicts or identity."""
    evidence = result.get("evidence") if isinstance(result, dict) else None
    if not isinstance(evidence, dict) or evidence.get("status") != "retained":
        return False
    values = result.get("result")
    if isinstance(values, dict):
        for key in ("liftable_for_s", "valid_for_s", "duration_s"):
            if key in values:
                values[key] = "<CAPTURE_TIME>"
        for change in values.get("changes", {}).values():
            if not isinstance(change, dict) or "age_s" not in change:
                continue
            change["age_s"] = "<CAPTURE_TIME>"
            summary = change.get("summary")
            if not isinstance(summary, str):
                continue
            stable_summary = re.sub(r"\(\d+ s ago\)", "(<CAPTURE_TIME> s ago)", summary)
            change["summary"] = stable_summary
            if isinstance(result.get("message"), str):
                result["message"] = result["message"].replace(summary, stable_summary)
            if "situation" in values:
                values["situation"] = [stable_summary if item == summary else item for item in values["situation"]]
    if evidence.get("duration_s") is not None:
        evidence["duration_s"] = "<CAPTURE_TIME>"
    if evidence.get("kind") == "video":
        evidence["size_bytes"] = "<ENCODED_SIZE>"
    return True


def _stable_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Fingerprint capture telemetry in tool results and admitted projections.

    Actual traffic, media bytes, task measurements, ownership checks, and
    approvals remain unchanged. Operator reports are never normalized here.
    """
    stable = deepcopy(payload)
    for message in stable.get("messages", []):
        for original in _result_texts(message):
            try:
                result = json.loads(original)
            except ValueError:
                continue
            if _stable_capture(result):
                message["content"] = message["content"].replace(original, json.dumps(result, ensure_ascii=False))
        content = message.get("content")
        if message.get("role") != "system" or not isinstance(content, str) or not content.startswith("## Task evidence ("):
            continue
        for line in content.splitlines():
            if not line.startswith('{"records":'):
                continue
            try:
                projection = json.loads(line)
                for record in projection["records"]:
                    if record.get("kind") in ("observation", "historical"):
                        result = json.loads(record["value_json"])
                        if _stable_capture(result):
                            record["value_json"] = json.dumps(result, ensure_ascii=False)
                        # Source interval survives even when the bounded value body is omitted.
                        validity = json.loads(record.get("validity_json", "{}"))
                        remaining = validity.get("valid_for_s")
                        if (record.get("source") == "hw_skill_run"
                                and validity.get("validity_timebase") == "node_remaining_duration"
                                and isinstance(remaining, (int, float)) and remaining > 0):
                            validity["valid_for_s"] = "<CAPTURE_TIME>"
                            record["validity_json"] = json.dumps(validity, ensure_ascii=False)
            except (ValueError, KeyError, TypeError):
                continue
            message["content"] = message["content"].replace(line, json.dumps(projection, ensure_ascii=False))
    return stable


def bind_media_response(proxy: CassetteProxy, raw_requests: list[dict]) -> None:
    """Wrap one seeded/replay test proxy; retain its accounting and mode behavior."""
    if proxy.mode not in ("seed", "replay"):
        raise ValueError("symbolic evidence is restricted to offline scripted providers")
    original = proxy.handle_chat

    def respond(payload):
        raw_requests.append(payload)
        response = original(_stable_request(payload))
        response = bind_request_symbols(payload, response)
        if response.is_stream or response.status != 200:
            return response
        decoded = json.loads(response.body)
        references: dict[str, str] = {}
        for message in payload.get("messages", []):
            for result in _message_results(message):
                _references(result, references)
        changed = False
        for choice in decoded.get("choices", []):
            for call in choice.get("message", {}).get("tool_calls", []):
                function = call.get("function", {})
                if function.get("name") in ("plugin_generate", "plugin_install"):
                    args = json.loads(function["arguments"])
                    if args.get("proposal_id") == "CURRENT_PROPOSAL":
                        proposals = {result["lifecycle_proposal_id"]
                            for message in payload.get("messages", [])
                            for result in _message_results(message)
                            if isinstance(result, dict) and result.get("ok")
                            and result.get("action") == "propose" and result.get("lifecycle_proposal_id")}
                        if len(proposals) != 1:
                            raise ValueError("current prompt contains no unique owned acquisition proposal")
                        args["proposal_id"] = proposals.pop()
                        function["arguments"] = json.dumps(args)
                        changed = True
                    continue
                if function.get("name") not in ("model_query", "learn_from_media"):
                    continue
                args = json.loads(function["arguments"])
                if function["name"] == "learn_from_media":
                    # Echo an explicitly labeled user locator, never infer intent,
                    # resolve a page, admit media, or manufacture an evidence ID.
                    selected = [line.removeprefix("Source URL: ")
                                for message in payload.get("messages", []) if message.get("role") == "user"
                                and isinstance(message.get("content"), str)
                                for line in message["content"].splitlines() if line.startswith("Source URL: ")]
                    for source in args.get("sources", []):
                        if isinstance(source, dict) and source.get("locator") == "CURRENT_SOURCE_URL":
                            if len(selected) != 1 or not selected[0].startswith(("http://", "https://")):
                                raise ValueError("current prompt contains no unique explicitly selected source URL")
                            source["locator"] = selected[0]
                            changed = True
                for label, reference in args.get("artifacts", {}).items():
                    if reference in ("CURRENT_IMAGE", "CURRENT_VIDEO"):
                        kind = "image" if reference == "CURRENT_IMAGE" else "video"
                        if kind not in references:
                            raise ValueError(f"current prompt contains no admitted {kind} reference")
                        args["artifacts"][label] = references[kind]
                        changed = True
                function["arguments"] = json.dumps(args)
        return replace(response, body=json.dumps(decoded).encode()) if changed else response

    proxy.handle_chat = respond


def structured_input(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Read the structured input and its separately rendered instruction from actual wire blocks."""
    if not blocks or blocks[0].get("type") != "text":
        raise ValueError("request symbols require exactly one structured task text block")
    request = json.loads(blocks[0]["text"])
    if not isinstance(request, dict):
        raise ValueError("request symbols require exactly one structured task text block")
    instructions = []
    for item in blocks[1:]:
        if item.get("type") != "text":
            continue
        text = item["text"]
        if text.startswith("Task instruction:\n"):
            instructions.append(text.removeprefix("Task instruction:\n"))
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue  # Captions and repair feedback are not structured task input.
        if isinstance(parsed, dict):
            raise ValueError("request symbols require exactly one structured task text block")
    if len(instructions) > 1:
        raise ValueError("request symbols require exactly one structured task text block and at most one instruction")
    if instructions:
        if "instruction" in request:
            raise ValueError("task instruction must be rendered exactly once")
        request = {**request, "instruction": instructions[0]}
    return request


def bind_request_symbols(payload: dict[str, Any], response: CassetteResponse) -> CassetteResponse:
    """Bind explicit JSON-pointer echoes at the offline provider boundary only.

    Templates keep semantic judgments fixed. Only fields the model must echo
    (source/revision/coverage and admitted evidence IDs) follow the current input.
    No domain validation or production state is fabricated by this adapter.
    """
    if response.status != 200 or response.is_stream:
        return response
    if b"$probe_colors" in response.body:
        # Decode the actual synthetic image at the external provider boundary.
        # This never qualifies a production model or handles private source frames.
        import base64
        import io
        from PIL import Image
        from leapflow.llm.vision_capability import _PALETTE

        blocks = [block for message in payload.get("messages", ()) if message.get("role") == "user"
                  and isinstance(message.get("content"), list) for block in message["content"]]
        images = [block["image_url"]["url"] for block in blocks if block.get("type") == "image_url"]
        if len(images) != 1 or not images[0].startswith("data:image/png;base64,"):
            raise ValueError("qualification replay requires the actual generated probe image")
        with Image.open(io.BytesIO(base64.b64decode(images[0].split(",", 1)[1]))) as image:
            pixels = image.convert("RGB")
            names = {value: name for name, value in _PALETTE.items()}
            answer = f"left={names[pixels.getpixel((0, 0))]} right={names[pixels.getpixel((image.width - 1, 0))]}"
        decoded = json.loads(response.body)
        decoded["choices"][0]["message"]["content"] = answer
        return replace(response, body=json.dumps(decoded).encode())
    if b"$request:" not in response.body:
        return response
    messages = [item for item in payload.get("messages", ()) if item.get("role") == "user"]
    blocks = messages[-1].get("content") if messages else None
    if isinstance(blocks, str):
        # The existing teacher labels authoritative outcome snapshots explicitly.
        # Echo only those supplied IDs, never infer success or fabricate receipts.
        outcomes = [json.loads(line.removeprefix("  Host-owned skill_outcome: "))
                    for line in blocks.splitlines() if line.startswith("  Host-owned skill_outcome: ")]
        if not outcomes:
            raise ValueError("request symbols require structured multimodal input or explicit host-owned teacher outcomes")
        request = {"skill_outcomes": outcomes}
    else:
        if not isinstance(blocks, list):
            raise ValueError("request symbols require the current structured multimodal user input")
        request = structured_input(blocks)

    def resolve(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: resolve(item) for key, item in value.items()}
        if isinstance(value, list):
            return [resolve(item) for item in value]
        if not isinstance(value, str) or not value.startswith("$request:"):
            return value
        pointer = value.removeprefix("$request:")
        if not pointer.startswith("/"):
            raise ValueError("request symbols require an absolute JSON pointer")
        current: Any = request
        try:
            parts = pointer[1:].split("/")
            for index, part in enumerate(parts):
                part = part.replace("~1", "/").replace("~0", "~")
                if isinstance(current, list) and ":" in part:
                    # Offline metadata echoes may select a request-local view slice;
                    # semantic judgments stay fixed as request capacity changes.
                    start, stop = part.split(":")
                    selected = current[slice(int(start) if start else None, int(stop) if stop else None)]
                    for key in parts[index + 1:]:
                        selected = [item[key.replace("~1", "/").replace("~0", "~")] for item in selected]
                    return deepcopy(selected)
                if part == "instruction_json":
                    current = json.loads(current["instruction"].rsplit("\n", 1)[-1])
                else:
                    current = current[int(part)] if isinstance(current, list) else current[part]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"request symbol does not resolve in the current input: {pointer}") from exc
        return deepcopy(current)

    decoded = json.loads(response.body)
    for choice in decoded.get("choices", []):
        content = choice.get("message", {}).get("content")
        if isinstance(content, str) and "$request:" in content:
            choice["message"]["content"] = json.dumps(resolve(json.loads(content)))
    return replace(response, body=json.dumps(decoded).encode())
