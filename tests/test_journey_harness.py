# Copyright (c) Alibaba, Inc. and its affiliates.
"""Tests for the end-to-end harness itself.

The harness is the foundation the whole real layer stands on, so it gets the
same scrutiny as production code. In particular the proxy is exercised through
the *real* ``openai`` client here, because the point of the design is that the
SDK, httpx and SSE parsing stay in the path — a harness verified only through
direct method calls would prove nothing about that.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests._harness.cassette import (
    CassetteRecord,
    CassetteResponse,
    CassetteStore,
    context_overflow_response,
    fingerprint,
    normalize_request,
    rate_limited_response,
    record_for,
    scrub,
    streamed_response,
    truncated_stream_response,
)
from tests._harness.cassette_proxy import (
    REPLAY,
    SEED,
    CassetteProxy,
    Script,
    resolve_mode,
)
from tests._harness.leapd import hermetic_env

pytestmark = pytest.mark.component


def _chat_body(prompt: str, *, stream: bool = True, model: str = "cassette-model") -> dict:
    return {
        "model": model,
        "stream": stream,
        "messages": [
            {"role": "system", "content": "You are LeapFlow."},
            {"role": "user", "content": prompt},
        ],
    }


# ── Fingerprinting ───────────────────────────────────────────────────────


@pytest.mark.parametrize("role", ["tool", "assistant"])
def test_media_fingerprinting_normalizes_only_capture_telemetry(role) -> None:
    from copy import deepcopy
    from tests._harness.media_replay import _stable_request

    result = {"ok": True, "result": {"duration_s": 1.95, "valid_for_s": 299.5, "label": "café"},
              "evidence": {"status": "retained", "kind": "video", "artifact_id": "own",
                           "duration_s": 1.95, "size_bytes": 2000}}
    text = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    if role == "assistant":
        text = "[Tool Evidence — previous turn]\n- hw_skill_run: " + text
    body = {"messages": [{"role": role, "content": text}, {"role": "user", "content": text}]}
    original = deepcopy(body)
    stable = _stable_request(body)
    assert "<CAPTURE_TIME>" in stable["messages"][0]["content"]
    assert "<ENCODED_SIZE>" in stable["messages"][0]["content"]
    assert "café" in stable["messages"][0]["content"]
    assert stable["messages"][1] == body["messages"][1] and body == original
    assert _stable_request(stable) == stable
    changed = deepcopy(body)
    changed["messages"][0]["content"] = text.replace('"own"', '"other"')
    assert _stable_request(changed) != stable


@pytest.mark.parametrize("kind", ["observation", "historical"])
def test_admitted_capture_projection_replay_ignores_only_encoder_telemetry(kind) -> None:
    from copy import deepcopy
    from tests._harness.media_replay import _stable_request

    value = {"result": {"duration_s": 1.95, "state": {"age_s": 12.5}},
        "evidence": {"kind": "video", "status": "retained", "artifact_id": "own", "size_bytes": 2000}}
    def body(result, record_kind=kind, remaining=179.993, timebase="node_remaining_duration"):
        projection = {"records": [{"kind": record_kind, "source": "hw_skill_run", "source_id": "exact-source",
            "scope": {"session_id": "own"}, "value_json": json.dumps(result),
            "validity_json": json.dumps({"valid_for_s": remaining, "validity_timebase": timebase})}]}
        return {"messages": [{"role": "system", "content": "## Task evidence (source statements)\n"
            "Guidance.\n" + json.dumps(projection)}]}

    first = body(value)
    original = deepcopy(first)
    later = deepcopy(value)
    later["result"]["duration_s"] = 2.01
    later["evidence"]["size_bytes"] = 2100
    stable = _stable_request(first)
    assert stable == _stable_request(body(later, remaining=179.998)) and first == original
    assert _stable_request(stable) == stable
    assert '12.5' in stable["messages"][0]["content"]
    for remaining in (None, 0, -1):
        assert _stable_request(body(value, remaining=remaining)) != stable
    assert _stable_request(body(value, timebase="unknown")) != stable
    omitted = {"omitted": "source exceeds evidence budget"}
    assert _stable_request(body(omitted)) == _stable_request(body(omitted, remaining=179.998))
    foreign_source = deepcopy(first)
    foreign_source["messages"][0]["content"] = foreign_source["messages"][0]["content"].replace(
        '"source": "hw_skill_run"', '"source": "operator"')
    assert _stable_request(foreign_source) != stable
    assert _stable_request(body(value, "operator_report", remaining=179.998)) != _stable_request(
        body(value, "operator_report"))
    assert _stable_request(body(value, "operator_report")) != _stable_request(body(later, "operator_report"))
    changed = deepcopy(value)
    changed["evidence"]["artifact_id"] = "other"
    assert _stable_request(body(changed)) != stable
    changed["evidence"]["artifact_id"] = "own"
    changed["evidence"]["status"] = "unavailable"
    assert _stable_request(body(changed)) != stable


@pytest.mark.parametrize("role", ["tool", "assistant"])
def test_snapshot_change_age_is_volatile_but_geometry_and_identity_are_not(role) -> None:
    from copy import deepcopy
    from tests._harness.media_replay import _stable_request

    summary = "camera: no visible change since f1 (2 s ago)"
    result = {"ok": True, "message": summary, "result": {
        "changes": {"camera": {"since_frame": "f1", "age_s": 2.1,
            "comparable": True, "changed_fraction": 0.0, "summary": summary}},
        "situation": [summary], "state": {"age_s": 12.5}},
        "evidence": {"status": "retained", "kind": "image", "artifact_id": "owned"}}

    def body(value):
        text = json.dumps(value)
        if role == "assistant":
            text = "[Tool Evidence — previous turn]\n- hw_skill_run: " + text
        return {"messages": [{"role": role, "content": text}]}

    first = body(result)
    later = deepcopy(result)
    later["result"]["changes"]["camera"]["age_s"] = 3.4
    for parent, key in ((later, "message"), (later["result"]["changes"]["camera"], "summary")):
        parent[key] = summary.replace("2 s ago", "3 s ago")
    later["result"]["situation"] = [summary.replace("2 s ago", "3 s ago")]
    stable = _stable_request(first)
    assert stable == _stable_request(body(later))
    assert _stable_request(stable) == stable and first == body(result)
    assert '"age_s": 12.5' in stable["messages"][0]["content"]
    for key, value in (("since_frame", "f2"), ("comparable", False), ("changed_fraction", 0.5)):
        changed = deepcopy(result)
        changed["result"]["changes"]["camera"][key] = value
        assert _stable_request(body(changed)) != stable


@pytest.mark.parametrize("mode", ["seed", "replay"])
@pytest.mark.parametrize("source", ["tool", "selection"])
def test_symbolic_media_binds_prompt_owned_ids_without_altering_raw_request(tmp_path, mode, source) -> None:
    from copy import deepcopy
    from tests._harness.cassette_proxy import scripted, tool_call
    from tests._harness.media_replay import bind_media_response

    store = CassetteStore(tmp_path)
    body = _chat_body("compare", stream=False)
    evidence = {"kind": "image", "artifact_id": "owned-image"}
    if source == "tool":
        body["messages"].append({"role": "tool", "content": json.dumps({"evidence": evidence})})
    else:
        body["messages"][-1]["content"] += "\nSelected retained artifacts: " + json.dumps([evidence])
    original = deepcopy(body)
    script = scripted(tool_call("model_query", service_id="fixture", input={}, artifacts={"view": "CURRENT_IMAGE"}))
    proxy = CassetteProxy(store, mode="seed", script=script)
    raw = []
    bind_media_response(proxy, raw)
    response = proxy.handle_chat(body)
    if mode == "replay":
        proxy = CassetteProxy(store, mode="replay")
        bind_media_response(proxy, raw)
        response = proxy.handle_chat(body)
    arguments = json.loads(json.loads(response.body)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    assert arguments["artifacts"] == {"view": "owned-image"}
    assert proxy.stats.call_count == 1 and raw[-1] == original and body == original
    proxy.assert_no_misses()


@pytest.mark.parametrize("mode", ["seed", "replay"])
def test_symbolic_source_echoes_only_explicit_locator_without_granting_evidence(tmp_path, mode) -> None:
    from copy import deepcopy
    from tests._harness.cassette_proxy import scripted, tool_call
    from tests._harness.media_replay import bind_media_response

    body = _chat_body("Learn this procedure.\nSource URL: http://127.0.0.1:12345/video", stream=False)
    original = deepcopy(body)
    store = CassetteStore(tmp_path)
    proxy = CassetteProxy(store, mode="seed", script=scripted(tool_call(
        "learn_from_media", sources=[{"locator": "CURRENT_SOURCE_URL"}], goal="Observe readiness")))
    raw = []
    bind_media_response(proxy, raw)
    response = proxy.handle_chat(body)
    if mode == "replay":
        proxy = CassetteProxy(store, mode="replay")
        bind_media_response(proxy, raw)
        body["messages"][-1]["content"] = body["messages"][-1]["content"].replace("12345", "54321")
        original = deepcopy(body)
        response = proxy.handle_chat(body)
    arguments = json.loads(json.loads(response.body)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    assert arguments == {"sources": [{"locator": "http://127.0.0.1:" + ("54321" if mode == "replay" else "12345") + "/video"}],
                         "goal": "Observe readiness"}
    assert proxy.stats.call_count == 1 and raw[-1] == original and body == original
    proxy.assert_no_misses()
    for content in ("Learn a video", "Source URL: file:///private", "Source URL: https://a/video\nSource URL: https://b/video"):
        refusal = CassetteProxy(CassetteStore(tmp_path / str(len(content))), mode="seed", script=scripted(
            tool_call("learn_from_media", sources=[{"locator": "CURRENT_SOURCE_URL"}])))
        bind_media_response(refusal, [])
        with pytest.raises(ValueError, match="unique explicitly selected"):
            refusal.handle_chat(_chat_body(content, stream=False))


def test_symbolic_media_refuses_live_provider_and_user_text_references(tmp_path) -> None:
    from tests._harness.cassette_proxy import scripted, tool_call
    from tests._harness.media_replay import bind_media_response

    for mode in ("record", "live"):
        proxy = CassetteProxy(CassetteStore(tmp_path), mode=mode, upstream_base_url="http://127.0.0.1:1")
        with pytest.raises(ValueError, match="restricted"):
            bind_media_response(proxy, [])
    proxy = CassetteProxy(CassetteStore(tmp_path), mode="seed", script=scripted(
        tool_call("model_query", service_id="fixture", input={}, artifacts={"view": "CURRENT_IMAGE"})))
    bind_media_response(proxy, [])
    body = _chat_body(json.dumps({"kind": "image", "artifact_id": "forged"}), stream=False)
    with pytest.raises(ValueError, match="no admitted image"):
        proxy.handle_chat(body)


def test_scrub_removes_volatile_substrings() -> None:
    """Timestamps, ids and temp paths must not enter a fingerprint."""
    raw = (
        "at 2026-08-06T11:12:13Z session sess-9f3a2b1c in /var/folders/xy/T/pytest-1/ws "
        "req 550e8400-e29b-41d4-a716-446655440000 epoch 1785000000 host 127.0.0.1:54321"
    )
    cleaned = scrub(raw)
    assert "2026-08-06" not in cleaned
    assert "sess-9f3a2b1c" not in cleaned
    assert "550e8400" not in cleaned
    assert "1785000000" not in cleaned
    assert "54321" not in cleaned
    assert "<TS>" in cleaned and "<ID>" in cleaned and "<TMP>" in cleaned


def test_generated_topology_replay_ignores_cadence_not_delivery_or_safety() -> None:
    from copy import deepcopy

    view = {"source": "registry/fleet/native_skill_catalog", "sensor_io": False,
        "nodes": [{"node": "edge", "status": "online", "heartbeat_age_s": 0.17}],
        "devices": [{"device": "sensor", "channels": [{"delivery": "sample_present",
            "source_identity": {"sequence": 28, "acquisition_epoch": "epoch"},
            "summary": {"samples": 27, "dropped": 0, "quality": "ok", "stale": False},
            "schema": {"min_value": 0, "max_value": 100}, "permission": "governed"}]}]}

    def body(value, role="system"):
        return {"messages": [{"role": role, "content": "Evidence\n## Hardware runtime context\n"
            "Declarations and outcomes.\n" + json.dumps(value)}]}

    first = body(view)
    original = deepcopy(first)
    later = deepcopy(view)
    later["nodes"][0]["heartbeat_age_s"] = 0.93
    later["devices"][0]["channels"][0]["source_identity"]["sequence"] = 36
    later["devices"][0]["channels"][0]["summary"]["samples"] = 35
    assert fingerprint(first) == fingerprint(body(later))
    assert first == original
    normalized = normalize_request(first)
    assert normalize_request(normalized) == normalized
    for role in ("user", "tool"):
        assert fingerprint(body(view, role)) != fingerprint(body(later, role))
    for field, value in (("heartbeat_age_s", None), ("heartbeat_age_s", 0), ("status", "offline")):
        changed = deepcopy(view)
        changed["nodes"][0][field] = value
        assert fingerprint(first) != fingerprint(body(changed))
    for path, value in ((["summary", "samples"], 0), (["summary", "dropped"], 1),
                        (["summary", "stale"], True), (["summary", "quality"], "bad"),
                        (["source_identity", "sequence"], None),
                        (["source_identity", "acquisition_epoch"], "other"),
                        (["schema", "max_value"], 99), (["permission"], "denied"),
                        (["delivery"], "not_observed_in_local_ring")):
        changed = deepcopy(view)
        parent = changed["devices"][0]["channels"][0]
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = value
        assert fingerprint(first) != fingerprint(body(changed))
    other = deepcopy(view)
    other["source"] = "other"
    assert "<SAMPLE_COUNT>" not in str(normalize_request(body(other)))


def test_context_warning_estimate_is_volatile_but_capacity_and_round_are_not() -> None:
    """Description-length churn cannot invalidate a warning's semantic shape."""
    warning = "SYSTEM: Context utilization is high ({used}/32,768 estimated tokens, round 2)."
    first = _chat_body(warning.format(used="25,607"))
    second = _chat_body(warning.format(used="25,759"))
    assert fingerprint(first) == fingerprint(second)
    assert fingerprint(first) != fingerprint(_chat_body(
        warning.format(used="25,607").replace("32,768", "65,536"),
    ))
    assert fingerprint(first) != fingerprint(_chat_body(
        warning.format(used="25,607").replace("round 2", "round 3"),
    ))
    assert fingerprint(first) != fingerprint(_chat_body("No context warning."))


def test_compressed_tool_lengths_are_volatile_but_safety_fields_are_not() -> None:
    """Real head/tail compression must not leak timestamp width into replay keys."""
    from leapflow.engine.context.context_compressor import TrimStage

    stage = TrimStage(max_chars=200)
    template = "failure=not_ready; policy=mutating_once; " + "x" * 200 + "{stamp}" + "y" * 200

    def trimmed(stamp: str) -> str:
        return stage.apply([
            {"role": "tool", "content": template.format(stamp=stamp)},
        ], budget=1000)[0]["content"]

    first, second = trimmed("1700000000.1234"), trimmed("1700000000.12345")
    assert first != second and "[... trimmed " in first
    assert fingerprint(_chat_body(first)) == fingerprint(_chat_body(second))
    for old, new in (("not_ready", "lease_expired"), ("mutating_once", "read_only")):
        assert fingerprint(_chat_body(first)) != fingerprint(_chat_body(first.replace(old, new)))
    assert fingerprint(_chat_body(first)) != fingerprint(_chat_body(first.replace("[... trimmed ", "[cut ")))


def test_trim_notice_scrubbing_is_narrow_and_idempotent() -> None:
    """Only the size in the exact compressor notice is normalized."""
    notice = "[... trimmed 3230 chars ...]"
    assert scrub(notice) == "[... trimmed <N> chars ...]"
    assert scrub(scrub(notice)) == scrub(notice)
    assert scrub("trimmed 3230 chars; sequence=3231") == "trimmed 3230 chars; sequence=3231"


def test_fingerprint_is_stable_across_runs_but_sensitive_to_intent() -> None:
    """Equivalent prompts match; a different question does not."""
    first = _chat_body("list files in /var/folders/ab/T/pytest-1/ws at 2026-08-06T00:00:00Z")
    second = _chat_body("list files in /var/folders/zz/T/pytest-9/ws at 2026-08-07T10:30:00Z")
    third = _chat_body("delete every file")

    assert fingerprint(first) == fingerprint(second)
    assert fingerprint(first) != fingerprint(third)


def test_tool_result_identifiers_do_not_break_fingerprint_stability() -> None:
    """A prompt carrying a tool result must fingerprint the same on every run.

    Tool results embed a fresh ``execution_id`` per call — an *undashed* 32-hex
    id that the dashed-UUID rule does not match. Without scrubbing it, a single
    tool use makes the follow-up prompt unique forever, so no tool-using journey
    could ever replay and the offline lanes would be permanently red.
    """
    def _with_execution_id(execution_id: str) -> dict:
        result = {
            "ok": True,
            "path": "/tmp/x/invoice.txt",
            "execution_id": execution_id,
            "tool_call_id": "call_721d22c0479f40668a3aeddb",
            "execution_policy": "read_only",
        }
        return {
            "model": "m",
            "stream": False,
            "messages": [
                {"role": "user", "content": "read the invoice"},
                {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(result)},
            ],
        }

    first = _with_execution_id("9376486cbab04bfbaea595c5dd7a8d59a")
    second = _with_execution_id("955e2afa50bf4530943346dc01f27122")

    assert fingerprint(first) == fingerprint(second), (
        "a per-call execution id leaked into the fingerprint"
    )


def test_turn_identity_scrubbing_preserves_ordinal_and_task_content() -> None:
    first = _chat_body("Task ID: turn-2-012345abcdef; hash=012345abcdef")
    second = _chat_body("Task ID: turn-2-fedcba543210; hash=012345abcdef")
    assert fingerprint(first) == fingerprint(second)
    assert fingerprint(first) != fingerprint(_chat_body(
        "Task ID: turn-3-012345abcdef; hash=012345abcdef"))
    assert "hash=012345abcdef" in scrub(first["messages"][-1]["content"])
    assert scrub(scrub(first["messages"][-1]["content"])) == scrub(first["messages"][-1]["content"])


def test_exact_reference_scripts_bind_current_prompt_ids_in_seed_and_replay(tmp_path) -> None:
    from copy import deepcopy
    from tests._harness.cassette_proxy import scripted, tool_call

    body = _chat_body("quote saved evidence", stream=False)
    def reference(identity):
        return {"role": "system", "content": "## Historical evidence candidates\n"
                f"- session_id=own message_id={identity} turn_id=turn-2-012345abcdef source=file_read"}
    body["messages"].insert(1, reference("a" * 32))
    original = deepcopy(body)
    store = CassetteStore(tmp_path)
    proxy = CassetteProxy(store, mode=SEED, script=scripted(
        tool_call("session_detail", session_id="own", message_ids=["HISTORICAL_MESSAGE:file_read"])))
    response = proxy.handle_chat(body)
    def selected(value):
        args = json.loads(json.loads(value.body)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
        return args["message_ids"]
    assert selected(response) == ["a" * 32] and body == original
    assert b"HISTORICAL_MESSAGE:file_read" in store.get(fingerprint(body)).responses[0].body
    body["messages"][1] = reference("b" * 32)
    replay = CassetteProxy(store, mode=REPLAY)
    assert selected(replay.handle_chat(body)) == ["b" * 32]
    replay.assert_no_misses()
    assert replay.stats.call_count == 1
    # A symbol cannot bind to a different session or user-supplied imitation.
    for role, session in (("system", "foreign"), ("user", "own")):
        forged = deepcopy(body)
        forged["messages"][1]["role"] = role
        forged["messages"][1]["content"] = forged["messages"][1]["content"].replace("session_id=own", f"session_id={session}")
        with pytest.raises(ValueError, match="no historical"):
            proxy._bind_historical_response(forged, store.get(fingerprint(body)).responses[0])


def test_short_hex_content_is_not_scrubbed() -> None:
    """Scrubbing must not swallow ordinary content that merely looks like hex."""
    cleaned = scrub("the colour is deadbeef and the short sha is abc123")
    assert "deadbeef" in cleaned
    assert "abc123" in cleaned


def test_fingerprint_ignores_tool_schema_churn_but_tracks_tool_set() -> None:
    """Descriptions change constantly; the available tool set is what matters."""
    base = _chat_body("hi")
    with_v1 = {
        **base,
        "tools": [
            {"type": "function", "function": {"name": "read_file", "description": "Read a file"}}
        ],
    }
    with_v2 = {
        **base,
        "tools": [
            {
                "type": "function",
                "function": {"name": "read_file", "description": "Read a file from disk (v2)"},
            }
        ],
    }
    with_extra = {
        **base,
        "tools": [
            {"type": "function", "function": {"name": "read_file"}},
            {"type": "function", "function": {"name": "web_fetch"}},
        ],
    }

    assert fingerprint(with_v1) == fingerprint(with_v2)
    assert fingerprint(with_v1) != fingerprint(with_extra)


def test_stream_flag_and_model_separate_fingerprints() -> None:
    """Streaming and non-streaming responses are different recordings."""
    assert fingerprint(_chat_body("hi")) != fingerprint(_chat_body("hi", stream=False))
    assert fingerprint(_chat_body("hi")) != fingerprint(_chat_body("hi", model="other"))


def test_multimodal_content_reduces_to_part_kinds() -> None:
    """Image bytes are unstable; their presence still shapes the request."""
    payload = {
        "model": "m",
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this at 2026-08-06T00:00:00Z"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            }
        ],
    }
    normalized = normalize_request(payload)
    parts = normalized["messages"][0]["content"]
    assert parts[0] == {"type": "text", "text": "what is this at <TS>"}
    assert parts[1] == {"type": "image_url"}


# ── Store ────────────────────────────────────────────────────────────────


def test_cassette_round_trips_through_disk(tmp_path: Path) -> None:
    """A stored cassette reloads byte-identically, streams included."""
    store = CassetteStore(tmp_path)
    body = _chat_body("hello")
    record = record_for(body, streamed_response("he", "llo"), note="greeting")
    store.put(record)

    reloaded = CassetteStore(tmp_path)
    restored = reloaded.get(fingerprint(body))
    assert restored is not None
    assert restored.note == "greeting"
    assert restored.responses[0].frames == record.responses[0].frames
    assert restored.responses[0].content_type == "text/event-stream"


def test_response_sequence_is_consumed_in_order_then_repeats(tmp_path: Path) -> None:
    """Retry paths resend an identical request and must see different answers."""
    store = CassetteStore(tmp_path)
    body = _chat_body("hello")
    store.put(record_for(body, rate_limited_response(), streamed_response("ok")))
    proxy = CassetteProxy(store, mode=REPLAY)

    first = proxy.handle_chat(body)
    second = proxy.handle_chat(body)
    third = proxy.handle_chat(body)

    assert first.status == 429
    assert second.status == 200 and second.is_stream
    assert third.status == 200, "the last response repeats once the sequence is exhausted"


def test_explain_miss_diffs_against_the_nearest_request(tmp_path: Path) -> None:
    """A miss must name what drifted, not just report a hash."""
    store = CassetteStore(tmp_path)
    store.put(record_for(_chat_body("summarize the report"), streamed_response("ok")))

    explanation = store.explain_miss(_chat_body("summarize the invoice"))

    assert "no cassette for fingerprint" in explanation
    assert "Nearest stored request" in explanation
    assert "invoice" in explanation


def test_explain_miss_on_empty_store_points_at_recording(tmp_path: Path) -> None:
    """An empty store is a setup problem and must say so."""
    explanation = CassetteStore(tmp_path).explain_miss(_chat_body("hi"))
    assert "make seed-cassettes" in explanation


def test_binary_bodies_survive_via_base64(tmp_path: Path) -> None:
    """Non-UTF8 payloads must round-trip losslessly."""
    store = CassetteStore(tmp_path)
    raw = b"\xff\xfe\x00binary"
    store.put(
        CassetteRecord(
            fingerprint="deadbeef",
            request={"model": "m"},
            responses=(CassetteResponse(status=200, body=raw),),
        )
    )
    restored = CassetteStore(tmp_path).get("deadbeef")
    assert restored is not None
    assert restored.responses[0].body == raw


# ── Proxy over real HTTP, driven by the real OpenAI SDK ───────────────────


@pytest.mark.asyncio
async def test_replay_streams_through_the_real_openai_client(tmp_path: Path) -> None:
    """The recorded SSE frames must parse through the production provider.

    This is the whole point of the proxy: ``OpenAIChat`` — not a stub — reads the
    stream, so frame-level and usage-parsing defects are caught here.
    """
    from leapflow.llm.openai_provider import OpenAIChat

    store = CassetteStore(tmp_path)
    messages = [
        {"role": "system", "content": "You are LeapFlow."},
        {"role": "user", "content": "say hello"},
    ]
    body = {"model": "cassette-model", "stream": True, "messages": messages}
    store.put(record_for(body, streamed_response("Hel", "lo!")))

    with CassetteProxy(store, mode=REPLAY) as proxy:
        provider = OpenAIChat(
            api_key="cassette-key",
            base_url=proxy.base_url,
            model="cassette-model",
            max_retries=1,
        )
        response = await provider.achat(messages, stream=True)

    assert response.content == "Hello!"
    assert response.usage.get("total_tokens") == 80
    proxy.assert_no_misses()
    assert proxy.stats.call_count == 1


@pytest.mark.asyncio
async def test_injected_rate_limit_is_retried_by_the_provider(tmp_path: Path) -> None:
    """A 429 recording must drive the real retry path, not a simulated one."""
    from leapflow.llm.openai_provider import OpenAIChat

    store = CassetteStore(tmp_path)
    messages = [{"role": "user", "content": "retry me"}]
    body = {"model": "cassette-model", "stream": True, "messages": messages}
    store.put(record_for(body, rate_limited_response(), streamed_response("recovered")))

    with CassetteProxy(store, mode=REPLAY) as proxy:
        provider = OpenAIChat(
            api_key="cassette-key",
            base_url=proxy.base_url,
            model="cassette-model",
            max_retries=3,
        )
        response = await provider.achat(messages, stream=True)

    assert response.content == "recovered"
    assert proxy.stats.call_count == 2, "the provider must have retried the 429"


@pytest.mark.asyncio
async def test_context_overflow_surfaces_as_a_provider_error(tmp_path: Path) -> None:
    """A 400 context-length body must reach the caller as an error, not empty text."""
    import openai

    from leapflow.llm.openai_provider import OpenAIChat

    store = CassetteStore(tmp_path)
    messages = [{"role": "user", "content": "way too long"}]
    body = {"model": "cassette-model", "stream": True, "messages": messages}
    store.put(record_for(body, context_overflow_response()))

    with CassetteProxy(store, mode=REPLAY) as proxy:
        provider = OpenAIChat(
            api_key="cassette-key",
            base_url=proxy.base_url,
            model="cassette-model",
            max_retries=1,
        )
        with pytest.raises(openai.APIStatusError) as caught:
            await provider.achat(messages, stream=True)

    assert "maximum context length" in str(caught.value)
    assert proxy.stats.call_count == 1, "a 400 must not be retried"


@pytest.mark.asyncio
async def test_truncated_stream_does_not_silently_yield_a_partial_answer(
    tmp_path: Path,
) -> None:
    """A dropped stream must be observable, not rendered as a complete reply."""
    from leapflow.llm.openai_provider import OpenAIChat

    store = CassetteStore(tmp_path)
    messages = [{"role": "user", "content": "long answer"}]
    body = {"model": "cassette-model", "stream": True, "messages": messages}
    store.put(record_for(body, truncated_stream_response("par", "tial")))

    with CassetteProxy(store, mode=REPLAY) as proxy:
        provider = OpenAIChat(
            api_key="cassette-key",
            base_url=proxy.base_url,
            model="cassette-model",
            max_retries=1,
        )
        response = await provider.achat(messages, stream=True)

    # The content that did arrive is preserved, but no finish_reason was sent —
    # which is how a caller can tell the turn was cut short.
    assert response.content == "partial"
    assert not response.finish_reason


@pytest.mark.asyncio
async def test_replay_miss_fails_loudly_with_a_diff(tmp_path: Path) -> None:
    """An unmatched request must fail the test, never fall through to silence."""
    from leapflow.llm.openai_provider import OpenAIChat

    store = CassetteStore(tmp_path)
    store.put(record_for(_chat_body("known question"), streamed_response("ok")))

    with CassetteProxy(store, mode=REPLAY) as proxy:
        provider = OpenAIChat(
            api_key="cassette-key",
            base_url=proxy.base_url,
            model="cassette-model",
            max_retries=1,
        )
        with pytest.raises(Exception):
            await provider.achat([{"role": "user", "content": "unknown question"}], stream=True)

        with pytest.raises(AssertionError) as caught:
            proxy.assert_no_misses()

    assert "cassette miss" in str(caught.value)
    assert "Nearest stored request" in str(caught.value)


@pytest.mark.asyncio
async def test_seed_mode_persists_scripted_exchanges_as_cassettes(tmp_path: Path) -> None:
    """Seeding produces a committed store that later replays offline."""
    from leapflow.llm.openai_provider import OpenAIChat

    store = CassetteStore(tmp_path)
    messages = [{"role": "user", "content": "seed me"}]

    with CassetteProxy(store, mode=SEED, script=Script.of("seeded answer")) as proxy:
        provider = OpenAIChat(
            api_key="cassette-key",
            base_url=proxy.base_url,
            model="cassette-model",
            max_retries=1,
        )
        seeded = await provider.achat(messages, stream=True)
        proxy.assert_no_misses()

    assert seeded.content == "seeded answer"

    replayed_store = CassetteStore(tmp_path)
    assert len(replayed_store) == 1
    with CassetteProxy(replayed_store, mode=REPLAY) as proxy:
        provider = OpenAIChat(
            api_key="cassette-key",
            base_url=proxy.base_url,
            model="cassette-model",
            max_retries=1,
        )
        replayed = await provider.achat(messages, stream=True)
        proxy.assert_no_misses()

    assert replayed.content == "seeded answer"


def test_proxy_exposes_prompt_traffic_for_assertions(tmp_path: Path) -> None:
    """Journeys assert on what reached the model, e.g. that a tool result fed back."""
    store = CassetteStore(tmp_path)
    body = _chat_body("check the invoice total")
    store.put(record_for(body, streamed_response("ok")))
    proxy = CassetteProxy(store, mode=REPLAY)

    proxy.handle_chat(body)

    assert proxy.stats.call_count == 1
    assert proxy.stats.prompts_containing("invoice total")
    assert not proxy.stats.prompts_containing("purchase order")


def test_forwarding_mode_requires_an_upstream(tmp_path: Path) -> None:
    """Record/live without an upstream is a configuration error, caught at build."""
    with pytest.raises(ValueError, match="upstream base URL"):
        CassetteProxy(CassetteStore(tmp_path), mode="record")


def test_unknown_mode_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A typo in the mode env var must fail immediately, not default silently."""
    monkeypatch.setenv("LEAPFLOW_TEST_LLM_MODE", "reply")
    with pytest.raises(ValueError, match="not one of"):
        resolve_mode()


# ── Convergence: the provider-call ceiling ──────────────────────────────


def test_call_budget_cuts_off_a_non_converging_loop(tmp_path: Path) -> None:
    """A turn that keeps asking the model must be stopped at the ceiling.

    This is the guard against the failure the whole budget exists for: a loop
    that never converges would otherwise run to the engine's iteration cap,
    costing minutes offline and real money live. The ceiling has to be enforced
    at the boundary, not merely asserted after the fact.
    """
    store = CassetteStore(tmp_path)
    body = _chat_body("loop forever")
    store.put(record_for(body, streamed_response("again")))
    proxy = CassetteProxy(store, mode=REPLAY, max_calls=3)

    statuses = [proxy.handle_chat(body).status for _ in range(6)]

    assert statuses[:3] == [200, 200, 200], f"the budget bit too early: {statuses}"
    assert statuses[3:] == [400, 400, 400], f"calls past the ceiling were served: {statuses}"
    assert proxy.stats.budget_exceeded is True


def test_budget_refusal_is_not_retryable(tmp_path: Path) -> None:
    """The refusal must halt the loop, not feed the provider's retry logic.

    A 429 or 5xx would be retried, so the runaway turn would keep going and burn
    the retry budget on top of the call budget.
    """
    store = CassetteStore(tmp_path)
    body = _chat_body("one call only")
    store.put(record_for(body, streamed_response("ok")))
    proxy = CassetteProxy(store, mode=REPLAY, max_calls=1)

    proxy.handle_chat(body)
    refusal = proxy.handle_chat(body)

    assert refusal.status == 400, "a retryable status would let the loop continue"
    assert b"journey_call_budget_exceeded" in refusal.body


def test_zero_budget_means_unlimited(tmp_path: Path) -> None:
    """An unset ceiling must not accidentally block every call."""
    store = CassetteStore(tmp_path)
    body = _chat_body("unbounded")
    store.put(record_for(body, streamed_response("ok")))
    proxy = CassetteProxy(store, mode=REPLAY, max_calls=0)

    statuses = {proxy.handle_chat(body).status for _ in range(20)}

    assert statuses == {200}
    assert proxy.stats.budget_exceeded is False


def test_token_budget_cuts_off_prompt_growth(tmp_path: Path) -> None:
    """Cost must be capped by tokens too, not only by call count.

    This is the gap the call ceiling cannot close: a longer system prompt or a
    bigger tool catalogue raises the bill without adding a single round, so a
    call-count-only gate would let the live lane get quietly more expensive.
    """
    store = CassetteStore(tmp_path)
    body = _chat_body("expensive")
    # streamed_response reports 80 total tokens per response.
    store.put(record_for(body, streamed_response("ok")))
    proxy = CassetteProxy(store, mode=REPLAY, max_calls=0, max_tokens=200)

    statuses = [proxy.handle_chat(body).status for _ in range(5)]

    assert statuses[:3] == [200, 200, 200], f"budget bit too early: {statuses}"
    assert statuses[3:] == [400, 400], f"calls past the token ceiling served: {statuses}"
    assert proxy.stats.token_budget_exceeded is True
    assert proxy.stats.budget_exceeded is False, "the call ceiling must not be blamed"


def test_token_accounting_reads_streamed_and_whole_body_usage(tmp_path: Path) -> None:
    """Usage must be counted for both wire forms the engine provokes.

    The native-tool round is non-streaming and a plain answer round streams, so
    missing either form would under-count and silently disable the ceiling.
    """
    from tests._harness.cassette import json_response, total_tokens_of

    assert total_tokens_of(streamed_response("a", "b")) == 80
    assert total_tokens_of(json_response(content="hi")) == 80
    assert total_tokens_of(rate_limited_response()) == 0, "an error body reports no usage"

    store = CassetteStore(tmp_path)
    streaming = _chat_body("stream me", stream=True)
    whole = _chat_body("whole body", stream=False)
    store.put(record_for(streaming, streamed_response("ok")))
    store.put(record_for(whole, json_response(content="ok")))
    proxy = CassetteProxy(store, mode=REPLAY)

    proxy.handle_chat(streaming)
    proxy.handle_chat(whole)

    assert proxy.stats.total_tokens == 160


def test_token_budget_refusal_is_not_retryable(tmp_path: Path) -> None:
    """The refusal must halt the loop rather than feed provider retries."""
    store = CassetteStore(tmp_path)
    body = _chat_body("one only")
    store.put(record_for(body, streamed_response("ok")))
    proxy = CassetteProxy(store, mode=REPLAY, max_tokens=1)

    first = proxy.handle_chat(body)
    refusal = proxy.handle_chat(body)

    assert first.status == 200, "the first call must be served; the ceiling is cumulative"
    assert refusal.status == 400
    assert b"journey_token_budget_exceeded" in refusal.body


def test_journey_finish_distinguishes_token_from_call_exhaustion(tmp_path: Path) -> None:
    """The failure must name prompt growth, not blame a loop that did not happen."""
    from tests._harness.journey import Journey

    store = CassetteStore(tmp_path)
    body = _chat_body("grow")
    store.put(record_for(body, streamed_response("ok")))
    proxy = CassetteProxy(store, mode=REPLAY, max_tokens=1)
    proxy.handle_chat(body)
    proxy.handle_chat(body)

    journey = Journey(
        journey_id="token-probe",
        proxy=proxy,
        daemon=_LogOnlyDaemon(),
        max_llm_calls=99,
        max_llm_tokens=1,
    )
    with pytest.raises(AssertionError, match="prompt growth, not a loop"):
        journey.finish()


def test_journey_finish_reports_an_exhausted_budget(tmp_path: Path) -> None:
    """``finish()`` must name the budget as the cause, not just fail somewhere."""
    from tests._harness.journey import Journey

    store = CassetteStore(tmp_path)
    body = _chat_body("loop")
    store.put(record_for(body, streamed_response("ok")))
    proxy = CassetteProxy(store, mode=REPLAY, max_calls=1)
    proxy.handle_chat(body)
    proxy.handle_chat(body)

    journey = Journey(
        journey_id="budget-probe",
        proxy=proxy,
        daemon=_LogOnlyDaemon(),
        max_llm_calls=1,
    )
    with pytest.raises(AssertionError, match="provider-call budget"):
        journey.finish()


class _LogOnlyDaemon:
    """Minimal stand-in for the daemon handle a Journey holds.

    Only ``tail_log`` is reachable from the paths under test here; starting a real
    subprocess to assert a budget message would be the kind of cost the budget
    itself exists to avoid.
    """

    def tail_log(self, limit: int = 60) -> str:
        """Return an empty log; no daemon was started for this probe."""
        return "(no daemon)"


def test_per_model_scripts_preserve_foreground_cursor_and_repeat_last() -> None:
    from tests._harness.cassette_proxy import Script, answer

    script = Script.of("foreground one", "foreground two")
    script.model_turns["visual"] = [answer("understood"), answer("assessed")]
    def text(model: str) -> str:
        response = script.next_response(stream=False, model=model)
        assert response is not None
        return json.loads(response.body)["choices"][0]["message"]["content"]
    assert text("main") == "foreground one"
    assert text("visual") == "understood"
    assert text("visual") == text("visual") == "assessed"
    assert text("main") == text("main") == "foreground two"
    script.model_turns["empty"] = []
    assert script.next_response(stream=False, model="empty") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["seed", "replay"])
async def test_system_lanes_isolate_interleaved_provider_calls(tmp_path, mode) -> None:
    """Background and foreground calls share a model without sharing a script cursor."""
    from copy import deepcopy
    from leapflow.llm.openai_provider import OpenAIChat
    from tests._harness.cassette_proxy import answer

    teacher = "You are a trajectory evaluator with perfect hindsight."
    script = Script.of("foreground one", "foreground two")
    script.system_turns[teacher] = [answer("teacher one"), answer("teacher two")]
    script.model_turns["specialist"] = [answer("specialist one"), answer("specialist two")]
    exchanges = [
        ("main", "You are LeapFlow.", "foreground one"),
        ("main", teacher, "teacher one"),
        ("specialist", "You are LeapFlow.", "specialist one"),
        ("specialist", teacher, "teacher two"),
        ("main", teacher + " ", "foreground two"),
        ("specialist", "You are LeapFlow.", "specialist two"),
        ("main", teacher, "teacher two"),
    ]
    store = CassetteStore(tmp_path)
    for lane in ([SEED] if mode == "seed" else [SEED, REPLAY]):
        with CassetteProxy(store, mode=lane, script=script, max_calls=len(exchanges)) as proxy:
            originals = []
            for index, (model, system, expected) in enumerate(exchanges):
                messages = [{"role": "system", "content": system},
                            {"role": "user", "content": f"exchange {index}"}]
                original = deepcopy(messages)
                provider = OpenAIChat(api_key="cassette-key", base_url=proxy.base_url,
                                      model=model, max_retries=1)
                response = await provider.achat(messages, stream=index % 2 == 0)
                assert response.content == expected and messages == original
                originals.append(original)
            assert [request["messages"] for request in proxy.stats.requests] == originals
            assert proxy.stats.call_count == len(exchanges)
            assert proxy.stats.total_tokens == 80 * len(exchanges)
            proxy.assert_no_misses()
            unknown = _chat_body("unrecorded", stream=False)
            if lane == REPLAY:
                # A matching system lane cannot supply a response to a replay miss.
                unknown["messages"][0]["content"] = teacher
                strict = CassetteProxy(store, mode=REPLAY, script=script)
                assert strict.handle_chat(unknown).status != 200
                with pytest.raises(AssertionError, match="cassette miss"):
                    strict.assert_no_misses()
    script.system_turns["empty"] = []
    assert script.next_response(stream=False, model="specialist", system_prompt="empty") is None


@pytest.mark.parametrize("mode", ["seed", "replay"])
def test_teacher_symbols_echo_exact_prompt_outcome_without_grading(tmp_path, mode) -> None:
    from copy import deepcopy
    from tests._harness.cassette_proxy import answer, scripted
    from tests._harness.media_replay import bind_media_response

    outcome = {"invocation": {"invocation_id": "current-invocation"},
               "postconditions": [{"condition": "Relation holds", "status": "unknown",
                                   "evidence_refs": ["current-human-observation"]}]}
    body = _chat_body("Step 1\n  Host-owned skill_outcome: " + json.dumps(outcome), stream=False)
    original = deepcopy(body)
    template = {"invocation_id": "$request:/skill_outcomes/0/invocation/invocation_id",
                "condition": "$request:/skill_outcomes/0/postconditions/0/condition",
                "evidence_refs": "$request:/skill_outcomes/0/postconditions/0/evidence_refs",
                "instruction": "Keep the result unknown until observed."}
    store = CassetteStore(tmp_path)
    proxy = CassetteProxy(store, mode="seed", script=scripted(answer(json.dumps(template))))
    raw = []
    bind_media_response(proxy, raw)
    response = proxy.handle_chat(body)
    if mode == "replay":
        proxy = CassetteProxy(store, mode="replay")
        bind_media_response(proxy, raw)
        response = proxy.handle_chat(body)
    content = json.loads(json.loads(response.body)["choices"][0]["message"]["content"])
    assert content == {"invocation_id": "current-invocation", "condition": "Relation holds",
                       "evidence_refs": ["current-human-observation"], "instruction": template["instruction"]}
    assert body == original and raw[-1] == original and proxy.stats.call_count == 1
    proxy.assert_no_misses()


def test_structured_request_symbols_echo_only_current_input() -> None:
    from copy import deepcopy
    from tests._harness.cassette import json_response
    from tests._harness.media_replay import bind_request_symbols

    request = {"source_digest": "current", "views": [{"evidence_ref": "owned-current"}],
               "a/b": {"~": 7}, "instruction": 'Canonical instruction\n{"structural_digest":"topology"}'}
    payload = {"messages": [{"role": "user", "content": "old unrelated turn"},
        {"role": "user", "content": [{"type": "text", "text": json.dumps(request)}]}]}
    template = {"source": "$request:/source_digest", "refs": ["$request:/views/0/evidence_ref"],
                "structural": "$request:/instruction_json/structural_digest", "escaped": "$request:/a~1b/~0",
                "judgment": "unknown", "literal": "This is not a $request: pointer"}
    response = json_response(content=json.dumps(template))
    original = deepcopy(payload)
    result = bind_request_symbols(payload, response)
    content = json.loads(json.loads(result.body)["choices"][0]["message"]["content"])
    assert content == {"source": "current", "refs": ["owned-current"], "structural": "topology",
                       "escaped": 7, "judgment": "unknown", "literal": template["literal"]}
    assert payload == original and response.body != result.body
    rendered = deepcopy(payload)
    rendered["messages"][-1]["content"] = [
        {"type": "text", "text": json.dumps({key: value for key, value in request.items() if key != "instruction"})},
        {"type": "text", "text": "Task instruction:\n" + request["instruction"]}]
    assert bind_request_symbols(rendered, response).body == result.body
    for duplicate in (rendered["messages"][-1]["content"][1],
                      {"type": "text", "text": json.dumps(request)}):
        ambiguous = deepcopy(rendered)
        ambiguous["messages"][-1]["content"].append(duplicate)
        with pytest.raises(ValueError, match="exactly one structured"):
            bind_request_symbols(ambiguous, response)
    for symbol in ("$request:relative", "$request:/views/8/evidence_ref", "$request:/foreign"):
        with pytest.raises(ValueError, match="request symbol"):
            bind_request_symbols(payload, json_response(content=json.dumps({"ref": symbol})))
    with pytest.raises(ValueError, match="structured multimodal"):
        bind_request_symbols({"messages": [{"role": "user", "content": "plain"}]}, response)
    plain = json_response(content="no symbols")
    assert bind_request_symbols({}, plain) is plain
    streaming = streamed_response("$request:/source_digest")
    assert bind_request_symbols({}, streaming) is streaming

    from tests.journeys.test_r5_learning import _OriginalAnswer, _ORIGINAL_STAGES

    for capacity in (8, 12, 16):
        views = [{"evidence_ref": f"frame-{index}", "interval": {"start_s": index * 45.535 / (capacity - 1),
                  "end_s": index * 45.535 / (capacity - 1)}} for index in range(capacity)]
        data = {"source_digest": "original", "source_interval": {"start_s": 0, "end_s": 45.57},
                "revision": "current", "inspected_intervals": [view["interval"] for view in views],
                "omitted_intervals": [], "goal": "Present the carton", "views": views}
        actual = {"messages": [{"role": "user", "content": [{"type": "text", "text": json.dumps(data)}]}]}
        template = _OriginalAnswer(requests=[actual], refined=True).render(stream=False, model="cassette-model")
        bound = bind_request_symbols(actual, template)
        result = json.loads(json.loads(bound.body)["choices"][0]["message"]["content"])
        described = {(ref, stamp) for item in result["transitions"]
                     for claims, stamp in ((item["before"], item["interval"]["start_s"]),
                                           (item["after"], item["interval"]["end_s"]))
                     for claim in claims for ref in claim["evidence_refs"]}
        assert all((view["evidence_ref"], view["interval"]["start_s"]) in described for view in views)
        actions = [item["action"]["text"] for item in result["transitions"]]
        assert [action for index, action in enumerate(actions) if index == 0 or action != actions[index - 1]] == [
            step for stage in _ORIGINAL_STAGES for step in stage[3]]


# ── Mode awareness ───────────────────────────────────────────────


def test_forwarding_modes_ignore_the_cassette_store(tmp_path: Path) -> None:
    """Live and record must reach the provider even when a recording exists.

    Serving a stored answer in a forwarding mode would make the live lane assert
    against recordings — exactly the drift it is there to detect. It is also why
    a journey asserting on injected failures cannot run live: the injection lives
    in the store, which these modes bypass.
    """
    from tests._harness.cassette_proxy import _FORWARD_MODES

    assert set(_FORWARD_MODES) == {"record", "live"}

    store = CassetteStore(tmp_path)
    body = _chat_body("stored")
    store.put(record_for(body, streamed_response("from the store")))

    proxy = CassetteProxy(
        store,
        mode="live",
        upstream_base_url="http://127.0.0.1:1/v1",
        upstream_api_key="k",
    )
    # Port 1 refuses connections, so a forwarded call raises rather than quietly
    # returning the stored response.
    with pytest.raises(Exception):
        proxy.handle_chat(body)


# ── Daemon environment hermeticity ───────────────────────────────────────


def test_hermetic_env_drops_inherited_leapflow_variables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A developer's real credentials and data dir must never reach the daemon.

    Without this, a journey would read and write the user's actual profile and
    could spend real tokens while claiming to run offline.
    """
    monkeypatch.setenv("LEAPFLOW_LLM_API_KEY", "sk-real-user-key")
    monkeypatch.setenv("LEAPFLOW_DATA_DIR", str(Path.home() / ".leapflow"))
    monkeypatch.setenv("LEAPFLOW_GATEWAY_MANIFEST", "/somewhere/real.yaml")
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))

    env = hermetic_env(
        data_dir=tmp_path / "data",
        profile="default",
        llm_base_url="http://127.0.0.1:1/v1",
    )

    assert env["LEAPFLOW_LLM_API_KEY"] == "cassette-key"
    assert env["LEAPFLOW_DATA_DIR"] == str(tmp_path / "data")
    assert "LEAPFLOW_GATEWAY_MANIFEST" not in env, "inherited LEAPFLOW_* must be stripped"
    assert env["PATH"], "non-LeapFlow environment must be preserved"


def test_hermetic_env_can_remove_pinned_process_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Removing a test override must not restore inherited provider settings."""
    monkeypatch.setenv("LEAPFLOW_LLM_MODEL", "inherited-model")
    monkeypatch.setenv("LEAPFLOW_LLM_CONTEXT_LENGTH", "8192")
    env = hermetic_env(
        data_dir=tmp_path,
        profile="default",
        llm_base_url="http://127.0.0.1:9/v1",
        extra={
            "LEAPFLOW_LLM_MODEL": None,
            "LEAPFLOW_LLM_CONTEXT_LENGTH": None,
            "LEAPFLOW_HARDWARE_ENABLED": "0",
            "LEAPFLOW_ABSENT_OVERRIDE": None,
        },
    )
    assert "LEAPFLOW_LLM_MODEL" not in env
    assert "LEAPFLOW_LLM_CONTEXT_LENGTH" not in env
    assert "LEAPFLOW_ABSENT_OVERRIDE" not in env
    assert env["LEAPFLOW_HARDWARE_ENABLED"] == "0"
    assert env["LEAPFLOW_DATA_DIR"] == str(tmp_path)
    assert env["LEAPFLOW_LLM_API_KEY"] == "cassette-key"
    assert env["LEAPFLOW_LLM_BASE_URL"] == "http://127.0.0.1:9/v1"


def test_hermetic_env_child_loads_the_parents_package(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Scratch-directory subprocesses must verify the checkout used by pytest."""
    import subprocess
    import sys

    import leapflow

    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "unrelated"))
    env = hermetic_env(data_dir=tmp_path, profile="default", llm_base_url="http://x/v1")
    package_root = str(Path(leapflow.__file__).resolve().parent.parent)
    assert env["PYTHONPATH"].split(os.pathsep) == [package_root, str(tmp_path / "unrelated")]
    result = subprocess.run(
        [sys.executable, "-c", "import leapflow; print(leapflow.__file__)"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=10,
        check=True,
    )
    assert Path(result.stdout.strip()).resolve() == Path(leapflow.__file__).resolve()


def test_hermetic_env_points_every_provider_at_the_proxy(tmp_path: Path) -> None:
    """Aux and VLM clients must not be able to reach the network independently."""
    env = hermetic_env(
        data_dir=tmp_path,
        profile="default",
        llm_base_url="http://127.0.0.1:9/v1",
    )
    for key in ("LEAPFLOW_LLM_BASE_URL", "LEAPFLOW_LLM_AUX_BASE_URL", "LEAPFLOW_VLM_BASE_URL"):
        assert env[key] == "http://127.0.0.1:9/v1"


def test_hermetic_env_forces_mock_host(tmp_path: Path) -> None:
    """OS-host mocking is the one legitimate mock: CI has no macOS perception."""
    env = hermetic_env(data_dir=tmp_path, profile="default", llm_base_url="http://x/v1")
    assert env["LEAPFLOW_MOCK_HOST"] == "1"


def test_hermetic_env_excludes_loopback_from_system_proxies(tmp_path: Path) -> None:
    """Cassette traffic must reach the loopback proxy, never a system proxy.

    httpx honours macOS System Configuration proxies even for loopback
    addresses, so on a dev machine running a local proxy app every journey
    received a 502 from that proxy before its request could reach the cassette
    store. ``NO_PROXY`` pins loopback to a direct connection.
    """
    env = hermetic_env(data_dir=tmp_path, profile="default", llm_base_url="http://x/v1")
    assert env["NO_PROXY"] == "127.0.0.1,localhost,::1"
    assert env["no_proxy"] == env["NO_PROXY"], "httpx reads both cases"


# ════════════════════════════════════════════════════════════════
# The derived fixture is a contract, not an inventory
# ════════════════════════════════════════════════════════════════


def test_the_shape_fixture_holds_no_volatile_inventory() -> None:
    """``--check`` may only fail on provider drift, never on corpus growth.

    The file used to record how many exchanges it was distilled from, and ``--check``
    compared the whole rendered text. Adding a journey therefore turned CI red with a
    diff whose shapes were byte-identical -- ``37`` versus ``200`` -- so the gate
    stopped meaning "a provider changed" and started meaning "somebody added a test".
    A gate that fires on unrelated growth as loudly as on real drift gets ignored,
    and then the drift it exists for goes unnoticed too.
    """
    import json
    from pathlib import Path

    fixture = (
        Path(__file__).resolve().parents[1]
        / "tests" / "_fixtures" / "llm_responses" / "response_shapes.json"
    )
    stored = json.loads(fixture.read_text(encoding="utf-8"))
    volatile = [key for key in stored if "seen" in key or "count" in key or "total" in key]
    assert not volatile, (
        f"{volatile} vary with the size of the corpus, so --check would fail on "
        "changes that are not provider drift"
    )
    assert "completion_shapes" in stored, "the contract itself must still be there"


def test_the_shape_fixture_is_in_sync_with_the_stored_exchanges() -> None:
    """The gate's own promise: run it, and it must be green on a clean tree.

    Asserted here rather than left to CI, because a check nobody can run locally is a
    check that gets fixed by deleting it.
    """
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "tools/sync_fixtures.py", "--check"],
        cwd=repo, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, (
        f"sync_fixtures --check failed:\n{result.stdout}\n{result.stderr}"
    )
