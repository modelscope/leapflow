# Copyright (c) Alibaba, Inc. and its affiliates.
"""Run subcommand — execute a skill by trigger match or explicit name."""

from __future__ import annotations

import logging
import re
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

from leapflow.cli.helpers import require_initialized
from leapflow.engine.situational_assessor import AssessmentVerdict

if TYPE_CHECKING:
    from leapflow.cli.context import Context
    from leapflow.skills.registry import Skill
    from leapflow.daemon.client import DaemonClient

logger = logging.getLogger(__name__)

_PARAM_PATH_RE = re.compile(r"(?:/[\w.@~-]+)+(?:/[\w.@~-]*)*|~(?:/[\w.@~-]+)+")


async def _extract_params_from_prompt(
    prompt: str,
    skill: "Skill",
    llm: Any,
) -> Dict[str, Any]:
    """Extract declared skill parameters from a natural-language prompt."""
    params = skill.parameters
    if not params:
        return {}

    if llm is not None:
        extracted = await _llm_extract_params(prompt, skill, params, llm)
        if extracted:
            return extracted

    return _heuristic_extract_params(prompt, params)


async def _llm_extract_params(
    prompt: str, skill: "Skill", params: list, llm: Any,
) -> Dict[str, Any]:
    """Semantic parameter extraction via LLM (streamed)."""
    try:
        from leapflow.llm.message_builder import build_system_message, build_user_message_text
        from leapflow.utils.stream_progress import StreamProgressWriter

        param_desc = "\n".join(
            f"- {p.name} ({p.type}, {'required' if p.required else 'optional'}): "
            f"{p.description or p.name}"
            for p in params
        )
        writer = StreamProgressWriter(prefix="  │ ")
        resp = await llm.achat(
            [
                build_system_message(
                    "Extract parameter values from the user's request. "
                    "Return ONLY a JSON object mapping parameter names to values. "
                    "If a value cannot be determined, omit it."
                ),
                build_user_message_text(
                    f"User request: {prompt}\n\n"
                    f"Skill: {skill.name} — {skill.description}\n\n"
                    f"Parameters to extract:\n{param_desc}"
                ),
            ],
            stream=True,
            enable_thinking=False,
            on_chunk=writer,
        )
        writer.finish()
        raw = resp.content or ""
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end != -1:
            import json as _json
            data = _json.loads(raw[start : end + 1])
            return {
                p.name: data[p.name]
                for p in params
                if p.name in data and data[p.name] is not None
            }
    except Exception:
        logger.debug("param_extraction.llm_failed", exc_info=True)
    return {}


def _heuristic_extract_params(
    prompt: str, params: list,
) -> Dict[str, Any]:
    """Regex-based fallback for path/number extraction when LLM is unavailable."""
    extracted: Dict[str, Any] = {}
    path_matches = _PARAM_PATH_RE.findall(prompt)

    for p in params:
        if p.type in ("path", "str") and path_matches:
            extracted[p.name] = path_matches.pop(0)

    return extracted


_VERDICT_LABELS = {
    AssessmentVerdict.ALREADY_DONE: ("ALREADY DONE", "\033[33m"),
    AssessmentVerdict.BLOCKED: ("BLOCKED", "\033[31m"),
    AssessmentVerdict.RISKY: ("CAUTION", "\033[33m"),
}


async def _run_assessment(
    ctx: "Context", prompt: str, skill: "Skill", params: Dict[str, Any],
) -> bool:
    """Run situational assessment. Returns True if execution should proceed."""
    if not hasattr(ctx, "assessor") or ctx.assessor is None:
        return True

    sys.stderr.write("\033[2m→ Assessing situation...\033[0m\n")
    sys.stderr.flush()

    assessment = await ctx.assessor.assess(prompt, skill, params)

    if assessment.verdict == AssessmentVerdict.READY:
        return True

    label, color = _VERDICT_LABELS.get(
        assessment.verdict, ("UNKNOWN", "\033[2m")
    )
    _RESET = "\033[0m"
    sys.stderr.write(f"{color}  [{label}] {assessment.reason}{_RESET}\n")
    if assessment.suggestions:
        for s in assessment.suggestions:
            sys.stderr.write(f"\033[2m  → {s}{_RESET}\n")
    sys.stderr.flush()

    try:
        response = input("  Proceed anyway? (yes/no) ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        response = "no"

    return response in ("y", "yes", "确认", "好")


def _print_execution_result(result: Any) -> None:
    """Print execution result as formatted JSON."""
    import json as _json
    from leapflow.engine.confirmation import StepResult

    output_data: Any
    if isinstance(result.output, list) and result.output and isinstance(result.output[0], StepResult):
        output_data = [
            {
                "step": r.step_idx + 1,
                "total": r.total,
                "instruction": r.description,
                "status": r.status,
                "output": r.output,
            }
            for r in result.output
        ]
    else:
        output_data = result.output

    payload = {
        "ok": result.ok,
        "skill": result.skill_name,
        "output": output_data,
    }
    if result.error:
        payload["error"] = result.error
    if result.duration_s:
        payload["duration_s"] = round(result.duration_s, 1)
    if result.steps_total:
        payload["steps_executed"] = result.steps_executed
        payload["steps_total"] = result.steps_total

    print(_json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def document_run_prompt(skill_dir: str, prompt: str) -> str:
    """Use the document's discovery alias without interpreting its parameters."""
    return f"/{Path(skill_dir).name}" + (f" {prompt}" if prompt else "")


def _document_step_refusal() -> int:
    print("--step applies to code-backed skills. Invoke learned documents without --step; "
          "the grounded engine plan and downstream approvals remain mandatory.")
    return 1


async def cmd_run_daemon(
    client: "DaemonClient", prompt: str, skill_name: Optional[str], step: bool, auto: bool = False,
    *, session_id: str = "", profile_id: str = "",
) -> Optional[int]:
    """Route documents and ordinary reasoning to the profile's authoritative engine.

    Code-backed explicit/step execution retains its existing local session route;
    no document callable or second reasoning loop is registered.
    """
    from leapflow.cli.commands.chat import cmd_chat_daemon

    if skill_name:
        detail = await client.command_execute("skill show", skill_name, session_id=session_id,
            workspace_root=str(Path.cwd().resolve()))
        if not detail.get("ok"):
            print(detail.get("error") or detail.get("message") or "Skill unavailable.")
            return 1
        if "content" not in detail:
            return None
        if step:
            return _document_step_refusal()
        return await _document_session(client, Path(detail["skill_dir"]).name,
                                       document_run_prompt(detail["skill_dir"], prompt),
                                       session_id=session_id, profile_id=profile_id)
    if step:
        return None
    return await cmd_chat_daemon(client, prompt, False, session_id=session_id, profile_id=profile_id)


async def _document_session(client: "DaemonClient", name: str, first: str, *, session_id: str,
                            profile_id: str) -> int:
    """One supervised session for a learned document.

    The operator answers the document's questions in the same session instead of
    having to know the session id and resume by hand.
    """
    from leapflow.cli.commands.chat import cmd_chat_daemon

    session_id = session_id or uuid.uuid4().hex
    code = await cmd_chat_daemon(client, first, False, session_id=session_id, profile_id=profile_id)
    while code == 0 and sys.stdin.isatty():
        try:
            reply = input("Reply to continue this session (Enter to finish): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not reply:
            break
        code = await cmd_chat_daemon(client, f"/{name} {reply}", False, session_id=session_id, profile_id=profile_id)
    print(f"Session {session_id}; continue later with: leap --resume {session_id} run --skill {name} \"<reply>\"")
    return code


async def cmd_run(ctx: "Context", prompt: str, skill_name: Optional[str], step: bool, auto: bool = False) -> int:
    require_initialized(ctx)
    from leapflow.utils.terminal_io import TerminalIOProvider
    from leapflow.engine.confirmation import ConfirmLevel

    io = TerminalIOProvider()
    if step:
        confirm_override = ConfirmLevel.STEP
    else:
        confirm_override = ConfirmLevel.AUTO

    if skill_name:
        index = getattr(ctx, "skill_index", None)
        entry = index.get_entry(skill_name) if index else None
        if entry is not None:
            if step:
                return _document_step_refusal()
            from leapflow.cli.commands.chat import cmd_chat

            return await cmd_chat(ctx, document_run_prompt(entry.skill_dir, prompt), False)
        sys.stderr.write(f"\033[2m→ Executing skill: {skill_name}\033[0m\n")
        sys.stderr.flush()
        skill = ctx.registry.get(skill_name)
        params: Dict[str, Any] = {}
        if skill and prompt:
            params = await _extract_params_from_prompt(prompt, skill, ctx.llm)
        if prompt:
            params["user_goal"] = prompt
        if skill and not await _run_assessment(ctx, prompt or skill_name, skill, params):
            return 0
        result = await ctx.session.execute_skill(
            skill_name, params or None, io=io, confirm_override=confirm_override,
        )
        _print_execution_result(result)
        return 0 if result.ok else 1

    match = ctx.session.find_skill_match(prompt, threshold=0.3)

    if match is None:
        sys.stderr.write("\033[2m→ Selecting capabilities through the LLM agent...\033[0m\n")
        sys.stderr.flush()
        from leapflow.cli.commands.chat import cmd_chat

        return await cmd_chat(ctx, prompt, False)

    skill = match.skill
    m = skill.metadata
    print("[ MATCHED SKILL ]")
    print(f"  Name:        {skill.name} (v{m.version})")
    print(
        f'  Confidence:  {match.score:.0%}  (matched trigger: "{match.matched_trigger}")'
    )
    print(f"  Description: {skill.description}")
    print(f"  Source:      {m.source}")
    preconds = (
        getattr(skill, "preconditions", None)
        or getattr(skill, "pre_conditions", None)
    )
    if preconds:
        print(f"  Preconds:    {', '.join(preconds)}")
    print()

    sys.stderr.write("\033[2m→ Extracting parameters...\033[0m\n")
    sys.stderr.flush()
    params = await _extract_params_from_prompt(prompt, skill, ctx.llm)
    params["user_goal"] = prompt
    if params:
        param_display = ", ".join(f"{k}={v!r}" for k, v in params.items() if k != "user_goal")
        if param_display:
            sys.stderr.write(f"\033[2m  params: {param_display}\033[0m\n")
            sys.stderr.flush()

    if not await _run_assessment(ctx, prompt, skill, params):
        return 0

    result = await ctx.session.execute_skill(
        skill.name, params, io=io, confirm_override=confirm_override,
    )
    _print_execution_result(result)
    return 0 if result.ok else 1
