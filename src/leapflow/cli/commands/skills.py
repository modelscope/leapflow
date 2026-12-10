# Copyright (c) Alibaba, Inc. and its affiliates.
"""Skills subcommand — list, show, export, import, disable, delete, audit, sessions."""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from leapflow.cli.helpers import require_initialized
from leapflow.domain.events import RecordScope

if TYPE_CHECKING:
    from leapflow.cli.context import Context
    from leapflow.daemon.client import DaemonClient


DAEMON_SKILL_ACTIONS = frozenset({"list", "show", "disable", "delete", "review", "approve", "reject", "rollback"})


async def cmd_skills_daemon(
    client: "DaemonClient", action: str, name: str = "", *,
    revision: Optional[int] = None, include_suggestions: bool = False, session_id: str = "",
) -> int:
    """Use the authoritative profile writer and existing skill command projections."""
    import shlex

    from leapflow.cli.commands.slash_handlers import render_command_payload
    from leapflow.cli.tui_app import LeapConsole, detect_theme

    command = "skill" if action == "list" else f"skill {action}"
    arguments = name
    if action == "rollback":
        if not name or revision is None or revision < 1:
            print("Usage: leap skills rollback <name> --revision <revision>")
            return 1
        arguments = f"{shlex.quote(name)} {revision}"
    elif action in {"review", "approve", "reject"}:
        arguments = shlex.quote(name) if name else ""
    console = LeapConsole(detect_theme())
    payload = await client.command_execute(command, arguments, session_id=session_id,
        workspace_root=str(Path.cwd().resolve()))
    render_command_payload(console, payload)
    if not payload.get("ok"):
        return 1
    if action == "list" and include_suggestions:
        pending = await client.command_execute("skill review", session_id=session_id,
            workspace_root=str(Path.cwd().resolve()))
        render_command_payload(console, pending)
        if not pending.get("ok"):
            return 1
    return 0


async def cmd_skills(
    ctx: "Context",
    action: str,
    name: Optional[str],
    output: Optional[str] = None,
    limit: int = 20,
    *,
    include_suggestions: bool = False,
    revision: Optional[int] = None,
) -> int:
    require_initialized(ctx)
    if action in ("review", "approve", "reject", "rollback"):
        payload = await asyncio.to_thread(revision_payload, ctx, action, name or "", revision=revision)
        print(payload.get("message", payload.get("error", "")))
        return 0 if payload["ok"] else 1
    if action == "list":
        skills = skill_inventory(ctx)
        if not skills:
            print("No skills available.")
        else:
            print(f"{'Name':<25} {'Revision':<10} {'Maturity':<12} {'State':<12} Description")
            print("-" * 80)
            for item in skills:
                print(f"{item['name']:<25} v{item['version']:<9} {item.get('maturity', {}).get('tier', 'code_backed'):<12} {item.get('curation_state', 'active'):<12} {item['description'][:40]}")
        if include_suggestions and ctx.skill_lib is not None:
            pending = ctx.skill_lib.query_suggestions(limit=20, scope=caller_scope(ctx))
            if pending:
                print()
                print(f"[ PENDING SUGGESTIONS ({len(pending)}) ]")
                print(f"{'Title':<35} {'Similarity':<12} Linked skill")
                print("-" * 80)
                for sug in pending:
                    title = (sug.get("candidate_title") or "")[:34]
                    sim = sug.get("similarity_score", 0.0)
                    linked = sug.get("existing_skill_title", "") or "-"
                    print(f"{title:<35} {sim:<11.0%} {linked}")
        return 0

    if action == "show":
        if not name:
            print("Usage: leap skills show <name>")
            return 1
        detail = document_detail(ctx, name)
        if detail is not None:
            print(f"Name: {detail['name']}\nRevision: {detail['version']}\nState: {detail['curation_state']}\nReadiness: {detail['readiness']}")
            print(f"Maturity: {detail['maturity']['tier']} (no approval exemption)")
            print(detail["content"])
            if detail.get("revision_history"):
                print("Revision history: " + json.dumps(detail["revision_history"]))
            return 0
        skill = ctx.registry.get(name)
        if skill is None:
            print(f"Skill '{name}' not found.")
            return 1
        m = skill.metadata
        print(f"Name:        {skill.name}")
        print(f"Description: {skill.description}")
        print(f"Version:     v{m.version}")
        print(f"Confidence:  {m.confidence:.0%}")
        print(f"Source:      {m.source}")
        if skill.triggers:
            print(f"Triggers:    {', '.join(skill.triggers)}")
        if skill.preconditions:
            print(f"Preconditions: {skill.preconditions}")
        return 0

    if action == "export":
        if not name:
            print("Usage: leap skills export <name> [-o output.json]")
            return 1
        return _export_skill(ctx, name, output)

    if action == "import":
        if not name:
            print("Usage: leap skills import <file.json>")
            return 1
        return _import_skill(ctx, name)

    if action == "disable":
        if not name:
            print("Usage: leap skills disable <name>")
            return 1
        found = archive_document(ctx, name, reason="user disabled")
        if ctx.skill_lib and ctx.skill_lib.deactivate_parameterized(name):
            found = True
        if ctx.registry.unregister(name):
            found = True
        print(f"Skill '{name}' disabled." if found else f"Skill '{name}' not found.")
        return 0 if found else 1

    if action == "delete":
        if not name:
            print("Usage: leap skills delete <name>")
            return 1
        found = archive_document(ctx, name, reason="user deleted; document retained for recovery")
        if ctx.skill_lib:
            stored = ctx.skill_lib.load_skill_by_title(name)
            if stored:
                stored.status = "deleted"
                ctx.skill_lib.update_skill(stored)
                found = True
            if ctx.skill_lib.deactivate_parameterized(name):
                found = True
        if ctx.registry.unregister(name):
            found = True
        print(f"Skill '{name}' deleted." if found else f"Skill '{name}' not found.")
        return 0 if found else 1

    if action == "audit":
        if ctx.skill_lib is None:
            print("Skill library not available.")
            return 1
        skill_filter = name
        history = ctx.skill_lib.query_history(skill_name=skill_filter, limit=limit)
        if not history:
            print("(no execution history)")
            return 0
        print(
            f"{'Time':<20} {'Event':<24} {'Skill':<20} {'Status':<10} Duration"
        )
        print("-" * 90)
        for row in history:
            ts_raw = row.get("ts") or row.get("timestamp") or ""
            if isinstance(ts_raw, (int, float)):
                from datetime import datetime
                ts = datetime.fromtimestamp(ts_raw).strftime("%Y-%m-%d %H:%M:%S")
            else:
                ts = str(ts_raw)[:19]
            ev = row.get("event", "")
            sk = row.get("skill", "") or row.get("skill_name", "")
            ok = row.get("ok")
            if ok is True:
                st = "ok"
            elif ok is False:
                st = "failed"
            else:
                st = row.get("status", "") or row.get("level", "")
            dur_raw = row.get("duration_s", row.get("duration_ms", ""))
            if isinstance(dur_raw, (int, float)):
                dur = f"{dur_raw:.1f}s"
            else:
                dur = str(dur_raw)
            print(f"{ts:<20} {ev:<24} {sk:<20} {st:<10} {dur}")
        return 0

    if action == "sessions":
        sessions = ctx.session_store.list_recent(limit=limit)
        if not sessions:
            print("No learning sessions recorded.")
            return 0
        from datetime import datetime
        print(f"{'ID':<18} {'Status':<12} {'Steps':<7} {'Goal':<30} Started")
        print("-" * 90)
        for s in sessions:
            ts = datetime.fromtimestamp(s["start_time"]).strftime("%Y-%m-%d %H:%M")
            goal = (s["goal"] or "")[:29]
            traj = ctx.imitation.store.load_trajectory(s["trajectory_id"])
            steps = traj.step_count if traj else "?"
            print(f"{s['session_id']:<18} {s['status']:<12} {steps:<7} {goal:<30} {ts}")
        resumable = [s for s in sessions if s["status"] == "recording"]
        if resumable:
            print()
            print(f"Resumable: {len(resumable)} session(s). Use: leap teach --resume <ID>")
        return 0

    print(f"Unknown skills action: {action}")
    return 1


def skill_inventory(ctx: "Context") -> list[dict]:
    """One document/code inventory for terminal and daemon command adapters."""
    from dataclasses import asdict

    index = getattr(ctx, "skill_index", None)
    items = {e.name: {**asdict(e), "version": e.revision,
             "readiness": e.readiness_error or ("dependencies_declared" if e.dependencies_assessed else "unassessed")}
             for e in index.get_entries(include_archived=True)} if index else {}
    for name, item in items.items():
        detail = document_detail(ctx, name)
        if detail is not None:
            item["maturity"] = detail["maturity"]
    if ctx.registry:
        for skill in ctx.registry.list_all():
            items.setdefault(skill.name, {"name": skill.name, "description": skill.description,
                "version": skill.metadata.version, "confidence": skill.metadata.confidence,
                "curation_state": "active", "readiness": "code_backed"})
    return list(items.values())


def document_detail(ctx: "Context", name: str) -> Optional[dict]:
    """Show an artifact even when unavailable or disabled; never activate it."""
    index = getattr(ctx, "skill_index", None)
    entry = index.get_entry(name) if index else None
    if entry is None:
        return None
    from dataclasses import asdict

    from leapflow.learning.skill_outcome import document_evidence_status

    content = (Path(entry.skill_dir) / "SKILL.md").read_text(encoding="utf-8")
    library = getattr(ctx, "skill_lib", None)
    revisions = getattr(getattr(ctx, "doc_store", None), "revisions", None)
    return {**asdict(entry), "version": entry.revision,
            "readiness": entry.readiness_error or ("dependencies_declared" if entry.dependencies_assessed else "unassessed"),
            "content": content, "triggers": [],
            "maturity": document_evidence_status(library, entry.skill_id, hashlib.sha256(content.encode()).hexdigest()),
            "revision_history": revisions.history(entry.skill_id) if revisions else []}


def caller_scope(ctx: "Context", *, session_id: str | None = None, workspace_root: str | None = None) -> RecordScope:
    """Resolve caller identity, never a daemon's most recently active engine."""
    from leapflow.layout import workspace_id_for_path
    from leapflow.tools.execution_context import current_tool_context

    tool = current_tool_context()
    settings = getattr(ctx, "settings", None)
    profile = str(getattr(settings, "profile", "") or "")
    root = workspace_root if workspace_root is not None else (
        str(tool.workspace_root) if tool else str(getattr(settings, "workspace_root", "") or ""))
    session = session_id if session_id is not None else (tool.session_id if tool else str(getattr(ctx, "session_id", "") or ""))
    return RecordScope(profile, workspace_id_for_path(Path(root)) if root else "", session)


def revision_payload(ctx: "Context", action: str, name: str = "", *, revision: Optional[int] = None,
                     scope: RecordScope | None = None) -> dict:
    """One explicit review/accept/reject/rollback path for CLI and both TUI modes."""
    library = getattr(ctx, "skill_lib", None)
    documents = getattr(ctx, "doc_store", None)
    if library is None:
        return {"ok": False, "error": "Persistent skill suggestions are unavailable"}
    scope = scope if scope is not None else caller_scope(ctx)
    try:
        if action == "review":
            selected = [library.load_suggestion(name, scope=scope)] if name else library.load_pending_suggestions(scope=scope)
            selected = [item for item in selected if item is not None]
            # Review the actual portable change and diagnosis without disclosing
            # private media locators, subject bindings, or receipt internals.
            lines = [f"{item.suggestion_id}: {item.existing_skill_title} [{item.status}]\n"
                     f"  Proposed changes: {json.dumps({key: value for key, value in item.proposed_changes.items() if key not in ('runtime_evidence', 'media_evidence', 'document_revision')}, ensure_ascii=False)}"
                     for item in selected]
            return {"ok": True, "message": "\n".join(lines) or "No pending skill suggestions.",
                    "suggestion_ids": [item.suggestion_id for item in selected]}
        if action == "rollback":
            if not name or revision is None or revision < 1:
                raise ValueError("Usage: /skill rollback <name> <revision>; CLI: leap skills rollback <name> --revision <revision>")
            service = getattr(documents, "revisions", None)
            if service is None:
                raise ValueError("Immutable revision storage is unavailable; document was not changed")
            merged = service.rollback(name, revision)
        else:
            suggestion = library.load_suggestion(name, scope=scope)
            if suggestion is None:
                raise ValueError("Select a suggestion ID from /skill review in the originating caller's session")
            if action == "reject":
                if suggestion.status != "pending":
                    raise ValueError("Only pending suggestions can be rejected")
                library.resolve_suggestion(name, "rejected", scope=scope)
                return {"ok": True, "message": f"Rejected suggestion {name}; document unchanged."}
            if action != "approve":
                raise ValueError("Unknown revision action")
            from leapflow.learning.active_learning import SkillMerger

            merged = SkillMerger(doc_store=documents, registry=getattr(ctx, "registry", None)).apply(suggestion, library)
        return {"ok": True, "message": f"Skill '{merged.title}' now uses revision {merged.version}; approvals still apply.",
                "revision": merged.version, "skill_id": merged.skill_id}
    except (OSError, ValueError, KeyError) as exc:
        return {"ok": False, "error": str(exc)}


def archive_document(ctx: "Context", name: str, *, reason: str) -> bool:
    """Persist disablement in the existing curation table, not editable skill prose."""
    index = getattr(ctx, "skill_index", None)
    entry = index.get_entry(name) if index else None
    if entry is None:
        return False
    curator = getattr(ctx, "skill_curator", None)
    if curator is None:
        raise RuntimeError("Persistent skill curation is unavailable; document was not disabled.")
    curator.record_activity(entry.name)
    curator.archive(entry.name, reason)
    return True


def _export_skill(ctx: "Context", name: str, output_path: Optional[str]) -> int:
    """Export a skill as a standard SKILL.md folder (or JSON fallback)."""
    if ctx.doc_store and ctx.doc_store.exists(name):
        dest = output_path or name
        dest_path = Path(dest)
        if dest_path.suffix == ".json":
            pass
        else:
            import shutil
            src = ctx.doc_store.skills_dir / name
            dest_path.mkdir(parents=True, exist_ok=True)
            for f in src.iterdir():
                shutil.copy2(f, dest_path / f.name)
            print(f"Skill '{name}' exported to: {dest_path}/")
            return 0

    if ctx.skill_lib is None:
        print("Skill library not available.")
        return 1

    all_skills = ctx.skill_lib.load_all_active()
    skill = None
    for s in all_skills:
        if s.title == name or s.skill_id == name:
            skill = s
            break

    if skill is None:
        reg_skill = ctx.registry.get(name)
        if reg_skill is None:
            print(f"Skill '{name}' not found in library or registry.")
            return 1
        export_data = {
            "name": reg_skill.name,
            "description": reg_skill.description,
            "triggers": reg_skill.triggers,
            "version": reg_skill.metadata.version,
            "confidence": reg_skill.metadata.confidence,
            "source": reg_skill.metadata.source,
        }
    else:
        export_data = {
            "skill_id": skill.skill_id,
            "title": skill.title,
            "trigger_phrases": skill.trigger_phrases,
            "steps": skill.steps,
            "parameters": skill.parameters,
            "pre_conditions": skill.pre_conditions,
            "post_conditions": skill.post_conditions,
            "app_sequence": skill.app_sequence,
            "action_names": skill.action_names,
            "confidence": skill.confidence,
            "version": skill.version,
            "status": skill.status,
        }

    dest = output_path or f"{name.replace(' ', '_')}.skill.json"
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)
    print(f"Skill '{name}' exported to: {dest}")
    return 0


def _import_skill(ctx: "Context", file_path: str) -> int:
    """Import a skill from a SKILL.md folder or JSON file."""
    path = Path(file_path)
    if not path.exists():
        print(f"File not found: {file_path}")
        return 1

    skill_md = path / "SKILL.md" if path.is_dir() else None
    if skill_md and skill_md.exists():
        if ctx.doc_store is None:
            print("Skill document store not available.")
            return 1
        from leapflow.learning.document import SkillDocParser
        content = skill_md.read_text(encoding="utf-8")
        doc = SkillDocParser().parse(content)
        if not doc.name:
            print("Failed to parse SKILL.md: missing skill name.")
            return 1
        try:
            ctx.doc_store.save(doc, overwrite=False)
        except (OSError, ValueError) as exc:
            print(f"Skill import refused: {exc}")
            return 1
        print(f"Skill '{doc.name}' imported from SKILL.md.")
        return 0

    if ctx.skill_lib is None:
        print("Skill library not available.")
        return 1

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"Failed to read file: {e}")
        return 1

    from leapflow.storage.skill_library import StoredSkill

    skill = StoredSkill(
        skill_id=data.get("skill_id", uuid.uuid4().hex[:16]),
        title=data.get("title", data.get("name", "Imported skill")),
        trigger_phrases=data.get("trigger_phrases", data.get("triggers", [])),
        steps=data.get("steps", []),
        parameters=data.get("parameters", []),
        pre_conditions=data.get("pre_conditions", []),
        post_conditions=data.get("post_conditions", []),
        app_sequence=data.get("app_sequence", []),
        action_names=data.get("action_names", []),
        confidence=data.get("confidence", 0.5),
        version=data.get("version", 1),
        status=data.get("status", "active"),
        source_trajectory_id=data.get("source_trajectory_id", ""),
        source_episode_id=data.get("source_episode_id", ""),
    )

    ctx.skill_lib.save_skill(skill)
    print(f"Skill '{skill.title}' imported successfully (id: {skill.skill_id}).")
    return 0
