# Copyright (c) Alibaba, Inc. and its affiliates.
"""Atomic canonical summary replacement in the existing conversation owner."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from leapflow.storage.conversation_store import ConversationMessage, DuckDBConversationStore


def commit_summary(store: DuckDBConversationStore, session_id: str, sources: list[ConversationMessage],
                   content: str, *, workspace_root: str, token_count: int) -> ConversationMessage | None:
    """Compare complete source snapshots and commit their replacement together.

    The caller validates its frame immediately before this synchronous operation.
    Resolve a connection once for this transaction, never across threads or awaits.
    A stale source, foreign workspace, or pinned/frozen source leaves originals active.
    """
    if not sources or not content.strip() or any(source.session_id != session_id for source in sources):
        return None
    identities = [source.message_id for source in sources]
    if len(set(identities)) != len(identities) or sources != sorted(
            sources, key=lambda source: (source.created_at, source.message_id)):
        return None
    identity = "summary-" + hashlib.sha256(json.dumps([session_id, identities]).encode()).hexdigest()
    conn = store._conn
    conn.execute("BEGIN TRANSACTION")
    try:
        session = conn.execute("SELECT cwd FROM conversation_sessions WHERE session_id = ?", [session_id]).fetchone()
        if not session or not session[0] or Path(session[0]).resolve() != Path(workspace_root).resolve():
            conn.execute("ROLLBACK")
            return None
        existing = conn.execute("SELECT * FROM conversation_messages WHERE message_id = ? AND session_id = ?",
                                [identity, session_id]).fetchone()
        placeholders = ",".join("?" for _ in identities)
        rows = conn.execute("SELECT * FROM conversation_messages WHERE session_id = ? AND message_id IN ("
                            + placeholders + ")", [session_id, *identities]).fetchall()
        current = {row.message_id: row for row in map(store._row_to_message, rows)}
        if existing is not None:
            result = store._row_to_message(existing)
            valid = result.active and result.metadata.get("source_message_ids") == identities and all(
                (row := current.get(source.message_id)) is not None and not row.active and row.compacted
                and replace(row, active=source.active, compacted=source.compacted) == source
                for source in sources)
            conn.execute("COMMIT")
            return result if valid else None
        if any(current.get(source.message_id) != source or not source.active or source.compacted
               or source.metadata.get("pinned_evidence") or source.metadata.get("_compressed_summary")
               for source in sources):
            conn.execute("ROLLBACK")
            return None
        # Compare the active dialogue interval, not just a caller-supplied subset.
        interval = conn.execute("SELECT message_id FROM conversation_messages WHERE session_id = ? "
            "AND active = TRUE AND (role IN ('user', 'assistant') OR (role = 'tool' AND tool_call_id != '')) "
            "AND (created_at > ? OR (created_at = ? AND message_id >= ?)) "
            "AND (created_at < ? OR (created_at = ? AND message_id <= ?)) ORDER BY created_at, message_id",
            [session_id, sources[0].created_at, sources[0].created_at, identities[0],
             sources[-1].created_at, sources[-1].created_at, identities[-1]]).fetchall()
        if [row[0] for row in interval] != identities:
            conn.execute("ROLLBACK")
            return None
        metadata: dict[str, Any] = {"_compressed_summary": True, "source_message_ids": identities,
                                    "message_kind": "summary"}
        # Place the summary where its original range began; source chronology remains stable.
        created_at = sources[0].created_at
        conn.execute("INSERT INTO conversation_messages (message_id, session_id, role, content, created_at, "
                     "token_count, metadata_json) VALUES (?, ?, 'user', ?, ?, ?, ?)",
                     [identity, session_id, content, created_at, token_count, json.dumps(metadata)])
        conn.execute("UPDATE conversation_messages SET active = FALSE, compacted = TRUE "
                     "WHERE session_id = ? AND message_id IN (" + placeholders + ")", [session_id, *identities])
        conn.execute("UPDATE conversation_sessions SET message_count = message_count + 1, "
                     "total_tokens = total_tokens + ?, updated_at = greatest(updated_at, ?) WHERE session_id = ?",
                     [token_count, sources[-1].created_at, session_id])
        row = conn.execute("SELECT * FROM conversation_messages WHERE message_id = ?", [identity]).fetchone()
        result = store._row_to_message(row)
        conn.execute("COMMIT")
        return result
    except BaseException:
        conn.execute("ROLLBACK")
        raise
