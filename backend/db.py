"""SQLite persistence for LangGraph checkpoints and thread metadata."""

from datetime import datetime, timezone
import sqlite3
import threading
from typing import Optional

from langgraph.checkpoint.sqlite import SqliteSaver

from backend.config import CHATBOT_DB_PATH

_DB_LOCK = threading.RLock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _create_connection() -> sqlite3.Connection:
    CHATBOT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        database=str(CHATBOT_DB_PATH),
        check_same_thread=False,
    )
    connection.execute("PRAGMA journal_mode=WAL;")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS thread_metadata (
            thread_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.commit()
    return connection


conn = _create_connection()
checkpointer = SqliteSaver(conn=conn)


def upsert_thread(thread_id: str, title: Optional[str] = None) -> None:
    """Create or update thread metadata without overwriting an existing custom title."""
    tid = str(thread_id)
    now = _utc_now_iso()
    clean_title = title.strip()[:60] if title and title.strip() else None

    with _DB_LOCK:
        row = conn.execute(
            "SELECT title FROM thread_metadata WHERE thread_id = ?", (tid,)
        ).fetchone()

        if row is None:
            conn.execute(
                """
                INSERT INTO thread_metadata (thread_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (tid, clean_title or "New Chat", now, now),
            )
        else:
            existing_title = row[0]
            new_title = (
                clean_title
                if clean_title and existing_title in ("New Chat", tid)
                else existing_title
            )
            conn.execute(
                """
                UPDATE thread_metadata
                SET title = ?, updated_at = ?
                WHERE thread_id = ?
                """,
                (new_title, now, tid),
            )
        conn.commit()


def list_threads() -> list[dict]:
    """Return all threads ordered most-recently-updated first, including legacy checkpoints."""
    with _DB_LOCK:
        rows = conn.execute(
            """
            SELECT thread_id, title, updated_at
            FROM thread_metadata
            ORDER BY updated_at DESC
            """
        ).fetchall()

        known = {
            row[0]: {"thread_id": row[0], "title": row[1], "updated_at": row[2]}
            for row in rows
        }

        # Include any threads present in LangGraph checkpoints that predate thread_metadata
        try:
            checkpoint_rows = conn.execute(
                "SELECT DISTINCT thread_id FROM checkpoints"
            ).fetchall()
        except sqlite3.OperationalError:
            checkpoint_rows = []

        for (raw_tid,) in checkpoint_rows:
            tid = str(raw_tid)
            if tid not in known:
                known[tid] = {
                    "thread_id": tid,
                    "title": f"Chat {tid[:8]}",
                    "updated_at": "",
                }

    return list(known.values())


def retrieve_all_threads() -> list[str]:
    """Return all known thread IDs."""
    return [item["thread_id"] for item in list_threads()]


def delete_thread(thread_id: str) -> None:
    """Delete a thread's metadata and LangGraph checkpoints from SQLite."""
    tid = str(thread_id)
    with _DB_LOCK:
        conn.execute("DELETE FROM thread_metadata WHERE thread_id = ?", (tid,))
        for table in ("checkpoints", "writes", "checkpoint_blobs"):
            try:
                conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (tid,))
            except sqlite3.OperationalError:
                pass
        conn.commit()
