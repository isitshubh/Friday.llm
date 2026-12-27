"""SQLite storage for FRIDAY: messages, memories, knowledge index, audit log."""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _strip_fts(text: str) -> str:
    return re.sub(r"[^\w\s]", " ", text)


HISTORY_STOPWORDS = frozenset(
    """a an the and or but if then so of in on at to for from by with about as
    is are was were be been being am do does did doing have has had having
    i me my we our you your he she it its they them this that these those
    what which who whom when where why how hi hello hey ok okay yes no not
    please tell say just can could should would will shall may might must""".split()
)


def _search_tokens(query: str, limit: int = 8, min_len: int = 3) -> list[str]:
    """Meaningful lowercase keywords for history recall (skips greetings/stopwords)."""
    out: list[str] = []
    for raw in re.findall(r"[a-zA-Z0-9_]{2,}", query or ""):
        low = raw.lower()
        if len(low) < min_len or low in HISTORY_STOPWORDS:
            continue
        if low not in out:
            out.append(low)
        if len(out) >= limit:
            break
    return out


def _fts_query(query: str, limit_tokens: int = 12) -> str:
    tokens = [t for t in re.findall(r"[a-z0-9_]+", query.lower()) if len(t) >= 2]
    seen: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.append(tok)
        if len(seen) >= limit_tokens:
            break
    return " OR ".join(f"{t}*" for t in seen)


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    provider TEXT,
    model TEXT,
    persona TEXT,
    citations TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    kind TEXT NOT NULL DEFAULT 'episodic',
    content TEXT NOT NULL,
    importance INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);
CREATE TABLE IF NOT EXISTS knowledge_files (
    path TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL,
    size INTEGER NOT NULL DEFAULT 0,
    mtime REAL,
    chunks INTEGER NOT NULL DEFAULT 0,
    indexed_at TEXT NOT NULL,
    is_new INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS knowledge_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL REFERENCES knowledge_files(path) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_path ON knowledge_chunks(path);
CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
    content,
    path UNINDEXED,
    chunk_index UNINDEXED,
    tokenize='unicode61'
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    decision TEXT NOT NULL,
    risk TEXT,
    detail TEXT,
    session_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts);
"""


class Database:
    """Thin, thread-safe wrapper around the local FRIDAY SQLite file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._configure()
        self.init_schema()

    def _configure(self) -> None:
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.execute("PRAGMA busy_timeout=3000")

    def init_schema(self) -> None:
        with self._lock:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self.conn.close()
            except sqlite3.Error:
                pass

    # ------------------------------------------------------------------ meta
    def meta_get(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def meta_set(self, key: str, value: str) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )

    def current_session_id(self) -> str:
        sid = self.meta_get("current_session_id")
        if not sid:
            sid = "ses-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            self.meta_set("current_session_id", sid)
        return sid

    # -------------------------------------------------------------- messages
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        provider: str | None = None,
        model: str | None = None,
        persona: str | None = None,
        citations: Iterable[str] | None = None,
    ) -> int:
        created = utc_now()
        cites = json.dumps(list(citations), ensure_ascii=False) if citations else None
        with self._lock, self.conn:
            cur = self.conn.execute(
                "INSERT INTO messages(session_id, role, content, provider, model, persona, citations, created_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                (session_id, role, content, provider, model, persona, cites, created),
            )
            return int(cur.lastrowid)

    def recent_messages(
        self, session_id: str, limit: int = 12, roles: tuple[str, ...] = ("user", "assistant")
    ) -> list[sqlite3.Row]:
        placeholders = ",".join("?" for _ in roles)
        with self._lock:
            rows = self.conn.execute(
                f"SELECT * FROM (SELECT * FROM messages WHERE session_id = ? AND role IN ({placeholders}) "
                "ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
                (session_id, *roles, limit),
            ).fetchall()
        return list(rows)

    def new_session(self) -> str:
        """Create and activate a fresh chat session (old history stays in SQLite)."""
        import secrets

        sid = "ses-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
        self.meta_set("current_session_id", sid)
        return sid

    def search_messages(
        self,
        query: str,
        limit: int = 10,
        exclude_session: str | None = None,
        session_id: str | None = None,
    ) -> list[sqlite3.Row]:
        """Search conversation history across sessions (meaningful keywords, best matches first)."""
        tokens = _search_tokens(query, limit=8)
        if not tokens:
            return []
        score_parts: list[str] = []
        like_params: list[Any] = []
        for tok in tokens:
            escaped = tok.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            score_parts.append("(CASE WHEN content LIKE ? ESCAPE '\\' THEN 1 ELSE 0 END)")
            like_params.append(f"%{escaped}%")
        clauses = ["role IN ('user', 'assistant')"]
        where_params: list[Any] = []
        if exclude_session:
            clauses.append("session_id != ?")
            where_params.append(exclude_session)
        if session_id:
            clauses.append("session_id = ?")
            where_params.append(session_id)
        score_sql = " + ".join(score_parts)
        sql = (
            f"SELECT * FROM (SELECT *, ({score_sql}) AS _score FROM messages "
            f"WHERE {' AND '.join(clauses)}) "
            "WHERE _score > 0 ORDER BY _score DESC, id DESC LIMIT ?"
        )
        with self._lock:
            return list(self.conn.execute(sql, like_params + where_params + [max(1, int(limit))]).fetchall())

    def search_memories(
        self,
        query: str,
        limit: int = 5,
        kinds: tuple[str, ...] = ("episodic", "longterm", "fact"),
        exclude_session: str | None = None,
    ) -> list[sqlite3.Row]:
        """Find memories containing meaningful query keywords (optionally exclude a session)."""
        tokens = _search_tokens(query, limit=6)
        if not tokens:
            return []
        placeholders = ",".join("?" for _ in kinds)
        clauses = [f"kind IN ({placeholders})"]
        query_params: list[Any] = list(kinds)
        if exclude_session:
            clauses.append("COALESCE(session_id, '') != ?")
            query_params.append(exclude_session)
        score_parts: list[str] = []
        like_params: list[Any] = []
        for tok in tokens:
            escaped = tok.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            score_parts.append("(CASE WHEN content LIKE ? ESCAPE '\\' THEN 1 ELSE 0 END)")
            like_params.append(f"%{escaped}%")
        score_sql = " + ".join(score_parts)
        sql = (
            f"SELECT * FROM (SELECT *, ({score_sql}) AS _score FROM memories "
            f"WHERE {' AND '.join(clauses)}) "
            "WHERE _score > 0 ORDER BY _score DESC, id DESC LIMIT ?"
        )
        with self._lock:
            return list(
                self.conn.execute(sql, like_params + query_params + [max(1, int(limit))]).fetchall()
            )

    def list_sessions(self, limit: int = 40) -> list[dict[str, Any]]:
        """Summarize saved chat sessions, newest first, for the History menu."""
        with self._lock:
            rows = list(
                self.conn.execute(
                    "SELECT session_id, COUNT(*) AS messages, MAX(created_at) AS last_at, MAX(id) AS last_id "
                    "FROM messages WHERE role IN ('user', 'assistant') "
                    "GROUP BY session_id ORDER BY last_id DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
            )
            out: list[dict[str, Any]] = []
            for row in rows:
                sid = row["session_id"]
                first = self.conn.execute(
                    "SELECT content FROM messages WHERE session_id = ? AND role = 'user' ORDER BY id ASC LIMIT 1",
                    (sid,),
                ).fetchone()
                title = re.sub(r"\s+", " ", first["content"]).strip()[:80] if first else "(no messages)"
                out.append(
                    {
                        "session_id": sid,
                        "messages": row["messages"],
                        "last_at": row["last_at"],
                        "title": title,
                    }
                )
            return out

    def last_assistant_message(self, session_id: str | None = None) -> sqlite3.Row | None:
        with self._lock:
            if session_id:
                row = self.conn.execute(
                    "SELECT * FROM messages WHERE role = 'assistant' AND session_id = ? ORDER BY id DESC LIMIT 1",
                    (session_id,),
                ).fetchone()
            else:
                row = self.conn.execute(
                    "SELECT * FROM messages WHERE role = 'assistant' ORDER BY id DESC LIMIT 1"
                ).fetchone()
        return row

    # -------------------------------------------------------------- memories
    def add_memory(
        self,
        content: str,
        kind: str = "episodic",
        session_id: str | None = None,
        importance: int = 1,
    ) -> int:
        content = content.strip()
        if not content:
            return 0
        with self._lock, self.conn:
            cur = self.conn.execute(
                "INSERT INTO memories(session_id, kind, content, importance, created_at) VALUES(?, ?, ?, ?, ?)",
                (session_id, kind, content, importance, utc_now()),
            )
            return int(cur.lastrowid)

    def recent_memories(
        self,
        hours: float | None = None,
        limit: int = 5,
        kinds: Iterable[str] | None = None,
    ) -> list[sqlite3.Row]:
        clauses: list[str] = []
        params: list[Any] = []
        if hours is not None:
            cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="seconds")
            clauses.append("created_at >= ?")
            params.append(cutoff)
        if kinds:
            kinds = list(kinds)
            clauses.append("kind IN (" + ",".join("?" for _ in kinds) + ")")
            params.extend(kinds)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)
        with self._lock:
            rows = self.conn.execute(
                f"SELECT * FROM memories{where} ORDER BY id DESC LIMIT ?", params
            ).fetchall()
        return list(rows)

    # -------------------------------------------------------------- knowledge
    def get_knowledge_file(self, rel_path: str) -> sqlite3.Row | None:
        with self._lock:
            return self.conn.execute(
                "SELECT * FROM knowledge_files WHERE path = ?", (rel_path,)
            ).fetchone()

    def list_knowledge_files(self) -> list[sqlite3.Row]:
        with self._lock:
            return list(
                self.conn.execute("SELECT * FROM knowledge_files ORDER BY path ASC").fetchall()
            )

    def new_knowledge_files(self) -> list[sqlite3.Row]:
        with self._lock:
            return list(
                self.conn.execute(
                    "SELECT * FROM knowledge_files WHERE is_new = 1 ORDER BY indexed_at DESC, path ASC"
                ).fetchall()
            )

    def mark_knowledge_seen(self) -> None:
        with self._lock, self.conn:
            self.conn.execute("UPDATE knowledge_files SET is_new = 0 WHERE is_new = 1")

    def replace_knowledge(
        self,
        rel_path: str,
        sha256: str,
        size: int,
        mtime: float | None,
        chunks: list[str],
        is_new: bool = True,
    ) -> None:
        now = utc_now()
        with self._lock, self.conn:
            self.conn.execute(
                "DELETE FROM knowledge_fts WHERE rowid IN "
                "(SELECT id FROM knowledge_chunks WHERE path = ?)",
                (rel_path,),
            )
            self.conn.execute("DELETE FROM knowledge_chunks WHERE path = ?", (rel_path,))
            self.conn.execute(
                "INSERT INTO knowledge_files(path, sha256, size, mtime, chunks, indexed_at, is_new) "
                "VALUES(?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(path) DO UPDATE SET sha256 = excluded.sha256, size = excluded.size, "
                "mtime = excluded.mtime, chunks = excluded.chunks, indexed_at = excluded.indexed_at, "
                "is_new = excluded.is_new",
                (rel_path, sha256, size, mtime, len(chunks), now, 1 if is_new else 0),
            )
            for idx, chunk in enumerate(chunks):
                cur = self.conn.execute(
                    "INSERT INTO knowledge_chunks(path, chunk_index, content, sha256) VALUES(?, ?, ?, ?)",
                    (rel_path, idx, chunk, sha256),
                )
                self.conn.execute(
                    "INSERT INTO knowledge_fts(rowid, content, path, chunk_index) VALUES(?, ?, ?, ?)",
                    (int(cur.lastrowid), chunk, rel_path, idx),
                )

    def remove_knowledge(self, rel_path: str) -> bool:
        with self._lock, self.conn:
            cur = self.conn.execute("SELECT id FROM knowledge_chunks WHERE path = ?", (rel_path,))
            ids = [int(r["id"]) for r in cur.fetchall()]
            for chunk_id in ids:
                self.conn.execute("DELETE FROM knowledge_fts WHERE rowid = ?", (chunk_id,))
            self.conn.execute("DELETE FROM knowledge_chunks WHERE path = ?", (rel_path,))
            deleted = self.conn.execute("DELETE FROM knowledge_files WHERE path = ?", (rel_path,))
            return deleted.rowcount > 0

    def search_knowledge(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        match = _fts_query(query)
        if not match:
            return []
        try:
            with self._lock:
                rows = self.conn.execute(
                    "SELECT f.rowid AS id, f.path AS path, f.chunk_index AS chunk_index, "
                    "f.content AS content, snippet(knowledge_fts, 0, '»', '«', ' … ', 14) AS snippet, "
                    "bm25(knowledge_fts) AS score "
                    "FROM knowledge_fts f WHERE knowledge_fts MATCH ? ORDER BY score LIMIT ?",
                    (match, limit),
                ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [dict(r) for r in rows]

    def knowledge_stats(self) -> dict[str, int]:
        with self._lock:
            docs = self.conn.execute("SELECT COUNT(*) AS c FROM knowledge_files").fetchone()["c"]
            new = self.conn.execute(
                "SELECT COUNT(*) AS c FROM knowledge_files WHERE is_new = 1"
            ).fetchone()["c"]
            chunks = self.conn.execute("SELECT COUNT(*) AS c FROM knowledge_chunks").fetchone()["c"]
        return {"docs": int(docs), "new": int(new), "chunks": int(chunks)}

    # ------------------------------------------------------------------ audit
    def add_audit(
        self,
        action: str,
        target: str,
        decision: str,
        risk: str = "",
        detail: str = "",
        session_id: str | None = None,
    ) -> int:
        with self._lock, self.conn:
            cur = self.conn.execute(
                "INSERT INTO audit_log(ts, action, target, decision, risk, detail, session_id) "
                "VALUES(?, ?, ?, ?, ?, ?, ?)",
                (utc_now(), action, target, decision, risk, detail, session_id),
            )
            return int(cur.lastrowid)

    def recent_audit(self, limit: int = 20) -> list[sqlite3.Row]:
        with self._lock:
            return list(
                self.conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            )

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict[str, int]:
        with self._lock:
            messages = self.conn.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"]
            memories = self.conn.execute("SELECT COUNT(*) AS c FROM memories").fetchone()["c"]
            audit = self.conn.execute("SELECT COUNT(*) AS c FROM audit_log").fetchone()["c"]
            sessions = self.conn.execute(
                "SELECT COUNT(DISTINCT session_id) AS c FROM messages"
            ).fetchone()["c"]
        return {
            "messages": int(messages),
            "memories": int(memories),
            "audit": int(audit),
            "sessions": int(sessions),
        }
