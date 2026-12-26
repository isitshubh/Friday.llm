"""Database + knowledge base tests."""
from __future__ import annotations

import os
import sqlite3

import pytest

from friday.db import Database
from friday.knowledge import (
    KnowledgeBase,
    KnowledgeError,
    KnowledgeExistsError,
    chunk_text,
    slugify,
)
from friday.paths import Paths


@pytest.fixture
def db(paths: Paths):
    database = Database(paths.db_path)
    yield database
    database.close()


# ------------------------------------------------------------------ database
def test_database_schema_has_fts_and_audit(db: Database):
    tables = {
        r["name"]
        for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")
    }
    for expected in (
        "meta", "messages", "memories", "knowledge_files", "knowledge_chunks",
        "knowledge_fts", "audit_log",
    ):
        assert expected in tables
    mode = db.conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"


def test_session_id_is_persistent(db: Database, paths: Paths):
    sid = db.current_session_id()
    assert sid.startswith("ses-")
    assert db.current_session_id() == sid
    db2 = Database(paths.db_path)
    try:
        assert db2.current_session_id() == sid
    finally:
        db2.close()


def test_messages_roundtrip_and_last_assistant(db: Database):
    sid = db.current_session_id()
    assert db.recent_messages(sid) == []
    db.add_message(sid, "user", "hello")
    db.add_message(sid, "assistant", "hi there", provider="mock", model="mock-1", citations=["notes/a.md"])
    db.add_message("other-session", "user", "elsewhere")
    db.add_message(sid, "user", "follow up")
    rows = db.recent_messages(sid, limit=10)
    assert [r["role"] for r in rows] == ["user", "assistant", "user"]
    assert rows[1]["citations"] == '["notes/a.md"]'
    assert db.last_assistant_message(sid)["content"] == "hi there"
    assert db.last_assistant_message("other-session") is None
    assert db.stats() == {"messages": 4, "memories": 0, "audit": 0, "sessions": 2}


def test_recent_messages_limit_keeps_newest_in_order(db: Database):
    sid = db.current_session_id()
    for i in range(10):
        db.add_message(sid, "user" if i % 2 == 0 else "assistant", f"m{i}")
    rows = db.recent_messages(sid, limit=4)
    assert [r["content"] for r in rows] == ["m6", "m7", "m8", "m9"]


def test_memories_filter_kind_and_time(db: Database):
    sid = db.current_session_id()
    db.add_memory("likes tea", "longterm", sid)
    db.add_memory("User: hi | FRIDAY: hello", "episodic", sid)
    db.add_memory("   ", "longterm", sid)  # ignored
    assert len(db.recent_memories(limit=10)) == 2
    only_long = db.recent_memories(limit=10, kinds=("longterm",))
    assert [r["content"] for r in only_long] == ["likes tea"]
    # age one memory artificially and check the hours filter
    db.conn.execute("UPDATE memories SET created_at = '2000-01-01T00:00:00+00:00' WHERE kind = 'episodic'")
    db.conn.commit()
    recent = db.recent_memories(hours=24, limit=10)
    assert [r["content"] for r in recent] == ["likes tea"]


def test_audit_log(db: Database):
    sid = db.current_session_id()
    db.add_audit("RUN_SHELL", "ls", "approved_once", risk="Low", detail="ok", session_id=sid)
    db.add_audit("RUN_SHELL", "rm -rf /", "denied", risk="High", session_id=sid)
    rows = db.recent_audit(10)
    assert [r["decision"] for r in rows] == ["denied", "approved_once"]
    assert rows[1]["risk"] == "Low"


def test_meta_set_overwrites(db: Database):
    db.meta_set("k", "1")
    db.meta_set("k", "2")
    assert db.meta_get("k") == "2"
    assert db.meta_get("missing", "fallback") == "fallback"


# ------------------------------------------------------------------ chunking
def test_chunk_text_keeps_headings_and_splits_tiny_blocks():
    text = "# Title\n\nPara one.\n\n## Section\n\nPara two."
    chunks = chunk_text(text)
    assert chunks
    assert any("Title" in c and "Para one." in c for c in chunks)
    joined = "\n".join(chunks)
    assert "## Section" in joined and "Para two." in joined
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_chunk_text_long_paragraph_respects_max():
    long_para = ". ".join(f"Sentence number {i} about robots" for i in range(300)) + "."
    chunks = chunk_text(long_para, target=200, overlap=30, max_chars=300)
    assert len(chunks) > 3
    assert all(len(c) <= 300 for c in chunks)
    # overlapping windows should share some content rather than losing it
    assert "Sentence number 0" in chunks[0]


def test_slugify():
    assert slugify("Hello, World! 2024") == "hello-world-2024"
    assert slugify("   ") == "note"
    assert len(slugify("x" * 100)) <= 48


# ------------------------------------------------------------------ knowledge
def test_rescan_new_unchanged_modified_deleted(seeded: Paths, db: Database):
    kb = KnowledgeBase(seeded, db)
    r1 = kb.rescan()
    assert r1.new == ["notes/robotics.md"]
    assert r1.chunks > 0
    assert db.knowledge_stats()["docs"] == 1
    assert db.knowledge_stats()["new"] == 1

    r2 = kb.rescan()
    assert r2.new == [] and r2.modified == []
    assert r2.unchanged == 1

    # modify
    p = seeded.data_for_llm / "notes" / "robotics.md"
    p.write_text(p.read_text() + "\nExtra line about gyroscopes.\n", encoding="utf-8")
    r3 = kb.rescan()
    assert r3.modified == ["notes/robotics.md"]
    hits = kb.search("gyroscopes")
    assert hits and hits[0]["path"] == "notes/robotics.md"

    # new file
    (seeded.data_for_llm / "notes" / "cooking.md").write_text("# Cooking\n\nBoil water.\n", encoding="utf-8")
    r4 = kb.rescan()
    assert r4.new == ["notes/cooking.md"]

    # delete on disk
    (seeded.data_for_llm / "notes" / "cooking.md").unlink()
    r5 = kb.rescan()
    assert r5.removed == ["notes/cooking.md"]
    assert db.get_knowledge_file("notes/cooking.md") is None
    assert kb.search("boil") == []


def test_rescan_skips_binary_and_dotfiles_and_large(seeded: Paths, db: Database):
    root = seeded.data_for_llm
    (root / "notes" / "image.bin").write_bytes(b"\x00\x01\x02")
    (root / "notes" / "fake.md").write_bytes(b"hello\x00world")
    (root / ".hidden.md").write_text("secret", encoding="utf-8")
    (root / ".git").mkdir(exist_ok=True)
    (root / ".git" / "x.md").write_text("git file", encoding="utf-8")
    kb = KnowledgeBase(seeded, db)
    result = kb.rescan()
    assert result.new == ["notes/robotics.md"]
    assert result.skipped == ["notes/fake.md"]
    stats = db.knowledge_stats()
    assert stats["docs"] == 1 and stats["new"] == 1 and stats["chunks"] >= 1

    # Turning an indexed file binary removes it from the index
    p = root / "notes" / "robotics.md"
    p.write_bytes(b"\x00" * 10)
    res = kb.rescan()
    assert "notes/robotics.md" in res.removed
    assert db.get_knowledge_file("notes/robotics.md") is None


def test_rescan_picks_up_new_directories(seeded: Paths, db: Database):
    kb = KnowledgeBase(seeded, db)
    kb.rescan()
    new_dir = seeded.data_for_llm / "deep" / "nested"
    new_dir.mkdir(parents=True)
    (new_dir / "note.md").write_text("quantum entanglement notes", encoding="utf-8")
    res = kb.rescan()
    assert "deep/nested/note.md" in res.new
    assert kb.search("entanglement")[0]["path"] == "deep/nested/note.md"


def test_save_creates_generated_and_indexes(seeded: Paths, db: Database):
    kb = KnowledgeBase(seeded, db)
    kb.rescan()
    res = kb.save("generated/robot-checklist.md", "# Robot Checklist\n\n- torque the wheel nuts\n")
    assert "generated/robot-checklist.md" in res.new
    full = seeded.data_for_llm / "generated" / "robot-checklist.md"
    assert full.exists()
    hits = kb.search("torque")
    assert hits and hits[0]["path"] == "generated/robot-checklist.md"
    with pytest.raises(KnowledgeExistsError):
        kb.save("generated/robot-checklist.md", "overwrite without flag")
    assert "torque" in full.read_text()
    res2 = kb.save("generated/robot-checklist.md", "updated: check battery straps", overwrite=True)
    assert "generated/robot-checklist.md" in res2.modified or "generated/robot-checklist.md" in res2.new
    assert kb.search("straps")
    assert full.read_text() == "updated: check battery straps"


def test_save_rejects_traversal_and_absolute(seeded: Paths, db: Database):
    kb = KnowledgeBase(seeded, db)
    for bad in ("../outside.md", "notes/../../escape.md", "/tmp/abs.md", "", "   "):
        with pytest.raises(KnowledgeError):
            kb.save(bad, "x")
    assert not (seeded.root / "outside.md").exists()


def test_delete_knowledge(seeded: Paths, db: Database):
    kb = KnowledgeBase(seeded, db)
    kb.rescan()
    res = kb.delete("notes/robotics.md")
    assert res.removed == ["notes/robotics.md"]
    assert not (seeded.data_for_llm / "notes" / "robotics.md").exists()
    assert db.get_knowledge_file("notes/robotics.md") is None
    with pytest.raises(KnowledgeError):
        kb.delete("notes/robotics.md")


def test_search_and_citations(seeded: Paths, db: Database):
    kb = KnowledgeBase(seeded, db)
    kb.rescan()
    results = kb.search("servo PWM")
    assert results
    top = results[0]
    assert top["path"] == "notes/robotics.md"
    assert "servo" in top["content"].lower()
    formatted = kb.format_results(results)
    assert "[data.for.llm/notes/robotics.md #" in formatted
    assert kb.format_results([]) == "No matching chunks in data.for.llm/."

    ctx, sources = kb.retrieve_for_prompt("encoder ticks IMU odometry", max_chars=1200)
    assert sources == ["notes/robotics.md"]
    assert "[Source: data.for.llm/notes/robotics.md · chunk" in ctx
    assert kb.retrieve_for_prompt("") == ("", [])
    assert kb.retrieve_for_prompt("zzzznotfound") == ("", [])


def test_search_is_resilient_to_punctuation(seeded: Paths, db: Database):
    kb = KnowledgeBase(seeded, db)
    kb.rescan()
    assert kb.search("servo; DROP TABLE knowledge_files;--")  # no SQL injection
    assert kb.search("!!!") == []
    assert kb.search("a") == []
    # FTS operators typed by the user are treated as plain tokens
    assert kb.search('servo AND "PWM" OR (NEAR)') is not None


def test_new_files_flag_and_mark_seen(seeded: Paths, db: Database):
    kb = KnowledgeBase(seeded, db)
    kb.rescan()
    assert [r["path"] for r in db.new_knowledge_files()] == ["notes/robotics.md"]
    db.mark_knowledge_seen()
    assert db.new_knowledge_files() == []
    (seeded.data_for_llm / "notes" / "two.md").write_text("second note about lidar", encoding="utf-8")
    kb.rescan()
    assert [r["path"] for r in db.new_knowledge_files()] == ["notes/two.md"]
