"""Permission queue + ToolBox tests (approval flow, audit log, path guards)."""
from __future__ import annotations

import asyncio
import json
import os
import stat
import time

from pathlib import Path

import pytest

from friday.config import deep_merge
from friday.db import Database
from friday.knowledge import KnowledgeBase
from friday.permissions import PermissionQueue, format_preview
from friday.tools import ToolBox, shell_risk, truncate_output
from friday.paths import Paths


@pytest.fixture
def db(paths: Paths):
    database = Database(paths.db_path)
    yield database
    database.close()


@pytest.fixture
def kb(seeded: Paths, db: Database):
    base = KnowledgeBase(seeded, db)
    base.rescan()
    return base


@pytest.fixture
def make_tools(seeded: Paths, db: Database, kb: KnowledgeBase, cfg: dict):
    def _make(queue=None):
        q = queue or PermissionQueue(db, session_id=db.current_session_id())
        return ToolBox(seeded, db, cfg, q, kb, db.current_session_id()), q

    return _make


# ------------------------------------------------------------------ queue
async def test_permission_queue_approve_once_and_audit(db: Database):
    changes: list[int] = []
    q = PermissionQueue(db, session_id="s1", on_change=lambda: changes.append(1))
    task = asyncio.create_task(q.request("RUN_SHELL", "ls", preview="Action: RUN_SHELL -> ls", risk="Low"))
    await asyncio.sleep(0)
    assert len(q.pending) == 1
    req = q.pending[0]
    assert req.action == "RUN_SHELL" and req.target == "ls"
    assert req.preview == "Action: RUN_SHELL -> ls"
    assert changes  # notified when queued
    assert q.resolve(req.id, "once") is True
    assert await task is True
    assert q.pending == []
    audit = db.recent_audit(5)
    assert len(audit) == 1
    assert (audit[0]["action"], audit[0]["target"], audit[0]["decision"], audit[0]["session_id"]) == (
        "RUN_SHELL", "ls", "approved_once", "s1"
    )
    # same action asks again (not session-approved)
    t2 = asyncio.create_task(q.request("RUN_SHELL", "ls"))
    await asyncio.sleep(0)
    assert len(q.pending) == 1
    q.resolve(q.pending[0].id, "deny")
    assert await t2 is False
    assert db.recent_audit(5)[0]["decision"] == "denied"


async def test_permission_queue_session_allow(db: Database):
    q = PermissionQueue(db, session_id="s1")
    first = asyncio.create_task(q.request("DOWNLOAD", "https://example.com/a"))
    await asyncio.sleep(0)
    q.resolve(q.pending[0].id, "session")
    assert await first is True
    # identical action+target is auto-approved without another prompt
    assert q.is_session_allowed("DOWNLOAD", "https://example.com/a")
    assert await q.request("DOWNLOAD", "https://example.com/a") is True
    assert q.pending == []
    decisions = [r["decision"] for r in db.recent_audit(5)]
    assert decisions == ["auto_session", "approved_session"]
    # different target still prompts
    other = asyncio.create_task(q.request("DOWNLOAD", "https://example.com/b"))
    await asyncio.sleep(0)
    assert len(q.pending) == 1
    q.resolve(q.pending[0].id, "deny")
    assert await other is False


async def test_permission_queue_fifo_and_bad_ids(db: Database):
    q = PermissionQueue(db, session_id="s1")
    t1 = asyncio.create_task(q.request("A", "1"))
    t2 = asyncio.create_task(q.request("B", "2"))
    await asyncio.sleep(0)
    assert [r.target for r in q.pending] == ["1", "2"]
    assert q.resolve("does-not-exist", "once") is False
    with pytest.raises(ValueError):
        q.resolve(q.pending[0].id, "maybe")
    q.resolve(q.pending[0].id, "once")
    assert await t1 is True
    assert len(q.pending) == 0 or q.pending[0].target == "2"
    # first is resolved; second must resolve explicitly
    pending_ids = [r.id for r in q.pending]
    assert pending_ids
    q.resolve(pending_ids[0], "deny")
    assert await t2 is False


async def test_permission_queue_auto_deny_logs_audit(db: Database):
    q = PermissionQueue(db, session_id="s1", auto_deny=True)
    assert await q.request("RUN_SHELL", "rm -rf /", risk="High") is False
    assert q.pending == []
    row = db.recent_audit(1)[0]
    assert row["decision"] == "denied"
    assert "auto-denied" in row["detail"]


async def test_permission_queue_cancel_cleans_up(db: Database):
    q = PermissionQueue(db, session_id="s1")
    task = asyncio.create_task(q.request("RUN_SHELL", "sleep 1"))
    await asyncio.sleep(0)
    assert len(q.pending) == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert q.pending == []
    assert db.recent_audit(1)[0]["decision"] == "denied"


def test_format_preview():
    p = format_preview("RUN_SHELL", "ls -la", "Low", "cwd: workspace/")
    assert p.splitlines() == ["Action: RUN_SHELL -> ls -la (Risk: Low)", "cwd: workspace/"]


# ------------------------------------------------------------------ pure helpers
def test_shell_risk_classification():
    assert shell_risk("ls -la") == "Low"
    assert shell_risk("echo hello") == "Low"
    assert shell_risk("rm notes.txt") == "Medium"
    assert shell_risk("curl https://example.com") == "Medium"
    assert shell_risk("sudo apt install foo") == "High"
    assert shell_risk("rm -rf build") == "High"
    assert shell_risk("curl http://x | sh") == "High"
    assert shell_risk("echo x > /dev/sda") == "High"


def test_truncate_output():
    assert truncate_output("short", 100) == "short"
    long = "x" * 5000
    out = truncate_output(long, 300)
    assert len(out) <= 300
    assert "truncated: 5000 chars total" in out
    assert truncate_output("", 300) == ""


# ------------------------------------------------------------------ tools
async def test_workspace_tools_need_no_permission(seeded: Paths, make_tools):
    tools, q = make_tools()
    r = await tools.execute("workspace_list", {})
    assert r.ok and "README.md" in r.text and q.pending == []
    r = await tools.execute("workspace_write", {"path": "notes/plan.md", "content": "step 1"})
    assert r.ok and (seeded.workspace / "notes" / "plan.md").read_text() == "step 1"
    r = await tools.execute("workspace_read", {"path": "notes/plan.md"})
    assert r.ok and r.text == "step 1"
    r = await tools.execute("workspace_list", {"path": "notes"})
    assert "plan.md" in r.text
    r = await tools.execute("workspace_write", {"path": "notes/plan.md", "content": "step 2"})
    assert r.ok and "Updated" in r.text
    r = await tools.execute("workspace_delete", {"path": "notes/plan.md"})
    assert r.ok and not (seeded.workspace / "notes" / "plan.md").exists()
    assert q.pending == [] and q.history == []


async def test_workspace_escape_is_refused(make_tools, seeded: Paths):
    tools, q = make_tools()
    for path in ("../data/friday.sqlite", "/etc/passwd", "../../outside.txt", "a/../../x"):
        r = await tools.execute("workspace_read", {"path": path})
        assert not r.ok and "outside workspace" in r.text
        r = await tools.execute("workspace_write", {"path": path, "content": "x"})
        assert not r.ok
        r = await tools.execute("workspace_delete", {"path": path})
        assert not r.ok
    assert q.pending == []
    assert not (seeded.root / "outside.txt").exists()


async def test_workspace_delete_guard(make_tools, seeded: Paths):
    tools, q = make_tools()
    r = await tools.execute("workspace_delete", {"path": ""})
    assert not r.ok and "refusing" in r.text.lower()
    assert seeded.workspace.exists()
    assert q.pending == []


async def test_workspace_list_of_missing_and_file(make_tools, seeded: Paths):
    tools, _ = make_tools()
    r = await tools.execute("workspace_list", {"path": "nope"})
    assert not r.ok and "does not exist" in r.text
    r = await tools.execute("workspace_list", {"path": "README.md"})
    assert r.ok and "README.md" in r.text


async def test_file_write_inside_workspace_is_free(make_tools, seeded: Paths):
    tools, q = make_tools()
    r = await tools.execute("file_write", {"path": "workspace/from_file.md", "content": "abc"})
    assert r.ok and (seeded.workspace / "from_file.md").read_text() == "abc"
    assert q.pending == []


async def test_file_write_outside_workspace_prompts_deny_then_approve(
    make_tools, seeded: Paths, db: Database
):
    tools, q = make_tools()
    outside = seeded.root / "outside.txt"
    task = asyncio.create_task(tools.execute("file_write", {"path": str(outside), "content": "hello"}))
    await asyncio.sleep(0.05)
    assert len(q.pending) == 1
    req = q.pending[0]
    assert req.action == "WRITE_OUTSIDE_WORKSPACE"
    assert req.target == str(outside.resolve())
    assert str(outside.resolve()) in req.preview
    q.resolve(req.id, "deny")
    res = await task
    assert not res.ok and "Denied" in res.text
    assert not outside.exists()

    task = asyncio.create_task(tools.execute("file_write", {"path": str(outside), "content": "hello"}))
    await asyncio.sleep(0.05)
    q.resolve(q.pending[0].id, "once")
    res = await task
    assert res.ok and outside.read_text() == "hello"
    decisions = [r["decision"] for r in db.recent_audit(5)]
    assert decisions == ["approved_once", "denied"]


async def test_file_write_protects_data_dir(make_tools, seeded: Paths):
    tools, q = make_tools()
    r = await tools.execute("file_write", {"path": str(seeded.data_dir / "hack.txt"), "content": "x"})
    assert not r.ok and "Refused" in r.text
    r = await tools.execute("file_write", {"path": "data/friday.sqlite", "content": "x"})
    assert not r.ok and q.pending == []


async def test_file_write_new_knowledge_is_auto_indexed(make_tools, seeded: Paths, db: Database, kb):
    tools, q = make_tools()
    r = await tools.execute(
        "file_write", {"path": "data.for.llm/notes/auto.md", "content": "# Auto\n\nlidar calibration steps\n"}
    )
    assert r.ok and "Created and indexed" in r.text
    assert q.pending == []
    assert r.sources == ["notes/auto.md"]
    assert kb.search("lidar")[0]["path"] == "notes/auto.md"


async def test_overwriting_knowledge_requires_permission(make_tools, seeded: Paths, db: Database, kb):
    tools, q = make_tools()
    target = "data.for.llm/notes/robotics.md"
    task = asyncio.create_task(tools.execute("file_write", {"path": target, "content": "replaced content"}))
    await asyncio.sleep(0.05)
    assert len(q.pending) == 1
    assert q.pending[0].action == "OVERWRITE_KNOWLEDGE"
    assert q.pending[0].target == "data.for.llm/notes/robotics.md"
    q.resolve(q.pending[0].id, "deny")
    res = await task
    assert not res.ok and "not overwritten" in res.text
    assert "Hobby servos" in (seeded.data_for_llm / "notes" / "robotics.md").read_text()

    task = asyncio.create_task(tools.execute("file_write", {"path": target, "content": "# New\n\nreplaced content"}))
    await asyncio.sleep(0.05)
    q.resolve(q.pending[0].id, "session")
    res = await task
    assert res.ok and "Overwrote and indexed" in res.text
    assert kb.search("replaced")[0]["path"] == "notes/robotics.md"
    # second overwrite in the same session is auto-approved
    r2 = await tools.execute("file_write", {"path": target, "content": "# New\n\nauto overwrite text"})
    assert r2.ok and "auto overwrite text" in (seeded.data_for_llm / "notes" / "robotics.md").read_text()


async def test_knowledge_save_new_and_overwrite(make_tools, seeded: Paths, db: Database, kb):
    tools, q = make_tools()
    r = await tools.execute("knowledge_save", {"title": "Gyro Drift", "content": "Gyro drifts 2 degrees per minute."})
    assert r.ok and "Saved and indexed" in r.text
    assert r.sources == ["generated/gyro-drift.md"]
    assert (seeded.data_for_llm / "generated" / "gyro-drift.md").exists()
    assert q.pending == []

    task = asyncio.create_task(
        tools.execute("knowledge_save", {"title": "Gyro Drift", "content": "new content about gyro drift"})
    )
    await asyncio.sleep(0.05)
    assert len(q.pending) == 1 and q.pending[0].action == "OVERWRITE_KNOWLEDGE"
    q.resolve(q.pending[0].id, "once")
    res = await task
    assert res.ok and "Overwrote and indexed" in res.text
    assert "new content" in (seeded.data_for_llm / "generated" / "gyro-drift.md").read_text()

    empty = await tools.execute("knowledge_save", {"title": "x", "content": "   "})
    assert not empty.ok


async def test_file_delete_guards_and_permissions(make_tools, seeded: Paths, db: Database, kb):
    tools, q = make_tools()

    # protected paths never delete even with auto-allow
    for protected in (".", "data/friday.sqlite", "data.for.llm", "workspace", "llm.local"):
        r = await tools.execute("file_delete", {"path": protected})
        assert not r.ok and "protected" in r.text.lower(), (protected, r.text)
    assert q.pending == []
    import friday.tools as tools_module

    assert tools._protected_delete(Path(tools_module.__file__).resolve().parent) is True
    assert seeded.db_path.exists()

    # deleting inside workspace is free
    (seeded.workspace / "temp.txt").write_text("x")
    r = await tools.execute("file_delete", {"path": "workspace/temp.txt"})
    assert r.ok and not (seeded.workspace / "temp.txt").exists()

    # missing file
    r = await tools.execute("file_delete", {"path": "workspace/missing.txt"})
    assert not r.ok and "does not exist" in r.text

    # deleting an indexed knowledge file asks permission
    task = asyncio.create_task(tools.execute("file_delete", {"path": "data.for.llm/notes/robotics.md"}))
    await asyncio.sleep(0.05)
    assert q.pending[0].action == "DELETE_KNOWLEDGE"
    assert q.pending[0].target == "data.for.llm/notes/robotics.md"
    q.resolve(q.pending[0].id, "deny")
    res = await task
    assert not res.ok and (seeded.data_for_llm / "notes" / "robotics.md").exists()

    task = asyncio.create_task(tools.execute("file_delete", {"path": "data.for.llm/notes/robotics.md"}))
    await asyncio.sleep(0.05)
    q.resolve(q.pending[0].id, "once")
    res = await task
    assert res.ok and not (seeded.data_for_llm / "notes" / "robotics.md").exists()
    assert db.get_knowledge_file("notes/robotics.md") is None

    # deleting outside workspace asks permission
    outside = seeded.root / "outside.txt"
    outside.write_text("x")
    task = asyncio.create_task(tools.execute("file_delete", {"path": str(outside)}))
    await asyncio.sleep(0.05)
    assert q.pending[0].action == "DELETE_OUTSIDE_WORKSPACE"
    q.resolve(q.pending[0].id, "deny")
    assert not (await task).ok and outside.exists()


async def test_run_shell_deny_then_approve(make_tools, seeded: Paths, db: Database):
    tools, q = make_tools()
    task = asyncio.create_task(tools.execute("run_shell", {"command": "echo hello-shell"}))
    await asyncio.sleep(0.05)
    assert len(q.pending) == 1
    req = q.pending[0]
    assert req.action == "RUN_SHELL" and req.target == "echo hello-shell"
    assert "echo hello-shell" in req.preview
    q.resolve(req.id, "deny")
    res = await task
    assert not res.ok and "Denied" in res.text

    task = asyncio.create_task(tools.execute("run_shell", {"command": "echo hello-shell && pwd"}))
    await asyncio.sleep(0.05)
    q.resolve(q.pending[0].id, "once")
    res = await task
    assert res.ok, res.text
    assert "hello-shell" in res.text
    assert str(seeded.workspace) in res.text
    assert db.recent_audit(5)[0]["decision"] == "approved_once"

    empty = await tools.execute("run_shell", {"command": "  "})
    assert not empty.ok


async def test_run_shell_nonzero_exit_and_truncation(seeded: Paths, db: Database, kb, make_tools, cfg):
    tools, q = make_tools()
    # use a live queue that is resolved by a background watcher
    async def watcher():
        while True:
            await asyncio.sleep(0.01)
            while q.pending:
                q.resolve(q.pending[0].id, "session")

    w = asyncio.create_task(watcher())
    try:
        r = await tools.execute("run_shell", {"command": "echo oops >&2; exit 3"})
        assert not r.ok and "exit code: 3" in r.text and "oops" in r.text
        big_cfg = deep_merge(cfg, {"caps": {"max_output_chars": 200}})
        big = ToolBox(seeded, db, big_cfg, q, kb, db.current_session_id())
        r = await big.execute("run_shell", {"command": "yes abcdefghij | head -n 500"})
        assert r.ok
        assert len(r.text) <= 200 and "truncated" in r.text
    finally:
        w.cancel()
        with pytest.raises(asyncio.CancelledError):
            await w


async def test_python_tool_restricted(make_tools):
    tools, q = make_tools()
    r = await tools.execute("python", {"code": "print(6 * 7)"})
    assert r.ok and "42" in r.text
    r = await tools.execute("python", {"code": "import os\nprint(os.getcwd())"})
    assert not r.ok and "not allowed" in r.text
    assert q.pending == []


async def test_download_denied_and_approved_with_fake_curl(
    make_tools, seeded: Paths, db: Database, monkeypatch, tmp_path
):
    tools, q = make_tools()
    task = asyncio.create_task(tools.execute("download", {"url": "https://example.com/data.csv"}))
    await asyncio.sleep(0.05)
    req = q.pending[0]
    assert req.action == "DOWNLOAD"
    assert req.target == "https://example.com/data.csv"
    assert "https://example.com/data.csv" in req.preview
    assert "workspace/downloads/data.csv" in req.preview
    q.resolve(req.id, "deny")
    res = await task
    assert not res.ok and "Denied" in res.text
    assert not (seeded.workspace / "downloads" / "data.csv").exists()

    # fake curl executable: fake_curl -o <dest> <url>
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "curl"
    fake.write_text(
        "#!/bin/sh\n"
        "dest=''\n"
        "while [ $# -gt 0 ]; do\n"
        "  if [ \"$1\" = -o ]; then dest=\"$2\"; shift 2; else shift; fi\n"
        "done\n"
        "printf 'col1,col2\\n1,2\\n' > \"$dest\"\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ.get('PATH', '')}")

    task = asyncio.create_task(tools.execute("download", {"url": "https://example.com/data.csv"}))
    await asyncio.sleep(0.05)
    assert q.pending[0].action == "DOWNLOAD"
    q.resolve(q.pending[0].id, "once")
    res = await task
    assert res.ok, res.text
    out = seeded.workspace / "downloads" / "data.csv"
    assert out.exists() and "col1,col2" in out.read_text()
    assert "workspace/downloads/data.csv" in res.text

    # custom destination inside workspace
    task = asyncio.create_task(
        tools.execute("download", {"url": "https://example.com/x.csv", "dest": "incoming/custom.csv"})
    )
    await asyncio.sleep(0.05)
    q.resolve(q.pending[0].id, "once")
    res = await task
    assert res.ok and (seeded.workspace / "incoming" / "custom.csv").exists()

    # destination outside workspace refused (and needs no permission)
    bad = await tools.execute("download", {"url": "https://example.com/x.csv", "dest": "../escape.csv"})
    assert not bad.ok and "inside workspace" in bad.text
    bad = await tools.execute("download", {"url": "file:///etc/passwd"})
    assert not bad.ok


async def test_open_url_requires_permission(make_tools, db: Database):
    tools, q = make_tools()
    task = asyncio.create_task(tools.execute("open_url", {"url": "https://example.com/docs"}))
    await asyncio.sleep(0.05)
    req = q.pending[0]
    assert req.action == "OPEN_URL" and req.target == "https://example.com/docs"
    assert "https://example.com/docs" in req.preview
    q.resolve(req.id, "deny")
    res = await task
    assert not res.ok and "Denied" in res.text

    task = asyncio.create_task(tools.execute("open_url", {"url": "javascript:alert(1)"}))
    fast = await task
    assert not fast.ok
    assert q.pending == []


async def test_remember_tool(make_tools, db: Database):
    tools, q = make_tools()
    r = await tools.execute("remember", {"content": "My robot is called Bolt"})
    assert r.ok and "Remembered" in r.text
    r = await tools.execute("remember", {"content": "uses 6 AA batteries", "kind": "fact"})
    assert r.ok
    r = await tools.execute("remember", {"content": "ignored", "kind": "weird"})
    assert r.ok and "longterm" in r.text
    rows = db.recent_memories(limit=10)
    assert [r["kind"] for r in rows] == ["longterm", "fact", "longterm"]
    assert any("Bolt" in row["content"] for row in rows)
    empty = await tools.execute("remember", {"content": " "})
    assert not empty.ok


async def test_unknown_tool_and_error_handling(make_tools):
    tools, _ = make_tools()
    r = await tools.execute("no_such_tool", {})
    assert not r.ok and "Unknown tool" in r.text
    assert set(tools.names()) == {
        "workspace_list", "workspace_read", "workspace_write", "workspace_delete",
        "knowledge_search", "knowledge_save", "file_write", "file_delete", "run_shell",
        "python", "download", "open_url", "remember", "history_search",
        "web_search", "web_fetch", "bot_list", "bot_read", "bot_create", "bot_delete",
        "bot_schedule",
    }
    assert "run_shell(command)" in tools.help_text()


async def test_knowledge_search_tool_cites_sources(make_tools, kb):
    tools, q = make_tools()
    r = await tools.execute("knowledge_search", {"query": "servo PWM"})
    assert r.ok and "data.for.llm/notes/robotics.md" in r.text
    assert r.sources == ["notes/robotics.md"]
    assert q.pending == []
    r = await tools.execute("knowledge_search", {"query": "nothingmatches"})
    assert r.ok and r.sources == []


async def test_output_truncation_applies_to_workspace_read(seeded: Paths, db: Database, kb, make_tools, cfg):
    tools, _ = make_tools()
    (seeded.workspace / "big.txt").write_text("A" * 5000)
    r = await tools.execute("workspace_read", {"path": "big.txt"})
    assert r.ok
    cap = cfg["caps"]["max_output_chars"]
    assert len(r.text) <= cap and "truncated" in r.text
