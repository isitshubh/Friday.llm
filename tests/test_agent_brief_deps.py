"""Agent loop, Daily Brief, telemetry, dependency checks and capability detection."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import stat
import sys
import time
from pathlib import Path

import httpx
import pytest

import friday.deps as deps_module
import friday.vision as vision_module
from friday.agent import (
    FridayAgent,
    fit_messages,
    message_chars,
    parse_tool_call,
    strip_tool_blocks,
    truncate_message,
)
from friday.brief import (
    build_daily_brief,
    count_workspace_files,
    format_brief_text,
    scan_workspace_pending,
)
from friday.config import DEFAULT_CONFIG, apply_low_ram, deep_merge
from friday.db import Database
from friday.deps import DepItem, DepReport, check_dependencies, format_report_text
from friday.knowledge import KnowledgeBase
from friday.paths import Paths
from friday.permissions import PermissionQueue
from friday.personas import PERSONAS, get_persona, match_persona
from friday.llm import ProviderError
from friday.runtime import Runtime
from friday.telemetry import (
    DeviceInfo,
    Telemetry,
    is_local_storage,
    is_termux,
    read_device_info,
    read_meminfo_mb,
)
from friday.types import ImagePart
from friday.vision import capture_frame, detect_camera, prepare_image
from friday.voice import VoiceManager, clean_for_speech, detect_voice


# ------------------------------------------------------------------ helpers
async def wait_until(predicate, timeout: float = 3.0, interval: float = 0.01):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met before timeout")
        await asyncio.sleep(interval)


def mock_runtime(paths: Paths, extra: dict | None = None) -> Runtime:
    overrides = {
        "active": {"provider": "mock", "persona": "friday"},
        "_mock_delay": 0.0,
        "low_ram": {"enabled": False},
        "deps": {"endpoint_timeout": 0.05},
        "llm": {"connect_timeout": 0.05, "read_timeout": 0.5, "local_read_timeout": 0.5},
        "shell": {"timeout": 5, "download_timeout": 5},
    }
    if extra:
        overrides = deep_merge(overrides, extra)
    return Runtime(root=paths.root, config_overrides=overrides)


def write_script(bindir: Path, name: str, body: str) -> Path:
    bindir.mkdir(parents=True, exist_ok=True)
    script = bindir / name
    script.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


# ------------------------------------------------------------------ parsing
def test_parse_tool_call_variants():
    text = 'Sure.\n```tool\n{"name": "run_shell", "arguments": {"command": "ls"}}\n```\nDone later.'
    call = parse_tool_call(text)
    assert call is not None
    assert call.name == "run_shell" and call.arguments == {"command": "ls"}
    assert text[call.start : call.end].startswith("```tool")

    # alternate fence label and arg aliases
    call = parse_tool_call('```friday-tool\n{"tool": "workspace_list", "args": {"path": "notes"}}\n```')
    assert call is not None and call.name == "workspace_list" and call.arguments == {"path": "notes"}

    # arguments as a JSON string
    call = parse_tool_call('```tool\n{"name": "remember", "arguments": "{\\"content\\": \\"tea\\"}"}\n```')
    assert call is not None and call.arguments == {"content": "tea"}

    # non-dict args and bad JSON are tolerated
    call = parse_tool_call('```tool\n{"name": "remember", "arguments": "not-json"}\n```')
    assert call is not None and call.arguments == {"input": "not-json"}
    call = parse_tool_call('```tool\n{"name": "remember", "arguments": [1, 2]}\n```')
    assert call is not None and call.arguments == {}

    # invalid or unknown blocks are skipped; a later valid one wins
    text = '```tool\nnot json\n```\n```tool\n{"name": "unknown"}\n```\n```tool\n{"name": "remember", "arguments": {"content": "x"}}\n```'
    call = parse_tool_call(text, valid_names={"remember"})
    assert call is not None and call.name == "remember"
    assert parse_tool_call(text, valid_names={"workspace_list"}) is None
    assert parse_tool_call("plain answer") is None
    assert parse_tool_call("") is None
    assert strip_tool_blocks("hi\n```tool\n{}\n```\nbye") == "hi\n\nbye"


def test_message_chars_and_truncate():
    assert message_chars({"content": "abc"}) == 3
    assert message_chars({"content": [{"type": "text", "text": "abc"}, {"type": "image", "data": "x" * 10000}]}) == 483
    assert message_chars({"content": None}) == 0

    same = {"role": "user", "content": "short"}
    assert truncate_message(same, 100) is same
    cut = truncate_message({"role": "user", "content": "x" * 500}, 100)
    assert len(cut["content"]) <= 100 and "[truncated]" in cut["content"]

    with_image = {
        "role": "user",
        "content": [
            {"type": "image", "data": "abc"},
            {"type": "text", "text": "y" * 400},
        ],
    }
    trimmed = truncate_message(with_image, 600)
    kinds = [p["type"] for p in trimmed["content"]]
    assert kinds == ["image", "text"]
    assert len(trimmed["content"][1]["text"]) <= 120  # remaining budget after image cost
    assert "[truncated]" in trimmed["content"][1]["text"]


def test_fit_messages_trims_oldest_and_respects_budget():
    messages = [{"role": "system", "content": "S" * 200}]
    for i in range(20):
        messages.append({"role": "user" if i % 2 == 0 else "assistant", "content": f"message-{i} " + "x" * 100})
    fitted = fit_messages(messages, budget_chars=1000)
    assert fitted[0]["role"] == "system"
    assert len(fitted) < len(messages)
    assert fitted[1]["role"] == "user"
    assert "message-19" in fitted[-1]["content"] or "message-18" in fitted[-1]["content"] or "message-19" in " ".join(str(m["content"]) for m in fitted[-2:])

    # system prompt is capped at its share
    small = fit_messages([{"role": "system", "content": "S" * 5000}, {"role": "user", "content": "hi"}], 1000)
    assert len(small[0]["content"]) <= 600
    assert small[1]["content"] == "hi"

    # leading assistant messages are dropped so the history starts with the user
    only_assistant = fit_messages(
        [{"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "u"}],
        10000,
    )
    assert [m["role"] for m in only_assistant] == ["system", "user"]

    huge = fit_messages([{"role": "system", "content": "s"}, {"role": "user", "content": "z" * 50000}], 1000)
    assert huge[-1]["role"] == "user" and len(huge[-1]["content"]) < 2000
    assert fit_messages([], 1000) == []
    fallback = fit_messages([{"role": "system", "content": "s"}], 1000)
    assert fallback[-1]["role"] == "user"


# ------------------------------------------------------------------ agent
async def test_agent_plain_chat_persists_and_streams(seeded: Paths):
    rt = mock_runtime(seeded)
    try:
        rt.rescan()
        tokens: list[str] = []
        steps: list[int] = []
        tool_calls: list[tuple[str, dict]] = []

        def on_token(delta: str, full: str) -> None:
            tokens.append(delta)
            assert full.endswith(delta)

        res = await rt.agent.respond(
            "hello friday, tell me something",
            on_token=on_token,
            on_step=lambda: steps.append(1),
            on_tool=lambda name, args: tool_calls.append((name, args)),
        )
        assert "FRIDAY Standard" in res.text and "hello friday" in res.text
        assert res.provider == "mock" and res.model == "mock-1" and res.persona == "friday"
        assert len(tokens) > 1 and "".join(tokens) == res.text
        assert steps == [] and tool_calls == []
        sid = rt.db.current_session_id()
        rows = rt.db.recent_messages(sid, limit=10)
        assert [r["role"] for r in rows] == ["user", "assistant"]
        assert rows[0]["content"] == "hello friday, tell me something"
        assert rows[1]["content"] == res.text
        assert rows[1]["provider"] == "mock" and rows[1]["model"] == "mock-1" and rows[1]["persona"] == "friday"
        mems = rt.db.recent_memories(limit=5, kinds=("episodic",))
        assert any("hello friday" in m["content"] and res.text[:20] in m["content"] for m in mems)
    finally:
        await rt.aclose()


async def test_runtime_first_launch_creates_default_config(paths: Paths):
    assert not paths.config_path.exists()
    rt = mock_runtime(paths, {"active": {"provider": "mock"}, "_mock_delay": 0.0})
    try:
        assert paths.config_path.exists()
        saved = json.loads(paths.config_path.read_text(encoding="utf-8"))
        # pristine defaults are persisted, not test overrides or runtime keys
        assert saved["active"]["provider"] == "gguf"
        assert saved["active"]["persona"] == "friday"
        assert not any(key.startswith("_") for key in saved)
        assert rt.cfg["active"]["provider"] == "mock"
    finally:
        await rt.aclose()


async def test_agent_persona_hot_swap_changes_system_prompt(seeded: Paths):
    rt = mock_runtime(seeded)
    try:
        res = await rt.agent.respond("hello")
        assert "FRIDAY Standard" in res.text
        rt.cfg["active"]["persona"] = "coder"
        res2 = await rt.agent.respond("hello again")
        assert res2.persona == "coder"
        assert "Coder" in res2.text
        rt.cfg["active"]["persona"] = "vision"
        res3 = await rt.agent.respond("last one")
        assert res3.persona == "vision" and "Vision Watcher" in res3.text
    finally:
        await rt.aclose()


async def test_agent_list_workspace_tool_flow(seeded: Paths):
    rt = mock_runtime(seeded)
    try:
        steps, tools_seen = [], []
        res = await rt.agent.respond(
            "list workspace", on_step=lambda: steps.append(1), on_tool=lambda n, a: tools_seen.append((n, a))
        )
        assert rt.queue.pending == []
        assert tools_seen == [("workspace_list", {"path": ""})]
        assert len(steps) >= 1  # reset between tool call and final answer
        assert len(res.tool_events) == 1 and res.tool_events[0]["ok"] is True
        assert "workspace listing" in res.text and "README.md" in res.text
        assert "todo.md" in res.text
        # persisted transcript keeps the user request and the final answer
        sid = rt.db.current_session_id()
        rows = rt.db.recent_messages(sid, limit=10)
        assert [r["role"] for r in rows] == ["user", "assistant"]
        assert rows[-1]["content"] == res.text
    finally:
        await rt.aclose()


async def test_agent_run_shell_requires_and_records_approval(seeded: Paths, monkeypatch):
    rt = mock_runtime(seeded)
    try:
        # the tool call should block until resolve() is called
        task = asyncio.create_task(rt.agent.respond("run shell: echo hello-agent"))
        await wait_until(lambda: bool(rt.queue.pending))
        req = rt.queue.pending[0]
        assert req.action == "RUN_SHELL"
        assert "echo hello-agent" in req.target
        assert "echo hello-agent" in req.preview
        assert not task.done()
        rt.queue.resolve(req.id, "once")
        res = await task
        assert res.tool_events and res.tool_events[0]["ok"] is True
        assert "hello-agent" in res.text
        audit = rt.db.recent_audit(5)
        assert audit[0]["action"] == "RUN_SHELL" and audit[0]["decision"] == "approved_once"
        assert audit[0]["target"] == "echo hello-agent"
        assert audit[0]["session_id"] == rt.session_id
    finally:
        await rt.aclose()


async def test_agent_run_shell_denied_is_reported_to_model(seeded: Paths):
    rt = mock_runtime(seeded)
    try:
        task = asyncio.create_task(rt.agent.respond("run shell: echo should-not-run"))
        await wait_until(lambda: bool(rt.queue.pending))
        rt.queue.resolve(rt.queue.pending[0].id, "deny")
        res = await task
        assert res.tool_events and res.tool_events[0]["ok"] is False
        assert "Denied" in res.text
        assert "should-not-run" in res.tool_events[0]["preview"]
        assert rt.db.recent_audit(1)[0]["decision"] == "denied"
    finally:
        await rt.aclose()


async def test_agent_search_knowledge_citations(seeded: Paths):
    rt = mock_runtime(seeded)
    try:
        rt.rescan()
        res = await rt.agent.respond("search knowledge robotics")
        assert res.tool_events and res.tool_events[0]["name"] == "knowledge_search"
        assert "notes/robotics.md" in res.citations
        assert "[Source: data.for.llm/notes/robotics.md]" in res.text
        assert "Hobby servos" in res.text or "50 Hz" in res.text
    finally:
        await rt.aclose()


async def test_agent_knowledge_save_and_overwrite_approval(seeded: Paths):
    rt = mock_runtime(seeded)
    try:
        rt.rescan()
        res = await rt.agent.respond("save knowledge: lidar calibrates at 42 degrees")
        assert "generated/mock-note.md" in res.citations
        assert "[Source: data.for.llm/generated/mock-note.md]" in res.text
        full = seeded.data_for_llm / "generated" / "mock-note.md"
        assert full.exists() and "42 degrees" in full.read_text()
        assert rt.kb.search("lidar")[0]["path"] == "generated/mock-note.md"

        # saving the same title again must route through the permission queue
        task = asyncio.create_task(rt.agent.respond("save knowledge: replacement note about cameras"))
        await wait_until(lambda: bool(rt.queue.pending))
        assert rt.queue.pending[0].action == "OVERWRITE_KNOWLEDGE"
        assert rt.queue.pending[0].target == "data.for.llm/generated/mock-note.md"
        rt.queue.resolve(rt.queue.pending[0].id, "deny")
        res2 = await task
        assert "42 degrees" in full.read_text()
        assert "Denied" in res2.text
        assert rt.db.recent_audit(1)[0]["decision"] == "denied"
    finally:
        await rt.aclose()


async def test_agent_remember_writes_longterm_memory(seeded: Paths):
    rt = mock_runtime(seeded)
    try:
        res = await rt.agent.respond("remember that I fly a 5-inch FPV quad")
        assert res.tool_events and res.tool_events[0]["name"] == "remember"
        assert "Remembered (longterm)" in res.text
        mems = rt.db.recent_memories(limit=5, kinds=("longterm",))
        assert mems and "5-inch FPV quad" in mems[0]["content"]
        # long-term memory appears in the next prompt's system message path without crashing
        res2 = await rt.agent.respond("what do you know about me?")
        assert res2.text
    finally:
        await rt.aclose()


async def test_agent_tool_step_cap(seeded: Paths):
    rt = mock_runtime(seeded, {"caps": {"max_tool_steps": 0}})
    try:
        res = await rt.agent.respond("run shell: echo nope")
        assert res.tool_events == []
        assert rt.queue.pending == []
        assert "needs your approval" in res.text  # tool block stripped, prose kept
        assert "```tool" not in res.text
    finally:
        await rt.aclose()


async def test_agent_persist_user_false_and_history(seeded: Paths):
    rt = mock_runtime(seeded)
    try:
        res = await rt.agent.respond("headless only request", persist_user=False)
        assert "# mock-1" in res.model or "mock-1" in res.model
        sid = rt.db.current_session_id()
        rows = rt.db.recent_messages(sid, limit=10)
        assert [r["role"] for r in rows] == ["assistant"]
        assert rows[0]["content"] == res.text
        # now a persistent turn still works
        res2 = await rt.agent.respond("second question")
        roles = [r["role"] for r in rt.db.recent_messages(sid, limit=10)]
        assert roles == ["assistant", "user", "assistant"]
    finally:
        await rt.aclose()


async def test_agent_image_attachment_and_mock_vision(seeded: Paths):
    rt = mock_runtime(seeded)
    try:
        img = ImagePart(data=base64.b64encode(b"\xff\xd8\xff\xe0fakejpeg").decode(), media_type="image/jpeg", path="data/camera/frame.jpg")
        res = await rt.agent.respond(
            "[Camera frame: data/camera/frame.jpg] Describe this camera frame.",
            images=[img],
        )
        assert "Mock vision" in res.text
        assert res.text
        sid = rt.db.current_session_id()
        rows = rt.db.recent_messages(sid, limit=10)
        assert len(rows) == 2
        assert "[Camera frame" in rows[0]["content"]
        # persisted history is text only (image data never goes into SQLite)
        assert len(rows[0]["content"]) < 1000
    finally:
        await rt.aclose()


async def test_agent_provider_error_propagates(seeded: Paths):
    rt = mock_runtime(seeded, {"active": {"provider": "openai"}, "caps": {"max_tool_steps": 1}})
    try:
        # remove mock active and ensure no OPENAI_API_KEY
        assert rt.router.current()[0] == "openai"
        with pytest.raises(ProviderError) as err:
            await rt.agent.respond("hi")
        assert "OPENAI_API_KEY" in str(err.value)
        # the user message was persisted before the provider failed
        rows = rt.db.recent_messages(rt.db.current_session_id(), limit=10)
        assert [r["role"] for r in rows] == ["user"]
    finally:
        await rt.aclose()


# ------------------------------------------------------------------ brief
def test_scan_workspace_pending(seeded: Paths):
    items = scan_workspace_pending(seeded)
    joined = "\n".join(items)
    assert "todo.md:3: - [ ] charge the battery" in joined
    assert "todo.md:4: - [ ] calibrate the servo" in joined
    assert "normal line" not in joined
    assert "# TODO" not in joined  # headings are skipped
    assert count_workspace_files(seeded) == 2

    (seeded.workspace / ".hidden").write_text("- [ ] hidden", encoding="utf-8")
    (seeded.workspace / "sub").mkdir()
    (seeded.workspace / "sub" / "deep.md").write_text("FIXME: nested item\n", encoding="utf-8")
    (seeded.workspace / "sub" / "bin.dat").write_bytes(b"\x00- [ ] binary")
    items = scan_workspace_pending(seeded)
    assert any("sub/deep.md:1: FIXME: nested item" in i for i in items)
    assert not any("hidden" in i for i in items)
    assert len(scan_workspace_pending(seeded, limit=1)) == 1


def test_build_daily_brief_and_mark_seen(seeded: Paths, cfg: dict):
    db = Database(seeded.db_path)
    try:
        kb = KnowledgeBase(seeded, db)
        kb.rescan()
        sid = db.current_session_id()
        db.add_memory("User likes tea", "longterm", sid)
        db.add_memory("User: hi | FRIDAY: hello", "episodic", sid)
        db.add_memory("old memory", "longterm", sid)
        db.conn.execute("UPDATE memories SET created_at = '2000-01-01T00:00:00+00:00' WHERE content = 'old memory'")
        db.conn.commit()

        brief = build_daily_brief(db, seeded, cfg, mark_seen=False)
        assert "2 recent memories" in brief["summary"]
        assert "active/pending items in workspace/" in brief["summary"]
        assert "1 indexed files" in brief["summary"]
        assert "1 new" in brief["summary"]
        assert len(brief["memories"]) == 2
        assert brief["new_files"] == ["notes/robotics.md"]
        assert any("charge the battery" in i for i in brief["workspace_items"])
        assert brief["knowledge"] == {"docs": 1, "new": 1, "chunks": brief["knowledge"]["chunks"]}
        assert brief["knowledge"]["chunks"] >= 1
        assert brief["workspace_files"] == 2
        assert any(line.startswith("Recent memories:") for line in brief["details"])
        assert db.meta_get("last_brief_at") is None
        # mark_seen=False leaves the new flag for the next brief
        assert db.knowledge_stats()["new"] == 1

        brief2 = build_daily_brief(db, seeded, cfg, mark_seen=True)
        assert brief2["new_files"] == ["notes/robotics.md"]
        assert db.knowledge_stats()["new"] == 0
        assert db.meta_get("last_brief_at") is not None
        brief3 = build_daily_brief(db, seeded, cfg, mark_seen=True)
        assert "0 new" in brief3["summary"] and brief3["new_files"] == []

        text = format_brief_text(brief)
        assert text.startswith("Daily Brief: ")
        assert "charge the battery" in text
        assert "Newly indexed in data.for.llm/: notes/robotics.md" in text
    finally:
        db.close()


def test_build_daily_brief_empty_workspace(paths: Paths, cfg: dict):
    db = Database(paths.db_path)
    try:
        # remove seeded todo items by using a clean paths root
        brief = build_daily_brief(db, paths, cfg, mark_seen=True)
        assert "0 recent memories" in brief["summary"]
        assert "0 active/pending items" in brief["summary"]
        assert "0 indexed files" in brief["summary"]
        assert "none found" in "\n".join(brief["details"])
        assert "Workspace files: 0" in "\n".join(brief["details"])
    finally:
        db.close()


# ------------------------------------------------------------------ telemetry
def test_apply_low_ram_thresholds(cfg: dict, monkeypatch):
    assert apply_low_ram(cfg, 8192) is False
    assert cfg["caps"]["context_window"] == 4096
    assert cfg["caps"]["max_image_px"] == 768

    cfg2 = deep_merge(DEFAULT_CONFIG, {})
    assert apply_low_ram(cfg2, 2048) is True
    assert cfg2["caps"]["context_window"] == 2048
    assert cfg2["caps"]["max_image_px"] == 512
    assert cfg2["caps"]["llm_max_tokens"] == 400
    assert cfg2["caps"]["max_output_chars"] == 1500
    assert cfg2["_low_ram_active"] is True

    cfg3 = deep_merge(DEFAULT_CONFIG, {})
    assert apply_low_ram(cfg3, None) is False
    monkeypatch.setenv("FRIDAY_LOW_RAM", "1")
    assert apply_low_ram(cfg3, None) is True
    monkeypatch.delenv("FRIDAY_LOW_RAM", raising=False)

    cfg4 = deep_merge(DEFAULT_CONFIG, {"low_ram": {"enabled": False}})
    assert apply_low_ram(cfg4, 512) is False

    cfg5 = deep_merge(DEFAULT_CONFIG, {"caps": {"context_window": 1024, "max_image_px": 256}})
    assert apply_low_ram(cfg5, 512) is True
    assert cfg5["caps"]["context_window"] == 1024  # min(existing, low_ram)
    assert cfg5["caps"]["max_image_px"] == 256


def test_telemetry_device_info_and_refresh(paths: Paths, cfg: dict, monkeypatch):
    info = read_device_info(paths)
    assert isinstance(info, DeviceInfo)
    assert info.os_name
    assert info.ram_line.endswith("GB free") or info.ram_line == "unavailable"
    assert info.storage_line.endswith("total") or info.storage_line == "unavailable"
    assert info.python_version == sys.version.split()[0]
    if info.ram_total_mb is not None and info.ram_avail_mb is not None:
        assert info.ram_avail_mb <= info.ram_total_mb + 1

    total, avail = read_meminfo_mb()
    assert total is not None and total > 0

    cfg["low_ram"]["enabled"] = True
    tel = Telemetry(paths, cfg)
    assert tel.low_ram_active is True
    assert cfg["caps"]["max_image_px"] == 512
    again = tel.refresh()
    assert isinstance(again, DeviceInfo)


def test_is_termux_and_storage_detection(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("TERMUX_VERSION", raising=False)
    monkeypatch.delenv("PREFIX", raising=False)
    assert is_termux() is False
    monkeypatch.setenv("TERMUX_VERSION", "0.118")
    assert is_termux() is True
    monkeypatch.delenv("TERMUX_VERSION")
    monkeypatch.setenv("PREFIX", "/data/data/com.termux/files/usr")
    assert is_termux() is True
    monkeypatch.setenv("PREFIX", "/usr")
    assert is_termux() is False

    assert is_local_storage(tmp_path / "friday.sqlite") is True
    for bad in ("/storage/emulated/0/x.db", "/sdcard/x.db", "/mnt/media_rw/x.db", "/run/media/u/x.db"):
        assert is_local_storage(bad) is False


# ------------------------------------------------------------------ deps
@pytest.fixture
def empty_path(tmp_path: Path, monkeypatch) -> Path:
    bindir = tmp_path / "emptybin"
    bindir.mkdir()
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.delenv("FRIDAY_MOCK", raising=False)
    return bindir


async def test_check_dependencies_explicit_lists(paths: Paths, cfg: dict, empty_path: Path, monkeypatch):
    cfg = deep_merge(
        cfg,
        {
            "active": {"provider": "gguf"},
            "deps": {"endpoint_timeout": 0.05},
            "providers": {"gguf": {"base_url": "http://127.0.0.1:9/v1"}},  # never a live local server
        },
    )
    report = await check_dependencies(paths, cfg)
    names = {i.name for i in report.items}
    for expected in (
        "python", "sqlite3-fts5", "textual", "httpx", "dir:llm.local/", "dir:data.for.llm/",
        "dir:workspace/", "dir:data/", "storage:local", "db:data/friday.sqlite", "image-resize",
        "llama-server", "gguf-model", "gguf-mmproj", "gguf-endpoint", "camera", "tts", "stt",
        "provider:openai", "provider:claude", "provider:qwen", "provider:groq", "provider:grok",
        "provider:deepseek",
    ):
        assert expected in names, expected
    assert report.ok is True  # optional failures never block
    assert report.required_failures == []
    assert report.all_ok is False
    assert report.chip() == f"WARN({len(report.not_working)})"
    assert report.find("python").ok and report.find("sqlite3-fts5").ok
    assert report.find("textual").ok and report.find("httpx").ok
    assert report.find("db:data/friday.sqlite").ok
    assert report.find("storage:local").ok
    assert report.find("dir:workspace/").ok
    # optionals all report not working with reasons + hints
    for name in ("llama-server", "gguf-model", "gguf-endpoint", "camera", "tts", "stt", "image-resize"):
        item = report.find(name)
        assert item is not None and not item.ok and item.detail and item.hint, name
    assert report.find("provider:openai").hint.startswith("export OPENAI_API_KEY")
    # exact lists rendered
    text = format_report_text(report)
    assert f"Working ({len(report.working)}):" in text
    assert f"Not Working ({len(report.not_working)}):" in text
    assert "✗ llama-server [optional]" in text and "fix:" in text
    assert "✓ python [required]" in text
    # each line is one dependency with a reason
    for item in report.items:
        assert item.line().startswith("✓" if item.ok else "✗")
        assert item.detail in item.line()


async def test_check_dependencies_all_working_and_chips(paths: Paths, cfg: dict, empty_path: Path, monkeypatch):
    # fake binaries for every optional capability
    bindir = empty_path
    for name in ("llama-server", "fswebcam", "espeak-ng", "termux-speech-to-text"):
        write_script(bindir, name, "exit 0\n")
    write_script(bindir, "ffmpeg", "exit 0\n")
    (paths.llm_local / "model-a.gguf").write_bytes(b"GGUF" * 10)
    (paths.llm_local / "mmproj-a.gguf").write_bytes(b"MM" * 10)
    for env in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DASHSCOPE_API_KEY", "GROQ_API_KEY", "XAI_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.setenv(env, "test-key")
    monkeypatch.setenv("FRIDAY_MOCK", "1")

    class FakeClient:
        response_code = 200
        seen_url = ""

        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, *args, **kwargs):
            FakeClient.seen_url = url
            return httpx.Response(FakeClient.response_code, request=httpx.Request("GET", url))

    monkeypatch.setattr(deps_module.httpx, "AsyncClient", FakeClient)
    cfg = deep_merge(cfg, {"active": {"provider": "mock"}, "deps": {"endpoint_timeout": 0.05}})
    report = await check_dependencies(paths, cfg)
    assert report.required_failures == []
    assert report.all_ok is True, [i.line() for i in report.not_working]
    assert report.optional_failures == []
    assert report.chip() == "OK"
    assert "Not Working (0):" in format_report_text(report)
    assert "(none)" in format_report_text(report)
    assert report.find("llama-server").ok
    assert report.find("gguf-model").ok and "model-a.gguf" in report.find("gguf-model").detail
    assert report.find("gguf-mmproj").ok
    assert report.find("gguf-endpoint").ok
    assert FakeClient.seen_url == "http://127.0.0.1:8080/v1/models"
    assert report.find("image-resize").detail.startswith("ffmpeg")
    assert report.find("camera").ok and report.find("camera").detail.startswith("fswebcam")
    assert report.find("tts").ok and report.find("tts").detail == "espeak-ng"
    assert report.find("stt").ok
    assert report.find("provider:openai").ok
    assert report.find("provider:mock").ok
    assert report.find("dir:llm.local/").ok

    # 401 still means reachable (API key protected)
    FakeClient.response_code = 401
    r401 = await check_dependencies(paths, cfg)
    assert r401.find("gguf-endpoint").ok and "401" in r401.find("gguf-endpoint").detail

    # 500 is not working
    FakeClient.response_code = 500
    r500 = await check_dependencies(paths, cfg)
    assert not r500.find("gguf-endpoint").ok and "HTTP 500" in r500.find("gguf-endpoint").detail
    assert r500.ok is True  # still optional

    # network error is not working and keeps the startup hint
    class BrokenClient(FakeClient):
        async def get(self, url, *args, **kwargs):
            raise httpx.ConnectError("refused")

    monkeypatch.setattr(deps_module.httpx, "AsyncClient", BrokenClient)
    rbad = await check_dependencies(paths, cfg)
    assert not rbad.find("gguf-endpoint").ok
    assert "ConnectError" in rbad.find("gguf-endpoint").detail
    assert "llama-server" in rbad.find("gguf-endpoint").hint


def test_dep_report_chip_and_required_failure(paths: Paths, cfg: dict):
    ok = DepItem("a", True, "yes", True)
    bad_opt = DepItem("b", False, "no", False, "fix b")
    bad_req = DepItem("c", False, "no", True, "fix c")
    r = DepReport([ok, bad_opt], "now")
    assert r.ok is True and r.all_ok is False
    assert r.chip() == "WARN(1)"
    r2 = DepReport([ok, bad_opt, bad_req], "now")
    assert r2.ok is False and r2.chip() == "FAIL(1)"
    assert len(r2.required_failures) == 1 and len(r2.optional_failures) == 1
    assert bad_req.status == "FAIL" and bad_opt.status == "NOT WORKING" and ok.status == "OK"
    assert bad_req.level == "required" and bad_opt.level == "optional"
    assert "fix: fix c" in bad_req.line()


async def test_check_dependencies_reports_required_missing_dir(paths: Paths, cfg: dict, empty_path: Path, monkeypatch):
    # Make workspace/ unwritable/missing after deletion and block ensure_dirs recreation
    import shutil

    shutil.rmtree(paths.workspace)
    (paths.workspace).write_text("not a directory", encoding="utf-8")  # cannot be a dir now
    report = await check_dependencies(paths, cfg)
    ws_item = report.find("dir:workspace/")
    assert ws_item is not None and not ws_item.ok and ws_item.required
    assert report.ok is False and report.chip().startswith("FAIL(")
    assert ws_item.hint


# ------------------------------------------------------------------ voice
def test_clean_for_speech():
    text = "Here is code:\n```python\nprint('x')\n```\nRead https://example.com/docs and check [Source: data.for.llm/a.md] **bold** #tag"
    cleaned = clean_for_speech(text)
    assert "print" not in cleaned and "https://" not in cleaned and "a.md" not in cleaned
    assert "**" not in cleaned and "#tag" not in cleaned
    assert "Here is code:" in cleaned and "link" in cleaned
    long = clean_for_speech("word " * 500, max_chars=60)
    assert len(long) <= 60 and long.endswith("…")


def test_detect_voice_backends(paths: Paths, cfg: dict, tmp_path: Path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    monkeypatch.setenv("PATH", str(bindir))
    info = detect_voice(paths, cfg)
    assert info.tts_available is False and info.stt_available is False
    assert info.stt_reason and "whisper" in info.stt_reason.lower()

    write_script(bindir, "espeak-ng", "exit 0\n")
    write_script(bindir, "termux-speech-to-text", "echo hi\n")
    info = detect_voice(paths, cfg)
    assert info.tts_backend == "espeak-ng" and info.tts_available
    assert info.stt_backend == "termux" and info.stt_detail == "termux-speech-to-text"
    assert info.stt_available

    # priority: termux-tts-speak over espeak-ng
    write_script(bindir, "termux-tts-speak", "exit 0\n")
    assert detect_voice(paths, cfg).tts_backend == "termux-tts-speak"

    # whisper + arecord path
    (bindir / "termux-speech-to-text").unlink()
    write_script(bindir, "arecord", "exit 0\n")
    write_script(bindir, "whisper-cli", "echo recognized\n")
    model = tmp_path / "ggml-base.bin"
    model.write_bytes(b"model")
    cfg["voice"]["whisper_bin"] = "whisper-cli"
    cfg["voice"]["whisper_model"] = str(model)
    info = detect_voice(paths, cfg)
    assert info.stt_backend == "whisper" and info.stt_available
    assert "whisper-cli" in info.stt_detail and "arecord" in info.stt_detail

    # missing model or bin -> not available with explicit reason
    cfg["voice"]["whisper_model"] = str(tmp_path / "missing.bin")
    info = detect_voice(paths, cfg)
    assert not info.stt_available and "whisper_model" in info.stt_reason


async def test_voice_speak_and_mute(paths: Paths, cfg: dict, tmp_path: Path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    monkeypatch.setenv("PATH", str(bindir))
    vm = VoiceManager(paths, cfg)
    assert vm.status_line().startswith("ON")
    ok, msg = await vm.speak("hello")
    assert not ok and "TTS unavailable" in msg

    args_file = bindir / "espeak-args.txt"
    write_script(bindir, "espeak-ng", f'printf "%s" "$*" > "{args_file}"\nexit 0\n')
    vm.refresh()
    assert vm.info.tts_available
    ok, msg = await vm.speak("Hello **world** check https://example.com `code`")
    assert ok and "espeak-ng" in msg
    spoken = args_file.read_text()
    assert "Hello world check" in spoken and "https://" not in spoken and "**" not in spoken
    assert "-s" in spoken

    # mute prevents speaking entirely
    assert vm.toggle_mute() is True
    assert vm.muted and vm.status_line().startswith("OFF")
    ok, msg = await vm.speak("should not speak")
    assert not ok and "muted" in msg.lower()
    assert vm.toggle_mute() is False and vm.status_line().startswith("ON")

    # failing backend returns an actionable error
    write_script(bindir, "espeak-ng", "echo boom >&2\nexit 2\n")
    vm2 = VoiceManager(paths, cfg)
    ok, msg = await vm2.speak("hello")
    assert not ok and "TTS failed" in msg and "exit 2" in msg and "boom" in msg


async def test_voice_listen_termux_and_whisper(paths: Paths, cfg: dict, tmp_path: Path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    monkeypatch.setenv("PATH", str(bindir))

    write_script(bindir, "termux-speech-to-text", "echo 'turn on the lights'\n")
    vm = VoiceManager(paths, cfg)
    ok, text = await vm.listen()
    assert ok and text == "turn on the lights"

    write_script(bindir, "termux-speech-to-text", "exit 4\n")
    ok, msg = await VoiceManager(paths, cfg).listen()
    assert not ok and "STT failed" in msg

    write_script(bindir, "termux-speech-to-text", "exit 0\n")
    ok, msg = await VoiceManager(paths, cfg).listen()
    assert not ok and "no text" in msg

    # whisper path
    (bindir / "termux-speech-to-text").unlink()
    model = tmp_path / "ggml-base.bin"
    model.write_bytes(b"model")
    cfg["voice"]["whisper_bin"] = "whisper-cli"
    cfg["voice"]["whisper_model"] = str(model)
    cfg["voice"]["stt_seconds"] = 1
    write_script(bindir, "arecord", 'for last; do :; done\nprintf "RIFF" > "$last"\nexit 0\n')
    write_script(bindir, "whisper-cli", 'echo "hello from whisper"\nexit 0\n')
    vm = VoiceManager(paths, cfg)
    assert vm.info.stt_backend == "whisper"
    ok, text = await vm.listen()
    assert ok and text == "hello from whisper"
    # temp wav is cleaned up
    assert list(paths.data_dir.glob("stt_*.wav")) == []

    # missing backends never raise
    monkeypatch.setenv("PATH", str(tmp_path / "void"))
    (tmp_path / "void").mkdir()
    ok, msg = await VoiceManager(paths, cfg).listen()
    assert not ok and "STT unavailable" in msg


# ------------------------------------------------------------------ vision
async def test_camera_detection_and_capture(paths: Paths, cfg: dict, tmp_path: Path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.delenv("TERMUX_VERSION", raising=False)
    monkeypatch.delenv("PREFIX", raising=False)
    cam = detect_camera(paths, cfg)
    assert not cam.available and "no capture tool" in cam.reason
    assert "Linux" in cam.hint

    monkeypatch.setenv("TERMUX_VERSION", "0.118")
    assert "Termux" in detect_camera(paths, cfg).hint

    write_script(bindir, "fswebcam", 'for last; do :; done\nprintf "FAKEJPEG" > "$last"\nexit 0\n')
    cam = detect_camera(paths, cfg)
    assert cam.available and cam.backend == "fswebcam" and cam.description.startswith("fswebcam")
    ok, shot, error = await capture_frame(paths, cfg, cam)
    assert ok and error == "" and shot is not None and shot.exists()
    assert shot.parent == paths.camera_dir and shot.name.startswith("frame_")
    assert shot.read_bytes() == b"FAKEJPEG"

    # termux capture preferred when present
    write_script(bindir, "termux-camera-photo", 'for last; do :; done\nprintf "TERMUXJPG" > "$last"\nexit 0\n')
    cam = detect_camera(paths, cfg)
    assert cam.backend == "termux-camera-photo"
    ok, shot, _ = await capture_frame(paths, cfg, cam)
    assert ok and shot is not None and shot.read_bytes() == b"TERMUXJPG"

    # failing backend reports stderr
    write_script(bindir, "termux-camera-photo", "echo 'camera permission denied' >&2\nexit 1\n")
    ok, shot, error = await capture_frame(paths, cfg)
    assert not ok and shot is None and "permission denied" in error

    # no camera -> false, message includes the platform hint
    monkeypatch.setenv("PATH", str(tmp_path / "none"))
    (tmp_path / "none").mkdir()
    ok, shot, error = await capture_frame(paths, cfg)
    assert not ok and shot is None and "Termux" in error
    monkeypatch.delenv("TERMUX_VERSION", raising=False)
    ok, shot, error = await capture_frame(paths, cfg)
    assert not ok and shot is None and "Linux" in error


async def test_prepare_image_ffmpeg_fallback_and_missing_backend(
    paths: Paths, cfg: dict, tmp_path: Path, monkeypatch
):
    src = paths.workspace / "photo.jpg"
    src.write_bytes(b"ORIGINAL-IMAGE-BYTES")
    monkeypatch.setitem(sys.modules, "PIL", None)  # force the ffmpeg fallback

    empty = tmp_path / "nobin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    prep = await prepare_image(src, 256)
    assert not prep.ok
    assert "no image resizer available" in prep.error and "256px" in prep.error
    assert src.read_bytes() == b"ORIGINAL-IMAGE-BYTES"

    missing = await prepare_image(paths.workspace / "nope.jpg", 256)
    assert not missing.ok and "not found" in missing.error

    bindir = tmp_path / "bin"
    args_file = bindir / "ffmpeg-args.txt"
    write_script(
        bindir,
        "ffmpeg",
        f'printf "%s\\n" "$@" > "{args_file}"\n'
        'for last; do :; done\n'
        'prev=""\n'
        'for a in "$@"; do if [ "$prev" = "-i" ]; then src="$a"; fi; prev="$a"; done\n'
        'while IFS= read -r line || [ -n "$line" ]; do printf "%s\\n" "$line"; done < "$src" > "$last"\n',
    )
    monkeypatch.setenv("PATH", str(bindir))
    prep = await prepare_image(src, 256)
    assert prep.ok, prep.error
    assert prep.backend == "ffmpeg" and prep.resized is True and prep.path == src
    assert "capped to <= 256px via ffmpeg" in prep.note(256)
    assert src.read_bytes().strip() == b"ORIGINAL-IMAGE-BYTES"
    logged = args_file.read_text()
    assert "scale=" in logged and "256" in logged and str(src) in logged
    assert not list(paths.workspace.glob("*.capped.jpg"))

    # failing ffmpeg reports an error and leaves the original untouched
    write_script(bindir, "ffmpeg", "echo broken >&2\nexit 1\n")
    prep2 = await prepare_image(src, 256)
    assert not prep2.ok and "ffmpeg resize failed" in prep2.error
    assert src.read_bytes().strip() == b"ORIGINAL-IMAGE-BYTES"
    assert not list(paths.workspace.glob("*.capped.jpg"))


def test_image_part_from_file(tmp_path: Path):
    p = tmp_path / "frame.png"
    raw = b"\x89PNG\r\n\x1a\nfakedata"
    p.write_bytes(raw)
    img = ImagePart.from_file(p, width=10, height=20)
    assert img.media_type == "image/png"
    assert base64.b64decode(img.data) == raw
    assert img.path == str(p) and img.width == 10 and img.height == 20
    assert img.approx_chars == 480
    j = tmp_path / "photo.jpg"
    j.write_bytes(b"\xff\xd8\xff")
    assert ImagePart.from_file(j).media_type == "image/jpeg"
    assert ImagePart.from_file(j, media_type="image/webp").media_type == "image/webp"


# ------------------------------------------------------------------ personas
def test_personas_presets_and_matching():
    assert [p.id for p in PERSONAS] == ["friday", "coder", "vision"]
    assert [p.name for p in PERSONAS] == ["FRIDAY Standard", "Coder", "Vision Watcher"]
    assert get_persona("coder").name == "Coder"
    assert get_persona(None).id == "friday"
    assert get_persona("bogus").id == "friday"
    assert match_persona("coder").id == "coder"
    assert match_persona("vision watcher").id == "vision"
    assert match_persona("vision").id == "vision"
    assert match_persona("standard").id == "friday"
    assert match_persona("friday standard").id == "friday"
    assert match_persona("fr").id == "friday"
    assert match_persona("") is None
    assert match_persona("nonsense") is None
