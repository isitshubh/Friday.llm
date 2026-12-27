"""Cross-session chat history: DB search, history_search tool, agent recall, session switching."""
from __future__ import annotations

import json

from friday.agent import FridayAgent
from friday.config import DEFAULT_CONFIG, deep_merge
from friday.db import Database
from friday.knowledge import KnowledgeBase
from friday.paths import Paths
from friday.permissions import PermissionQueue
from friday.runtime import Runtime
from friday.tools import ToolBox


def make_runtime(paths: Paths) -> Runtime:
    return Runtime(
        root=str(paths.root),
        config_overrides={
            "active": {"provider": "mock", "persona": "friday"},
            "_mock_delay": 0.0,
            "low_ram": {"enabled": False},
            "deps": {"endpoint_timeout": 0.05},
        },
        auto_deny=True,
    )


async def test_new_session_and_session_summaries(paths: Paths):
    db = Database(paths.db_path)
    try:
        old = db.current_session_id()
        db.add_message(old, "user", "Remember the blue robot project")
        db.add_message(old, "assistant", "Noted the blue robot project.")
        fresh = db.new_session()
        assert fresh != old
        assert db.current_session_id() == fresh

        sessions = db.list_sessions()
        assert [s["session_id"] for s in sessions] == [old]
        assert sessions[0]["messages"] == 2
        assert "blue robot" in sessions[0]["title"]
        db.add_message(fresh, "user", "New topic")
        assert len(db.list_sessions()) == 2
    finally:
        db.close()


async def test_search_messages_and_memories(paths: Paths):
    db = Database(paths.db_path)
    try:
        db.add_message("ses-old", "user", "The delivery drone uses a blue propeller")
        db.add_message("ses-old", "assistant", "Blue propeller noted for the drone.")
        db.add_message("ses-new", "user", "Hi there")
        db.add_memory("User: delivery drone | FRIDAY: blue propeller", "episodic", "ses-old")

        hits = db.search_messages("blue propeller", exclude_session="ses-new")
        assert len(hits) == 2
        assert all(h["session_id"] == "ses-old" for h in hits)
        assert db.search_messages("blue propeller", session_id="ses-new") == []
        mem = db.search_memories("blue propeller", kinds=("episodic",))
        assert len(mem) == 1 and "drone" in mem[0]["content"]
    finally:
        db.close()


async def test_history_search_ignores_greetings_stopwords_and_current_session(paths: Paths):
    db = Database(paths.db_path)
    try:
        db.add_message("ses-old", "user", "hi")
        db.add_message("ses-old", "assistant", "Hello! How can I help?")
        db.add_message("ses-old", "user", "My robot's name is Bolt and it is blue.")
        db.add_memory("User: hi | FRIDAY: Hello", "episodic", "ses-old")
        db.add_memory("User: my robot is Bolt | FRIDAY: noted", "episodic", "ses-old")

        # Greetings and pure stopword questions must not recall random old chats.
        assert db.search_messages("hi", exclude_session="ses-new") == []
        assert db.search_messages("how are you?", exclude_session="ses-new") == []
        assert db.search_messages("what is the date today?", exclude_session="ses-new") == []
        assert db.search_memories("hi", exclude_session="ses-new") == []

        # Meaningful keywords still recall.
        assert len(db.search_messages("robot color", exclude_session="ses-new")) >= 1
        # Current session's episodic memory is excluded during prompt injection.
        assert db.search_memories("robot", kinds=("episodic",), exclude_session="ses-old") == []
        assert len(db.search_memories("robot", kinds=("episodic",), exclude_session="ses-new")) == 1
    finally:
        db.close()


async def test_history_search_tool(paths: Paths, cfg: dict):
    db = Database(paths.db_path)
    rt = make_runtime(paths)
    try:
        db.add_message("ses-old", "user", "My Wi-Fi password is on the blue sticky note")
        db.add_message("ses-old", "assistant", "I noted the blue sticky note.")
        queue = PermissionQueue(db, session_id="ses-new", auto_deny=True)
        tools = ToolBox(paths, db, cfg, queue, KnowledgeBase(paths, db), "ses-new")
        res = await tools.execute("history_search", {"query": "blue sticky"})
        assert res.ok and "blue sticky note" in res.text and "ses-old" in res.text
        miss = await tools.execute("history_search", {"query": "zzzznonexistent"})
        assert miss.ok and "No past conversation" in miss.text
        missing = await tools.execute("history_search", {})
        assert not missing.ok and "query is required" in missing.text
    finally:
        await rt.aclose()
        db.close()


async def test_agent_injects_cross_session_history_into_system_prompt(paths: Paths, cfg: dict):
    db = Database(paths.db_path)
    rt = make_runtime(paths)
    captured: list[list[dict]] = []

    async def fake_stream(pid, messages, **kwargs):
        captured.append(list(messages))
        yield "I recall a blue robot."

    try:
        db.add_message("ses-old", "user", "I built a blue robot last month")
        db.add_message("ses-old", "assistant", "A blue robot — noted.")
        db.add_memory("User: blue robot | FRIDAY: noted", "episodic", "ses-old")

        queue = PermissionQueue(db, session_id="ses-fresh", auto_deny=True)
        kb = KnowledgeBase(paths, db)
        tools = ToolBox(paths, db, cfg, queue, kb, "ses-fresh")
        router = rt.router
        router.stream = fake_stream  # type: ignore[method-assign]
        agent = FridayAgent(paths, db, cfg, router, queue, tools, kb, "ses-fresh")
        result = await agent.respond("What color was my robot?")
        assert "blue robot" in result.text
        assert captured, "model was never called"
        system = captured[0][0]["content"]
        assert "Relevant conversation history" in system
        assert "blue robot" in system
        assert "history_search" in system
    finally:
        await rt.aclose()
        db.close()


async def test_runtime_set_session_updates_all_services(paths: Paths):
    rt = make_runtime(paths)
    try:
        old = rt.session_id
        new = rt.db.new_session()
        rt.set_session(new)
        assert rt.session_id == new
        assert rt.agent.session_id == new
        assert rt.tools.session_id == new
        assert rt.queue.session_id == new
        assert rt.db.current_session_id() == new
        assert old != new
    finally:
        await rt.aclose()


async def test_default_config_has_home_and_theme():
    ui = DEFAULT_CONFIG["ui"]
    assert ui["show_home"] is True
    assert ui["theme"] == "friday-dark"
    assert ui["compact_width"] == 100
    assert DEFAULT_CONFIG["caps"]["compact_prompt"] == "auto"


def test_compact_prompt_detection_and_length(cfg: dict):
    from friday.agent import build_system_prompt, use_compact_prompt

    caps = dict(cfg["caps"])
    assert use_compact_prompt("gguf", "SmolLM2-135M-Instruct-Q2_K", caps)
    assert use_compact_prompt("gguf", "Qwen2.5-0.5B-Instruct-Q2_K", caps)
    assert not use_compact_prompt("gguf", "qwen2.5-7b-instruct-q4_k_m", caps)
    assert not use_compact_prompt("openai", "gpt-4o-mini", caps)
    assert use_compact_prompt("openai", "gpt-4o-mini", {**caps, "compact_prompt": True})
    assert not use_compact_prompt("gguf", "SmolLM2-135M-Instruct", {**caps, "compact_prompt": False})

    short = build_system_prompt(
        "You are FRIDAY.", "a, b, c", "knowledge text", ["memory"], cfg,
        "gguf/SmolLM2-135M", "FRIDAY Standard", history_context="past chat", compact=True,
    )
    long = build_system_prompt(
        "You are FRIDAY.", "a, b, c", "knowledge text", ["memory"], cfg,
        "gguf/SmolLM2-135M", "FRIDAY Standard", history_context="past chat", compact=False,
    )
    assert len(short) < len(long)
    assert "past chat" in short
    assert "Never mention tools" in short
    assert "```tool" not in short  # tiny models get no tool protocol unless compact_tools=True

    short_tools = build_system_prompt(
        "You are FRIDAY.", "a, b, c", "knowledge text", [], cfg,
        "gguf/SmolLM2-135M", "FRIDAY Standard", compact=True, compact_tools=True,
    )
    assert "```tool" in short_tools and "a, b, c" in short_tools


async def test_tiny_model_tool_calls_disabled_by_default(paths: Paths, cfg: dict):
    rt = make_runtime(paths)
    captured: list[list[dict]] = []

    async def fake_stream(pid, messages, **kwargs):
        captured.append(list(messages))
        yield '```tool\n{"name": "workspace_list", "arguments": {"path": ""}}\n```'

    try:
        (paths.llm_local / "Qwen2.5-0.5B-Instruct-Q2_K.gguf").write_bytes(b"GGUF" + b"\0" * 32)
        rt.cfg["active"]["provider"] = "gguf"
        rt.cfg["providers"]["gguf"]["model"] = "Qwen2.5-0.5B-Instruct-Q2_K.gguf"
        rt.router.stream = fake_stream  # type: ignore[method-assign]
        res = await rt.agent.respond("hi")
        assert res.tool_events == []
        system = captured[0][0]["content"]
        assert "Never mention tools" in system
        assert "```tool" not in system
        assert "workspace_list" not in system
        assert res.text  # never empty
    finally:
        await rt.aclose()


async def test_tiny_model_tool_calls_can_be_enabled(paths: Paths, cfg: dict):
    rt = make_runtime(paths)
    calls = {"n": 0}
    captured: list[list[dict]] = []

    async def fake_stream(pid, messages, **kwargs):
        calls["n"] += 1
        captured.append(list(messages))
        if calls["n"] == 1:
            yield '```tool\n{"name": "workspace_list", "arguments": {"path": ""}}\n```'
        else:
            yield "Workspace listed."

    try:
        rt.cfg["providers"]["gguf"]["model"] = "Qwen2.5-0.5B-Instruct-Q2_K.gguf"
        rt.cfg["caps"]["compact_tools"] = True
        rt.router.stream = fake_stream  # type: ignore[method-assign]
        res = await rt.agent.respond("list workspace")
        assert calls["n"] == 2
        assert res.text == "Workspace listed."
        assert [e["name"] for e in res.tool_events] == ["workspace_list"]
        assert "```tool" in captured[0][0]["content"]
    finally:
        await rt.aclose()


async def test_agent_restarts_gguf_server_on_connect_error(paths: Paths, cfg: dict):
    from friday.llm import ProviderError

    rt = make_runtime(paths)
    calls = {"stream": 0, "ensure": 0}

    async def fake_stream(pid, messages, **kwargs):
        calls["stream"] += 1
        if calls["stream"] == 1:
            raise ProviderError(
                "GGUF server is not reachable at http://127.0.0.1:8080/v1 (ConnectError). Start it..."
            )
        yield "back online"

    async def fake_ensure():
        calls["ensure"] += 1
        return True

    try:
        (paths.llm_local / "Qwen2.5-0.5B-Instruct-Q2_K.gguf").write_bytes(b"GGUF" + b"\0" * 32)
        rt.cfg["active"]["provider"] = "gguf"
        rt.cfg["providers"]["gguf"]["model"] = "Qwen2.5-0.5B-Instruct-Q2_K.gguf"
        rt.router.stream = fake_stream  # type: ignore[method-assign]
        rt.agent.ensure_local = fake_ensure
        res = await rt.agent.respond("ping")
        assert res.text == "back online"
        assert calls == {"stream": 2, "ensure": 1}

        # If auto-start cannot recover the server, the original error surfaces.
        calls2 = {"stream": 0, "ensure": 0}

        async def fail_stream(pid, messages, **kwargs):
            calls2["stream"] += 1
            raise ProviderError("GGUF server is not reachable at http://127.0.0.1:8080/v1 (ConnectError).")
            yield ""  # pragma: no cover

        async def no_ensure():
            calls2["ensure"] += 1
            return False

        rt.router.stream = fail_stream  # type: ignore[method-assign]
        rt.agent.ensure_local = no_ensure
        try:
            await rt.agent.respond("ping again")
            raise AssertionError("ProviderError should propagate")
        except ProviderError as exc:
            assert "not reachable" in str(exc)
        assert calls2 == {"stream": 1, "ensure": 1}
    finally:
        await rt.aclose()
