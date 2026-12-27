"""Live web search/fetch, reusable bots, deterministic web intent and RAM telemetry."""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

import friday.telemetry as telemetry_module
from friday.agent import build_system_prompt, extract_web_query
from friday.bots import BOT_TYPES, MAX_SCHEDULE_MINUTES, BotManager, slugify_bot_name
from friday.config import DEFAULT_CONFIG, deep_merge
from friday.telemetry import Telemetry
from friday.web import (
    WebClient,
    WebError,
    html_to_text,
    parse_ddg_results,
    _validate_public_url,
)


def make_runtime(paths, extra: dict | None = None):
    from friday.runtime import Runtime

    overrides = {
        "active": {"provider": "mock", "persona": "friday"},
        "_mock_delay": 0.0,
        "low_ram": {"enabled": False},
        "deps": {"endpoint_timeout": 0.05},
        "llm": {"connect_timeout": 0.05, "read_timeout": 0.5, "local_read_timeout": 0.5},
        "shell": {"timeout": 5, "download_timeout": 5},
        "voice": {"muted": True},
        "web": {"timeout": 2.0},
    }
    if extra:
        overrides = deep_merge(overrides, extra)
    return Runtime(root=paths.root, config_overrides=overrides)


DDG_HTML = """
<html><body>
<div class="result">
  <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fnews&amp;rut=abc">
    FRIDAY <b>live</b> test title
  </a>
  <a class="result__snippet" href="https://example.com/news">Snippet about the live web result.</a>
</div>
<div class="result">
  <a rel="nofollow" class="result__a" href="https://example.org/two">Second result</a>
  <div class="result__snippet">Second <b>snippet</b> text.</div>
</div>
</body></html>
"""


def fake_web_handler(request: httpx.Request) -> httpx.Response:
    host = request.url.host
    if host == "html.duckduckgo.com":
        assert request.method == "POST"
        assert "FRIDAY" in request.content.decode()
        return httpx.Response(200, text=DDG_HTML, headers={"content-type": "text/html"})
    if host == "example.com" and request.url.path == "/page":
        html = (
            "<html><head><title>Example Page</title><style>.x{color:red}</style>"
            "<script>evil()</script></head><body><h1>Hello web</h1>"
            "<p>Readable paragraph &amp; more text.</p></body></html>"
        )
        return httpx.Response(200, text=html, headers={"content-type": "text/html"})
    if host == "example.com" and request.url.path == "/plain":
        return httpx.Response(200, text="line one\nline two", headers={"content-type": "text/plain"})
    if host == "example.com" and request.url.path == "/missing":
        return httpx.Response(404, text="missing")
    if host == "example.com" and request.url.path == "/image":
        return httpx.Response(200, content=b"\x89PNG", headers={"content-type": "image/png"})
    if host == "example.com" and request.url.path == "/empty":
        return httpx.Response(200, text="<html><body><script>x()</script></body></html>", headers={"content-type": "text/html"})
    if host == "en.wikipedia.org":
        return httpx.Response(
            200,
            json={"query": {"search": [{"title": "FRIDAY", "snippet": "A <b>day</b> of the week."}]}},
        )
    return httpx.Response(404, text="missing")


# ------------------------------------------------------------------ web parsing
def test_parse_ddg_results_titles_urls_snippets_and_limit():
    results = parse_ddg_results(DDG_HTML)
    assert len(results) == 2
    assert results[0].title == "FRIDAY live test title"
    assert results[0].url == "https://example.com/news"
    assert results[0].snippet == "Snippet about the live web result."
    assert results[1].title == "Second result"
    assert results[1].url == "https://example.org/two"
    assert results[1].snippet == "Second snippet text."
    assert len(parse_ddg_results(DDG_HTML, limit=1)) == 1
    assert parse_ddg_results("not html") == []
    # links without http(s) are ignored
    assert parse_ddg_results('<a class="result__a" href="javascript:alert(1)">x</a>') == []


def test_html_to_text_strips_script_style_and_truncates():
    title, text, truncated = html_to_text(
        "<html><head><title> T </title><script>bad()</script><style>x{}</style></head>"
        "<body><h1>Head</h1><p>Para &amp; more</p><noscript>skip</noscript></body></html>",
        1000,
    )
    assert title == "T"
    assert "Head" in text and "Para & more" in text
    assert "bad()" not in text and "x{}" not in text and "skip" not in text
    assert truncated is False
    _, long_text, truncated = html_to_text("<p>" + "A" * 500 + "</p>", 200)
    assert truncated is True and "[page text truncated]" in long_text
    assert len(long_text) < 280


# ------------------------------------------------------------------ web client
async def test_web_search_duckduckgo_limit_and_disabled():
    client = WebClient(deep_merge(DEFAULT_CONFIG, {}), transport=httpx.MockTransport(fake_web_handler))
    results = await client.search("FRIDAY live")
    assert [r.url for r in results] == ["https://example.com/news", "https://example.org/two"]
    one = await client.search("FRIDAY live", limit=1)
    assert len(one) == 1
    formatted = WebClient.format_results("FRIDAY live", results)
    assert "Live web results for 'FRIDAY live':" in formatted
    assert "1. FRIDAY live test title" in formatted and "https://example.com/news" in formatted

    with pytest.raises(WebError, match="empty"):
        await client.search("   ")
    disabled = WebClient(
        deep_merge(DEFAULT_CONFIG, {"web": {"enabled": False}}),
        transport=httpx.MockTransport(fake_web_handler),
    )
    with pytest.raises(WebError, match="disabled"):
        await disabled.search("anything")
    with pytest.raises(WebError, match="disabled"):
        await disabled.fetch("https://example.com/page")


async def test_web_search_wikipedia_fallback_and_total_failure():
    def fallback_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "html.duckduckgo.com":
            raise httpx.ConnectError("simulated offline DDG", request=request)
        if request.url.host == "en.wikipedia.org":
            assert request.url.params["srsearch"] == "FRIDAY"
            return httpx.Response(
                200,
                json={"query": {"search": [
                    {"title": "FRIDAY", "snippet": "A <b>day</b> of the week."},
                    {"title": "Good Friday", "snippet": "Christian holiday."},
                ]}},
            )
        return httpx.Response(404)

    client = WebClient(deep_merge(DEFAULT_CONFIG, {}), transport=httpx.MockTransport(fallback_handler))
    results = await client.search("FRIDAY", limit=2)
    assert results[0].title == "FRIDAY"
    assert results[0].snippet == "A day of the week."
    assert results[0].url == "https://en.wikipedia.org/wiki/FRIDAY"
    assert results[1].url == "https://en.wikipedia.org/wiki/Good_Friday"

    def broken_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "html.duckduckgo.com":
            return httpx.Response(503, text="busy")
        return httpx.Response(500, text="wiki down")

    broken = WebClient(deep_merge(DEFAULT_CONFIG, {}), transport=httpx.MockTransport(broken_handler))
    with pytest.raises(WebError) as excinfo:
        await broken.search("nothing at all")
    message = str(excinfo.value)
    assert "No web results for 'nothing at all'" in message
    assert "503" in message or "500" in message


async def test_web_fetch_html_plain_truncation_and_safety():
    cfg = deep_merge(DEFAULT_CONFIG, {"web": {"max_page_chars": 300}})
    client = WebClient(cfg, transport=httpx.MockTransport(fake_web_handler))
    page = await client.fetch("https://example.com/page")
    assert page.title == "Example Page"
    assert "Hello web" in page.text and "Readable paragraph & more text." in page.text
    assert "evil()" not in page.text and "color:red" not in page.text
    assert page.truncated is False and page.url == "https://example.com/page"

    plain = await client.fetch("https://example.com/plain")
    assert plain.text == "line one\nline two" and plain.title == "example.com"

    def big_handler(request: httpx.Request) -> httpx.Response:
        html = "<html><title>Big</title><body><p>" + ("word " * 2000) + "</p></body></html>"
        return httpx.Response(200, text=html, headers={"content-type": "text/html"})

    big_client = WebClient(cfg, transport=httpx.MockTransport(big_handler))
    capped = await big_client.fetch("https://example.com/big")
    assert capped.truncated is True and "[page text truncated]" in capped.text
    assert len(capped.text) <= 360

    for url in (
        "file:///etc/passwd",
        "ftp://example.com/x",
        "http://localhost:8080/x",
        "http://127.0.0.1/x",
        "http://[::1]/x",
        "http://192.168.1.5/x",
        "http://10.0.0.1/x",
        "http://169.254.1.1/x",
        "http://printer.local/x",
        "http://user:pass@example.com/x",
        "http:///nohost",
    ):
        with pytest.raises(WebError):
            await client.fetch(url)
    assert _validate_public_url("https://example.com/ok") == "https://example.com/ok"

    with pytest.raises(WebError, match="HTTP 404"):
        await client.fetch("https://example.com/missing")
    with pytest.raises(WebError, match="Not a readable text page"):
        await client.fetch("https://example.com/image")
    with pytest.raises(WebError, match="no readable text"):
        await client.fetch("https://example.com/empty")


# ------------------------------------------------------------------ tools + agent integration
async def test_web_tools_and_agent_web_search_flow(seeded):
    rt = make_runtime(seeded)
    transport = httpx.MockTransport(fake_web_handler)
    rt.web = WebClient(rt.cfg, transport=transport)
    rt.tools.web = rt.web
    try:
        # direct tool calls
        res = await rt.tools.execute("web_search", {"query": "FRIDAY live", "limit": 1})
        assert res.ok and "FRIDAY live test title" in res.text
        assert res.sources == ["https://example.com/news"]
        fetched = await rt.tools.execute("web_fetch", {"url": "https://example.com/page"})
        assert fetched.ok and "Example Page" in fetched.text and "Hello web" in fetched.text
        assert fetched.sources == ["https://example.com/page"]
        bad = await rt.tools.execute("web_fetch", {"url": "http://127.0.0.1/private"})
        assert not bad.ok and "public" in bad.text.lower()
        missing = await rt.tools.execute("web_search", {})
        assert not missing.ok and "query is required" in missing.text

        # capable model flow: model emits a web_search tool block, gets live results back
        seen: list[tuple[str, dict]] = []
        answer = await rt.agent.respond(
            "web search FRIDAY live", on_tool=lambda name, args: seen.append((name, args))
        )
        assert seen and seen[0][0] == "web_search" and seen[0][1]["query"] == "FRIDAY live"
        assert answer.tool_events and answer.tool_events[0]["name"] == "web_search"
        assert answer.tool_events[0]["ok"] is True
        assert "https://example.com/news" in answer.citations
        assert "[Source: https://example.com/news]" in answer.text
        assert "FRIDAY live test title" in answer.text
        # tool events persisted on the user-facing transcript
        rows = rt.db.recent_messages(rt.session_id, limit=4)
        assert rows[-1]["role"] == "assistant" and "https://example.com/news" in rows[-1]["citations"]

        # compact/tiny-model flow: explicit "search the web for ..." fetches once before the LLM turn
        rt.cfg["caps"]["compact_prompt"] = True
        rt.cfg["caps"]["compact_tools"] = False
        calls_before = len(answer.tool_events)
        compact_answer = await rt.agent.respond("search the web for FRIDAY live")
        assert compact_answer.tool_events and compact_answer.tool_events[0]["name"] == "web_search"
        assert compact_answer.tool_events[0]["ok"] is True
        assert "https://example.com/news" in compact_answer.citations
        assert "[Source: https://example.com/news]" in compact_answer.text
        assert "```tool" not in compact_answer.text
        assert "Searching the live web." in compact_answer.text
        assert len(compact_answer.tool_events) == 1 and calls_before == 1
    finally:
        await rt.aclose()


async def test_web_tools_disabled_are_reported(seeded):
    rt = make_runtime(seeded, {"web": {"enabled": False}})
    try:
        res = await rt.tools.execute("web_search", {"query": "anything"})
        assert not res.ok and "disabled" in res.text
        res2 = await rt.tools.execute("web_fetch", {"url": "https://example.com/page"})
        assert not res2.ok and "disabled" in res2.text
    finally:
        await rt.aclose()


def test_extract_web_query_and_prompt_web_context():
    assert extract_web_query("search the web for latest AI news") == "latest AI news"
    assert extract_web_query("can you web search: python 3.15") == "python 3.15"
    assert extract_web_query("look up online who won") == "who won"
    assert extract_web_query("search knowledge robotics") == ""
    assert extract_web_query("hello") == ""

    cfg = deep_merge(DEFAULT_CONFIG, {})
    normal = build_system_prompt(
        "You are FRIDAY.", "web_search(query)", "", [], cfg, "Mock / mock-1", "FRIDAY Standard",
        web_context="RESULT-XYZ https://example.com/news",
    )
    assert "## Live web results" in normal and "RESULT-XYZ" in normal
    compact = build_system_prompt(
        "You are FRIDAY.", "web_search(query)", "", [], cfg, "GGUF / tiny", "FRIDAY Standard",
        compact=True, web_context="RESULT-XYZ https://example.com/news",
    )
    assert "Live web results" in compact and "RESULT-XYZ" in compact
    bot = build_system_prompt(
        "You are FRIDAY.", "tools", "", [], cfg, "Mock / mock-1", "FRIDAY Standard",
        extra_system="BE-TERSE-123",
    )
    assert "## Active bot instructions" in bot and "BE-TERSE-123" in bot
    bot_compact = build_system_prompt(
        "You are FRIDAY.", "tools", "", [], cfg, "Mock / mock-1", "FRIDAY Standard",
        compact=True, extra_system="BE-TERSE-123",
    )
    assert "Bot role: BE-TERSE-123" in bot_compact


# ------------------------------------------------------------------ bots
def test_bot_manager_layout_defaults_and_validation(paths):
    assert paths.bots_classic.is_dir() and paths.bots_automation.is_dir()
    assert BOT_TYPES == ("classic", "automation")
    assert slugify_bot_name("My Helper!") == "my-helper"
    assert slugify_bot_name("../../Evil Bot") == "evil-bot"
    assert slugify_bot_name("!!!") == ""

    mgr = BotManager(paths)
    assert mgr.list() == []
    assert "No bots yet" in mgr.format_list([], None)
    assert "No automation bots yet" in mgr.format_list([], "automation")
    with pytest.raises(ValueError):
        mgr.list("wrong")

    helper = mgr.create("classic", "My Helper!", "Be a concise tutor.", title="Helper")
    assert helper.name == "my-helper" and helper.type == "classic"
    assert helper.schedule_minutes == 0 and helper.next_run_at == ""
    assert (paths.bots_classic / "my-helper.json").is_file()
    data = json.loads((paths.bots_classic / "my-helper.json").read_text(encoding="utf-8"))
    assert data["type"] == "classic" and data["instructions"] == "Be a concise tutor."
    assert "helper" in mgr.format_list(mgr.list()).lower()
    assert "instructions: Be a concise tutor." in mgr.format_bot(helper)

    with pytest.raises(ValueError, match="already exists"):
        mgr.create("classic", "my-helper", "other")
    with pytest.raises(ValueError, match="instructions"):
        mgr.create("classic", "empty", "  ")
    with pytest.raises(ValueError, match="Unknown bot type"):
        mgr.create("nope", "x", "y")
    with pytest.raises(ValueError):
        mgr.create("classic", "!!!", "valid")

    ticker = mgr.create("automation", "Ticker", "Summarize workspace.", schedule_minutes=30)
    assert ticker.type == "automation" and ticker.schedule_minutes == 30
    assert ticker.next_run_at and ticker.scheduled is True and ticker.due() is False
    assert (paths.bots_automation / "ticker.json").is_file()
    auto_data = json.loads((paths.bots_automation / "ticker.json").read_text(encoding="utf-8"))
    assert auto_data["schedule_minutes"] == 30 and auto_data["next_run_at"]
    default_auto = mgr.create("automation", "Default Auto", "Default interval.")
    assert default_auto.schedule_minutes == 60
    clamped = mgr.create("automation", "Long Interval", "Clamp me.", schedule_minutes=MAX_SCHEDULE_MINUTES + 999)
    assert clamped.schedule_minutes == MAX_SCHEDULE_MINUTES

    # schedule only works for automation bots and validates bounds
    with pytest.raises(ValueError, match="classic bot"):
        mgr.schedule("my-helper", 10)
    with pytest.raises(ValueError, match="between"):
        mgr.schedule("ticker", -1)
    with pytest.raises(ValueError, match="between"):
        mgr.schedule("ticker", MAX_SCHEDULE_MINUTES + 1)
    with pytest.raises(ValueError, match="whole number"):
        mgr.schedule("ticker", "soon")  # type: ignore[arg-type]
    ticker = mgr.schedule("ticker", 0)
    assert ticker.schedule_minutes == 0 and ticker.next_run_at == "" and not ticker.scheduled
    ticker = mgr.schedule("ticker", 15)
    assert ticker.schedule_minutes == 15 and ticker.next_run_at

    # malformed files are ignored, traversal-ish names stay slugified inside bots/
    (paths.bots_classic / "broken.json").write_text("{not json", encoding="utf-8")
    (paths.bots_classic / "no-instructions.json").write_text('{"type":"classic"}', encoding="utf-8")
    (paths.bots_classic / "wrong-type.json").write_text('{"type":"other","instructions":"x"}', encoding="utf-8")
    names = {b.name for b in mgr.list("classic")}
    assert names == {"my-helper"}
    weird = mgr.create("classic", "..\\..\\Sneaky/Name", "Stays inside")
    assert weird.name == "sneaky-name"
    assert (paths.bots_classic / "sneaky-name.json").is_file()
    assert mgr.get("SNEAKY-NAME") is not None

    ok, msg = mgr.delete("my-helper")
    assert ok and "Deleted classic bot 'my-helper'" in msg
    assert not (paths.bots_classic / "my-helper.json").exists()
    ok, msg = mgr.delete("my-helper")
    assert not ok and "not found" in msg


def test_bot_due_mark_ran_and_delete_all(paths):
    mgr = BotManager(paths)
    mgr.create("classic", "helper", "Help.")
    ticker = mgr.create("automation", "ticker", "Work.", schedule_minutes=10)
    # Move next run into the past -> due()
    ticker.next_run_at = "2000-01-01T00:00:00+00:00"
    mgr.save(ticker)
    due = mgr.due()
    assert [b.name for b in due] == ["ticker"]
    assert mgr.get("ticker").due() is True
    ran = mgr.mark_ran(due[0])
    assert ran.last_run_at and ran.next_run_at
    nxt = datetime.fromisoformat(ran.next_run_at)
    assert nxt > datetime.now(timezone.utc)
    assert mgr.due() == []
    data = json.loads((paths.bots_automation / "ticker.json").read_text(encoding="utf-8"))
    assert data["last_run_at"] and data["next_run_at"]

    # Disabled bots are never due; manual automation (0) has no next_run
    manual = mgr.schedule("ticker", 0)
    assert manual.next_run_at == "" and not manual.scheduled and not manual.due()
    manual.enabled = False
    mgr.save(manual)
    assert mgr.due() == []
    ok, msg = mgr.delete("ticker")
    assert ok and "Deleted automation bot 'ticker'" in msg
    ok, msg = mgr.delete("sneaky")
    assert not ok


async def test_bot_tools_roundtrip_and_errors(seeded):
    rt = make_runtime(seeded)
    try:
        res = await rt.tools.execute(
            "bot_create", {"type": "classic", "name": "Coder", "instructions": "Write clean code."}
        )
        assert res.ok and "Created classic bot 'coder'" in res.text
        assert (seeded.bots_classic / "coder.json").is_file()
        res = await rt.tools.execute(
            "bot_create",
            {
                "type": "automation",
                "name": "Ticker",
                "instructions": "Summarize the workspace.",
                "task": "Summarize new files",
                "schedule_minutes": 45,
            },
        )
        assert res.ok and "Created automation bot 'ticker'" in res.text
        auto_path = seeded.bots_automation / "ticker.json"
        data = json.loads(auto_path.read_text(encoding="utf-8"))
        assert data["schedule_minutes"] == 45 and data["task"] == "Summarize new files"

        listed = await rt.tools.execute("bot_list", {})
        assert listed.ok and "[classic] coder" in listed.text and "[automation] ticker" in listed.text
        listed_auto = await rt.tools.execute("bot_list", {"type": "automation"})
        assert listed_auto.ok and "coder" not in listed_auto.text and "ticker" in listed_auto.text
        bad_type = await rt.tools.execute("bot_list", {"type": "nope"})
        assert not bad_type.ok and "must be one of" in bad_type.text

        read = await rt.tools.execute("bot_read", {"name": "coder"})
        assert read.ok and "Write clean code." in read.text
        missing = await rt.tools.execute("bot_read", {"name": "missing"})
        assert not missing.ok and "not found" in missing.text
        assert not (await rt.tools.execute("bot_read", {})).ok

        sched = await rt.tools.execute("bot_schedule", {"name": "ticker", "minutes": 0})
        assert sched.ok and "manual (not scheduled)" in sched.text
        data = json.loads(auto_path.read_text(encoding="utf-8"))
        assert data["schedule_minutes"] == 0 and data["next_run_at"] == ""
        sched_bad = await rt.tools.execute("bot_schedule", {"name": "coder", "minutes": 10})
        assert not sched_bad.ok and "classic bot" in sched_bad.text
        sched_bad2 = await rt.tools.execute("bot_schedule", {"name": "ticker", "minutes": "x"})
        assert not sched_bad2.ok and "whole number" in sched_bad2.text

        dup = await rt.tools.execute(
            "bot_create", {"type": "classic", "name": "coder", "instructions": "Again."}
        )
        assert not dup.ok and "already exists" in dup.text
        bad_sched = await rt.tools.execute(
            "bot_create",
            {"type": "automation", "name": "bad", "instructions": "x", "schedule_minutes": "soon"},
        )
        assert not bad_sched.ok and "whole number" in bad_sched.text
        missing_args = await rt.tools.execute("bot_create", {"type": "classic", "name": "x"})
        assert not missing_args.ok and "required" in missing_args.text

        deleted = await rt.tools.execute("bot_delete", {"name": "coder"})
        assert deleted.ok and not (seeded.bots_classic / "coder.json").exists()
        deleted2 = await rt.tools.execute("bot_delete", {"name": "coder"})
        assert not deleted2.ok and "not found" in deleted2.text
        wrong_type = await rt.tools.execute("bot_delete", {"name": "ticker", "type": "nope"})
        assert not wrong_type.ok and "must be one of" in wrong_type.text
    finally:
        await rt.aclose()


# ------------------------------------------------------------------ telemetry RAM
def test_telemetry_refresh_ram_live_sampling_and_no_low_ram_reapply(paths, monkeypatch):
    cfg = deep_merge(DEFAULT_CONFIG, {"low_ram": {"enabled": False}})
    tel = Telemetry(paths, cfg)
    monkeypatch.setattr(telemetry_module, "read_meminfo_mb", lambda: (4096.0, 1024.0))
    before = cfg["caps"]["context_window"]
    info = tel.refresh_ram()
    assert info.ram_total_mb == 4096.0 and info.ram_avail_mb == 1024.0
    assert info.ram_used_mb == 3072.0
    assert abs(info.ram_used_percent - 75.0) < 0.01
    assert cfg["caps"]["context_window"] == before  # refresh_ram is lightweight
    # unavailable values leave last known sample untouched
    monkeypatch.setattr(telemetry_module, "read_meminfo_mb", lambda: (None, None))
    info2 = tel.refresh_ram()
    assert info2.ram_total_mb == 4096.0 and info2.ram_avail_mb == 1024.0
