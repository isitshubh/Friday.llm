"""Textual TUI tests: clean dark command-only layout, RAM chart, permission queue."""
from __future__ import annotations

import asyncio
import json
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from textual.widgets import Button, Input, Static

from friday.config import deep_merge
from friday.ui.app import PERM_BUTTONS, FridayApp
from friday.ui.modals import friday_logo_text
from friday.ui.ramchart import HISTORY_SAMPLES, RamChart
from friday.web import WebClient

FAKE_SERVER = """#!{python}
import http.server, json, sys
args = sys.argv[1:]
labels = []
for i, a in enumerate(args):
    if a == "--port" and i + 1 < len(args):
        port = int(args[i + 1])
    elif a == "-m" and i + 1 < len(args):
        labels.append(args[i + 1])
host = "127.0.0.1"
if "--host" in args:
    host = args[args.index("--host") + 1]
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.endswith("/models"):
            body = json.dumps({{"data": [{{"id": labels[0] if labels else "fake"}}]}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            body = b'{{"status": "ok"}}'
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()
    def log_message(self, *args):
        pass
http.server.ThreadingHTTPServer((host, port), Handler).serve_forever()
"""


# ------------------------------------------------------------------ helpers
@pytest.fixture
def tool_free_path(tmp_path: Path, monkeypatch) -> Path:
    """A PATH with no camera/TTS/STT/ffmpeg/llama-server tools at all."""
    bindir = tmp_path / "emptybin"
    bindir.mkdir()
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.setenv("PREFIX", "/usr")
    monkeypatch.delenv("TERMUX_VERSION", raising=False)
    return bindir


def make_app(paths, overrides: dict | None = None) -> FridayApp:
    base = {
        "active": {"provider": "mock", "persona": "friday"},
        "_mock_delay": 0.0,
        "low_ram": {"enabled": False},
        "deps": {"endpoint_timeout": 0.05},
        "voice": {"muted": True},
        "ui": {"show_home": False},
    }
    if overrides:
        base = deep_merge(base, overrides)
    return FridayApp(root=str(paths.root), config_overrides=base)


async def wait_for(predicate, pilot, timeout: float = 6.0, msg: str = "condition") -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        if predicate():
            return
        if loop.time() > deadline:
            raise AssertionError(f"timed out waiting for {msg}")
        await pilot.pause(0.01)


async def start(app: FridayApp, pilot) -> None:
    await wait_for(lambda: app.startup_done, pilot, msg="startup_done")
    await pilot.pause(0.02)


def flat_log(app: FridayApp) -> str:
    return " ".join(strip.text.strip() for strip in app.chat_log.lines if strip.text.strip())


def rendered(widget) -> str:
    renderable = widget.render()
    return getattr(renderable, "plain", str(renderable))


def assert_inside(region, size, label: str = "region") -> None:
    assert region.x >= 0 and region.y >= 0, f"{label} {region} has negative origin"
    assert region.width > 0 and region.height > 0, f"{label} {region} is empty"
    assert region.right <= size.width, f"{label} {region} overflows width {size.width}"
    assert region.bottom <= size.height, f"{label} {region} overflows height {size.height}"


async def submit(app: FridayApp, pilot, text: str) -> None:
    app.input.focus()
    await pilot.pause(0.01)
    app.input.value = text
    await pilot.press("enter")
    await pilot.pause(0.02)


def write_tool(bindir: Path, name: str, body: str = "exit 0\n") -> Path:
    bindir.mkdir(parents=True, exist_ok=True)
    script = bindir / name
    script.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    script.chmod(script.stat().st_mode | 0o111)
    return script


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ------------------------------------------------------------------ startup + wide
async def test_ui_wide_startup_command_only_layout_and_live_ram_chart(seeded, tool_free_path):
    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)

        # Fresh Start: no active history -> centered wordmark + composer, empty hidden log.
        assert app._fresh is True
        assert app.fresh_screen.display is True and app.active_screen.display is False
        assert flat_log(app) == ""
        logo = app.fresh_logo.render()
        assert "█" in logo.plain
        styles = " ".join(str(span.style) for span in logo.spans)
        assert "75,85,99" in styles or "91,100,114" in styles
        assert "255,255,255" in styles or "229,231,235" in styles
        assert "mock-1 Friday" in rendered(app.fresh_meta)
        assert "Build" in rendered(app.fresh_meta)
        assert "Ask anything" in str(app.fresh_prompt.placeholder)
        assert "shift+tab" in rendered(app.fresh_hints) and "ctrl+p" in rendered(app.fresh_hints)
        assert rendered(app.fresh_path)
        assert app.focused is app.fresh_prompt and app.input is app.fresh_prompt

        # command-only UI: no option buttons/grid/modals, only permission buttons
        assert len(app.query("#actions")) == 0
        assert len(app.query(".dialog")) == 0
        buttons = list(app.query(Button))
        assert {b.id for b in buttons} == {"perm-once", "perm-session", "perm-deny"}
        assert all(b.disabled for b in buttons)
        assert app.permission_panel.display is False
        assert app.fresh_hints.display is True

        # clean dark theme
        assert app.theme == "friday-dark"

        # Fresh Start is focused full-width: no side panel / side scroll.
        assert app._compact is False
        assert "wide" in app.body.classes
        assert "no-side" in app.body.classes
        assert app.side_panel.display is False
        assert app.fresh_screen.region.width == app.size.width
        # Expanded multi-line prompt box (min-height 3, auto-grows).
        assert app.fresh_prompt.region.height >= 3
        assert app.fresh_composer.region.height >= 5
        for widget, label in (
            (app.fresh_logo, "fresh logo"),
            (app.fresh_composer, "fresh composer"),
            (app.fresh_prompt, "fresh prompt"),
            (app.fresh_path, "fresh path"),
            (app.fresh_hints, "fresh hints"),
        ):
            assert_inside(widget.region, app.size, label)

        # First message leaves Fresh Start for the Active Conversation screen.
        await submit(app, pilot, "hello there")
        await wait_for(lambda: not app.busy and "FRIDAY:" in flat_log(app), pilot, msg="first chat")
        assert app._fresh is False
        assert app.fresh_screen.display is False and app.active_screen.display is True
        assert app.focused is app.prompt and app.input is app.prompt
        # Active Conversation at >=100 cols reveals the side panel + live RAM chart.
        assert app.side_panel.display is True and app.ram_chart.display is True
        assert "no-side" not in app.body.classes
        assert app.fresh_screen.region.right <= app.side_panel.region.x
        chart_text = rendered(app.ram_chart)
        assert "RAM" in chart_text
        info = app.runtime.telemetry.info
        if info.ram_total_mb is not None:
            assert app.ram_chart.samples, "RAM chart should have a live sample"
            assert "GB" in chart_text and ("█" in chart_text or "░" in chart_text)
        log = flat_log(app)

        # Screen 2 clean startup digest: no wall of text; details stay on demand.
        assert "FRIDAY ready" in log
        assert "What FRIDAY can really do" not in log
        assert "Dependency Check" in log
        assert "Working (" in log and "Not Working (" in log
        assert "Daily Brief:" in log
        assert log.find("Dependency Check") < log.find("Daily Brief:")
        assert "notes/robotics.md" in log and "charge the battery" in log
        assert app.deps_report is not None and app.deps_report.ok is True
        assert app.deps_report.find("llama-server").ok is False

        # /capabilities shows the compact clean feature list inline.
        await submit(app, pilot, "/capabilities")
        await wait_for(lambda: "What FRIDAY can really do" in flat_log(app), pilot, msg="/capabilities")
        cap = flat_log(app)
        assert "1. Chat with memory" in cap and "2. Live web" in cap
        assert "Games vs AI" in cap and "/games" in cap
        assert "Not available on this device right now (reported in /deps)" in cap
        assert "Honest caveat:" in cap and "Important security note" in cap
        # /deps shows the detailed working/not-working lists inline.
        await submit(app, pilot, "/deps")
        await wait_for(lambda: "✓ python" in flat_log(app), pilot, msg="/deps details")
        assert "✗ llama-server" in flat_log(app)

        # Screen 2 chrome: header + metrics + composer/footer with block cursor styling
        assert rendered(app.conversation_header) == "FRIDAY Termux assistant build +"
        metrics = rendered(app.runtime_metrics)
        assert "Build" in metrics and "mock-1" in metrics and "tok/s" in metrics
        assert rendered(app.composer_footer) == "Build · mock-1 Friday"
        assert app.composer_footer.display is True
        assert app.cmd_suggestions.display is False

        # side device panel
        details = rendered(app.device_details)
        for expected in (
            "OS:",
            "RAM:",
            "Storage:",
            "Provider:",
            "Mock · mock-1",
            "Persona:",
            "Voice:",
            "Camera:",
            "Caps:",
            "DB:",
            "data/friday.sqlite",
            "local OK",
            "Knowledge:",
            "data.for.llm/",
            "Sandbox:",
            "workspace/",
            "Models:",
            "llm.local/",
            "Bots:",
            "bots/",
            "Queue:",
            "0 pending approval",
        ):
            assert expected in details, expected

        assert app.chat_log.region.right <= app.side_panel.region.x
        for widget, label in (
            (app.conversation_header, "header"),
            (app.chat_log, "chat"),
            (app.runtime_metrics, "metrics"),
            (app.composer, "composer"),
            (app.prompt, "prompt"),
            (app.composer_footer, "footer"),
            (app.side_panel, "side panel"),
            (app.ram_chart, "ram chart"),
        ):
            assert_inside(widget.region, app.size, label)
        assert app.prompt.region.height >= 3
        assert app.input.disabled is False


# ------------------------------------------------------------------ chat + command options
async def test_ui_command_driven_chat_settings_and_theme(seeded, tool_free_path, monkeypatch):
    monkeypatch.setenv("FRIDAY_MOCK", "1")  # keep the offline mock provider selectable after hot-swap
    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        session_id = app.session_id

        # /help and /capabilities explain everything inline, no modal menus
        await submit(app, pilot, "/help")
        await wait_for(lambda: "Slash commands" in flat_log(app), pilot, msg="/help")
        log = flat_log(app)
        for expected in ("/new", "/models", "/restart", "/dir", "/history", "/web", "/bots", "/bot"):
            assert expected in log
        await submit(app, pilot, "/capabilities")
        await wait_for(lambda: "What FRIDAY can really do" in flat_log(app), pilot, msg="/capabilities")
        log = flat_log(app)
        assert "Live web" in log and "Reusable bots" in log and "Permission Queue" in log
        assert len(app.query(".dialog")) == 0 and len(app.query("#actions")) == 0

        # plain chat + tool call round trip
        await submit(app, pilot, "list workspace")
        await wait_for(
            lambda: not app.busy and "workspace listing" in app.last_assistant_text,
            pilot,
            msg="list workspace turn",
        )
        log = flat_log(app)
        assert "You: list workspace" in log and "tool → workspace_list" in log
        assert "README.md" in app.last_assistant_text

        # /settings lists current options inline; /set persists to data/config.json
        await submit(app, pilot, "/settings")
        await wait_for(lambda: "Settings (saved in data/config.json)" in flat_log(app), pilot, msg="/settings")
        await submit(app, pilot, "/set temperature 0.7")
        await wait_for(lambda: "Setting → temperature = 0.7" in flat_log(app), pilot, msg="/set temp")
        saved = json.loads((seeded.data_dir / "config.json").read_text(encoding="utf-8"))
        assert saved["caps"]["temperature"] == 0.7 and app.cfg["caps"]["temperature"] == 0.7
        await submit(app, pilot, "/set context 2048")
        await wait_for(lambda: "Setting → context = 2048" in flat_log(app), pilot, msg="/set context")
        await submit(app, pilot, "/set bogus 1")
        await wait_for(lambda: "Unknown setting 'bogus'" in flat_log(app), pilot, msg="/set invalid")
        await submit(app, pilot, "/set temperature nope")
        await wait_for(lambda: "Invalid value for temperature" in flat_log(app), pilot, msg="/set bad value")

        # /theme lists themes and switches without a modal, persisted
        await submit(app, pilot, "/theme")
        await wait_for(lambda: "Themes (switch with /theme" in flat_log(app), pilot, msg="/theme list")
        await submit(app, pilot, "/theme monokai")
        await wait_for(lambda: "Theme → monokai" in flat_log(app), pilot, msg="/theme monokai")
        assert app.theme == "monokai"
        saved = json.loads((seeded.data_dir / "config.json").read_text(encoding="utf-8"))
        assert saved["ui"]["theme"] == "monokai"
        await submit(app, pilot, "/theme nosuchtheme")
        await wait_for(lambda: "Unknown theme 'nosuchtheme'" in flat_log(app), pilot, msg="/theme invalid")

        # /model + /persona hot-swap inline (no restart, same session)
        await submit(app, pilot, "/model")
        await wait_for(lambda: "Providers & models" in flat_log(app), pilot, msg="/model list")
        assert "Grok" in flat_log(app)
        await submit(app, pilot, "/model grok grok-3-mini-custom")
        await wait_for(lambda: "Model → Grok / grok-3-mini-custom" in flat_log(app), pilot, msg="/model grok")
        assert app.cfg["active"]["provider"] == "grok"
        assert app.cfg["providers"]["grok"]["model"] == "grok-3-mini-custom"
        assert "grok-3-mini-custom" in rendered(app.composer_footer)
        assert "grok-3-mini-custom" in rendered(app.runtime_metrics)
        assert "Grok · grok-3-mini-custom" in rendered(app.device_details)
        await submit(app, pilot, "/model mock mock-1")
        await wait_for(lambda: app.cfg["active"]["provider"] == "mock", pilot, msg="/model mock")
        await submit(app, pilot, "/persona coder")
        await wait_for(lambda: "Persona → Coder" in flat_log(app), pilot, msg="/persona coder")
        assert "Coder" in rendered(app.device_details)
        await submit(app, pilot, "persona check")
        await wait_for(
            lambda: not app.busy and "Coder" in app.last_assistant_text,
            pilot,
            msg="coder persona reply",
        )
        assert "[mock-1 · Coder]" in app.last_assistant_text
        assert app.session_id == session_id

        # friendly errors for bad commands / invalid options
        await submit(app, pilot, "/persona nonsense")
        await wait_for(lambda: "Unknown persona" in flat_log(app), pilot, msg="unknown persona")
        await submit(app, pilot, "/model nope")
        await wait_for(lambda: "Unknown/unavailable provider" in flat_log(app), pilot, msg="unknown provider")
        await submit(app, pilot, "/bogus")
        await wait_for(lambda: "Unknown command /bogus" in flat_log(app), pilot, msg="unknown command")
        await submit(app, pilot, "/")
        await wait_for(lambda: "Empty command" in flat_log(app), pilot, msg="empty command")

        # Ctrl+L clears view only, keeps SQLite history and session
        lines_before = len(app.chat_log.lines)
        msg_count = app.db.stats()["messages"]
        await pilot.press("ctrl+l")
        await wait_for(lambda: "Chat view cleared" in flat_log(app), pilot, msg="clear view")
        assert len(app.chat_log.lines) < lines_before
        assert "list workspace" not in flat_log(app)
        assert app.db.stats()["messages"] == msg_count


# ------------------------------------------------------------------ history/new/dir/tools
async def test_ui_new_history_dir_inline_deps_and_tools(seeded, tool_free_path):
    write_tool(tool_free_path, "curl")
    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        first_session = app.session_id

        # /deps is inline (no Deps modal)
        await submit(app, pilot, "/deps")
        await wait_for(lambda: flat_log(app).count("Dependency Check") >= 2, pilot, msg="/deps")
        assert len(app.query(".dialog")) == 0

        # /stats, /scan, /brief refresh inline
        before_briefs = flat_log(app).count("Daily Brief:")
        await submit(app, pilot, "/brief")
        await wait_for(lambda: flat_log(app).count("Daily Brief:") > before_briefs, pilot, msg="/brief")
        fresh = seeded.data_for_llm / "generated" / "fresh.md"
        fresh.write_text("# Fresh Note\n\nFRIDAY inline scan marker.\n", encoding="utf-8")
        await submit(app, pilot, "/scan")
        await wait_for(lambda: "Knowledge scan:" in flat_log(app), pilot, msg="/scan")
        assert "generated/fresh.md" in flat_log(app)
        await submit(app, pilot, "/stats")
        await wait_for(lambda: "Stats refreshed." in flat_log(app), pilot, msg="/stats")

        # /remember, /search, /dir and /workspace reach FRIDAY's own workspace
        await submit(app, pilot, "/remember user prefers green tea")
        await wait_for(lambda: "Remembered (longterm)" in flat_log(app), pilot, msg="/remember")
        assert "green tea" in app.db.recent_memories(limit=5, kinds=("longterm",))[0]["content"]
        await submit(app, pilot, "/search robotics")
        await wait_for(lambda: "Knowledge search: robotics" in flat_log(app), pilot, msg="/search")
        assert "data.for.llm/notes/robotics.md" in flat_log(app)
        (seeded.workspace / "slash-marker.txt").write_text("hello", encoding="utf-8")
        await submit(app, pilot, "/dir")
        await wait_for(lambda: "FRIDAY workspace ·" in flat_log(app), pilot, msg="/dir")
        log = flat_log(app)
        assert str(seeded.workspace.resolve()) in "".join(log.split())
        assert "full read/write/delete control" in log
        assert "README.md" in log and "slash-marker.txt" in log
        await submit(app, pilot, "/workspace")
        await wait_for(lambda: flat_log(app).count("FRIDAY workspace ·") >= 2, pilot, msg="/workspace")
        await submit(app, pilot, "/dir ../outside")
        await wait_for(lambda: "path is outside workspace/" in flat_log(app), pilot, msg="/dir escape")
        # still no option panels or buttons besides permissions
        assert len(app.query("#actions")) == 0
        assert {b.id for b in app.query(Button)} == {"perm-once", "perm-session", "perm-deny"}

        # restricted python and usage errors
        await submit(app, pilot, "/python print(6*7)")
        await wait_for(lambda: "Restricted Python" in flat_log(app) and "42" in flat_log(app), pilot, msg="/python")
        await submit(app, pilot, "/python")
        await wait_for(lambda: "Usage: /python <code>" in flat_log(app), pilot, msg="/python usage")
        await submit(app, pilot, "/search")
        await wait_for(lambda: "Usage: /search <query>" in flat_log(app), pilot, msg="/search usage")
        await submit(app, pilot, "/remember")
        await wait_for(lambda: "Usage: /remember <text>" in flat_log(app), pilot, msg="/remember usage")

        # voice/camera slash commands with missing backends -> actionable, non-fatal
        await submit(app, pilot, "/mute")
        await wait_for(lambda: "Voice is already muted." in flat_log(app), pilot, msg="/mute already")
        await submit(app, pilot, "/unmute")
        await wait_for(lambda: "Voice unmuted" in flat_log(app), pilot, msg="/unmute")
        await submit(app, pilot, "/unmute")
        await wait_for(lambda: "Voice is already on." in flat_log(app), pilot, msg="/unmute already")
        await submit(app, pilot, "/speak")
        await wait_for(lambda: "Nothing to speak yet." in flat_log(app), pilot, msg="/speak empty")
        await submit(app, pilot, "/listen")
        await wait_for(lambda: "STT unavailable" in flat_log(app), pilot, msg="/listen")
        await submit(app, pilot, "/cam")
        await wait_for(lambda: "Camera unavailable" in flat_log(app), pilot, msg="/cam")
        await submit(app, pilot, "/mute")
        await wait_for(lambda: "Voice muted" in flat_log(app), pilot, msg="/mute")

        # /new starts a fresh session; /history lists sessions and resumes by id
        await submit(app, pilot, "my blue robot is called Bolt")
        await wait_for(
            lambda: not app.busy and "blue robot is called Bolt" in flat_log(app),
            pilot,
            msg="anchor chat",
        )
        await submit(app, pilot, "/new")
        await wait_for(
            lambda: app._fresh and app.fresh_screen.display and not app.active_screen.display,
            pilot,
            msg="/new returns to Fresh Start",
        )
        assert app.session_id != first_session
        assert flat_log(app) == ""
        assert "blue robot is called Bolt" not in flat_log(app)
        assert app.focused is app.fresh_prompt and app.input is app.fresh_prompt
        await submit(app, pilot, "/history")
        await wait_for(lambda: "Chat history" in flat_log(app), pilot, msg="/history")
        log = flat_log(app)
        assert first_session in log and "my blue robot is called Bolt" in log
        await submit(app, pilot, f"/history {first_session}")
        await wait_for(lambda: f"Resumed session {first_session}" in flat_log(app), pilot, msg="/history resume")
        assert app.session_id == first_session
        assert "my blue robot is called Bolt" in flat_log(app)
        await submit(app, pilot, "/history bogus-id")
        await wait_for(lambda: "Unknown history entry 'bogus-id'" in flat_log(app), pilot, msg="bad history")


# ------------------------------------------------------------------ permission queue (wide)
async def test_ui_permission_queue_buttons_keys_and_audit(seeded, tool_free_path):
    write_tool(tool_free_path, "curl")
    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        session_id = app.session_id
        assert app.permission_panel.display is False

        # --- approve once with Up/Down + Enter
        await submit(app, pilot, "run shell: echo ui-once")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="shell permission request")
        assert app._perm_active is True
        assert app.input.disabled is True
        assert app.permission_panel.display is True
        preview = rendered(app.permission_preview)
        assert "Action: RUN_SHELL -> echo ui-once" in preview
        assert "cwd: workspace/" in preview
        assert str(app.perm_buttons[1].label) == "Always Allow for Session"
        assert_inside(app.permission_panel.region, app.size, "permission panel")
        for button in app.perm_buttons:
            assert_inside(button.region, app.size, f"wide perm {button.id}")
        assert all(not b.disabled for b in app.perm_buttons)
        assert app.focused is app.perm_buttons[0]
        await pilot.press("down")
        await wait_for(lambda: app.focused is app.perm_buttons[1], pilot, msg="perm session focus")
        await pilot.press("down")
        await wait_for(lambda: app.focused is app.perm_buttons[2], pilot, msg="perm deny focus")
        await pilot.press("up")
        await wait_for(lambda: app.focused is app.perm_buttons[1], pilot, msg="perm session focus again")
        await pilot.press("up")
        await wait_for(lambda: app.focused is app.perm_buttons[0], pilot, msg="perm once focus again")
        await pilot.press("enter")
        await wait_for(
            lambda: not app.busy and "ui-once" in app.last_assistant_text,
            pilot,
            msg="approved once turn",
        )
        assert "exit code: 0" in app.last_assistant_text
        audit = app.db.recent_audit(5)
        assert audit[0]["action"] == "RUN_SHELL" and audit[0]["target"] == "echo ui-once"
        assert audit[0]["decision"] == "approved_once" and audit[0]["session_id"] == session_id
        assert app.input.disabled is False and app.focused is app.input
        await wait_for(lambda: app.permission_panel.display is False, pilot, msg="permission panel hidden")

        # --- deny via clicking the Deny button
        await submit(app, pilot, "run shell: echo ui-deny")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="deny request")
        assert app.queue.pending[0].target == "echo ui-deny"
        await pilot.click("#perm-deny")
        await wait_for(
            lambda: not app.busy and "Denied" in app.last_assistant_text,
            pilot,
            msg="denied turn",
        )
        audit = app.db.recent_audit(5)
        assert audit[0]["target"] == "echo ui-deny" and audit[0]["decision"] == "denied"
        assert app.input.disabled is False and app.focused is app.input

        # --- Always Allow for Session: second identical request auto-allowed
        await submit(app, pilot, "run shell: echo ui-session")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="session request")
        await pilot.click("#perm-session")
        await wait_for(
            lambda: not app.busy and "ui-session" in app.last_assistant_text,
            pilot,
            msg="session-approved turn",
        )
        audit = app.db.recent_audit(5)
        assert audit[0]["target"] == "echo ui-session" and audit[0]["decision"] == "approved_session"
        assert ("RUN_SHELL", "echo ui-session") in app.queue.session_allows
        history_before = len(app.queue.history)
        await submit(app, pilot, "run shell: echo ui-session")
        await wait_for(
            lambda: len(app.queue.history) > history_before
            and app.queue.history[-1] == ("RUN_SHELL", "echo ui-session", "auto_session"),
            pilot,
            msg="auto-session history",
        )
        await wait_for(lambda: not app.busy and not app.queue.pending, pilot, msg="auto-session complete")
        assert app.db.recent_audit(1)[0]["decision"] == "auto_session"
        assert app.queue.pending == []

        # --- /shell, /open, /download slash commands use the same queue
        await submit(app, pilot, "/shell echo slash-ok")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="/shell request")
        assert app.queue.pending[0].action == "RUN_SHELL" and app.queue.pending[0].target == "echo slash-ok"
        assert app.focused is app.perm_buttons[0]
        await pilot.press("enter")
        await wait_for(
            lambda: "$ echo slash-ok" in flat_log(app) and "exit code: 0" in flat_log(app),
            pilot,
            msg="/shell output",
        )
        await wait_for(lambda: not app.input.disabled, pilot, msg="prompt re-enabled after /shell")
        assert any(
            a["target"] == "echo slash-ok" and a["decision"] == "approved_once"
            for a in app.db.recent_audit(5)
        )
        assert app.focused is app.input

        await submit(app, pilot, "/open https://example.com/ui-check")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="/open request")
        req = app.queue.pending[0]
        assert req.action == "OPEN_URL" and req.target == "https://example.com/ui-check"
        assert "https://example.com/ui-check" in rendered(app.permission_preview)
        await pilot.click("#perm-deny")
        await wait_for(lambda: "link was not opened" in flat_log(app), pilot, msg="/open denied")
        await wait_for(lambda: not app.input.disabled, pilot, msg="prompt enabled after /open deny")

        await submit(app, pilot, "/download https://example.com/ui.bin")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="/download request")
        req = app.queue.pending[0]
        assert req.action == "DOWNLOAD" and req.target == "https://example.com/ui.bin"
        assert "https://example.com/ui.bin" in rendered(app.permission_preview)
        await pilot.click("#perm-deny")
        await wait_for(lambda: "download was not started" in flat_log(app), pilot, msg="/download denied")
        await wait_for(lambda: not app.input.disabled, pilot, msg="prompt enabled after /download deny")
        audit = app.db.recent_audit(10)
        assert any(
            a["action"] == "OPEN_URL" and a["decision"] == "denied" for a in audit
        ) and any(a["action"] == "DOWNLOAD" and a["decision"] == "denied" for a in audit)
        assert app.session_id == session_id

        # usage hints
        await submit(app, pilot, "/shell")
        await wait_for(lambda: "Usage: /shell <command>" in flat_log(app), pilot, msg="/shell usage")
        await submit(app, pilot, "/open")
        await wait_for(lambda: "Usage: /open <url>" in flat_log(app), pilot, msg="/open usage")
        await submit(app, pilot, "/download")
        await wait_for(lambda: "Usage: /download <url>" in flat_log(app), pilot, msg="/download usage")


# ------------------------------------------------------------------ compact 50x24
async def test_ui_compact_50x24_hides_side_panel_and_permission_flow(seeded, tool_free_path):
    app = make_app(seeded)
    async with app.run_test(size=(50, 24)) as pilot:
        await start(app, pilot)

        assert app._compact is True
        assert "compact" in app.body.classes
        assert app.side_panel.display is False
        assert app.fresh_hints.display is True
        assert len(app.query("#actions")) == 0
        assert {b.id for b in app.query(Button)} == {"perm-once", "perm-session", "perm-deny"}
        assert all(b.disabled for b in app.query(Button))
        assert app.permission_panel.display is False
        for widget, label in (
            (app.fresh_logo, "fresh logo compact"),
            (app.fresh_composer, "fresh composer compact"),
            (app.fresh_prompt, "fresh prompt compact"),
            (app.fresh_path, "fresh path compact"),
            (app.fresh_hints, "fresh hints compact"),
        ):
            assert_inside(widget.region, app.size, label)
        assert "commands" in rendered(app.fresh_hints)

        # compact permission: label shortened, keyboard Deny, fits inside
        await submit(app, pilot, "run shell: echo compact-once")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="compact permission")
        assert app.active_screen.display is True and app._fresh is False
        for widget, label in (
            (app.chat_log, "chat compact"),
            (app.runtime_metrics, "metrics compact"),
            (app.composer, "composer compact"),
            (app.prompt, "prompt compact"),
        ):
            assert_inside(widget.region, app.size, label)
        assert app.chat_log.region.height >= 1
        log = flat_log(app)
        assert "Working (" in log and "Not Working (" in log and "Daily Brief:" in log
        assert app.permission_panel.display is True
        assert str(app.perm_buttons[1].label) == "Always Allow"
        preview = rendered(app.permission_preview)
        assert "Action: RUN_SHELL -> echo compact-once" in preview
        assert "↑/↓ choose · Enter confirm" in preview
        assert all(not b.disabled for b in app.perm_buttons)
        for button in app.perm_buttons:
            assert_inside(button.region, app.size, f"compact {button.id}")
        assert app.focused is app.perm_buttons[0]
        await pilot.click("#perm-once")
        await wait_for(
            lambda: not app.busy and "compact-once" in app.last_assistant_text,
            pilot,
            msg="compact once reply",
        )
        await wait_for(lambda: app.permission_panel.display is False, pilot, msg="compact panel hidden")
        assert app.focused is app.input and app.input.disabled is False
        audit = app.db.recent_audit(5)
        assert audit[0]["target"] == "echo compact-once" and audit[0]["decision"] == "approved_once"
        assert app.chat_log.region.height >= 1

        await submit(app, pilot, "run shell: echo compact-deny")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="compact deny request")
        assert app.focused is app.perm_buttons[0]
        await pilot.press("down")
        await wait_for(lambda: app.focused is app.perm_buttons[1], pilot, msg="compact session focus")
        await pilot.press("down")
        await wait_for(lambda: app.focused is app.perm_buttons[2], pilot, msg="compact deny focus")
        await pilot.press("enter")
        await wait_for(
            lambda: not app.busy and "Denied" in app.last_assistant_text,
            pilot,
            msg="compact deny reply",
        )
        await wait_for(lambda: app.permission_panel.display is False, pilot, msg="compact panel hidden again")
        assert app.db.recent_audit(5)[0]["decision"] == "denied"

        # commands still work without any side panel or option buttons
        await submit(app, pilot, "/deps")
        await wait_for(lambda: flat_log(app).count("Dependency Check") >= 2, pilot, msg="compact /deps")
        await submit(app, pilot, "/web")
        await wait_for(lambda: "Usage: /web <query>" in flat_log(app), pilot, msg="compact /web usage")


# ------------------------------------------------------------------ compact 40x24
async def test_ui_compact_40x24_fits_and_narrow_permission_buttons(paths, tool_free_path):
    app = make_app(paths)
    async with app.run_test(size=(40, 24)) as pilot:
        await start(app, pilot)

        assert app._compact is True
        assert app.side_panel.display is False
        assert app.fresh_hints.display is True
        for widget, label in (
            (app.fresh_logo, "narrow logo"),
            (app.fresh_composer, "narrow composer"),
            (app.fresh_prompt, "narrow prompt"),
            (app.fresh_path, "narrow path"),
            (app.fresh_hints, "narrow hints"),
        ):
            assert_inside(widget.region, app.size, label)
        assert "ctrl+p" in rendered(app.fresh_hints)

        await submit(app, pilot, "run shell: echo narrow-ok")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="narrow permission")
        assert "narrow" in app.perm_buttons_bar.classes
        assert app.permission_panel.display is True
        for button in app.perm_buttons:
            assert_inside(button.region, app.size, f"narrow {button.id}")
        assert app.perm_buttons[-1].region.right <= app.size.width
        assert app.chat_log.region.height >= 1
        for widget, label in (
            (app.conversation_header, "narrow header"),
            (app.chat_log, "narrow chat"),
            (app.runtime_metrics, "narrow metrics"),
            (app.composer, "narrow composer active"),
            (app.prompt, "narrow prompt active"),
        ):
            assert_inside(widget.region, app.size, label)
        await pilot.click("#perm-deny")
        await wait_for(
            lambda: not app.busy and "Denied" in app.last_assistant_text,
            pilot,
            msg="narrow deny reply",
        )
        await wait_for(lambda: app.permission_panel.display is False, pilot, msg="narrow panel hidden")
        assert app.focused is app.input and app.input.disabled is False
        assert app.db.recent_audit(1)[0]["decision"] == "denied"


# ------------------------------------------------------------------ live resize
async def test_ui_resize_toggles_side_panel_and_ram_chart(paths, tool_free_path):
    app = make_app(paths)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        # Fresh Start has no side panel at any width.
        assert app._compact is False
        assert app.side_panel.display is False
        assert app.fresh_hints.display is True
        assert "shift+tab" in rendered(app.fresh_hints)

        await pilot.resize_terminal(80, 30)
        await wait_for(lambda: app._compact and app.size.width == 80, pilot, msg="resize 80")
        await pilot.pause(0.05)
        assert app.side_panel.display is False
        for widget, label in (
            (app.fresh_logo, "fresh logo 80"),
            (app.fresh_composer, "fresh composer 80"),
            (app.fresh_prompt, "fresh prompt 80"),
            (app.fresh_path, "fresh path 80"),
            (app.fresh_hints, "fresh hints 80"),
        ):
            assert_inside(widget.region, app.size, label)

        await pilot.resize_terminal(50, 24)
        await wait_for(lambda: app.size.width == 50, pilot, msg="resize 50")
        await pilot.pause(0.05)
        assert app.side_panel.display is False
        assert_inside(app.fresh_composer.region, app.size, "fresh composer 50")
        assert_inside(app.fresh_prompt.region, app.size, "fresh prompt 50")

        await pilot.resize_terminal(190, 40)
        await wait_for(lambda: not app._compact and app.size.width == 190, pilot, msg="resize 190")
        await pilot.pause(0.05)
        assert app.side_panel.display is False and app.fresh_hints.display is True
        assert app.fresh_screen.region.width == app.size.width
        for widget, label in (
            (app.fresh_logo, "logo 190"),
            (app.fresh_composer, "composer 190"),
            (app.fresh_path, "path 190"),
            (app.fresh_hints, "hints 190"),
        ):
            assert_inside(widget.region, app.size, label)

        # Exactly at compact_width (100): Fresh Start is still full-width.
        await pilot.resize_terminal(100, 30)
        await wait_for(lambda: app.size.width == 100 and not app._compact, pilot, msg="resize 100")
        await pilot.pause(0.05)
        assert app.side_panel.display is False

        # Becoming Active at >=100 shows the side panel + live RAM chart.
        await submit(app, pilot, "/help")
        await wait_for(lambda: "Slash commands" in flat_log(app), pilot, msg="active at 100")
        await pilot.pause(0.05)
        assert app.side_panel.display is True
        assert app.chat_log.region.right <= app.side_panel.region.x
        assert app.ram_chart.region.width > 0 and app.ram_chart.region.height > 0
        assert app.ram_chart.samples
        for widget, label in (
            (app.chat_log, "chat 100"),
            (app.runtime_metrics, "metrics 100"),
            (app.prompt, "prompt 100"),
            (app.side_panel, "side 100"),
            (app.ram_chart, "ram 100"),
        ):
            assert_inside(widget.region, app.size, label)

        # Resizing Active below compact_width hides it again; wide restores it.
        await pilot.resize_terminal(80, 30)
        await wait_for(lambda: app._compact and app.size.width == 80, pilot, msg="active resize 80")
        await pilot.pause(0.05)
        assert app.side_panel.display is False
        assert_inside(app.chat_log.region, app.size, "chat 80")
        await pilot.resize_terminal(190, 40)
        await wait_for(lambda: not app._compact and app.size.width == 190, pilot, msg="active resize 190")
        await pilot.pause(0.05)
        assert app.side_panel.display is True
        assert app.chat_log.region.right <= app.side_panel.region.x
        assert_inside(app.side_panel.region, app.size, "side 190")
        assert_inside(app.ram_chart.region, app.size, "ram 190")

        # /new returns to Fresh Start and hides the side panel again.
        await submit(app, pilot, "/new")
        await wait_for(lambda: app._fresh and app.fresh_screen.display, pilot, msg="/new at 190")
        await pilot.pause(0.05)
        assert app.side_panel.display is False
        assert app.fresh_screen.region.width == app.size.width


# ------------------------------------------------------------------ config failure resilience
async def test_ui_startup_survives_corrupt_config(paths, tool_free_path):
    config_path = paths.data_dir / "config.json"
    config_path.write_text("{not valid json", encoding="utf-8")
    app = make_app(paths)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        assert app._fresh is True and app.fresh_screen.display is True
        await submit(app, pilot, "/help")
        await wait_for(lambda: "Slash commands" in flat_log(app), pilot, msg="help after config error")
        log = flat_log(app)
        assert "could not read config.json" in log
        assert "Dependency Check" in log and "Working (" in log and "Daily Brief:" in log
        assert app.input.disabled is False and app.focused is app.input
        assert app._compact is False
        assert len(app.query("#actions")) == 0


# -------------------------------------------------- /home returns Fresh Start
async def test_ui_home_returns_fresh_start_no_option_screen(seeded, tool_free_path):
    app = make_app(seeded, {"ui": {"show_home": True}})
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        assert app._fresh is True and app.fresh_screen.display is True
        assert "█" in app.fresh_logo.render().plain
        assert flat_log(app) == ""
        assert len(app.query(".dialog")) == 0
        assert {b.id for b in app.query(Button)} == {"perm-once", "perm-session", "perm-deny"}
        assert app.focused is app.input is app.fresh_prompt

        await submit(app, pilot, "hello there")
        await wait_for(lambda: not app.busy and "FRIDAY:" in flat_log(app), pilot, msg="chat before /home")
        assert app._fresh is False and app.active_screen.display is True
        old_session = app.session_id
        old_messages = app.db.recent_messages(old_session, limit=10)
        assert old_messages
        await submit(app, pilot, "/home")
        await wait_for(
            lambda: app._fresh and app.fresh_screen.display and not app.active_screen.display,
            pilot,
            msg="/home returns Fresh Start",
        )
        # Every Fresh Start is a brand-new chat: new session, cleared view.
        assert app.focused is app.fresh_prompt
        assert app.session_id != old_session
        assert flat_log(app) == ""
        assert app.side_panel.display is False
        assert app.db.recent_messages(old_session, limit=10)  # old chat preserved in SQLite
        assert len(app.query(".dialog")) == 0


async def test_ui_fresh_start_fits_compact(seeded, tool_free_path):
    app = make_app(seeded, {"ui": {"show_home": True}})
    async with app.run_test(size=(40, 24)) as pilot:
        await start(app, pilot)
        assert app._compact is True and app.side_panel.display is False
        logo = app.fresh_logo.render().plain
        assert "█" in logo
        assert max(len(line) for line in logo.splitlines()) <= 38
        for widget, label in (
            (app.fresh_logo, "home compact logo"),
            (app.fresh_composer, "home compact composer"),
            (app.fresh_prompt, "home compact prompt"),
            (app.fresh_path, "home compact path"),
            (app.fresh_hints, "home compact hints"),
        ):
            assert_inside(widget.region, app.size, label)

def test_logo_fits_narrow_and_wide():
    for width, marker in ((120, "███████╗"), (50, " ___ ____ _____"), (34, "╔═╗")):
        text = friday_logo_text(width)
        assert text.spans and marker in text.plain
        for line in text.plain.splitlines():
            assert len(line) <= width - 2, (width, line)


# ------------------------------------------------------------------ TTS behaviour
async def test_ui_no_tts_error_spam_after_replies_when_tts_missing(seeded, tool_free_path):
    app = make_app(seeded, {"voice": {"muted": False}})
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        await submit(app, pilot, "hello there")
        await wait_for(lambda: "FRIDAY:" in flat_log(app), pilot, msg="mock reply")
        assert "TTS unavailable" not in flat_log(app)
        await submit(app, pilot, "/speak")
        await wait_for(lambda: "TTS unavailable" in flat_log(app), pilot, msg="manual TTS hint")


# ------------------------------------------------------------------ RAM chart widget
async def test_ram_chart_widget_bars_and_sparkline():
    from textual.app import App

    class ChartApp(App):
        def compose(self):
            yield RamChart(id="ram-chart")

    chart_app = ChartApp()
    async with chart_app.run_test(size=(60, 20)) as pilot:
        await pilot.pause(0.05)
        chart = chart_app.query_one("#ram-chart", RamChart)
        assert "waiting" in rendered(chart) or "unavailable" in rendered(chart)
        chart.add_sample(42.4, 1736.0, 4096.0)
        text = rendered(chart)
        assert "RAM" in text and "1.7 / 4.0 GB" in text and "42%" in text
        assert "█" in text and "░" in text
        assert "\n" in text
        for pct in (10, 20, 30, 95, 70):
            chart.add_sample(pct, pct * 40.0, 4000.0)
        assert len(chart.samples) == 6
        for i in range(100):
            chart.add_sample(float(i % 100), 1000.0, 4000.0)
        assert len(chart.samples) == HISTORY_SAMPLES
        text = rendered(chart)
        assert any(ch in text for ch in "▁▂▃▄▅▆▇█")
        chart.add_sample(None, None, None)
        assert "unavailable" in rendered(chart)


# ------------------------------------------------------------------ web + bots commands
def _web_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.url.host == "html.duckduckgo.com":
            html = (
                '<html><body>'
                '<a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fnews">'
                'FRIDAY <b>live</b> test title</a>'
                '<a class="result__snippet" href="https://example.com/news">Snippet about the live web result.</a>'
                '<a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Ftwo">'
                'Second result</a>'
                '<div class="result__snippet">Second snippet text.</div>'
                '</body></html>'
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        if request.url.host == "en.wikipedia.org":
            return httpx.Response(
                200,
                json={"query": {"search": [{"title": "FRIDAY", "snippet": "A <b>day</b> of the week."}]}},
            )
        if request.url.host == "example.com" and request.url.path == "/page":
            html = (
                "<html><head><title>Example Page</title><style>.x{color:red}</style>"
                "<script>evil()</script></head><body><h1>Hello web</h1>"
                "<p>Readable paragraph &amp; more text.</p></body></html>"
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        return httpx.Response(404, text="missing")
    return httpx.MockTransport(handler)


async def test_ui_slash_web_fetch_and_bots_commands(seeded, tool_free_path):
    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        web = WebClient(app.cfg, transport=_web_transport())
        app.runtime.web = web
        app.tools.web = web

        # /web live search
        await submit(app, pilot, "/web FRIDAY test")
        await wait_for(lambda: "Live web search: FRIDAY test" in flat_log(app), pilot, msg="/web")
        log = flat_log(app)
        assert "FRIDAY live test title" in log
        assert "https://example.com/news" in log
        assert "Snippet about the live web result." in log

        # /fetch readable page text; scripts/styles stripped
        await submit(app, pilot, "/fetch https://example.com/page")
        await wait_for(lambda: "Fetch: https://example.com/page" in flat_log(app), pilot, msg="/fetch")
        log = flat_log(app)
        assert "Example Page" in log and "Hello web" in log and "Readable paragraph & more text." in log
        assert "evil()" not in log and "color:red" not in log
        await submit(app, pilot, "/fetch http://127.0.0.1/private")
        await wait_for(
            lambda: "Only public" in flat_log(app) or "Refusing" in flat_log(app),
            pilot,
            msg="/fetch private rejected",
        )
        await submit(app, pilot, "/fetch")
        await wait_for(lambda: "Usage: /fetch <url>" in flat_log(app), pilot, msg="/fetch usage")
        await submit(app, pilot, "/web")
        await wait_for(lambda: "Usage: /web <query>" in flat_log(app), pilot, msg="/web usage")

        # /bots empty + create classic
        await submit(app, pilot, "/bots")
        await wait_for(lambda: "No bots yet" in flat_log(app), pilot, msg="/bots empty")
        await submit(app, pilot, "/bot new classic helper :: Be a concise Python tutor.")
        await wait_for(lambda: "Created classic bot 'helper'" in flat_log(app), pilot, msg="/bot new classic")
        path = seeded.bots_classic / "helper.json"
        assert path.is_file()
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["type"] == "classic" and data["instructions"] == "Be a concise Python tutor."
        await submit(app, pilot, "/bots classic")
        await wait_for(lambda: "Bots in bots/ (1)" in flat_log(app), pilot, msg="/bots classic")
        assert "helper" in flat_log(app)
        await submit(app, pilot, "/bot show helper")
        await wait_for(
            lambda: flat_log(app).count("classic bot: helper") >= 1,
            pilot,
            msg="/bot show",
        )
        assert "Be a concise Python tutor." in flat_log(app)

        # /bot run classic
        await submit(app, pilot, "/bot run helper explain loops")
        await wait_for(
            lambda: not app.busy and "classic bot: helper" in flat_log(app),
            pilot,
            msg="/bot run classic",
        )
        assert "[bot:helper] explain loops" in flat_log(app)
        assert "explain loops" in app.last_assistant_text

        # /bot new automation with schedule, list both, reschedule to manual, run
        await submit(app, pilot, "/bot new automation ticker every 30 :: Summarize workspace items.")
        await wait_for(lambda: "Created automation bot 'ticker'" in flat_log(app), pilot, msg="/bot new automation")
        auto_path = seeded.bots_automation / "ticker.json"
        assert auto_path.is_file()
        auto = json.loads(auto_path.read_text(encoding="utf-8"))
        assert auto["schedule_minutes"] == 30 and auto["next_run_at"]
        await submit(app, pilot, "/bots")
        await wait_for(lambda: "Bots in bots/ (2)" in flat_log(app), pilot, msg="/bots both")
        log = flat_log(app)
        assert "helper" in log and "ticker" in log

        await submit(app, pilot, "/bot schedule ticker 0")
        await wait_for(lambda: "Bot 'ticker' schedule → manual (not scheduled)" in flat_log(app), pilot, msg="schedule 0")
        auto = json.loads(auto_path.read_text(encoding="utf-8"))
        assert auto["schedule_minutes"] == 0 and auto["next_run_at"] == ""
        await submit(app, pilot, "/bot run ticker")
        await wait_for(
            lambda: not app.busy and "automation bot: ticker" in flat_log(app),
            pilot,
            msg="/bot run automation",
        )
        assert "[automation:ticker]" in flat_log(app)
        auto = json.loads(auto_path.read_text(encoding="utf-8"))
        assert auto["last_run_at"]

        # errors and delete
        await submit(app, pilot, "/bot new wrong name :: nope")
        await wait_for(lambda: "Usage: /bot new" in flat_log(app), pilot, msg="/bot new usage")
        await submit(app, pilot, "/bot run missing")
        await wait_for(lambda: "Bot 'missing' was not found" in flat_log(app), pilot, msg="/bot missing")
        await submit(app, pilot, "/bot delete helper")
        await wait_for(lambda: "Deleted classic bot 'helper'" in flat_log(app), pilot, msg="/bot delete")
        assert not path.exists()
        await submit(app, pilot, "/bot delete helper")
        await wait_for(lambda: "Bot 'helper' was not found" in flat_log(app), pilot, msg="/bot delete missing")


# ------------------------------------------------------------------ automation bots
async def test_ui_due_automation_bot_runs_and_reschedules(seeded, tool_free_path):
    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        bot = app.bots.create("automation", "due-check", "Summarize workspace progress.", schedule_minutes=60)
        bot.next_run_at = "2000-01-01T00:00:00+00:00"
        app.bots.save(bot)
        assert [b.name for b in app.bots.due()] == ["due-check"]

        ran = await app._run_due_bots()
        assert ran == 1
        await pilot.pause(0.05)
        assert app._fresh is False and app.active_screen.display is True
        log = flat_log(app)
        assert "[automation:due-check]" in log
        assert "automation bot: due-check" in log
        saved = json.loads((seeded.bots_automation / "due-check.json").read_text(encoding="utf-8"))
        assert saved["last_run_at"]
        next_run = datetime.fromisoformat(saved["next_run_at"])
        assert next_run > datetime.now(timezone.utc)
        assert app.bots.due() == []
        assert await app._run_due_bots() == 0


# ------------------------------------------------------------------ local server control
async def test_ui_models_list_switch_and_restart_local_server(seeded, tmp_path, monkeypatch):
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    server = bindir / "llama-server"
    server.write_text(FAKE_SERVER.format(python=sys.executable), encoding="utf-8")
    server.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.setenv("PREFIX", "/usr")
    monkeypatch.delenv("TERMUX_VERSION", raising=False)

    (seeded.llm_local / "tiny-a.gguf").write_bytes(b"GGUF" + b"\0" * 64)
    (seeded.llm_local / "tiny-b.gguf").write_bytes(b"GGUF" + b"\0" * 64)
    port = free_port()
    overrides = {
        "active": {"provider": "mock", "persona": "friday"},
        "_mock_delay": 0.0,
        "low_ram": {"enabled": False},
        "deps": {"endpoint_timeout": 0.05},
        "voice": {"muted": True},
        "ui": {"show_home": False},
        "gguf": {"server_bin": "llama-server", "host": "127.0.0.1", "port": port, "auto_start": True},
        "providers": {"gguf": {"base_url": f"http://127.0.0.1:{port}/v1", "model": "auto"}},
    }
    app = FridayApp(root=str(seeded.root), config_overrides=overrides)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)

        await submit(app, pilot, "/models")
        await wait_for(lambda: "Local GGUF models in llm.local/" in flat_log(app), pilot, msg="/models")
        log = flat_log(app)
        assert "tiny-a.gguf" in log and "tiny-b.gguf" in log

        await submit(app, pilot, "/models tiny-a")
        await wait_for(
            lambda: "Local model → tiny-a" in flat_log(app) and "restarted" in flat_log(app),
            pilot,
            timeout=12.0,
            msg="/models tiny-a",
        )
        assert app.cfg["active"]["provider"] == "gguf"
        assert app.cfg["providers"]["gguf"]["model"] == "tiny-a.gguf"
        proc_a = app.runtime._llama_proc
        assert proc_a is not None and proc_a.poll() is None
        saved = json.loads((seeded.data_dir / "config.json").read_text(encoding="utf-8"))
        assert saved["providers"]["gguf"]["model"] == "tiny-a.gguf"
        assert "tiny-a" in rendered(app.composer_footer)
        assert "tiny-a" in rendered(app.runtime_metrics)

        await submit(app, pilot, "/restart")
        await wait_for(lambda: "Local GGUF server restarted" in flat_log(app), pilot, timeout=12.0, msg="/restart")
        await wait_for(lambda: proc_a.poll() is not None, pilot, msg="old server stopped")
        proc_b = app.runtime._llama_proc
        assert proc_b is not None and proc_b is not proc_a and proc_b.poll() is None
        assert "tiny-a" in flat_log(app)

        await submit(app, pilot, "/models tiny-b.gguf")
        await wait_for(
            lambda: "Local model → tiny-b" in flat_log(app) and "restarted" in flat_log(app),
            pilot,
            timeout=12.0,
            msg="/models tiny-b",
        )
        assert app.cfg["providers"]["gguf"]["model"] == "tiny-b.gguf"
        proc_c = app.runtime._llama_proc
        assert proc_c is not None and proc_c is not proc_b and proc_c.poll() is None
        await wait_for(lambda: proc_b.poll() is not None, pilot, msg="tiny-a server stopped")

        await submit(app, pilot, "/models")
        await wait_for(lambda: "* tiny-b.gguf" in flat_log(app), pilot, msg="active marker")
        assert "GGUF · tiny-b" in rendered(app.device_details)
        assert "tiny-b" in rendered(app.composer_footer)
        assert "tiny-b" in rendered(app.runtime_metrics)

        await submit(app, pilot, "/models missing-model")
        await wait_for(
            lambda: "GGUF model 'missing-model' was not found" in flat_log(app),
            pilot,
            msg="/models missing",
        )


# ------------------------------------------------- slash prefix autocomplete
async def test_ui_slash_prefix_autocomplete_tab_cycle_and_submit(seeded, tool_free_path):
    from friday.ui.app import COMMAND_SPECS as SPECS

    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        assert app._fresh is True
        assert app.fresh_suggestions.display is False

        # Typing /he lists commands starting with /he (not a menu/option panel).
        app.fresh_prompt.focus()
        app.fresh_prompt.value = "/he"
        await pilot.pause(0.05)
        assert app.fresh_suggestions.display is True
        text = app.fresh_suggestions.render().plain
        assert "Commands starting with '/he'" in text
        assert "/help" in text and "list every slash command" in text
        assert "/history" not in text and "/games" not in text
        assert app.cmd_suggestions.display is False
        assert len(app.query(".dialog")) == 0 and len(app.query("#actions")) == 0

        # Tab completes the unique suggestion (with trailing space).
        await pilot.press("tab")
        await pilot.pause(0.03)
        assert app.fresh_prompt.value == "/help "

        # Multiple matches cycle with Tab/Shift+Tab/arrows and wrap around.
        app.fresh_prompt.value = "/m"
        await pilot.pause(0.05)
        text = app.fresh_suggestions.render().plain
        for expected in ("/model", "/models", "/move", "/mute"):
            assert expected in text
        assert "(4)" in text
        seen = []
        for _ in range(5):
            await pilot.press("tab")
            await pilot.pause(0.03)
            seen.append(app.fresh_prompt.value.strip())
        assert seen == ["/model", "/models", "/move", "/mute", "/model"]
        await pilot.press("up")
        await pilot.pause(0.03)
        assert app.fresh_prompt.value.strip() == "/mute"
        await pilot.press("down")
        await pilot.pause(0.03)
        assert app.fresh_prompt.value.strip() == "/model"

        # "/" lists all commands; unknown prefixes and arguments hide the list.
        app.fresh_prompt.value = "/"
        await pilot.pause(0.05)
        assert app.fresh_suggestions.display is True
        slash_text = app.fresh_suggestions.render().plain
        assert "Commands starting with '/'" in slash_text
        assert "/games" in slash_text and "/help" in slash_text
        assert "type more letters" in slash_text
        app.fresh_prompt.value = "/zzzz"
        await pilot.pause(0.05)
        assert app.fresh_suggestions.display is False
        app.fresh_prompt.value = "/model mock"
        await pilot.pause(0.05)
        assert app.fresh_suggestions.display is False
        app.fresh_prompt.value = "hello"
        await pilot.pause(0.05)
        assert app.fresh_suggestions.display is False

        # Enter on unique prefix /he runs /help and moves to Active screen.
        app.fresh_prompt.value = "/he"
        await pilot.pause(0.05)
        await pilot.press("enter")
        await wait_for(lambda: "Slash commands" in flat_log(app), pilot, msg="/he enter runs /help")
        assert app._fresh is False
        assert app.fresh_suggestions.display is False
        assert app.prompt.value == ""
        log = flat_log(app)
        assert "/games" in log and "/move" in log and "/resign" in log
        assert set(SPECS) and all(cmd.startswith("/") for cmd, _ in SPECS)

        # Active prompt also suggests prefix matches inline.
        app.prompt.value = "/ga"
        await pilot.pause(0.05)
        assert app.cmd_suggestions.display is True
        assert "/games" in app.cmd_suggestions.render().plain
        await pilot.press("tab")
        await pilot.pause(0.03)
        assert app.prompt.value == "/games "
        app.prompt.value = "/mo"
        await pilot.pause(0.05)
        active_text = app.cmd_suggestions.render().plain
        assert "/model" in active_text and "/models" in active_text and "/move" in active_text
        app.prompt.value = "/model mock"
        await pilot.pause(0.05)
        assert app.cmd_suggestions.display is False

        # Ambiguous prefix + Enter explains matches inline without crashing.
        app.prompt.value = "/m"
        await pilot.pause(0.05)
        await pilot.press("enter")
        await wait_for(lambda: "Ambiguous command /m" in flat_log(app), pilot, msg="ambiguous /m")
        assert "/model" in flat_log(app) and app.prompt.value == "/m"
        assert app.cmd_suggestions.display is True


# ----------------------------------------------------------- games in chat
async def test_ui_games_commands_inline_play_move_resign_errors(seeded, tool_free_path):
    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)

        await submit(app, pilot, "/games")
        await wait_for(lambda: "GAMES VS AI" in flat_log(app), pilot, msg="/games")
        log = flat_log(app)
        assert "tic-tac-toe" in log and "connect-four" in log and "reversi" in log
        assert "rock-paper-scissors" in log and "mastermind" in log and "blackjack" in log
        assert "math" in log and "/game <id>" in log and "/move <move>" in log
        assert app._fresh is False and app.active_screen.display is True

        # Start + first move in one command, then /move and /game status.
        await submit(app, pilot, "/game tic-tac-toe 5")
        await wait_for(lambda: "Game vs AI · Tic-Tac-Toe" in flat_log(app), pilot, msg="/game start")
        log = flat_log(app)
        assert "You played 5" in log and "AI played" in log
        assert "X" in log and "O" in log
        await submit(app, pilot, "/game")
        await wait_for(lambda: "Active game vs AI" in flat_log(app), pilot, msg="/game status")
        assert "In progress" in flat_log(app)
        await submit(app, pilot, "/move 9")
        await wait_for(lambda: "Game move" in flat_log(app), pilot, msg="/move 9")
        assert "You played 9" in flat_log(app)

        # Invalid moves and game errors are inline and non-fatal.
        await submit(app, pilot, "/move 5")
        await wait_for(lambda: "Cell 5 is already taken." in flat_log(app), pilot, msg="occupied move")
        await submit(app, pilot, "/game nonexistent-game")
        await wait_for(lambda: "Unknown game 'nonexistent-game'" in flat_log(app), pilot, msg="unknown game")
        await submit(app, pilot, "/move")
        await wait_for(lambda: "Usage: /move <move>" in flat_log(app), pilot, msg="/move usage")
        await submit(app, pilot, "/resign")
        await wait_for(lambda: "Resigned — AI wins." in flat_log(app), pilot, msg="/resign")

        # Start another game via /game <id> with no move; play a one-command game.
        await submit(app, pilot, "/game reversi d3")
        await wait_for(lambda: "Illegal move d3" in flat_log(app), pilot, msg="reversi illegal")
        await submit(app, pilot, "/game reversi e3")
        await wait_for(lambda: "Game vs AI · Reversi" in flat_log(app), pilot, msg="reversi start")
        assert "You played e3" in flat_log(app)
        await submit(app, pilot, "/game blackjack hit")
        await wait_for(lambda: "Game vs AI · Blackjack" in flat_log(app), pilot, msg="blackjack hit")
        assert "You hit" in flat_log(app) or "Bust" in flat_log(app)

        # /new resets active game and returns to Fresh Start.
        await submit(app, pilot, "/new")
        await wait_for(lambda: app._fresh and app.fresh_screen.display, pilot, msg="/new resets")
        assert app.games.active is None


# --------------------------------------------- shortcuts, styles, active launch
async def test_ui_hints_shortcuts_agents_commands_and_modal_styles(seeded, tool_free_path):
    from types import SimpleNamespace

    from friday.ui.modals import format_capabilities_text, fresh_wordmark_text, wrap_rich_text

    # Wordmark fits every width and has a dim-to-bright two-tone gradient.
    for width in (120, 90, 80, 50, 40, 36, 30, 20):
        art = fresh_wordmark_text(width)
        assert art.plain.strip()
        assert all(len(line) <= width for line in art.plain.splitlines())
        assert len({str(span.style) for span in art.spans}) >= 2
    # Capabilities styling: cyan numbers, amber missing heading, terracotta caveat, purple security.
    caps = format_capabilities_text(SimpleNamespace(not_working=[SimpleNamespace(name="tts", detail="missing")]))
    styles = {str(span.style) for span in caps.spans}
    assert "bold #7dcfff" in styles
    assert "bold #e0af68" in styles
    assert "bold #d18f6a" in styles
    assert "bold #bb9af7" in styles
    assert "1." in caps.plain and "Game" not in caps.plain.splitlines()[0]
    assert "Not available on this device right now (reported in /deps)" in caps.plain
    assert "Honest caveat:" in caps.plain and "Important security note" in caps.plain
    assert "tts" in caps.plain
    assert caps.plain.count("What FRIDAY can really do") == 1
    # Clean wrapping: never clips and preserves hanging indent for numbered items.
    for width in (36, 50, 79):
        wrapped = wrap_rich_text(caps, width)
        lines = wrapped.plain.splitlines()
        assert lines and all(len(line) <= width for line in lines)
        idx = next(i for i, line in enumerate(lines) if "1. Chat with memory" in line)
        assert lines[idx].startswith("   1. ")
        assert lines[idx + 1].startswith("      ")

    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)

        # ctrl+p commands wired inline from Fresh Start.
        await pilot.press("ctrl+p")
        await wait_for(lambda: "Slash commands" in flat_log(app), pilot, msg="ctrl+p")
        assert app._fresh is False and app.active_screen.display is True
        assert "/games" in flat_log(app) and "/move" in flat_log(app)
        assert app.focused is app.prompt

        # /home returns to Fresh Start; shift+tab lists agents/personas/bots inline.
        await submit(app, pilot, "/home")
        await wait_for(lambda: app._fresh and app.fresh_screen.display, pilot, msg="/home")
        await pilot.press("shift+tab")
        await wait_for(lambda: "Agents, personas & bots" in flat_log(app), pilot, msg="shift+tab")
        log = flat_log(app)
        assert "Personas — switch with /persona" in log
        assert "FRIDAY" in log and "Coder" in log
        assert "Bots in bots/" in log or "No bots yet" in log
        assert app._fresh is False and app.focused is app.prompt

        # /capabilities renders the full styled feature/diagnostic block inline.
        await submit(app, pilot, "/capabilities")
        await wait_for(lambda: "What FRIDAY can really do" in flat_log(app), pilot, msg="/capabilities")
        log = flat_log(app)
        assert "Not available on this device right now (reported in /deps)" in log
        assert "Honest caveat:" in log and "Important security note" in log
        assert "Games vs AI" in log and "14 local games" in log


async def test_ui_existing_history_opens_fresh_new_chat_and_history_resumes(seeded, tool_free_path):
    # Seed a message into the initial session before launching the TUI.
    from friday.runtime import Runtime

    base = {
        "active": {"provider": "mock", "persona": "friday"},
        "_mock_delay": 0.0,
        "low_ram": {"enabled": False},
        "deps": {"endpoint_timeout": 0.05},
        "voice": {"muted": True},
    }
    rt = Runtime(root=str(seeded.root), config_overrides=base)
    old_session = rt.session_id
    rt.db.add_message(old_session, "user", "remember the blue robot")
    rt.db.add_message(old_session, "assistant", "Blue robot remembered.")
    await rt.aclose()

    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        await pilot.pause(0.05)
        # Launch always opens Fresh Start as a new chat; old history is not auto-loaded.
        assert app._fresh is True and app.fresh_screen.display is True
        assert app.active_screen.display is False
        assert app.session_id != old_session
        assert flat_log(app) == ""
        assert app.side_panel.display is False
        assert app.focused is app.fresh_prompt
        assert "remember the blue robot" not in flat_log(app)

        # /history lists the saved chat; resuming restores it on Active screen.
        await submit(app, pilot, "/history")
        await wait_for(lambda: old_session in flat_log(app), pilot, msg="/history lists old")
        listed_log = flat_log(app)
        assert app._fresh is False and app.active_screen.display is True
        assert "FRIDAY ready" in listed_log
        assert "What FRIDAY can really do" not in listed_log
        assert "Dependency Check" in listed_log and "Daily Brief:" in listed_log
        assert app.side_panel.display is True

        await submit(app, pilot, f"/history {old_session}")
        await wait_for(lambda: "Restored 2 message(s)" in flat_log(app), pilot, msg="resume old")
        log = flat_log(app)
        assert app._fresh is False and app.session_id == old_session
        assert app.active_screen.display is True
        assert "remember the blue robot" in log and "Blue robot remembered." in log
        assert "Resumed session" in log
        assert app.focused is app.prompt


# ------------------------------------------------- prompt box + terminal UI polish
async def test_ui_prompt_auto_expands_multiline_and_terminal_dark_styles(seeded, tool_free_path):
    from pathlib import Path as _Path

    css = (_Path(__file__).resolve().parent.parent / "friday" / "ui" / "app.tcss").read_text()
    assert "border: round" not in css and "border: tall" not in css
    assert "background: #000000" in css
    assert "min-height: 3" in css and "max-height: 8" in css

    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        # Expanded empty prompt box; grows with multi-line/wrapped content, then shrinks.
        start_h = app.fresh_prompt.region.height
        assert start_h == 3
        app.fresh_prompt.value = "one\ntwo\nthree\nfour"
        await pilot.pause(0.1)
        grown = app.fresh_prompt.region.height
        assert grown >= 4 and grown > start_h
        app.fresh_prompt.value = "word " * 400
        await pilot.pause(0.1)
        assert app.fresh_prompt.region.height == 8
        assert_inside(app.fresh_prompt.region, app.size, "grown fresh prompt")
        assert_inside(app.fresh_composer.region, app.size, "grown fresh composer")
        app.fresh_prompt.value = ""
        await pilot.pause(0.1)
        assert app.fresh_prompt.region.height == 3

        # Shift+Enter inserts a newline; Enter submits.
        app.fresh_prompt.focus()
        app.fresh_prompt.value = "/he"
        await pilot.pause(0.05)
        await pilot.press("tab")
        await pilot.pause(0.03)
        assert app.fresh_prompt.value == "/help "
        app.fresh_prompt.value = "/help"
        await pilot.pause(0.03)
        await pilot.press("shift+enter")
        await pilot.pause(0.05)
        assert app.fresh_prompt.value == "/help\n"
        app.fresh_prompt.value = "/help"
        await pilot.pause(0.03)
        await pilot.press("enter")
        await wait_for(lambda: "Slash commands" in flat_log(app), pilot, msg="enter submits TextArea")
        # Active prompt also auto-grows.
        base_h = app.prompt.region.height
        assert base_h >= 3
        app.prompt.value = "line1\nline2\nline3\nline4"
        await pilot.pause(0.1)
        assert app.prompt.region.height > base_h
        assert_inside(app.composer.region, app.size, "grown active composer")


async def test_ui_fresh_start_adapts_to_short_and_narrow_terminals(seeded, tool_free_path):
    app = make_app(seeded)
    async with app.run_test(size=(20, 16)) as pilot:
        await start(app, pilot)
        logo = app.fresh_logo.render().plain.strip()
        assert logo == "FRIDAY"
        assert app.fresh_prompt.placeholder == "Ask anything..."
        assert_inside(app.fresh_logo.region, app.size, "tiny logo")
        assert_inside(app.fresh_composer.region, app.size, "tiny composer")
        assert_inside(app.fresh_prompt.region, app.size, "tiny prompt")
        assert_inside(app.fresh_hints.region, app.size, "tiny hints")
        assert app.side_panel.display is False

    app2 = make_app(seeded)
    async with app2.run_test(size=(60, 20)) as pilot:
        await start(app2, pilot)
        # Short terminal uses compact 3-line logo instead of the 5-line block art.
        assert len(app2.fresh_logo.render().plain.strip().splitlines()) <= 3
        assert_inside(app2.fresh_logo.region, app2.size, "short logo")
        assert_inside(app2.fresh_prompt.region, app2.size, "short prompt")
