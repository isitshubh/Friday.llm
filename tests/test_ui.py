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
        log = flat_log(app)

        # dependency check rendered as two explicit lists, before the Daily Brief
        assert "Dependency Check" in log
        assert "Working (" in log and "Not Working (" in log
        assert "✓ python" in log and "✗ llama-server" in log
        assert "Daily Brief:" in log
        assert log.find("Dependency Check") < log.find("Daily Brief:")
        assert "notes/robotics.md" in log and "charge the battery" in log
        assert app.deps_report is not None and app.deps_report.ok is True
        assert app.deps_report.find("llama-server").ok is False

        # status bar chips
        status = rendered(app.status_bar)
        assert "[Mock: mock-1]" in status
        assert "[Persona: FRIDAY Standard]" in status
        assert "[Voice: OFF]" in status
        assert "[Deps: WARN(" in status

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

        # command-only UI: no option buttons/grid/modals, only permission buttons
        assert len(app.query("#actions")) == 0
        assert len(app.query(".dialog")) == 0
        buttons = list(app.query(Button))
        assert {b.id for b in buttons} == {"perm-once", "perm-session", "perm-deny"}
        assert all(b.disabled for b in buttons)
        assert app.permission_panel.display is False
        assert app.hints.display is True

        # clean dark theme
        assert app.theme == "friday-dark"

        # wide layout: side panel with live RAM chart visible beside chat
        assert app._compact is False
        assert "wide" in app.body.classes
        assert app.side_panel.display is True
        assert app.ram_chart.display is True
        chart_text = rendered(app.ram_chart)
        assert "RAM" in chart_text
        info = app.runtime.telemetry.info
        if info.ram_total_mb is not None:
            assert app.ram_chart.samples, "RAM chart should have a live sample"
            assert "GB" in chart_text and ("█" in chart_text or "░" in chart_text)
        assert app.chat_log.region.right <= app.side_panel.region.x
        for widget, label in (
            (app.chat_log, "chat"),
            (app.side_panel, "side panel"),
            (app.ram_chart, "ram chart"),
            (app.status_bar, "status bar"),
            (app.input, "prompt"),
            (app.hints, "hints"),
        ):
            assert_inside(widget.region, app.size, label)
        assert app.focused is app.input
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
        assert "[Grok: grok-3-mini-custom]" in rendered(app.status_bar)
        assert "Grok · grok-3-mini-custom" in rendered(app.device_details)
        await submit(app, pilot, "/model mock mock-1")
        await wait_for(lambda: app.cfg["active"]["provider"] == "mock", pilot, msg="/model mock")
        await submit(app, pilot, "/persona coder")
        await wait_for(lambda: "Persona → Coder" in flat_log(app), pilot, msg="/persona coder")
        assert "[Persona: Coder]" in rendered(app.status_bar)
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
        await wait_for(lambda: "New chat started" in flat_log(app), pilot, msg="/new")
        assert app.session_id != first_session
        assert "blue robot is called Bolt" not in flat_log(app)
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
        assert app.hints.display is False
        assert len(app.query("#actions")) == 0
        assert {b.id for b in app.query(Button)} == {"perm-once", "perm-session", "perm-deny"}
        assert all(b.disabled for b in app.query(Button))
        assert app.permission_panel.display is False
        for widget, label in (
            (app.chat_log, "chat compact"),
            (app.status_bar, "status compact"),
            (app.input, "prompt compact"),
        ):
            assert_inside(widget.region, app.size, label)
        assert app.chat_log.region.height >= 1
        log = flat_log(app)
        assert "Working (" in log and "Not Working (" in log and "Daily Brief:" in log

        # compact permission: label shortened, keyboard Deny, fits inside
        await submit(app, pilot, "run shell: echo compact-once")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="compact permission")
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
        assert app.hints.display is False
        for widget, label in (
            (app.status_bar, "narrow status"),
            (app.chat_log, "narrow chat"),
            (app.input, "narrow prompt"),
        ):
            assert_inside(widget.region, app.size, label)
        assert app.chat_log.region.height >= 1

        await submit(app, pilot, "run shell: echo narrow-ok")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="narrow permission")
        assert "narrow" in app.perm_buttons_bar.classes
        assert app.permission_panel.display is True
        for button in app.perm_buttons:
            assert_inside(button.region, app.size, f"narrow {button.id}")
        assert app.perm_buttons[-1].region.right <= app.size.width
        assert app.chat_log.region.height >= 1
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
        assert app._compact is False and app.side_panel.display is True
        assert app.hints.display is True

        await pilot.resize_terminal(80, 30)
        await wait_for(lambda: app._compact and app.size.width == 80, pilot, msg="resize 80")
        await pilot.pause(0.05)
        assert app.side_panel.display is False and app.hints.display is False
        assert_inside(app.chat_log.region, app.size, "resized chat compact")
        assert_inside(app.input.region, app.size, "resized prompt compact")

        await pilot.resize_terminal(50, 24)
        await wait_for(lambda: app.size.width == 50, pilot, msg="resize 50")
        await pilot.pause(0.05)
        assert app.side_panel.display is False
        assert app.chat_log.region.height >= 1

        await pilot.resize_terminal(190, 40)
        await wait_for(lambda: not app._compact and app.size.width == 190, pilot, msg="resize 190")
        await pilot.pause(0.05)
        assert app.side_panel.display is True and app.hints.display is True
        assert app.ram_chart.display is True
        assert app.chat_log.region.right <= app.side_panel.region.x
        for widget, label in (
            (app.chat_log, "chat 190"),
            (app.side_panel, "side 190"),
            (app.ram_chart, "ram 190"),
            (app.input, "prompt 190"),
            (app.hints, "hints 190"),
        ):
            assert_inside(widget.region, app.size, label)

        # Exactly at compact_width (100) wide layout + side panel is shown.
        await pilot.resize_terminal(100, 30)
        await wait_for(lambda: app.size.width == 100 and not app._compact, pilot, msg="resize 100")
        await pilot.pause(0.05)
        assert app.side_panel.display is True
        assert app.chat_log.region.right <= app.side_panel.region.x
        assert app.ram_chart.region.width > 0 and app.ram_chart.region.height > 0


# ------------------------------------------------------------------ config failure resilience
async def test_ui_startup_survives_corrupt_config(paths, tool_free_path):
    config_path = paths.data_dir / "config.json"
    config_path.write_text("{not valid json", encoding="utf-8")
    app = make_app(paths)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        log = flat_log(app)
        assert "could not read config.json" in log
        assert "Dependency Check" in log and "Working (" in log and "Daily Brief:" in log
        assert app.input.disabled is False and app.focused is app.input
        assert app._compact is False
        assert len(app.query("#actions")) == 0
        await submit(app, pilot, "/help")
        await wait_for(lambda: "Slash commands" in flat_log(app), pilot, msg="help after config error")


# ------------------------------------------------------ home logo banner only
async def test_ui_home_is_logo_banner_only_no_option_screen(seeded, tool_free_path):
    app = make_app(seeded, {"ui": {"show_home": True}})
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        log = flat_log(app)
        assert "██" in log and "JUST A RATHER VERY INTELLIGENT SYSTEM" in log
        assert "Type /help for commands" in log
        assert "New Chat" not in log and "Settings" not in log
        assert len(app.query(".dialog")) == 0
        assert {b.id for b in app.query(Button)} == {"perm-once", "perm-session", "perm-deny"}
        assert app.focused is app.input

        count = flat_log(app).count("JUST A RATHER VERY INTELLIGENT SYSTEM")
        await submit(app, pilot, "/home")
        await wait_for(
            lambda: flat_log(app).count("JUST A RATHER VERY INTELLIGENT SYSTEM") > count,
            pilot,
            msg="/home banner",
        )
        assert len(app.query(".dialog")) == 0


async def test_ui_home_banner_fits_compact(seeded, tool_free_path):
    app = make_app(seeded, {"ui": {"show_home": True}})
    async with app.run_test(size=(40, 24)) as pilot:
        await start(app, pilot)
        log = flat_log(app)
        assert "___ ____ _____" in log
        assert app._compact is True and app.side_panel.display is False
        for widget, label in (
            (app.status_bar, "home compact status"),
            (app.chat_log, "home compact chat"),
            (app.input, "home compact prompt"),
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
        assert "[GGUF: tiny-a]" in rendered(app.status_bar)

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
        assert "[GGUF: tiny-b]" in rendered(app.status_bar)

        await submit(app, pilot, "/models missing-model")
        await wait_for(
            lambda: "GGUF model 'missing-model' was not found" in flat_log(app),
            pilot,
            msg="/models missing",
        )
