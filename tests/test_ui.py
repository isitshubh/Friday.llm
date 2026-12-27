"""Textual TUI tests: startup, wide/compact layouts, buttons, modals, permissions."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from textual.widgets import Button, Input, OptionList, Static

from friday.config import deep_merge
from friday.permissions import PermissionQueue
from friday.ui.app import ACTION_BUTTONS, PERM_BUTTONS, FridayApp
from friday.ui.modals import (
    DepsScreen,
    HistoryScreen,
    HomeScreen,
    MenuScreen,
    PersonaScreen,
    ProviderScreen,
    ValueScreen,
    friday_logo_text,
)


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
        "ui": {"show_home": False},  # most tests drive the chat directly; home has its own tests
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


def assert_action_buttons_inside(app: FridayApp) -> None:
    for button in app.action_buttons:
        assert_inside(button.region, app.size, f"button {button.id}")


async def submit(app: FridayApp, pilot, text: str, via_button: bool = False) -> None:
    app.input.focus()
    await pilot.pause(0.01)
    app.input.value = text
    if via_button:
        await pilot.click("#btn-send")
    else:
        await pilot.press("enter")
    await pilot.pause(0.02)


def write_tool(bindir: Path, name: str, body: str = "exit 0\n") -> Path:
    bindir.mkdir(parents=True, exist_ok=True)
    script = bindir / name
    script.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    script.chmod(script.stat().st_mode | 0o111)
    return script


async def wait_modal(app: FridayApp, pilot, screen_type) -> None:
    await wait_for(lambda: isinstance(app.screen, screen_type), pilot, msg=screen_type.__name__)
    await pilot.pause(0.05)


async def wait_modal_closed(app: FridayApp, pilot, screen_type) -> None:
    await wait_for(lambda: not isinstance(app.screen, screen_type), pilot, msg=f"{screen_type.__name__} closed")
    await pilot.pause(0.02)


# ------------------------------------------------------------------ startup + wide
async def test_ui_wide_startup_lists_layout_and_status(seeded, tool_free_path):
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
        # daily brief surfaced seeded memories/knowledge/workspace items
        assert "notes/robotics.md" in log
        assert "charge the battery" in log
        # deps report stored on the app
        assert app.deps_report is not None
        assert app.deps_report.ok is True
        assert app.deps_report.find("llama-server").ok is False

        # status bar chips
        status = rendered(app.status_bar)
        assert "[Mock: mock-1]" in status
        assert "[Persona: FRIDAY Standard]" in status
        assert "[Voice: OFF]" in status
        assert "[Deps: WARN(" in status
        # device/status panel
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
            "not available (no capture tool found",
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
            "Queue:",
            "0 pending approval",
        ):
            assert expected in details, expected

        # wide layout: six-column action bar (2 rows), body side by side
        assert app._compact is False
        assert "wide" in app.actions.classes and "cols-6" in app.actions.classes
        assert app.actions.region.height == 2
        assert [b.id for b in app.action_buttons] == [bid for bid, _ in ACTION_BUTTONS]
        assert [str(b.label) for b in app.action_buttons] == [label for _, label in ACTION_BUTTONS]
        assert_action_buttons_inside(app)
        assert "wide" in app.body.classes
        dev = app.query_one("#device-panel")
        assert app.chat_log.region.right <= dev.region.x
        assert_inside(app.chat_log.region, app.size, "chat")
        assert_inside(dev.region, app.size, "device panel")
        assert_inside(app.status_bar.region, app.size, "status bar")
        assert_inside(app.input.region, app.size, "prompt")
        assert_inside(app.send_button.region, app.size, "send button")

        # prompt ready, empty permission panel, hints visible
        assert app.focused is app.input
        assert app.input.disabled is False
        assert app.send_button.disabled is False
        assert app.hints.display is True
        assert "empty" in app.permission_panel.classes
        assert "Queue empty" in rendered(app.permission_preview)
        assert all(b.disabled for b in app.perm_buttons)
        assert app.queue.pending == []


# ------------------------------------------------------------------ action buttons
async def test_ui_action_buttons_chat_navigation_and_graceful_fallbacks(seeded, tool_free_path):
    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        assert str(app.perm_buttons[1].label) == "Always Allow for Session"

        # --- voice toggle off (muted) -> on
        await pilot.click("#btn-voice")
        await wait_for(lambda: "Voice: ON" in rendered(app.status_bar), pilot, msg="voice ON")
        assert "Voice unmuted" in flat_log(app)
        assert app.cfg["voice"]["muted"] is False

        # --- refresh stats
        await pilot.click("#btn-stats")
        await wait_for(lambda: "Stats refreshed." in flat_log(app), pilot, msg="stats refreshed")

        # --- scan knowledge picks up a newly created file
        fresh = seeded.data_for_llm / "generated" / "fresh.md"
        fresh.write_text("# Fresh Note\n\nFRIDAY UI scan test marker.\n", encoding="utf-8")
        await pilot.click("#btn-scan")
        await wait_for(lambda: "generated/fresh.md" in flat_log(app), pilot, msg="scan fresh file")
        log = flat_log(app)
        assert "Knowledge scan:" in log and "1 new" in log
        assert app.db.knowledge_stats()["docs"] == 2

        # --- daily brief refresh
        before_briefs = flat_log(app).count("Daily Brief:")
        await pilot.click("#btn-brief")
        await wait_for(lambda: flat_log(app).count("Daily Brief:") > before_briefs, pilot, msg="brief refreshed")
        assert app.brief is not None and "generated/fresh.md" in app.brief["new_files"]

        # --- open/list workspace sandbox
        await pilot.click("#btn-workspace")
        await wait_for(lambda: "workspace/ (sandbox" in flat_log(app), pilot, msg="workspace listing")
        assert "README.md" in flat_log(app) and "todo.md" in flat_log(app)

        # --- chat turn via the Send button, including a tool call round trip
        await submit(app, pilot, "list workspace", via_button=True)
        await wait_for(
            lambda: not app.busy and "workspace listing" in app.last_assistant_text,
            pilot,
            msg="list workspace turn",
        )
        assert "README.md" in app.last_assistant_text
        log = flat_log(app)
        assert "You: list workspace" in log
        assert "tool → workspace_list" in log
        assert "FRIDAY:" in log and "Here is the workspace listing" in log

        # --- speak last with no TTS backend -> actionable error, never a crash
        await pilot.click("#btn-speak")
        await wait_for(lambda: "TTS unavailable" in flat_log(app), pilot, msg="TTS unavailable")
        assert app.voice.muted is False

        # --- STT and camera missing -> graceful, actionable messages
        await pilot.click("#btn-stt")
        await wait_for(lambda: "STT unavailable" in flat_log(app), pilot, msg="STT unavailable")
        await pilot.click("#btn-cam")
        await wait_for(lambda: "Camera unavailable" in flat_log(app), pilot, msg="camera unavailable")
        assert "no capture tool found" in flat_log(app)

        # --- plain chat via Enter key
        await submit(app, pilot, "hello buttons")
        await wait_for(
            lambda: not app.busy and "hello buttons" in app.last_assistant_text,
            pilot,
            msg="plain chat turn",
        )
        assert "FRIDAY Standard" in app.last_assistant_text

        # --- mute again; Speak Last explains it is muted
        await pilot.click("#btn-voice")
        await wait_for(lambda: "Voice: OFF" in rendered(app.status_bar), pilot, msg="voice OFF")
        assert "Voice muted" in flat_log(app)
        await pilot.click("#btn-speak")
        await wait_for(lambda: "Voice is muted" in flat_log(app), pilot, msg="speak muted hint")

        # --- Clear button clears only the prompt draft
        app.input.value = "draft to clear"
        await pilot.click("#btn-clear")
        await wait_for(lambda: app.input.value == "", pilot, msg="input cleared")
        assert app.focused is app.input

        # --- keyboard navigation: input -> action buttons -> input, plus Tab
        await pilot.press("up")
        await wait_for(lambda: app.focused is app.action_buttons[0], pilot, msg="focus first action")
        await pilot.press("right")
        await wait_for(lambda: app.focused is app.action_buttons[1], pilot, msg="right action")
        await pilot.press("down")
        await wait_for(lambda: app.focused is app.action_buttons[2], pilot, msg="down action")
        await pilot.press("left")
        await wait_for(lambda: app.focused is app.action_buttons[1], pilot, msg="left action")
        await pilot.press("escape")
        await wait_for(lambda: app.focused is app.input, pilot, msg="escape back to prompt")
        await pilot.press("tab")
        await wait_for(lambda: app.focused is not app.input, pilot, msg="tab moves focus")
        app.input.focus()
        await pilot.pause(0.02)

        # --- Ctrl+L clears the chat view but keeps SQLite history
        lines_before = len(app.chat_log.lines)
        msg_count = app.db.stats()["messages"]
        await pilot.press("ctrl+l")
        await wait_for(lambda: "Chat view cleared" in flat_log(app), pilot, msg="clear view")
        assert len(app.chat_log.lines) < lines_before
        assert "hello buttons" not in flat_log(app)
        assert app.db.stats()["messages"] == msg_count

        # --- /help slash command works without the model
        await submit(app, pilot, "/help")
        await wait_for(lambda: "Slash commands" in flat_log(app), pilot, msg="/help")


# ------------------------------------------------------------------ permission queue (wide)
async def test_ui_permission_queue_buttons_keys_and_audit(seeded, tool_free_path):
    write_tool(tool_free_path, "curl")  # present so /download reaches the permission queue
    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        session_id = app.session_id
        assert app.permission_panel.display is True
        assert "empty" in app.permission_panel.classes

        # --- approve once with Up/Down + Enter
        await submit(app, pilot, "run shell: echo ui-once")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="shell permission request")
        assert app._perm_active is True
        assert app.input.disabled is True and app.send_button.disabled is True
        assert "empty" not in app.permission_panel.classes
        preview = rendered(app.permission_preview)
        assert "Action: RUN_SHELL -> echo ui-once" in preview
        assert "cwd: workspace/" in preview
        assert all(not b.disabled for b in app.perm_buttons)
        assert app.focused is app.perm_buttons[0]
        assert {b.id for b in app.perm_buttons} == {"perm-once", "perm-session", "perm-deny"}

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
        assert audit[0]["action"] == "RUN_SHELL"
        assert audit[0]["target"] == "echo ui-once"
        assert audit[0]["decision"] == "approved_once"
        assert audit[0]["session_id"] == session_id
        assert app.input.disabled is False and app.send_button.disabled is False
        assert app.focused is app.input
        await wait_for(lambda: "empty" in app.permission_panel.classes, pilot, msg="permission panel emptied")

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
        assert str(app.perm_buttons[1].label) == "Always Allow for Session"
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
        await wait_for(lambda: not app.busy and not app.queue.pending, pilot, msg="auto-session turn complete")
        assert app.db.recent_audit(1)[0]["decision"] == "auto_session"
        assert app.queue.pending == []

        # --- /shell slash command uses the same queue; Enter on default "Approve Once"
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
        audit = app.db.recent_audit(5)
        assert any(a["target"] == "echo slash-ok" and a["decision"] == "approved_once" for a in audit)
        assert app.focused is app.input

        # --- /open link preview + Deny
        await submit(app, pilot, "/open https://example.com/ui-check")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="/open request")
        req = app.queue.pending[0]
        assert req.action == "OPEN_URL" and req.target == "https://example.com/ui-check"
        assert "https://example.com/ui-check" in rendered(app.permission_preview)
        await pilot.click("#perm-deny")
        await wait_for(lambda: "link was not opened" in flat_log(app), pilot, msg="/open denied")
        await wait_for(lambda: not app.input.disabled, pilot, msg="prompt enabled after /open deny")
        audit = app.db.recent_audit(5)
        assert any(
            a["action"] == "OPEN_URL"
            and a["target"] == "https://example.com/ui-check"
            and a["decision"] == "denied"
            for a in audit
        )

        # --- /download preview + Deny
        await submit(app, pilot, "/download https://example.com/ui.bin")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="/download request")
        req = app.queue.pending[0]
        assert req.action == "DOWNLOAD" and req.target == "https://example.com/ui.bin"
        assert "https://example.com/ui.bin" in rendered(app.permission_preview)
        await pilot.click("#perm-deny")
        await wait_for(lambda: "download was not started" in flat_log(app), pilot, msg="/download denied")
        await wait_for(lambda: not app.input.disabled, pilot, msg="prompt enabled after /download deny")
        audit = app.db.recent_audit(5)
        assert any(
            a["action"] == "DOWNLOAD"
            and a["target"] == "https://example.com/ui.bin"
            and a["decision"] == "denied"
            for a in audit
        )
        assert app.session_id == session_id


# ------------------------------------------------------------------ modals: hot swap
async def test_ui_modals_hot_swap_provider_and_persona(seeded, tool_free_path, monkeypatch):
    monkeypatch.setenv("FRIDAY_MOCK", "1")  # keep the offline mock provider selectable
    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        session_id = app.session_id

        # ---------- Provider modal: pick Grok, edit the model id, Apply via Enter
        await pilot.click("#btn-model")
        await wait_modal(app, pilot, ProviderScreen)
        screen = app.screen
        dialog = screen.query_one("#provider-dialog")
        assert_inside(dialog.region, app.size, "provider dialog")
        ol = screen.query_one("#provider-list", OptionList)
        assert screen.focused is ol
        for pid in ("gguf", "openai", "claude", "qwen", "groq", "grok", "deepseek", "mock"):
            assert ol.get_option_index(pid) >= 0
        assert ol.highlighted == ol.get_option_index("mock")
        await pilot.press("up")
        await wait_for(lambda: ol.highlighted == ol.get_option_index("deepseek"), pilot, msg="deepseek highlighted")
        await pilot.press("up")
        await wait_for(lambda: ol.highlighted == ol.get_option_index("grok"), pilot, msg="grok highlighted")
        model_input = screen.query_one("#model-input", Input)
        assert model_input.value == "grok-3-mini"
        model_input.value = "grok-3-mini-custom"
        model_input.focus()
        await pilot.pause(0.02)
        await pilot.press("enter")
        await wait_modal_closed(app, pilot, ProviderScreen)
        await wait_for(lambda: app.cfg["active"]["provider"] == "grok", pilot, msg="provider hot-swap")
        assert app.cfg["providers"]["grok"]["model"] == "grok-3-mini-custom"
        status = rendered(app.status_bar)
        assert "[Grok: grok-3-mini-custom]" in status
        assert "Model → Grok / grok-3-mini-custom" in flat_log(app)
        assert "Grok · grok-3-mini-custom" in rendered(app.device_details)
        assert app.session_id == session_id

        # restore the offline provider so persona chat works without an API key
        await submit(app, pilot, "/model mock mock-1")
        await wait_for(lambda: app.cfg["active"]["provider"] == "mock", pilot, msg="/model mock")
        assert "Model → Mock / mock-1" in flat_log(app)
        assert "[Mock: mock-1]" in rendered(app.status_bar)

        # ---------- Persona modal: Down to Coder, Enter applies immediately
        await pilot.click("#btn-persona")
        await wait_modal(app, pilot, PersonaScreen)
        screen = app.screen
        dialog = screen.query_one("#persona-dialog")
        assert_inside(dialog.region, app.size, "persona dialog")
        ol = screen.query_one("#persona-list", OptionList)
        assert ol.highlighted == ol.get_option_index("friday")
        await pilot.press("down")
        await wait_for(lambda: ol.highlighted == ol.get_option_index("coder"), pilot, msg="coder highlighted")
        await pilot.press("enter")
        await wait_modal_closed(app, pilot, PersonaScreen)
        await wait_for(lambda: app.cfg["active"]["persona"] == "coder", pilot, msg="persona hot-swap")
        assert "[Persona: Coder]" in rendered(app.status_bar)
        assert "Persona → Coder" in flat_log(app)
        await submit(app, pilot, "persona check")
        await wait_for(
            lambda: not app.busy and "Coder" in app.last_assistant_text,
            pilot,
            msg="coder persona reply",
        )
        assert "[mock-1 · Coder]" in app.last_assistant_text
        assert app.session_id == session_id

        # ---------- Cancel paths: Esc and Cancel button leave config unchanged
        await pilot.click("#btn-model")
        await wait_modal(app, pilot, ProviderScreen)
        await pilot.press("escape")
        await wait_modal_closed(app, pilot, ProviderScreen)
        assert app.cfg["active"]["provider"] == "mock"

        await pilot.click("#btn-persona")
        await wait_modal(app, pilot, PersonaScreen)
        await pilot.click("#cancel")
        await wait_modal_closed(app, pilot, PersonaScreen)
        assert app.cfg["active"]["persona"] == "coder"

        # ---------- slash hot-swaps
        await submit(app, pilot, "/model openai gpt-4o-ui")
        await wait_for(lambda: app.cfg["active"]["provider"] == "openai", pilot, msg="/model openai")
        assert app.cfg["providers"]["openai"]["model"] == "gpt-4o-ui"
        assert "Model → OpenAI / gpt-4o-ui" in flat_log(app)
        assert "[OpenAI: gpt-4o-ui]" in rendered(app.status_bar)

        await submit(app, pilot, "/model mock mock-1")
        await wait_for(lambda: app.cfg["active"]["provider"] == "mock", pilot, msg="/model mock again")
        assert "[Mock: mock-1]" in rendered(app.status_bar)

        await submit(app, pilot, "/persona vision watcher")
        await wait_for(lambda: app.cfg["active"]["persona"] == "vision", pilot, msg="/persona vision")
        assert "[Persona: Vision Watcher]" in rendered(app.status_bar)
        await submit(app, pilot, "vision check")
        await wait_for(
            lambda: not app.busy and "Vision Watcher" in app.last_assistant_text,
            pilot,
            msg="vision persona reply",
        )
        assert "[mock-1 · Vision Watcher]" in app.last_assistant_text

        # ---------- invalid slash commands are friendly and non-fatal
        await submit(app, pilot, "/persona nonsense")
        await wait_for(lambda: "Unknown persona" in flat_log(app), pilot, msg="unknown persona")
        await submit(app, pilot, "/model nope")
        await wait_for(lambda: "Unknown/unavailable provider" in flat_log(app), pilot, msg="unknown provider")
        await submit(app, pilot, "/bogus")
        await wait_for(lambda: "Unknown command /bogus" in flat_log(app), pilot, msg="unknown command")
        await submit(app, pilot, "/")
        await wait_for(lambda: "Empty command" in flat_log(app), pilot, msg="empty command")
        await submit(app, pilot, "/model gguf")
        await wait_for(lambda: "No .gguf model found in llm.local/" in flat_log(app), pilot, msg="gguf missing")
        assert app.cfg["active"]["provider"] == "mock"

        # slash opens modals; Esc closes them
        await submit(app, pilot, "/model")
        await wait_modal(app, pilot, ProviderScreen)
        await pilot.press("escape")
        await wait_modal_closed(app, pilot, ProviderScreen)
        await submit(app, pilot, "/persona")
        await wait_modal(app, pilot, PersonaScreen)
        await pilot.press("escape")
        await wait_modal_closed(app, pilot, PersonaScreen)
        assert app.session_id == session_id


# ------------------------------------------------------------------ deps modal + slash tools
async def test_ui_deps_modal_and_slash_commands(seeded, tool_free_path):
    write_tool(tool_free_path, "curl")  # present so /download reaches the permission queue
    app = make_app(seeded)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)

        # ---------- Deps button opens the full Working / Not Working report
        await pilot.click("#btn-deps")
        await wait_modal(app, pilot, DepsScreen)
        screen = app.screen
        assert_inside(screen.query_one("#deps-dialog").region, app.size, "deps dialog")
        content = rendered(screen.query_one("#deps-content", Static))
        assert "Working (" in content and "Not Working (" in content
        assert "✓ python" in content
        assert "✗ llama-server [optional]" in content
        assert "fix:" in content
        assert "Checked " in content
        assert app.deps_report.ok is True and app.deps_report.all_ok is False
        assert app.deps_report.optional_failures and app.deps_report.required_failures == []
        await pilot.press("escape")
        await wait_modal_closed(app, pilot, DepsScreen)

        # ---------- /deps opens it too; Close button dismisses
        await submit(app, pilot, "/deps")
        await wait_modal(app, pilot, DepsScreen)
        await pilot.click("#close")
        await wait_modal_closed(app, pilot, DepsScreen)

        # ---------- /scan, /brief, /stats, /remember
        before_briefs = flat_log(app).count("Daily Brief:")
        await submit(app, pilot, "/brief")
        await wait_for(lambda: flat_log(app).count("Daily Brief:") > before_briefs, pilot, msg="/brief")
        await submit(app, pilot, "/scan")
        await wait_for(lambda: "Knowledge scan:" in flat_log(app), pilot, msg="/scan")
        await submit(app, pilot, "/stats")
        await wait_for(lambda: "Stats refreshed." in flat_log(app), pilot, msg="/stats")
        await submit(app, pilot, "/remember user prefers green tea")
        await wait_for(lambda: "Remembered (longterm)" in flat_log(app), pilot, msg="/remember")
        mems = app.db.recent_memories(limit=5, kinds=("longterm",))
        assert mems and "green tea" in mems[0]["content"]

        # ---------- /python restricted sandbox
        await submit(app, pilot, "/python print(6*7)")
        await wait_for(lambda: "Restricted Python" in flat_log(app) and "42" in flat_log(app), pilot, msg="/python")
        await submit(app, pilot, "/python")
        await wait_for(lambda: "Usage: /python <code>" in flat_log(app), pilot, msg="/python usage")

        # ---------- /search shows source paths from data.for.llm/
        await submit(app, pilot, "/search robotics")
        await wait_for(lambda: "Knowledge search: robotics" in flat_log(app), pilot, msg="/search")
        log = flat_log(app)
        assert "data.for.llm/notes/robotics.md" in log
        assert "50 Hz" in log or "Hobby servos" in log
        await submit(app, pilot, "/search")
        await wait_for(lambda: "Usage: /search <query>" in flat_log(app), pilot, msg="/search usage")

        # ---------- /workspace lists sandbox files without approval
        (seeded.workspace / "slash-marker.txt").write_text("hello", encoding="utf-8")
        await submit(app, pilot, "/workspace")
        await wait_for(lambda: "slash-marker.txt" in flat_log(app), pilot, msg="/workspace")
        await submit(app, pilot, "/remember")
        await wait_for(lambda: "Usage: /remember <text>" in flat_log(app), pilot, msg="/remember usage")

        # ---------- /shell queues RUN_SHELL; approve via button
        await submit(app, pilot, "/shell echo slash-ui")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="/shell pending")
        assert app.queue.pending[0].action == "RUN_SHELL" and app.queue.pending[0].target == "echo slash-ui"
        await pilot.click("#perm-once")
        await wait_for(lambda: "$ echo slash-ui" in flat_log(app), pilot, msg="/shell output")
        assert "exit code: 0" in flat_log(app)
        await wait_for(lambda: not app.input.disabled, pilot, msg="prompt re-enabled")
        audit = app.db.recent_audit(5)
        assert any(a["target"] == "echo slash-ui" and a["decision"] == "approved_once" for a in audit)
        await submit(app, pilot, "/shell")
        await wait_for(lambda: "Usage: /shell <command>" in flat_log(app), pilot, msg="/shell usage")

        # ---------- /download and /open queue approvals; Deny never touches network
        await submit(app, pilot, "/download https://example.com/nope.bin")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="/download pending")
        assert app.queue.pending[0].action == "DOWNLOAD"
        assert "example.com/nope.bin" in rendered(app.permission_preview)
        await pilot.click("#perm-deny")
        await wait_for(lambda: "download was not started" in flat_log(app), pilot, msg="/download denied")
        await wait_for(lambda: not app.input.disabled, pilot, msg="prompt re-enabled")
        await submit(app, pilot, "/download")
        await wait_for(lambda: "Usage: /download <url>" in flat_log(app), pilot, msg="/download usage")

        await submit(app, pilot, "/open https://example.com/nope")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="/open pending")
        assert app.queue.pending[0].action == "OPEN_URL"
        assert "https://example.com/nope" in rendered(app.permission_preview)
        await pilot.click("#perm-deny")
        await wait_for(lambda: "link was not opened" in flat_log(app), pilot, msg="/open denied")
        await wait_for(lambda: not app.input.disabled, pilot, msg="prompt re-enabled")
        await submit(app, pilot, "/open")
        await wait_for(lambda: "Usage: /open <url>" in flat_log(app), pilot, msg="/open usage")
        audit = app.db.recent_audit(10)
        assert len([a for a in audit if a["decision"] == "denied"]) >= 2

        # ---------- voice mute/unmute, speak, listen, camera slash commands
        assert app.voice.muted is True
        await submit(app, pilot, "/mute")
        await wait_for(lambda: "Voice is already muted." in flat_log(app), pilot, msg="/mute already")
        await submit(app, pilot, "/unmute")
        await wait_for(lambda: "Voice unmuted" in flat_log(app), pilot, msg="/unmute")
        await submit(app, pilot, "/unmute")
        await wait_for(lambda: "Voice is already on." in flat_log(app), pilot, msg="/unmute already")
        before_nothing = flat_log(app).count("Nothing to speak yet.")
        await submit(app, pilot, "/speak")
        await wait_for(
            lambda: flat_log(app).count("Nothing to speak yet.") > before_nothing
            or "TTS unavailable" in flat_log(app),
            pilot,
            msg="/speak graceful",
        )
        await submit(app, pilot, "/listen")
        await wait_for(lambda: "STT unavailable" in flat_log(app), pilot, msg="/listen graceful")
        await submit(app, pilot, "/cam")
        await wait_for(lambda: "Camera unavailable" in flat_log(app), pilot, msg="/cam graceful")
        await pilot.click("#btn-voice")
        await wait_for(lambda: "Voice: OFF" in rendered(app.status_bar), pilot, msg="voice off via button")
        assert "Voice muted" in flat_log(app)


# ------------------------------------------------------------------ compact 50x24
async def test_ui_compact_50x24_layout_permissions_and_modals(seeded, tool_free_path):
    app = make_app(seeded)
    async with app.run_test(size=(50, 24)) as pilot:
        await start(app, pilot)

        assert app._compact is True
        assert "compact" in app.actions.classes and "cols-2" in app.actions.classes
        assert app.actions.region.height == 6  # 11 buttons in 2 columns
        assert len({b.region.y for b in app.action_buttons}) == 6
        assert_action_buttons_inside(app)
        assert app.hints.display is False
        assert "compact" in app.body.classes
        dev = app.query_one("#device-panel")
        assert dev.region.y >= app.chat_log.region.bottom
        assert_inside(app.chat_log.region, app.size, "chat compact")
        assert_inside(dev.region, app.size, "device compact")
        assert app.chat_log.region.height >= 1
        assert_inside(app.status_bar.region, app.size, "status compact")
        assert_inside(app.input.region, app.size, "prompt compact")
        assert_inside(app.send_button.region, app.size, "send compact")
        # compact permission panel is hidden while empty and labels are short
        assert app.permission_panel.display is False
        assert str(app.perm_buttons[1].label) == "Always Allow"
        # startup lists are still in the log
        log = flat_log(app)
        assert "Working (" in log and "Not Working (" in log and "Daily Brief:" in log

        # ---------- compact permission flow: Approve Once
        await submit(app, pilot, "run shell: echo compact-once")
        await wait_for(lambda: bool(app.queue.pending), pilot, msg="compact permission")
        assert app.permission_panel.display is True
        preview = rendered(app.permission_preview)
        assert "Action: RUN_SHELL -> echo compact-once" in preview
        assert "↑/↓ choose · Enter confirm" in preview
        assert all(not b.disabled for b in app.perm_buttons)
        for button in app.perm_buttons:
            assert_inside(button.region, app.size, f"compact {button.id}")
        assert app.focused is app.perm_buttons[0]
        assert app.chat_log.region.height >= 1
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

        # ---------- compact permission flow: keyboard Deny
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
        audit = app.db.recent_audit(5)
        assert audit[0]["target"] == "echo compact-deny" and audit[0]["decision"] == "denied"

        # ---------- compact modals fit inside 50x24 and use compact dialog styling
        await pilot.click("#btn-model")
        await wait_modal(app, pilot, ProviderScreen)
        dialog = app.screen.query_one("#provider-dialog")
        assert "compact" in dialog.classes
        assert_inside(dialog.region, app.size, "compact provider dialog")
        assert app.screen.query_one("#provider-dialog .dialog-subtitle").display is False
        await pilot.press("escape")
        await wait_modal_closed(app, pilot, ProviderScreen)

        await pilot.click("#btn-persona")
        await wait_modal(app, pilot, PersonaScreen)
        dialog = app.screen.query_one("#persona-dialog")
        assert "compact" in dialog.classes
        assert_inside(dialog.region, app.size, "compact persona dialog")
        await pilot.press("escape")
        await wait_modal_closed(app, pilot, PersonaScreen)

        await pilot.click("#btn-deps")
        await wait_modal(app, pilot, DepsScreen)
        dialog = app.screen.query_one("#deps-dialog")
        assert "compact" in dialog.classes
        assert_inside(dialog.region, app.size, "compact deps dialog")
        assert "Working (" in rendered(app.screen.query_one("#deps-content", Static))
        await pilot.click("#close")
        await wait_modal_closed(app, pilot, DepsScreen)

        # ---------- compact action buttons still work for graceful fallbacks
        await pilot.click("#btn-cam")
        await wait_for(lambda: "Camera unavailable" in flat_log(app), pilot, msg="compact cam")
        await pilot.click("#btn-stt")
        await wait_for(lambda: "STT unavailable" in flat_log(app), pilot, msg="compact stt")


# ------------------------------------------------------------------ compact 40x24
async def test_ui_compact_40x24_buttons_fit_and_permission_narrow(paths, tool_free_path):
    app = make_app(paths)
    async with app.run_test(size=(40, 24)) as pilot:
        await start(app, pilot)

        assert app._compact is True
        assert "compact" in app.actions.classes and "cols-2" in app.actions.classes
        assert_action_buttons_inside(app)
        assert_inside(app.status_bar.region, app.size, "narrow status")
        assert_inside(app.input.region, app.size, "narrow prompt")
        assert_inside(app.send_button.region, app.size, "narrow send")
        assert app.hints.display is False
        assert app.chat_log.region.height >= 1
        dev = app.query_one("#device-panel")
        assert_inside(dev.region, app.size, "narrow device")

        # narrow modal fits
        await pilot.click("#btn-model")
        await wait_modal(app, pilot, ProviderScreen)
        dialog = app.screen.query_one("#provider-dialog")
        assert "compact" in dialog.classes
        assert_inside(dialog.region, app.size, "narrow provider dialog")
        await pilot.press("escape")
        await wait_modal_closed(app, pilot, ProviderScreen)

        # narrow permission buttons use zero padding and do not overflow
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
async def test_ui_resize_switches_layouts(paths, tool_free_path):
    app = make_app(paths)
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        assert app._compact is False
        assert "cols-6" in app.actions.classes and app.actions.region.height == 2

        await pilot.resize_terminal(50, 24)
        await wait_for(lambda: app._compact and app.size.width == 50, pilot, msg="resize 50")
        await pilot.pause(0.05)
        assert "cols-2" in app.actions.classes and "compact" in app.actions.classes
        assert app.actions.region.height == 6
        assert app.hints.display is False
        assert_action_buttons_inside(app)

        await pilot.resize_terminal(80, 30)
        await wait_for(lambda: app._compact and app.size.width == 80, pilot, msg="resize 80")
        await pilot.pause(0.05)
        assert "cols-3" in app.actions.classes
        assert app.actions.region.height == 4
        assert_action_buttons_inside(app)

        await pilot.resize_terminal(190, 40)
        await wait_for(lambda: not app._compact and app.size.width == 190, pilot, msg="resize 190")
        await pilot.pause(0.05)
        assert "cols-11" in app.actions.classes and "wide" in app.actions.classes
        assert app.actions.region.height == 1
        assert app.hints.display is True
        assert_action_buttons_inside(app)
        dev = app.query_one("#device-panel")
        assert app.chat_log.region.right <= dev.region.x

        await pilot.resize_terminal(100, 30)
        await wait_for(lambda: not app._compact and app.size.width == 100, pilot, msg="resize 100")
        await pilot.pause(0.05)
        assert "cols-4" in app.actions.classes
        assert app.actions.region.height == 3
        assert_action_buttons_inside(app)

        await pilot.resize_terminal(120, 36)
        await wait_for(lambda: not app._compact and app.size.width == 120, pilot, msg="resize 120")
        await pilot.pause(0.05)
        assert "cols-6" in app.actions.classes and app.actions.region.height == 2
        assert_action_buttons_inside(app)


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
        # app still usable: slash help works
        await submit(app, pilot, "/help")
        await wait_for(lambda: "Slash commands" in flat_log(app), pilot, msg="help after config error")


# ------------------------------------------------------ home / settings / history
async def test_ui_home_logo_options_and_exit(seeded, tool_free_path):
    app = make_app(seeded, {"ui": {"show_home": True}})
    async with app.run_test(size=(120, 36)) as pilot:
        await wait_modal(app, pilot, HomeScreen)
        logo = app.screen.query_one("#friday-logo").render()
        assert "██" in logo.plain
        assert "JUST A RATHER VERY INTELLIGENT SYSTEM" in logo.plain
        assert logo.spans, "logo should use colored styles"
        buttons = list(app.screen.query("Button"))
        assert [b.id for b in buttons] == ["home-new", "home-history", "home-settings", "home-exit"]
        labels = " ".join(str(b.label) for b in buttons)
        assert "New Chat" in labels and "History" in labels and "Settings" in labels and "Exit" in labels
        for b in buttons:
            assert_inside(b.region, app.screen.size, f"home button {b.id}")

        # keyboard navigation & number shortcut
        assert app.focused is buttons[0]
        await pilot.press("down")
        await wait_for(lambda: app.focused is buttons[1], pilot, msg="home down")
        await pilot.press("up")
        await wait_for(lambda: app.focused is buttons[0], pilot, msg="home up")
        await pilot.press("3")
        await wait_modal(app, pilot, MenuScreen)
        assert "LLM (LLM Settings)" in " ".join(o.prompt for o in app.screen.query_one("#menu-list").options)
        await pilot.press("escape")
        await wait_modal_closed(app, pilot, MenuScreen)
        assert app.focused is app.input

        # /home works from chat, and Exit closes the app
        await submit(app, pilot, "/home")
        await wait_modal(app, pilot, HomeScreen)
        await pilot.click("#home-exit")
        await wait_for(lambda: not app.is_running, pilot, msg="app exited from home")


async def test_ui_home_new_chat_and_history_resume(seeded, tool_free_path):
    old = "ses-old-test"
    app = make_app(seeded, {"ui": {"show_home": True}})
    async with app.run_test(size=(100, 32)) as pilot:
        await start(app, pilot)
        await wait_modal(app, pilot, HomeScreen)
        # seed a previous session in the same DB before choosing History
        app.db.add_message(old, "user", "What was my blue robot called?")
        app.db.add_message(old, "assistant", "It was called Bolt.")
        await pilot.click("#home-history")
        await wait_modal(app, pilot, HistoryScreen)
        opts = list(app.screen.query_one("#history-list").options)
        assert any(o.id == old and "blue robot" in o.prompt for o in opts)
        for i, o in enumerate(opts):
            if o.id == old:
                app.screen.query_one("#history-list").highlighted = i
                break
        await pilot.press("enter")
        await wait_modal_closed(app, pilot, HistoryScreen)
        assert app.session_id == old
        assert "What was my blue robot called?" in flat_log(app)
        assert "It was called Bolt." in flat_log(app)

        await submit(app, pilot, "/new")
        await wait_for(lambda: app.session_id != old, pilot, msg="new session")
        assert "New chat started" in flat_log(app)
        assert "It was called Bolt." not in flat_log(app)

        await submit(app, pilot, "/history")
        await wait_modal(app, pilot, HistoryScreen)
        await pilot.click("#new-chat")
        await wait_modal_closed(app, pilot, HistoryScreen)
        assert app.session_id != old


async def test_ui_settings_submenus_llm_default_model_and_theme(seeded, tool_free_path):
    app = make_app(seeded, {"ui": {"show_home": False, "theme": "textual-dark"}})
    async with app.run_test(size=(110, 34)) as pilot:
        await start(app, pilot)

        await submit(app, pilot, "/settings")
        await wait_modal(app, pilot, MenuScreen)
        opts = [o.prompt for o in app.screen.query_one("#menu-list").options]
        assert "LLM (LLM Settings)" in opts[0]
        assert "Default Model (LLM, API Model)" in opts[1]
        assert "Theme" in opts[2]

        # 1) LLM Settings -> temperature
        await pilot.press("enter")
        await wait_for(
            lambda: "LLM Settings" in app.screen.query_one(".dialog-title").render().plain,
            pilot,
            msg="LLM Settings",
        )
        llm_opts = [o.prompt for o in app.screen.query_one("#menu-list").options]
        assert any("Temperature" in o for o in llm_opts)
        await pilot.press("down")
        await pilot.press("down")
        await pilot.press("enter")
        await wait_modal(app, pilot, ValueScreen)
        app.screen.query_one("#value-input", Input).value = "0.7"
        await pilot.click("#apply")
        await wait_modal_closed(app, pilot, ValueScreen)
        assert app.cfg["caps"]["temperature"] == 0.7
        assert "Setting → temperature = 0.7" in flat_log(app)
        import json

        saved = json.loads((seeded.data_dir / "config.json").read_text(encoding="utf-8"))
        assert saved["caps"]["temperature"] == 0.7

        # 2) Default Model submenu
        await submit(app, pilot, "/settings")
        await wait_modal(app, pilot, MenuScreen)
        await pilot.press("down")  # Default Model
        await pilot.press("enter")
        await wait_for(
            lambda: "Default Model" in app.screen.query_one(".dialog-title").render().plain,
            pilot,
            msg="Default Model",
        )
        dm_opts = [o.prompt for o in app.screen.query_one("#menu-list").options]
        assert "Local LLM (GGUF via llama-server)" in dm_opts[0]
        assert "API Model" in dm_opts[1]
        await pilot.press("down")
        await pilot.press("enter")
        await wait_for(
            lambda: "API Model" in app.screen.query_one(".dialog-title").render().plain,
            pilot,
            msg="API Model menu",
        )
        await pilot.press("escape")
        await wait_for(
            lambda: "Default Model" in app.screen.query_one(".dialog-title").render().plain,
            pilot,
            msg="back to Default Model",
        )
        await pilot.press("escape")
        await wait_for(
            lambda: "Settings" in app.screen.query_one(".dialog-title").render().plain,
            pilot,
            msg="back to Settings",
        )

        # 3) Theme
        await pilot.press("down")
        await pilot.press("down")
        await pilot.press("enter")
        await wait_for(
            lambda: "Theme" in app.screen.query_one(".dialog-title").render().plain,
            pilot,
            msg="Theme menu",
        )
        ol = app.screen.query_one("#menu-list", OptionList)
        for i, o in enumerate(ol.options):
            if o.id == "monokai":
                ol.highlighted = i
                break
        await pilot.press("enter")
        await wait_modal_closed(app, pilot, MenuScreen)
        assert app.theme == "monokai"
        saved = json.loads((seeded.data_dir / "config.json").read_text(encoding="utf-8"))
        assert saved["ui"]["theme"] == "monokai"
        assert "Theme → monokai" in flat_log(app)


def test_logo_fits_narrow_and_wide():
    for width, marker in ((120, "███████╗"), (50, " ___ ____ _____"), (34, "╔═╗")):
        text = friday_logo_text(width)
        assert text.spans and marker in text.plain
        for line in text.plain.splitlines():
            assert len(line) <= width - 2, (width, line)


async def test_ui_no_tts_error_spam_after_replies_when_tts_missing(seeded, tool_free_path):
    app = make_app(seeded, {"voice": {"muted": False}})
    async with app.run_test(size=(120, 36)) as pilot:
        await start(app, pilot)
        await submit(app, pilot, "hello there")
        await wait_for(lambda: "FRIDAY:" in flat_log(app), pilot, msg="mock reply")
        assert "TTS unavailable" not in flat_log(app)
        # Explicit Speak Last still gives the actionable hint.
        await pilot.click("#btn-speak")
        await wait_for(lambda: "TTS unavailable" in flat_log(app), pilot, msg="manual TTS hint")


async def test_ui_home_compact_and_theme_persisted_across_launch(seeded, tool_free_path):
    app = make_app(seeded, {"ui": {"show_home": True}})
    async with app.run_test(size=(40, 24)) as pilot:
        await wait_modal(app, pilot, HomeScreen)
        logo = app.screen.query_one("#friday-logo").render().plain
        assert " ___ ____ _____" in logo
        for line in logo.splitlines():
            assert len(line) <= 38
        for b in app.screen.query("Button"):
            assert_inside(b.region, app.screen.size, f"narrow home {b.id}")
        await pilot.click("#home-settings")
        await wait_for(lambda: isinstance(app.screen, MenuScreen), pilot, msg="compact settings")
        await pilot.press("down")
        await pilot.press("down")
        await pilot.press("enter")
        await wait_for(lambda: "Theme" in app.screen.query_one(".dialog-title").render().plain, pilot, msg="theme")
        ol = app.screen.query_one("#menu-list", OptionList)
        for i, o in enumerate(ol.options):
            if o.id == "dracula":
                ol.highlighted = i
                break
        await pilot.press("enter")
        await wait_modal_closed(app, pilot, MenuScreen)
        assert app.theme == "dracula"

    # A fresh launch reads the saved theme from data/config.json.
    app2 = make_app(seeded, {"ui": {"show_home": False}})
    async with app2.run_test(size=(120, 36)) as pilot:
        await start(app2, pilot)
        assert app2.theme == "dracula"
