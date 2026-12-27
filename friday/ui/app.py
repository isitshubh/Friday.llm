"""FRIDAY Textual TUI: dark, command-driven, fresh-start screen, live RAM chart."""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.theme import Theme
from textual.widgets import Button, RichLog, Static, TextArea

from ..brief import build_daily_brief, count_workspace_files
from ..config import PROVIDER_NAMES, active_persona, active_provider
from ..deps import check_dependencies
from ..games import GameError, GameManager
from ..gguf import resolve_gguf, scan_gguf
from ..llm import ProviderError
from ..paths import Paths
from ..personas import PERSONAS, PERSONAS_BY_ID, get_persona, match_persona
from ..runtime import Runtime
from ..telemetry import is_local_storage
from ..tools import ToolResult, human_size
from ..types import ImagePart
from ..vision import prepare_image
from .modals import (
    deps_rich_text,
    format_capabilities_text,
    fresh_wordmark_text,
    highlighted_text,
    wrap_rich_text,
)
from .ramchart import RamChart

FRIDAY_THEME = Theme(
    name="friday-dark",
    primary="#7dcfff",
    secondary="#bb9af7",
    accent="#7dcfff",
    warning="#e0af68",
    error="#f7768e",
    success="#9ece6a",
    foreground="#e6edf3",
    background="#000000",
    surface="#0b0d10",
    panel="#0e1116",
    boost="#161b22",
    dark=True,
)


class PromptArea(TextArea):
    """Auto-growing multi-line prompt with Input-like ``value`` access.

    Enter submits to the app (Shift+Enter / Ctrl+J insert a newline). Textual's
    TextArea ``height: auto`` support makes the box expand with wrapped text up
    to the CSS max-height, then scroll internally.
    """

    class Submitted(Message):
        def __init__(self, prompt: "PromptArea") -> None:
            self.prompt = prompt
            super().__init__()

    def __init__(self, *, placeholder: str = "", id: str | None = None) -> None:
        super().__init__(
            "",
            id=id,
            placeholder=placeholder,
            soft_wrap=True,
            show_line_numbers=False,
            highlight_cursor_line=False,
            tab_behavior="focus",
            compact=True,
        )

    @property
    def value(self) -> str:
        return self.text

    @value.setter
    def value(self, text: str) -> None:
        self.load_text(text or "")
        self.cursor_to_end()

    def cursor_to_end(self) -> None:
        try:
            row = self.document.line_count - 1
            col = len(self.document.get_line(row))
        except Exception:
            row, col = 0, 0
        self.move_cursor((row, col))

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Submitted(self))
            return
        if event.key in ("shift+enter", "ctrl+j"):
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        await super()._on_key(event)

PERM_BUTTONS: list[tuple[str, str, str]] = [
    ("perm-once", "Approve Once", "once"),
    ("perm-session", "Always Allow for Session", "session"),
    ("perm-deny", "Deny", "deny"),
]
PERM_DECISIONS: dict[str, str] = {bid: decision for bid, _label, decision in PERM_BUTTONS}

HELP_TEXT = """Slash commands — all options are /commands (no option panels):
Chat & history
  /new                         new chat + Fresh Start screen (old chats stay in SQLite)
  /history [n|session_id]      list saved chats, or resume one by number/id
  /clear                       clear the chat view (SQLite history is kept)
Models, server & settings
  /models                      list every .gguf file in llm.local/
  /models <filename|stem|auto> hot-swap local GGUF model and restart llama-server
  /model [provider] [model]    list providers/models or hot-swap any provider
  /restart                     restart the local llama-server process
  /persona [name]              list personas or switch immediately
  /settings                    show current settings
  /set <key> <value>           temperature, context, max_tokens, low_ram, theme, compact_prompt, compact_tools
  /theme [name]                list themes or switch (saved)
Files, knowledge & live web
  /dir [subpath]               show FRIDAY's workspace/ absolute path + contents
  /workspace [path]            alias for /dir
  /search <query>              search indexed data.for.llm/ knowledge
  /scan                        rescan + index data.for.llm/
  /brief                       regenerate the Daily Brief
  /deps                        show Working / Not Working dependency lists inline
  /stats                       refresh device telemetry
  /web <query>                 live internet search (DuckDuckGo + Wikipedia fallback)
  /fetch <url>                 fetch readable text from a public web page
Games vs AI (14 local games — no LLM tokens needed)
  /games                       list all games with moves and examples
  /game [id] [move]            start a game, or show/move the active game
  /move <move>                 play a move in the active game
  /resign                      resign the active game (AI wins)
Bots (bots/classic/ and bots/automation/)
  /bots [classic|automation]   list saved bots
  /bot show <name>             show one bot definition
  /bot new <classic|automation> <name> [every <minutes>] :: <instructions>
                               create a bot (automation defaults to every 60 min)
  /bot run <name> [task]       run a bot now
  /bot schedule <name> <mins>  set an automation interval (0 = manual)
  /bot delete <name>           delete a bot
Tools, voice & camera
  /shell <cmd>                 run shell in workspace/ (asks permission)
  /python <code>               restricted Python sandbox (workspace-only)
  /remember <text>             store a long-term memory
  /open <url>                  open link in browser (asks permission)
  /download <url> [dest]       download into workspace/ (asks permission)
  /mute  /unmute  /speak  /listen  /cam
Session
  /capabilities                what FRIDAY can really do on this device
  /commands  /help             list every slash command here in chat
  /home                        new chat + Fresh Start screen (same as /new)
  /quit  /exit                 quit FRIDAY
Multi-line prompt: auto-grows up to 8 lines; Enter submits, Shift+Enter adds a newline.
Prefix autocomplete: type /he to see /help; Tab completes, Enter submits.
Ask naturally in chat too — FRIDAY can call workspace, knowledge, web, bots, shell/python tools;
sensitive actions enter the Permission Queue automatically (Approve Once / Always Allow for Session / Deny)."""

# (command, description) used by prefix autocomplete and the ctrl+p shortcut.
COMMAND_SPECS: list[tuple[str, str]] = [
    ("/new", "new chat + Fresh Start screen"),
    ("/history", "list saved chats or resume one"),
    ("/clear", "clear chat view (SQLite kept)"),
    ("/home", "new chat + Fresh Start screen"),
    ("/help", "list every slash command"),
    ("/commands", "list every slash command"),
    ("/capabilities", "what FRIDAY can really do"),
    ("/settings", "show current settings"),
    ("/set", "change a setting"),
    ("/theme", "list or switch theme"),
    ("/model", "list or hot-swap providers/models"),
    ("/models", "list or switch local GGUF models"),
    ("/restart", "restart local llama-server"),
    ("/persona", "list or switch persona"),
    ("/web", "live web search"),
    ("/fetch", "fetch readable text from a URL"),
    ("/games", "list all games vs AI"),
    ("/game", "start or play a game vs AI"),
    ("/move", "play a move in the active game"),
    ("/resign", "resign the active game"),
    ("/bots", "list saved bots"),
    ("/bot", "create/run/schedule/delete bots"),
    ("/dir", "show FRIDAY workspace path + contents"),
    ("/workspace", "alias for /dir"),
    ("/shell", "run shell in workspace (permission)"),
    ("/python", "restricted Python sandbox"),
    ("/search", "search indexed data.for.llm/"),
    ("/scan", "rescan knowledge base"),
    ("/brief", "regenerate Daily Brief"),
    ("/deps", "Working / Not Working dependency report"),
    ("/stats", "refresh telemetry"),
    ("/remember", "store a long-term memory"),
    ("/open", "open URL in browser (permission)"),
    ("/download", "download into workspace (permission)"),
    ("/mute", "mute TTS output"),
    ("/unmute", "unmute TTS output"),
    ("/speak", "speak last reply"),
    ("/listen", "speech-to-text into prompt"),
    ("/cam", "capture camera frame"),
    ("/quit", "quit FRIDAY"),
    ("/exit", "quit FRIDAY"),
]

CAPABILITIES_TEXT = """What FRIDAY can really do (working capabilities depend on /deps):
Chat with memory, live web (/web, /fetch), workspace control (/dir, /workspace),
knowledge base (data.for.llm/), reusable bots (bots/classic, bots/automation),
local model control (/models, /restart), games vs AI (/games, /game, /move, /resign),
Permission Queue (audit_log), restricted Python (/python), optional voice/camera,
and low-RAM safeguards. Run /capabilities for the full styled list."""


class FridayApp(App):
    CSS_PATH = "app.tcss"
    TITLE = "FRIDAY"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit", show=False, priority=True),
        Binding("ctrl+l", "clear_view", "Clear view", show=False),
        Binding("ctrl+p", "show_commands", "Commands", show=False, priority=True),
        Binding("shift+tab", "show_agents", "Agents", show=False, priority=True),
    ]

    def __init__(
        self,
        root=None,
        config_overrides: dict | None = None,
        transport=None,
        runtime: Runtime | None = None,
    ):
        super().__init__()
        try:
            self.register_theme(FRIDAY_THEME)
        except Exception:
            pass
        self._mounted = False
        self._widgets_ready = False
        self._perm_active = False
        self._perm_index = 0
        self._compact = False
        self._ticks = 0
        self._last_bot_check = time.monotonic()
        self._bot_checking = False
        self.busy = False
        self.startup_done = False
        self._live_text = ""
        self.last_assistant_text = ""
        self._tts_warned = False
        self.deps_report = None
        self.brief: dict | None = None
        self.perm_buttons: list[Button] = []
        self.runtime = runtime or Runtime(
            root=root,
            config_overrides=config_overrides,
            transport=transport,
            on_permission_change=self._on_permission_change,
        )
        self.paths: Paths = self.runtime.paths
        self.cfg = self.runtime.cfg
        self.db = self.runtime.db
        self.kb = self.runtime.kb
        self.router = self.runtime.router
        self.queue = self.runtime.queue
        self.agent = self.runtime.agent
        self.tools = self.runtime.tools
        self.voice = self.runtime.voice
        self.bots = self.runtime.bots
        self.session_id = self.runtime.session_id
        self.games = GameManager()
        self._fresh = True
        self._welcome_logged = False
        self._local_started_note = ""
        self._startup_errors: list[str] = []
        self._active_input: PromptArea | None = None
        self._suggest_matches: list[tuple[str, str]] = []
        self._suggest_prefix = ""
        self._suggest_index = -1
        self._completing = False
        self._suggest_completed_value: str | None = None
        self._session_started = time.monotonic()
        self._gen_chars = 0
        self._gen_seconds = 0.0

    @property
    def input(self) -> PromptArea:
        """Currently focused prompt widget (Fresh Start or Active screen)."""
        if self._active_input is None:
            raise RuntimeError("prompt widget is not mounted yet")
        return self._active_input

    # ------------------------------------------------------------------ compose
    def compose(self) -> ComposeResult:
        with Container(id="root"):
            with Horizontal(id="body"):
                with Vertical(id="main-column"):
                    # ---------------- Screen 1: Fresh Start
                    with Vertical(id="fresh-screen"):
                        with Vertical(id="fresh-center"):
                            yield Static(id="fresh-logo")
                            with Vertical(id="fresh-composer"):
                                yield PromptArea(
                                    placeholder='Ask anything... "What is the tech stack of this project"',
                                    id="fresh-prompt",
                                )
                                yield Static(id="fresh-meta")
                            with Horizontal(id="fresh-status"):
                                yield Static(id="fresh-path")
                                yield Static(id="fresh-hints")
                            yield Static(id="fresh-suggestions")
                    # ---------------- Screen 2: Active conversation
                    with Vertical(id="active-screen"):
                        yield Static(id="conversation-header")
                        yield RichLog(
                            id="chat-log",
                            max_lines=int(self.cfg.get("ui", {}).get("log_max_lines", 500)),
                            wrap=True,
                            highlight=False,
                            markup=False,
                            auto_scroll=True,
                        )
                        yield Static(id="live-response")
                        yield Static(id="cmd-suggestions")
                        yield Static(id="runtime-metrics")
                        with Vertical(id="composer"):
                            yield PromptArea(
                                placeholder="type a message or /command...",
                                id="prompt",
                            )
                            yield Static(id="composer-footer")
                with Vertical(id="side-panel"):
                    yield RamChart(id="ram-chart")
                    with VerticalScroll(id="device-scroll"):
                        yield Static(id="device-details")
            with Vertical(id="permission-panel"):
                yield Static("Queue empty — no pending approvals.", id="permission-preview")
                with Horizontal(id="permission-buttons"):
                    for bid, label, _decision in PERM_BUTTONS:
                        yield Button(label, id=bid, compact=True, disabled=True)

    # ----------------------------------------------------------------- lifecycle
    async def on_mount(self) -> None:
        self.root_container = self.query_one("#root", Container)
        self.body = self.query_one("#body", Horizontal)
        self.main_column = self.query_one("#main-column", Vertical)
        self.fresh_screen = self.query_one("#fresh-screen", Vertical)
        self.fresh_center = self.query_one("#fresh-center", Vertical)
        self.fresh_logo = self.query_one("#fresh-logo", Static)
        self.fresh_composer = self.query_one("#fresh-composer", Vertical)
        self.fresh_prompt = self.query_one("#fresh-prompt", PromptArea)
        self.fresh_meta = self.query_one("#fresh-meta", Static)
        self.fresh_status = self.query_one("#fresh-status", Horizontal)
        self.fresh_path = self.query_one("#fresh-path", Static)
        self.fresh_hints = self.query_one("#fresh-hints", Static)
        self.fresh_suggestions = self.query_one("#fresh-suggestions", Static)
        self.active_screen = self.query_one("#active-screen", Vertical)
        self.conversation_header = self.query_one("#conversation-header", Static)
        self.chat_log = self.query_one("#chat-log", RichLog)
        self.live = self.query_one("#live-response", Static)
        self.cmd_suggestions = self.query_one("#cmd-suggestions", Static)
        self.runtime_metrics = self.query_one("#runtime-metrics", Static)
        self.composer = self.query_one("#composer", Vertical)
        self.prompt = self.query_one("#prompt", PromptArea)
        self.composer_footer = self.query_one("#composer-footer", Static)
        self.side_panel = self.query_one("#side-panel", Vertical)
        self.ram_chart = self.query_one("#ram-chart", RamChart)
        self.device_details = self.query_one("#device-details", Static)
        self.permission_panel = self.query_one("#permission-panel", Vertical)
        self.permission_preview = self.query_one("#permission-preview", Static)
        self.perm_buttons = [self.query_one(f"#{bid}", Button) for bid, _, _ in PERM_BUTTONS]
        self.perm_buttons_bar = self.query_one("#permission-buttons", Horizontal)
        self._active_input = self.fresh_prompt
        self._widgets_ready = True
        theme = str(self.cfg.get("ui", {}).get("theme") or "friday-dark")
        if theme in self.available_themes:
            self.theme = theme
        elif "friday-dark" in self.available_themes:
            self.theme = "friday-dark"
        self.live.display = False
        self.permission_panel.display = False
        self.fresh_suggestions.display = False
        self.cmd_suggestions.display = False
        # Fresh Start always opens a new chat. Old conversations stay in SQLite
        # and can be resumed explicitly with /history.
        if bool(self.db.recent_messages(self.session_id, limit=1)):
            sid = self.db.new_session()
            self.runtime.set_session(sid)
            self.session_id = sid
        self.games.reset()
        self._welcome_logged = False
        self._startup_errors = []
        self._refresh_layout_state()
        self._apply_layout(self.size.width, self.size.height)
        self._show_fresh(focus=False)

        # ---- startup sequence (runs on every launch; never aborts) ----------
        if self.cfg.get("_config_error"):
            self._startup_error(self.cfg["_config_error"])
        self.runtime.telemetry.refresh()
        self.runtime.refresh_capabilities()
        try:
            self.kb.rescan()  # auto-index new/modified files before the brief
        except Exception as exc:  # never abort startup on a knowledge problem
            self._startup_error(f"Knowledge scan failed: {type(exc).__name__}: {exc}")
        # Auto-start the local GGUF server if the active provider needs it and it is down.
        local_started = await self.runtime.ensure_local_model()
        if local_started:
            self._local_started_note = (
                f"Local GGUF server started automatically on port "
                f"{self.cfg.get('gguf', {}).get('port', 8080)}."
            )
        if self.runtime._llama_error:
            self._startup_error(self.runtime._llama_error)
        self.deps_report = await check_dependencies(self.paths, self.cfg, self.router)
        self.brief = build_daily_brief(self.db, self.paths, self.cfg, mark_seen=True)
        # Startup errors stay buffered on Fresh Start and surface on the first
        # transition to the Active Conversation screen.

        self._mounted = True
        self._last_bot_check = time.monotonic()
        self._sync_permission_panel()
        self._refresh_status()
        self._refresh_device_panel()
        if not self._compact:
            self.runtime.telemetry.refresh_ram()
            self._sample_ram()
        self.set_interval(1.0, self._tick)
        self.startup_done = True
        if not self.input.disabled:
            self.input.focus()

    async def on_unmount(self) -> None:
        try:
            await self.runtime.aclose()
        except Exception:
            pass

    async def on_resize(self, event: events.Resize) -> None:
        if self._widgets_ready:
            self._apply_layout(event.size.width, event.size.height)

    def _refresh_layout_state(self) -> None:
        room = self._main_width()
        if room >= 34:
            label = "FRIDAY Termux assistant build "
        elif room >= 14:
            label = "FRIDAY assistant "
        else:
            label = "FRIDAY "
        self.conversation_header.update(
            Text.assemble(
                (label, "bold #f8fafc"),
                ("+", "bold #6b7280"),
            )
        )

    # -------------------------------------------------------------------- layout
    def _main_width(self, width: int | None = None) -> int:
        total = self.size.width if width is None else width
        panel = 0 if (self._compact or self._fresh) else 38
        return total - panel

    def _side_panel_visible(self, width: int | None = None) -> bool:
        total = self.size.width if width is None else width
        compact_width = int(self.cfg.get("ui", {}).get("compact_width", 100))
        # Fresh Start stays a focused full-width screen: no side panel/scroll.
        return total >= compact_width and not self._fresh

    def _apply_layout(self, width: int, height: int) -> None:
        if not self._widgets_ready:
            return
        compact_width = int(self.cfg.get("ui", {}).get("compact_width", 100))
        compact = width < compact_width
        was_compact = self._compact
        self._compact = compact
        self.root_container.set_class(compact, "compact")
        self.root_container.set_class(not compact, "wide")
        self.body.set_class(compact, "compact")
        self.body.set_class(not compact, "wide")
        show_side = self._side_panel_visible(width)
        was_side_visible = self.side_panel.display
        self.side_panel.display = show_side
        self.body.set_class(not show_side, "no-side")
        if self.perm_buttons:
            self.perm_buttons[1].label = "Always Allow" if compact else "Always Allow for Session"
        if self.perm_buttons_bar is not None:
            self.perm_buttons_bar.set_class(width < 44, "narrow")
        # Prompt placeholder shortens automatically on narrow screens.
        full_placeholder = 'Ask anything... "What is the tech stack of this project"'
        short_placeholder = "Ask anything..."
        self.fresh_prompt.placeholder = full_placeholder if self._main_width(width) >= 60 else short_placeholder
        self._update_fresh_logo(width, height)
        self._update_fresh_status(width)
        if show_side and (was_compact or not was_side_visible):
            try:
                self.runtime.telemetry.refresh_ram()
                self._sample_ram()
            except Exception:
                pass
        self._refresh_layout_state()
        self._refresh_status()
        self._sync_permission_panel()

    def _show_fresh(self, focus: bool = True) -> None:
        self._fresh = True
        self.active_screen.display = False
        self.fresh_screen.display = True
        self._active_input = self.fresh_prompt
        self._clear_suggestions()
        if self._widgets_ready:
            self._apply_layout(self.size.width, self.size.height)
        if focus and self._widgets_ready and not self._perm_active and not self.fresh_prompt.disabled:
            self.fresh_prompt.focus()

    def _show_active(self, focus: bool = True, welcome: bool = True) -> None:
        was_fresh = self._fresh
        self._fresh = False
        self.fresh_screen.display = False
        self.active_screen.display = True
        self._active_input = self.prompt
        self._clear_suggestions()
        if self._widgets_ready:
            self._apply_layout(self.size.width, self.size.height)
            if welcome and not self._welcome_logged:
                self._log_welcome_diagnostics()
        if focus and self._widgets_ready and not self._perm_active and not self.prompt.disabled:
            self.prompt.focus()
        if was_fresh:
            self._refresh_metrics()

    def _log_capabilities(self) -> None:
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append_text(format_capabilities_text(getattr(self, "deps_report", None)))
        self._write_log(t)

    def _log_welcome_diagnostics(self) -> None:
        if self._welcome_logged:
            return
        self._welcome_logged = True
        for err in self._startup_errors:
            self._log_error(err)
        self._startup_errors.clear()
        if self._local_started_note:
            self._log_system(self._local_started_note)
        # Clean, compact startup digest: detailed lists stay available via
        # /capabilities, /deps and /brief instead of flooding the screen.
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append("FRIDAY ready", style="bold #7dcfff")
        _pid, model = self.router.current()
        if model:
            t.append(f" · {model}", style="#9ca3af")
        t.append("\n")
        if self.deps_report is not None:
            report = self.deps_report
            t.append("  Dependency Check: ", style="bold")
            t.append(
                f"Working ({len(report.working)}) · Not Working ({len(report.not_working)})",
                style="#9ca3af",
            )
            t.append(" — /deps for details\n", style="dim")
        if self.brief is not None:
            t.append("  Daily Brief: ", style="bold #e0af68")
            t.append(self.brief["summary"] + "\n", style="#c9d1d9")
            for line in self.brief.get("details", []):
                style = "italic" if line.endswith(":") else "dim"
                t.append("    " + line + "\n", style=style)
        t.append("  Commands: ", style="bold #7dcfff")
        t.append("/help · /capabilities · /deps · /brief", style="#9ca3af")
        self._write_log(t)

    def _refresh_metrics(self) -> None:
        if not self._widgets_ready or not hasattr(self, "runtime_metrics"):
            return
        pid, model = self.router.current()
        model = model or "unset"
        limit = max(4, min(24, self._main_width() - 34))
        if len(model) > limit:
            model = model[: max(1, limit - 1)] + "…"
        elapsed = max(0, int(time.monotonic() - self._session_started))
        hours, rem = divmod(elapsed, 3600)
        minutes, seconds = divmod(rem, 60)
        elapsed_txt = f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"
        tok_s = (self._gen_chars / 4.0 / self._gen_seconds) if self._gen_seconds > 0.05 else 0.0
        t = Text()
        t.append("Build", style="bold #7dcfff")
        t.append(" · ", style="#4b5563")
        t.append(model, style="#c9d1d9")
        t.append(" · ", style="#4b5563")
        t.append(elapsed_txt, style="#9ca3af")
        t.append(" · ", style="#4b5563")
        t.append(f"{tok_s:.1f} tok/s", style="#9ca3af")
        self.runtime_metrics.update(t)

    def _short_model(self, limit: int) -> str:
        _pid, model = self.router.current()
        model = model or "unset"
        return model if len(model) <= limit else model[: max(1, limit - 1)] + "…"

    def _update_fresh_logo(self, width: int | None = None, height: int | None = None) -> None:
        if not hasattr(self, "fresh_logo"):
            return
        available = max(8, self._main_width(width) - 2)
        row_count = self.size.height if height is None else height
        self.fresh_logo.update(fresh_wordmark_text(available, height=row_count))

    def _git_branch(self) -> str:
        here = Path.cwd().resolve()
        for folder in (here, *here.parents):
            git = folder / ".git"
            if not git.exists():
                continue
            head = git / "HEAD"
            try:
                raw = head.read_text(encoding="utf-8").strip()
            except OSError:
                return ""
            if raw.startswith("ref:"):
                return raw.split("/")[-1]
            return raw[:7]
        return ""

    def _cwd_git_label(self) -> str:
        try:
            cwd = Path.cwd().resolve()
            home = Path.home().resolve()
            if cwd == home:
                shown = "~"
            elif home in cwd.parents:
                shown = "~/" + cwd.relative_to(home).as_posix()
            else:
                shown = str(cwd)
        except Exception:
            shown = str(self.paths.root)
        branch = self._git_branch()
        return f"{shown}:{branch}" if branch else shown

    def _update_fresh_status(self, width: int | None = None) -> None:
        if not hasattr(self, "fresh_path"):
            return
        total = self.size.width if width is None else width
        avail = max(6, self._main_width(total) - 4)
        path = self._cwd_git_label()
        if avail >= 72:
            hints = "shift+tab agents   ctrl+p commands"
        elif avail >= 48:
            hints = "shift+tab agents  ctrl+p commands"
        elif avail >= 30:
            hints = "ctrl+p commands"
        else:
            hints = "ctrl+p cmds"
        room = max(4, avail - len(hints) - 2)
        if avail < 22:
            path = ""
        elif len(path) > room:
            path = path[: max(1, room - 1)] + "…"
        self.fresh_path.update(Text(path, style="#6b7280"))
        h = Text()
        parts = hints.split(" ")
        for idx, part in enumerate(parts):
            if idx:
                h.append(" ")
            if part in ("shift+tab", "ctrl+p"):
                h.append(part, style="bold #f8fafc")
            elif part in ("agents", "commands", "cmds"):
                h.append(part, style="#9ca3af")
            else:
                h.append(part, style="#9ca3af")
        self.fresh_hints.update(h)

    # ---------------------------------------------------------------- callbacks
    def _on_permission_change(self) -> None:
        if not self._mounted:
            return
        try:
            self.call_later(self._sync_permission_panel)
        except Exception:
            pass

    def _tick(self) -> None:
        if not self._mounted:
            return
        if bool(self.queue.pending) != self._perm_active:
            self._sync_permission_panel()
        self._ticks += 1
        if not self._compact:
            try:
                self.runtime.telemetry.refresh_ram()
                self._sample_ram()
            except Exception:
                pass
            if self._ticks % 5 == 0:
                self._refresh_device_panel()
        self._refresh_metrics()
        interval = float(self.cfg.get("bots", {}).get("auto_check_seconds", 15.0))
        now = time.monotonic()
        if now - self._last_bot_check >= max(1.0, interval):
            self._last_bot_check = now
            if not self._bot_checking and not self.busy:
                try:
                    has_automation = bool(self.bots.list("automation"))
                except Exception:
                    has_automation = False
                if has_automation:
                    self._bot_checking = True
                    self.run_worker(self._run_due_bots(), group="bots")

    def _sample_ram(self) -> None:
        if not hasattr(self, "ram_chart"):
            return
        info = self.runtime.telemetry.info
        if (
            info.ram_total_mb is not None
            and info.ram_avail_mb is not None
            and info.ram_used_mb is not None
            and info.ram_used_percent is not None
        ):
            self.ram_chart.add_sample(info.ram_used_percent, info.ram_used_mb, info.ram_total_mb)
        else:
            self.ram_chart.add_sample(None, None, None)

    # ------------------------------------------------------------ text rendering
    @staticmethod
    def _fmt_time(iso: str | None) -> str:
        if not iso:
            return datetime.now().strftime("%H:%M")
        try:
            return datetime.fromisoformat(iso).astimezone().strftime("%H:%M")
        except (ValueError, TypeError):
            return "??:??"

    def _now(self) -> str:
        return datetime.now().strftime("%H:%M")

    def _log_width(self) -> int:
        """Character width of the chat log content area (fallback before layout).

        The scrollable width excludes the vertical scrollbar, so pre-wrapped
        lines are never re-wrapped by RichLog and hanging indents stay intact.
        """
        width = 0
        try:
            width = int(self.chat_log.scrollable_content_region.width)
        except Exception:
            width = 0
        if width <= 0:
            try:
                width = max(0, int(self.chat_log.content_region.width) - 1)
            except Exception:
                width = 0
        if width <= 0:
            width = max(8, self._main_width() - 5)
        return max(8, width)

    def _write_log(self, t: Text) -> None:
        """Write styled text wrapped cleanly to the chat log width."""
        self.chat_log.write(wrap_rich_text(t, self._log_width()))

    def _log_user(self, text: str) -> None:
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append("You: ", style="bold #7dcfff")
        t.append(text, style="#c0caf5")
        self.chat_log.write(t)

    def _log_assistant(self, text: str) -> None:
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append("FRIDAY: ", style="bold #9ece6a")
        t.append(text)
        self.chat_log.write(t)

    def _log_system(self, text: str) -> None:
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append("· ", style="bold #bb9af7")
        t.append(text, style="italic")
        self.chat_log.write(t)

    def _log_error(self, text: str) -> None:
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append("✗ ", style="bold #f7768e")
        t.append(text, style="#f7768e")
        self.chat_log.write(t)

    def _startup_error(self, text: str) -> None:
        if self._fresh and not self._welcome_logged:
            self._startup_errors.append(text)
            return
        self._log_error(text)

    def _log_block(self, header: str, body: str, ok: bool = True) -> None:
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append(header + "\n", style="bold #7aa2f7" if ok else "bold #f7768e")
        t.append(body)
        self.chat_log.write(t)

    def _log_tool_call(self, name: str, args: dict) -> None:
        rendered = json.dumps(args, ensure_ascii=False)
        if len(rendered) > 160:
            rendered = rendered[:159] + "…"
        self._log_system(f"tool → {name} {rendered}")

    def _show_home_banner(self) -> None:
        """Compatibility alias: /home also starts a fresh new chat."""
        self._new_chat()

    def _log_deps_report(self) -> None:
        report = self.deps_report
        if report is None:
            return
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append("Dependency Check\n", style="bold")
        t.append_text(deps_rich_text(report))
        self._write_log(t)

    def _log_brief(self, brief: dict) -> None:
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append("Daily Brief: ", style="bold #e0af68")
        t.append(brief["summary"] + "\n")
        for line in brief["details"]:
            style = "italic" if line.endswith(":") else "dim"
            t.append("  " + line + "\n", style=style)
        self._write_log(t)

    def _load_history_to_log(self) -> None:
        rows = self.db.recent_messages(
            self.session_id, limit=int(self.cfg["caps"].get("max_history_messages", 12))
        )
        for row in rows:
            t = Text()
            t.append(f"[{self._fmt_time(row['created_at'])}] ", style="dim")
            if row["role"] == "user":
                t.append("You: ", style="bold #7dcfff")
                t.append(row["content"], style="#c0caf5")
            else:
                t.append("FRIDAY: ", style="bold #9ece6a")
                t.append(row["content"])
            self.chat_log.write(t)
        if rows:
            self._log_system(f"Restored {len(rows)} message(s) from session {self.session_id}.")

    # -------------------------------------------------------------- status panels
    def _refresh_status(self) -> None:
        if not self._widgets_ready:
            return
        _pid, model = self.router.current()
        model = model or "unset"
        limit = max(4, min(24, self._main_width() - 26))
        short = model if len(model) <= limit else model[: max(1, limit - 1)] + "…"
        label = Text.assemble(
            ("Build", "bold #7dcfff"),
            (" · ", "#4b5563"),
            (f"{short} Friday", "#9ca3af"),
        )
        if hasattr(self, "fresh_meta"):
            self.fresh_meta.update(label)
        if hasattr(self, "composer_footer"):
            self.composer_footer.update(label)
        self._refresh_metrics()

    def _db_size(self) -> int:
        total = 0
        for suffix in ("", "-wal", "-shm"):
            p = self.paths.db_path.with_name(self.paths.db_path.name + suffix)
            try:
                total += p.stat().st_size
            except OSError:
                pass
        return total

    def _refresh_device_panel(self) -> None:
        info = self.runtime.telemetry.info
        pid, model = self.router.current()
        persona = get_persona(active_persona(self.cfg))
        kstats = self.db.knowledge_stats()
        scan = scan_gguf(self.paths)
        ws_files = count_workspace_files(self.paths)
        local_ok = is_local_storage(self.paths.db_path)
        stats = self.db.stats()
        caps = self.cfg["caps"]
        camera = self.runtime.camera
        cam_text = camera.description if camera.available else f"not available ({camera.reason})"
        pending = len(self.queue.pending)
        try:
            classic_bots = len(self.bots.list("classic"))
            automation_bots = len(self.bots.list("automation"))
        except Exception:
            classic_bots = automation_bots = 0
        lines: list[tuple[str, str]] = [
            ("OS:", info.os_line),
            ("RAM:", info.ram_line),
            ("Storage:", info.storage_line),
            ("Provider:", f"{PROVIDER_NAMES.get(pid, pid)} · {model}"),
            ("Persona:", persona.name),
            ("Voice:", self.voice.status_line()),
            ("Camera:", cam_text),
            (
                "Caps:",
                f"img<={caps['max_image_px']}px | ctx<={caps['context_window']} | out<={caps['max_output_chars']}c"
                + (" | low-RAM" if self.cfg.get("_low_ram_active") else ""),
            ),
            (
                "DB:",
                f"data/friday.sqlite (local {'OK' if local_ok else 'WARN'}, {human_size(self._db_size())}, "
                f"{stats['messages']} msgs, {stats['memories']} memories)",
            ),
            ("Knowledge:", f"data.for.llm/ ({kstats['docs']} docs, {kstats['chunks']} chunks, {kstats['new']} new)"),
            ("Sandbox:", f"workspace/ (full RW access, {ws_files} files)"),
            ("Models:", f"llm.local/ ({len(scan.models)} GGUF, {len(scan.projectors)} mmproj)"),
            ("Bots:", f"bots/ ({classic_bots} classic, {automation_bots} automation)"),
            ("Queue:", f"{pending} pending approval" + ("s" if pending != 1 else "")),
        ]
        t = Text()
        for label, value in lines:
            t.append(f"{label:<10}", style="bold #7aa2f7")
            t.append(value + "\n")
        self.device_details.update(t)

    # ----------------------------------------------------------- permission queue
    def _sync_permission_panel(self) -> None:
        if not self._mounted:
            return
        pending = self.queue.pending
        if pending:
            req = pending[0]
            self.permission_panel.display = True
            self.permission_panel.remove_class("empty")
            limit = 280 if self._compact else 1200
            preview = req.preview
            if len(preview) > limit:
                preview = preview[: limit - 3].rstrip() + "…"
            raw_lines = preview.split("\n")
            t = Text()
            for i, line in enumerate(raw_lines[:5]):
                if i:
                    t.append("\n")
                t.append(line, style="bold #e0af68" if i == 0 else "dim")
            if len(raw_lines) > 5:
                t.append(" …", style="dim")
            if len(pending) > 1:
                t.append(f"\n(+{len(pending) - 1} more queued)", style="dim")
            if self._compact:
                t.append("\n↑/↓ choose · Enter confirm", style="dim")
            self.permission_preview.update(t)
            for button in self.perm_buttons:
                button.disabled = False
            if not self._perm_active:
                self._perm_active = True
                self._perm_index = 0
                self.input.disabled = True
                self.perm_buttons[0].focus()
        else:
            self.permission_panel.display = False
            self.permission_panel.add_class("empty")
            self.permission_preview.update(Text("Queue empty — no pending approvals.", style="dim"))
            for button in self.perm_buttons:
                button.disabled = True
            if self._perm_active:
                self._perm_active = False
                self._perm_index = 0
                self.input.disabled = False
                self.input.focus()

    def _move_perm(self, delta: int) -> None:
        if not self.perm_buttons:
            return
        focused = self.focused
        idx = self.perm_buttons.index(focused) if focused in self.perm_buttons else self._perm_index
        self._perm_index = (idx + delta) % len(self.perm_buttons)
        self.perm_buttons[self._perm_index].focus()

    def _activate_perm(self) -> None:
        focused = self.focused
        idx = self.perm_buttons.index(focused) if focused in self.perm_buttons else self._perm_index
        self._resolve_permission(PERM_BUTTONS[idx][2])

    def _resolve_permission(self, decision: str) -> None:
        if not self.queue.pending:
            return
        req = self.queue.pending[0]
        self.queue.resolve(req.id, decision)
        self._sync_permission_panel()

    # ------------------------------------------------------- slash autocomplete
    def _suggestion_widget(self, widget: PromptArea) -> Static:
        return self.fresh_suggestions if widget.id == "fresh-prompt" else self.cmd_suggestions

    def _hide_suggestions_for(self, widget: PromptArea) -> None:
        target = self._suggestion_widget(widget)
        target.update("")
        target.display = False

    def _clear_suggestions(self) -> None:
        self._suggest_matches = []
        self._suggest_prefix = ""
        self._suggest_index = -1
        self._suggest_completed_value = None
        if self._widgets_ready and hasattr(self, "fresh_suggestions"):
            self.fresh_suggestions.display = False
            self.fresh_suggestions.update("")
            self.cmd_suggestions.display = False
            self.cmd_suggestions.update("")

    def _render_suggestions(
        self,
        widget: PromptArea,
        prefix: str,
        matches: list[tuple[str, str]],
        selected: int = -1,
    ) -> None:
        target = self._suggestion_widget(widget)
        if not matches:
            target.display = False
            target.update("")
            return
        limit = 8
        t = Text()
        t.append(
            f"Commands starting with '{prefix}' ({len(matches)}) — Tab completes · Enter runs\n",
            style="#6b7280",
        )
        if len(matches) > limit:
            # Broad prefixes (e.g. "/") stay readable: compact wrapping name list.
            t.append("  ", style="#4b5563")
            for idx, (cmd, _desc) in enumerate(matches):
                if idx:
                    t.append("  ", style="#4b5563")
                if idx == selected:
                    t.append("▸", style="bold #7dcfff")
                t.append(cmd, style="bold #f8fafc" if idx == selected else "#7dcfff")
            t.append("\n  type more letters for descriptions", style="#6b7280")
        else:
            for idx, (cmd, desc) in enumerate(matches):
                if idx:
                    t.append("\n")
                if idx == selected:
                    t.append("▸ ", style="bold #7dcfff")
                    t.append(cmd, style="bold #f8fafc")
                else:
                    t.append("  ", style="#4b5563")
                    t.append(cmd, style="bold #7dcfff")
                t.append(f"  — {desc}", style="#9ca3af")
        target.update(t)
        target.display = True

    def _update_suggestions(self, widget: PromptArea, value: str) -> None:
        if not self._widgets_ready or widget is not self._active_input:
            return
        token = value.strip().lower()
        if token.startswith("/") and " " not in token and len(token) >= 1:
            matches = [(cmd, desc) for cmd, desc in COMMAND_SPECS if cmd.startswith(token)]
            self._suggest_prefix = token
            self._suggest_matches = matches
            self._suggest_index = -1
            self._render_suggestions(widget, token, matches)
        else:
            self._suggest_matches = []
            self._suggest_prefix = ""
            self._suggest_index = -1
            self._hide_suggestions_for(widget)

    @on(TextArea.Changed)
    def _on_input_changed(self, event: TextArea.Changed) -> None:
        if not self._widgets_ready or self._completing:
            return
        widget = event.text_area
        if widget not in (self.fresh_prompt, self.prompt):
            return
        if widget is not self._active_input:
            self._hide_suggestions_for(widget)
            return
        value = widget.text
        if self._suggest_completed_value is not None:
            pending = self._suggest_completed_value
            self._suggest_completed_value = None
            if value == pending:
                return
        self._update_suggestions(widget, value)

    def _cycle_suggestion(self, delta: int) -> bool:
        if not self._widgets_ready:
            return False
        widget = self.input
        value = widget.value
        token = value.strip().lower()
        if not token.startswith("/"):
            return False
        if not self._suggest_matches:
            if " " in token:
                return False
            matches = [(cmd, desc) for cmd, desc in COMMAND_SPECS if cmd.startswith(token)]
            if not matches:
                return False
            self._suggest_matches = matches
            self._suggest_prefix = token
            self._suggest_index = -1
        matches = self._suggest_matches
        idx = (self._suggest_index + delta) % len(matches)
        self._suggest_index = idx
        cmd = matches[idx][0]
        self._completing = True
        try:
            new_value = cmd + " "
            self._suggest_completed_value = new_value
            widget.value = new_value
            widget.cursor_to_end()
        finally:
            self._completing = False
        self._render_suggestions(widget, self._suggest_prefix, matches, idx)
        return True

    # ------------------------------------------------------------------- keyboard
    async def on_key(self, event: events.Key) -> None:
        if not self._mounted:
            return
        if self._perm_active and self.queue.pending:
            key = event.key
            if key in ("up", "left"):
                self._move_perm(-1)
                event.stop()
                event.prevent_default()
            elif key in ("down", "right"):
                self._move_perm(1)
                event.stop()
                event.prevent_default()
            elif key == "enter" and self.focused not in self.perm_buttons:
                self._activate_perm()
                event.stop()
                event.prevent_default()
            return
        if self.focused in (self.fresh_prompt, self.prompt):
            if event.key == "tab":
                if self._cycle_suggestion(1):
                    event.stop()
                    event.prevent_default()
                    return
            elif event.key in ("down", "up"):
                widget = self.focused
                target = self._suggestion_widget(widget)
                if target.display and self._suggest_matches:
                    if self._cycle_suggestion(1 if event.key == "down" else -1):
                        event.stop()
                        event.prevent_default()
                        return

    # -------------------------------------------------------------------- actions
    @on(Button.Pressed)
    def _on_any_button(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid in PERM_DECISIONS:
            self._resolve_permission(PERM_DECISIONS[bid])

    def action_clear_view(self) -> None:
        if self._fresh:
            self._show_active(focus=False)
        self.chat_log.clear()
        self._log_system("Chat view cleared (SQLite history is kept).")

    def action_show_commands(self) -> None:
        if self._fresh:
            self._show_active(focus=False)
        self._log_block("Slash commands", HELP_TEXT)
        if not self.prompt.disabled:
            self.prompt.focus()

    def action_show_agents(self) -> None:
        if self._fresh:
            self._show_active(focus=False)
        current = active_persona(self.cfg)
        lines = ["Personas — switch with /persona <id|name>:"]
        for persona in PERSONAS:
            mark = "*" if persona.id == current else " "
            lines.append(f" {mark} {persona.name} ({persona.id}) — {persona.tagline}")
        lines.append("")
        try:
            bots = self.bots.list(None)
        except Exception as exc:
            lines.append(f"Bots unavailable: {exc}")
        else:
            lines.append(self.bots.format_list(bots, None))
        self._log_block("Agents, personas & bots", "\n".join(lines))
        if not self.prompt.disabled:
            self.prompt.focus()

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy

    def _submit_prompt(self) -> None:
        if self._perm_active or self.input.disabled:
            return
        if self.busy:
            self._log_system("Still working on the previous message — wait for it to finish.")
            return
        widget = self.input
        text = widget.value.strip()
        if not text:
            return
        if text.startswith("/") and " " not in text and len(text) > 1:
            token = text.lower()
            matches = [cmd for cmd, _desc in COMMAND_SPECS if cmd.startswith(token)]
            if token not in matches:
                if len(matches) == 1:
                    text = matches[0]
                elif matches:
                    widget.value = ""
                    if self._fresh:
                        self._show_active(focus=True)
                    self._log_error(
                        f"Ambiguous command {text} — matches: {', '.join(matches[:8])}. "
                        "Press Tab to complete."
                    )
                    self.input.value = text
                    self.input.cursor_to_end()
                    self._suggest_matches = [(cmd, desc) for cmd, desc in COMMAND_SPECS if cmd.startswith(token)]
                    self._suggest_prefix = token
                    self._suggest_index = -1
                    self._render_suggestions(self.input, token, self._suggest_matches)
                    return
        widget.value = ""
        self._clear_suggestions()
        if self._fresh:
            self._show_active(focus=True)
        if text.startswith("/"):
            self.run_worker(self._handle_slash(text), group="slash")
        else:
            self.run_worker(self._run_turn(text), group="turn")

    @on(PromptArea.Submitted)
    def _on_prompt_submitted(self, event: PromptArea.Submitted) -> None:
        if event.prompt not in (self.fresh_prompt, self.prompt):
            return
        event.stop()
        if event.prompt is not self._active_input:
            return
        self._submit_prompt()

    def _toggle_voice(self) -> None:
        muted = self.voice.toggle_mute()
        self.runtime.save()
        self._refresh_status()
        self._refresh_device_panel()
        self._log_system(
            "Voice muted — TTS output is off (STT still works)."
            if muted
            else "Voice unmuted — TTS output is on."
        )

    # ------------------------------------------------------------------ chat turn
    async def _run_turn(
        self,
        text: str,
        images: list[ImagePart] | None = None,
        display_text: str | None = None,
        extra_system: str = "",
    ) -> bool:
        if self.busy:
            self._log_system("Still working on the previous message — wait for it to finish.")
            return False
        if self._fresh:
            self._show_active(focus=False)
        self._set_busy(True)
        ok = False
        gen_started = time.monotonic()
        char_total = 0
        try:
            self._log_user(display_text or text)
            self._live_text = ""
            self.live.display = True
            self.live.update(Text("FRIDAY is thinking…", style="dim italic"))

            def on_token(_delta: str, full: str) -> None:
                nonlocal char_total
                self._live_text = full
                char_total = max(char_total, len(full))
                t = Text()
                t.append("FRIDAY: ", style="bold #9ece6a")
                t.append(full)
                self.live.update(t)
                self._refresh_metrics()

            def on_step() -> None:
                self._live_text = ""
                self.live.update(Text("FRIDAY is thinking…", style="dim italic"))

            def on_tool(name: str, args: dict) -> None:
                self._log_tool_call(name, args)

            result = await self.agent.respond(
                text,
                images=images,
                on_token=on_token,
                on_step=on_step,
                on_tool=on_tool,
                extra_system=extra_system,
            )
            self.live.display = False
            self._gen_chars += char_total
            if char_total:
                self._gen_seconds += max(0.0, time.monotonic() - gen_started)
            self._log_assistant(result.text)
            self.last_assistant_text = result.text
            ok = True
            # Auto-speak only when TTS actually works; otherwise startup Deps report explains it.
            if not self.voice.muted and self.voice.info.tts_available:
                self.run_worker(self._auto_speak(result.text), group="tts")
        except ProviderError as exc:
            self.live.display = False
            self._log_error(str(exc))
        except asyncio.CancelledError:
            self.live.display = False
            raise
        except Exception as exc:
            self.live.display = False
            self._log_error(f"Unexpected error: {type(exc).__name__}: {exc}")
        finally:
            self._set_busy(False)
            self._refresh_status()
            self._refresh_device_panel()
            if self._mounted and not self._perm_active and not self.input.disabled:
                self.input.focus()
        return ok

    async def _auto_speak(self, text: str) -> None:
        ok, message = await self.voice.speak(text)
        if not ok and "muted" not in message.lower() and not self._tts_warned:
            self._tts_warned = True
            self._log_error(message)

    # -------------------------------------------------------------- slash commands
    async def _handle_slash(self, raw: str) -> None:
        body = raw.strip()[1:]
        if not body:
            self._log_error("Empty command. Type /help for the command list.")
            return
        parts = body.split(None, 1)
        cmd = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""
        try:
            if cmd in ("help", "commands"):
                self._log_block("Slash commands", HELP_TEXT)
            elif cmd in ("capabilities", "cap"):
                self._log_capabilities()
            elif cmd == "home":
                self._new_chat()
            elif cmd == "games":
                self._log_block("Games vs AI", self.games.list_text())
            elif cmd == "game":
                if not rest:
                    self._log_block("Active game vs AI", self.games.status_text())
                else:
                    bits = rest.split(None, 1)
                    key = bits[0]
                    first_move = bits[1].strip() if len(bits) > 1 else ""
                    try:
                        out = self.games.play_start(key, first_move)
                    except GameError as exc:
                        self._log_error(str(exc))
                    else:
                        info = self.games.info(key)
                        self._log_block(f"Game vs AI · {info.name}", out)
            elif cmd == "move":
                if not rest:
                    self._log_error("Usage: /move <move> — see /games and /game [id]")
                else:
                    try:
                        out = self.games.move(rest)
                    except GameError as exc:
                        self._log_error(str(exc))
                    else:
                        self._log_block("Game move", out)
            elif cmd == "resign":
                try:
                    out = self.games.resign()
                except GameError as exc:
                    self._log_error(str(exc))
                else:
                    self._log_system(out)
            elif cmd == "settings":
                self._log_settings()
            elif cmd == "set":
                if not rest:
                    self._log_settings()
                else:
                    bits = rest.split(None, 1)
                    if len(bits) < 2:
                        self._log_error(
                            "Usage: /set <key> <value> — keys: temperature, context, max_tokens, "
                            "low_ram, theme, compact_prompt, compact_tools"
                        )
                    else:
                        self._apply_setting(bits[0], bits[1])
            elif cmd == "theme":
                if rest:
                    self._apply_theme(rest)
                else:
                    self._list_themes()
            elif cmd == "history":
                if rest:
                    self._resume_history_entry(rest)
                else:
                    self._list_history()
            elif cmd == "new":
                self._new_chat()
            elif cmd == "model":
                if not rest:
                    self._list_providers()
                else:
                    bits = rest.split(None, 1)
                    self._hot_swap_provider(bits[0], bits[1].strip() if len(bits) > 1 else None)
            elif cmd == "models":
                if rest:
                    await self._switch_local_model(rest)
                else:
                    self._list_local_models()
            elif cmd == "restart":
                await self._restart_local_server()
            elif cmd == "persona":
                if not rest:
                    self._list_personas()
                else:
                    persona = match_persona(rest)
                    if persona is None:
                        self._log_error(
                            "Unknown persona. Choose one of: " + ", ".join(p.name for p in PERSONAS)
                        )
                    else:
                        self._hot_swap_persona(persona.id)
            elif cmd in ("dir", "workspace"):
                await self._cmd_dir(rest)
            elif cmd == "shell":
                if not rest:
                    self._log_error("Usage: /shell <command>")
                else:
                    await self._slash_tool("run_shell", {"command": rest}, f"$ {rest}")
            elif cmd == "python":
                if not rest:
                    self._log_error("Usage: /python <code>   (restricted: allowlisted modules, workspace-only files)")
                else:
                    await self._slash_tool("python", {"code": rest}, "Restricted Python")
            elif cmd == "search":
                if not rest:
                    self._log_error("Usage: /search <query>")
                else:
                    await self._slash_tool("knowledge_search", {"query": rest}, f"Knowledge search: {rest}")
            elif cmd == "remember":
                if not rest:
                    self._log_error("Usage: /remember <text>")
                else:
                    res = await self.tools.execute("remember", {"content": rest})
                    self._log_system(res.text)
            elif cmd == "open":
                if not rest:
                    self._log_error("Usage: /open <url>")
                else:
                    await self._slash_tool("open_url", {"url": rest}, f"Open link: {rest}")
            elif cmd == "download":
                bits = rest.split(None, 1)
                if not bits:
                    self._log_error("Usage: /download <url> [dest-inside-workspace]")
                else:
                    args = {"url": bits[0], "dest": bits[1] if len(bits) > 1 else ""}
                    await self._slash_tool("download", args, f"Download: {bits[0]}")
            elif cmd == "web":
                if not rest:
                    self._log_error("Usage: /web <query>")
                else:
                    await self._slash_tool("web_search", {"query": rest}, f"Live web search: {rest}")
            elif cmd == "fetch":
                if not rest:
                    self._log_error("Usage: /fetch <url>")
                else:
                    await self._slash_tool("web_fetch", {"url": rest}, f"Fetch: {rest}")
            elif cmd == "bots":
                await self._cmd_bot("list" + (f" {rest}" if rest else ""))
            elif cmd == "bot":
                await self._cmd_bot(rest)
            elif cmd == "brief":
                await self._action_brief()
            elif cmd == "scan":
                await self._action_scan()
            elif cmd == "deps":
                await self._action_deps()
            elif cmd == "stats":
                await self._action_refresh_stats()
            elif cmd == "mute":
                if not self.voice.muted:
                    self._toggle_voice()
                else:
                    self._log_system("Voice is already muted.")
            elif cmd == "unmute":
                if self.voice.muted:
                    self._toggle_voice()
                else:
                    self._log_system("Voice is already on.")
            elif cmd == "speak":
                await self._action_speak_last()
            elif cmd == "listen":
                await self._action_stt()
            elif cmd == "cam":
                await self._action_cam()
            elif cmd == "clear":
                self.action_clear_view()
            elif cmd in ("quit", "exit"):
                self.exit()
            else:
                self._log_error(f"Unknown command /{cmd}. Type /help for the command list.")
        except Exception as exc:
            self._log_error(f"/{cmd} failed: {type(exc).__name__}: {exc}")

    async def _slash_tool(self, name: str, args: dict, header: str) -> None:
        res = await self.tools.execute(name, args)
        self._log_block(header, res.text, res.ok)
        self._refresh_status()
        self._refresh_device_panel()

    # ---------------------------------------------------------------- inline menus
    def _log_settings(self) -> None:
        pid, model = self.router.current()
        persona = get_persona(active_persona(self.cfg))
        caps = self.cfg["caps"]
        low = self.cfg.get("low_ram", {}).get("enabled", "auto")
        theme = str(self.cfg.get("ui", {}).get("theme") or self.theme)
        rows = [
            ("provider", f"{pid} ({PROVIDER_NAMES.get(pid, pid)})"),
            ("model", model),
            ("persona", f"{persona.name} ({persona.id})"),
            ("theme", f"{theme}  (use /theme <name> or /set theme <name>)"),
            ("temperature", str(caps.get("temperature", 0.4))),
            ("context", str(caps.get("context_window", 4096))),
            ("max_tokens", str(caps.get("llm_max_tokens", 600))),
            ("max_output_chars", str(caps.get("max_output_chars", 2000))),
            ("low_ram", f"{low}  (active now: {bool(self.cfg.get('_low_ram_active'))})"),
            ("compact_prompt", str(caps.get("compact_prompt", "auto"))),
            ("compact_tools", str(caps.get("compact_tools", False))),
            ("voice_muted", str(self.voice.muted)),
        ]
        body = "\n".join(f"  {key:<17} {value}" for key, value in rows)
        body += (
            "\n\nChange options with /commands, e.g.:\n"
            "  /set temperature 0.5 · /set context 2048 · /set max_tokens 400 · "
            "/set low_ram auto|on|off · /theme <name>\n"
            "  /model <provider> [model] · /models <gguf-file> · /persona <name>"
        )
        self._log_block("Settings (saved in data/config.json)", body)

    def _apply_setting(self, key: str, raw: str) -> None:
        key = key.strip().lower()
        val = raw.strip()
        aliases = {
            "context_window": "context",
            "llm_max_tokens": "max_tokens",
            "max_output": "max_output_chars",
        }
        key = aliases.get(key, key)
        if key == "theme":
            self._apply_theme(val)
            return
        try:
            if key == "temperature":
                num = float(val)
                if not (0.0 <= num <= 1.5):
                    raise ValueError("use 0.0 – 1.5")
                self.cfg["caps"]["temperature"] = num
                shown = num
            elif key == "context":
                num = int(val)
                if not (512 <= num <= 16384):
                    raise ValueError("use 512 – 16384")
                self.cfg["caps"]["context_window"] = num
                shown = num
            elif key == "max_tokens":
                num = int(val)
                if not (64 <= num <= 2048):
                    raise ValueError("use 64 – 2048")
                self.cfg["caps"]["llm_max_tokens"] = num
                shown = num
            elif key == "max_output_chars":
                num = int(val)
                if not (200 <= num <= 20000):
                    raise ValueError("use 200 – 20000")
                self.cfg["caps"]["max_output_chars"] = num
                shown = num
            elif key == "low_ram":
                low = val.lower()
                if low in ("auto",):
                    value: bool | str = "auto"
                elif low in ("true", "on", "yes", "1"):
                    value = True
                elif low in ("false", "off", "no", "0"):
                    value = False
                else:
                    raise ValueError("use auto, on/true, or off/false")
                self.cfg.setdefault("low_ram", {})["enabled"] = value
                self.runtime.telemetry.refresh()
                shown = value
            elif key == "compact_prompt":
                low = val.lower()
                if low == "auto":
                    value = "auto"
                elif low in ("true", "on", "yes", "1"):
                    value = True
                elif low in ("false", "off", "no", "0"):
                    value = False
                else:
                    raise ValueError("use auto, true, or false")
                self.cfg["caps"]["compact_prompt"] = value
                shown = value
            elif key == "compact_tools":
                low = val.lower()
                if low in ("true", "on", "yes", "1"):
                    value = True
                elif low in ("false", "off", "no", "0"):
                    value = False
                else:
                    raise ValueError("use true or false")
                self.cfg["caps"]["compact_tools"] = value
                shown = value
            else:
                self._log_error(
                    f"Unknown setting '{key}'. Keys: temperature, context, max_tokens, low_ram, "
                    "theme, compact_prompt, compact_tools, max_output_chars."
                )
                return
        except ValueError as exc:
            self._log_error(f"Invalid value for {key}: {exc}")
            return
        self.runtime.save()
        if not self._compact:
            self.runtime.telemetry.refresh_ram()
            self._sample_ram()
        self._refresh_status()
        self._refresh_device_panel()
        self._log_system(f"Setting → {key} = {shown} (saved)")

    def _list_themes(self) -> None:
        current = str(self.cfg.get("ui", {}).get("theme") or self.theme)
        names = sorted(self.available_themes)
        lines = []
        for name in names:
            mark = "*" if name == current else " "
            lines.append(f" {mark} {name}" + ("  [active]" if name == current else ""))
        self._log_block("Themes (switch with /theme <name> or /set theme <name>)", "\n".join(lines))

    def _apply_theme(self, name: str) -> None:
        name = name.strip()
        if name not in self.available_themes:
            self._log_error(
                f"Unknown theme '{name}'. Available: " + ", ".join(sorted(self.available_themes))
            )
            return
        self.theme = name
        self.cfg.setdefault("ui", {})["theme"] = name
        self.runtime.save()
        self._log_system(f"Theme → {name} (saved)")

    def _list_providers(self) -> None:
        current_pid = active_provider(self.cfg)
        lines = []
        for pid in self.router.provider_ids():
            pcfg = self.router.provider_cfg(pid)
            label = pcfg.get("label", pid)
            if pid == "gguf":
                res = self.runtime.gguf_resolution()
                model = res.stem if res.ok else "no-model"
                note = f"file {res.model_path.name}" if res.ok else "put .gguf in llm.local/"
            elif pid == "mock":
                model = pcfg.get("model") or "mock-1"
                note = "offline demo · no API key"
            else:
                model = pcfg.get("model") or ""
                env = pcfg.get("api_key_env", "")
                note = "API key set" if env and os.environ.get(env, "").strip() else f"{env} not set"
            mark = "*" if pid == current_pid else " "
            active = "  [active]" if pid == current_pid else ""
            lines.append(f" {mark} {label} ({pid}) — {model}  · {note}{active}")
        lines.append("\nHot-swap: /model <provider> [model]  · local GGUF list: /models")
        self._log_block("Providers & models", "\n".join(lines))

    def _list_personas(self) -> None:
        current = active_persona(self.cfg)
        lines = []
        for persona in PERSONAS:
            mark = "*" if persona.id == current else " "
            lines.append(f" {mark} {persona.name} ({persona.id}) — {persona.tagline}")
        lines.append("\nSwitch: /persona <id|name>")
        self._log_block("Personas", "\n".join(lines))

    # ---------------------------------------------------------- local GGUF models
    def _list_local_models(self) -> None:
        scan = scan_gguf(self.paths)
        pid, model = self.router.current()
        active_res = self.runtime.gguf_resolution() if pid == "gguf" else None
        lines: list[str] = []
        if not scan.models:
            lines.append("No .gguf files found in llm.local/ — copy a model there first.")
        else:
            for item in scan.models:
                mark = " "
                suffix = ""
                if active_res is not None and active_res.ok and active_res.model_path is not None:
                    try:
                        if item.path.resolve() == active_res.model_path.resolve():
                            mark = "*"
                            suffix = "  [active]"
                    except OSError:
                        pass
                elif (
                    pid != "gguf"
                    and self.cfg["providers"]["gguf"].get("model") in (item.name, item.path.stem, "auto")
                ):
                    suffix = "  [configured]"
                lines.append(f" {mark} {item.name}  ({item.size_mb:g} MB){suffix}")
        if scan.projectors:
            lines.append("Projectors: " + ", ".join(p.name for p in scan.projectors))
        else:
            lines.append("Projectors: none (GGUF vision needs mmproj-*.gguf in llm.local/)")
        lines.append(f"Current provider: {PROVIDER_NAMES.get(pid, pid)} · {model}")
        lines.append("Switch model (restarts llama-server): /models <filename|stem|auto>")
        self._log_block(f"Local GGUF models in llm.local/ ({len(scan.models)})", "\n".join(lines))

    async def _switch_local_model(self, raw_target: str) -> None:
        target = raw_target.strip()
        if not target:
            self._list_local_models()
            return
        res = resolve_gguf(self.paths, target, self.cfg.get("gguf", {}).get("mmproj", "auto"))
        if not res.ok:
            self._log_error(res.error)
            return
        pcfg = self.cfg["providers"]["gguf"]
        pcfg["model"] = "auto" if target.lower() == "auto" else res.model_path.name
        self.cfg["active"]["provider"] = "gguf"
        self.runtime.save()
        for warning in res.warnings:
            self._log_system(f"GGUF: {warning}")
        self._refresh_status()
        self._refresh_device_panel()
        self._log_system(f"Switching local model → {res.stem}; restarting llama-server…")
        ok, message = await self.runtime.restart_local_model()
        if ok:
            self._log_system(f"Local model → {res.stem} · {message}")
        else:
            self._log_error(f"{message} (configured model: {res.stem}; try /restart or check /deps)")
        self._refresh_status()
        self._refresh_device_panel()

    async def _restart_local_server(self) -> None:
        self._log_system("Restarting local llama-server…")
        ok, message = await self.runtime.restart_local_model()
        if ok:
            pid = active_provider(self.cfg)
            extra = "" if pid == "gguf" else f" (active provider is {PROVIDER_NAMES.get(pid, pid)}; use /model gguf)"
            self._log_system(message + extra)
        else:
            self._log_error(message)
        self._refresh_status()
        self._refresh_device_panel()

    # ------------------------------------------------------------ history / session
    def _list_history(self) -> None:
        sessions = self.db.list_sessions(limit=20)
        if not sessions:
            self._log_system("No saved chats yet. Start chatting or use /new.")
            return
        lines = []
        for idx, item in enumerate(sessions, 1):
            mark = "●" if item["session_id"] == self.session_id else " "
            when = str(item.get("last_at", ""))[:16].replace("T", " ")
            title = str(item.get("title", ""))[:60]
            lines.append(
                f" {idx:>2}. {mark} {item['session_id']}  {item['messages']} msgs  {when}  {title}"
            )
        lines.append("\nResume: /history <number|session_id>  · fresh chat: /new")
        self._log_block("Chat history", "\n".join(lines))

    def _resume_history_entry(self, raw: str) -> None:
        raw = raw.strip()
        sessions = self.db.list_sessions(limit=500)
        sid: str | None = None
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(sessions):
                sid = sessions[idx]["session_id"]
        else:
            for item in sessions:
                if item["session_id"] == raw:
                    sid = item["session_id"]
                    break
        if sid is None:
            self._log_error(f"Unknown history entry '{raw}'. Use /history to list saved chats.")
            return
        self.runtime.set_session(sid)
        self.session_id = sid
        self.chat_log.clear()
        self._load_history_to_log()
        self._log_system(f"Resumed session {sid} — full history restored.")
        if self._fresh:
            self._show_active(focus=True)
        elif not self.prompt.disabled:
            self.prompt.focus()
        self._refresh_status()
        self._refresh_device_panel()

    def _new_chat(self) -> None:
        """Start a brand-new SQLite chat and show the Fresh Start screen."""
        sid = self.db.new_session()
        self.runtime.set_session(sid)
        self.session_id = sid
        self.chat_log.clear()
        self.live.display = False
        self.games.reset()
        self._welcome_logged = False
        self._local_started_note = ""
        self._startup_errors = []
        self._gen_chars = 0
        self._gen_seconds = 0.0
        self._session_started = time.monotonic()
        self._refresh_device_panel()
        self._show_fresh(focus=True)

    # ---------------------------------------------------------------- workspace
    async def _cmd_dir(self, rest: str) -> None:
        sub = rest.strip()
        res = await self.tools.execute("workspace_list", {"path": sub})
        if not res.ok:
            self._log_error(res.text)
            return
        if sub:
            try:
                target = (self.paths.workspace / sub).resolve()
                if self.paths.workspace.resolve() not in target.parents and target != self.paths.workspace.resolve():
                    target = self.paths.workspace.resolve()
            except OSError:
                target = self.paths.workspace.resolve()
        else:
            target = self.paths.workspace.resolve()
        body = (
            "FRIDAY has full read/write/delete control here — no approval needed.\n"
            "Use /workspace <subpath>, /shell, or workspace_* tools to work in it.\n\n"
            + res.text
        )
        self._log_block(f"FRIDAY workspace · {target}", body)

    # ----------------------------------------------------------------------- bots
    async def _cmd_bot(self, rest: str) -> None:
        rest = rest.strip()
        usage = (
            "Usage:\n"
            "  /bots [classic|automation]\n"
            "  /bot show <name>\n"
            "  /bot new <classic|automation> <name> [every <minutes>] :: <instructions>\n"
            "  /bot run <name> [task]\n"
            "  /bot schedule <name> <minutes>   (automation only; 0 = manual)\n"
            "  /bot delete <name>"
        )
        if not rest:
            self._log_error(usage)
            return
        bits = rest.split(None, 1)
        sub = bits[0].lower()
        arg = bits[1].strip() if len(bits) > 1 else ""
        if sub == "list":
            bot_type = arg.lower() or None
            try:
                bots = self.bots.list(bot_type)
            except ValueError as exc:
                self._log_error(str(exc))
                return
            self._log_block(f"Bots ({bot_type or 'all'})", self.bots.format_list(bots, bot_type))
        elif sub == "show":
            if not arg:
                self._log_error("Usage: /bot show <name>")
                return
            bot = self.bots.get(arg)
            if bot is None:
                self._log_error(f"Bot '{arg}' was not found in bots/. Use /bots to list them.")
                return
            self._log_block(f"Bot · {self.bots.format_bot(bot).splitlines()[0]}", self.bots.format_bot(bot))
        elif sub == "new":
            m = re.match(
                r"^(classic|automation)\s+(\S+)(?:\s+every\s+(\d+))?\s*::\s*(.+)$",
                arg,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if not m:
                self._log_error(
                    "Usage: /bot new <classic|automation> <name> [every <minutes>] :: <instructions>\n"
                    "Examples:\n"
                    "  /bot new classic helper :: You are a concise Python tutor.\n"
                    "  /bot new automation ticker every 60 :: Summarize pending workspace items."
                )
                return
            bot_type, name, every, instructions = m.groups()
            schedule_minutes = int(every) if every else None
            try:
                bot = self.bots.create(
                    bot_type.lower(), name, instructions, schedule_minutes=schedule_minutes
                )
            except ValueError as exc:
                self._log_error(str(exc))
                return
            where = f"bots/{bot.type}/{bot.name}.json"
            extra = f" · every {bot.schedule_minutes} min (next {bot.next_run_at})" if bot.type == "automation" else ""
            self._log_system(
                f"Created {bot.type} bot '{bot.name}' → {where}{extra}. Run now: /bot run {bot.name} [task]"
            )
            self._refresh_device_panel()
        elif sub == "run":
            run_bits = arg.split(None, 1)
            if not run_bits:
                self._log_error("Usage: /bot run <name> [task]")
                return
            name = run_bits[0]
            task = run_bits[1].strip() if len(run_bits) > 1 else ""
            bot = self.bots.get(name)
            if bot is None:
                self._log_error(f"Bot '{name}' was not found in bots/. Use /bots to list them.")
                return
            await self._run_bot(bot, task)
        elif sub == "schedule":
            sched_bits = arg.split()
            if len(sched_bits) != 2:
                self._log_error("Usage: /bot schedule <name> <minutes>  (0 = manual)")
                return
            try:
                bot = self.bots.schedule(sched_bits[0], int(sched_bits[1]))
            except ValueError as exc:
                self._log_error(str(exc))
                return
            state = (
                f"every {bot.schedule_minutes} min (next {bot.next_run_at})"
                if bot.schedule_minutes
                else "manual (not scheduled)"
            )
            self._log_system(f"Bot '{bot.name}' schedule → {state}")
            self._refresh_device_panel()
        elif sub == "delete":
            if not arg:
                self._log_error("Usage: /bot delete <name>")
                return
            ok, message = self.bots.delete(arg)
            if ok:
                self._log_system(message)
            else:
                self._log_error(message)
            self._refresh_device_panel()
        else:
            self._log_error(usage)

    async def _run_bot(self, bot, task: str = "") -> bool:
        if self.busy:
            self._log_system("Still working on the previous message — wait for it to finish.")
            return False
        explicit = task.strip()
        if explicit:
            prompt = explicit
        elif bot.task.strip():
            prompt = bot.task.strip()
        elif bot.type == "automation":
            prompt = "Run your automated task now."
        else:
            prompt = "Introduce yourself and explain how you can help."
        if bot.type == "automation":
            display = f"[automation:{bot.name}] {prompt}"
            user_text = f"[automation bot: {bot.name}] {prompt}"
        else:
            display = f"[bot:{bot.name}] {prompt}"
            user_text = f"[classic bot: {bot.name}] {prompt}"
        ok = await self._run_turn(user_text, display_text=display, extra_system=bot.instructions)
        if bot.type == "automation":
            try:
                self.bots.mark_ran(bot)
            except Exception as exc:
                self._log_error(f"Could not update automation bot '{bot.name}': {exc}")
            self._refresh_device_panel()
        return ok

    async def _run_due_bots(self) -> int:
        ran = 0
        try:
            for bot in self.bots.due():
                if self.busy:
                    break
                await self._run_bot(bot)
                ran += 1
        finally:
            self._bot_checking = False
        return ran

    # -------------------------------------------------------------- model/persona
    def _hot_swap_provider(self, pid: str, model: str | None = None) -> bool:
        pid = (pid or "").strip().lower()
        if pid not in self.router.provider_ids():
            self._log_error(
                f"Unknown/unavailable provider '{pid}'. Available: {', '.join(self.router.provider_ids())}"
            )
            return False
        pcfg = self.cfg["providers"][pid]
        model = (model or "").strip()
        if pid == "gguf":
            target = model or pcfg.get("model") or "auto"
            res = resolve_gguf(self.paths, target, self.cfg.get("gguf", {}).get("mmproj", "auto"))
            if not res.ok:
                self._log_error(res.error)
                return False
            pcfg["model"] = "auto" if target == "auto" else res.model_path.name
            display_model = res.stem
            for warning in res.warnings:
                self._log_system(f"GGUF: {warning}")
        elif pid == "mock":
            pcfg["model"] = model or pcfg.get("model") or "mock-1"
            display_model = pcfg["model"]
        else:
            if not model:
                model = pcfg.get("default_model") or pcfg.get("model") or ""
            pcfg["model"] = model
            display_model = model
        self.cfg["active"]["provider"] = pid
        self.runtime.save()
        self._refresh_status()
        self._refresh_device_panel()
        self._log_system(
            f"Model → {self.router.provider_name(pid)} / {display_model} (same SQLite session {self.session_id}, no restart)"
        )
        return True

    def _hot_swap_persona(self, persona_id: str) -> bool:
        pid = (persona_id or "").strip().lower()
        if pid not in PERSONAS_BY_ID:
            self._log_error("Unknown persona. Choose one of: " + ", ".join(p.name for p in PERSONAS))
            return False
        self.cfg["active"]["persona"] = pid
        self.runtime.save()
        self._refresh_status()
        self._refresh_device_panel()
        self._log_system(f"Persona → {get_persona(pid).name} (system prompt updated immediately)")
        return True

    # -------------------------------------------------------------------- actions
    async def _action_refresh_stats(self) -> None:
        self.runtime.telemetry.refresh()
        self.runtime.refresh_capabilities()
        if not self._compact:
            self.runtime.telemetry.refresh_ram()
            self._sample_ram()
        self._refresh_status()
        self._refresh_device_panel()
        self._log_system("Stats refreshed.")

    async def _action_scan(self) -> None:
        try:
            res = self.kb.rescan()
        except Exception as exc:
            self._log_error(f"Knowledge scan failed: {type(exc).__name__}: {exc}")
            return
        self._log_system(res.summary().replace("\n", " · "))
        self._refresh_status()
        self._refresh_device_panel()

    async def _action_brief(self) -> None:
        self.brief = build_daily_brief(self.db, self.paths, self.cfg, mark_seen=True)
        self._log_brief(self.brief)
        self._refresh_device_panel()

    async def _action_deps(self) -> None:
        self.runtime.refresh_capabilities()
        self.deps_report = await check_dependencies(self.paths, self.cfg, self.router)
        self._refresh_status()
        self._refresh_device_panel()
        self._log_deps_report()

    async def _action_stt(self) -> None:
        ok, text = await self.voice.listen()
        if not ok:
            self._log_error(text)
            return
        self.input.value = text
        self._log_system(f"STT: {text}")
        if not self.input.disabled:
            self.input.focus()

    async def _action_speak_last(self) -> None:
        if self.voice.muted:
            self._log_system("Voice is muted — unmute with /unmute or /set voice? use /unmute.")
            return
        text = self.last_assistant_text
        if not text:
            row = self.db.last_assistant_message(self.session_id)
            text = row["content"] if row else ""
        if not text:
            self._log_system("Nothing to speak yet.")
            return
        ok, message = await self.voice.speak(text)
        if ok:
            self._log_system(f"TTS: {message}")
        else:
            self._log_error(message)

    async def _action_cam(self) -> None:
        if self.busy:
            self._log_system("Still working on the previous message — wait for it to finish.")
            return
        self.runtime.refresh_capabilities()
        camera = self.runtime.camera
        if not camera.available:
            self._log_error(f"Camera unavailable: {camera.reason}. {camera.hint}".strip())
            return
        self._log_system(f"Capturing camera frame via {camera.backend}…")
        from ..vision import capture_frame

        ok, path, error = await capture_frame(self.paths, self.cfg, camera)
        if not ok or path is None:
            self._log_error(f"Camera capture failed: {error}")
            return
        max_px = int(self.cfg["caps"]["max_image_px"])
        prep = await prepare_image(path, max_px)
        if not prep.ok or prep.path is None:
            self._log_error(f"Image preparation failed: {prep.error}")
            return
        rel = self.paths.rel(prep.path)
        note = prep.note(max_px)
        self._log_system(f"Frame ready: {rel} ({note})")
        try:
            image = ImagePart.from_file(prep.path, width=prep.width, height=prep.height)
        except OSError as exc:
            self._log_error(f"Could not read captured frame: {exc}")
            return
        question = "Describe this camera frame. Note key objects, readable text, and anything important or unsafe."
        persisted = f"[Camera frame: {rel} · {note}] {question}"
        await self._run_turn(persisted, images=[image], display_text=f"[Camera frame: {rel}] {question}")
