"""FRIDAY Textual TUI: clean dark, command-driven (no option panels/buttons), live RAM chart."""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from datetime import datetime
from typing import Any

from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.theme import Theme
from textual.widgets import Button, Input, RichLog, Static

from ..brief import build_daily_brief, count_workspace_files
from ..config import PROVIDER_NAMES, active_persona, active_provider
from ..deps import check_dependencies
from ..gguf import resolve_gguf, scan_gguf
from ..llm import ProviderError
from ..paths import Paths
from ..personas import PERSONAS, PERSONAS_BY_ID, get_persona, match_persona
from ..runtime import Runtime
from ..telemetry import is_local_storage
from ..tools import ToolResult, human_size
from ..types import ImagePart
from ..vision import prepare_image
from .modals import deps_rich_text, friday_logo_text
from .ramchart import RamChart

FRIDAY_THEME = Theme(
    name="friday-dark",
    primary="#7aa2f7",
    secondary="#bb9af7",
    accent="#7dcfff",
    warning="#e0af68",
    error="#f7768e",
    success="#9ece6a",
    foreground="#c0caf5",
    background="#0f1117",
    surface="#13161f",
    panel="#181c27",
    boost="#212636",
    dark=True,
)

PERM_BUTTONS: list[tuple[str, str, str]] = [
    ("perm-once", "Approve Once", "once"),
    ("perm-session", "Always Allow for Session", "session"),
    ("perm-deny", "Deny", "deny"),
]
PERM_DECISIONS: dict[str, str] = {bid: decision for bid, _label, decision in PERM_BUTTONS}

HELP_TEXT = """Slash commands — all options are /commands (no option panels):
Chat & history
  /new                         start a fresh chat (old chats stay in SQLite)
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
  /home  /help  /quit
Ask naturally in chat too — FRIDAY can call workspace, knowledge, web, bots, shell/python tools;
sensitive actions enter the Permission Queue automatically (Approve Once / Always Allow for Session / Deny)."""

CAPABILITIES_TEXT = """What FRIDAY can really do (working capabilities depend on your /deps report):
  1. Chat with memory — local GGUF via llama-server, or cloud OpenAI/Claude/Qwen/Groq/Grok/DeepSeek.
     SQLite sessions, episodic + long-term memories, recall across past chats.
  2. Live web — /web <query> or the web_search tool finds current facts/news; /fetch <url> or
     web_fetch reads a public page. Needs internet. (DuckDuckGo HTML + Wikipedia fallback.)
  3. Workspace control — workspace/ is FRIDAY's full read/write/delete sandbox: /dir, /workspace,
     workspace_* tools (no approval needed).
  4. Knowledge base — data.for.llm/ is auto-indexed (FTS5); /search, /scan, knowledge_search/save
     with [Source: data.for.llm/...] citations; AI notes go to data.for.llm/generated/.
  5. Reusable bots — bots/classic/ on-demand prompt bots and bots/automation/ scheduled bots;
     /bots, /bot new/run/schedule/delete; bot_* tools let FRIDAY create/use them.
  6. Local model control — /models lists llm.local/*.gguf and hot-swaps models; /restart restarts
     llama-server; auto-starts on launch and recovers mid-chat.
  7. Permission Queue — shell, downloads, opening URLs, writes/deletes outside workspace and
     knowledge overwrites ask with exact previews (Approve Once / Always Allow / Deny); audited.
  8. Restricted Python — /python runs allowlisted modules with workspace-only file access,
     timeout, memory and step limits (no approval needed).
  9. Voice & camera (optional) — TTS/STT and camera frame analysis when system tools exist;
     missing backends are reported in /deps with fix hints.
 10. Low-RAM safeguards — context/image/output/tool caps tuned automatically and safely truncated."""


class FridayApp(App):
    CSS_PATH = "app.tcss"
    TITLE = "FRIDAY"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit", show=False, priority=True),
        Binding("ctrl+l", "clear_view", "Clear view", show=False),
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

    # ------------------------------------------------------------------ compose
    def compose(self) -> ComposeResult:
        with Container(id="root"):
            yield Static(id="status-bar")
            with Horizontal(id="body"):
                with Vertical(id="session-panel"):
                    yield RichLog(
                        id="chat-log",
                        max_lines=int(self.cfg.get("ui", {}).get("log_max_lines", 500)),
                        wrap=True,
                        highlight=False,
                        markup=False,
                        auto_scroll=True,
                    )
                    yield Static(id="live-response")
                with Vertical(id="side-panel"):
                    yield RamChart(id="ram-chart")
                    with VerticalScroll(id="device-scroll"):
                        yield Static(id="device-details")
            with Vertical(id="permission-panel"):
                yield Static("Queue empty — no pending approvals.", id="permission-preview")
                with Horizontal(id="permission-buttons"):
                    for bid, label, _decision in PERM_BUTTONS:
                        yield Button(label, id=bid, compact=True, disabled=True)
            with Horizontal(id="prompt-bar"):
                yield Static("❯", id="prompt-glyph")
                yield Input(
                    placeholder="Message FRIDAY or /command  ( /help )",
                    id="prompt",
                    compact=True,
                )
            yield Static(id="hints")

    # ----------------------------------------------------------------- lifecycle
    async def on_mount(self) -> None:
        self.root_container = self.query_one("#root", Container)
        self.body = self.query_one("#body", Horizontal)
        self.session_panel = self.query_one("#session-panel", Vertical)
        self.side_panel = self.query_one("#side-panel", Vertical)
        self.ram_chart = self.query_one("#ram-chart", RamChart)
        self.input = self.query_one("#prompt", Input)
        self.chat_log = self.query_one("#chat-log", RichLog)
        self.live = self.query_one("#live-response", Static)
        self.status_bar = self.query_one("#status-bar", Static)
        self.device_details = self.query_one("#device-details", Static)
        self.permission_panel = self.query_one("#permission-panel", Vertical)
        self.permission_preview = self.query_one("#permission-preview", Static)
        self.hints = self.query_one("#hints", Static)
        self.perm_buttons = [self.query_one(f"#{bid}", Button) for bid, _, _ in PERM_BUTTONS]
        self.perm_buttons_bar = self.query_one("#permission-buttons", Horizontal)
        self._widgets_ready = True
        theme = str(self.cfg.get("ui", {}).get("theme") or "friday-dark")
        if theme in self.available_themes:
            self.theme = theme
        elif "friday-dark" in self.available_themes:
            self.theme = "friday-dark"
        self.live.display = False
        self.permission_panel.display = False
        self._refresh_layout_state()
        self._apply_layout(self.size.width, self.size.height)
        self.input.focus()

        # ---- startup sequence -------------------------------------------------
        if self.cfg.get("_config_error"):
            self._log_error(self.cfg["_config_error"])
        self.runtime.telemetry.refresh()
        self.runtime.refresh_capabilities()
        if bool(self.cfg.get("ui", {}).get("show_home", True)):
            self._show_home_banner()
        self._load_history_to_log()
        try:
            self.kb.rescan()  # auto-index new/modified files before the brief
        except Exception as exc:  # never abort startup on a knowledge problem
            self._log_error(f"Knowledge scan failed: {type(exc).__name__}: {exc}")
        # Auto-start the local GGUF server if the active provider needs it and it is down.
        if await self.runtime.ensure_local_model():
            self._log_system(
                f"Local GGUF server started automatically on port {self.cfg.get('gguf', {}).get('port', 8080)}."
            )
        elif self.runtime._llama_error:
            self._log_error(self.runtime._llama_error)
        self.deps_report = await check_dependencies(self.paths, self.cfg, self.router)
        self._log_deps_report()
        self.brief = build_daily_brief(self.db, self.paths, self.cfg, mark_seen=True)
        self._log_brief(self.brief)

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
        self.hints.update(
            Text(
                "Enter send · /help commands · /models local GGUF · /restart server · /bots bots · Ctrl+Q quit",
                style="dim",
            )
        )

    # -------------------------------------------------------------------- layout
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
        self.side_panel.display = not compact
        if self.perm_buttons:
            self.perm_buttons[1].label = "Always Allow" if compact else "Always Allow for Session"
        if getattr(self, "perm_buttons_bar", None) is not None:
            self.perm_buttons_bar.set_class(width < 44, "narrow")
        self.hints.display = not compact
        if not compact and (was_compact or not self._mounted):
            try:
                self.runtime.telemetry.refresh_ram()
                self._sample_ram()
            except Exception:
                pass
        self._sync_permission_panel()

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
        width = self.size.width if self._widgets_ready else 100
        self.chat_log.write(friday_logo_text(width))
        self._log_system("Type /help for commands · /capabilities for what FRIDAY can really do.")

    def _log_deps_report(self) -> None:
        report = self.deps_report
        if report is None:
            return
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append("Dependency Check\n", style="bold")
        self.chat_log.write(t)
        self.chat_log.write(deps_rich_text(report))

    def _log_brief(self, brief: dict) -> None:
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append("Daily Brief: ", style="bold #e0af68")
        t.append(brief["summary"])
        self.chat_log.write(t)
        d = Text()
        for line in brief["details"]:
            style = "italic" if line.endswith(":") else "dim"
            d.append("  " + line + "\n", style=style)
        self.chat_log.write(d)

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
        pid, model = self.router.current()
        persona = get_persona(active_persona(self.cfg))
        if len(model) > 26:
            model = model[:25] + "…"
        t = Text()
        t.append(" FRIDAY ", style="bold #0f1117 on #7aa2f7")
        t.append(" ")

        def chip(label: str, value: str, value_style: str = "") -> None:
            if t.plain.strip() != "FRIDAY":
                t.append("  ")
            t.append("[")
            t.append(f"{label}: ", style="bold")
            t.append(value, style=value_style)
            t.append("]")

        chip(PROVIDER_NAMES.get(pid, pid), model or "unset", "bold #7dcfff")
        chip("Persona", persona.name, "#bb9af7")
        chip("Voice", "ON" if not self.voice.muted else "OFF", "#9ece6a" if not self.voice.muted else "#f7768e")
        cam_ok = self.runtime.camera.available
        chip("Cam", "OK" if cam_ok else "--", "#9ece6a" if cam_ok else "#e0af68")
        deps_value = self.deps_report.chip() if self.deps_report is not None else "…"
        if deps_value == "OK":
            deps_style = "#9ece6a"
        elif deps_value.startswith("FAIL"):
            deps_style = "bold #f7768e"
        else:
            deps_style = "#e0af68"
        chip("Deps", deps_value, deps_style)
        self.status_bar.update(t)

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

    # -------------------------------------------------------------------- actions
    @on(Button.Pressed)
    def _on_any_button(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid in PERM_DECISIONS:
            self._resolve_permission(PERM_DECISIONS[bid])

    def action_clear_view(self) -> None:
        self.chat_log.clear()
        self._log_system("Chat view cleared (SQLite history is kept).")

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy

    def _submit_prompt(self) -> None:
        if self._perm_active or self.input.disabled:
            return
        if self.busy:
            self._log_system("Still working on the previous message — wait for it to finish.")
            return
        text = self.input.value.strip()
        if not text:
            return
        self.input.value = ""
        if text.startswith("/"):
            self.run_worker(self._handle_slash(text), group="slash")
        else:
            self.run_worker(self._run_turn(text), group="turn")

    @on(Input.Submitted, "#prompt")
    def _on_prompt_submitted(self, event: Input.Submitted) -> None:
        event.stop()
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
        self._set_busy(True)
        ok = False
        try:
            self._log_user(display_text or text)
            self._live_text = ""
            self.live.display = True
            self.live.update(Text("FRIDAY is thinking…", style="dim italic"))

            def on_token(_delta: str, full: str) -> None:
                self._live_text = full
                t = Text()
                t.append("FRIDAY: ", style="bold #9ece6a")
                t.append(full)
                self.live.update(t)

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
                self._log_block("What FRIDAY can really do", CAPABILITIES_TEXT)
            elif cmd == "home":
                self._show_home_banner()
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
        self._refresh_status()
        self._refresh_device_panel()
        if not self.input.disabled:
            self.input.focus()

    def _new_chat(self) -> None:
        sid = self.db.new_session()
        self.runtime.set_session(sid)
        self.session_id = sid
        self.chat_log.clear()
        self.live.display = False
        self._log_system(f"New chat started · session {sid} (previous chats stay in SQLite; /history lists them).")
        self._refresh_status()
        self._refresh_device_panel()
        if not self.input.disabled:
            self.input.focus()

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
