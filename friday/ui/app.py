"""FRIDAY Textual TUI: auto-fitting layout, buttons for every action, permission queue."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from datetime import datetime
from typing import Any

from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Grid, Horizontal, Vertical, VerticalScroll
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
from ..tools import ToolResult, human_size, truncate_output
from ..types import ImagePart
from ..vision import prepare_image
from .modals import (
    DepsScreen,
    HistoryScreen,
    HomeScreen,
    MenuScreen,
    PersonaScreen,
    ProviderChoice,
    ProviderScreen,
    ValueScreen,
    deps_rich_text,
)

ACTION_BUTTONS: list[tuple[str, str]] = [
    ("btn-model", "Swap Model"),
    ("btn-persona", "Swap Persona"),
    ("btn-voice", "Toggle Voice"),
    ("btn-cam", "Capture Cam"),
    ("btn-scan", "Scan Knowledge"),
    ("btn-stats", "Refresh Stats"),
    ("btn-brief", "Daily Brief"),
    ("btn-workspace", "Open Workspace"),
    ("btn-deps", "Deps Check"),
    ("btn-stt", "STT Listen"),
    ("btn-speak", "Speak Last"),
]
PERM_BUTTONS: list[tuple[str, str, str]] = [
    ("perm-once", "Approve Once", "once"),
    ("perm-session", "Always Allow for Session", "session"),
    ("perm-deny", "Deny", "deny"),
]
PERM_DECISIONS: dict[str, str] = {bid: decision for bid, _label, decision in PERM_BUTTONS}

HELP_TEXT = """Slash commands (handled instantly, no model needed):
  /help                     show this help
  /model [provider] [model] open Swap Model, or hot-swap e.g. /model openai gpt-4o-mini
  /persona [name]           open Swap Persona, or /persona coder | vision | friday
  /shell <cmd>              run a shell command in workspace/ (asks permission)
  /python <code>            run Python in the restricted sandbox (workspace-only)
  /search <query>           search indexed data.for.llm/ knowledge (with sources)
  /workspace [path]         list workspace/ (sandbox, no approval needed)
  /remember <text>          store a long-term memory
  /open <url>               open a link in the browser (asks permission)
  /download <url> [dest]    download into workspace/ with curl/wget (asks permission)
  /home                     show the FRIDAY logo + start menu
  /settings                 open Settings (LLM, Default Model, Theme)
  /history                  browse and resume saved chats
  /new                      start a new chat (keeps old history)
  /brief                    generate the Daily Brief / session recall now
  /scan                     rescan + index data.for.llm/
  /deps                     show the full Working / Not Working dependency lists
  /stats                    refresh device telemetry
  /mute  /unmute            toggle TTS output (STT still works)
  /speak                    speak the last FRIDAY reply
  /listen                   speech-to-text into the prompt
  /cam                      capture a camera frame and analyse it
  /clear                    clear the chat view (SQLite history is kept)
  /quit                     leave FRIDAY
In chat, just ask naturally. FRIDAY can call workspace_*, knowledge_*, python, run_shell,
download, open_url, file_write, file_delete and remember tools; sensitive ones enter the
Permission Queue automatically (↑/↓ choose, Enter confirm, or click / tap a button)."""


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
        self._mounted = False
        self._widgets_ready = False
        self._perm_active = False
        self._perm_index = 0
        self._action_index = 0
        self._compact = False
        self.busy = False
        self.startup_done = False
        self._live_text = ""
        self.last_assistant_text = ""
        self._tts_warned = False
        self.deps_report = None
        self.brief: dict | None = None
        self.action_buttons: list[Button] = []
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
        self.session_id = self.runtime.session_id

    # ------------------------------------------------------------------ compose
    def compose(self) -> ComposeResult:
        with Container(id="root"):
            yield Static(id="status-bar")
            with Grid(id="actions"):
                for bid, label in ACTION_BUTTONS:
                    yield Button(label, id=bid, compact=True)
            with Vertical(id="body"):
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
                with VerticalScroll(id="device-panel"):
                    yield Static(id="device-details")
            with Vertical(id="permission-panel"):
                yield Static("Queue empty — no pending approvals.", id="permission-preview")
                with Horizontal(id="permission-buttons"):
                    for bid, label, _decision in PERM_BUTTONS:
                        yield Button(label, id=bid, compact=True, disabled=True)
            with Horizontal(id="prompt-bar"):
                yield Input(
                    placeholder="Type message or command... (/help for commands)",
                    id="prompt",
                    compact=True,
                )
                yield Button("Send", id="btn-send", variant="primary", compact=True)
                yield Button("Clear", id="btn-clear", compact=True)
            yield Static(id="hints")

    # ----------------------------------------------------------------- lifecycle
    async def on_mount(self) -> None:
        self.root_container = self.query_one("#root", Container)
        self.actions = self.query_one("#actions", Grid)
        self.body = self.query_one("#body", Vertical)
        self.input = self.query_one("#prompt", Input)
        self.chat_log = self.query_one("#chat-log", RichLog)
        self.live = self.query_one("#live-response", Static)
        self.status_bar = self.query_one("#status-bar", Static)
        self.device_details = self.query_one("#device-details", Static)
        self.permission_panel = self.query_one("#permission-panel", Vertical)
        self.permission_preview = self.query_one("#permission-preview", Static)
        self.hints = self.query_one("#hints", Static)
        self.send_button = self.query_one("#btn-send", Button)
        self.action_buttons = [self.query_one(f"#{bid}", Button) for bid, _ in ACTION_BUTTONS]
        self.perm_buttons = [self.query_one(f"#{bid}", Button) for bid, _, _ in PERM_BUTTONS]
        self.perm_buttons_bar = self.query_one("#permission-buttons", Horizontal)
        self._widgets_ready = True
        theme = str(self.cfg.get("ui", {}).get("theme") or "textual-dark")
        if theme in self.available_themes:
            self.theme = theme
        self.live.display = False
        self._refresh_layout_state()
        self._apply_layout(self.size.width, self.size.height)
        self.input.focus()

        # ---- startup sequence -------------------------------------------------
        if self.cfg.get("_config_error"):
            self._log_error(self.cfg["_config_error"])
        self.runtime.telemetry.refresh()
        self.runtime.refresh_capabilities()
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
        self._sync_permission_panel()
        self._refresh_status()
        self._refresh_device_panel()
        self.set_interval(1.0, self._tick)
        self.startup_done = True
        if bool(self.cfg.get("ui", {}).get("show_home", True)):
            self._open_home()
        elif not self.input.disabled:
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
            Text("↑/↓ buttons · Tab focus · Enter select · Esc prompt · /help commands · Ctrl+Q quit", style="dim")
        )

    # -------------------------------------------------------------------- layout
    def _apply_layout(self, width: int, height: int) -> None:
        if not self._widgets_ready:
            return
        compact_width = int(self.cfg.get("ui", {}).get("compact_width", 100))
        compact = width < compact_width
        self._compact = compact
        if compact:
            cols = 3 if width >= 66 else 2
        elif width >= 190:
            cols = 11
        elif width >= 116:
            cols = 6
        else:
            cols = 4
        self.root_container.set_class(compact, "compact")
        self.root_container.set_class(not compact, "wide")
        self.actions.set_class(compact, "compact")
        self.actions.set_class(not compact, "wide")
        for c in (2, 3, 4, 6, 11):
            self.actions.set_class(cols == c, f"cols-{c}")
        self.body.set_class(compact, "compact")
        self.body.set_class(not compact, "wide")
        if self.perm_buttons:
            self.perm_buttons[1].label = "Always Allow" if compact else "Always Allow for Session"
        if getattr(self, "perm_buttons_bar", None) is not None:
            self.perm_buttons_bar.set_class(width < 44, "narrow")
        self.hints.display = not compact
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
        t.append("You: ", style="bold cyan")
        t.append(text, style="cyan")
        self.chat_log.write(t)

    def _log_assistant(self, text: str) -> None:
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append("FRIDAY: ", style="bold green")
        t.append(text)
        self.chat_log.write(t)

    def _log_system(self, text: str) -> None:
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append("· ", style="bold magenta")
        t.append(text, style="italic")
        self.chat_log.write(t)

    def _log_error(self, text: str) -> None:
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append("✗ ", style="bold red")
        t.append(text, style="red")
        self.chat_log.write(t)

    def _log_block(self, header: str, body: str, ok: bool = True) -> None:
        t = Text()
        t.append(f"[{self._now()}] ", style="dim")
        t.append(header + "\n", style="bold magenta" if ok else "bold red")
        t.append(body)
        self.chat_log.write(t)

    def _log_tool_call(self, name: str, args: dict) -> None:
        rendered = json.dumps(args, ensure_ascii=False)
        if len(rendered) > 160:
            rendered = rendered[:159] + "…"
        self._log_system(f"tool → {name} {rendered}")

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
        t.append("Daily Brief: ", style="bold yellow")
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
                t.append("You: ", style="bold cyan")
                t.append(row["content"], style="cyan")
            else:
                t.append("FRIDAY: ", style="bold green")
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

        def chip(label: str, value: str, value_style: str = "") -> None:
            if t.plain:
                t.append("  ")
            t.append("[")
            t.append(f"{label}: ", style="bold")
            t.append(value, style=value_style)
            t.append("]")

        chip(PROVIDER_NAMES.get(pid, pid), model or "unset", "bold cyan")
        chip("Persona", persona.name, "magenta")
        chip("Voice", "ON" if not self.voice.muted else "OFF", "green" if not self.voice.muted else "red")
        cam_ok = self.runtime.camera.available
        chip("Cam", "OK" if cam_ok else "--", "green" if cam_ok else "yellow")
        deps_value = self.deps_report.chip() if self.deps_report is not None else "…"
        if deps_value == "OK":
            deps_style = "green"
        elif deps_value.startswith("FAIL"):
            deps_style = "bold red"
        else:
            deps_style = "yellow"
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
            ("Queue:", f"{pending} pending approval" + ("s" if pending != 1 else "")),
        ]
        t = Text()
        for label, value in lines:
            t.append(f"{label:<10}", style="bold cyan")
            t.append(value + "\n")
        self.device_details.update(t)

    # ----------------------------------------------------------- permission queue
    def _sync_permission_panel(self) -> None:
        if not self._mounted:
            return
        pending = self.queue.pending
        if pending:
            req = pending[0]
            self.permission_panel.remove_class("empty")
            limit = 280 if self._compact else 1200
            preview = req.preview
            if len(preview) > limit:
                preview = preview[: limit - 1].rstrip() + "…"
            raw_lines = preview.split("\n")
            t = Text()
            for i, line in enumerate(raw_lines[:4]):
                if i:
                    t.append("\n")
                t.append(line, style="bold yellow" if i == 0 else "dim")
            if len(raw_lines) > 4:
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
                self.send_button.disabled = True
                self.perm_buttons[0].focus()
        else:
            self.permission_panel.add_class("empty")
            self.permission_preview.update(Text("Queue empty — no pending approvals.", style="dim"))
            for button in self.perm_buttons:
                button.disabled = True
            if self._perm_active:
                self._perm_active = False
                self._perm_index = 0
                self.input.disabled = False
                self.send_button.disabled = self.busy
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
        key = event.key
        if self._perm_active and self.queue.pending:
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
        focused = self.focused
        if focused is self.input:
            if key == "up" and self.action_buttons:
                event.stop()
                event.prevent_default()
                idx = min(self._action_index, len(self.action_buttons) - 1)
                self.action_buttons[idx].focus()
            return
        if focused in self.action_buttons:
            idx = self.action_buttons.index(focused)
            self._action_index = idx
            if key in ("down", "right"):
                self.action_buttons[(idx + 1) % len(self.action_buttons)].focus()
                self._action_index = (idx + 1) % len(self.action_buttons)
                event.stop()
                event.prevent_default()
            elif key in ("up", "left"):
                if idx == 0:
                    self.input.focus()
                else:
                    self.action_buttons[idx - 1].focus()
                    self._action_index = idx - 1
                event.stop()
                event.prevent_default()
            elif key == "escape":
                self.input.focus()
                event.stop()
                event.prevent_default()

    # -------------------------------------------------------------------- actions
    @on(Button.Pressed)
    def _on_any_button(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid in PERM_DECISIONS:
            self._resolve_permission(PERM_DECISIONS[bid])
        elif bid == "btn-send":
            self._submit_prompt()
        elif bid == "btn-clear":
            self._clear_input()
        elif bid == "btn-model":
            self._open_provider_modal()
        elif bid == "btn-persona":
            self._open_persona_modal()
        elif bid == "btn-voice":
            self._toggle_voice()
        elif bid == "btn-cam":
            self.run_worker(self._action_cam(), group="action")
        elif bid == "btn-scan":
            self.run_worker(self._action_scan(), group="action")
        elif bid == "btn-stats":
            self.run_worker(self._action_refresh_stats(), group="action")
        elif bid == "btn-brief":
            self.run_worker(self._action_brief(), group="action")
        elif bid == "btn-workspace":
            self.run_worker(self._action_workspace(), group="action")
        elif bid == "btn-deps":
            self.run_worker(self._action_deps(), group="action")
        elif bid == "btn-stt":
            self.run_worker(self._action_stt(), group="action")
        elif bid == "btn-speak":
            self.run_worker(self._action_speak_last(), group="action")

    def action_clear_view(self) -> None:
        self.chat_log.clear()
        self._log_system("Chat view cleared (SQLite history is kept).")

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.send_button.disabled = busy or bool(self.queue.pending)

    def _clear_input(self) -> None:
        self.input.value = ""
        self.input.focus()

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
        self._log_system("Voice muted — TTS output is off (STT still works)." if muted else "Voice unmuted — TTS output is on.")

    # ------------------------------------------------------------------ chat turn
    async def _run_turn(self, text: str, images: list[ImagePart] | None = None, display_text: str | None = None) -> None:
        if self.busy:
            self._log_system("Still working on the previous message — wait for it to finish.")
            return
        self._set_busy(True)
        try:
            self._log_user(display_text or text)
            self._live_text = ""
            self.live.display = True
            self.live.update(Text("FRIDAY is thinking…", style="dim italic"))

            def on_token(_delta: str, full: str) -> None:
                self._live_text = full
                t = Text()
                t.append("FRIDAY: ", style="bold green")
                t.append(full)
                self.live.update(t)

            def on_step() -> None:
                self._live_text = ""
                self.live.update(Text("FRIDAY is thinking…", style="dim italic"))

            def on_tool(name: str, args: dict) -> None:
                self._log_tool_call(name, args)

            result = await self.agent.respond(
                text, images=images, on_token=on_token, on_step=on_step, on_tool=on_tool
            )
            self.live.display = False
            self._log_assistant(result.text)
            self.last_assistant_text = result.text
            # Auto-speak only when TTS actually works; otherwise the startup Deps report
            # already explains it — avoid repeating an error after every single reply.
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
            if cmd == "help":
                self._log_block("Slash commands", HELP_TEXT)
            elif cmd == "home":
                self._open_home()
            elif cmd == "settings":
                self._open_settings()
            elif cmd == "history":
                self._open_history()
            elif cmd == "new":
                self._new_chat()
            elif cmd == "model":
                if not rest:
                    self._open_provider_modal()
                else:
                    bits = rest.split(None, 1)
                    self._hot_swap_provider(bits[0], bits[1].strip() if len(bits) > 1 else None)
            elif cmd == "persona":
                if not rest:
                    self._open_persona_modal()
                else:
                    persona = match_persona(rest)
                    if persona is None:
                        self._log_error(
                            "Unknown persona. Choose one of: " + ", ".join(p.name for p in PERSONAS)
                        )
                    else:
                        self._hot_swap_persona(persona.id)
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
            elif cmd == "workspace":
                res = await self.tools.execute("workspace_list", {"path": rest})
                self._log_block("workspace/", res.text, res.ok)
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

    # -------------------------------------------------------------- model/persona
    def _provider_choices(self) -> list[ProviderChoice]:
        choices: list[ProviderChoice] = []
        for pid in self.router.provider_ids():
            pcfg = self.router.provider_cfg(pid)
            label = pcfg.get("label", pid)
            if pid == "gguf":
                res = self.runtime.gguf_resolution()
                if res.ok:
                    model = res.stem
                    note = f"file {res.model_path.name} · mmproj {'yes' if res.projector_path else 'no'}"
                else:
                    model = "auto"
                    note = "no usable .gguf in llm.local/"
            elif pid == "mock":
                model = pcfg.get("model") or "mock-1"
                note = "offline demo · no API key needed"
            else:
                model = pcfg.get("model") or ""
                env = pcfg.get("api_key_env", "")
                note = "API key set" if env and os.environ.get(env, "").strip() else f"{env} not set"
            choices.append(ProviderChoice(pid=pid, label=label, model=model, note=note))
        return choices

    def _open_provider_modal(self) -> None:
        current_pid = active_provider(self.cfg)
        self.push_screen(
            ProviderScreen(self._provider_choices(), current_pid),
            self._on_provider_result,
        )

    def _on_provider_result(self, result: tuple[str, str] | None) -> None:
        if result:
            pid, model = result
            self._hot_swap_provider(pid, model)
        self._restore_chat_focus()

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

    def _open_persona_modal(self) -> None:
        self.push_screen(
            PersonaScreen(PERSONAS, active_persona(self.cfg)),
            self._on_persona_result,
        )

    def _on_persona_result(self, persona_id: str | None) -> None:
        if persona_id:
            self._hot_swap_persona(persona_id)
        self._restore_chat_focus()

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

    # --------------------------------------------------------- home / settings / history
    def _restore_chat_focus(self) -> None:
        if (
            self._mounted
            and len(self.screen_stack) == 1
            and not self._perm_active
            and not self.input.disabled
        ):
            self.input.focus()

    def _home_summary(self) -> str:
        pid, model = self.router.current()
        persona = get_persona(active_persona(self.cfg))
        return f"{PROVIDER_NAMES.get(pid, pid)} · {model}  |  {persona.name}  |  {self.session_id}"

    def _open_home(self) -> None:
        self.push_screen(HomeScreen(self._home_summary()), self._on_home_result)

    def _on_home_result(self, result: str | None) -> None:
        if result == "new":
            self._new_chat()
        elif result == "history":
            self._open_history()
        elif result == "settings":
            self._open_settings()
        elif result == "exit":
            self.exit()
        else:
            self._restore_chat_focus()

    def _new_chat(self) -> None:
        sid = self.db.new_session()
        self.runtime.set_session(sid)
        self.session_id = sid
        self.chat_log.clear()
        self.live.display = False
        self._log_system(f"New chat started · session {sid} (previous chats stay in History / SQLite).")
        self._refresh_status()
        self._refresh_device_panel()
        self._restore_chat_focus()

    def _open_history(self) -> None:
        self.push_screen(HistoryScreen(self.db.list_sessions(limit=30), self.session_id), self._on_history_result)

    def _on_history_result(self, result: str | None) -> None:
        if result == "__new__":
            self._new_chat()
            return
        if result:
            self.runtime.set_session(result)
            self.session_id = result
            self.chat_log.clear()
            self._load_history_to_log()
            self._log_system(f"Resumed session {result} — full history restored.")
            self._refresh_status()
            self._refresh_device_panel()
        self._restore_chat_focus()

    def _open_settings(self) -> None:
        self.push_screen(
            MenuScreen(
                "Settings",
                "Configure FRIDAY — changes apply immediately and are saved.",
                [
                    ("llm", "LLM (LLM Settings) — provider, persona, temperature, context, low-RAM"),
                    ("default_model", "Default Model (LLM, API Model) — local GGUF or cloud API"),
                    ("theme", "Theme — colors and appearance"),
                ],
            ),
            self._on_settings_result,
        )

    def _on_settings_result(self, result: str | None) -> None:
        if result == "llm":
            self._open_llm_settings()
        elif result == "default_model":
            self._open_default_model_menu()
        elif result == "theme":
            self._open_theme_menu()
        else:
            self._restore_chat_focus()

    def _open_llm_settings(self) -> None:
        caps = self.cfg["caps"]
        self.push_screen(
            MenuScreen(
                "LLM Settings",
                "Live LLM behavior — no restart needed.",
                [
                    ("provider", "Provider / Model (Swap Model)"),
                    ("persona", "Persona (system prompt)"),
                    ("temperature", f"Temperature — current {caps.get('temperature', 0.4)}"),
                    ("context", f"Context Window — current {caps.get('context_window', 4096)}"),
                    ("max_tokens", f"Max Reply Tokens — current {caps.get('llm_max_tokens', 600)}"),
                    ("low_ram", f"Low-RAM Mode — current {self.cfg.get('low_ram', {}).get('enabled', 'auto')}"),
                ],
            ),
            lambda value: self._on_llm_settings_result(value) if value is not None else self._open_settings(),
        )

    def _on_llm_settings_result(self, result: str | None) -> None:
        if result == "provider":
            self._open_provider_modal()
        elif result == "persona":
            self._open_persona_modal()
        elif result in ("temperature", "context", "max_tokens"):
            caps = self.cfg["caps"]
            key = {"temperature": "temperature", "context": "context_window", "max_tokens": "llm_max_tokens"}[result]
            hint = {
                "temperature": "0.0 (precise) to 1.5 (creative)",
                "context": "512 to 16384 tokens (lower saves RAM)",
                "max_tokens": "64 to 2048 tokens",
            }[result]
            self.push_screen(
                ValueScreen(f"Set {result}", str(caps.get(key, "")), hint),
                lambda value, setting=key: (
                    self._apply_caps_value(setting, value)
                    if value is not None
                    else self._open_llm_settings()
                ),
            )
        elif result == "low_ram":
            current = str(self.cfg.get("low_ram", {}).get("enabled", "auto"))
            self.push_screen(
                MenuScreen(
                    "Low-RAM Mode",
                    "Caps images/context/output on small devices.",
                    [("auto", "Auto (detect RAM)"), ("true", "Always On"), ("false", "Off")],
                    current=current,
                ),
                lambda value: self._apply_low_ram_choice(value) if value is not None else self._open_llm_settings(),
            )
        else:
            self._open_llm_settings()

    def _apply_caps_value(self, key: str, raw: str | None) -> None:
        if raw is None:
            self._restore_chat_focus()
            return
        try:
            val = float(raw) if key == "temperature" else int(raw)
            if key == "temperature" and not (0.0 <= val <= 1.5):
                raise ValueError("use 0.0 – 1.5")
            if key == "context_window" and not (512 <= val <= 16384):
                raise ValueError("use 512 – 16384")
            if key == "llm_max_tokens" and not (64 <= val <= 2048):
                raise ValueError("use 64 – 2048")
        except ValueError as exc:
            self._log_error(f"Invalid value for {key}: {exc}")
            self._restore_chat_focus()
            return
        self.cfg["caps"][key] = val
        self.runtime.save()
        self._refresh_status()
        self._refresh_device_panel()
        self._log_system(f"Setting → {key} = {val} (saved)")
        self._restore_chat_focus()

    def _apply_low_ram_choice(self, choice: str | None) -> None:
        if choice is None:
            self._restore_chat_focus()
            return
        value: bool | str = {"auto": "auto", "true": True, "false": False}[choice]
        self.cfg["low_ram"]["enabled"] = value
        self.runtime.telemetry.refresh()
        self.runtime.save()
        self._refresh_status()
        self._refresh_device_panel()
        self._log_system(f"Setting → low_ram.enabled = {value} (saved)")
        self._restore_chat_focus()

    def _open_default_model_menu(self) -> None:
        pid = active_provider(self.cfg)
        self.push_screen(
            MenuScreen(
                "Default Model",
                "Choose between a local LLM (GGUF) and a cloud API model.",
                [
                    ("local_llm", "Local LLM (GGUF via llama-server)"),
                    ("api_model", "API Model (OpenAI / Claude / Qwen / Groq / Grok / DeepSeek)"),
                    ("model_id", f"Edit Model ID for current provider ({PROVIDER_NAMES.get(pid, pid)})"),
                ],
                current="local_llm" if pid == "gguf" else (
                    "api_model" if pid in self.router.provider_ids() and pid != "mock" else None
                ),
            ),
            lambda value: self._on_default_model_result(value) if value is not None else self._open_settings(),
        )

    def _on_default_model_result(self, result: str | None) -> None:
        if result == "local_llm":
            res = self.runtime.gguf_resolution()
            if not res.ok:
                self._log_error(res.error)
                self._restore_chat_focus()
                return
            self._hot_swap_provider("gguf", "auto")
            self._restore_chat_focus()
        elif result == "api_model":
            cloud = [
                p for p in self.router.provider_ids()
                if p in ("openai", "claude", "qwen", "groq", "grok", "deepseek")
            ]
            if not cloud:
                self._log_error("No API providers available. Set an API key (e.g. OPENAI_API_KEY).")
                self._restore_chat_focus()
                return
            self.push_screen(
                MenuScreen(
                    "API Model",
                    "Pick the cloud provider for your default API model.",
                    [(p, f"{PROVIDER_NAMES.get(p, p)} — {self.router.model_for(p)}") for p in cloud],
                    current=active_provider(self.cfg),
                ),
                lambda value: self._on_api_provider_result(value) if value is not None else self._open_default_model_menu(),
            )
        elif result == "model_id":
            pid = active_provider(self.cfg)
            self.push_screen(
                ValueScreen(
                    f"Model ID · {PROVIDER_NAMES.get(pid, pid)}",
                    self.router.model_for(pid),
                    "Model name sent to the active provider",
                ),
                lambda value, p=pid: (
                    self._hot_swap_provider(p, value)
                    if value
                    else self._open_default_model_menu()
                ),
            )
        else:
            self._open_default_model_menu()

    def _on_api_provider_result(self, pid: str | None) -> None:
        if pid:
            self._hot_swap_provider(pid)
        self._restore_chat_focus()

    def _open_theme_menu(self) -> None:
        current = str(self.cfg.get("ui", {}).get("theme") or self.theme)
        self.push_screen(
            MenuScreen(
                "Theme",
                "Pick a Textual color theme — applies instantly and is saved.",
                [(name, name) for name in sorted(self.available_themes)],
                current=current,
            ),
            lambda value: self._apply_theme_choice(value) if value is not None else self._open_settings(),
        )

    def _apply_theme_choice(self, name: str | None) -> None:
        if name and name in self.available_themes:
            self.theme = name
            self.cfg.setdefault("ui", {})["theme"] = name
            self.runtime.save()
            self._log_system(f"Theme → {name} (saved)")
        self._restore_chat_focus()

    # ------------------------------------------------------------------- buttons
    async def _action_refresh_stats(self) -> None:
        self.runtime.telemetry.refresh()
        self.runtime.refresh_capabilities()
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
        self.push_screen(DepsScreen(self.deps_report), lambda _: self._restore_chat_focus())

    async def _action_workspace(self) -> None:
        res = await self.tools.execute("workspace_list", {"path": ""})
        self._log_block("workspace/ (sandbox — full read/write/delete, no approval needed)", res.text, res.ok)
        # Best-effort: open the folder in a desktop file manager when a display is available.
        if not self.runtime.telemetry.info.is_termux and (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        ):
            opener = shutil.which("xdg-open")
            if opener:
                try:
                    subprocess.Popen(
                        [opener, str(self.paths.workspace)],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                except OSError:
                    pass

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
            self._log_system("Voice is muted — unmute with Toggle Voice first.")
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
