"""Textual modal screens: logo/home menu, settings, history, model/persona, deps."""
from __future__ import annotations

from dataclasses import dataclass

from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, OptionList, Static
from textual.widgets.option_list import Option


@dataclass
class ProviderChoice:
    pid: str
    label: str
    model: str
    note: str = ""


class ProviderScreen(ModalScreen[tuple[str, str] | None]):
    """Pick a provider from the list (Up/Down + Enter) and edit the model id."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, choices: list[ProviderChoice], current_pid: str, current_model: str = ""):
        super().__init__()
        self.choices = choices
        self.current_pid = current_pid
        self._selected_pid = (
            current_pid if any(c.pid == current_pid for c in choices) else (choices[0].pid if choices else "")
        )

    def _choice(self, pid: str) -> ProviderChoice | None:
        return next((c for c in self.choices if c.pid == pid), None)

    def _label(self, c: ProviderChoice) -> str:
        base = f"{c.label} — {c.model}"
        return base + (f"  ({c.note})" if c.note else "")

    def compose(self) -> ComposeResult:
        current = self._choice(self._selected_pid)
        with Vertical(classes="dialog", id="provider-dialog"):
            yield Static("Swap Model", classes="dialog-title")
            yield Static("Hot-swap provider / model — the SQLite session stays open.", classes="dialog-subtitle")
            yield OptionList(*[Option(self._label(c), id=c.pid) for c in self.choices], id="provider-list", compact=True)
            yield Static("Model ID (edit for any custom model):", classes="field-label")
            yield Input(
                value=current.model if current else "",
                placeholder="model id",
                id="model-input",
                compact=True,
            )
            with Horizontal(classes="dialog-buttons"):
                yield Button("Apply", id="apply", variant="primary", compact=True)
                yield Button("Cancel", id="cancel", compact=True)

    def on_mount(self) -> None:
        if getattr(self.app, "_compact", False):
            self.query_one(".dialog").add_class("compact")
        option_list = self.query_one("#provider-list", OptionList)
        for index, choice in enumerate(self.choices):
            if choice.pid == self._selected_pid:
                option_list.highlighted = index
                break
        option_list.focus()
        self._sync_input()

    def _sync_input(self) -> None:
        ol = self.query_one("#provider-list", OptionList)
        idx = ol.highlighted
        if idx is None or not (0 <= idx < len(self.choices)):
            return
        choice = self.choices[idx]
        self._selected_pid = choice.pid
        self.query_one("#model-input", Input).value = choice.model

    @on(OptionList.OptionHighlighted, "#provider-list")
    def _on_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        pid = event.option.id or ""
        if self._choice(pid) is not None:
            self._selected_pid = pid
            self.query_one("#model-input", Input).value = self._choice(pid).model  # type: ignore[union-attr]

    @on(OptionList.OptionSelected, "#provider-list")
    def _on_selected(self, event: OptionList.OptionSelected) -> None:
        self._apply(event.option.id or self._selected_pid)

    @on(Input.Submitted, "#model-input")
    def _on_input_submitted(self) -> None:
        self._apply(self._selected_pid)

    @on(Button.Pressed, "#apply")
    def _on_apply(self) -> None:
        self._apply(self._selected_pid)

    @on(Button.Pressed, "#cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    def _apply(self, pid: str) -> None:
        choice = self._choice(pid)
        if choice is None:
            self.dismiss(None)
            return
        model = self.query_one("#model-input", Input).value.strip() or choice.model
        self.dismiss((choice.pid, model))

    def action_cancel(self) -> None:
        self.dismiss(None)


class PersonaScreen(ModalScreen[str | None]):
    """Pick a persona preset; applying updates the system prompt immediately."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, personas: list, current_id: str):
        super().__init__()
        self.personas = personas
        self.current_id = current_id

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog", id="persona-dialog"):
            yield Static("Swap Persona", classes="dialog-title")
            yield Static("System prompt and behavior update immediately.", classes="dialog-subtitle")
            yield OptionList(
                *[Option(f"{p.name} — {p.tagline}", id=p.id) for p in self.personas],
                id="persona-list",
                compact=True,
            )
            with Horizontal(classes="dialog-buttons"):
                yield Button("Cancel", id="cancel", compact=True)

    def on_mount(self) -> None:
        if getattr(self.app, "_compact", False):
            self.query_one(".dialog").add_class("compact")
        ol = self.query_one("#persona-list", OptionList)
        for index, persona in enumerate(self.personas):
            if persona.id == self.current_id:
                ol.highlighted = index
                break
        ol.focus()

    @on(OptionList.OptionSelected, "#persona-list")
    def _on_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    @on(Button.Pressed, "#cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


def deps_rich_text(report) -> Text:
    """Render the dependency report as two explicit lists (Working / Not Working)."""
    t = Text()
    t.append(f"Working ({len(report.working)})\n", style="bold green")
    for item in report.working:
        t.append(f"  ✓ {item.name}", style="green")
        t.append(f" — {item.detail}\n", style="dim")
    t.append("\n")
    bad_style = "bold red" if report.required_failures else "bold yellow"
    t.append(f"Not Working ({len(report.not_working)})\n", style=bad_style)
    if not report.not_working:
        t.append("  (none)\n", style="dim")
    for item in report.not_working:
        color = "red" if item.required else "yellow"
        t.append("  ✗ ", style=color)
        t.append(item.name, style=f"bold {color}")
        t.append(f" [{item.level}] — {item.detail}\n", style=color)
        if item.hint:
            t.append(f"      fix: {item.hint}\n", style="dim")
    t.append(f"\nChecked {report.checked_at} · status {report.chip()}", style="dim")
    return t


class DepsScreen(ModalScreen[None]):
    """Modal showing the full dependency report."""

    BINDINGS = [Binding("escape", "close", "Close")]

    def __init__(self, report):
        super().__init__()
        self.report = report

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog", id="deps-dialog"):
            yield Static("Dependency Check", classes="dialog-title")
            with VerticalScroll(id="deps-scroll"):
                yield Static(deps_rich_text(self.report), id="deps-content")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Close", id="close", variant="primary", compact=True)

    def on_mount(self) -> None:
        if getattr(self.app, "_compact", False):
            self.query_one(".dialog").add_class("compact")
        self.query_one("#close", Button).focus()

    @on(Button.Pressed, "#close")
    def _on_close(self) -> None:
        self.dismiss(None)

    def action_close(self) -> None:
        self.dismiss(None)


# ----------------------------------------------------------------------- home / logo
BIG_LOGO = """\
███████╗ █████╗ ██╗   ██╗██╗   ██╗██████╗  █████╗
██╔════╝██╔══██╗╚██╗ ██╔╝╚██╗ ██╔╝██╔══██╗██╔══██╗
█████╗  ███████║ ╚████╔╝  ╚████╔╝ ██████╔╝███████║
██╔══╝  ██╔══██║  ╚██╔╝    ╚██╔╝  ██╔══██╗██╔══██║
██║     ██║  ██║   ██║      ██║   ██████╔╝██║  ██║
╚═╝     ╚═╝  ╚═╝   ╚═╝      ╚═╝   ╚═════╝ ╚═╝  ╚═╝"""

MEDIUM_LOGO = """\
 ___ ____ _____ _   _ ___ ____
| __|  _ \\_   _| | | |_ _|  _ \\
| _|| |_) || | | |_| || || |_) |
|___|_.__/ |_|  \\___/|___|_.__/"""

TINY_LOGO = """\
╔═╗ ╦ ╔╦╗ ╦ ╔╗╔ ╔═╗ ╔═╗
║═╬╗ ║  ║  ║ ║║║ ║╣  ╠═╣
╚═╝╚ ╩  ╩  ╩ ╝╚╝ ╚═╝ ╩ ╩"""

LOGO_GRADIENT = (
    "bold bright_cyan",
    "bold #4cc9f0",
    "bold #4ea8de",
    "bold #7aa2f7",
    "bold #bb9af7",
    "bold bright_magenta",
)


def friday_logo_text(width: int = 100) -> Text:
    """Render a big colored FRIDAY banner that fits even on narrow phones."""
    art = BIG_LOGO if width >= 60 else (MEDIUM_LOGO if width >= 40 else TINY_LOGO)
    t = Text()
    lines = art.splitlines()
    for i, line in enumerate(lines):
        style = LOGO_GRADIENT[min(i, len(LOGO_GRADIENT) - 1)]
        t.append(line + "\n", style=style)
    tagline = "JUST A RATHER VERY INTELLIGENT SYSTEM" if width >= 40 else "AI TERMINAL ASSISTANT"
    t.append(tagline, style="bold yellow")
    return t


class HomeScreen(ModalScreen[str | None]):
    """Fresh-start splash: big colored FRIDAY logo + main options."""

    BINDINGS = [
        Binding("escape", "cancel", "Continue chat"),
        Binding("1", "opt_new", "New Chat", show=False),
        Binding("2", "opt_history", "History", show=False),
        Binding("3", "opt_settings", "Settings", show=False),
        Binding("4", "opt_exit", "Exit", show=False),
    ]

    def __init__(self, summary: str = ""):
        super().__init__()
        self.summary = summary
        self.home_buttons: list[Button] = []

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog home-dialog", id="home-dialog"):
            yield Static(friday_logo_text(getattr(self.app, "size", None).width if getattr(self.app, "size", None) else 100), id="friday-logo", classes="friday-logo")
            yield Static(self.summary, classes="home-subtitle")
            with Grid(id="home-menu"):
                yield Button("1 · New Chat", id="home-new", variant="primary", compact=True)
                yield Button("2 · History", id="home-history", compact=True)
                yield Button("3 · Settings", id="home-settings", compact=True)
                yield Button("4 · Exit", id="home-exit", compact=True)

    def on_mount(self) -> None:
        if getattr(self.app, "_compact", False):
            self.query_one(".dialog").add_class("compact")
        self.home_buttons = [
            self.query_one(f"#{bid}", Button)
            for bid in ("home-new", "home-history", "home-settings", "home-exit")
        ]
        self.home_buttons[0].focus()

    def on_resize(self, event: events.Resize) -> None:
        self.query_one("#friday-logo", Static).update(friday_logo_text(event.size.width))

    def on_key(self, event: events.Key) -> None:
        if event.key in ("up", "left"):
            idx = self.home_buttons.index(self.focused) if self.focused in self.home_buttons else 0
            self.home_buttons[(idx - 1) % len(self.home_buttons)].focus()
            event.stop()
            event.prevent_default()
        elif event.key in ("down", "right"):
            idx = self.home_buttons.index(self.focused) if self.focused in self.home_buttons else 0
            self.home_buttons[(idx + 1) % len(self.home_buttons)].focus()
            event.stop()
            event.prevent_default()

    @on(Button.Pressed, "#home-new")
    def _new(self) -> None:
        self.dismiss("new")

    @on(Button.Pressed, "#home-history")
    def _history(self) -> None:
        self.dismiss("history")

    @on(Button.Pressed, "#home-settings")
    def _settings(self) -> None:
        self.dismiss("settings")

    @on(Button.Pressed, "#home-exit")
    def _exit(self) -> None:
        self.dismiss("exit")

    def action_opt_new(self) -> None:
        self.dismiss("new")

    def action_opt_history(self) -> None:
        self.dismiss("history")

    def action_opt_settings(self) -> None:
        self.dismiss("settings")

    def action_opt_exit(self) -> None:
        self.dismiss("exit")

    def action_cancel(self) -> None:
        self.dismiss(None)


class MenuScreen(ModalScreen[str | None]):
    """Reusable keyboard/mouse menu for Settings and its submenus."""

    BINDINGS = [Binding("escape", "cancel", "Back")]

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        options: list[tuple[str, str]] | None = None,
        current: str | None = None,
    ):
        super().__init__()
        self.title_text = title
        self.subtitle_text = subtitle
        self.options = options or []
        self.current = current

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog", id="menu-dialog"):
            yield Static(self.title_text, classes="dialog-title")
            if self.subtitle_text:
                yield Static(self.subtitle_text, classes="dialog-subtitle")
            opts = []
            for value, label in self.options:
                mark = "  ● " if value == self.current else "  "
                opts.append(Option(mark + label, id=value))
            yield OptionList(*opts, id="menu-list", compact=True)
            with Horizontal(classes="dialog-buttons"):
                yield Button("Back", id="back", compact=True)

    def on_mount(self) -> None:
        if getattr(self.app, "_compact", False):
            self.query_one(".dialog").add_class("compact")
        ol = self.query_one("#menu-list", OptionList)
        if self.current is not None:
            for i, (value, _label) in enumerate(self.options):
                if value == self.current:
                    ol.highlighted = i
                    break
        ol.focus()

    @on(OptionList.OptionSelected, "#menu-list")
    def _on_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    @on(Button.Pressed, "#back")
    def _on_back(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class ValueScreen(ModalScreen[str | None]):
    """Small numeric/text input screen for LLM settings."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, title: str, current: str, hint: str = ""):
        super().__init__()
        self.title_text = title
        self.current = current
        self.hint = hint

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog", id="value-dialog"):
            yield Static(self.title_text, classes="dialog-title")
            if self.hint:
                yield Static(self.hint, classes="dialog-subtitle")
            yield Input(value=self.current, id="value-input", compact=True)
            with Horizontal(classes="dialog-buttons"):
                yield Button("Apply", id="apply", variant="primary", compact=True)
                yield Button("Cancel", id="cancel", compact=True)

    def on_mount(self) -> None:
        if getattr(self.app, "_compact", False):
            self.query_one(".dialog").add_class("compact")
        inp = self.query_one("#value-input", Input)
        inp.focus()
        inp.cursor_position = len(self.current)

    @on(Input.Submitted, "#value-input")
    def _on_submit(self) -> None:
        self.dismiss(self.query_one("#value-input", Input).value.strip())

    @on(Button.Pressed, "#apply")
    def _on_apply(self) -> None:
        self.dismiss(self.query_one("#value-input", Input).value.strip())

    @on(Button.Pressed, "#cancel")
    def _on_cancel(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class HistoryScreen(ModalScreen[str | None]):
    """Browse saved chats and resume one, or start a new chat."""

    BINDINGS = [Binding("escape", "cancel", "Back")]

    def __init__(self, sessions: list[dict], current_session: str):
        super().__init__()
        self.sessions = sessions
        self.current_session = current_session

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog", id="history-dialog"):
            yield Static("Chat History", classes="dialog-title")
            yield Static("Pick a saved session to resume (all chats stay in SQLite).", classes="dialog-subtitle")
            if self.sessions:
                opts = []
                for s in self.sessions:
                    when = str(s.get("last_at", ""))[:16].replace("T", " ")
                    title = str(s.get("title", ""))[:52]
                    mark = "● " if s["session_id"] == self.current_session else "  "
                    label = f"{mark}{title}  ({s['messages']} msgs · {when})"
                    opts.append(Option(label, id=s["session_id"]))
                yield OptionList(*opts, id="history-list", compact=True)
            else:
                yield Static("No saved conversations yet. Start a New Chat!", classes="dialog-subtitle")
            with Horizontal(classes="dialog-buttons"):
                yield Button("New Chat", id="new-chat", variant="primary", compact=True)
                yield Button("Back", id="back", compact=True)

    def on_mount(self) -> None:
        if getattr(self.app, "_compact", False):
            self.query_one(".dialog").add_class("compact")
        ol = self.query_one("#history-list", OptionList) if self.sessions else None
        if ol is not None:
            for i, s in enumerate(self.sessions):
                if s["session_id"] == self.current_session:
                    ol.highlighted = i
                    break
            ol.focus()
        else:
            self.query_one("#new-chat", Button).focus()

    @on(OptionList.OptionSelected, "#history-list")
    def _on_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    @on(Button.Pressed, "#new-chat")
    def _on_new(self) -> None:
        self.dismiss("__new__")

    @on(Button.Pressed, "#back")
    def _on_back(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)
