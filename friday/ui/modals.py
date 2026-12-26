"""Textual modal screens: Provider/model swap, persona swap, dependency report."""
from __future__ import annotations

from dataclasses import dataclass

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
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
