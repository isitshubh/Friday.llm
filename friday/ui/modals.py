"""Rendering helpers shared by the command-only TUI: logo banner + dependency report.

FRIDAY has no option panels or option buttons — every option is a /command.
Only the security Permission Queue renders buttons (Approve Once / Always
Allow for Session / Deny).
"""
from __future__ import annotations

from rich.text import Text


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
    "bold #7dcfff",
    "bold #7aa2f7",
    "bold #7aa2f7",
    "bold #bb9af7",
    "bold #bb9af7",
    "bold #f7768e",
)


def friday_logo_text(width: int = 100) -> Text:
    """Render a colored FRIDAY banner that fits even on narrow phones."""
    art = BIG_LOGO if width >= 60 else (MEDIUM_LOGO if width >= 40 else TINY_LOGO)
    t = Text()
    lines = art.splitlines()
    for i, line in enumerate(lines):
        style = LOGO_GRADIENT[min(i, len(LOGO_GRADIENT) - 1)]
        t.append(line + "\n", style=style)
    tagline = "JUST A RATHER VERY INTELLIGENT SYSTEM" if width >= 40 else "AI TERMINAL ASSISTANT"
    t.append(tagline, style="bold #e0af68")
    return t
