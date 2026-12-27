"""Rendering helpers for the command-driven FRIDAY TUI.

No option panels or option buttons exist — every option is a /command. Only
the Permission Queue renders buttons (Approve Once / Always Allow for Session /
Deny). Fresh Start uses a centered two-tone blocky FRIDAY wordmark.
"""
from __future__ import annotations

import re

from rich.console import Console
from rich.text import Text

HIGHLIGHT_RE = re.compile(
    r"(/[a-z][a-z0-9-]*|<[^>]+>|data\.for\.llm/[\w./-]*|llm\.local/|workspace/|bots/|audit_log)"
)

BLOCK_GLYPHS: dict[str, tuple[str, ...]] = {
    "F": ("█████", "██   ", "████ ", "██   ", "██   "),
    "R": ("████ ", "██ ██", "████ ", "██ ██", "██ ██"),
    "I": ("█████", "  ██ ", "  ██ ", "  ██ ", "█████"),
    "D": ("████ ", "██ ██", "██ ██", "██ ██", "████ "),
    "A": (" ███ ", "██ ██", "█████", "██ ██", "██ ██"),
    "Y": ("██ ██", "██ ██", " ███ ", "  ██ ", "  ██ "),
}


def highlighted_text(text: str, base_style: str = "#c9d1d9") -> Text:
    """Light-gray text with slash commands and project paths highlighted."""
    out = Text()
    pos = 0
    for match in HIGHLIGHT_RE.finditer(text):
        if match.start() > pos:
            out.append(text[pos : match.start()], style=base_style)
        out.append(match.group(0), style="bold #7dcfff")
        pos = match.end()
    if pos < len(text):
        out.append(text[pos:], style=base_style)
    return out


def fresh_wordmark_text(width: int = 100, height: int | None = None) -> Text:
    """Centered blocky pixel wordmark 'FRIDAY', gray first half -> bright white.

    Scales from wide double-block art down to compact ASCII so it always fits
    both the available width and (when given) terminal height.
    """
    width = max(8, int(width))
    if height is not None and int(height) < 15:
        # Very short terminal: keep a single compact centered line.
        t = Text(justify="center")
        t.append("FRI", style="bold #6b7280")
        t.append("DAY", style="bold #f8fafc")
        return t
    tiny = height is not None and int(height) < 21
    if width >= 72 and not tiny:
        wide = True
    else:
        wide = False
    if width >= 36 and not tiny:
        parts: list[list[str]] = []
        for ch in "FRIDAY":
            glyph = BLOCK_GLYPHS[ch]
            if wide:
                glyph = tuple("".join(c * 2 for c in line) for line in glyph)
            parts.append(list(glyph))
        # Two-tone blocky wordmark: dim gray on the left -> bright white on the right.
        shades = ("#4b5563", "#5b6472", "#737d8c", "#a8b2c1", "#e5e7eb", "#ffffff")
        t = Text(justify="center")
        for r in range(5):
            for idx, lines in enumerate(parts):
                style = f"bold {shades[idx]}"
                t.append(lines[r], style=style)
                if idx < len(parts) - 1:
                    t.append("  " if wide else " ", style=style)
            t.append("\n")
        return t
    if width >= 25:
        t = Text(justify="center")
        for line in TINY_LOGO.splitlines():
            cut = max(1, len(line) // 2)
            t.append(line[:cut], style="bold #6b7280")
            t.append(line[cut:], style="bold #f8fafc")
            t.append("\n")
        return t
    t = Text(justify="center")
    t.append("FRI", style="bold #6b7280")
    t.append("DAY", style="bold #f8fafc")
    return t


def wrap_rich_text(text: Text, width: int) -> Text:
    """Wrap styled Rich text to ``width`` columns with hanging indentation.

    List markers (`` 1.``, ``•``, ``✓``, ``✗``), bullets and leading indent are
    preserved so wrapped continuation lines stay aligned and terminal output
    never clips or turns into a ragged wall of text.
    """
    width = max(8, int(width))
    console = Console(width=width, force_terminal=False, color_system=None, legacy_windows=False)
    out = Text()
    for line_no, raw_line in enumerate(text.split("\n")):
        if line_no:
            out.append("\n")
        plain = raw_line.plain
        if not plain:
            continue
        match = re.match(r"^(\s*(?:\d+\.|•|✓|✗|[›·-])?\s*)", plain)
        prefix_len = len(match.group(1)) if match else 0
        if prefix_len >= len(plain):
            prefix_len = len(plain) - len(plain.lstrip())
        prefix = raw_line[:prefix_len]
        body = raw_line[prefix_len:]
        out.append_text(prefix)
        wrapped = body.wrap(console, max(4, width - prefix_len))
        if not wrapped:
            continue
        out.append_text(wrapped[0])
        continuation = " " * prefix_len
        for wrapped_line in wrapped[1:]:
            out.append("\n" + continuation)
            out.append_text(wrapped_line)
    while out.plain.endswith("\n"):
        out.rstrip()
    return out


def format_capabilities_text(deps_report=None) -> Text:
    """Compact, clean 'what FRIDAY can really do' diagnostics."""
    t = Text()
    t.append(
        "What FRIDAY can really do (working capabilities depend on /deps):\n",
        style="bold #f8fafc",
    )
    features = [
        ("Chat with memory", " — local GGUF or cloud (OpenAI/Claude/Qwen/Groq/Grok/DeepSeek) · SQLite history"),
        ("Live web", " — /web <query> · /fetch <url> (needs internet)"),
        ("Workspace control", " — /dir · /workspace sandbox (read/write/delete)"),
        ("Knowledge base", " — /search · /scan · data.for.llm/ auto-indexed"),
        ("Reusable bots", " — /bots · /bot new/run/schedule/delete (classic + automation)"),
        ("Local model control", " — /models · /restart (hot-swap + auto-start)"),
        ("Games vs AI", " — 14 local games: /games · /game · /move · /resign"),
        ("Permission Queue", " — Approve Once / Always Allow / Deny · audit_log"),
        ("Restricted Python", " — /python (workspace-only sandbox)"),
        ("Voice & camera (optional)", " — /deps shows available backends and fixes"),
        ("Low-RAM safeguards", " — automatic context/output/tool caps"),
    ]
    for idx, (title, body) in enumerate(features, 1):
        t.append(f"  {idx:>2}. ", style="bold #7dcfff")
        t.append(title, style="bold #c9d1d9")
        t.append_text(highlighted_text(body))
        t.append("\n")
    missing = list(getattr(deps_report, "not_working", []) or [])
    t.append(
        "\nNot available on this device right now (reported in /deps):\n",
        style="bold #e0af68",
    )
    if missing:
        t.append("  " + ", ".join(item.name for item in missing) + "\n", style="#9ca3af")
    elif deps_report is not None:
        t.append("  none — every check is available\n", style="#9ca3af")
    else:
        t.append("  run /deps to check this device\n", style="#9ca3af")
    t.append("  Honest caveat: ", style="bold #d18f6a")
    t.append(
        "~0.5B local models are unreliable at tool calling; slash commands, web, bots and games still work.\n",
        style="#c9d1d9",
    )
    t.append("  Important security note: ", style="bold #bb9af7")
    t.append(
        "never paste keys or tokens in chat; sensitive actions use the Permission Queue (audit_log).",
        style="#c9d1d9",
    )
    return t

def deps_rich_text(report) -> Text:
    """Render the dependency report as two explicit lists (Working / Not Working)."""
    t = Text()
    t.append(f"Working ({len(report.working)})\n", style="bold green")
    for item in report.working:
        t.append(f"  ✓ {item.name}", style="green")
        t.append(f" — {item.detail}\n", style="dim")
    t.append("\n")
    bad_style = "bold red" if report.required_failures else "bold #e0af68"
    t.append(f"Not Working ({len(report.not_working)})\n", style=bad_style)
    if not report.not_working:
        t.append("  (none)\n", style="dim")
    for item in report.not_working:
        color = "red" if item.required else "#e0af68"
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
