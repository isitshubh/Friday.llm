"""Rendering helpers for the command-driven FRIDAY TUI.

No option panels or option buttons exist — every option is a /command. Only
the Permission Queue renders buttons (Approve Once / Always Allow for Session /
Deny). Fresh Start uses a centered two-tone blocky FRIDAY wordmark.
"""
from __future__ import annotations

import re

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


def format_capabilities_text(deps_report=None) -> Text:
    """Numbered 'what FRIDAY can really do' diagnostics with styled sections."""
    t = Text()
    t.append("What FRIDAY can really do (working capabilities depend on /deps):\n", style="bold #f8fafc")
    features = [
        ("Chat with memory", " — local GGUF via llama-server, or cloud OpenAI/Claude/Qwen/Groq/Grok/DeepSeek. "
         "SQLite sessions, episodic + long-term memories, recall across past chats."),
        ("Live web", " — /web <query> or the web_search tool finds current facts/news; /fetch <url> or "
         "web_fetch reads a public page. Needs internet (DuckDuckGo HTML + Wikipedia fallback)."),
        ("Workspace control", " — workspace/ is FRIDAY's full read/write/delete sandbox: /dir, /workspace, "
         "workspace_* tools (no approval needed)."),
        ("Knowledge base", " — data.for.llm/ is auto-indexed (FTS5); /search, /scan, knowledge_search/save "
         "with [Source: data.for.llm/...] citations; AI notes go to data.for.llm/generated/."),
        ("Reusable bots", " — bots/classic/ on-demand prompt bots and bots/automation/ scheduled bots; "
         "/bots, /bot new/show/run/schedule/delete; bot_* tools let FRIDAY create/use them."),
        ("Local model control", " — /models lists llm.local/*.gguf and hot-swaps models; /restart restarts "
         "llama-server; auto-starts on launch and recovers mid-chat."),
        ("Games vs AI", " — /games lists 14 local games; /game <id> [move], /move <move>, /resign. "
         "No model tokens needed."),
        ("Permission Queue", " — shell, downloads, opening URLs, writes/deletes outside workspace and "
         "knowledge overwrites ask with exact previews (Approve Once / Always Allow / Deny); audit_log."),
        ("Restricted Python", " — /python runs allowlisted modules with workspace-only file access, "
         "timeout, memory and step limits (no approval needed)."),
        ("Voice & camera (optional)", " — TTS/STT and camera frame analysis when system tools exist; "
         "missing backends are reported in /deps with fix hints."),
        ("Low-RAM safeguards", " — context/image/output/tool caps tuned automatically and safely truncated."),
    ]
    for idx, (title, body) in enumerate(features, 1):
        t.append(f"  {idx:>2}. ", style="bold #7dcfff")
        t.append(title, style="bold #c9d1d9")
        t.append_text(highlighted_text(body))
        t.append("\n")
    missing = list(getattr(deps_report, "not_working", []) or [])
    t.append("\nNot available on this device right now (reported in /deps)\n", style="bold #e0af68")
    if missing:
        for item in missing:
            t.append("  • ", style="#e0af68")
            t.append(f"{item.name}", style="bold #c9d1d9")
            t.append(f" — {item.detail}\n", style="#9ca3af")
    else:
        t.append("  • Nothing missing — run /deps to refresh.\n", style="#9ca3af")
    t.append("\nHonest caveat:\n", style="bold #d18f6a")
    t.append(
        "  Tiny local models (~0.5B or less) are unreliable at autonomous tool-calling. Slash commands, "
        "explicit \"search the web for ...\" requests, bots, games and history recall work deterministically; "
        "complex tool use is far more reliable with a larger local model or a cloud model.\n",
        style="#c9d1d9",
    )
    t.append("\nImportant security note\n", style="bold #bb9af7")
    t.append(
        "  Never paste API keys or GitHub tokens into chat. Keys live in environment variables, not "
        "data/config.json. Sensitive actions go through the Permission Queue and every decision is "
        "written to audit_log.\n",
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
    if report.not_working:
        t.append("Not available on this device right now (reported in /deps)\n", style="#e0af68")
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
