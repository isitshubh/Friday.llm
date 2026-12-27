"""Offline mock provider (FRIDAY_MOCK=1) used for demos and automated tests."""
from __future__ import annotations

import asyncio
import json
import re
from typing import AsyncIterator

from .llm import last_message_has_image, last_user_text
from .personas import get_persona

_URL_RE = re.compile(r"https?://[^\s`'\"<>]+")


def _tool_block(name: str, arguments: dict) -> str:
    payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
    return f"```tool\n{payload}\n```"


def _summarize_tool_result(name: str, result: str) -> str:
    result = result.strip()
    if name == "workspace_list":
        lines = [ln for ln in result.splitlines() if ln.strip()]
        shown = "\n".join(lines[:6]) or "(empty)"
        return f"Here is the workspace listing ({len(lines)} entries):\n{shown}"
    if name == "knowledge_search":
        return "Here is what I found in the knowledge base:\n" + result[:450]
    if name == "run_shell":
        return "The command finished. Result:\n" + result[:450]
    return f"Done ({name}): {result[:350] or '(no output)'}"


def _compose(messages: list[dict], text: str, has_image: bool, persona: str = "FRIDAY Standard") -> str:
    if text.startswith("TOOL RESULT ["):
        m = re.match(r"TOOL RESULT \[([A-Za-z0-9_]+)\]", text)
        name = m.group(1) if m else "tool"
        body = text.split("\n", 1)[1] if "\n" in text else ""
        return _summarize_tool_result(name, body)
    if has_image:
        return (
            "Mock vision: I received a camera frame. I can see a desk with a keyboard, a mug and a "
            "terminal showing logs (offline mock caption — connect a real vision model for actual analysis)."
        )
    low = text.lower()
    if "run shell" in low:
        if ":" in text:
            command = text.split(":", 1)[1].strip() or "ls -la workspace/"
        else:
            command = "ls -la workspace/"
        return (
            "I can run that in workspace/. This needs your approval first.\n"
            + _tool_block("run_shell", {"command": command})
        )
    if "list workspace" in low or "workspace list" in low or "summarize workspace" in low:
        return "Let me look at workspace/ first.\n" + _tool_block("workspace_list", {"path": ""})
    if "save knowledge" in low:
        rest = text.split(":", 1)[1].strip() if ":" in text else text.split("knowledge", 1)[1].strip(" :")
        content = rest or "Note saved by the FRIDAY mock provider."
        if not content.lstrip().startswith("#"):
            content = f"# Mock Note\n\n{content}\n\n_Saved via mock provider._\n"
        return (
            "I'll save that to the knowledge base under generated/.\n"
            + _tool_block("knowledge_save", {"title": "Mock Note", "content": content})
        )
    if "search knowledge" in low:
        query = text.split("knowledge", 1)[1].strip(" :") or "FRIDAY"
        return "Searching the knowledge base.\n" + _tool_block("knowledge_search", {"query": query})
    if "open url" in low or "open link" in low or "open browser" in low:
        m = _URL_RE.search(text)
        url = m.group(0) if m else "https://example.com"
        return "Opening that link needs approval.\n" + _tool_block("open_url", {"url": url})
    if "download" in low:
        m = _URL_RE.search(text)
        if not m:
            return "Tell me which URL to download, for example: download https://example.com/file.txt"
        return "Downloading needs approval.\n" + _tool_block("download", {"url": m.group(0)})
    if "list bots" in low or "show bots" in low:
        return "Checking the bots folder.\n" + _tool_block("bot_list", {"type": ""})
    if low.startswith("web search") or "search the web" in low or "search web" in low or "look up online" in low:
        query = re.sub(r"(?i)^.*?(?:web search|search the web|search web|look up online)[:\s]*", "", text).strip(" :")
        return "Searching the live web.\n" + _tool_block("web_search", {"query": query or text, "limit": 5})
    if low.strip().startswith("remember ") or "remember that" in low:
        content = re.sub(r"(?i)^.*?remember( that)?[:,]?\s*", "", text).strip()
        return "Saving that to long-term memory.\n" + _tool_block("remember", {"content": content or text})
    return (
        f"[mock-1 · {persona}] I'm the offline FRIDAY demo model, so I can't reason for real yet, "
        f"but I received: \"{text[:280]}\".\n\nTry: \"list workspace\", \"run shell: ls -la\", "
        "\"search knowledge robotics\", \"save knowledge: ...\", or capture a camera frame. "
        "Use /help for commands, /web <query> for live search, or /model to switch provider."
    )


async def mock_stream(messages: list[dict], cfg: dict) -> AsyncIterator[str]:
    text = last_user_text(messages)
    persona = get_persona(cfg.get("active", {}).get("persona")).name
    reply = _compose(messages, text, last_message_has_image(messages), persona)
    delay = float(cfg.get("_mock_delay", 0.0))
    step = 18
    for i in range(0, len(reply), step):
        yield reply[i : i + step]
        if delay:
            await asyncio.sleep(delay)
