"""Agent loop: persona system prompt, context trimming, tool calls, memory, citations."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from .knowledge import KnowledgeBase
from .llm import LLMRouter, ProviderError, last_user_text
from .paths import Paths
from .personas import get_persona
from .permissions import PermissionQueue
from .tools import ToolBox
from .types import ImagePart

TOOL_BLOCK_RE = re.compile(r"```(?:tool|friday-tool)\s*\n?(.*?)```", re.DOTALL)
IMAGE_COST_CHARS = 480


@dataclass
class ToolCall:
    name: str
    arguments: dict
    start: int
    end: int


@dataclass
class AgentResult:
    text: str
    provider: str
    model: str
    persona: str
    citations: list[str] = field(default_factory=list)
    tool_events: list[dict] = field(default_factory=list)


def parse_tool_call(text: str, valid_names: set[str] | None = None) -> ToolCall | None:
    for match in TOOL_BLOCK_RE.finditer(text or ""):
        raw = match.group(1).strip()
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("name") or obj.get("tool")
        if not isinstance(name, str) or not name:
            continue
        if valid_names is not None and name not in valid_names:
            continue
        args = obj.get("arguments", obj.get("args", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"input": args}
        if not isinstance(args, dict):
            args = {}
        return ToolCall(name=name, arguments=args, start=match.start(), end=match.end())
    return None


def strip_tool_blocks(text: str) -> str:
    return TOOL_BLOCK_RE.sub("", text or "").strip()


def message_chars(msg: dict) -> int:
    content = msg.get("content")
    if isinstance(content, str):
        return len(content)
    total = 0
    for part in content or []:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            total += len(str(part.get("text", "")))
        elif part.get("type") == "image":
            total += IMAGE_COST_CHARS
    return total


def truncate_message(msg: dict, max_chars: int) -> dict:
    """Trim a single message's text to ``max_chars`` (images survive, text is cut)."""
    content = msg.get("content")
    if isinstance(content, str):
        if len(content) <= max_chars:
            return msg
        suffix = " …[truncated]"
        keep = max(0, max_chars - len(suffix))
        return {**msg, "content": content[:keep] + suffix}
    max_chars = max(120, int(max_chars))
    budget = max_chars
    parts: list[dict] = []
    for part in content or []:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "image":
            parts.append(part)
            budget -= IMAGE_COST_CHARS
        elif part.get("type") == "text":
            text = str(part.get("text", ""))
            take = max(0, min(len(text), budget))
            if take > 0:
                cut = text[:take]
                if take < len(text):
                    cut = cut[: max(0, take - 14)] + " …[truncated]"
                parts.append({**part, "text": cut})
                budget -= take
            elif not any(p.get("type") == "text" for p in parts):
                parts.append({**part, "text": "(text truncated)"})
    return {**msg, "content": parts}


def fit_messages(messages: list[dict], budget_chars: int, system_share: float = 0.6) -> list[dict]:
    """Keep the system prompt plus the newest messages that fit the context budget."""
    if not messages:
        return []
    system = messages[0]
    rest = messages[1:]
    budget_chars = max(600, int(budget_chars))
    sys_chars = message_chars(system)
    allow = min(sys_chars, int(budget_chars * system_share))
    sys_msg = truncate_message(system, allow) if sys_chars > allow else system
    remaining = budget_chars - message_chars(sys_msg)

    selected: list[dict] = []
    for msg in reversed(rest):
        cost = message_chars(msg)
        if cost <= remaining:
            selected.append(msg)
            remaining -= cost
        elif not selected:
            selected.append(truncate_message(msg, max(160, remaining)))
            remaining = 0
            break
        else:
            break
    selected.reverse()
    # Conversation APIs expect the history to start with a user turn.
    while selected and selected[0].get("role") != "user":
        selected.pop(0)
    if not selected:
        selected.append({"role": "user", "content": "(conversation trimmed to fit the context window)"})
    return [sys_msg] + selected


TINY_MODEL_RE = re.compile(r"(?:^|[^0-9])(?:[0-9]+(?:\.[0-9]+)?m|0\.[1-5]b)(?:[^0-9]|$)", re.I)
WEB_INTENT_RE = re.compile(
    r"^(?:(?:search|look\s+up|find)(?:\s+(?:the|on))?\s*(?:web|internet|online)"
    r"|web\s*search|google)"
    r"\s*(?:for\s+)?[:\-]?\s*(.+)$",
    re.I,
)


def extract_web_query(text: str) -> str:
    """Return the query from an explicit 'search the web for ...' style request, else ''."""
    cleaned = re.sub(
        r"^(?:(?:hey|hi|ok|okay|please|can\s+you|could\s+you|would\s+you)\s+)+",
        "",
        (text or "").strip(),
        flags=re.I,
    )
    match = WEB_INTENT_RE.match(cleaned)
    if not match:
        return ""
    query = re.sub(r"\s+", " ", match.group(1)).strip(" :?-")
    return query[:300]


def use_compact_prompt(pid: str, model: str, caps: dict) -> bool:
    """Very small local GGUF models need a short system prompt to stay coherent."""
    mode = str(caps.get("compact_prompt", "auto")).strip().lower()
    if mode in ("true", "1", "always", "yes"):
        return True
    if mode in ("false", "0", "never", "no"):
        return False
    return pid == "gguf" and bool(TINY_MODEL_RE.search(model or ""))


def build_system_prompt(
    persona_prompt: str,
    tools_help: str,
    knowledge_context: str,
    memories: list[str],
    cfg: dict,
    provider_info: str,
    persona_name: str,
    history_context: str = "",
    compact: bool = False,
    compact_tools: bool = False,
    extra_system: str = "",
    web_context: str = "",
) -> str:
    caps = cfg["caps"]
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    if compact:
        parts = [
            persona_prompt.splitlines()[0] if persona_prompt else "You are FRIDAY.",
            f"Time: {now}. Setup: {provider_info} · {persona_name}.",
            "Reply directly in 1-2 short natural sentences. Never mention tools, commands, or a knowledge base.",
        ]
        if extra_system:
            parts.append("Bot role: " + re.sub(r"\s+", " ", extra_system).strip()[:400])
        if compact_tools and tools_help:
            parts += [
                'To use a tool, output ONLY one ```tool block: {"name": "TOOL_NAME", "arguments": {...}} — never write code or explain the tool.',
                'Example — User: "list workspace" → FRIDAY: ```tool\n{"name": "workspace_list", "arguments": {"path": ""}}\n```',
                "Tools: " + tools_help.strip(),
            ]
        if memories:
            parts.append("Memories: " + " | ".join(m[:140] for m in memories[:2]))
        if history_context:
            parts.append("Past chat recall:\n" + history_context[:400])
        if knowledge_context:
            parts.append("Knowledge:\n" + knowledge_context[:400])
        if web_context:
            parts.append(
                "Live web results (fetched just now; use them and keep URLs):\n"
                + web_context[:1200]
            )
        return "\n".join(parts)

    if extra_system:
        persona_prompt = (
            persona_prompt.rstrip()
            + "\n\n## Active bot instructions\n"
            + extra_system.strip()
        )
    parts = [
        persona_prompt,
        "",
        f"You are FRIDAY, running locally on the user's device inside a terminal. Current local time: {now}.",
        f"Active setup: {provider_info} · persona {persona_name} · low-RAM mode: "
        f"{'on' if cfg.get('_low_ram_active') else 'off'}.",
        "",
        "## Environment",
        "- workspace/ is your sandbox: you may read, create, update and delete files there without approval (workspace_* tools).",
        "- data.for.llm/ is the indexed knowledge base. Cite files as [Source: data.for.llm/<path>] whenever you use them.",
        "- llm.local/ holds local GGUF models and mmproj projectors; data/ is managed by FRIDAY (SQLite DB, config, camera frames).",
        "- bots/classic/ holds reusable prompt bots and bots/automation/ holds scheduled bots (manage with bot_* tools or /bot commands).",
        "- web_search and web_fetch fetch live public internet data read-only (no approval needed); cite URLs as [Source: https://...].",
        f"- Caps: context_window={caps['context_window']} tokens, images<={caps['max_image_px']}px, tool output<={caps['max_output_chars']} chars.",
        "",
        "## Tool protocol",
        "To call a tool, include exactly one fenced block in your reply:",
        "```tool",
        '{"name": "TOOL_NAME", "arguments": {"arg": "value"}}',
        "```",
        "The app runs it and sends back a user message starting with \"TOOL RESULT [name]\". Then either call one more tool or give the final answer. Never invent tool results; if a tool is denied, respect the denial.",
        "Shell commands, downloads (curl/wget), browser links, overwriting/deleting existing data.for.llm/ files and any change outside workspace/ are automatically queued for the user's approval. Do not ask for permission in text first — just call the tool and the app will prompt.",
        "Prefer knowledge_search before answering questions about the user's notes; prefer workspace_* tools for project files.",
        "Use history_search to recall earlier chats across all sessions when the user asks about past conversations, decisions, or preferences.",
        "",
        "## Tools",
        tools_help,
    ]
    if memories:
        parts += ["", "## Long-term memories about the user / project"] + [f"- {m}" for m in memories]
    if history_context:
        parts += [
            "",
            "## Relevant conversation history from earlier sessions (use it to recall; call history_search for more)",
            history_context,
        ]
    if knowledge_context:
        parts += [
            "",
            "## Retrieved knowledge (use it when relevant and keep the [Source: data.for.llm/<path>] citations)",
            knowledge_context,
        ]
    if web_context:
        cap = max(800, int(caps.get("max_output_chars", 2000)))
        parts += [
            "",
            "## Live web results (just fetched for this turn; use them and cite URLs as [Source: https://...])",
            web_context[:cap],
        ]
    return "\n".join(parts)


class FridayAgent:
    def __init__(
        self,
        paths: Paths,
        db,
        cfg: dict,
        router: LLMRouter,
        queue: PermissionQueue,
        tools: ToolBox,
        kb: KnowledgeBase,
        session_id: str | None = None,
    ):
        self.paths = paths
        self.db = db
        self.cfg = cfg
        self.router = router
        self.queue = queue
        self.tools = tools
        self.kb = kb
        self.session_id = session_id
        # Optional async callable wired by Runtime: auto-restarts llama-server on ConnectError.
        self.ensure_local: Callable[[], Any] | None = None

    def _sid(self) -> str:
        return self.session_id or self.db.current_session_id()

    def _budget(self, max_tokens: int) -> int:
        caps = self.cfg["caps"]
        ctx = int(caps["context_window"])
        return max(1200, (ctx - max_tokens) * 4)

    async def respond(
        self,
        user_text: str,
        images: list[ImagePart] | None = None,
        on_token: Callable[[str, str], None] | None = None,
        on_step: Callable[[], None] | None = None,
        on_tool: Callable[[str, dict], None] | None = None,
        persist_user: bool = True,
        extra_system: str = "",
    ) -> AgentResult:
        sid = self._sid()
        caps = self.cfg["caps"]
        pid, model = self.router.current()
        persona = get_persona(self.cfg.get("active", {}).get("persona"))
        max_tokens = int(caps.get("llm_max_tokens", 600))
        budget = self._budget(max_tokens)
        images = images or []

        # 1. Persist the user's message, then reload recent session history from SQLite.
        if persist_user:
            self.db.add_message(sid, "user", user_text)
        rows = self.db.recent_messages(sid, limit=int(caps.get("max_history_messages", 12)))
        history: list[dict] = [{"role": row["role"], "content": row["content"]} for row in rows]
        if not persist_user:
            history.append({"role": "user", "content": user_text})
        if history and history[-1]["role"] == "assistant":
            history.append({"role": "user", "content": user_text})
        if images:
            image_parts = [
                {
                    "type": "image",
                    "media_type": img.media_type,
                    "data": img.data,
                    "path": img.path,
                    "width": img.width,
                    "height": img.height,
                }
                for img in images
            ]
            last = history[-1]
            if isinstance(last["content"], str):
                last["content"] = [{"type": "text", "text": last["content"]}] + image_parts
            else:
                last["content"] = list(last["content"]) + image_parts

        # 2. Retrieve knowledge context + long-term memories for the system prompt.
        retrieval_query = user_text
        if images and retrieval_query.startswith("[Camera frame"):
            retrieval_query = "camera frame image description"
        compact = use_compact_prompt(pid, model, caps)
        allow_tools = (not compact) or bool(caps.get("compact_tools", False))
        tool_events: list[dict] = []
        collected_sources: list[str] = []
        web_context = ""
        if compact and not images:
            # Tiny local models rarely emit tool blocks reliably: honor an explicit
            # "search the web for ..." request deterministically and hand them the results.
            web_query = extract_web_query(user_text)
            if web_query:
                args_seen = {"query": web_query, "limit": 5}
                if on_tool is not None:
                    on_tool("web_search", args_seen)
                web_result = await self.tools.execute("web_search", args_seen)
                tool_events.append(
                    {
                        "name": "web_search",
                        "arguments": args_seen,
                        "ok": web_result.ok,
                        "preview": web_result.text[:200],
                    }
                )
                for src in web_result.sources:
                    if src not in collected_sources:
                        collected_sources.append(src)
                web_context = web_result.text if web_result.ok else f"Web search failed: {web_result.text}"
        if compact:
            # Skip heavyweight retrieval and long tool specs on tiny models.
            max_retrieval = 0
            knowledge_context, sources = "", []
            tools_help = (
                "workspace_list, workspace_read, workspace_write, knowledge_search, "
                "history_search, web_search, web_fetch, bot_list, bot_create, remember, "
                "python, run_shell, download, open_url"
                if allow_tools
                else ""
            )
        else:
            max_retrieval = max(500, min(2000, int(budget * 0.16)))
            knowledge_context, sources = self.kb.retrieve_for_prompt(
                retrieval_query, max_chars=max_retrieval, limit=3
            )
        memory_rows = self.db.recent_memories(limit=3, kinds=("longterm", "fact"))
        memories = [f"[{r['kind']}] {r['content'][:220]}" for r in memory_rows]

        # 2b. Recall relevant conversation history from other sessions + matching episodic memories.
        history_limit = max(300, min(900, int(budget * 0.12)))
        history_lines: list[str] = []
        try:
            matched = self.db.search_messages(retrieval_query, limit=5, exclude_session=sid)
            for row in reversed(matched):
                who = "User" if row["role"] == "user" else "FRIDAY"
                text = re.sub(r"\[Source: data\.for\.llm/[^\]]+\]", "", row["content"])
                text = re.sub(r"\s+", " ", text).strip()[:200]
                history_lines.append(f"- [{str(row['created_at'])[:10]} · {row['session_id']}] {who}: {text}")
            mem_rows = self.db.search_memories(
                retrieval_query, limit=3, kinds=("episodic",), exclude_session=sid
            )
            for row in reversed(mem_rows):
                history_lines.append(f"- [memory] {re.sub(r'\\s+', ' ', row['content']).strip()[:200]}")
        except Exception:
            history_lines = []
        history_context = "\n".join(history_lines)[:history_limit]

        provider_info = f"{self.router.provider_name(pid)} / {model}"
        system = build_system_prompt(
            persona.prompt,
            self.tools.help_text(),
            knowledge_context,
            memories,
            self.cfg,
            provider_info,
            persona.name,
            history_context=history_context,
            compact=compact,
            compact_tools=allow_tools,
            extra_system=extra_system,
            web_context=web_context,
        )
        raw: list[dict] = [{"role": "system", "content": system}] + history

        # 3. Tool loop.
        final_text = ""
        for src in sources:
            if src not in collected_sources:
                collected_sources.append(src)
        max_steps = int(caps.get("max_tool_steps", 4)) if allow_tools else 0
        for step in range(max_steps + 1):
            if step > 0 and on_step is not None:
                on_step()
            fitted = fit_messages(raw, budget)
            acc = ""
            retried_local = False
            while True:
                acc = ""
                try:
                    async for delta in self.router.stream(
                        pid, fitted, model=model, max_tokens=max_tokens
                    ):
                        acc += delta
                        if on_token is not None:
                            on_token(delta, acc)
                    break
                except ProviderError as exc:
                    # Local llama-server was stopped mid-session: restart it once and retry.
                    if (
                        not retried_local
                        and pid == "gguf"
                        and self.ensure_local is not None
                        and "not reachable" in str(exc)
                    ):
                        retried_local = True
                        if on_step is not None:
                            on_step()
                        if await self.ensure_local():
                            continue
                    raise
            call = parse_tool_call(acc, set(self.tools.names())) if (allow_tools and step < max_steps) else None
            if call is None:
                final_text = strip_tool_blocks(acc).strip()
                if not final_text:
                    if acc.strip():
                        final_text = "(Reached the tool-step limit before finishing. Ask me to continue.)"
                    else:
                        final_text = "(The model returned an empty response.)"
                break
            if on_tool is not None:
                on_tool(call.name, call.arguments)
            result = await self.tools.execute(call.name, call.arguments)
            tool_events.append(
                {
                    "name": call.name,
                    "arguments": call.arguments,
                    "ok": result.ok,
                    "preview": result.text[:200],
                }
            )
            for src in result.sources:
                if src not in collected_sources:
                    collected_sources.append(src)
            raw.append({"role": "assistant", "content": acc})
            raw.append(
                {
                    "role": "user",
                    "content": f"TOOL RESULT [{call.name}] ok={result.ok}:\n{result.text.strip() or '(no output)'}",
                }
            )

        # 4. Cite retrieved/tool sources.
        citations = [s for s in collected_sources if s][:5]
        for src in citations:
            marker = src if str(src).startswith(("http://", "https://")) else f"data.for.llm/{src}"
            if f"[Source: {marker}]" not in final_text:
                final_text += f"\n[Source: {marker}]"

        # 5. Persist assistant reply and episodic memory.
        self.db.add_message(
            sid, "assistant", final_text, provider=pid, model=model, persona=persona.id, citations=citations
        )
        compact_user = re.sub(r"\s+", " ", user_text).strip()[:160]
        compact_reply = re.sub(r"\s+", " ", final_text).strip()[:260]
        if images:
            compact_user = "[image] " + compact_user
        self.db.add_memory(f"User: {compact_user} | FRIDAY: {compact_reply}", "episodic", sid)
        return AgentResult(
            text=final_text,
            provider=pid,
            model=model,
            persona=persona.id,
            citations=citations,
            tool_events=tool_events,
        )
