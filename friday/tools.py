"""Tool implementations used by the FRIDAY agent (and slash commands)."""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .bots import BOT_TYPES, BotManager
from .knowledge import KnowledgeBase, KnowledgeError, KnowledgeExistsError, slugify
from .paths import Paths
from .permissions import PermissionQueue, format_preview
from .restricted_python import run_restricted_python
from .web import WebClient, WebError

# name -> one-line description shown to the model
TOOL_SPECS: dict[str, str] = {
    "workspace_list": "workspace_list(path=\"\") — list files/folders inside workspace/.",
    "workspace_read": "workspace_read(path) — read a text file inside workspace/.",
    "workspace_write": "workspace_write(path, content) — create or overwrite a file inside workspace/ (no approval needed).",
    "workspace_delete": "workspace_delete(path) — delete a file or subfolder inside workspace/ (no approval needed).",
    "knowledge_search": "knowledge_search(query) — search indexed data.for.llm/ chunks; always cite returned data.for.llm/<path>.",
    "knowledge_save": "knowledge_save(title, content) — save new knowledge as data.for.llm/generated/<slug>.md and index it. Overwriting an existing file needs user approval.",
    "file_write": "file_write(path, content) — write a file anywhere. Inside workspace/ and new data.for.llm/ files are automatic; overwriting knowledge or writing outside workspace/ needs approval.",
    "file_delete": "file_delete(path) — delete a file/folder. Free inside workspace/; deleting existing knowledge or anything outside workspace/ needs approval.",
    "run_shell": "run_shell(command) — run a shell command with cwd=workspace/. ALWAYS requires user approval and is time-limited.",
    "python": "python(code) — run Python in a restricted sandbox (allowlisted modules, workspace-only file access, short timeout, capped output).",
    "download": "download(url, dest=\"\") — download an http(s) URL with curl/wget into workspace/ (default workspace/downloads/). ALWAYS requires approval.",
    "open_url": "open_url(url) — open an http(s) link in the system browser. ALWAYS requires approval.",
    "remember": "remember(content, kind=\"longterm\") — store a long-term memory/fact about the user or project.",
    "history_search": "history_search(query) — search past conversations across ALL chat sessions to recall what the user said before (read-only).",
    "web_search": "web_search(query, limit=5) — live internet search (DuckDuckGo HTML, Wikipedia fallback) for current facts/news/weather/prices; returns titles, URLs and snippets.",
    "web_fetch": "web_fetch(url) — fetch a public http(s) page and return its readable text (scripts/styles stripped, output capped).",
    "bot_list": "bot_list(type=\"\") — list reusable bots in bots/classic/ and bots/automation/ (type optional).",
    "bot_read": "bot_read(name) — show one bot definition (type, instructions, schedule, last/next run).",
    "bot_create": "bot_create(type, name, instructions, task=\"\", schedule_minutes=60) — create a classic or automation bot in bots/<type>/<slug>.json.",
    "bot_delete": "bot_delete(name) — delete a saved bot definition.",
    "bot_schedule": "bot_schedule(name, minutes) — set an automation bot's interval in minutes (0 = manual).",
}

HIGH_RISK_PATTERNS = [
    r"rm\s+-[a-z]*r[a-z]*f", r"rm\s+-[a-z]*f[a-z]*r", r"\bsudo\b", r"\bmkfs", r"\bdd\s+if=",
    r":\(\)\s*\{", r"\bcurl\b[^|;&]*\|\s*(?:ba)?sh", r"\bwget\b[^|;&]*\|\s*(?:ba)?sh",
    r">\s*/dev/(?:sd|nvme|mmcblk)", r"chmod\s+-R\s+777", r"\bshutdown\b", r"\breboot\b",
    r"\bpoweroff\b", r"\buserdel\b", r"\bformat\b", r">\s*/etc/",
]
MEDIUM_RISK_PATTERNS = [
    r"\brm\b", r"\bmv\b", r"\bcp\b", r"\bcurl\b", r"\bwget\b", r"\bgit\s+push", r"\bpip3?\s+install",
    r"\bapt(?:-get)?\s+(?:install|remove|purge)", r"\bpkg\s+(?:install|uninstall)", r"\bchmod\b",
    r"\bchown\b", r"\bkill\b", r"\bpkill\b", r"\btee\b", r">", r"\btruncate\b", r"\bln\b",
]


def shell_risk(command: str) -> str:
    for pat in HIGH_RISK_PATTERNS:
        if re.search(pat, command, re.IGNORECASE):
            return "High"
    for pat in MEDIUM_RISK_PATTERNS:
        if re.search(pat, command, re.IGNORECASE):
            return "Medium"
    return "Low"


def human_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    if n < 1024 ** 3:
        return f"{n / (1024 * 1024):.1f} MB"
    return f"{n / (1024 ** 3):.2f} GB"


def truncate_output(text: str, max_chars: int) -> str:
    """Trim long tool/file/shell output before it reaches the model or UI."""
    text = text or ""
    max_chars = max(64, int(max_chars))
    if len(text) <= max_chars:
        return text
    suffix = f"\n… [truncated: {len(text)} chars total]"
    keep = max(0, max_chars - len(suffix))
    return text[:keep] + suffix


@dataclass
class ToolResult:
    ok: bool
    text: str
    sources: list[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.text)


def _s(value, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value
    return str(value)


class ToolBox:
    def __init__(
        self,
        paths: Paths,
        db,
        cfg: dict,
        queue: PermissionQueue,
        kb: KnowledgeBase,
        session_id: str | None = None,
        web: WebClient | None = None,
        bots: BotManager | None = None,
    ):
        self.paths = paths
        self.db = db
        self.cfg = cfg
        self.queue = queue
        self.kb = kb
        self.session_id = session_id
        self.web = web or WebClient(cfg)
        self.bots = bots or BotManager(paths, cfg)

    # ------------------------------------------------------------------ helpers
    def names(self) -> list[str]:
        return list(TOOL_SPECS)

    def help_text(self) -> str:
        return "\n".join(f"- {line}" for line in TOOL_SPECS.values())

    @property
    def cap(self) -> int:
        return int(self.cfg["caps"]["max_output_chars"])

    def _within(self, path: Path, root: Path) -> bool:
        try:
            p = path.resolve()
            r = root.resolve()
        except OSError:
            return False
        return p == r or r in p.parents

    def _ws_path(self, rel: str) -> tuple[Path | None, str, str]:
        """Resolve a workspace-relative path. Returns (full, rel, error)."""
        raw = _s(rel).strip().replace("\\", "/")
        ws = self.paths.workspace.resolve()
        if not raw or raw == ".":
            return ws, "", ""
        candidate = Path(raw).expanduser()
        full = candidate.resolve() if candidate.is_absolute() else (ws / candidate).resolve()
        if full != ws and ws not in full.parents:
            return None, "", f"path is outside workspace/: {raw}"
        return full, ("" if full == ws else full.relative_to(ws).as_posix()), ""

    def _any_path(self, raw: str) -> Path:
        value = _s(raw).strip()
        if not value:
            raise ValueError("path is empty")
        p = Path(value).expanduser()
        return p.resolve() if p.is_absolute() else (self.paths.root / p).resolve()

    def _protected_write(self, full: Path) -> bool:
        data_dir = self.paths.data_dir.resolve()
        return full == data_dir or data_dir in full.parents

    def _protected_delete(self, full: Path) -> bool:
        root = self.paths.root.resolve()
        protected = {
            root,
            self.paths.data_dir.resolve(),
            self.paths.db_path.resolve(),
            self.paths.llm_local.resolve(),
            self.paths.data_for_llm.resolve(),
            self.paths.workspace.resolve(),
            Path(__file__).resolve().parent,
        }
        if full in protected:
            return True
        data_dir = self.paths.data_dir.resolve()
        if full == data_dir or data_dir in full.parents:
            return True
        try:
            if full in root.parents:
                return True
        except OSError:
            pass
        return False

    # ----------------------------------------------------------------- dispatch
    async def execute(self, name: str, args: dict | None = None) -> ToolResult:
        args = args if isinstance(args, dict) else {}
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            return ToolResult(False, f"Unknown tool '{name}'. Available: {', '.join(self.names())}")
        try:
            result = await handler(args)
        except (KnowledgeError, ValueError) as exc:
            result = ToolResult(False, f"{name} failed: {exc}")
        except Exception as exc:  # keep the agent loop alive on unexpected tool errors
            result = ToolResult(False, f"{name} failed: {type(exc).__name__}: {exc}")
        if not isinstance(result, ToolResult):
            result = ToolResult(True, _s(result))
        if result.ok:
            result.text = truncate_output(result.text, self.cap)
        return result

    # ---------------------------------------------------------------- workspace
    async def _tool_workspace_list(self, args: dict) -> ToolResult:
        full, rel, err = self._ws_path(_s(args.get("path")))
        if err:
            return ToolResult(False, err)
        if not full.exists():
            return ToolResult(False, f"workspace/{rel} does not exist")
        if full.is_file():
            return ToolResult(True, f"f workspace/{rel} ({human_size(full.stat().st_size)})")
        entries = sorted(full.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        if not entries:
            return ToolResult(True, f"workspace/{rel or ''} is empty".replace(" /", "/"))
        lines: list[str] = []
        for entry in entries[:200]:
            sub = entry.relative_to(self.paths.workspace.resolve()).as_posix()
            if entry.is_dir():
                lines.append(f"d {sub}/")
            else:
                try:
                    lines.append(f"f {sub} ({human_size(entry.stat().st_size)})")
                except OSError:
                    lines.append(f"f {sub}")
        if len(entries) > 200:
            lines.append(f"… and {len(entries) - 200} more entries")
        return ToolResult(True, "\n".join(lines))

    async def _tool_workspace_read(self, args: dict) -> ToolResult:
        full, rel, err = self._ws_path(_s(args.get("path")))
        if err:
            return ToolResult(False, err)
        if not rel:
            return ToolResult(False, "path is required")
        if not full.exists():
            return ToolResult(False, f"workspace/{rel} does not exist")
        if full.is_dir():
            return ToolResult(False, f"workspace/{rel} is a directory; use workspace_list")
        data = full.read_bytes()[:200_000]
        if b"\x00" in data[:4096]:
            return ToolResult(False, f"workspace/{rel} looks binary ({len(data)} bytes)")
        return ToolResult(True, data.decode("utf-8", errors="replace"))

    async def _tool_workspace_write(self, args: dict) -> ToolResult:
        full, rel, err = self._ws_path(_s(args.get("path")))
        if err:
            return ToolResult(False, err)
        if not rel:
            return ToolResult(False, "path is required (must name a file inside workspace/)")
        if full.is_dir():
            return ToolResult(False, f"workspace/{rel} is a directory")
        content = _s(args.get("content"))
        existed = full.exists()
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
        verb = "Updated" if existed else "Wrote"
        return ToolResult(True, f"{verb} workspace/{rel} ({len(content)} chars)")

    async def _tool_workspace_delete(self, args: dict) -> ToolResult:
        full, rel, err = self._ws_path(_s(args.get("path")))
        if err:
            return ToolResult(False, err)
        if not rel:
            return ToolResult(False, "refusing to delete workspace/ itself")
        if not full.exists():
            return ToolResult(False, f"workspace/{rel} does not exist")
        if full.is_dir():
            shutil.rmtree(full)
            return ToolResult(True, f"Deleted workspace/{rel}/ (folder)")
        full.unlink()
        return ToolResult(True, f"Deleted workspace/{rel}")

    # ---------------------------------------------------------------- knowledge
    async def _tool_knowledge_search(self, args: dict) -> ToolResult:
        query = _s(args.get("query")).strip()
        if not query:
            return ToolResult(False, "query is required")
        try:
            limit = max(1, min(10, int(args.get("limit", 5))))
        except (TypeError, ValueError):
            limit = 5
        results = self.kb.search(query, limit=limit)
        text = self.kb.format_results(results)
        sources = list(dict.fromkeys(r["path"] for r in results))
        return ToolResult(True, text, sources)

    async def _overwrite_knowledge(self, rel: str, size: int) -> bool:
        detail = f"Existing file data.for.llm/{rel} will be replaced ({size} chars)."
        preview = format_preview("OVERWRITE_KNOWLEDGE", f"data.for.llm/{rel}", "Medium", detail)
        return await self.queue.request("OVERWRITE_KNOWLEDGE", f"data.for.llm/{rel}", preview, "Medium", detail)

    async def _tool_knowledge_save(self, args: dict) -> ToolResult:
        title = _s(args.get("title")).strip() or "note"
        content = _s(args.get("content"))
        if not content.strip():
            return ToolResult(False, "content is required")
        rel = f"generated/{slugify(title)}.md"
        full = self.kb.resolve_rel(rel)
        existed = full.exists()
        if existed and not await self._overwrite_knowledge(rel, len(content)):
            return ToolResult(False, f"Denied by user: data.for.llm/{rel} was not overwritten.")
        self.kb.save(rel, content, overwrite=existed)
        row = self.db.get_knowledge_file(rel)
        n_chunks = int(row["chunks"]) if row else 0
        verb = "Overwrote and indexed" if existed else "Saved and indexed"
        return ToolResult(True, f"{verb} data.for.llm/{rel} ({n_chunks} chunks)", [rel])

    # ------------------------------------------------------------ generic files
    async def _tool_file_write(self, args: dict) -> ToolResult:
        raw = _s(args.get("path")).strip()
        if not raw:
            return ToolResult(False, "path is required")
        content = _s(args.get("content"))
        full = self._any_path(raw)
        if self._protected_write(full):
            return ToolResult(False, f"Refused: {self.paths.rel(full)} is inside data/ (managed by FRIDAY).")
        if full.is_dir():
            return ToolResult(False, f"{full} is a directory")
        if self._within(full, self.paths.workspace):
            rel = full.relative_to(self.paths.workspace.resolve()).as_posix()
            return await self._tool_workspace_write({"path": rel, "content": content})
        if self._within(full, self.paths.data_for_llm):
            rel = self.kb.rel_of(full)
            existed = full.exists()
            if existed and not await self._overwrite_knowledge(rel, len(content)):
                return ToolResult(False, f"Denied by user: data.for.llm/{rel} was not overwritten.")
            self.kb.save(rel, content, overwrite=existed)
            row = self.db.get_knowledge_file(rel)
            n_chunks = int(row["chunks"]) if row else 0
            verb = "Overwrote and indexed" if existed else "Created and indexed"
            return ToolResult(True, f"{verb} data.for.llm/{rel} ({n_chunks} chunks)", [rel])
        detail = (
            f"Create/overwrite file outside workspace/ ({len(content)} chars"
            f"{', overwriting existing file' if full.exists() else ', new file'})."
        )
        preview = format_preview("WRITE_OUTSIDE_WORKSPACE", str(full), "Medium", detail)
        if not await self.queue.request("WRITE_OUTSIDE_WORKSPACE", str(full), preview, "Medium", detail):
            return ToolResult(False, f"Denied by user: not writing {full}")
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
        return ToolResult(True, f"Wrote {len(content)} chars to {full} (outside workspace/).")

    async def _tool_file_delete(self, args: dict) -> ToolResult:
        raw = _s(args.get("path")).strip()
        if not raw:
            return ToolResult(False, "path is required")
        full = self._any_path(raw)
        if self._protected_delete(full):
            return ToolResult(False, f"Refused: {full} is a protected path and cannot be deleted.")
        if not full.exists():
            return ToolResult(False, f"{full} does not exist")
        if self._within(full, self.paths.workspace) and full != self.paths.workspace.resolve():
            rel = full.relative_to(self.paths.workspace.resolve()).as_posix()
            return await self._tool_workspace_delete({"path": rel})
        if self._within(full, self.paths.data_for_llm) and full != self.paths.data_for_llm.resolve():
            rel = self.kb.rel_of(full)
            if full.is_dir():
                return ToolResult(False, "only individual files can be deleted from data.for.llm/")
            detail = f"Delete existing knowledge file data.for.llm/{rel} and remove it from the index."
            preview = format_preview("DELETE_KNOWLEDGE", f"data.for.llm/{rel}", "Medium", detail)
            if not await self.queue.request("DELETE_KNOWLEDGE", f"data.for.llm/{rel}", preview, "Medium", detail):
                return ToolResult(False, f"Denied by user: data.for.llm/{rel} was not deleted.")
            self.kb.delete(rel)
            return ToolResult(True, f"Deleted data.for.llm/{rel} and removed it from the index.")
        risk = "High" if full.is_dir() else "Medium"
        detail = (
            "Permanently delete this directory and everything inside it (outside workspace/)."
            if full.is_dir()
            else "Permanently delete this file (outside workspace/)."
        )
        preview = format_preview("DELETE_OUTSIDE_WORKSPACE", str(full), risk, detail)
        if not await self.queue.request("DELETE_OUTSIDE_WORKSPACE", str(full), preview, risk, detail):
            return ToolResult(False, f"Denied by user: {full} was not deleted.")
        if full.is_dir():
            shutil.rmtree(full)
        else:
            full.unlink()
        return ToolResult(True, f"Deleted {full} (outside workspace/).")

    # -------------------------------------------------------------------- shell
    async def _tool_run_shell(self, args: dict) -> ToolResult:
        command = _s(args.get("command")).strip()
        if not command:
            return ToolResult(False, "command is required")
        risk = shell_risk(command)
        timeout = int(self.cfg["shell"]["timeout"])
        detail = f"cwd: workspace/ · timeout: {timeout}s · output capped at {self.cap} chars"
        preview = format_preview("RUN_SHELL", command, risk, detail)
        allowed = await self.queue.request("RUN_SHELL", command, preview, risk, detail)
        if not allowed:
            return ToolResult(False, f"Denied by user: shell command was not run: {command}")
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=str(self.paths.workspace),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            return ToolResult(False, f"Could not start shell: {exc}")
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            await proc.wait()
            return ToolResult(False, f"Command timed out after {timeout}s and was killed: {command}")
        stdout = out.decode("utf-8", errors="replace").rstrip()
        stderr = err.decode("utf-8", errors="replace").rstrip()
        text = f"exit code: {proc.returncode}"
        if stdout:
            text += f"\n{stdout}"
        if stderr:
            text += f"\n[stderr]\n{stderr}"
        return ToolResult(proc.returncode == 0, text)

    async def _tool_python(self, args: dict) -> ToolResult:
        code = _s(args.get("code"))
        result = await run_restricted_python(code, self.paths, self.cfg)
        return ToolResult(result.ok, result.as_text())

    # ------------------------------------------------------------ net + browser
    async def _tool_download(self, args: dict) -> ToolResult:
        url = _s(args.get("url")).strip()
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            return ToolResult(False, "only http(s) URLs can be downloaded")
        tool_path = shutil.which("curl") or shutil.which("wget")
        if not tool_path:
            return ToolResult(False, "neither curl nor wget is installed")
        tool = Path(tool_path).name
        dest_raw = _s(args.get("dest")).strip()
        default_name = unquote(Path(parts.path).name) or "download.bin"
        default_name = re.sub(r"[^A-Za-z0-9._-]+", "_", default_name)[:80] or "download.bin"
        if dest_raw:
            full, rel, err = self._ws_path(dest_raw)
            if err:
                return ToolResult(False, f"download destination must stay inside workspace/: {err}")
            if full is None or not rel:
                return ToolResult(False, "download destination must be a file path inside workspace/")
            if full.is_dir():
                full = full / default_name
                rel = full.relative_to(self.paths.workspace.resolve()).as_posix()
        else:
            full = (self.paths.workspace / "downloads" / default_name).resolve()
            rel = full.relative_to(self.paths.workspace.resolve()).as_posix()
        timeout = int(self.cfg["shell"]["download_timeout"])
        detail = f"Tool: {tool} · save to workspace/{rel} · timeout: {timeout}s"
        if full.exists():
            detail += " · overwrites existing file in workspace/"
        preview = format_preview("DOWNLOAD", url, "Medium", detail)
        if not await self.queue.request("DOWNLOAD", url, preview, "Medium", detail):
            return ToolResult(False, f"Denied by user: download was not started: {url}")
        full.parent.mkdir(parents=True, exist_ok=True)
        if tool == "curl":
            cmd = [tool_path, "-L", "--fail", "--silent", "--show-error", "--max-time", str(timeout), "-o", str(full), url]
        else:
            cmd = [tool_path, "-q", "-T", str(timeout), "-O", str(full), url]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(self.paths.workspace),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            return ToolResult(False, f"Could not start {tool}: {exc}")
        try:
            _out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout + 5)
        except asyncio.TimeoutError:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                proc.kill()
            await proc.wait()
            return ToolResult(False, f"Download timed out after {timeout}s.")
        if proc.returncode != 0 or not full.exists():
            reason = err.decode("utf-8", errors="replace").strip() or f"{tool} exit code {proc.returncode}"
            return ToolResult(False, f"Download failed: {reason}")
        return ToolResult(True, f"Downloaded {url} -> workspace/{rel} ({human_size(full.stat().st_size)})")

    async def _tool_open_url(self, args: dict) -> ToolResult:
        url = _s(args.get("url")).strip()
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            return ToolResult(False, "only http(s) links can be opened")
        detail = "Open this link in the system browser (termux-open-url / xdg-open)."
        preview = format_preview("OPEN_URL", url, "Low", detail)
        if not await self.queue.request("OPEN_URL", url, preview, "Low", detail):
            return ToolResult(False, f"Denied by user: link was not opened: {url}")
        opener = shutil.which("termux-open-url") or shutil.which("xdg-open")
        if not opener:
            return ToolResult(True, f"Approved, but no browser opener (termux-open-url/xdg-open) is installed. URL: {url}")
        try:
            import subprocess

            subprocess.Popen(
                [opener, url],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            return ToolResult(False, f"Could not launch browser opener: {exc}")
        return ToolResult(True, f"Opened in browser: {url}")

    # ------------------------------------------------------------------ memory
    async def _tool_remember(self, args: dict) -> ToolResult:
        content = _s(args.get("content")).strip()
        if not content:
            return ToolResult(False, "content is required")
        kind = _s(args.get("kind"), "longterm").strip().lower()
        if kind not in ("longterm", "fact"):
            kind = "longterm"
        self.db.add_memory(content, kind=kind, session_id=self.session_id)
        return ToolResult(True, f"Remembered ({kind}): {content[:200]}")

    async def _tool_history_search(self, args: dict) -> ToolResult:
        query = _s(args.get("query")).strip()
        if not query:
            return ToolResult(False, "query is required")
        limit = max(1, min(20, int(args.get("limit", 8) or 8)))
        rows = self.db.search_messages(query, limit=limit)
        if not rows:
            return ToolResult(True, f"No past conversation messages matched '{query}'.")
        lines = []
        for row in reversed(rows):
            when = str(row["created_at"])[:16].replace("T", " ")
            who = "User" if row["role"] == "user" else "FRIDAY"
            text = re.sub(r"\s+", " ", row["content"]).strip()[:260]
            lines.append(f"[{when} · {row['session_id']}] {who}: {text}")
        return ToolResult(True, f"History matches for '{query}':\n" + "\n".join(lines))

    # -------------------------------------------------------------- live web
    async def _tool_web_search(self, args: dict) -> ToolResult:
        query = _s(args.get("query")).strip()
        if not query:
            return ToolResult(False, "query is required")
        raw_limit = args.get("limit", self.cfg.get("web", {}).get("max_results", 5))
        try:
            limit = max(1, min(10, int(raw_limit or 5)))
        except (TypeError, ValueError):
            limit = 5
        try:
            results = await self.web.search(query, limit=limit)
        except WebError as exc:
            return ToolResult(False, f"Live web search: {exc}")
        text = self.web.format_results(query, results)
        return ToolResult(True, text, [r.url for r in results])

    async def _tool_web_fetch(self, args: dict) -> ToolResult:
        url = _s(args.get("url")).strip()
        if not url:
            return ToolResult(False, "url is required")
        try:
            page = await self.web.fetch(url)
        except WebError as exc:
            return ToolResult(False, f"Web fetch: {exc}")
        header = f"{page.title}\n{page.url}" if page.title else page.url
        return ToolResult(True, f"{header}\n\n{page.text}", [page.url])

    # ------------------------------------------------------------------- bots
    @staticmethod
    def _bot_type(raw) -> str:
        value = _s(raw).strip().lower()
        if value and value not in BOT_TYPES:
            raise ValueError(f"bot type must be one of: {', '.join(BOT_TYPES)}")
        return value

    async def _tool_bot_list(self, args: dict) -> ToolResult:
        bot_type = self._bot_type(args.get("type", "")) or None
        bots = self.bots.list(bot_type)
        return ToolResult(True, self.bots.format_list(bots, bot_type))

    async def _tool_bot_read(self, args: dict) -> ToolResult:
        name = _s(args.get("name")).strip()
        if not name:
            return ToolResult(False, "name is required")
        bot = self.bots.get(name)
        if bot is None:
            return ToolResult(False, f"Bot '{name}' was not found in bots/.")
        return ToolResult(True, self.bots.format_bot(bot))

    async def _tool_bot_create(self, args: dict) -> ToolResult:
        bot_type = self._bot_type(args.get("type", "")) or "classic"
        name = _s(args.get("name")).strip()
        instructions = _s(args.get("instructions")).strip()
        if not name or not instructions:
            return ToolResult(False, "name and instructions are required")
        raw_schedule = args.get("schedule_minutes")
        minutes: int | None
        if raw_schedule in (None, ""):
            minutes = None
        else:
            try:
                minutes = int(raw_schedule)
            except (TypeError, ValueError):
                return ToolResult(False, "schedule_minutes must be a whole number of minutes")
        bot = self.bots.create(
            bot_type,
            name,
            instructions,
            task=_s(args.get("task")),
            schedule_minutes=minutes,
        )
        return ToolResult(True, f"Created {bot.type} bot '{bot.name}' at bots/{bot.type}/{bot.name}.json.\n" + self.bots.format_bot(bot))

    async def _tool_bot_delete(self, args: dict) -> ToolResult:
        name = _s(args.get("name")).strip()
        if not name:
            return ToolResult(False, "name is required")
        bot_type = self._bot_type(args.get("type", "")) or None
        ok, message = self.bots.delete(name, bot_type)
        return ToolResult(ok, message)

    async def _tool_bot_schedule(self, args: dict) -> ToolResult:
        name = _s(args.get("name")).strip()
        if not name:
            return ToolResult(False, "name is required")
        try:
            minutes = int(args.get("minutes"))
        except (TypeError, ValueError):
            return ToolResult(False, "minutes must be a whole number (0 = manual)")
        bot = self.bots.schedule(name, minutes)
        state = f"every {bot.schedule_minutes} min (next {bot.next_run_at})" if bot.schedule_minutes else "manual (not scheduled)"
        return ToolResult(True, f"Automation bot '{bot.name}' schedule: {state}.")
