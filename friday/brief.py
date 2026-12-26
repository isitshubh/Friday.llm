"""Daily Brief / session recall generated at startup (and on demand)."""
from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path

from .db import Database, utc_now
from .paths import Paths

PENDING_RE = re.compile(r"\b(?:TODO|FIXME|PENDING)\b|\[\s\]", re.IGNORECASE)
INLINE_CODE_RE = re.compile(r"`[^`]*`")
WORKSPACE_TEXT_EXTENSIONS = {
    ".md", ".markdown", ".txt", ".rst", ".org", ".py", ".json", ".yaml", ".yml", ".toml",
    ".cfg", ".ini", ".sh", ".log", ".csv", ".tsv",
}


def _one_line(text: str, limit: int) -> str:
    flat = re.sub(r"\s+", " ", text or "").strip()
    return flat[:limit] + ("…" if len(flat) > limit else "")


def scan_workspace_pending(paths: Paths, limit: int = 20) -> list[str]:
    """Find pending markers (checkboxes, TODO, FIXME, PENDING) in workspace text files."""
    ws = paths.workspace
    if not ws.is_dir():
        return []
    items: list[str] = []
    for dirpath, dirnames, filenames in os.walk(ws):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "__pycache__")
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            path = Path(dirpath) / name
            if path.suffix.lower() not in WORKSPACE_TEXT_EXTENSIONS:
                continue
            try:
                if path.stat().st_size > 200_000:
                    continue
                data = path.read_bytes()
            except OSError:
                continue
            if b"\x00" in data[:2048]:
                continue
            text = data.decode("utf-8", errors="replace")
            rel = path.relative_to(ws).as_posix()
            for lineno, line in enumerate(text.splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue  # markdown headings are labels, not actionable items
                if PENDING_RE.search(INLINE_CODE_RE.sub("", stripped)):
                    items.append(f"{rel}:{lineno}: {line.strip()[:120]}")
                    if len(items) >= limit:
                        return items
    return items


def count_workspace_files(paths: Paths) -> int:
    ws = paths.workspace
    if not ws.is_dir():
        return 0
    count = 0
    for dirpath, dirnames, filenames in os.walk(ws):
        dirnames[:] = [d for d in dirnames if d not in ("__pycache__",)]
        for name in filenames:
            if not name.startswith("."):
                count += 1
    return count


def count_knowledge_files(paths: Paths) -> int:
    root = paths.data_for_llm
    if not root.is_dir():
        return 0
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        count += sum(1 for name in filenames if not name.startswith("."))
    return count


def build_daily_brief(db: Database, paths: Paths, cfg: dict, mark_seen: bool = True) -> dict:
    bcfg = cfg.get("brief", {})
    hours = float(bcfg.get("memory_hours", 24))
    limit = int(bcfg.get("memory_limit", 5))
    memories = [dict(r) for r in db.recent_memories(hours=hours, limit=limit)]
    items = scan_workspace_pending(paths, limit=8)
    kstats = db.knowledge_stats()
    new_files = [r["path"] for r in db.new_knowledge_files()]
    workspace_files = count_workspace_files(paths)

    if new_files:
        shown = ", ".join(new_files[:3]) + ("…" if len(new_files) > 3 else "")
        new_part = f"{len(new_files)} new: {shown}"
    else:
        new_part = "0 new"
    summary = (
        f"{len(memories)} recent memories, {len(items)} active/pending items in workspace/, "
        f"{kstats['docs']} indexed files in data.for.llm/ ({new_part})."
    )

    details: list[str] = []
    if memories:
        details.append("Recent memories:")
        details.extend(f"  • [{m['kind']}] {_one_line(m['content'], 110)}" for m in memories)
    if items:
        details.append("Active/pending items in workspace/:")
        details.extend(f"  • {item}" for item in items)
    else:
        details.append("Active/pending items in workspace/: none found")
    if new_files:
        details.append("Newly indexed in data.for.llm/: " + ", ".join(new_files[:8]))
    details.append(
        f"Workspace files: {workspace_files} · knowledge chunks: {kstats['chunks']} · "
        f"checked {datetime.now().strftime('%H:%M')}"
    )

    if mark_seen:
        db.mark_knowledge_seen()
        db.meta_set("last_brief_at", utc_now())
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "summary": summary,
        "details": details,
        "memories": memories,
        "workspace_items": items,
        "new_files": new_files,
        "knowledge": kstats,
        "workspace_files": workspace_files,
    }


def format_brief_text(brief: dict) -> str:
    return "Daily Brief: " + brief["summary"] + "\n" + "\n".join(brief["details"])
