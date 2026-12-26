"""Knowledge base: hash, chunk and FTS-index files under data.for.llm/."""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .db import Database
from .paths import Paths

TEXT_EXTENSIONS = {
    ".md", ".markdown", ".txt", ".rst", ".json", ".jsonl", ".csv", ".tsv", ".toml",
    ".yaml", ".yml", ".ini", ".cfg", ".py", ".sh", ".html", ".htm", ".xml", ".log", ".org",
}
MAX_FILE_BYTES = 1_000_000
CHUNK_TARGET = 800
CHUNK_OVERLAP = 100
CHUNK_MAX = 1400
UNCHANGED_MTIME_TOLERANCE = 1e-6


class KnowledgeError(Exception):
    """Invalid knowledge path or operation."""


class KnowledgeExistsError(KnowledgeError):
    def __init__(self, rel_path: str):
        super().__init__(f"data.for.llm/{rel_path} already exists")
        self.rel_path = rel_path


@dataclass
class ScanResult:
    new: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    chunks: int = 0
    skipped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def indexed(self) -> list[str]:
        return self.new + self.modified

    def summary(self) -> str:
        parts = [
            f"{len(self.new)} new",
            f"{len(self.modified)} modified",
            f"{len(self.removed)} removed",
            f"{self.unchanged} unchanged",
        ]
        text = "Knowledge scan: " + ", ".join(parts) + f" ({self.chunks} chunks indexed)"
        if self.new:
            text += "\nNew: " + ", ".join(self.new[:8]) + (" …" if len(self.new) > 8 else "")
        if self.modified:
            text += "\nModified: " + ", ".join(self.modified[:8]) + (" …" if len(self.modified) > 8 else "")
        if self.removed:
            text += "\nRemoved: " + ", ".join(self.removed[:8]) + (" …" if len(self.removed) > 8 else "")
        if self.errors:
            text += "\nErrors: " + "; ".join(self.errors[:4])
        return text


def slugify(title: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:max_len].strip("-") or "note"


def _split_long(block: str, target: int = CHUNK_TARGET, overlap: int = CHUNK_OVERLAP, max_chars: int = CHUNK_MAX) -> list[str]:
    pieces: list[str] = []
    n = len(block)
    start = 0
    while start < n:
        end = min(n, start + target)
        if end < n:
            window = block[start:end]
            floor = target // 2
            candidates = [window.rfind("\n"), window.rfind(". "), window.rfind("! "), window.rfind("? ")]
            cut = max(candidates)
            if cut > floor:
                end = start + cut + 1
        piece = block[start:end].strip()
        if piece:
            pieces.append(piece[:max_chars])
        if end >= n:
            break
        start = max(start + 1, end - overlap)
    return pieces


def chunk_text(
    text: str,
    target: int = CHUNK_TARGET,
    overlap: int = CHUNK_OVERLAP,
    max_chars: int = CHUNK_MAX,
) -> list[str]:
    """Split markdown/plain text into overlapping, heading-aware chunks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    chunks: list[str] = []
    cur = ""
    heading = ""

    def flush() -> None:
        nonlocal cur
        if cur.strip():
            chunks.append(cur.strip()[:max_chars])
        cur = ""

    heading_re = re.compile(r"^#{1,6}\s+\S")
    for block in blocks:
        if heading_re.match(block) and "\n" not in block:
            if cur:
                flush()
            heading = block.strip()[:120]
            cur = heading
            continue
        pieces = _split_long(block, target, overlap, max_chars) if len(block) > max_chars else [block]
        for piece in pieces:
            if cur and len(cur) + 2 + len(piece) > target:
                flush()
            prefix = f"{heading}\n" if (heading and not cur) else ""
            if len(prefix) + len(piece) > max_chars and prefix:
                prefix = ""
            cur = f"{cur}\n\n{prefix}{piece}" if cur else f"{prefix}{piece}"
    flush()
    # Drop chunks that ended up with only a markdown heading.
    return [c for c in chunks if not heading_re.fullmatch(c.strip())]


def _local_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class KnowledgeBase:
    def __init__(self, paths: Paths, db: Database):
        self.paths = paths
        self.db = db
        self.root = paths.data_for_llm

    # --------------------------------------------------------------- scanning
    def iter_files(self) -> list[Path]:
        root = self.root
        if not root.is_dir():
            return []
        found: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "__pycache__")
            for name in sorted(filenames):
                if name.startswith("."):
                    continue
                path = Path(dirpath) / name
                if path.suffix.lower() not in TEXT_EXTENSIONS:
                    continue
                found.append(path)
        return found

    def _read_text(self, path: Path) -> str | None:
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                return None
            data = path.read_bytes()
        except OSError:
            return None
        if b"\x00" in data[:4096]:
            return None
        try:
            return data.decode("utf-8-sig")
        except UnicodeDecodeError:
            return data.decode("utf-8", errors="replace")

    def _index_file(self, path: Path, existing_row) -> tuple[str, int, bool] | None:
        """Return (rel, chunk_count, changed) or None when the file should be skipped."""
        rel = path.relative_to(self.root).as_posix()
        try:
            data = path.read_bytes()
            stat = path.stat()
        except OSError as exc:
            raise KnowledgeError(f"{rel}: {exc}") from exc
        if len(data) > MAX_FILE_BYTES or b"\x00" in data[:4096]:
            self.db.remove_knowledge(rel)
            return None
        sha = hashlib.sha256(data).hexdigest()
        if existing_row is not None and existing_row["sha256"] == sha:
            return rel, 0, False
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("utf-8", errors="replace")
        chunks = chunk_text(text)
        self.db.replace_knowledge(rel, sha, len(data), stat.st_mtime, chunks, is_new=True)
        return rel, len(chunks), True

    def rescan(self) -> ScanResult:
        """Hash every knowledge file and index new/modified ones; drop deleted ones."""
        self.root.mkdir(parents=True, exist_ok=True)
        result = ScanResult()
        previous = {row["path"]: row for row in self.db.list_knowledge_files()}
        seen: set[str] = set()
        for path in self.iter_files():
            rel = path.relative_to(self.root).as_posix()
            seen.add(rel)
            existing = previous.get(rel)
            try:
                indexed = self._index_file(path, existing)
            except KnowledgeError as exc:
                result.errors.append(str(exc))
                continue
            if indexed is None:
                result.skipped.append(rel)
                if existing is not None:
                    result.removed.append(rel)
                continue
            rel, n_chunks, changed = indexed
            if not changed:
                result.unchanged += 1
            elif existing is None:
                result.new.append(rel)
                result.chunks += n_chunks
            else:
                result.modified.append(rel)
                result.chunks += n_chunks
        for rel in previous:
            if rel not in seen:
                self.db.remove_knowledge(rel)
                result.removed.append(rel)
        return result

    # ---------------------------------------------------------------- writing
    def resolve_rel(self, rel_path: str) -> Path:
        rel = (rel_path or "").strip().replace("\\", "/")
        if not rel:
            raise KnowledgeError("knowledge path is empty")
        p = Path(rel)
        if p.is_absolute():
            raise KnowledgeError("knowledge paths must be relative to data.for.llm/")
        full = (self.root / p).resolve()
        root = self.root.resolve()
        if full == root or root not in full.parents:
            raise KnowledgeError(f"path escapes data.for.llm/: {rel}")
        return full

    def rel_of(self, path: Path) -> str:
        return path.resolve().relative_to(self.root.resolve()).as_posix()

    def save(self, rel_path: str, content: str, overwrite: bool = False) -> ScanResult:
        """Create (or overwrite when allowed) a knowledge text file and index it."""
        full = self.resolve_rel(rel_path)
        rel = self.rel_of(full)
        if full.exists() and not overwrite:
            raise KnowledgeExistsError(rel)
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
        result = self.rescan()
        # Make sure the new/modified list contains this file even if rescan had nothing else.
        if rel not in result.new and rel not in result.modified:
            result.modified.append(rel)
        return result

    def delete(self, rel_path: str) -> ScanResult:
        full = self.resolve_rel(rel_path)
        if not full.exists():
            raise KnowledgeError(f"data.for.llm/{rel_path} does not exist")
        if full.is_dir():
            raise KnowledgeError("refusing to delete a directory from the knowledge base")
        full.unlink()
        rel = self.rel_of(full)
        self.db.remove_knowledge(rel)
        return ScanResult(removed=[rel])

    # --------------------------------------------------------------- retrieval
    def search(self, query: str, limit: int = 5) -> list[dict]:
        return self.db.search_knowledge(query, limit=limit)

    def format_results(self, results: list[dict]) -> str:
        if not results:
            return "No matching chunks in data.for.llm/."
        lines = []
        for r in results:
            lines.append(f"[data.for.llm/{r['path']} #{r['chunk_index']}]\n{r['snippet']}")
        return "\n\n".join(lines)

    def retrieve_for_prompt(self, query: str, max_chars: int = 2200, limit: int = 4) -> tuple[str, list[str]]:
        results = self.search(query, limit=limit) if query.strip() else []
        if not results:
            return "", []
        blocks: list[str] = []
        sources: list[str] = []
        used = 0
        for r in results:
            body = r["content"].strip()
            header = f"[Source: data.for.llm/{r['path']} · chunk {r['chunk_index']}]\n"
            block = header + body
            remaining = max_chars - used
            if remaining < 160:
                break
            if len(block) > remaining:
                block = block[: max(0, remaining - 2)].rstrip() + " …"
            blocks.append(block)
            used += len(block) + 2
            if r["path"] not in sources:
                sources.append(r["path"])
            if used >= max_chars:
                break
        return "\n\n".join(blocks), sources
