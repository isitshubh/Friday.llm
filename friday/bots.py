"""Reusable FRIDAY bots stored as JSON under bots/classic/ and bots/automation/.

- classic:    reusable prompt/behavior roles run on demand (/bot run <name> [task])
- automation: scheduled bots run periodically by the TUI (/bot schedule <name> <minutes>)

Only FRIDAY's own bot folder is touched; names are validated slugs and all reads
tolerate malformed files instead of aborting startup.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .paths import Paths

BOT_TYPES = ("classic", "automation")
MAX_SCHEDULE_MINUTES = 7 * 24 * 60  # one week
MAX_INSTRUCTIONS_CHARS = 4000
MAX_TASK_CHARS = 1000


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def slugify_bot_name(raw: str) -> str:
    text = unicodedata.normalize("NFKD", str(raw or "")).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:40].strip("-")


@dataclass
class Bot:
    name: str
    type: str = "classic"
    title: str = ""
    instructions: str = ""
    task: str = ""
    schedule_minutes: int = 0
    enabled: bool = True
    created_at: str = ""
    last_run_at: str = ""
    next_run_at: str = ""

    @property
    def display_name(self) -> str:
        return self.title or self.name

    @property
    def scheduled(self) -> bool:
        return self.type == "automation" and self.enabled and self.schedule_minutes > 0

    def due(self, now: datetime | None = None) -> bool:
        if not self.scheduled:
            return False
        now = now or _utc_now()
        if not self.next_run_at:
            return True
        try:
            when = datetime.fromisoformat(self.next_run_at)
        except ValueError:
            return True
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return when <= now

    def to_dict(self) -> dict:
        data = asdict(self)
        data["schema"] = 1
        return data

    @classmethod
    def from_dict(cls, data: dict, name: str, bot_type: str) -> "Bot | None":
        if not isinstance(data, dict):
            return None
        raw_type = str(data.get("type") or bot_type).strip().lower()
        if raw_type not in BOT_TYPES:
            return None
        instructions = str(data.get("instructions") or "").strip()
        if not instructions:
            return None
        try:
            minutes = int(data.get("schedule_minutes", 0) or 0)
        except (TypeError, ValueError):
            minutes = 0
        if raw_type != "automation":
            minutes = 0
        minutes = max(0, min(MAX_SCHEDULE_MINUTES, minutes))
        return cls(
            name=name,
            type=raw_type,
            title=str(data.get("title") or name).strip()[:80] or name,
            instructions=instructions[:MAX_INSTRUCTIONS_CHARS],
            task=str(data.get("task") or "").strip()[:MAX_TASK_CHARS],
            schedule_minutes=minutes,
            enabled=bool(data.get("enabled", True)),
            created_at=str(data.get("created_at") or ""),
            last_run_at=str(data.get("last_run_at") or ""),
            next_run_at=str(data.get("next_run_at") or "") if raw_type == "automation" else "",
        )


class BotManager:
    """File-backed bot registry rooted at paths.bots/."""

    def __init__(self, paths: Paths, cfg: dict | None = None):
        self.paths = paths
        self.cfg = cfg or {}

    # ---------------------------------------------------------------- dirs/paths
    def directory(self, bot_type: str) -> Path:
        t = str(bot_type or "").strip().lower()
        if t == "classic":
            return self.paths.bots_classic
        if t == "automation":
            return self.paths.bots_automation
        raise ValueError(f"Unknown bot type '{bot_type}'. Choose one of: {', '.join(BOT_TYPES)}")

    def _path_for(self, bot_type: str, name: str) -> Path:
        directory = self.directory(bot_type)
        slug = slugify_bot_name(name)
        if not slug:
            raise ValueError("Bot name needs at least one letter or digit.")
        return directory / f"{slug}.json"

    def _read_file(self, path: Path, bot_type: str) -> Bot | None:
        try:
            if path.stat().st_size > 128_000:
                return None
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return Bot.from_dict(data, path.stem, bot_type)

    # ------------------------------------------------------------------- queries
    def list(self, bot_type: str | None = None) -> list[Bot]:
        types = [str(bot_type).strip().lower()] if bot_type else list(BOT_TYPES)
        bots: list[Bot] = []
        for t in types:
            try:
                directory = self.directory(t)
            except ValueError:
                raise
            if not directory.is_dir():
                continue
            try:
                files = sorted(directory.glob("*.json"), key=lambda p: p.name.lower())
            except OSError:
                continue
            for path in files:
                bot = self._read_file(path, t)
                if bot is not None:
                    bots.append(bot)
        return bots

    def get(self, name: str, bot_type: str | None = None) -> Bot | None:
        slug = slugify_bot_name(name)
        if not slug:
            return None
        types = [str(bot_type).strip().lower()] if bot_type else list(BOT_TYPES)
        for t in types:
            try:
                path = self.directory(t) / f"{slug}.json"
            except ValueError:
                return None
            if path.is_file():
                return self._read_file(path, t)
        return None

    # ------------------------------------------------------------------ mutations
    def save(self, bot: Bot) -> Bot:
        if bot.type not in BOT_TYPES:
            raise ValueError(f"Unknown bot type '{bot.type}'. Choose one of: {', '.join(BOT_TYPES)}")
        slug = slugify_bot_name(bot.name)
        if not slug:
            raise ValueError("Bot name needs at least one letter or digit.")
        bot.name = slug
        bot.title = (bot.title or slug).strip()[:80] or slug
        bot.instructions = str(bot.instructions or "").strip()[:MAX_INSTRUCTIONS_CHARS]
        if not bot.instructions:
            raise ValueError("Bot instructions are required.")
        bot.task = str(bot.task or "").strip()[:MAX_TASK_CHARS]
        if bot.type == "automation":
            bot.schedule_minutes = max(0, min(MAX_SCHEDULE_MINUTES, int(bot.schedule_minutes or 0)))
            if not bot.created_at:
                bot.created_at = _iso(_utc_now())
            if bot.schedule_minutes and bot.enabled and not bot.next_run_at:
                bot.next_run_at = _iso(_utc_now() + timedelta(minutes=bot.schedule_minutes))
        else:
            bot.schedule_minutes = 0
            bot.next_run_at = ""
        directory = self.directory(bot.type)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{slug}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(bot.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return bot

    def create(
        self,
        bot_type: str,
        name: str,
        instructions: str,
        *,
        title: str = "",
        task: str = "",
        schedule_minutes: int | None = None,
        enabled: bool = True,
    ) -> Bot:
        t = str(bot_type or "").strip().lower()
        if t not in BOT_TYPES:
            raise ValueError(f"Unknown bot type '{bot_type}'. Choose one of: {', '.join(BOT_TYPES)}")
        slug = slugify_bot_name(name)
        if not slug:
            raise ValueError("Bot name needs at least one letter or digit.")
        existing = self.get(slug)
        if existing is not None:
            raise ValueError(f"A bot named '{slug}' already exists ({existing.type}). Delete it first or pick another name.")
        instructions = str(instructions or "").strip()[:MAX_INSTRUCTIONS_CHARS]
        if not instructions:
            raise ValueError("Bot instructions are required.")
        if t == "automation":
            minutes = 60 if schedule_minutes is None else int(schedule_minutes)
            minutes = max(0, min(MAX_SCHEDULE_MINUTES, minutes))
        else:
            minutes = 0
        now = _utc_now()
        bot = Bot(
            name=slug,
            type=t,
            title=(title or name or slug).strip()[:80] or slug,
            instructions=instructions,
            task=str(task or "").strip()[:MAX_TASK_CHARS],
            schedule_minutes=minutes,
            enabled=bool(enabled),
            created_at=_iso(now),
            next_run_at=_iso(now + timedelta(minutes=minutes)) if (t == "automation" and minutes > 0) else "",
        )
        return self.save(bot)

    def delete(self, name: str, bot_type: str | None = None) -> tuple[bool, str]:
        slug = slugify_bot_name(name)
        if not slug:
            return False, "Bot name is empty."
        bot = self.get(slug, bot_type)
        if bot is None:
            return False, f"Bot '{slug}' was not found in bots/."
        path = self.directory(bot.type) / f"{slug}.json"
        try:
            path.unlink()
        except OSError as exc:
            return False, f"Could not delete bot '{slug}': {exc}"
        return True, f"Deleted {bot.type} bot '{slug}' (bots/{bot.type}/{slug}.json)."

    def schedule(self, name: str, minutes: int) -> Bot:
        bot = self.get(name)
        if bot is None:
            raise ValueError(f"Bot '{name}' was not found.")
        if bot.type != "automation":
            raise ValueError(f"Bot '{bot.name}' is a classic bot; only automation bots can be scheduled.")
        try:
            value = int(minutes)
        except (TypeError, ValueError) as exc:
            raise ValueError("Schedule minutes must be a whole number (0 disables automatic runs).") from exc
        if value < 0 or value > MAX_SCHEDULE_MINUTES:
            raise ValueError(f"Schedule minutes must be between 0 and {MAX_SCHEDULE_MINUTES}.")
        bot.schedule_minutes = value
        bot.next_run_at = _iso(_utc_now() + timedelta(minutes=value)) if value > 0 else ""
        return self.save(bot)

    def mark_ran(self, bot: Bot) -> Bot:
        now = _utc_now()
        bot.last_run_at = _iso(now)
        if bot.type == "automation" and bot.schedule_minutes > 0:
            bot.next_run_at = _iso(now + timedelta(minutes=bot.schedule_minutes))
        else:
            bot.next_run_at = ""
        return self.save(bot)

    def due(self, now: datetime | None = None) -> list[Bot]:
        now = now or _utc_now()
        return [b for b in self.list("automation") if b.due(now)]

    # ------------------------------------------------------------------ rendering
    @staticmethod
    def format_bot(bot: Bot) -> str:
        lines = [
            f"{bot.type} bot: {bot.name} ({bot.display_name})",
            f"  instructions: {bot.instructions}",
        ]
        if bot.task:
            lines.append(f"  task: {bot.task}")
        if bot.type == "automation":
            lines.append(
                f"  schedule: every {bot.schedule_minutes} min"
                if bot.schedule_minutes
                else "  schedule: manual (not scheduled)"
            )
            lines.append(f"  enabled: {'yes' if bot.enabled else 'no'}")
            if bot.last_run_at:
                lines.append(f"  last run: {bot.last_run_at}")
            if bot.next_run_at:
                lines.append(f"  next run: {bot.next_run_at}")
        return "\n".join(lines)

    @classmethod
    def format_list(cls, bots: list[Bot], bot_type: str | None = None) -> str:
        if not bots:
            if bot_type:
                return (
                    f"No {bot_type} bots yet. Create one with:\n"
                    f"  /bot new {bot_type} <name> :: <instructions>"
                    + (" [every <minutes>]" if bot_type == "automation" else "")
                )
            return (
                "No bots yet. Create one with:\n"
                "  /bot new classic <name> :: <instructions>\n"
                "  /bot new automation <name> every 60 :: <instructions>"
            )
        lines = [f"Bots in bots/ ({len(bots)}):"]
        for bot in bots:
            extra = ""
            if bot.type == "automation":
                extra = (
                    f" · every {bot.schedule_minutes}m"
                    if bot.schedule_minutes
                    else " · manual"
                )
                if bot.next_run_at:
                    extra += f" · next {bot.next_run_at[:16].replace('T', ' ')}"
            prompt = bot.task or bot.instructions
            snippet = re.sub(r"\s+", " ", prompt).strip()[:90]
            lines.append(f"  [{bot.type}] {bot.name}{extra} — {snippet}")
        lines.append("Show: /bot show <name> · Run: /bot run <name> [task] · Delete: /bot delete <name>")
        return "\n".join(lines)
