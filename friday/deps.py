"""Startup dependency check: explicit Working / Not Working lists, never fatal for optionals."""
from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import httpx

from .config import mock_enabled
from .gguf import llama_server_hint, scan_gguf
from .paths import Paths
from .telemetry import is_local_storage
from .vision import detect_camera
from .voice import detect_voice


@dataclass
class DepItem:
    name: str
    ok: bool
    detail: str = ""
    required: bool = False
    hint: str = ""

    @property
    def status(self) -> str:
        if self.ok:
            return "OK"
        return "FAIL" if self.required else "NOT WORKING"

    @property
    def level(self) -> str:
        return "required" if self.required else "optional"

    def line(self) -> str:
        mark = "✓" if self.ok else "✗"
        text = f"{mark} {self.name} [{self.level}] — {self.detail}"
        if not self.ok and self.hint:
            text += f" — fix: {self.hint}"
        return text


@dataclass
class DepReport:
    items: list[DepItem] = field(default_factory=list)
    checked_at: str = ""

    @property
    def working(self) -> list[DepItem]:
        return [i for i in self.items if i.ok]

    @property
    def not_working(self) -> list[DepItem]:
        return [i for i in self.items if not i.ok]

    @property
    def required_failures(self) -> list[DepItem]:
        return [i for i in self.not_working if i.required]

    @property
    def optional_failures(self) -> list[DepItem]:
        return [i for i in self.not_working if not i.required]

    @property
    def ok(self) -> bool:
        """True when every required dependency is working (optional gaps don't block startup)."""
        return not self.required_failures

    @property
    def all_ok(self) -> bool:
        return not self.not_working

    def chip(self) -> str:
        if self.required_failures:
            return f"FAIL({len(self.required_failures)})"
        if self.optional_failures:
            return f"WARN({len(self.optional_failures)})"
        return "OK"

    def find(self, name: str) -> DepItem | None:
        return next((i for i in self.items if i.name == name), None)


def _version(dist: str) -> str:
    try:
        return importlib.metadata.version(dist)
    except Exception:
        return "unknown"


async def check_dependencies(paths: Paths, cfg: dict, router=None) -> DepReport:
    """Check core, capability and provider dependencies without aborting on optional gaps."""
    items: list[DepItem] = []

    def add(name: str, ok: bool, detail: str = "", required: bool = False, hint: str = "") -> None:
        items.append(DepItem(name=name, ok=bool(ok), detail=detail, required=required, hint=hint))

    # --- core runtime ---------------------------------------------------------
    py_ok = sys.version_info >= (3, 10)
    add("python", py_ok, f"{platform.python_version()} (need >= 3.10)", True, "Install Python 3.10 or newer.")

    try:
        mem = sqlite3.connect(":memory:")
        mem.execute("CREATE VIRTUAL TABLE _fts_check USING fts5(x)")
        mem.close()
        add("sqlite3-fts5", True, f"SQLite {sqlite3.sqlite_version} · FTS5 available", True)
    except Exception as exc:
        add("sqlite3-fts5", False, f"FTS5 unavailable: {exc}", True, "Use a Python/SQLite build compiled with FTS5.")

    for name, module, dist in (("textual", "textual", "textual"), ("httpx", "httpx", "httpx")):
        try:
            __import__(module)
            add(name, True, f"version {_version(dist)}", True)
        except Exception as exc:
            add(name, False, f"import failed: {type(exc).__name__}: {exc}", True, f"pip install -r requirements.txt ({name})")

    # --- folders + storage ----------------------------------------------------
    try:
        paths.ensure_dirs()
        dir_error = ""
    except OSError as exc:
        dir_error = str(exc)
    for name, path, need_write, required in (
        ("dir:llm.local/", paths.llm_local, False, True),
        ("dir:data.for.llm/", paths.data_for_llm, True, True),
        ("dir:workspace/", paths.workspace, True, True),
        ("dir:bots/", paths.bots, True, True),
        ("dir:bots/classic/", paths.bots_classic, True, True),
        ("dir:bots/automation/", paths.bots_automation, True, True),
        ("dir:data/", paths.data_dir, True, True),
    ):
        exists = path.is_dir()
        writable = os.access(path, os.W_OK) if exists else False
        readable = os.access(path, os.R_OK) if exists else False
        if dir_error and not exists:
            add(name, False, f"missing and could not create: {dir_error}", required, f"mkdir -p {path}")
        elif not exists:
            add(name, False, f"missing: {path}", required, f"mkdir -p {path}")
        elif not readable or (need_write and not writable):
            add(name, False, f"insufficient permissions on {path}", required, f"chmod u+rwX {path}")
        else:
            add(name, True, f"{paths.rel(path)}/ ready" + (" · writable" if need_write else " · readable"), required)

    local_ok = is_local_storage(paths.db_path)
    add(
        "storage:local",
        local_ok,
        "data/friday.sqlite on fast local storage" if local_ok else f"DB path is on slow/removable storage: {paths.db_path}",
        True,
        "Keep data/friday.sqlite on internal storage (not /sdcard or /storage/emulated).",
    )

    try:
        conn = sqlite3.connect(str(paths.db_path))
        conn.execute("PRAGMA user_version")
        conn.close()
        size_kb = paths.db_path.stat().st_size / 1024 if paths.db_path.exists() else 0
        add("db:data/friday.sqlite", True, f"writable ({size_kb:.0f} KB, WAL)", True)
    except Exception as exc:
        add("db:data/friday.sqlite", False, f"cannot open/write: {exc}", True, "Check permissions on data/ and available space.")

    # --- capability: image capping --------------------------------------------
    pillow_ver = ""
    try:
        import PIL  # type: ignore

        pillow_ver = getattr(PIL, "__version__", "installed")
    except Exception:
        pillow_ver = ""
    ffmpeg_path = shutil.which("ffmpeg")
    if pillow_ver:
        add("image-resize", True, f"pillow {pillow_ver}", False)
    elif ffmpeg_path:
        add("image-resize", True, "ffmpeg scale fallback", False)
    else:
        add(
            "image-resize",
            False,
            "neither pillow nor ffmpeg is installed — camera frames cannot be capped",
            False,
            "pip install pillow (Termux: pkg install libjpeg-turbo zlib first) or install ffmpeg.",
        )

    # --- capability: local GGUF stack -----------------------------------------
    server_bin = str(cfg.get("gguf", {}).get("server_bin", "llama-server"))
    server_path = shutil.which(server_bin)
    add(
        "llama-server",
        bool(server_path),
        server_path or f"'{server_bin}' not found on PATH",
        False,
        "Only needed for local GGUF: install llama.cpp and put llama-server on PATH.",
    )

    scan = scan_gguf(paths)
    if scan.models:
        shown = ", ".join(f"{m.name} ({m.size_mb:g} MB)" for m in scan.models[:3])
        more = f" +{len(scan.models) - 3} more" if len(scan.models) > 3 else ""
        add("gguf-model", True, f"{len(scan.models)} in llm.local/: {shown}{more}", False)
    else:
        add(
            "gguf-model",
            False,
            "no .gguf model found in llm.local/",
            False,
            "Only needed for GGUF: copy a model file into llm.local/ (e.g. qwen2.5-1.5b.gguf).",
        )
    if scan.projectors:
        add("gguf-mmproj", True, ", ".join(p.name for p in scan.projectors[:3]), False)
    else:
        add(
            "gguf-mmproj",
            False,
            "no mmproj projector in llm.local/ — GGUF vision disabled (GGUF text still works)",
            False,
            "Copy a companion mmproj-*.gguf into llm.local/ and restart llama-server with --mmproj.",
        )

    base_url = str(cfg["providers"]["gguf"].get("base_url") or "").rstrip("/")
    hint = llama_server_hint(paths, cfg) or (
        f"Start llama-server on {cfg['gguf'].get('host', '127.0.0.1')}:{cfg['gguf'].get('port', 8080)} "
        "(only needed for GGUF)."
    )
    timeout = float(cfg.get("deps", {}).get("endpoint_timeout", 1.5))
    try:
        if not base_url:
            raise ValueError("base_url is empty")
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(f"{base_url}/models")
        if resp.status_code < 400:
            add("gguf-endpoint", True, f"reachable at {base_url} (HTTP {resp.status_code})", False)
        elif resp.status_code in (401, 403):
            add("gguf-endpoint", True, f"reachable at {base_url} (HTTP {resp.status_code} — API key required)", False)
        else:
            add("gguf-endpoint", False, f"{base_url} answered HTTP {resp.status_code}", False, hint)
    except Exception as exc:
        add("gguf-endpoint", False, f"cannot reach {base_url} ({type(exc).__name__})", False, hint)

    # --- capability: camera / voice -------------------------------------------
    camera = detect_camera(paths, cfg)
    add("camera", camera.available, camera.description if camera.available else camera.reason, False, camera.hint)

    voice = detect_voice(paths, cfg)
    add("tts", voice.tts_available, voice.tts_backend or "no TTS backend found", False,
        "Termux: pkg install termux-api (+ Termux:API app). Linux: sudo apt install espeak-ng.")
    if voice.stt_available:
        add("stt", True, voice.stt_detail or voice.stt_backend, False)
    else:
        add("stt", False, voice.stt_reason or "no STT backend configured", False, voice.stt_hint)

    # --- provider API keys (each optional; never blocks other providers) ------
    for pid in ("openai", "claude", "qwen", "groq", "grok", "deepseek"):
        p = cfg["providers"][pid]
        env = p.get("api_key_env", "")
        label = p.get("label", pid)
        if env and os.environ.get(env, "").strip():
            add(f"provider:{pid}", True, f"{env} set · default model {p.get('model', '?')}", False)
        else:
            add(
                f"provider:{pid}",
                False,
                f"{env} not set — {label} unavailable",
                False,
                f"export {env}=... to enable {label}.",
            )
    if mock_enabled(cfg) or cfg.get("providers", {}).get("mock", {}).get("enabled"):
        add("provider:mock", True, "offline demo provider enabled", False)

    report = DepReport(items=items, checked_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    return report


def format_report_text(report: DepReport) -> str:
    lines = [f"Dependency check — {report.checked_at}"]
    lines.append(f"Working ({len(report.working)}):")
    lines.extend(f"  {i.line()}" for i in report.working)
    lines.append(f"Not Working ({len(report.not_working)}):")
    lines.extend(f"  {i.line()}" for i in report.not_working)
    if not report.not_working:
        lines.append("  (none)")
    return "\n".join(lines)
