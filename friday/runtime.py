"""Runtime wiring shared by the TUI and the headless CLI."""
from __future__ import annotations

import asyncio
import os
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Callable

from .agent import FridayAgent
from .bots import BotManager
from .config import (
    DEFAULT_CONFIG,
    active_persona,
    active_provider,
    deep_merge_inplace,
    load_config,
    save_config,
)
from .db import Database
from .gguf import llama_server_command, resolve_gguf
from .knowledge import KnowledgeBase
from .llm import LLMRouter
from .paths import Paths
from .permissions import PermissionQueue
from .telemetry import Telemetry
from .tools import ToolBox
from .vision import CameraInfo, detect_camera
from .voice import VoiceManager
from .web import WebClient


def _port_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


async def _http_ready(host: str, port: int, timeout: float = 0.5) -> bool:
    """True once llama-server answers /health (or /v1/models) with HTTP 200.

    The socket can be open while the model is still loading (HTTP 503), so TCP
    checks alone are not enough.
    """
    import httpx

    base = f"http://{host}:{port}"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(f"{base}/health")
            if resp.status_code == 200:
                return True
            if resp.status_code == 404:  # older builds without /health
                resp = await client.get(f"{base}/v1/models")
                return resp.status_code == 200
    except Exception:
        return False
    return False


class Runtime:
    """Owns every service: config, SQLite, knowledge, router, permissions, tools, agent."""

    def __init__(
        self,
        root=None,
        config_overrides: dict | None = None,
        transport=None,
        auto_deny: bool = False,
        on_permission_change: Callable[[], None] | None = None,
        session_id: str | None = None,
    ):
        self.paths = Paths.from_root(root)
        self.paths.ensure_dirs()
        self.cfg = load_config(self.paths)
        if not self.paths.config_path.exists() and not self.cfg.get("_config_error"):
            # First launch: write the pristine defaults (never env overrides/keys).
            try:
                save_config(DEFAULT_CONFIG, self.paths)
            except OSError:
                pass
        if config_overrides:
            deep_merge_inplace(self.cfg, config_overrides)
        self.db = Database(self.paths.db_path)
        self.session_id = session_id or self.db.current_session_id()
        self.kb = KnowledgeBase(self.paths, self.db)
        self.router = LLMRouter(self.cfg, self.paths, transport=transport)
        self.queue = PermissionQueue(
            self.db,
            session_id=self.session_id,
            on_change=on_permission_change,
            auto_deny=auto_deny,
        )
        self.tools = ToolBox(self.paths, self.db, self.cfg, self.queue, self.kb, self.session_id)
        self.agent = FridayAgent(
            self.paths, self.db, self.cfg, self.router, self.queue, self.tools, self.kb, self.session_id
        )
        self.agent.ensure_local = self.ensure_local_model
        self.telemetry = Telemetry(self.paths, self.cfg)  # applies low-RAM caps to self.cfg
        self.voice = VoiceManager(self.paths, self.cfg)
        self.camera: CameraInfo = detect_camera(self.paths, self.cfg)
        self.web = WebClient(self.cfg)
        self.bots = BotManager(self.paths, self.cfg)
        self.tools.web = self.web
        self.tools.bots = self.bots
        self._llama_proc: subprocess.Popen | None = None
        self._llama_error: str = ""
        self._llama_lock = asyncio.Lock()

    # ---------------------------------------------------------------- helpers
    def save(self) -> None:
        save_config(self.cfg, self.paths)

    # --------------------------------------------------------- local llama-server
    @staticmethod
    def _port_arg(cmdline: list[str]) -> int | None:
        for i, token in enumerate(cmdline):
            if token == "--port" and i + 1 < len(cmdline):
                try:
                    return int(cmdline[i + 1])
                except ValueError:
                    return None
            if token.startswith("--port="):
                try:
                    return int(token.split("=", 1)[1])
                except ValueError:
                    return None
        return None

    def _find_llama_pids(self, port: int) -> list[int]:
        """Find llama-server processes listening on the configured port (Linux/Termux /proc)."""
        proc_root = Path("/proc")
        if not proc_root.is_dir():
            return []
        pids: list[int] = []
        try:
            entries = list(proc_root.iterdir())
        except OSError:
            return []
        for entry in entries:
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == os.getpid():
                continue
            try:
                raw = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            if not raw:
                continue
            tokens = [t.decode("utf-8", errors="replace") for t in raw.split(b"\0") if t]
            if not tokens:
                continue
            executable = " ".join(Path(tok).name for tok in tokens[:2]).lower()
            if "llama-server" not in executable:
                continue
            if self._port_arg(tokens) == port:
                pids.append(pid)
        return pids

    @staticmethod
    async def _wait_proc_exit(proc: subprocess.Popen, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while proc.poll() is None and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                await asyncio.to_thread(proc.wait, 1.0)
            except Exception:
                pass

    @staticmethod
    async def _wait_pid_exit(pid: int, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            except PermissionError:
                return
            await asyncio.sleep(0.05)
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            except PermissionError:
                return
            await asyncio.sleep(0.05)

    async def _wait_port_closed(self, host: str, port: int, timeout: float = 4.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not _port_open(host, port, timeout=0.15):
                return True
            await asyncio.sleep(0.1)
        return not _port_open(host, port, timeout=0.15)

    async def _stop_local_server(self) -> tuple[bool, str]:
        """Stop the owned llama-server and/or a matching llama-server holding the port."""
        g = self.cfg.get("gguf", {})
        host = str(g.get("host", "127.0.0.1"))
        port = int(g.get("port", 8080))
        proc = self._llama_proc
        self._llama_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            await self._wait_proc_exit(proc, 3.0)
        # Stop any other llama-server started externally for this same port.
        for pid in self._find_llama_pids(port):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        for pid in self._find_llama_pids(port):
            await self._wait_pid_exit(pid, 3.0)
        if _port_open(host, port):
            closed = await self._wait_port_closed(host, port, 4.0)
            if not closed:
                return (
                    False,
                    f"Port {host}:{port} is in use by a non-llama-server process; "
                    "stop it manually or change gguf.port in data/config.json.",
                )
        return True, ""

    async def _spawn_local_model(self, resolution, wait_seconds: float) -> tuple[bool, str]:
        if not resolution.ok:
            self._llama_error = resolution.error or "GGUF model is unavailable"
            return False, self._llama_error
        g = self.cfg.get("gguf", {})
        host = str(g.get("host", "127.0.0.1"))
        port = int(g.get("port", 8080))
        cmd = llama_server_command(self.paths, self.cfg, resolution)
        if not cmd:
            self._llama_error = resolution.error or "could not build llama-server command"
            return False, self._llama_error
        exe = shutil.which(cmd[0])
        if exe is None:
            self._llama_error = (
                f"llama-server auto-start skipped: '{cmd[0]}' not on PATH "
                "(install llama.cpp or set gguf.auto_start = false)."
            )
            return False, self._llama_error
        cmd[0] = exe
        if "--threads" not in cmd and "-t" not in cmd:
            cmd += ["--threads", str(g.get("threads", 2))]
        log_path = self.paths.data_dir / "llama-server.log"
        with open(log_path, "ab") as log:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self._llama_proc = proc
        self._llama_error = ""
        deadline = time.monotonic() + max(0.5, float(wait_seconds))
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                self._llama_error = (
                    f"llama-server exited during startup (code {proc.returncode}); see {log_path}"
                )
                self._llama_proc = None
                return False, self._llama_error
            if _port_open(host, port, timeout=0.15) and await _http_ready(host, port):
                return True, f"started on {host}:{port} with {resolution.display_model}"
            await asyncio.sleep(0.15)
        self._llama_error = (
            f"llama-server did not open {host}:{port} within {wait_seconds:g}s; see {log_path}"
        )
        return False, self._llama_error

    async def ensure_local_model(self, wait_seconds: float = 25.0) -> bool:
        """Auto-start llama-server when the active provider is local GGUF and the endpoint is down.

        Returns True only if this call started a new server process. Never raises.
        """
        async with self._llama_lock:
            try:
                if active_provider(self.cfg) != "gguf":
                    return False
                g = self.cfg.get("gguf", {})
                if not bool(g.get("auto_start", True)):
                    return False
                if self._llama_proc is not None and self._llama_proc.poll() is None:
                    return False
                host = str(g.get("host", "127.0.0.1"))
                port = int(g.get("port", 8080))
                if _port_open(host, port):
                    return False  # already served (user or another FRIDAY process)
                res = self.gguf_resolution()
                if not res.ok:
                    self._llama_error = res.error
                    return False
                ok, _message = await self._spawn_local_model(res, wait_seconds)
                return ok
            except Exception as exc:  # auto-start must never abort startup
                self._llama_error = f"GGUF auto-start failed: {type(exc).__name__}: {exc}"
                return False

    async def restart_local_model(self, wait_seconds: float = 25.0) -> tuple[bool, str]:
        """Restart the local llama-server process (owned or external) for the configured GGUF model.

        Returns (ok, actionable message). Never raises.
        """
        async with self._llama_lock:
            try:
                res = self.gguf_resolution()
                if not res.ok:
                    self._llama_error = res.error
                    return False, res.error
                g = self.cfg.get("gguf", {})
                host = str(g.get("host", "127.0.0.1"))
                port = int(g.get("port", 8080))
                ok, stop_error = await self._stop_local_server()
                if not ok:
                    self._llama_error = stop_error
                    return False, stop_error
                if not await self._wait_port_closed(host, port, 2.0):
                    msg = (
                        f"Port {host}:{port} is still in use after stopping llama-server; "
                        "stop the process manually or change gguf.port in data/config.json."
                    )
                    self._llama_error = msg
                    return False, msg
                ok, message = await self._spawn_local_model(res, wait_seconds)
                if ok:
                    return True, (
                        f"Local GGUF server restarted on {host}:{port} with {res.display_model}."
                    )
                return False, message
            except Exception as exc:
                msg = f"GGUF restart failed: {type(exc).__name__}: {exc}"
                self._llama_error = msg
                return False, msg

    def set_session(self, session_id: str) -> None:
        """Switch the active chat session without restarting any services."""
        self.session_id = session_id
        self.db.meta_set("current_session_id", session_id)
        self.agent.session_id = session_id
        self.tools.session_id = session_id
        self.queue.session_id = session_id

    def active(self) -> tuple[str, str, str]:
        pid = active_provider(self.cfg)
        return pid, self.router.model_for(pid), active_persona(self.cfg)

    def rescan(self):
        return self.kb.rescan()

    def refresh_capabilities(self) -> None:
        self.voice.refresh()
        self.camera = detect_camera(self.paths, self.cfg)

    def gguf_resolution(self):
        p = self.cfg["providers"]["gguf"]
        return resolve_gguf(self.paths, p.get("model", "auto"), self.cfg.get("gguf", {}).get("mmproj", "auto"))

    async def aclose(self) -> None:
        proc = self._llama_proc
        self._llama_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
            except OSError:
                pass
        await self.router.aclose()
        self.db.close()
