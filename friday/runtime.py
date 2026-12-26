"""Runtime wiring shared by the TUI and the headless CLI."""
from __future__ import annotations

from typing import Callable

from .agent import FridayAgent
from .config import (
    DEFAULT_CONFIG,
    active_persona,
    active_provider,
    deep_merge_inplace,
    load_config,
    save_config,
)
from .db import Database
from .gguf import resolve_gguf
from .knowledge import KnowledgeBase
from .llm import LLMRouter
from .paths import Paths
from .permissions import PermissionQueue
from .telemetry import Telemetry
from .tools import ToolBox
from .vision import CameraInfo, detect_camera
from .voice import VoiceManager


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
        self.telemetry = Telemetry(self.paths, self.cfg)  # applies low-RAM caps to self.cfg
        self.voice = VoiceManager(self.paths, self.cfg)
        self.camera: CameraInfo = detect_camera(self.paths, self.cfg)

    # ---------------------------------------------------------------- helpers
    def save(self) -> None:
        save_config(self.cfg, self.paths)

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
        await self.router.aclose()
        self.db.close()
