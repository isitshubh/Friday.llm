"""Filesystem layout for a FRIDAY installation.

Project root contains:
    llm.local/      local GGUF model weights + mmproj projectors
    data.for.llm/   knowledge base (readable; writes create new files freely)
    workspace/      full sandbox for FRIDAY (full read/write control)
    bots/           AI-created reusable bots: classic/ and automation/
    data/           SQLite database, runtime config and camera frames
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def default_root() -> Path:
    """Return the project root (FRIDAY_HOME overrides the package location)."""
    env = os.environ.get("FRIDAY_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Paths:
    root: Path

    @classmethod
    def from_root(cls, root: str | os.PathLike | None = None) -> "Paths":
        base = Path(root).expanduser().resolve() if root else default_root()
        return cls(base)

    @property
    def llm_local(self) -> Path:
        return self.root / "llm.local"

    @property
    def data_for_llm(self) -> Path:
        return self.root / "data.for.llm"

    @property
    def generated_dir(self) -> Path:
        return self.data_for_llm / "generated"

    @property
    def workspace(self) -> Path:
        return self.root / "workspace"

    @property
    def bots(self) -> Path:
        return self.root / "bots"

    @property
    def bots_classic(self) -> Path:
        return self.bots / "classic"

    @property
    def bots_automation(self) -> Path:
        return self.bots / "automation"

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "friday.sqlite"

    @property
    def config_path(self) -> Path:
        return self.data_dir / "config.json"

    @property
    def camera_dir(self) -> Path:
        return self.data_dir / "camera"

    @property
    def downloads_dir(self) -> Path:
        return self.workspace / "downloads"

    def ensure_dirs(self) -> None:
        for directory in (
            self.root,
            self.llm_local,
            self.data_for_llm,
            self.generated_dir,
            self.workspace,
            self.bots,
            self.bots_classic,
            self.bots_automation,
            self.data_dir,
            self.camera_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def rel(self, path: str | os.PathLike) -> str:
        """Relative posix path from the project root when possible."""
        p = Path(path).resolve()
        try:
            return p.relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return str(p)
