"""Discovery and verification of local GGUF models and mmproj projectors."""
from __future__ import annotations

import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path

from .paths import Paths


@dataclass
class GGUFFile:
    path: Path
    name: str
    size_mb: float


@dataclass
class GGUFScan:
    models: list[GGUFFile] = field(default_factory=list)
    projectors: list[GGUFFile] = field(default_factory=list)


@dataclass
class GGUFResolution:
    model_path: Path | None = None
    projector_path: Path | None = None
    display_model: str = ""
    error: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.model_path is not None and not self.error

    @property
    def stem(self) -> str:
        return self.model_path.stem if self.model_path else self.display_model


def _file_info(path: Path) -> GGUFFile:
    try:
        size_mb = round(path.stat().st_size / (1024 * 1024), 1)
    except OSError:
        size_mb = 0.0
    return GGUFFile(path=path, name=path.name, size_mb=size_mb)


def scan_gguf(paths: Paths) -> GGUFScan:
    """List model and projector files inside llm.local/ (does not raise on bad dirs)."""
    scan = GGUFScan()
    root = paths.llm_local
    if not root.is_dir():
        return scan
    try:
        candidates = sorted(root.rglob("*"), key=lambda p: p.name.lower())
    except OSError:
        return scan
    for path in candidates:
        if not path.is_file() or any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        lower = path.name.lower()
        if lower.endswith(".gguf") or lower.endswith(".mmproj"):
            if "mmproj" in lower or lower.endswith(".mmproj"):
                scan.projectors.append(_file_info(path))
            else:
                scan.models.append(_file_info(path))
    scan.models.sort(key=lambda f: f.name.lower())
    scan.projectors.sort(key=lambda f: f.name.lower())
    return scan


def _match(candidates: list[GGUFFile], requested: str, root: Path) -> GGUFFile | None:
    """Match a requested model by path, filename, or stem (case-insensitive)."""
    want = requested.strip()
    if not want:
        return None
    direct = Path(want).expanduser()
    if not direct.is_absolute():
        direct = root / direct
    try:
        direct_resolved = direct.resolve()
        root_resolved = root.resolve()
    except OSError:
        direct_resolved = direct
        root_resolved = root
    if direct_resolved != root_resolved and root_resolved in direct_resolved.parents and direct_resolved.is_file():
        for cand in candidates:
            if cand.path.resolve() == direct_resolved:
                return cand
        return _file_info(direct_resolved)
    low = want.lower()
    for cand in candidates:
        rel = cand.path.relative_to(root).as_posix().lower()
        if low in (cand.name.lower(), cand.path.stem.lower(), rel):
            return cand
    return None


def resolve_gguf(paths: Paths, requested: str = "auto", projector: str = "auto") -> GGUFResolution:
    """Verify model and projector paths before llama-server is used."""
    res = GGUFResolution()
    scan = scan_gguf(paths)
    requested = (requested or "auto").strip()
    if requested in ("", "auto"):
        if not scan.models:
            res.error = (
                f"No .gguf model found in llm.local/ ({paths.llm_local}). "
                "Copy a GGUF file there (for example qwen2.5-1.5b.gguf)."
            )
            return res
        chosen = scan.models[0]
    else:
        chosen = _match(scan.models, requested, paths.llm_local)
        if chosen is None:
            available = ", ".join(m.name for m in scan.models) or "none"
            res.error = (
                f"GGUF model '{requested}' was not found in llm.local/ "
                f"(available: {available})."
            )
            return res
    if not os.access(chosen.path, os.R_OK):
        res.error = f"GGUF model is not readable: {chosen.path}"
        return res
    res.model_path = chosen.path
    res.display_model = chosen.path.stem

    projector = (projector or "auto").strip()
    if projector.lower() in ("none", "off", "disabled"):
        return res
    if projector.lower() == "auto":
        if scan.projectors:
            cand = scan.projectors[0]
            if os.access(cand.path, os.R_OK):
                res.projector_path = cand.path
            else:
                res.warnings.append(f"Vision projector is not readable: {cand.path}")
        return res
    cand = _match(scan.projectors, projector, paths.llm_local)
    if cand is None:
        res.warnings.append(
            f"Configured mmproj '{projector}' was not found in llm.local/; GGUF vision disabled."
        )
    elif not os.access(cand.path, os.R_OK):
        res.warnings.append(f"Configured mmproj is not readable: {cand.path}; GGUF vision disabled.")
    else:
        res.projector_path = cand.path
    return res


def llama_server_command(paths: Paths, cfg: dict, resolution: GGUFResolution | None = None) -> list[str]:
    """Build the exact llama-server command for the active GGUF model."""
    g = cfg.get("gguf", {})
    if resolution is None:
        p = cfg["providers"]["gguf"]
        resolution = resolve_gguf(paths, p.get("model", "auto"), g.get("mmproj", "auto"))
    if not resolution.ok or resolution.model_path is None:
        return []
    cmd: list[str] = [
        str(g.get("server_bin", "llama-server")),
        "-m",
        str(resolution.model_path),
        "-c",
        str(cfg["caps"]["context_window"]),
        "--host",
        str(g.get("host", "127.0.0.1")),
        "--port",
        str(g.get("port", 8080)),
    ]
    if resolution.projector_path is not None:
        cmd += ["--mmproj", str(resolution.projector_path)]
    gpu_layers = int(g.get("gpu_layers", 0) or 0)
    if gpu_layers:
        cmd += ["-ngl", str(gpu_layers)]
    extra = g.get("extra_args") or []
    if isinstance(extra, list):
        cmd += [str(a) for a in extra]
    return cmd


def llama_server_hint(paths: Paths, cfg: dict) -> str:
    cmd = llama_server_command(paths, cfg)
    if not cmd:
        return ""
    return shlex.join(cmd)
