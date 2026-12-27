"""Device telemetry with safe fallbacks + low-RAM cap application."""
from __future__ import annotations

import os
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from .config import apply_low_ram
from .paths import Paths


def is_termux() -> bool:
    return bool(os.environ.get("TERMUX_VERSION")) or "com.termux" in os.environ.get("PREFIX", "")


def read_os_name() -> str:
    try:
        with open("/etc/os-release", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    try:
        return f"{platform.system()} {platform.release()}".strip()
    except Exception:
        return "Unknown OS"


def read_meminfo_mb() -> tuple[float | None, float | None]:
    """Return (total_mb, available_mb) or (None, None) when unavailable."""
    total_kb: float | None = None
    avail_kb: float | None = None
    try:
        with open("/proc/meminfo", encoding="utf-8", errors="replace") as fh:
            values: dict[str, float] = {}
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and parts[1].replace(".", "", 1).isdigit():
                    values[parts[0].rstrip(":")] = float(parts[1])
            total_kb = values.get("MemTotal")
            if "MemAvailable" in values:
                avail_kb = values["MemAvailable"]
            elif "MemFree" in values:
                avail_kb = values["MemFree"] + values.get("Buffers", 0) + values.get("Cached", 0)
    except OSError:
        pass
    if total_kb is None:
        try:
            page = os.sysconf("SC_PAGE_SIZE")
            total_pages = os.sysconf("SC_PHYS_PAGES")
            total_kb = page * total_pages / 1024
            avail_kb = os.sysconf("SC_AVPHYS_PAGES") * page / 1024
        except (ValueError, OSError, AttributeError):
            return None, None
    total_mb = total_kb / 1024 if total_kb else None
    avail_mb = avail_kb / 1024 if avail_kb is not None else None
    return total_mb, avail_mb


def is_local_storage(path: str | os.PathLike) -> bool:
    """False for slow/removable or shared-storage mount points."""
    try:
        text = str(Path(path).resolve())
    except OSError:
        text = str(path)
    blocked = (
        "/storage/emulated", "/sdcard", "/mnt/sdcard", "/mnt/media_rw", "/run/media",
        "/media/", "/mnt/usb", "/mnt/external",
    )
    return not any(text == b or text.startswith(b) for b in blocked)


@dataclass
class DeviceInfo:
    os_name: str = "Unknown OS"
    env_label: str = "Linux"
    arch: str = "unknown"
    ram_total_mb: float | None = None
    ram_avail_mb: float | None = None
    storage_total_gb: float | None = None
    storage_free_gb: float | None = None
    python_version: str = ""
    cpu_count: int | None = None
    is_termux: bool = False
    proot: bool = False

    @property
    def os_line(self) -> str:
        extra = f" · {self.env_label}" if self.env_label else ""
        if self.proot:
            extra += " · proot"
        return f"{self.os_name} / {self.arch}{extra}"

    @property
    def ram_line(self) -> str:
        if self.ram_total_mb is None or self.ram_avail_mb is None:
            return "unavailable"
        return f"{self.ram_avail_mb / 1024:.1f} / {self.ram_total_mb / 1024:.1f} GB free"

    @property
    def ram_used_mb(self) -> float | None:
        if self.ram_total_mb is None or self.ram_avail_mb is None:
            return None
        return max(0.0, self.ram_total_mb - self.ram_avail_mb)

    @property
    def ram_used_percent(self) -> float | None:
        used = self.ram_used_mb
        if used is None or not self.ram_total_mb:
            return None
        return max(0.0, min(100.0, used / self.ram_total_mb * 100.0))

    @property
    def storage_line(self) -> str:
        if self.storage_total_gb is None or self.storage_free_gb is None:
            return "unavailable"
        return f"{self.storage_free_gb:.1f} GB free / {self.storage_total_gb:.1f} GB total"


def read_device_info(paths: Paths) -> DeviceInfo:
    info = DeviceInfo()
    termux = is_termux()
    info.is_termux = termux
    info.os_name = read_os_name()
    if termux:
        info.env_label = "Termux"
    elif "PRoot" in platform.version() or "PRoot" in platform.release():
        info.env_label = "Linux"
        info.proot = True
    else:
        info.env_label = "Linux"
    try:
        info.arch = platform.machine() or "unknown"
    except Exception:
        info.arch = "unknown"
    try:
        info.ram_total_mb, info.ram_avail_mb = read_meminfo_mb()
    except Exception:
        info.ram_total_mb, info.ram_avail_mb = None, None
    try:
        usage = shutil.disk_usage(str(paths.root if paths.root.exists() else Path.cwd()))
        info.storage_total_gb = usage.total / (1024 ** 3)
        info.storage_free_gb = usage.free / (1024 ** 3)
    except OSError:
        pass
    info.python_version = platform.python_version()
    try:
        info.cpu_count = os.cpu_count()
    except Exception:
        info.cpu_count = None
    return info


class Telemetry:
    """Keeps DeviceInfo fresh and applies low-RAM caps at startup/refresh."""

    def __init__(self, paths: Paths, cfg: dict):
        self.paths = paths
        self.cfg = cfg
        self.info = read_device_info(paths)
        self.low_ram_active = apply_low_ram(cfg, self.info.ram_total_mb)

    def refresh(self) -> DeviceInfo:
        self.info = read_device_info(self.paths)
        self.low_ram_active = apply_low_ram(self.cfg, self.info.ram_total_mb)
        return self.info

    def refresh_ram(self) -> DeviceInfo:
        """Lightweight live-RAM sample for the side panel chart (no low-RAM re-apply)."""
        total, avail = read_meminfo_mb()
        if total is not None:
            self.info.ram_total_mb = total
        if avail is not None:
            self.info.ram_avail_mb = avail
        return self.info
