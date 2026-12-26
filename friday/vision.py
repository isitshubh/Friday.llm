"""Camera capture + image capping before frames are sent to vision models."""
from __future__ import annotations

import asyncio
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .paths import Paths
from .telemetry import is_termux


@dataclass
class CameraInfo:
    available: bool = False
    backend: str = ""
    description: str = ""
    reason: str = ""
    hint: str = ""


def _platform_hint() -> str:
    if is_termux():
        return "Termux: pkg install termux-api ffmpeg, install the Termux:API app, then grant camera permission."
    return "Linux: sudo apt install fswebcam ffmpeg (or use termux-camera-photo on Termux)."


def detect_camera(paths: Paths, cfg: dict | None = None) -> CameraInfo:
    for name in ("termux-camera-photo", "fswebcam", "ffmpeg"):
        exe = shutil.which(name)
        if exe:
            return CameraInfo(
                available=True,
                backend=name,
                description=f"{name} ({exe})",
                reason="",
                hint=_platform_hint(),
            )
    return CameraInfo(
        available=False,
        backend="",
        description="",
        reason="no capture tool found (termux-camera-photo, fswebcam or ffmpeg)",
        hint=_platform_hint(),
    )


async def _run(cmd: list[str], cwd: Path, timeout: float) -> tuple[int, str, bool]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        try:
            import signal

            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        await proc.wait()
        return -9, f"timed out after {timeout:g}s", True
    text = (out + b"\n" + err).decode("utf-8", errors="replace").strip()
    return proc.returncode or 0, text, False


async def capture_frame(paths: Paths, cfg: dict, camera: CameraInfo | None = None) -> tuple[bool, Path | None, str]:
    camera = camera or detect_camera(paths, cfg)
    if not camera.available:
        return False, None, f"{camera.reason}. {camera.hint}".strip()
    ccfg = cfg.get("camera", {})
    exe = shutil.which(camera.backend)
    if not exe:
        return False, None, f"camera backend '{camera.backend}' disappeared from PATH"
    resolution = str(ccfg.get("resolution", "640x480"))
    if not re.fullmatch(r"\d{2,5}x\d{2,5}", resolution):
        resolution = "640x480"
    device = str(ccfg.get("device", "/dev/video0"))
    paths.camera_dir.mkdir(parents=True, exist_ok=True)
    out = paths.camera_dir / f"frame_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"

    if camera.backend == "termux-camera-photo":
        cmd = [exe, "-c", str(int(ccfg.get("termux_camera_id", 0))), str(out)]
    elif camera.backend == "fswebcam":
        cmd = [exe, "-d", device, "-r", resolution, "--no-banner", "--jpeg", "85", "--quiet", str(out)]
    else:  # ffmpeg v4l2
        cmd = [exe, "-y", "-loglevel", "error", "-f", "v4l2", "-i", device, "-frames:v", "1", "-q:v", "3", str(out)]

    try:
        rc, msg, timed_out = await _run(cmd, paths.workspace, timeout=20)
    except OSError as exc:
        return False, None, f"could not start {camera.backend}: {exc}"
    if timed_out:
        return False, None, f"camera capture {msg}"
    if rc != 0 or not out.exists() or out.stat().st_size == 0:
        if out.exists() and out.stat().st_size == 0:
            out.unlink(missing_ok=True)
        detail = msg[-300:] if msg else f"exit code {rc}"
        return False, None, f"{camera.backend} failed: {detail}"
    return True, out, ""


@dataclass
class ImagePrep:
    ok: bool = False
    path: Path | None = None
    width: int = 0
    height: int = 0
    orig_width: int = 0
    orig_height: int = 0
    resized: bool = False
    backend: str = ""
    error: str = ""

    def note(self, max_px: int) -> str:
        if not self.ok:
            return self.error
        if self.orig_width and self.orig_height:
            src = f"{self.orig_width}x{self.orig_height}"
            dst = f"{self.width}x{self.height}"
            if self.resized:
                return f"{src} -> {dst} (capped to <= {max_px}px via {self.backend})"
            return f"{dst} (within {max_px}px cap)"
        return f"capped to <= {max_px}px via {self.backend}"


async def prepare_image(path: str | Path, max_px: int) -> ImagePrep:
    """Downscale an image so its longest side is <= max_px (Pillow, else ffmpeg)."""
    src = Path(path)
    max_px = max(64, int(max_px))
    if not src.exists() or src.stat().st_size == 0:
        return ImagePrep(False, error=f"image not found or empty: {src}")

    # Preferred backend: Pillow
    try:
        from PIL import Image  # type: ignore

        with Image.open(src) as im:
            orig_w, orig_h = im.size
            im.load()
            rgb = im.convert("RGB")
            resized = max(orig_w, orig_h) > max_px
            if resized:
                rgb.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
            target = src if src.suffix.lower() in (".jpg", ".jpeg") else src.with_suffix(".jpg")
            rgb.save(target, format="JPEG", quality=82, optimize=True)
            width, height = rgb.size
        return ImagePrep(
            True, target, width, height, orig_w, orig_h, resized, "pillow"
        )
    except ImportError:
        pass
    except Exception as exc:  # corrupt image etc.
        return ImagePrep(False, error=f"Pillow could not process image: {exc}")

    # Fallback backend: ffmpeg
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return ImagePrep(
            False,
            error=(
                "no image resizer available (pip install pillow, or install ffmpeg); "
                f"refusing to send an uncapped image (> {max_px}px)"
            ),
        )
    tmp = src.with_name(src.stem + ".capped.jpg")
    vf = f"scale='min({max_px},iw)':'min({max_px},ih)':force_original_aspect_ratio=decrease"
    try:
        rc, msg, timed_out = await _run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-vf", vf, "-q:v", "4", str(tmp)], src.parent, timeout=25)
    except OSError as exc:
        return ImagePrep(False, error=f"could not start ffmpeg: {exc}")
    if timed_out or rc != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        return ImagePrep(False, error=f"ffmpeg resize failed: {msg[-200:] or rc}")
    os.replace(tmp, src)
    # ffmpeg backend cannot cheaply report dimensions without ffprobe; cap is enforced by the filter.
    return ImagePrep(True, src, 0, 0, 0, 0, True, "ffmpeg")
