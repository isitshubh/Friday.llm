"""Voice: TTS output, STT input, mute toggle — all optional and gracefully degrading."""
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

TTS_CANDIDATES = ("termux-tts-speak", "espeak-ng", "espeak", "spd-say", "say")


@dataclass
class VoiceInfo:
    tts_backend: str = ""
    tts_path: str = ""
    stt_backend: str = ""  # "termux" | "whisper" | ""
    stt_path: str = ""
    stt_detail: str = ""
    stt_reason: str = ""
    stt_hint: str = ""

    @property
    def tts_available(self) -> bool:
        return bool(self.tts_backend and self.tts_path)

    @property
    def stt_available(self) -> bool:
        return bool(self.stt_backend and self.stt_path)


def _stt_hint() -> str:
    if is_termux():
        return "Termux: pkg install termux-api and install the Termux:API app (termux-speech-to-text)."
    return (
        "Linux: sudo apt install alsa-utils, then install whisper.cpp and set "
        "voice.whisper_bin + voice.whisper_model in data/config.json."
    )


def detect_voice(paths: Paths, cfg: dict) -> VoiceInfo:
    info = VoiceInfo()
    for name in TTS_CANDIDATES:
        exe = shutil.which(name)
        if exe:
            info.tts_backend = name
            info.tts_path = exe
            break

    vcfg = cfg.get("voice", {})
    termux_stt = shutil.which("termux-speech-to-text")
    if termux_stt:
        info.stt_backend = "termux"
        info.stt_path = termux_stt
        info.stt_detail = "termux-speech-to-text"
        return info

    whisper_bin = str(vcfg.get("whisper_bin") or "").strip()
    whisper_model = str(vcfg.get("whisper_model") or "").strip()
    resolved_bin = shutil.which(whisper_bin) if whisper_bin else None
    recorder = shutil.which("arecord")
    missing: list[str] = []
    if not resolved_bin:
        missing.append("voice.whisper_bin (whisper-cli)")
    if not whisper_model or not Path(whisper_model).expanduser().is_file():
        missing.append("voice.whisper_model (a whisper .bin/.gguf file)")
    if not recorder:
        missing.append("arecord (alsa-utils)")
    if not missing:
        info.stt_backend = "whisper"
        info.stt_path = resolved_bin or whisper_bin
        info.stt_detail = f"{Path(info.stt_path).name} + arecord"
        return info

    info.stt_reason = "no usable STT backend (missing: " + ", ".join(missing) + ")"
    info.stt_hint = _stt_hint()
    return info


def clean_for_speech(text: str, max_chars: int = 400) -> str:
    t = text or ""
    t = re.sub(r"```.*?```", " Code block omitted. ", t, flags=re.DOTALL)
    t = re.sub(r"\[Source:[^\]]*\]", "", t)
    t = re.sub(r"https?://\S+", " link ", t)
    t = re.sub(r"[#*_`>|]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > max_chars:
        t = t[: max(0, max_chars - 1)].rstrip() + "…"
    return t


async def _run_capture(cmd: list[str], timeout: float) -> tuple[int, str, bool]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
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
        return -9, "timed out", True
    text = (out + b"\n" + err).decode("utf-8", errors="replace").strip()
    return proc.returncode or 0, text, False


class VoiceManager:
    def __init__(self, paths: Paths, cfg: dict):
        self.paths = paths
        self.cfg = cfg
        self.info = detect_voice(paths, cfg)

    def refresh(self) -> VoiceInfo:
        self.info = detect_voice(self.paths, self.cfg)
        return self.info

    @property
    def muted(self) -> bool:
        return bool(self.cfg.get("voice", {}).get("muted", False))

    def toggle_mute(self) -> bool:
        self.cfg.setdefault("voice", {})["muted"] = not self.muted
        return self.muted

    def status_line(self) -> str:
        tts = f"TTS {self.info.tts_backend}" if self.info.tts_available else "TTS none"
        stt = f"STT {self.info.stt_backend}" if self.info.stt_available else "STT none"
        return f"{'ON' if not self.muted else 'OFF'} · {tts} · {stt}"

    # --------------------------------------------------------------------- TTS
    async def speak(self, text: str) -> tuple[bool, str]:
        if self.muted:
            return False, "Voice is muted — unmute to speak (Toggle Voice)."
        if not self.info.tts_available:
            self.refresh()
        if not self.info.tts_available:
            return False, "TTS unavailable: install termux-api (Termux) or espeak-ng (Linux)."
        vcfg = self.cfg.get("voice", {})
        spoken = clean_for_speech(text, int(vcfg.get("tts_max_chars", 400)))
        if not spoken:
            return False, "Nothing to speak."
        rate = float(vcfg.get("tts_rate", 1.0) or 1.0)
        backend = self.info.tts_backend
        if backend == "termux-tts-speak":
            cmd = [self.info.tts_path, "-r", f"{rate:g}", spoken]
            timeout = 60.0
        elif backend in ("espeak-ng", "espeak"):
            cmd = [self.info.tts_path, "-s", str(int(170 * rate)), spoken]
            timeout = 45.0
        elif backend == "spd-say":
            cmd = [self.info.tts_path, "-w", "-r", str(int((rate - 1.0) * 60)), spoken]
            timeout = 45.0
        else:  # say (macOS)
            cmd = [self.info.tts_path, spoken]
            timeout = 45.0
        try:
            rc, msg, timed_out = await _run_capture(cmd, timeout)
        except OSError as exc:
            return False, f"TTS failed to start ({backend}): {exc}"
        if timed_out:
            return False, f"TTS timed out after {timeout:g}s ({backend})."
        if rc != 0:
            return False, f"TTS failed ({backend} exit {rc}): {msg[-200:]}"
        return True, f"Spoke via {backend}."

    # --------------------------------------------------------------------- STT
    async def listen(self) -> tuple[bool, str]:
        self.refresh()
        info = self.info
        if not info.stt_available:
            reason = info.stt_reason or "no STT backend configured"
            return False, f"STT unavailable: {reason}. {info.stt_hint}".strip()
        if info.stt_backend == "termux":
            try:
                rc, msg, timed_out = await _run_capture([info.stt_path], timeout=25.0)
            except OSError as exc:
                return False, f"STT failed to start: {exc}"
            if timed_out:
                return False, "STT timed out (no speech captured)."
            if rc != 0:
                return False, f"STT failed (termux-speech-to-text exit {rc}): {msg[-200:]}"
            lines = [ln.strip() for ln in msg.splitlines() if ln.strip()]
            text = lines[-1] if lines else ""
            if not text:
                return False, "STT returned no text (nothing recognized)."
            return True, text

        # whisper.cpp + arecord
        vcfg = self.cfg.get("voice", {})
        seconds = max(1, int(vcfg.get("stt_seconds", 5)))
        wav = self.paths.data_dir / f"stt_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
        self.paths.data_dir.mkdir(parents=True, exist_ok=True)
        recorder = shutil.which("arecord") or "arecord"
        try:
            rc, msg, timed_out = await _run_capture(
                [recorder, "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-d", str(seconds), str(wav)],
                timeout=seconds + 10.0,
            )
            if timed_out or rc != 0 or not wav.exists():
                wav.unlink(missing_ok=True)
                return False, f"Recording failed (arecord exit {rc}): {msg[-200:]}"
            whisper_model = str(vcfg.get("whisper_model") or "")
            rc, out, timed_out = await _run_capture(
                [info.stt_path, "-m", whisper_model, "-f", str(wav), "-nt"], timeout=90.0
            )
        except OSError as exc:
            wav.unlink(missing_ok=True)
            return False, f"STT failed to start: {exc}"
        finally:
            wav.unlink(missing_ok=True)
        if timed_out:
            return False, "STT timed out while transcribing."
        if rc != 0:
            return False, f"STT failed (whisper exit {rc}): {out[-200:]}"
        text = " ".join(ln.strip() for ln in out.splitlines() if ln.strip()).strip()
        if not text:
            return False, "STT returned no text (nothing recognized)."
        return True, text
