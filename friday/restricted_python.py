"""Parent-side driver for the restricted Python shell (subprocess + limits)."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from dataclasses import dataclass
from pathlib import Path

from .config import DEFAULT_CONFIG
from .paths import Paths

RUNNER_PATH = Path(__file__).with_name("restricted_runner.py")


@dataclass
class PyResult:
    ok: bool
    stdout: str = ""
    error: str = ""
    timed_out: bool = False
    truncated: bool = False

    def as_text(self) -> str:
        parts: list[str] = []
        if self.stdout:
            parts.append(self.stdout.rstrip("\n"))
        if self.error:
            parts.append(f"[error] {self.error}")
        if not parts:
            parts.append("(no output)")
        return "\n".join(parts)


def _limits_preexec(memory_mb: int, cpu_seconds: int):
    def apply() -> None:
        try:
            import resource

            mem = memory_mb * 1024 * 1024
            # RLIMIT_AS is intentionally not used: some Python builds (notably
            # under Termux/proot) map large virtual arenas at startup and hang
            # instead of failing when the address space is capped. RLIMIT_DATA
            # limits the heap without restricting virtual mappings.
            if memory_mb > 0:
                try:
                    resource.setrlimit(resource.RLIMIT_DATA, (mem, mem))
                except (ValueError, OSError):
                    pass
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
            except (ValueError, OSError):
                pass
            try:
                resource.setrlimit(resource.RLIMIT_FSIZE, (2 * 1024 * 1024, 2 * 1024 * 1024))
            except (ValueError, OSError):
                pass
        except ImportError:  # pragma: no cover - non-POSIX
            pass

    return apply


async def run_restricted_python(code: str, paths: Paths, cfg: dict) -> PyResult:
    rcfg = {**DEFAULT_CONFIG["restricted_python"], **cfg.get("restricted_python", {})}
    max_code = int(rcfg["max_code_chars"])
    max_output = int(rcfg["max_output_chars"])
    timeout = float(rcfg["timeout"])
    max_steps = int(rcfg["max_steps"])
    memory_mb = int(rcfg["max_memory_mb"])

    code = (code or "").rstrip()
    if not code.strip():
        return PyResult(False, error="empty code")
    if len(code) > max_code:
        return PyResult(False, error=f"code too long ({len(code)} chars > {max_code} limit)")

    paths.workspace.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"code": code, "workspace": str(paths.workspace), "max_output": max_output, "max_steps": max_steps}
    )
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(paths.workspace),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-S",
            str(RUNNER_PATH),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(paths.workspace),
            env=env,
            start_new_session=True,
            preexec_fn=_limits_preexec(memory_mb, max(1, int(timeout) + 1)),
        )
    except OSError as exc:
        return PyResult(False, error=f"could not start restricted Python process: {exc}")

    try:
        out, err = await asyncio.wait_for(proc.communicate(payload.encode("utf-8")), timeout=timeout)
    except asyncio.TimeoutError:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        try:
            await proc.wait()
        except Exception:
            pass
        return PyResult(
            False,
            error=f"Timed out after {timeout:g}s (possible infinite loop) — process killed.",
            timed_out=True,
        )

    text = out.decode("utf-8", errors="replace").strip()
    err_text = err.decode("utf-8", errors="replace").strip()
    if not text:
        detail = err_text[-400:] if err_text else f"runner exited with code {proc.returncode}"
        return PyResult(False, error=f"restricted Python shell failed: {detail}")
    try:
        data = json.loads(text)
        return PyResult(
            ok=bool(data.get("ok")),
            stdout=str(data.get("stdout", ""))[:max_output],
            error=str(data.get("error", "")),
            truncated=bool(data.get("truncated")),
        )
    except ValueError:
        return PyResult(False, error=f"invalid runner output: {text[-300:]}")
