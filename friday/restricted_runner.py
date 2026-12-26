#!/usr/bin/env python3
"""Isolated child process for FRIDAY's restricted Python shell.

Started as:  python -I -S restricted_runner.py
Reads one JSON object from stdin: {"code", "workspace", "max_output", "max_steps"}
Writes one JSON object to stdout: {"ok", "stdout", "error", "truncated"}

Guards:
  * allowlisted imports only (no os/sys/subprocess/socket/pathlib/io/...)
  * no dunder attribute access, no getattr/eval/exec/compile/globals/...
  * open() only inside workspace/, no "+" or exotic modes
  * stdout size limit, line-step limit, parent-enforced timeout and rlimits
"""
from __future__ import annotations

import ast
import builtins
import io
import json
import os
import sys
import traceback
from pathlib import Path

ALLOWED_MODULES = {
    "math", "statistics", "json", "re", "datetime", "random", "collections", "itertools",
    "functools", "string", "textwrap", "hashlib", "base64", "csv", "decimal", "fractions",
    "unicodedata", "binascii", "heapq", "bisect",
}

BLOCKED_NAMES = {
    "eval", "exec", "compile", "input", "breakpoint", "help", "exit", "quit", "getattr",
    "setattr", "delattr", "globals", "locals", "vars", "dir", "__import__", "__builtins__",
    "__loader__", "__spec__", "__package__", "__file__", "__name__",
}

MAX_NODES = 4000
FILENAME = "<friday-python>"


class OutputLimitExceeded(Exception):
    pass


class StepLimitExceeded(Exception):
    pass


class BoundedOutput(io.TextIOBase):
    def __init__(self, limit: int):
        super().__init__()
        self.limit = max(1, int(limit))
        self.parts: list[str] = []
        self.size = 0
        self.truncated = False

    def writable(self) -> bool:  # pragma: no cover - io plumbing
        return True

    def write(self, s):  # type: ignore[override]
        if not isinstance(s, str):
            s = str(s)
        remaining = self.limit - self.size
        if len(s) > remaining:
            if remaining > 0:
                self.parts.append(s[:remaining])
                self.size += remaining
            self.truncated = True
            raise OutputLimitExceeded(f"output exceeded {self.limit} characters")
        self.parts.append(s)
        self.size += len(s)
        return len(s)

    def flush(self) -> None:
        return None

    def text(self) -> str:
        return "".join(self.parts)


def validate(tree: ast.AST) -> None:
    count = 0
    for node in ast.walk(tree):
        count += 1
        if count > MAX_NODES:
            raise PermissionError(f"code is too complex (more than {MAX_NODES} AST nodes)")
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_MODULES:
                    raise PermissionError(
                        f"import of '{alias.name}' is not allowed in the restricted Python shell"
                    )
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root not in ALLOWED_MODULES:
                raise PermissionError(
                    f"import from '{node.module or '.'}' is not allowed in the restricted Python shell"
                )
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise PermissionError(f"access to attribute '{node.attr}' is not allowed")
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_NAMES or node.id.startswith("__"):
                raise PermissionError(f"use of '{node.id}' is not allowed")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name.startswith("__"):
                raise PermissionError(f"defining '{node.name}' is not allowed")


def main() -> int:
    real_stdout = sys.stdout
    try:
        payload = json.loads(sys.stdin.read())
        code = str(payload.get("code", ""))
        workspace = Path(payload["workspace"]).resolve()
        max_output = int(payload.get("max_output", 2000))
        max_steps = int(payload.get("max_steps", 200000))
    except Exception as exc:  # pragma: no cover - protocol error
        real_stdout.write(json.dumps({"ok": False, "stdout": "", "error": f"runner protocol error: {exc}", "truncated": False}))
        return 0

    real_import = builtins.__import__
    real_open = builtins.open
    real_build_class = builtins.__build_class__

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name).split(".")[0]
        if level != 0 or root not in ALLOWED_MODULES:
            raise ImportError(f"module '{name}' is not allowed in the restricted Python shell")
        return real_import(name, globals, locals, fromlist, 0)

    def guarded_open(file, mode="r", *args, **kwargs):
        if not isinstance(file, (str, os.PathLike)):
            raise TypeError("open() expects a path inside workspace/")
        if not isinstance(mode, str):
            raise TypeError("mode must be a string")
        allowed_mode_chars = set("rwaxbt")
        if not mode or any(ch not in allowed_mode_chars for ch in mode) or "+" in mode or "b" in mode and "t" in mode:
            raise PermissionError(f"file mode '{mode}' is not allowed (use r, w, a or x, optionally with b)")
        base = workspace
        if isinstance(file, os.PathLike):
            file = os.fspath(file)
        candidate = Path(file)
        full = candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()
        if full != base and base not in full.parents:
            raise PermissionError(f"access outside workspace/ is not allowed: {file}")
        if full == base:
            raise IsADirectoryError(str(file))
        if any(ch not in allowed_mode_chars for ch in mode):
            raise PermissionError(f"file mode '{mode}' is not allowed")
        return real_open(full, mode, *args, **kwargs)

    safe_builtins = dict(builtins.__dict__)
    for blocked in ("eval", "exec", "compile", "input", "breakpoint", "help", "exit", "quit",
                    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir"):
        safe_builtins.pop(blocked, None)
    safe_builtins["__import__"] = safe_import
    safe_builtins["open"] = guarded_open
    safe_builtins["__build_class__"] = real_build_class

    out = BoundedOutput(max_output)
    state = {"steps": 0, "limit": max_steps}

    def tracer(frame, event, arg):
        if event == "call":
            return tracer if frame.f_code.co_filename == FILENAME else None
        if event == "line":
            state["steps"] += 1
            if state["steps"] > state["limit"]:
                raise StepLimitExceeded(
                    f"step limit exceeded ({state['limit']} lines) — possible infinite loop"
                )
            return tracer
        return tracer

    ok = True
    error = ""
    try:
        tree = ast.parse(code, FILENAME, "exec")
        validate(tree)
        env = {"__builtins__": safe_builtins, "__name__": "__friday__"}
        body = tree.body
        sys.stdout = out
        sys.settrace(tracer)
        if body and isinstance(body[-1], ast.Expr):
            if body[:-1]:
                prefix = ast.Module(body=body[:-1], type_ignores=[])
                ast.fix_missing_locations(prefix)
                exec(compile(prefix, FILENAME, "exec"), env)
            expr = ast.Expression(body=body[-1].value)
            ast.fix_missing_locations(expr)
            value = eval(compile(expr, FILENAME, "eval"), env)
            if value is not None:
                print(repr(value))
        else:
            exec(compile(tree, FILENAME, "exec"), env)
    except OutputLimitExceeded as exc:
        ok = False
        error = f"OutputLimit: {exc}"
    except StepLimitExceeded as exc:
        ok = False
        error = f"StepLimit: {exc}"
    except PermissionError as exc:
        ok = False
        error = f"PermissionError: {exc}"
    except SyntaxError as exc:
        ok = False
        error = f"SyntaxError: {exc.msg} (line {exc.lineno})"
    except BaseException as exc:  # noqa: BLE001 - user code can raise anything except SystemExit (blocked)
        ok = False
        frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == FILENAME]
        where = f" (line {frames[-1].lineno})" if frames else ""
        error = f"{type(exc).__name__}: {exc}{where}"
    finally:
        sys.settrace(None)
        sys.stdout = real_stdout

    truncated = out.truncated
    result = {"ok": ok and not truncated, "stdout": out.text()[:max_output], "error": error, "truncated": truncated}
    real_stdout.write(json.dumps(result, ensure_ascii=False))
    real_stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
