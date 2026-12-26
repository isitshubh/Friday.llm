"""Restricted Python sandbox tests (allowlist, workspace guard, limits)."""
from __future__ import annotations

import sys

import pytest

from friday.paths import Paths
from friday.restricted_python import run_restricted_python


@pytest.fixture
def cfg():
    from friday.config import DEFAULT_CONFIG, deep_merge

    return deep_merge(
        DEFAULT_CONFIG,
        {"restricted_python": {"timeout": 3.0, "max_steps": 50000, "max_output_chars": 300}},
    )


async def test_basic_math_and_stdout(paths: Paths, cfg):
    r = await run_restricted_python("import math\nprint(math.sqrt(144))\n2 + 3", paths, cfg)
    assert r.ok, r.error
    assert "12.0" in r.stdout
    assert "5" in r.stdout
    assert r.error == ""


async def test_allowlisted_modules(paths: Paths, cfg):
    code = (
        "import json, re, datetime, random, statistics, collections, itertools, string\n"
        "import hashlib, base64, csv, decimal, statistics\n"
        "from math import factorial\n"
        "print(json.dumps({'fact': factorial(5), 'match': bool(re.match('a', 'abc'))}))\n"
    )
    r = await run_restricted_python(code, paths, cfg)
    assert r.ok, r.error
    assert '"fact": 120' in r.stdout
    assert '"match": true' in r.stdout


async def test_file_access_inside_workspace_only(paths: Paths, cfg):
    (paths.workspace / "data.txt").write_text("inside-workspace", encoding="utf-8")
    code = (
        "with open('data.txt') as f:\n"
        "    print(f.read())\n"
        "with open('out.txt', 'w') as f:\n"
        "    f.write('created in sandbox')\n"
        "with open('out.txt') as f:\n"
        "    print(f.read())\n"
    )
    r = await run_restricted_python(code, paths, cfg)
    assert r.ok, r.error
    assert "inside-workspace" in r.stdout
    assert "created in sandbox" in r.stdout
    assert (paths.workspace / "out.txt").read_text() == "created in sandbox"


@pytest.mark.parametrize(
    "code",
    [
        "import os\nprint(os.listdir('.'))",
        "from os import path",
        "import sys",
        "import subprocess",
        "import pathlib",
        "import socket",
        "import importlib",
        "import shutil",
    ],
)
async def test_blocked_imports(paths: Paths, cfg, code):
    r = await run_restricted_python(code, paths, cfg)
    assert not r.ok
    assert "not allowed" in r.error


@pytest.mark.parametrize(
    "code",
    [
        "open('/etc/passwd').read()",
        "open('/etc/passwd')",
        "open('../secret.txt', 'w').write('x')",
        "open('../../escape.txt', 'w').write('x')",
        "open('a/../../escape.txt', 'w').write('x')",
    ],
)
async def test_open_outside_workspace_blocked(paths: Paths, cfg, code):
    sibling = paths.root / "secret.txt"
    sibling.write_text("do not touch", encoding="utf-8")
    r = await run_restricted_python(code, paths, cfg)
    assert not r.ok
    assert "outside workspace" in r.error or "not allowed" in r.error
    assert sibling.read_text() == "do not touch"
    assert not (paths.root.parent / "escape.txt").exists()


async def test_open_bad_modes_blocked(paths: Paths, cfg):
    (paths.workspace / "x.txt").write_text("ok", encoding="utf-8")
    for code in (
        "open('x.txt', 'r+')",
        "open('x.txt', 'w+')",
        "open('x.txt', 'rb+')",
        "open('x.txt', 'rt')",  # text is allowed; this should actually work
    ):
        r = await run_restricted_python(code, paths, cfg)
        if code.endswith("'rt')"):
            assert r.ok, r.error
        else:
            assert not r.ok
            assert "mode" in r.error.lower() or "not allowed" in r.error


@pytest.mark.parametrize(
    "code",
    [
        "eval('1+1')",
        "exec('print(1)')",
        "compile('1', '<x>', 'eval')",
        "getattr(1, 'real')",
        "__import__('os')",
        "().__class__",
        "().__class__.__bases__",
        "print.__globals__",
        "globals()",
        "locals()",
        "vars()",
        "dir()",
        "input()",
        "breakpoint()",
        "exit()",
        "quit()",
        "help()",
    ],
)
async def test_escape_primitives_blocked(paths: Paths, cfg, code):
    r = await run_restricted_python(code, paths, cfg)
    assert not r.ok
    assert r.error


async def test_dunder_tricks_cannot_reach_os(paths: Paths, cfg):
    code = "x = (1).__class__\nprint(x)"
    r = await run_restricted_python(code, paths, cfg)
    assert not r.ok and "not allowed" in r.error

    code = "def __evil():\n    return 1\n"
    r = await run_restricted_python(code, paths, cfg)
    assert not r.ok and "not allowed" in r.error


async def test_syntax_error_is_reported(paths: Paths, cfg):
    r = await run_restricted_python("def broken(:\n  pass", paths, cfg)
    assert not r.ok
    assert "SyntaxError" in r.error


async def test_runtime_exception_includes_line(paths: Paths, cfg):
    r = await run_restricted_python("x = 1\ny = x / 0\n", paths, cfg)
    assert not r.ok
    assert "ZeroDivisionError" in r.error
    assert "line 2" in r.error
    assert r.error.count("<friday-python>") == 0


async def test_step_limit_stops_infinite_loop(paths: Paths, cfg):
    r = await run_restricted_python("while True:\n    pass\n", paths, cfg)
    assert not r.ok
    assert "StepLimit" in r.error or "step limit" in r.error
    assert r.timed_out is False


async def test_timeout_kills_runaway_code(paths: Paths, cfg):
    cfg["restricted_python"]["timeout"] = 0.4
    cfg["restricted_python"]["max_steps"] = 10_000_000
    r = await run_restricted_python("while True:\n    pass\n", paths, cfg)
    assert not r.ok
    assert r.timed_out is True
    assert "timed out" in r.error.lower()


async def test_output_is_capped(paths: Paths, cfg):
    r = await run_restricted_python("for i in range(1000):\n    print('abcdefghij')\n", paths, cfg)
    assert not r.ok
    assert r.truncated is True
    assert "OutputLimit" in r.error or "output exceeded" in r.error
    assert len(r.stdout) <= cfg["restricted_python"]["max_output_chars"]


async def test_print_returns_capped_partial_output(paths: Paths, cfg):
    # OutputLimitExceeded interrupts the print mid-line; partial output is preserved
    r = await run_restricted_python("print('x' * 1000)", paths, cfg)
    assert not r.ok and r.truncated
    assert len(r.stdout) <= 300
    assert r.stdout.startswith("xxx")


async def test_step_limit_is_per_code_line_not_per_expression(paths: Paths, cfg):
    cfg["restricted_python"]["max_steps"] = 2000
    r = await run_restricted_python("total = sum(range(100))\nprint(total)\n", paths, cfg)
    assert r.ok, r.error
    assert "4950" in r.stdout


async def test_large_code_and_complexity_rejected(paths: Paths, cfg):
    code = "x = 0\n" + "x += 1\n" * 5000
    r = await run_restricted_python(code, paths, cfg)
    assert not r.ok
    assert "too complex" in r.error or "too long" in r.error or "step limit" in r.error


async def test_empty_code(paths: Paths, cfg):
    r = await run_restricted_python("", paths, cfg)
    assert not r.ok and "empty" in r.error.lower()
    r = await run_restricted_python("   \n  ", paths, cfg)
    assert not r.ok and "empty" in r.error.lower()


async def test_runner_runs_isolated_without_site(paths: Paths, cfg):
    # -I -S means site-packages is unavailable, so third-party modules cannot leak in
    r = await run_restricted_python("import textual", paths, cfg)
    assert not r.ok and "not allowed" in r.error
    # A non-allowlisted module that exists in the stdlib is blocked too
    r = await run_restricted_python("import ctypes", paths, cfg)
    assert not r.ok and "not allowed" in r.error


def test_pyresult_as_text():
    from friday.restricted_python import PyResult

    ok = PyResult(True, "hello", "", False, False)
    assert ok.as_text() == "hello"
    empty = PyResult(True, "", "", False, False)
    assert "(no output)" in empty.as_text()
    bad = PyResult(False, "partial", "PermissionError: nope", False, False)
    text = bad.as_text()
    assert "PermissionError: nope" in text and "partial" in text
    assert text.splitlines()[0] == "partial"
    timed = PyResult(False, "", "timed out", True, False)
    assert "timed out" in timed.as_text()
