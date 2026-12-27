"""Local GGUF auto-start: Runtime.ensure_local_model launches/owns llama-server safely."""
from __future__ import annotations

import asyncio
import json
import socket
import sys
import time
from pathlib import Path

import httpx
import pytest

from friday.paths import Paths
from friday.runtime import Runtime

FAKE_SERVER = """#!{python}
import http.server, json, sys
host, port = "127.0.0.1", 8080
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--host" and i + 1 < len(args):
        host = args[i + 1]
    if a == "--port" and i + 1 < len(args):
        port = int(args[i + 1])

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.endswith("/models"):
            body = json.dumps({{"data": [{{"id": "fake-tiny"}}]}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            body = b'{{"status": "ok"}}'
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()
    def log_message(self, *args):
        pass

http.server.ThreadingHTTPServer((host, port), Handler).serve_forever()
"""


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def install_fake_server(tmp_path: Path, monkeypatch) -> Path:
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    script = bindir / "llama-server"
    script.write_text(FAKE_SERVER.format(python=sys.executable), encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))
    return bindir


def gguf_overrides(port: int, **gguf) -> dict:
    gg = {"server_bin": "llama-server", "host": "127.0.0.1", "port": port, "auto_start": True}
    gg.update(gguf)
    return {
        "active": {"provider": "gguf", "persona": "friday"},
        "providers": {"gguf": {"base_url": f"http://127.0.0.1:{port}/v1", "model": "auto"}},
        "gguf": gg,
        "low_ram": {"enabled": False},
    }


def make_paths_with_model(tmp_path: Path) -> Paths:
    paths = Paths.from_root(tmp_path / "proj")
    paths.ensure_dirs()
    (paths.llm_local / "tiny-test.gguf").write_bytes(b"GGUF" + b"\0" * 64)
    return paths


async def test_autostart_spawns_server_logs_and_stops_on_close(tmp_path, monkeypatch):
    install_fake_server(tmp_path, monkeypatch)
    paths = make_paths_with_model(tmp_path)
    port = free_port()

    rt = Runtime(root=paths.root, config_overrides=gguf_overrides(port))
    try:
        assert await rt.ensure_local_model(wait_seconds=8) is True
        assert rt._llama_proc is not None and rt._llama_proc.poll() is None
        assert rt._llama_error == ""
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"http://127.0.0.1:{port}/v1/models")
        assert resp.status_code == 200
        assert resp.json()["data"][0]["id"] == "fake-tiny"
        assert (paths.data_dir / "llama-server.log").exists()

        # Second call sees a healthy endpoint and does not spawn another process.
        proc = rt._llama_proc
        assert await rt.ensure_local_model(wait_seconds=2) is False
        assert rt._llama_proc is proc
    finally:
        await rt.aclose()
    assert proc.poll() is not None  # owned process was terminated on close


async def test_existing_endpoint_is_not_spawned_or_killed(tmp_path, monkeypatch):
    bindir = install_fake_server(tmp_path, monkeypatch)
    paths = make_paths_with_model(tmp_path)
    port = free_port()
    script = bindir / "llama-server"
    script.chmod(0o644)  # would fail if FRIDAY tried to run it

    rt = Runtime(root=paths.root, config_overrides=gguf_overrides(port))
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", port))
    listener.listen(1)
    try:
        assert await rt.ensure_local_model(wait_seconds=2) is False
        assert rt._llama_proc is None
        assert rt._llama_error == ""
    finally:
        await rt.aclose()
        listener.close()


async def test_autostart_can_be_disabled_and_skips_cloud_or_mock(tmp_path, monkeypatch):
    install_fake_server(tmp_path, monkeypatch)
    paths = make_paths_with_model(tmp_path)
    port = free_port()

    rt = Runtime(root=paths.root, config_overrides=gguf_overrides(port, auto_start=False))
    try:
        assert await rt.ensure_local_model(wait_seconds=2) is False
        assert rt._llama_proc is None
    finally:
        await rt.aclose()

    overrides = gguf_overrides(port)
    overrides["active"] = {"provider": "mock", "persona": "friday"}
    rt2 = Runtime(root=paths.root, config_overrides=overrides)
    try:
        assert await rt2.ensure_local_model(wait_seconds=2) is False
        assert rt2._llama_proc is None
    finally:
        await rt2.aclose()


async def test_missing_binary_and_missing_model_report_actionable_errors(tmp_path, monkeypatch):
    empty = tmp_path / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    paths = make_paths_with_model(tmp_path)
    port = free_port()

    rt = Runtime(root=paths.root, config_overrides=gguf_overrides(port))
    try:
        assert await rt.ensure_local_model(wait_seconds=2) is False
        assert "not on PATH" in rt._llama_error and "llama-server" in rt._llama_error
    finally:
        await rt.aclose()

    install_fake_server(tmp_path, monkeypatch)
    paths2 = Paths.from_root(tmp_path / "proj2")
    paths2.ensure_dirs()
    rt2 = Runtime(root=paths2.root, config_overrides=gguf_overrides(free_port()))
    try:
        assert await rt2.ensure_local_model(wait_seconds=2) is False
        assert "No .gguf model found" in rt2._llama_error
    finally:
        await rt2.aclose()


async def test_crashing_server_is_reported_with_log_hint(tmp_path, monkeypatch):
    bindir = tmp_path / "badbin"
    bindir.mkdir()
    bad = bindir / "llama-server"
    bad.write_text("#!/bin/sh\necho 'boom' >&2\nexit 7\n", encoding="utf-8")
    bad.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))
    paths = make_paths_with_model(tmp_path)
    port = free_port()

    rt = Runtime(root=paths.root, config_overrides=gguf_overrides(port))
    try:
        started = time.monotonic()
        assert await rt.ensure_local_model(wait_seconds=8) is False
        assert time.monotonic() - started < 6  # exits immediately, no long hang
        assert "exited during startup" in rt._llama_error and "code 7" in rt._llama_error
        assert "llama-server.log" in rt._llama_error
        assert rt._llama_proc is None
    finally:
        await rt.aclose()


def test_default_config_autostart_keys():
    from friday.config import DEFAULT_CONFIG

    g = DEFAULT_CONFIG["gguf"]
    assert g["auto_start"] is True
    assert g["threads"] == 2
