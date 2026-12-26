"""Shared pytest fixtures for FRIDAY tests.

Every test gets an isolated project root under ``tmp_path`` and a clean
environment so no test reads real API keys, real models or the real database.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from friday.config import DEFAULT_CONFIG, deep_merge
from friday.paths import Paths

API_ENV_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "DASHSCOPE_API_KEY",
    "GROQ_API_KEY",
    "XAI_API_KEY",
    "DEEPSEEK_API_KEY",
)
FRIDAY_ENV_VARS = (
    "FRIDAY_HOME",
    "FRIDAY_PROVIDER",
    "FRIDAY_MODEL",
    "FRIDAY_PERSONA",
    "FRIDAY_MOCK",
    "FRIDAY_MUTED",
    "FRIDAY_LOW_RAM",
    "TERMUX_VERSION",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in API_ENV_VARS + FRIDAY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def paths(tmp_path: Path) -> Paths:
    p = Paths.from_root(tmp_path / "proj")
    p.ensure_dirs()
    return p


@pytest.fixture
def cfg() -> dict:
    c = deep_merge(DEFAULT_CONFIG, {})
    c["active"]["provider"] = "mock"
    c["active"]["persona"] = "friday"
    c["_mock_delay"] = 0.0
    c["deps"]["endpoint_timeout"] = 0.05
    c["llm"]["connect_timeout"] = 0.05
    c["llm"]["read_timeout"] = 1.0
    c["llm"]["local_read_timeout"] = 1.0
    c["shell"]["timeout"] = 5
    c["shell"]["download_timeout"] = 5
    c["voice"]["tts_rate"] = 1.0
    return c


@pytest.fixture
def seeded(paths: Paths) -> Paths:
    (paths.data_for_llm / "notes").mkdir(parents=True, exist_ok=True)
    (paths.data_for_llm / "notes" / "robotics.md").write_text(
        "# Robotics\n\nHobby servos use a 50 Hz PWM signal. Calibrate center pulse first.\n\n"
        "## Odometry\n\nLog wheel encoder ticks every second and compare against the IMU.\n",
        encoding="utf-8",
    )
    (paths.data_for_llm / "generated").mkdir(exist_ok=True)
    (paths.workspace / "README.md").write_text("# Workspace\nScratch area.\n", encoding="utf-8")
    (paths.workspace / "todo.md").write_text(
        "# TODO\n\n- [ ] charge the battery\n- [ ] calibrate the servo\njust a normal line\n",
        encoding="utf-8",
    )
    return paths
