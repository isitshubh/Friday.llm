"""Configuration defaults, loading, saving and low-RAM caps for FRIDAY."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from .paths import Paths

# Order used by the provider / model hot-swap menu.
PROVIDER_ORDER: list[str] = ["gguf", "openai", "claude", "qwen", "groq", "grok", "deepseek"]
PROVIDER_NAMES: dict[str, str] = {
    "gguf": "GGUF",
    "openai": "OpenAI",
    "claude": "Claude",
    "qwen": "Qwen",
    "groq": "Groq",
    "grok": "Grok",
    "deepseek": "DeepSeek",
    "mock": "Mock",
}

DEFAULT_CONFIG: dict[str, Any] = {
    "active": {"provider": "gguf", "persona": "friday"},
    # llama-server launch details (the client endpoint lives in providers.gguf)
    "gguf": {
        "server_bin": "llama-server",
        "host": "127.0.0.1",
        "port": 8080,
        "threads": 2,
        "auto_start": True,  # launch llama-server automatically when the endpoint is down
        "gpu_layers": 0,
        "mmproj": "auto",  # "auto" | "none" | filename inside llm.local/
        "extra_args": [],
    },
    "providers": {
        "gguf": {
            "label": "GGUF (local llama-server)",
            "kind": "openai",
            "base_url": "http://127.0.0.1:8080/v1",
            "model": "auto",
            "api_key_env": "",
            "models": [],
            "vision": "projector",
            "default_model": "auto",
        },
        "openai": {
            "label": "OpenAI",
            "kind": "openai",
            "base_url": "https://api.openai.com/v1",
            "model": "gpt-4o-mini",
            "api_key_env": "OPENAI_API_KEY",
            "models": ["gpt-4o-mini", "gpt-4o"],
            "vision": True,
            "default_model": "gpt-4o-mini",
        },
        "claude": {
            "label": "Claude",
            "kind": "anthropic",
            "base_url": "https://api.anthropic.com/v1",
            "model": "claude-3-5-sonnet-latest",
            "api_key_env": "ANTHROPIC_API_KEY",
            "models": ["claude-3-5-sonnet-latest", "claude-3-5-haiku-latest"],
            "vision": True,
            "default_model": "claude-3-5-sonnet-latest",
        },
        "qwen": {
            "label": "Qwen",
            "kind": "openai",
            "base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            "model": "qwen-plus",
            "api_key_env": "DASHSCOPE_API_KEY",
            "models": ["qwen-plus", "qwen-turbo", "qwen-vl-plus"],
            "vision": True,
            "default_model": "qwen-plus",
        },
        "groq": {
            "label": "Groq",
            "kind": "openai",
            "base_url": "https://api.groq.com/openai/v1",
            "model": "llama-3.3-70b-versatile",
            "api_key_env": "GROQ_API_KEY",
            "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
            "vision": False,
            "default_model": "llama-3.3-70b-versatile",
        },
        "grok": {
            "label": "Grok (xAI)",
            "kind": "openai",
            "base_url": "https://api.x.ai/v1",
            "model": "grok-3-mini",
            "api_key_env": "XAI_API_KEY",
            "models": ["grok-3-mini", "grok-2-vision-1212"],
            "vision": True,
            "default_model": "grok-3-mini",
        },
        "deepseek": {
            "label": "DeepSeek",
            "kind": "openai",
            "base_url": "https://api.deepseek.com/v1",
            "model": "deepseek-chat",
            "api_key_env": "DEEPSEEK_API_KEY",
            "models": ["deepseek-chat", "deepseek-reasoner"],
            "vision": False,
            "default_model": "deepseek-chat",
        },
        # Offline demo provider: only offered when FRIDAY_MOCK=1 (or already active).
        "mock": {
            "label": "Mock (offline demo)",
            "kind": "mock",
            "base_url": "",
            "model": "mock-1",
            "api_key_env": "",
            "models": ["mock-1"],
            "vision": True,
            "default_model": "mock-1",
        },
    },
    "caps": {
        "context_window": 4096,
        "max_image_px": 768,
        "max_output_chars": 2000,
        "max_history_messages": 12,
        "max_tool_steps": 4,
        "llm_max_tokens": 600,
        "temperature": 0.4,
        "compact_prompt": "auto",  # "auto" | true | false — short prompt for tiny local GGUF models
        "compact_tools": False,  # tiny models confabulate tool output; enable only if you need it
    },
    "low_ram": {
        "enabled": "auto",  # "auto" | true | false
        "ram_threshold_mb": 4096,
        "context_window": 2048,
        "max_image_px": 512,
        "llm_max_tokens": 400,
        "max_output_chars": 1500,
    },
    "llm": {"connect_timeout": 5.0, "read_timeout": 90.0, "local_read_timeout": 240.0},
    "deps": {"endpoint_timeout": 1.5},
    "voice": {
        "muted": False,
        "stt_seconds": 5,
        "tts_rate": 1.0,
        "tts_max_chars": 400,
        "whisper_bin": "",
        "whisper_model": "",
    },
    "camera": {
        "device": "/dev/video0",
        "termux_camera_id": 0,
        "resolution": "640x480",
    },
    "shell": {"timeout": 20, "download_timeout": 60},
    "restricted_python": {
        "timeout": 5.0,
        "max_output_chars": 2000,
        "max_steps": 200000,
        "max_memory_mb": 512,
        "max_code_chars": 20000,
    },
    "brief": {"memory_hours": 24, "memory_limit": 5},
    "web": {
        "enabled": True,
        "timeout": 10.0,
        "max_results": 5,
        "max_page_chars": 4000,
    },
    "bots": {
        "auto_check_seconds": 15.0,
        "max_output_chars": 2000,
    },
    "ui": {
        "compact_width": 100,  # wide layout (side panel + live RAM chart) at >= this width
        "log_max_lines": 500,
        "show_home": True,  # show the colored FRIDAY logo banner on launch (no menu/buttons)
        "theme": "friday-dark",
    },
}


def deep_merge(base: Any, override: Any) -> Any:
    """Recursively merge ``override`` into a copy of ``base``."""
    if not isinstance(base, dict) or not isinstance(override, dict):
        return copy.deepcopy(override)
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def deep_merge_inplace(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_merge_inplace(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _strip_runtime(value: Any) -> Any:
    """Remove runtime-only keys (leading underscore) before persisting."""
    if isinstance(value, dict):
        return {k: _strip_runtime(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, list):
        return [_strip_runtime(v) for v in value]
    return value


def mock_enabled(cfg: dict) -> bool:
    return os.environ.get("FRIDAY_MOCK") == "1" or cfg.get("active", {}).get("provider") == "mock"


def load_config(paths: Paths, apply_env: bool = True) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    error = None
    if paths.config_path.exists():
        try:
            raw = json.loads(paths.config_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg = deep_merge(cfg, raw)
            else:
                error = "config.json is not a JSON object; using defaults"
        except (OSError, ValueError) as exc:
            error = f"could not read config.json ({exc}); using defaults"
    if error:
        cfg["_config_error"] = error
    if apply_env:
        provider = os.environ.get("FRIDAY_PROVIDER", "").strip().lower()
        if provider and provider in cfg["providers"]:
            cfg["active"]["provider"] = provider
        model = os.environ.get("FRIDAY_MODEL", "").strip()
        if model and cfg["active"]["provider"] in cfg["providers"]:
            cfg["providers"][cfg["active"]["provider"]]["model"] = model
        persona = os.environ.get("FRIDAY_PERSONA", "").strip().lower()
        if persona:
            cfg["active"]["persona"] = persona
        if os.environ.get("FRIDAY_MOCK") == "1":
            cfg["active"]["provider"] = "mock"
        if os.environ.get("FRIDAY_MUTED") == "1":
            cfg["voice"]["muted"] = True
    return cfg


def save_config(cfg: dict, paths: Paths) -> None:
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_strip_runtime(cfg), indent=2, ensure_ascii=False) + "\n"
    tmp = paths.config_path.with_suffix(".json.tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, paths.config_path)


def apply_low_ram(cfg: dict, total_ram_mb: float | None) -> bool:
    """Clamp context/image/output caps on small machines. Returns True if active."""
    low = cfg.get("low_ram", {})
    mode = low.get("enabled", "auto")
    force = os.environ.get("FRIDAY_LOW_RAM") == "1"
    threshold = float(low.get("ram_threshold_mb", 4096))
    active = force or mode is True or (
        mode == "auto" and total_ram_mb is not None and total_ram_mb < threshold
    )
    caps = cfg["caps"]
    if active:
        caps["context_window"] = min(int(caps["context_window"]), int(low.get("context_window", 2048)))
        caps["max_image_px"] = min(int(caps["max_image_px"]), int(low.get("max_image_px", 512)))
        caps["llm_max_tokens"] = min(int(caps["llm_max_tokens"]), int(low.get("llm_max_tokens", 400)))
        caps["max_output_chars"] = min(
            int(caps["max_output_chars"]), int(low.get("max_output_chars", 1500))
        )
    cfg["_low_ram_active"] = bool(active)
    return bool(active)


def active_provider(cfg: dict) -> str:
    return str(cfg.get("active", {}).get("provider", "gguf"))


def active_persona(cfg: dict) -> str:
    return str(cfg.get("active", {}).get("persona", "friday"))
