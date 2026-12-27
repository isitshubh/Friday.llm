# FRIDAY

A modular Python terminal assistant for **Termux (Android)** and **Linux Mint
(Debian)**. FRIDAY runs as a Textual TUI with SQLite persistence, a
hot-swappable multi-provider LLM router (local GGUF via `llama-server`,
OpenAI, Claude, Qwen, Groq, Grok, DeepSeek, plus an offline mock), a knowledge
base auto-indexed from `data.for.llm/`, a Permission Queue for sensitive
actions, a restricted Python sandbox, and optional voice/camera support.

## Quick start

```sh
pip install -r requirements.txt
python -m friday --check     # explicit Working / Not Working dependency lists
python -m friday             # launch the TUI
```

Platform-specific package instructions live in
[docs/env-termux.md](docs/env-termux.md) and
[docs/env-linux-mint.md](docs/env-linux-mint.md).

## Project layout

```
friday/                 Python package (backend + friday/ui/ TUI)
llm.local/              local GGUF models and mmproj projectors
data.for.llm/           knowledge base (auto-indexed, with generated/)
workspace/              sandbox where FRIDAY has full read/write/delete access
data/                   friday.sqlite, config.json, camera frames (managed)
docs/                   env-termux.md, env-linux-mint.md
tests/                  pytest + pytest-asyncio suite
```

The first launch creates `data/friday.sqlite` and `data/config.json`
automatically. Data is stored in SQLite on local storage.

## Using FRIDAY

**Fresh start:** every launch opens the big colored FRIDAY logo with four
options — `New Chat`, `History`, `Settings`, `Exit` (also keys `1`–`4`, arrow
keys, `Enter`, or mouse). `Settings` has three submenus:

- `LLM (LLM Settings)` — provider/model, persona, temperature, context window,
  max reply tokens, low-RAM mode
- `Default Model (LLM, API Model)` — choose Local LLM (GGUF via llama-server)
  or an API provider/model; edit the active model id
- `Theme` — any installed Textual color theme, applied instantly and saved

`History` lists saved SQLite sessions and restores the full conversation when
you pick one; `New Chat` starts a fresh session while keeping all old chats.
FRIDAY recalls relevant earlier sessions automatically and can search all past
chats on demand with the `history_search` tool.

Once in chat, the top bar shows live chips: `[Provider: model] [Persona: name]
[Voice: ON/OFF] [Cam: OK/--] [Deps: OK/WARN(n)/FAIL(n)]`. The action bar has
buttons for every action:

| Button | What it does |
| --- | --- |
| Swap Model | Pick a provider and model; hot-swaps without restarting the SQLite session |
| Swap Persona | `FRIDAY Standard`, `Coder`, or `Vision Watcher`; prompt updates immediately |
| Toggle Voice | Mute/unmute TTS output (STT still works) |
| Capture Cam | Captures a frame, caps it to `caps.max_image_px`, sends it for vision analysis |
| Scan Knowledge | Re-indexes new/modified files in `data.for.llm/` |
| Refresh Stats | Refreshes device/RAM/storage telemetry and applies low-RAM caps |
| Daily Brief | Regenerates the startup brief: recent memories, workspace pending items, newly indexed files |
| Open Workspace | Lists `workspace/` and opens it in a desktop file manager when available |
| Deps Check | Shows the full explicit Working / Not Working lists with reasons and fix hints |
| STT Listen | Captures speech-to-text into the prompt |
| Speak Last | Speaks the most recent FRIDAY reply |

Navigation: `Up/Down` or `Tab` move focus between the prompt, buttons, and
permission choices; `Enter` activates the focused button; the mouse works too.
The layout switches automatically between a wide side-by-side layout (>= 100
columns) and a stacked compact layout on narrow screens. While a permission
request is pending, Up/Down cycles the three choices and Enter confirms.

## Slash commands

`/help` lists them all. Highlights: `/home`, `/settings`, `/history`, `/new`,
`/model`, `/persona`, `/shell <cmd>`, `/python <code>`, `/search <query>`,
`/workspace [path]`, `/remember <text>`, `/open <url>`, `/download <url> [dest]`,
`/brief`, `/scan`, `/deps`, `/stats`, `/mute`, `/unmute`, `/speak`, `/listen`,
`/cam`, `/clear`, `/quit`.

## Models and providers

- **GGUF**: put `.gguf` files in `llm.local/`. FRIDAY serves them through
  `llama-server` on `http://127.0.0.1:8080/v1`. Two tiny local models are
  installed here: `Qwen2.5-0.5B-Instruct-Q2_K.gguf` (323 MB, default — good
  chat and history recall) and `SmolLM2-135M-Instruct-Q2_K.gguf` (85 MB, the
  ultra-small fallback). For very small models (`~0.5B` or less) FRIDAY
  automatically uses a compact system prompt so they stay coherent; override
  with `caps.compact_prompt` (`"auto"`, `true`, `false`). Tiny models also
  skip the tool-call protocol by default (they tend to invent tool output) —
  buttons and `/commands` still work, history recall is automatic, and you can
  opt in with `caps.compact_tools: true`. Vision needs a
  companion `mmproj-*.gguf` in `llm.local/` and `--mmproj` on the server
  command. FRIDAY auto-starts `llama-server` on launch when the active
  provider is GGUF and the endpoint is down (waits until the model is ready,
  logs to `data/llama-server.log`, and stops the server it started on exit).
  If the server dies mid-chat, the next message restarts it automatically and
  retries once. Set `gguf.auto_start: false` to manage the server yourself, or
  run `friday-model` (`scripts/start-local-model.sh [model.gguf]`) manually.
- **Cloud**: OpenAI, Claude (Anthropic), Qwen (DashScope), Groq, Grok (xAI),
  DeepSeek. Keys come from environment variables, e.g. `OPENAI_API_KEY`.
- **Mock**: set `FRIDAY_MOCK=1` (or `provider:mock` enabled) for an offline
  demo provider that emits tool calls and triggers the Permission Queue.

Hot-swap at any time from **Swap Model** or `/model <provider> [model]` —
SQLite history and the session stay intact.

## Permission Queue

Shell commands, edits/deletes outside `workspace/`, overwriting/deleting
existing knowledge, `curl`/`wget` downloads, and opening browser links are
never run silently. FRIDAY previews the exact command/path/URL, then offers:

- **Approve Once** — allow this call only
- **Always Allow for Session** — allow identical action+target until exit
- **Deny** — refuse the action

Every decision (including auto-denials in non-interactive mode) is recorded
in the `audit_log` table of `data/friday.sqlite`.

## Restricted Python shell

`/python` and the `python` tool run code in a subprocess sandbox with
allowlisted modules, workspace-only file access, CPU/memory limits, a timeout,
output caps and a step limit. Path escapes and blocked imports return clear
errors. See `friday/restricted_python.py` and `friday/restricted_runner.py`.

## Low-RAM safeguards

`caps` in `data/config.json` controls `context_window`, `max_image_px`,
`max_output_chars` (default 2000), `max_tool_steps`, and `llm_max_tokens`.
Images are downscaled (Pillow, or ffmpeg fallback) before being sent; tool,
file and shell output is truncated; low system RAM tightens caps automatically.

## CLI helpers

```sh
python -m friday --check          # dependency check
python -m friday --brief          # Daily Brief
python -m friday --scan           # rescan data.for.llm/
python -m friday --ask "hello"    # one-shot headless prompt (auto-denies approvals)
python -m friday --version
```

## Development

```sh
pip install -r requirements-dev.txt
pytest
```

See [AGENTS.md](AGENTS.md) for architecture, conventions and test strategy.
