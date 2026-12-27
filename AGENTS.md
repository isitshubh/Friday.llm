# AGENTS.md — FRIDAY

Guidance for contributors and coding agents working on FRIDAY.

## Project objective

FRIDAY is a modular Python terminal assistant for Termux (Android) and Linux
Mint (Debian), built as a Textual TUI on top of a clean backend package. It
must remain usable on low-RAM phones: optional capabilities degrade gracefully
and are reported explicitly at startup, never aborting the app.

## Layout (keep these paths stable)

```
friday/                 package
  paths.py config.py db.py knowledge.py permissions.py tools.py
  llm.py mock_provider.py agent.py personas.py types.py gguf.py
  restricted_python.py restricted_runner.py telemetry.py deps.py
  voice.py vision.py brief.py runtime.py __main__.py
  ui/app.py ui/modals.py ui/app.tcss
llm.local/              local GGUF models + mmproj
data.for.llm/           indexed knowledge (generated/ for AI-created notes)
workspace/              sandbox with full RW access
data/                   runtime state: friday.sqlite, config.json, camera/
docs/env-termux.md      Termux-specific system deps
docs/env-linux-mint.md  Linux Mint/Debian system deps
scripts/                start-local-model.sh (llama-server launcher)
tests/                  pytest suite
```

Never commit model files, API keys, or the SQLite database.

## Architecture

- **Paths / config**: `Paths.from_root(root)` resolves the project root
  (`FRIDAY_HOME` or cwd when it contains `friday/`). `load_config` deep-merges
  `DEFAULT_CONFIG` with `data/config.json` and env overrides
  (`FRIDAY_PROVIDER`, `FRIDAY_MODEL`, `FRIDAY_PERSONA`, `FRIDAY_MOCK`,
  `FRIDAY_MUTED`, `FRIDAY_LOW_RAM`). Runtime keys start with `_` and are
  stripped by `save_config`.
- **Database** (`db.py`): SQLite with WAL, foreign keys and FTS5. Tables:
  `meta`, `messages`, `memories`, `knowledge_files`, `knowledge_chunks`,
  `knowledge_fts`, `audit_log`. A session id is persisted in `meta`.
- **Knowledge** (`knowledge.py`): walks `data.for.llm/` for text files, chunks
  with headings/overlap, stores in SQLite + FTS5, detects new/modified/deleted
  files by mtime+size. AI-created files go through `KnowledgeBase.save`
  (rel path under `data.for.llm/`, default `generated/`). Citations are always
  `[Source: data.for.llm/<rel>]`.
- **Permissions** (`permissions.py`): FIFO queue of requests with asyncio
  futures. `queue.request(action, target, preview, risk, detail)` awaits a
  decision; the UI or CLI calls `queue.resolve(id, "once"|"session"|"deny")`.
  Decisions are appended to `audit_log`. `auto_deny=True` is used by headless
  CLI commands. `Always Allow for Session` keys on `(action, target)`.
- **Tools** (`tools.py`): `ToolBox.execute(name, args)` dispatches
  workspace_*, knowledge_search/save, history_search, file_write/delete,
  run_shell, python, download, open_url, remember. Sensitive actions request
  permission first. Outputs are truncated to `caps.max_output_chars`.
- **Router** (`llm.py`): OpenAI-compatible providers (OpenAI, Qwen, Groq,
  Grok, DeepSeek, llama-server) and Anthropic (`/messages`, SSE
  `text_delta`). `mock` delegates to `mock_provider.mock_stream`. Missing API
  keys, non-vision models with images, timeouts and GGUF mmproj requirements
  raise `ProviderError` with actionable text.
- **Agent** (`agent.py`): builds the system prompt from persona + tool help +
  retrieved knowledge + long-term memories + cross-session history recall
  (`Database.search_messages` / `search_memories`), persists user/assistant
  messages and episodic memories, fits the conversation into a char budget
  derived from `caps.context_window`, streams tokens, executes fenced
  ```` ```tool ```` JSON blocks up to `caps.max_tool_steps`, appends
  `[Source: ...]` citations. `use_compact_prompt` switches tiny local GGUF
  models (`caps.compact_prompt: "auto"`) to a short prompt without heavy
  retrieval and disables the tool protocol unless `caps.compact_tools` is
  true (tiny models confabulate tool results). On a GGUF ConnectError the
  agent calls its `ensure_local` hook (Runtime.ensure_local_model) once and
  retries the request.
  Tool protocol: model emits `{"name": ..., "arguments": {...}}`; app runs it
  and sends back the user message `TOOL RESULT [name] ok=...:\n...`.
- **Runtime** (`runtime.py`): wires all services; `Telemetry` refreshes device
  info and applies low-RAM caps to the live config. `ensure_local_model()`
  auto-starts `llama-server` for the active GGUF provider when the endpoint is
  down (`gguf.auto_start`, `gguf.threads`), waits for `/health` HTTP 200,
  logs to `data/llama-server.log`, and `aclose()` stops the server it owns.
  TUI startup, `--ask` and `--check` call it; headless commands stop the
  spawned server when done.
- **Deps** (`deps.py`): `check_dependencies` returns a `DepReport` with
  explicit `working` / `not_working` items, each with detail + fix hint.
  Required items are core only; everything else is optional.
- **UI** (`ui/app.py`, `ui/modals.py`, `ui/app.tcss`): first launch (controlled
  by `ui.show_home`, default `True`) shows `HomeScreen` with a big colored
  FRIDAY logo and `New Chat`, `History`, `Settings`, `Exit`; `Settings` has
  `LLM (LLM Settings)`, `Default Model (LLM, API Model)` and `Theme` (persisted
  in `ui.theme`). `HistoryScreen` resumes saved sessions;
  `Runtime.set_session` hot-swaps the active session across all services.
  Startup order = history → knowledge rescan → deps
  check → log Working/Not Working → Daily Brief → refresh status/device →
  focus prompt. `startup_done` becomes True for tests. Layout auto-selects
  wide (>= `ui.compact_width`, default 100 cols) vs compact (2 columns below
  66, 3 columns at 66–99); the action grid uses 4 columns at 100–115, 6 at
  116–189 and 11 at 190+. Ctrl+Q quits, Ctrl+L clears the view. Permission
  pending disables the prompt, shows the preview panel, focuses the
  permission buttons; compact hides the empty panel. Modals add the compact
  dialog class on narrow screens.
- **Runtime first launch** writes pristine `DEFAULT_CONFIG` to
  `data/config.json` (before env/overrides) and creates `data/friday.sqlite`.

## Conventions

- Python 3.10+ compatible, `from __future__ import annotations`, type hints,
  dataclasses for value objects. No third-party deps beyond `textual` and
  `httpx` in core code; Pillow is optional.
- Do not abort startup on optional dependency failures; report them.
- All user-visible failures must be actionable (what failed + how to fix).
- Keep Termux and Linux Mint specifics in docs and runtime detection
  (`is_termux()` checks `TERMUX_VERSION` or a `PREFIX` containing
  `com.termux`), never hardcode apt/pkg calls in core logic.
- Tests use `pytest` + `pytest-asyncio` (`asyncio_mode = "auto"`),
  `httpx.MockTransport` for provider tests, and Textual's `App.run_test`
  pilot for UI tests. Use `FRIDAY_MOCK=1` / `config_overrides` so tests never
  hit real networks or need API keys. Point `FRIDAY_HOME` or `root=` at a
  tmp_path so tests never touch the real `data/`, `workspace/` or indexes.

## Test checklist before finishing

```sh
python -m pytest
python -m friday --check
python -m friday --scan
python -m friday --brief
```

Cover: db + FTS search, knowledge rescan/save/delete/citations, permission
approve/deny/session + audit rows, restricted python (allowlist, workspace
escape, timeout/step limit), router request shapes for OpenAI/Anthropic/GGUF
plus SSE streaming, mock agent loop with a tool approval round trip, daily
brief and deps report, and the TUI in both wide (120x36) and compact
(50x24) sizes including permission buttons and modal hot-swaps.
