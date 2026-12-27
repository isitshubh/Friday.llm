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
  llm.py mock_provider.py agent.py personas.py types.py gguf.py games.py
  restricted_python.py restricted_runner.py telemetry.py deps.py
  voice.py vision.py brief.py runtime.py web.py bots.py __main__.py
  ui/app.py ui/modals.py ui/ramchart.py ui/app.tcss
llm.local/              local GGUF models + mmproj
data.for.llm/           indexed knowledge (generated/ for AI-created notes)
workspace/              sandbox with full RW access
bots/classic/           on-demand classic bot JSON definitions
bots/automation/        scheduled automation bot JSON definitions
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
  run_shell, python, download, open_url, remember, web_search, web_fetch,
  bot_create/list/read/schedule/delete. Sensitive actions request permission
  first. Outputs are truncated to `caps.max_output_chars`. `WebClient` and
  `BotManager` are injected from Runtime.
- **Web** (`web.py`): `WebClient.search` POSTs to DuckDuckGo HTML
  (`https://html.duckduckgo.com/html/`, descriptive `FRIDAY/1.0` UA) and
  parses `result__a`/`result__snippet`, falling back to the Wikipedia API; empty
  results/HTTP errors raise `WebError` with status detail. `WebClient.fetch`
  accepts public `http(s)` URLs only (blocks loopback, private/link-local IPs,
  `.local`, credentials, non-http schemes), strips scripts/styles/noscript,
  returns title + capped text (`web.max_page_chars`, default 4000).
  `WebClient`/`http` clients accept injectable `httpx.MockTransport`.
- **Bots** (`bots.py`): `BotManager` stores one validated JSON file per bot
  under `bots/<classic|automation>/<slug>.json` (`slugify_bot_name` guarantees
  the file stays inside the folder; malformed files are ignored). `classic`
  bots hold `instructions`/`title`, run on demand. `automation` bots hold
  `schedule_minutes` (1..`MAX_SCHEDULE_MINUTES`, 0 = manual),
  `next_run_at`, `last_run_at`; `due()` returns automation bots whose
  `next_run_at` has passed, and `mark_ran()` sets `last_run_at` and advances
  `next_run_at`. `bot_schedule` rejects classic bots.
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
  retries the request. `build_system_prompt` injects `extra_system` (bot
  instructions) and `web_context` (live results). In compact mode an explicit
  "search the web for ..." request deterministically runs `web_search` once
  and injects the results so tiny models don't need to emit tool blocks.
  Web result URLs are added to citations as `[Source: https://...]`.
  Tool protocol: model emits `{"name": ..., "arguments": {...}}`; app runs it
  and sends back the user message `TOOL RESULT [name] ok=...:\n...`.
- **Runtime** (`runtime.py`): wires all services (including `WebClient` and
  `BotManager`); `Telemetry` refreshes device info and applies low-RAM caps to
  the live config. `ensure_local_model()` auto-starts `llama-server` for the
  active GGUF provider when the endpoint is down (`gguf.auto_start`,
  `gguf.threads`), waits for `/health` HTTP 200, logs to
  `data/llama-server.log`, and `aclose()` stops the server it owns.
  `restart_local_model()` stops the owned server (or matching external
  `llama-server` processes on the configured port via `/proc`), waits for the
  port to free, respawns the active GGUF, waits for health, and returns an
  actionable `(ok, message)`. TUI startup, model switches, `/restart`, `--ask`
  and `--check` use these hooks; headless commands stop the spawned server
  when done.
- **Deps** (`deps.py`): `check_dependencies` returns a `DepReport` with
  explicit `working` / `not_working` items, each with detail + fix hint.
  Required items are core only; everything else is optional.
- **Telemetry** (`telemetry.py`): `Telemetry.refresh()` refreshes full device
  info and applies low-RAM caps; `Telemetry.refresh_ram()` is a lightweight
  `/proc/meminfo` sample (`ram_used_mb`, `ram_used_percent`) used by the side
  panel RAM chart without re-applying caps.
- **Games** (`games.py`): 14 deterministic offline games vs AI with
  `GameInfo`/`GAME_INFOS`, aliases (`resolve_game_id`), `GameError`, base
  `BaseGame` + concrete classes, `format_game_list()`, and `GameManager`
  (`start`, `move`, `play_start`, `resign`, `reset`, stats). Reversi's
  `_settle()` runs consecutive AI turns (passing only when the AI has no legal
  move) until it is the player's turn or the board is done; Connect Four uses
  bounded minimax depth 3.
- **UI** (`ui/app.py`, `ui/modals.py`, `ui/ramchart.py`, `ui/app.tcss`):
  dark command-driven TUI using the custom `friday-dark` theme (`ui.theme`)
  with two screens. **Fresh Start** (`#fresh-screen`, always shown on launch
  and after `/new` or `/home`) starts a **new SQLite chat session** every time
  it opens (old chats remain available via `/history`), and centers a
  two-tone blocky `FRIDAY` wordmark (`fresh_wordmark_text(width, height)`,
  responsive down to `FRIDAY` on short/narrow terminals), shaded multi-line
  composer (`#fresh-composer`/`#fresh-prompt` is a `PromptArea(TextArea)`
  with `height: auto`, min 3 / max 8 rows), cyan left accent and
  `Ask anything...` placeholder (shortened on narrow screens), meta line
  (`Build · <model> Friday`), and workspace path/hints. **Active**
  (`#active-screen`, after the first message or when history resumes) shows
  `#conversation-header`, `#chat-log`, inline `#live-response`, runtime metrics
  (`#runtime-metrics`), composer (`#composer`/`#prompt` + `#composer-footer`).
  The prompt is multi-line: `Enter` submits (`PromptArea.Submitted`),
  `Shift+Enter`/`Ctrl+J` inserts a newline; it auto-grows with wrapped text.
  Theme `friday-dark` is true-black with sharp square borders (no `round`
  borders anywhere). On first transition to Active (never on Fresh Start) a
  compact startup digest logs `FRIDAY ready`, a Dependency Check summary
  (`Working (N) · Not Working (M)` → `/deps`), Daily Brief summary/details,
  and command hints. Full `/capabilities` (`format_capabilities_text`:
  numbered cyan features, amber "Not available ... reported in /deps",
  terracotta "Honest caveat:", purple "Important security note"), `/deps`
  (`deps_rich_text` Working/Not Working lists + fix hints) and `/brief` stay
  on demand. All long log blocks use `wrap_rich_text` to wrap at the chat
  log's scrollable width with hanging indents (no clipping, no ragged
  wraps). No option panels, menus,
  modals or action buttons exist; only the three Permission Queue buttons
  (`#perm-once`, `#perm-session`, `#perm-deny`) are present. Prefix
  autocomplete on both prompts (`COMMAND_SPECS`, `#fresh-suggestions`/
  `#cmd-suggestions`) lists matches for `/prefix` (compact wrapping list for
  broad prefixes like `/`), cycles/completes on Tab/Shift+Tab/arrows, and
  reports ambiguous prefixes inline; `Ctrl+P` logs `HELP_TEXT`, `Shift+Tab`
  logs personas/bots. The side panel (`#side-panel` with live `RamChart` above
  `#device-details`) is shown only on Active Conversation at >=
  `ui.compact_width` (default 100); Fresh Start is always full-width with no
  side panel/scroll, and narrower widths add `compact` to `#body` and hide the
  side panel. Layout updates on resize and adjusts wordmark, placeholder,
  header/status text to available width/height. Startup order = runtime/db →
  new session (if persisted session has messages) → knowledge rescan → deps
  check → Daily Brief → Fresh Start; welcome diagnostics log on first Active
  transition; `startup_done` becomes True for tests.
  Slash commands include `/new`, `/models`, `/model`, `/restart`, `/persona`,
  `/settings`, `/set`, `/theme`, `/history`, `/dir`/`/workspace`, `/shell`,
  `/python`, `/search`, `/remember`, `/open`, `/download`, `/web`, `/fetch`,
  `/games`, `/game`, `/move`, `/resign`, `/bots`, `/bot ...` (`new`/`run`/
  `schedule`/`delete`/`show`), `/brief`, `/scan`, `/deps`, `/stats`, voice
  commands (`/mute`, `/unmute`, `/speak`, `/listen`, `/cam`), `/capabilities`,
  `/home`, `/help`, `/commands`, `/quit`. `/bot run` executes a bot turn with
  its instructions as `extra_system`; due automation bots run from a throttled
  tick (`bots.auto_check_seconds`) while idle. Ctrl+Q quits, Ctrl+L clears the
  view only.
- **Runtime first launch** writes pristine `DEFAULT_CONFIG` to
  `data/config.json` (before env/overrides), creates `data/friday.sqlite`,
  and `Paths.ensure_dirs()` creates the required directories including
  `bots/classic/` and `bots/automation/`.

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
brief and deps report, web search/fetch parsing + fallback + URL safety,
bot CRUD/scheduling/tools/due runs, local model auto-start/switch/restart,
RAM telemetry/chart, the 14-game engine/manager, slash prefix autocomplete,
Fresh Start/Active screen transitions, and the TUI command-only layout in wide
(120x36), compact (50x24/40x24) and resized terminals including permission
buttons/keys and inline command outputs/settings hot-swaps.
