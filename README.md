# FRIDAY

A modular Python terminal assistant for **Termux (Android)** and **Linux Mint
(Debian)**. FRIDAY runs as a clean, dark Textual TUI with SQLite persistence, a
hot-swappable multi-provider LLM router (local GGUF via `llama-server`,
OpenAI, Claude, Qwen, Groq, Grok, DeepSeek, plus an offline mock), live web
search + page fetch, a knowledge base auto-indexed from `data.for.llm/`,
reusable classic/scheduled bots in `bots/`, a Permission Queue for sensitive
actions, a restricted Python sandbox, and optional voice/camera support.

## Quick start

```sh
pip install -r requirements.txt
python -m friday --check     # explicit Working / Not Working dependency lists
python -m friday             # launch the TUI
```

On this device the `friday` shortcut starts the same TUI without arguments.
Platform-specific package instructions live in
[docs/env-termux.md](docs/env-termux.md) and
[docs/env-linux-mint.md](docs/env-linux-mint.md).

## Project layout

```
friday/                 Python package (backend + friday/ui/ TUI)
llm.local/              local GGUF models and mmproj projectors
data.for.llm/           knowledge base (auto-indexed, with generated/)
workspace/              sandbox where FRIDAY has full read/write/delete access
bots/                   reusable bots: classic/ (on demand) and automation/ (scheduled)
data/                   friday.sqlite, config.json, camera frames (managed)
docs/                   env-termux.md, env-linux-mint.md
scripts/                start-local-model.sh (llama-server launcher)
tests/                  pytest + pytest-asyncio suite
```

The first launch creates `data/friday.sqlite`, `data/config.json` and the
`bots/classic/`, `bots/automation/` folders automatically. Data is stored in
SQLite on local storage.

## Using FRIDAY

The TUI has two dark, command-driven screens:

- **Fresh Start** — always shown on launch, and after `/new` or `/home`:
  a centered two-tone blocky `FRIDAY` wordmark, a shaded multi-line prompt
  box (minimum 3 lines, auto-grows up to 8 lines) with a cyan left accent
  and `Ask anything...` placeholder, model metadata, workspace path + branch,
  and shortcuts. Every time Fresh Start opens it begins a **new chat session**
  (old chats stay in SQLite for `/history`), and the side panel is hidden so
  Fresh Start has no side scroll and uses the full width.
- **Active Conversation** — shown once a message is sent or a chat is resumed:
  a slim `FRIDAY Termux assistant build` header, the scrollable chat log
  (a compact startup digest + Daily Brief on first entry; full `/capabilities`,
  `/deps` and `/brief` stay on demand so the screen stays clean), an inline
  live-response area, runtime metrics (`Build · <model> · elapsed · tok/s`),
  the auto-growing prompt composer, and the `Build · <model> Friday` footer.

Everything is a slash command — there are no option panels, menus or action
buttons in chat. The only buttons are the three Permission Queue choices when
an action needs approval. Startup still runs history → knowledge rescan →
dependency check (explicit **Working** / **Not Working** lists with reasons
and fix hints) → Daily Brief → live telemetry; optional failures are reported
and never abort the app.

The prompt box is multi-line: `Enter` submits, `Shift+Enter` adds a newline,
and the box grows with wrapped text (3–8 lines). Wordmark, placeholders,
status/hints and panel text adjust automatically to terminal width and
height; borders are sharp, square, true-black terminal style (no rounded
corners).

**Slash autocomplete**: type `/` in either prompt to list every command;
typing a prefix narrows it (e.g. `/he` → `/help`). `Tab`/`Shift+Tab` or
`Up`/`Down` cycle matches, `Enter` runs an exact/unique-prefix command, and an
ambiguous prefix explains the matching commands inline. `Ctrl+P` lists all
commands in chat, `Shift+Tab` prints available personas and bots.

On the Active Conversation screen at least `ui.compact_width` (default 100)
columns wide, a side panel appears with a **live RAM usage chart box** (bar +
sparkline sampled from `/proc/meminfo` on every tick) and a device/services
summary (OS, RAM, storage, provider/model, persona, voice, camera, caps, DB,
knowledge, workspace, models, bots, queue). Below 100 columns the side panel
is hidden and the chat uses the full width (Fresh Start never shows the side
panel). The layout toggles automatically when the terminal is resized.

`Ctrl+Q` quits, `Ctrl+L` clears the chat view (SQLite history is kept).

### Slash commands

`/help` lists every command and `/capabilities` states what really works on
this device in a compact list. All options are inline command output, and
long output wraps cleanly to the terminal width with hanging indents. The
detailed `/deps` Working / Not Working lists and `/brief` tasks are on demand
rather than auto-dumped at startup.

| Area | Commands |
| --- | --- |
| Chat & history | `/new`, `/history [n\|session_id]`, `/clear` |
| Models & server | `/models [filename\|stem\|auto]`, `/model [provider] [model]`, `/restart`, `/persona [name]` |
| Settings | `/settings`, `/set <key> <value>`, `/theme [name]` |
| Workspace & files | `/dir [subpath]`, `/workspace [path]`, `/shell <cmd>`, `/python <code>`, `/remember <text>`, `/open <url>`, `/download <url> [dest]` |
| Knowledge & web | `/search <query>`, `/scan`, `/brief`, `/deps`, `/stats`, `/web <query>`, `/fetch <url>` |
| Games vs AI | `/games`, `/game [id] [move]`, `/move <move>`, `/resign` |
| Bots | `/bots [classic\|automation]`, `/bot show <name>`, `/bot new <classic\|automation> <name> [every <minutes>] :: <instructions>`, `/bot run <name> [task]`, `/bot schedule <name> <minutes>`, `/bot delete <name>` |
| Voice & camera | `/mute`, `/unmute`, `/speak`, `/listen`, `/cam` |
| Session | `/capabilities`, `/new`, `/home` (both start a new chat on Fresh Start), `/help`, `/commands`, `/quit` |

`/set` keys: `temperature`, `context`, `max_tokens`, `low_ram`, `theme`,
`compact_prompt`, `compact_tools`. Settings, theme, model and persona changes
are saved to `data/config.json` and apply immediately in the same session.

Ask naturally in chat too — FRIDAY can call workspace, knowledge, web, bot,
shell and Python tools; sensitive actions enter the Permission Queue.

## Games vs AI

`/games` lists 14 built-in, offline, deterministic games that need no LLM
tokens: Tic-Tac-Toe, Connect Four, Reversi/Othello, Nim, Take 21, Rock Paper
Scissors, Mastermind, Hangman, Wordle, Number Guess, Word Scramble, Dice Duel
(Pig), Blackjack, and Math Duel. Start with `/game <id> [move]`, play with
`/move <move>` (or inline `/game <id> <move>`), check the active board with
`/game`, and forfeit with `/resign`. Boards, errors and win/loss records are
printed inline in chat; `/new` resets the active game.

## Models and providers

- **GGUF**: put `.gguf` files in `llm.local/`. FRIDAY serves them through
  `llama-server` on `http://127.0.0.1:8080/v1`. Two tiny local models are
  installed here: `Qwen2.5-0.5B-Instruct-Q2_K.gguf` (323 MB, default) and
  `SmolLM2-135M-Instruct-Q2_K.gguf` (85 MB, ultra-small fallback).
- **`/models`** lists every `*.gguf` in `llm.local/` (marking the active one).
  `/models <filename|stem|auto>` hot-swaps the local GGUF model during chat:
  it updates `providers.gguf.model`, restarts `llama-server` with the new
  model, and keeps the SQLite session/history intact.
- **`/restart`** stops FRIDAY's owned `llama-server` (or a matching external
  `llama-server` on the configured port), waits for the port to free, starts
  the active model again and waits until healthy. If it fails you get concrete
  advice (`/deps`, `/models`, `data/llama-server.log`).
- FRIDAY auto-starts `llama-server` on launch when the active provider is GGUF
  and the endpoint is down (waits until the model is ready, logs to
  `data/llama-server.log`, stops the server it started on exit). If the server
  dies mid-chat, the next message restarts it automatically and retries once.
  Set `gguf.auto_start: false` to manage the server yourself, or run
  `friday-model` (`scripts/start-local-model.sh [model.gguf]`) manually.
- For very small models (`~0.5B` or less) FRIDAY automatically uses a compact
  system prompt (`caps.compact_prompt: "auto"`). Tiny models also skip the
  tool-call protocol by default because they tend to invent tool output —
  slash commands, history recall and explicit "search the web for ..."
  requests still work. Opt in with `caps.compact_tools: true`.
- Vision needs a companion `mmproj-*.gguf` in `llm.local/` and `--mmproj` on
  the server command.
- **Cloud**: OpenAI, Claude (Anthropic), Qwen (DashScope), Groq, Grok (xAI),
  DeepSeek. Keys come from environment variables, e.g. `OPENAI_API_KEY`.
- **Mock**: set `FRIDAY_MOCK=1` (or `provider:mock` enabled) for an offline
  demo provider that emits tool calls and triggers the Permission Queue.

Hot-swap any provider with `/model <provider> [model]`; the SQLite history and
session stay intact.

## Live web search

FRIDAY can search the live web from chat (`web_search` tool, or a natural
"search the web for ..." request) and via commands:

- `/web <query>` — search DuckDuckGo HTML (POST `html.duckduckgo.com/html/`)
  with a Wikipedia API fallback. Returns titles, URLs and snippets. FRIDAY
  sends a descriptive `FRIDAY/1.0` User-Agent (generic browser strings get
  HTTP 429 from Wikipedia's API).
- `/fetch <url>` — download a public web page and extract readable text
  (scripts/styles stripped, capped at `web.max_page_chars`, default 4000).

Only public `http(s)` URLs are fetched: loopback, private/link-local IPs,
`.local` hosts and embedded credentials are refused. Results are injected
into the model context and cited as `[Source: https://...]`. Configure with
`web.enabled`, `web.timeout`, `web.max_results`, `web.max_page_chars`.

## Bots (`bots/`)

Two bot kinds, stored as one validated JSON file per bot under `bots/`:

- **classic** (`bots/classic/<slug>.json`) — on-demand persona/role prompt
  executed with `/bot run <name> [task]` or the `bot_*` tools.
- **automation** (`bots/automation/<slug>.json`) — scheduled recurring tasks.
  `/bot new automation ticker every 30 :: <instructions>` creates one with
  `schedule_minutes` (default 60), `next_run_at`, `last_run_at`. While the TUI
  is open, due bots run automatically every `bots.auto_check_seconds` (15s)
  when FRIDAY is idle, and are rescheduled. `/bot schedule <name> 0` makes an
  automation bot manual; its saved output/instructions live in its JSON file.

`/bot run` output appears inline in chat tagged `[bot:<name>]` or
`[automation:<name>]`.

## Permission Queue

Shell commands, edits/deletes outside `workspace/`, overwriting/deleting
existing knowledge, `curl`/`wget` downloads, and opening browser links are
never run silently. FRIDAY previews the exact command/path/URL, then offers:

- **Approve Once** — allow this call only
- **Always Allow for Session** — allow identical action+target until exit
- **Deny** — refuse the action

While a request is pending the prompt is disabled and focus moves to the
choices: `Up/Down` cycle and `Enter` confirms (or click a button). Every
decision (including auto-denials in non-interactive mode) is recorded in the
`audit_log` table of `data/friday.sqlite`.

## Restricted Python shell

`/python` and the `python` tool run code in a subprocess sandbox with
allowlisted modules, workspace-only file access, CPU/memory limits, a timeout,
output caps and a step limit. Path escapes and blocked imports return clear
errors. See `friday/restricted_python.py` and `friday/restricted_runner.py`.

## Low-RAM safeguards

`caps` in `data/config.json` controls `context_window`, `max_image_px`,
`max_output_chars` (default 2000), `max_history_messages`, `max_tool_steps`,
`llm_max_tokens` and `temperature`. Images are downscaled (Pillow, or ffmpeg
fallback) before being sent; tool, file and shell output is truncated; low
system RAM tightens caps automatically. The side-panel RAM chart samples
`/proc/meminfo` lightly and does not re-apply low-RAM caps.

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
