# FRIDAY on Linux Mint (Debian/Ubuntu)

FRIDAY separates the **core** (text chat, SQLite, knowledge indexing, cloud
providers, TUI) from **optional capabilities** (voice, camera, local GGUF).
Missing optional packages show up under "Not Working" in the startup
dependency check and never block text chat or the API features.

## 1. Core (required)

```sh
sudo apt update
sudo apt install python3 python3-venv python3-pip sqlite3
```

`sqlite3` from your Python build must include FTS5 (the Linux Mint/Debian
packages do; verify with `python3 -c "import sqlite3; c=sqlite3.connect(':memory:'); c.execute('create virtual table t using fts5(x)')"`).

```sh
cd friday
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m friday --check        # explicit Working / Not Working lists
python -m friday                # launch the TUI
```

## 2. Optional: local GGUF models (llama.cpp)

```sh
sudo apt install build-essential cmake git libcurl4-openssl-dev libgomp1
# build llama.cpp (llama-server) and put it on PATH, or unzip a prebuilt
# release keeping llama-server and its libggml-*.so libraries in the SAME folder
mkdir -p llm.local
# tiny tested models (Q2_K):
#   Qwen2.5-0.5B-Instruct-Q2_K.gguf  (323 MB, default)
#   SmolLM2-135M-Instruct-Q2_K.gguf  (85 MB, ultra-small fallback)
cp /path/to/model.gguf llm.local/
```

- FRIDAY auto-starts `llama-server` on launch (waits for `/health`; log in
  `data/llama-server.log`, stops the server on exit; disable with
  `gguf.auto_start: false`). You can also run `friday-model` or directly
  `llama-server -m llm.local/<model>.gguf --host 127.0.0.1 --port 8080`.
- Inside the TUI: `/models` lists `llm.local/*.gguf`, `/models <name>` picks a
  model and restarts the server in-place (same chat), and `/restart` restarts
  the local server process. No option panels/buttons — everything is a slash
  command.
- If `llama-server` reports `no backends are loaded`, keep `libggml-cpu-*.so`
  beside the `llama-server` binary (or set `LD_LIBRARY_PATH` to that folder);
  `GGML_BACKEND_PATH` expects a single `.so`, not a directory.
- For vision, also place a companion `mmproj-<name>.gguf` in `llm.local/` and add `--mmproj llm.local/mmproj-<name>.gguf`.
- FRIDAY detects model and projector files in `llm.local/`, validates them
  before GGUF requests, and reports the endpoint under `gguf-endpoint` with a
  fix hint until `llama-server` is reachable.

## 3. Optional: voice

**TTS** (output):

```sh
sudo apt install espeak-ng            # or spd-say (speech-dispatcher)
```

**STT** (input) with whisper.cpp + ALSA:

```sh
sudo apt install alsa-utils          # provides arecord
# install whisper.cpp (whisper-cli) and download a ggml whisper model,
# then set in data/config.json:
#   "voice": {"whisper_bin": "whisper-cli", "whisper_model": "/path/ggml-base.en.bin"}
```

Without these, "STT Listen" and TTS report a clear Not Working reason; the
rest of FRIDAY keeps working. Mute/unmute only affects TTS output.

## 4. Optional: camera and image capping

```sh
sudo apt install fswebcam ffmpeg
pip install pillow                   # preferred capper; ffmpeg is the fallback
```

Captured frames are saved to `data/camera/` and capped to
`caps.max_image_px` before any vision request.

## 5. Optional: desktop

```sh
sudo apt install xdg-utils           # "Open Workspace" uses xdg-open
```

## 6. Cloud provider keys

Keys are read from environment variables (set them in your shell profile):

| Provider | Variable | Default model |
| --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | `gpt-4o-mini` |
| Claude (Anthropic) | `ANTHROPIC_API_KEY` | `claude-sonnet-4-20250514` |
| Qwen (DashScope) | `DASHSCOPE_API_KEY` | `qwen-plus` |
| Groq | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |
| Grok (xAI) | `XAI_API_KEY` | `grok-3-mini` |
| DeepSeek | `DEEPSEEK_API_KEY` | `deepseek-chat` |

Each unset key appears as its own optional Not Working item. Any number of
providers can be missing at once; swap to whichever one has a key with
`/model <provider>` (or `/model <provider> <model>`), or list them with
`/model`.

## 7. Live web, bots and workspace

- **Live web** needs outbound HTTPS to `html.duckduckgo.com` and
  `en.wikipedia.org` (fallback), plus any page you `/fetch`. No extra package.
  Use `/web <query>` and `/fetch <url>`; `web.*` in `data/config.json` caps
  results/timeouts/page size. Only public `http(s)` URLs are allowed.
- **Bots** live in `bots/classic/` (on-demand) and `bots/automation/`
  (scheduled). Create/run from chat: `/bots`, `/bot new classic helper :: ...`,
  `/bot new automation ticker every 30 :: ...`, `/bot run ticker`,
  `/bot schedule ticker 0`, `/bot delete ticker`. Automation bots run while the
  TUI is open; schedule intervals are in minutes.
- **Workspace control**: `workspace/` is FRIDAY's own full read/write/delete
  directory. `/dir` shows its absolute path and contents; `/workspace <path>`
  lists a subpath; `workspace_*` tools and `/shell` (after permission) work
  there.
- **UI layout**: true-black terminal theme (`friday-dark`) with sharp square
  borders (no rounded edges) and a centered **Fresh Start** screen (blocky
  `FRIDAY` wordmark + multi-line prompt box that starts at 3 lines and
  auto-grows up to 8; Enter submits, Shift+Enter adds a newline) and an
  **Active Conversation** screen (compact startup digest, live response, metrics,
  composer). Fresh Start always starts a new chat and has no side panel;
  old chats remain under `/history`. No option buttons/panels or menus —
  everything is a slash command, with prefix autocomplete (`/he` → `/help`,
  Tab cycles/completes). On Active Conversation at >= 100 columns a side panel
  shows a live RAM chart plus device/service details; narrower screens hide
  it. Text/layout adjust automatically to terminal width and height; long
  `/capabilities`, `/deps` and `/brief` output wraps cleanly with hanging
  indents while startup stays a short digest.
- **Games vs AI**: `/games` lists 14 offline games (Tic-Tac-Toe, Connect Four,
  Reversi, Nim, Take 21, Rock Paper Scissors, Mastermind, Hangman, Wordle,
  Number Guess, Word Scramble, Dice Duel, Blackjack, Math Duel); start with
  `/game <id> [move]`, play `/move <move>`, forfeit `/resign`.

## Startup dependency check

`python -m friday --check` and every launch print explicit **Working** /
**Not Working** lists with a reason and fix hint per item. Core items
(Python, SQLite+FTS5, Textual, httpx, the project directories, local storage,
DB) are required; voice, camera, local GGUF, cloud provider keys and image
resizing are optional and never abort the app.

## Troubleshooting

- Run `python -m friday --check` for the explicit Working / Not Working lists
  with a reason and fix hint for each item.
- `llama-server` unreachable: confirm it is running and `providers.gguf.base_url`
  ends with `/v1`.
- Slow or remote storage: keep `data/friday.sqlite` on internal storage.
- Low-RAM machines: FRIDAY automatically tightens context and image caps when
  system RAM is small; tune `caps.*` in `data/config.json`.
