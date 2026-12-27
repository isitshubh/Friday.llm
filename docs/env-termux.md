# FRIDAY on Termux (Android)

FRIDAY separates the **core** (text chat, SQLite, knowledge indexing, cloud
providers, TUI) from **optional capabilities** (voice, camera, local GGUF).
Termux needs different packages than Linux Mint, so install only the section
you need. Every missing optional item is listed under "Not Working" in the
startup dependency check and never blocks text chat.

## 1. Core (required)

```sh
pkg update && pkg upgrade
pkg install python sqlite
pip install -r requirements.txt
python -m friday --check        # explicit Working / Not Working lists
python -m friday                # launch the TUI
```

Keep the project in Termux home (`~`) or another internal-storage path, not
`/sdcard` or `/storage/emulated/0`: FRIDAY flags slow/shared storage in the
dependency check and SQLite becomes unreliable there.

## 2. Optional: local GGUF models (llama.cpp)

```sh
pkg install cmake clang git
# build llama.cpp (llama-server) or download a Termux-compatible release
mkdir -p llm.local
cp ~/storage/downloads/model-q4_k_m.gguf llm.local/
```

- Prefer small quantized models on phones: `Qwen2.5-0.5B-Instruct-Q2_K.gguf`
  (323 MB) for usable chat, or `SmolLM2-135M-Instruct-Q2_K.gguf` (85 MB) when
  RAM is extremely tight. FRIDAY auto-shortens the system prompt for these.
- FRIDAY auto-starts `llama-server` on launch (waits for `/health`; log in
  `data/llama-server.log`, stops it on exit; disable with
  `gguf.auto_start: false`). Manual fallback: `friday-model` (uses
  `scripts/start-local-model.sh` and `data/config.json`), or directly
  `llama-server -m llm.local/<model>.gguf -c 2048 --threads 2 --host 127.0.0.1 --port 8080`.
- Keep `libggml-cpu-*.so` beside `llama-server`; if you get
  `no backends are loaded`, run it with `LD_LIBRARY_PATH=<folder-with-libggml>`,
  not `GGML_BACKEND_PATH=<dir>` (that variable wants a single `.so` file).
- For vision, put a companion `mmproj-<name>.gguf` in `llm.local/` and add
  `--mmproj llm.local/mmproj-<name>.gguf`; without it GGUF text chat still
  works but camera frames are refused.
- If Android kills the server in the background, acquire `termux-wake-lock`
  (or disable battery optimization for Termux).

## 3. Optional: voice

Termux voice uses the **Termux:API** app (install from F-Droid) plus:

```sh
pkg install termux-api
pkg install espeak-ng            # optional local TTS fallback
```

- TTS: `termux-tts-speak` (Android system voices).
- STT: `termux-speech-to-text` (Android speech recognition).
- If the Termux:API app is missing, the commands exist but fail at runtime;
  FRIDAY reports the failure and continues.

Alternative STT with whisper.cpp is possible but not recommended on low-RAM
phones; prefer Android speech recognition or a cloud provider.

## 4. Optional: camera and image capping

```sh
pkg install termux-api ffmpeg libjpeg-turbo zlib
pip install pillow
```

- Capture uses `termux-camera-photo` (needs the Termux:API app and camera
  permission); `ffmpeg` is an alternative capture/resize fallback.
- Frames are saved to `data/camera/` and capped to `caps.max_image_px` before
  any vision request. Without Pillow or ffmpeg, FRIDAY refuses to send an
  uncapped image.

## 5. Cloud provider keys

Set keys in `~/.profile` or `~/.bashrc` (Termux does not inherit desktop env):

| Provider | Variable | Default model |
| --- | --- | --- |
| OpenAI | `OPENAI_API_KEY` | `gpt-4o-mini` |
| Claude (Anthropic) | `ANTHROPIC_API_KEY` | `claude-sonnet-4-20250514` |
| Qwen (DashScope) | `DASHSCOPE_API_KEY` | `qwen-plus` |
| Groq | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |
| Grok (xAI) | `XAI_API_KEY` | `grok-3-mini` |
| DeepSeek | `DEEPSEEK_API_KEY` | `deepseek-chat` |

```sh
echo 'export OPENAI_API_KEY=sk-...' >> ~/.profile
. ~/.profile
```

Unset keys are optional Not Working items; swap to any configured provider
with **Swap Model** or `/model <provider>`.

## 6. Termux quirks

- `llama-server` and voice tools need `termux-wake-lock` for long sessions.
- Android may restrict background subprocesses; keep Termux in the foreground
  while FRIDAY is running.
- Run `python -m friday --check` for the Working / Not Working lists with a
  reason and fix hint per item.
- Low-RAM phones: FRIDAY automatically reduces context and image caps; tune
  `caps.*` in `data/config.json` if needed.
