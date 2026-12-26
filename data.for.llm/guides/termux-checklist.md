# Termux Checklist (Android)

Text chat, SQLite and cloud APIs work with only the Python packages. Audio,
camera and local GGUF support are optional add-ons.

## Core packages

```sh
pkg update && pkg upgrade
pkg install python sqlite
pip install -r requirements.txt
```

## Optional: local GGUF models

```sh
pkg install cmake clang git
# build or download llama.cpp, then place llama-server on PATH
mkdir -p llm.local && cp your-model.gguf llm.local/
```

## Optional: voice

```sh
pkg install termux-api
# also install the Termux:API app from F-Droid
pkg install espeak-ng     # optional TTS backend
```

## Optional: camera and image capping

```sh
pkg install termux-api ffmpeg libjpeg-turbo zlib
pip install pillow
# install the Termux:API app and grant camera permission
```

## Notes

- Keep the project in Termux home (`~`) or internal storage, not `/sdcard`.
- `termux-camera-photo`, `termux-speech-to-text` and `termux-tts-speak` need
  the Termux:API app; without it they fail at runtime and show in the
  Not Working dependency list.
