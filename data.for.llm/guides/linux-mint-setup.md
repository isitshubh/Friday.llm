# Linux Mint Setup Checklist

FRIDAY runs on Python 3.10+ with Textual and httpx. Everything below the core
section is optional and never blocks text chat.

## Core packages

```sh
sudo apt update
sudo apt install python3 python3-venv python3-pip sqlite3
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Optional: local GGUF models

```sh
sudo apt install build-essential cmake git
# build llama.cpp (llama-server) and put it on PATH
mkdir -p llm.local && cp your-model.gguf llm.local/
```

## Optional: voice

```sh
sudo apt install espeak-ng          # TTS
sudo apt install alsa-utils         # arecord for STT
# install whisper.cpp and set voice.whisper_bin / voice.whisper_model
```

## Optional: camera and image capping

```sh
sudo apt install fswebcam ffmpeg
pip install pillow                  # preferred image resizer
```

## Optional: desktop conveniences

```sh
sudo apt install xdg-utils          # lets "Open Workspace" open the folder
```
