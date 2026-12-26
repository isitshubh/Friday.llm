# Running Local LLMs on a Phone

Notes collected while setting up FRIDAY on Termux and Linux Mint.

## GGUF format

GGUF is the single-file format used by llama.cpp. A quantized 1–4 B parameter
model at Q4_K_M is the usual sweet spot for phones with 6–8 GB of RAM.

- Put model files in `llm.local/`, for example `qwen2.5-1.5b-instruct-q4_k_m.gguf`.
- FRIDAY scans `llm.local/` at startup and every dependency check.
- Serve the model with `llama-server -m <model>.gguf --port 8080`.

## Vision projectors

Multimodal GGUFs need a companion `mmproj-*.gguf` projector. Put it next to
the model in `llm.local/` and start `llama-server` with `--mmproj <file>`.
Without a projector, GGUF text chat still works, but camera frames are rejected.

## Low-RAM safeguards

- Keep a small context window (`caps.context_window`) on phones.
- Downscale camera images to `caps.max_image_px` before sending them.
- Keep `data/friday.sqlite` on internal storage, not on `/sdcard`.
- Truncate tool output to `caps.max_output_chars` characters.
