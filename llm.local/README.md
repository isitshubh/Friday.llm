# llm.local — local GGUF models

Place local LLM files here. FRIDAY scans this folder on startup and from
Deps Check / Swap Model.

## Text model

- Any `.gguf` chat/instruct model, for example `qwen2.5-1.5b-instruct-q4_k_m.gguf`.
- Serve it with `llama-server` on `127.0.0.1:8080` (OpenAI-compatible `/v1`).

```sh
llama-server -m llm.local/qwen2.5-1.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 8080
```

## Vision projector (optional)

- Put a companion `mmproj-<name>.gguf` in this folder and add `--mmproj <file>`.
- Without a projector, GGUF text chat works but camera frames are refused.

## Notes

- Models here are never committed to version control (see `.gitignore`).
- Cloud providers (OpenAI, Claude, Qwen, Groq, Grok, DeepSeek) are configured
  in `data/config.json` and read API keys from environment variables.
