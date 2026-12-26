#!/bin/sh
# Start llama-server with FRIDAY's configured local GGUF model (no apt/pkg calls).
# Usage: scripts/start-local-model.sh [model-name-or-path]
set -eu
ROOT="${FRIDAY_HOME:-$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)}"
cd "$ROOT" || exit 1
CMD=$(python - "${1:-}" <<'PY'
import shlex
import sys

from friday.config import load_config
from friday.gguf import llama_server_command, resolve_gguf
from friday.paths import Paths

paths = Paths.from_root()
cfg = load_config(paths)
requested = sys.argv[1] or cfg["providers"]["gguf"].get("model", "auto")
res = resolve_gguf(paths, requested, cfg["gguf"].get("mmproj", "auto"))
if not res.ok:
    sys.exit("No usable GGUF model: " + res.error)
cmd = llama_server_command(paths, cfg, res)
if "--threads" not in cmd and "-t" not in cmd:
    cmd += ["--threads", str(cfg["gguf"].get("threads", 2))]
print(shlex.join(cmd))
PY
)
echo "Starting local GGUF: $CMD"
exec sh -c "$CMD"
