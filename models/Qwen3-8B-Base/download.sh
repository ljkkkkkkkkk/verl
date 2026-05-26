#!/usr/bin/env bash
# Download Qwen3-8B-Base from ModelScope
# Usage: bash models/Qwen3-8B-Base/download.sh
#
# Downloads ~16 GB of model weights into this directory.

set -e

DEST="$(cd "$(dirname "$0")" && pwd)"

pip install modelscope -q

python3 - <<PYEOF
import os
from modelscope import snapshot_download

dest = "$DEST"
print(f"Downloading Qwen3-8B-Base to {dest} ...")
snapshot_download(
    model_id="Qwen/Qwen3-8B-Base",
    local_dir=dest,
)
print(f"Done. Model saved to {dest}")
PYEOF
