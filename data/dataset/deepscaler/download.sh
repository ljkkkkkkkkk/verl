#!/usr/bin/env bash
# Download and prepare all required datasets
# Usage: bash data/dataset/deepscaler/download.sh
#
# Downloads:
#   - dapo-math-17k-longtext.parquet  (train, longtext prompt format)
#   - aime24.parquet                  (validation)

set -e

DEST="$(cd "$(dirname "$0")" && pwd)"

pip install modelscope pandas pyarrow -q

python3 - <<'PYEOF'
import os
import json
import pandas as pd
from modelscope import MsDataset

dest = os.path.dirname(os.path.abspath(__file__))

LONGTEXT_PROMPT = (
    "{problem}\n\n"
    "Let us solve this problem with detailed, careful reasoning. "
    "We will break the problem into clear steps, show all calculations explicitly, "
    "explain the motivation behind each step, verify the answer at the end, "
    "and output the final answer within \\boxed{{}}.\n\n"
    "## Solution\n\n"
    "Step 1 \u2014 Understanding the problem and identifying key information:"
)

# ── 1. dapo-math-17k-longtext.parquet ──────────────────────────────────────
print("Downloading DAPO-Math-17k from ModelScope...")
ds = MsDataset.load("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
rows = []
for item in ds:
    problem = item["problem"]
    prompt = LONGTEXT_PROMPT.format(problem=problem)
    rows.append({
        "prompt": [{"role": "user", "content": prompt}],
        "data_source": item.get("data_source", "dapo-math-17k"),
        "reward_model": item.get("reward_model", {"style": "rule", "ground_truth": item.get("answer", "")}),
    })
df = pd.DataFrame(rows)
out = os.path.join(dest, "dapo-math-17k-longtext.parquet")
df.to_parquet(out, index=False)
print(f"  Saved {len(df)} rows -> {out}")

# ── 2. aime24.parquet ──────────────────────────────────────────────────────
print("Downloading AIME-2024 from ModelScope...")
ds_aime = MsDataset.load("BytedTsinghua-SIA/AIME-2024", split="train")
aime_rows = list(ds_aime)
df_aime = pd.DataFrame(aime_rows)
aime_out = os.path.join(dest, "aime24.parquet")
df_aime.to_parquet(aime_out, index=False)
print(f"  Saved {len(df_aime)} rows -> {aime_out}")

print("\nAll datasets ready.")
PYEOF
