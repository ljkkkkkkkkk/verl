# DAPO LongText — Qwen3-8B-Base

DAPO training with LongText prompt on Qwen3-8B-Base using Megatron BF16 + vLLM FP8 rollout.

Key features over vanilla DAPO:
- **LongText prompt**: eliminates ~37% degenerate 1-token outputs from base model, median output length +78%
- **YaRN RoPE** (factor=1.5): extends effective context 32K → 49K
- **Accuracy-based dynamic pruning**: removes prompts with cumulative accuracy > 0.9 each epoch
- **Gradient explosion auto-detection**: saves checkpoint and exits on anomalous grad norm

## Requirements

- Python 3.12
- CUDA 12.9
- 4× GPU (tested on H20 140GB), at least 4× 80GB

## Quick Start

### 1. Clone

```bash
git clone https://github.com/ljkkkkkkkkk/verl.git
cd verl
```

### 2. Install environment

```bash
python3.12 -m venv venv
bash install.sh
```

This installs PyTorch 2.9+cu129, vLLM 0.11.2, Ray 2.53, TransformerEngine v2.10, and Megatron-LM (cloned to `/root/Megatron-LM`).

### 3. Download model (~16 GB)

```bash
bash models/Qwen3-8B-Base/download.sh
```

Downloads `Qwen/Qwen3-8B-Base` from ModelScope into `models/Qwen3-8B-Base/`.

### 4. Download datasets

```bash
bash data/dataset/deepscaler/download.sh
```

Downloads and generates:
- `data/dataset/deepscaler/dapo-math-17k-longtext.parquet` — training data with LongText prompt
- `data/dataset/deepscaler/aime24.parquet` — validation data

### 5. Run training

```bash
bash scripts/longtext/test.sh
```

Checkpoints are saved to `checkpoints/dapo-qwen3-8b_base-fp8_linear_kv_longtext-<timestamp>/`.

Logs are uploaded to [SwanLab](https://swanlab.cn) under project `dapo-longtext-8b`.

## Configuration

Key parameters in `scripts/longtext/test.sh`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `max_prompt_length` | 2048 | Max prompt tokens |
| `max_response_length` | 20480 | Max response tokens |
| `trainer.n_gpus_per_node` | 4 | GPUs per node |
| `rollout.n` | 16 | Rollout samples per prompt |
| `clip_ratio_low/high` | 0.2 / 0.28 | DAPO clip range |

## Directory Structure

```
verl/
├── install.sh                          # Environment setup script
├── models/
│   └── Qwen3-8B-Base/
│       └── download.sh                 # ModelScope download script
├── data/
│   └── dataset/deepscaler/
│       └── download.sh                 # Dataset download + generation script
├── scripts/
│   └── longtext/
│       └── test.sh                     # Main training script
└── recipe/dapo/                        # DAPO trainer implementation
```
