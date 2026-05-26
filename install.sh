#!/usr/bin/env bash
# install.sh — Set up the environment for running verl longtext training
#
# Prerequisites:
#   - Python 3.12
#   - CUDA 12.9
#   - A virtual environment already created at $VENV (default: ./venv)
#
# Usage:
#   python3.12 -m venv venv
#   bash install.sh
#   # or with a custom venv path:
#   VENV=/path/to/venv bash install.sh

set -e

VENV="${VENV:-$(pwd)/venv}"
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

echo "==> Using venv: $VENV"
source "$VENV/bin/activate"

pip install --upgrade pip setuptools wheel

# ── 1. PyTorch 2.9 + CUDA 12.9 ────────────────────────────────────────────
echo "==> Installing PyTorch 2.9.0+cu129..."
pip install torch==2.9.0+cu129 torchvision==0.24.0+cu129 torchaudio==2.9.0+cu129 \
    --index-url https://download.pytorch.org/whl/cu129

# ── 2. vLLM 0.11.2 ────────────────────────────────────────────────────────
echo "==> Installing vLLM 0.11.2..."
pip install vllm==0.11.2

# ── 3. Core dependencies ───────────────────────────────────────────────────
echo "==> Installing core dependencies..."
pip install \
    ray[default]==2.53.0 \
    transformers==4.56.1 \
    datasets==4.4.2 \
    hydra-core==1.3.2 \
    accelerate==1.12.0 \
    peft \
    swanlab \
    modelscope \
    numpy"<2.0.0" \
    "pyarrow>=19.0.0" \
    pandas \
    "tensordict>=0.8.0,<=0.10.0,!=0.9.0" \
    torchdata \
    codetiming \
    dill \
    pybind11 \
    pylatexenc \
    liger-kernel \
    latex2sympy2_extended \
    math_verify \
    tensorboard \
    wandb \
    fastapi \
    uvicorn \
    packaging">=20.0"

# ── 4. FlashAttention 2.8.3 ────────────────────────────────────────────────
echo "==> Installing FlashAttention 2.8.3..."
pip install flash-attn==2.8.3 --no-build-isolation

# ── 5. TransformerEngine + Megatron-LM ────────────────────────────────────
echo "==> Installing TransformerEngine v2.10 (this may take a while)..."
pip install "onnxscript==0.3.1"
NVTE_FRAMEWORK=pytorch pip install --no-deps \
    git+https://github.com/NVIDIA/TransformerEngine.git@v2.10

echo "==> Installing Megatron-LM (cloning to /root/Megatron-LM)..."
if [ ! -d /root/Megatron-LM ]; then
    git clone https://github.com/NVIDIA/Megatron-LM.git /root/Megatron-LM
fi
pip install --no-deps -e /root/Megatron-LM

# ── 6. Install verl (editable) ────────────────────────────────────────────
echo "==> Installing verl..."
pip install -e "$REPO_ROOT"

# ── 7. Verify ─────────────────────────────────────────────────────────────
echo ""
echo "==> Verifying installation..."
python -c "import torch; print('torch:', torch.__version__)"
python -c "import vllm; print('vllm:', vllm.__version__)"
python -c "import ray; print('ray:', ray.__version__)"
python -c "import verl; print('verl: ok')"
python -c "import megatron; print('megatron: ok')"

echo ""
echo "==> Installation complete."
echo ""
echo "Next steps:"
echo "  1. Download model:   bash models/Qwen3-8B-Base/download.sh"
echo "  2. Download data:    bash data/dataset/deepscaler/download.sh"
echo "  3. Run training:     bash scripts/longtext/test.sh"
