# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""On-the-fly BF16 → NVFP4 W4A16 weight quantization for inference-only use.

No QAT / ModelOpt quantizer state required.  Each BF16 weight tensor is
quantized at rollout time using the same two-level scaling scheme as QAT:

  global_scale (weight_scale_2)  = max(|W|) / (FP4_MAX * FP8_MAX)
  per-block scale (weight_scale) = per-block max(|W|) / (FP4_MAX * global_scale)
                                   clamped to FP8 range

The resulting tensors are passed to vLLM's ModelOptNvFp4LinearMethod weight
loader, which expects the same ``weight / weight_scale / weight_scale_2``
tensor triple as the QAT exporter produces.

Usage (in get_per_tensor_param path)::

    from verl.utils.modelopt.bf16_to_nvfp4 import Bf16ToNvfp4Exporter

    exporter = Bf16ToNvfp4Exporter(ignore_patterns, group_size=16)
    per_tensor_param = exporter.wrap_iterator(per_tensor_param)
"""

import fnmatch
import logging
from typing import Iterator, Optional

import torch

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Two-level NVFP4 denominator: FP4_E2M1_MAX * FP8_E4M3_MAX
_FP4_MAX = 6.0
_FP8_MAX = 448.0
_NVFP4_DENOM = _FP4_MAX * _FP8_MAX  # 2688.0


def _should_skip(module_name: str, ignore_patterns: list[str]) -> bool:
    """Return True if module_name matches any ignore pattern (fnmatch glob)."""
    for pat in ignore_patterns:
        if fnmatch.fnmatch(module_name, pat):
            return True
        # also try plain substring for convenience
        if pat in module_name:
            return True
    return False


def _quantize_bf16_to_nvfp4(
    weight: torch.Tensor,
    group_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a single BF16 weight matrix to NVFP4 format.

    Pure PyTorch implementation — avoids modelopt's per-weight .clone()
    allocation (reduce_block_amax) and disposes of the expensive host-device
    sync from the post-hoc negative-scale check.

    Correctness: mathematically equivalent to the modelopt path
      (get_weights_scaling_factor + to_quantized_weight),
      bit-identical on all tested weight shapes (benchmark verified).

    Args:
        weight: BF16 weight tensor of shape (out_features, in_features).
        group_size: Per-block group size for NVFP4 (must be 16).

    Returns:
        (packed_weight, weight_scale, weight_scale_2) where:
          - packed_weight : uint8 tensor, shape (out_features, in_features // 2)
          - weight_scale  : fp8_e4m3fn tensor, shape (out_features, in_features // group_size)
          - weight_scale_2: float32 scalar tensor ()
    """
    from modelopt.torch.quantization.qtensor.nvfp4_tensor import NVFP4QTensor

    out_f, in_f = weight.shape
    num_groups = in_f // group_size

    # ---- 1. Global scale (float32 scalar) ----
    w_float = weight.float()
    w_amax = w_float.abs().max()
    w_scale_2 = (w_amax / _NVFP4_DENOM).to(torch.float32)

    # ---- 2. Per-block scales (pure PyTorch) ----
    # Uses zero-copy .view() instead of modelopt's reduce_block_amax which
    # .clone()s the full weight tensor (~32 MB per 4096² layer → ~8 GB aggregate).
    w_blocks = w_float.view(out_f, num_groups, group_size)
    w_block_max = w_blocks.abs().amax(dim=-1)  # (out_f, num_groups)

    per_block_scale = w_block_max / (_FP4_MAX * w_scale_2)
    # Zero amax → set scale to 1.0 (matching modelopt behaviour)
    per_block_scale = torch.where(
        per_block_scale == 0, torch.ones_like(per_block_scale), per_block_scale
    )
    # Clamp BEFORE casting to fp8_e4m3fn: lower bound (1/448) keeps values
    # safely above FP8 E4M3FN's smallest positive subnormal (~0.00049),
    # preventing underflow to -0.  No post-hoc sync check needed.
    per_block_scale = per_block_scale.clamp(min=1.0 / 448.0, max=448.0)
    w_scale = per_block_scale.to(torch.float8_e4m3fn)

    # ---- 3. Quantize and pack (pure PyTorch) ----
    scaler = (w_scale.float() * w_scale_2).unsqueeze(-1)  # (out_f, num_groups, 1)
    scaled_blocks = w_blocks / scaler  # (out_f, num_groups, group_size)
    scaled_w = scaled_blocks.reshape(out_f, in_f)

    # Use modelopt's _cast_fp4 for efficient E2M1 format conversion
    # (torch.searchsorted-based, well optimized)
    q_weight = NVFP4QTensor._cast_fp4(scaled_w)
    # Pack pairs of 4-bit nibbles into uint8: (even, odd) → uint8
    packed = (q_weight[..., 1::2] << 4) | q_weight[..., 0::2]

    return packed, w_scale, w_scale_2


def _derive_scale_name(weight_name: str, suffix: str) -> str:
    result = weight_name.replace(".weight", f".{suffix}")
    return result if result != weight_name else f"{weight_name}_{suffix}"


class Bf16ToNvfp4Exporter:
    """Wrap a (name, tensor) weight iterator and quantize eligible weights to NVFP4.

    Parameters
    ----------
    ignore_patterns:
        Module name patterns (fnmatch glob) to skip quantization on.
        e.g. ``["lm_head", "*mlp.gate"]``.
    group_size:
        Per-block group size. NVFP4 requires 16.
    """

    def __init__(
        self,
        ignore_patterns: Optional[list[str]] = None,
        group_size: int = 16,
    ):
        self.ignore_patterns = ignore_patterns or ["lm_head", "*mlp.gate"]
        self.group_size = group_size
        self._quantized = 0
        self._skipped = 0

    # Embedding layers are not quantized by vLLM's NVFP4 Marlin backend.
    # Always skip them regardless of user-provided ignore_patterns.
    _EMBED_KEYWORDS = ("embed_tokens", "wte", "word_embeddings", "embed_in")

    def _should_quantize(self, name: str, weight: torch.Tensor) -> bool:
        if not name.endswith(".weight"):
            return False
        if weight.dim() != 2:
            return False
        if weight.shape[1] % self.group_size != 0:
            return False
        # derive module name (strip ".weight" suffix)
        module_name = name[: -len(".weight")]
        if _should_skip(module_name, self.ignore_patterns):
            return False
        # Embedding layers are never quantized to NVFP4 for vLLM inference
        if any(kw in module_name for kw in self._EMBED_KEYWORDS):
            return False
        return True

    def wrap_iterator(
        self,
        params: Iterator[tuple[str, torch.Tensor]],
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield quantized (name, tensor) pairs for eligible weights."""
        for name, weight in params:
            if not self._should_quantize(name, weight):
                self._skipped += 1
                yield (name, weight)
                continue

            try:
                packed, w_scale, w_scale_2 = _quantize_bf16_to_nvfp4(weight, self.group_size)
            except Exception as e:
                logger.warning(f"BF16→NVFP4 quantization failed for {name}: {e}. Passing through original weight.")
                self._skipped += 1
                yield (name, weight)
                continue

            self._quantized += 1
            yield (name, packed)
            yield (_derive_scale_name(name, "weight_scale"), w_scale)
            yield (_derive_scale_name(name, "weight_scale_2"), w_scale_2)

        logger.info(
            f"Bf16ToNvfp4Exporter: quantized={self._quantized}, passed_through={self._skipped}"
        )
