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

"""vLLM ModelOpt NVFP4 patches for dynamic weight updates (Marlin backend)."""

from typing import Optional

import torch
from torch.nn import Parameter

from verl.utils.device import get_device_name


def _save_param_meta(layer: torch.nn.Module, param_name: str):
    if not hasattr(layer, "_hf_param_meta"):
        layer._hf_param_meta = {}

    param = getattr(layer, param_name, None)
    if param is None:
        return

    meta = {
        "shape": tuple(param.shape),
        "dtype": param.dtype,
        "device": str(param.device),
        "param_class": type(param),
    }

    if hasattr(param, "_input_dim"):
        meta["input_dim"] = param._input_dim
    if hasattr(param, "_output_dim"):
        meta["output_dim"] = param._output_dim

    layer._hf_param_meta[param_name] = meta


def _create_param_from_meta(
    module: torch.nn.Module,
    param_name: str,
    meta: dict,
    device: Optional[torch.device] = None,
) -> Parameter:
    shape = meta["shape"]
    dtype = meta["dtype"]
    dev = device or meta.get("device", get_device_name())
    param_class = meta.get("param_class", Parameter)

    weight_loaders = getattr(module, "_weight_loaders", {})
    weight_loader = weight_loaders.get(param_name)

    data = torch.empty(shape, dtype=dtype, device=dev)

    if param_class is not Parameter and weight_loader is not None:
        kwargs = {"data": data, "weight_loader": weight_loader}
        if "input_dim" in meta:
            kwargs["input_dim"] = meta["input_dim"]
        if "output_dim" in meta:
            kwargs["output_dim"] = meta["output_dim"]
        new_param = param_class(**kwargs)
    else:
        new_param = Parameter(data, requires_grad=False)
        if weight_loader is not None:
            new_param.weight_loader = weight_loader

    return new_param


def _check_first_call(layer: torch.nn.Module) -> bool:
    count = getattr(layer, "_process_weights_call_count", 0)
    layer._process_weights_call_count = count + 1
    return count == 0


def _save_weight_loaders(layer: torch.nn.Module, param_names: list[str]):
    if not hasattr(layer, "_weight_loaders"):
        layer._weight_loaders = {}
    for pname in param_names:
        param = getattr(layer, pname, None)
        if param is not None and hasattr(param, "weight_loader"):
            layer._weight_loaders[pname] = param.weight_loader


def _update_ref_or_create(layer, ref_name, new_data):
    refs = getattr(layer, "_marlin_tensor_refs", {})
    ref = refs.get(ref_name)
    if ref is not None:
        ref.copy_(new_data)
        setattr(layer, ref_name, Parameter(ref, requires_grad=False))
    else:
        t = new_data.clone() if isinstance(new_data, torch.Tensor) else torch.tensor(new_data)
        setattr(layer, ref_name, Parameter(t, requires_grad=False))


class ModelOptParamMetaDict(dict):
    """Dict-like parameter store with metadata-based rebuild and tensor swap."""

    def __init__(self, model: torch.nn.Module, device: Optional[torch.device] = None):
        super().__init__()
        self.device = device

        actual_model = model
        if hasattr(model, "model"):
            actual_model = model.model
        self._model = actual_model

        self._layer_meta_cache: dict[str, dict] = {}
        self._tensor_swap_layers: dict[str, dict] = {}

        self._build_mappings()

        for name, param in actual_model.named_parameters():
            self[name] = param

    def _build_mappings(self):
        for layer_name, module in self._model.named_modules():
            if not hasattr(module, "_hf_param_meta"):
                continue

            self._layer_meta_cache[layer_name] = {
                "module": module,
                "meta": module._hf_param_meta,
            }

            marlin_refs = getattr(module, "_marlin_tensor_refs", {})
            for param_name, meta in module._hf_param_meta.items():
                if param_name in marlin_refs:
                    key = f"{layer_name}.{param_name}" if layer_name else param_name
                    self._tensor_swap_layers[key] = {
                        "module": module,
                        "param_name": param_name,
                        "marlin_ref": marlin_refs[param_name],
                        "hf_meta": meta,
                    }

    def _try_rebuild(self, key: str) -> Optional[Parameter]:
        parts = key.rsplit(".", 1)
        if len(parts) != 2:
            return None
        layer_name, param_name = parts
        if layer_name not in self._layer_meta_cache:
            return None
        cache_entry = self._layer_meta_cache[layer_name]
        module = cache_entry["module"]
        meta = cache_entry["meta"]
        if param_name not in meta:
            return None
        if hasattr(module, param_name):
            param = getattr(module, param_name)
            if param is not None:
                return param
        new_param = _create_param_from_meta(module, param_name, meta[param_name], self.device)
        module.register_parameter(param_name, new_param)
        return new_param

    def prepare_for_reload(self) -> None:
        """Replace kernel-format tensors with HF-shape tensors for reload."""
        for _key, swap_info in self._tensor_swap_layers.items():
            module = swap_info["module"]
            param_name = swap_info["param_name"]
            hf_meta = swap_info["hf_meta"]
            if hasattr(module, param_name):
                new_param = _create_param_from_meta(module, param_name, hf_meta, self.device)
                setattr(module, param_name, new_param)

    def __getitem__(self, key: str) -> Parameter:
        if key in dict.keys(self):
            return super().__getitem__(key)
        param = self._try_rebuild(key)
        if param is not None:
            self[key] = param
            return param
        raise KeyError(f"Parameter not found: {key}")

    def __contains__(self, key: str) -> bool:
        if super().__contains__(key):
            return True
        parts = key.rsplit(".", 1)
        if len(parts) == 2:
            layer_name, param_name = parts
            if layer_name in self._layer_meta_cache:
                if param_name in self._layer_meta_cache[layer_name]["meta"]:
                    return True
        return False

    def get(self, key: str, default=None):
        try:
            return self[key]
        except KeyError:
            return default


_DENSE_HF_PARAMS = ["weight", "weight_scale", "input_scale", "weight_scale_2"]


def _modelopt_dense_process_weights(self, layer: torch.nn.Module) -> None:
    """
    Replacement for ModelOptNvFp4LinearMethod.process_weights_after_loading.

    First call:  save metadata + weight_loaders, convert HF→Marlin format,
                 save _marlin_tensor_refs for CUDA Graph stability.
    Subsequent:  read reloaded HF data, convert, copy_ into saved refs.
    """
    import vllm._custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_make_workspace_new,
        marlin_permute_scales,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        nvfp4_marlin_process_global_scale,
        nvfp4_marlin_process_scales,
    )

    is_first_call = _check_first_call(layer)

    if is_first_call:
        for pname in _DENSE_HF_PARAMS:
            _save_param_meta(layer, pname)
        _save_weight_loaders(layer, _DENSE_HF_PARAMS)

    weight_data = layer.weight.data
    weight_scale_data = layer.weight_scale.data
    weight_scale_2_data = layer.weight_scale_2.data

    assert weight_scale_data.dtype == torch.float8_e4m3fn

    device = weight_data.device
    part_size_n = layer.output_size_per_partition
    part_size_k = layer.input_size_per_partition
    param_dtype = layer.params_dtype
    group_size = 16
    weight_scale_2_max = weight_scale_2_data.max().to(torch.float32)

    if is_first_call:
        layer.workspace = marlin_make_workspace_new(device)

    perm = torch.empty(0, dtype=torch.int, device=device)
    qweight = weight_data.view(torch.int32).T.contiguous()
    marlin_weight = ops.gptq_marlin_repack(
        b_q_weight=qweight,
        perm=perm,
        size_k=part_size_k,
        size_n=part_size_n,
        num_bits=4,
    )

    weight_scale = weight_scale_data.T.contiguous().to(param_dtype)
    weight_scale = marlin_permute_scales(
        s=weight_scale,
        size_k=part_size_k,
        size_n=part_size_n,
        group_size=group_size,
    )
    marlin_weight_scale = nvfp4_marlin_process_scales(weight_scale)
    marlin_weight_scale_2 = nvfp4_marlin_process_global_scale(weight_scale_2_max.to(param_dtype))

    if is_first_call:
        layer.weight = Parameter(marlin_weight, requires_grad=False)
        layer.weight_scale = Parameter(marlin_weight_scale, requires_grad=False)
        layer.weight_scale_2 = Parameter(marlin_weight_scale_2, requires_grad=False)
        layer._marlin_tensor_refs = {
            "weight": layer.weight.data,
            "weight_scale": layer.weight_scale.data,
            "weight_scale_2": layer.weight_scale_2.data,
        }
    else:
        _update_ref_or_create(layer, "weight", marlin_weight)
        _update_ref_or_create(layer, "weight_scale", marlin_weight_scale)
        _update_ref_or_create(layer, "weight_scale_2", marlin_weight_scale_2)

    for attr in ["input_scale", "alpha", "input_scale_inv"]:
        if hasattr(layer, attr):
            delattr(layer, attr)


def _marlin_repack_experts(packed, perm, size_k, size_n, num_experts):
    import vllm._custom_ops as ops

    result = []
    for i in range(num_experts):
        qweight = packed[i].view(torch.int32).T.contiguous()
        result.append(
            ops.gptq_marlin_repack(
                b_q_weight=qweight,
                perm=perm,
                size_k=size_k,
                size_n=size_n,
                num_bits=4,
            )
        )
    return torch.stack(result)


def _marlin_process_scales_experts(scale_hf, param_dtype, size_k, size_n, group_size, num_experts):
    from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_permute_scales
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import nvfp4_marlin_process_scales

    result = []
    scales = scale_hf.to(param_dtype)
    for i in range(num_experts):
        s = marlin_permute_scales(s=scales[i].T, size_k=size_k, size_n=size_n, group_size=group_size)
        result.append(nvfp4_marlin_process_scales(s))
    return torch.stack(result)


_MOE_HF_PARAMS = [
    "w13_weight",
    "w2_weight",
    "w13_weight_scale",
    "w2_weight_scale",
    "w13_weight_scale_2",
    "w2_weight_scale_2",
    "w13_input_scale",
    "w2_input_scale",
]


def _modelopt_moe_marlin_convert(self, layer: torch.nn.Module, is_first_call: bool) -> None:
    from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import nvfp4_marlin_process_global_scale

    group_size = 16
    e = layer.num_experts
    k = layer.hidden_size
    n = layer.intermediate_size_per_partition
    device = layer.w13_weight.device
    param_dtype = layer.params_dtype

    if is_first_call:
        layer.workspace = marlin_make_workspace_new(device, 4)

    perm = torch.empty(0, dtype=torch.int, device=device)
    size_n_w13, size_k_w13 = n * 2, k
    size_n_w2, size_k_w2 = k, n

    # Repack weights
    w13_weight_marlin = _marlin_repack_experts(layer.w13_weight.data, perm, size_k_w13, size_n_w13, e)
    w2_weight_marlin = _marlin_repack_experts(layer.w2_weight.data, perm, size_k_w2, size_n_w2, e)

    # Process scales
    w13_weight_scale_marlin = _marlin_process_scales_experts(
        layer.w13_weight_scale.data,
        param_dtype,
        size_k_w13,
        size_n_w13,
        group_size,
        e,
    )
    w2_weight_scale_marlin = _marlin_process_scales_experts(
        layer.w2_weight_scale.data,
        param_dtype,
        size_k_w2,
        size_n_w2,
        group_size,
        e,
    )

    # Process global scales  (w13_weight_scale_2 is already (E,) after common processing)
    w13_scale_2_processed = nvfp4_marlin_process_global_scale(layer.w13_weight_scale_2.data.to(param_dtype))
    w2_scale_2_processed = nvfp4_marlin_process_global_scale(layer.w2_weight_scale_2.data.to(param_dtype))

    if is_first_call:
        layer.w13_weight = Parameter(w13_weight_marlin, requires_grad=False)
        layer.w2_weight = Parameter(w2_weight_marlin, requires_grad=False)
        layer.w13_weight_scale = Parameter(w13_weight_scale_marlin, requires_grad=False)
        layer.w2_weight_scale = Parameter(w2_weight_scale_marlin, requires_grad=False)
        layer.w13_weight_scale_2 = Parameter(w13_scale_2_processed, requires_grad=False)
        layer.w2_weight_scale_2 = Parameter(w2_scale_2_processed, requires_grad=False)
        if not hasattr(layer, "_marlin_tensor_refs"):
            layer._marlin_tensor_refs = {}
        for rn in [
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_weight_scale_2",
            "w2_weight_scale_2",
        ]:
            layer._marlin_tensor_refs[rn] = getattr(layer, rn).data
    else:
        for rn, nd in [
            ("w13_weight", w13_weight_marlin),
            ("w2_weight", w2_weight_marlin),
            ("w13_weight_scale", w13_weight_scale_marlin),
            ("w2_weight_scale", w2_weight_scale_marlin),
            ("w13_weight_scale_2", w13_scale_2_processed),
            ("w2_weight_scale_2", w2_scale_2_processed),
        ]:
            _update_ref_or_create(layer, rn, nd)

    for attr in ["w13_input_scale", "w2_input_scale"]:
        if hasattr(layer, attr):
            delattr(layer, attr)


def _modelopt_moe_process_weights(self, layer: torch.nn.Module) -> None:
    """
    Replacement for ModelOptNvFp4FusedMoE.process_weights_after_loading (Marlin).

    First call:  save metadata + weight_loaders, convert HF→Marlin format,
                 save _marlin_tensor_refs for CUDA Graph stability.
    Subsequent:  read reloaded HF data, convert, copy_ into saved refs.
    """
    is_first_call = _check_first_call(layer)

    if is_first_call:
        for pname in _MOE_HF_PARAMS:
            _save_param_meta(layer, pname)
        _save_weight_loaders(layer, _MOE_HF_PARAMS)

    w13_weight_scale_2 = layer.w13_weight_scale_2.data
    if w13_weight_scale_2.dim() == 2:
        w13_weight_scale_2 = w13_weight_scale_2[:, 0]
    layer.w13_weight_scale_2 = Parameter(w13_weight_scale_2, requires_grad=False)

    _modelopt_moe_marlin_convert(self, layer, is_first_call)

    self.moe_quant_config = self.get_fused_moe_quant_config(layer)


def _modelopt_kv_process_weights(self, layer) -> None:
    """
    Replacement for BaseKVCacheMethod.process_weights_after_loading.
    Doesn't delete k_scale, v_scale, q_scale, prob_scale to allow
    for dynamic updates during refit.
    """
    from vllm.platforms import current_platform

    if layer.kv_cache_dtype != "auto" and not layer.calculate_kv_scales:
        if layer.k_scale > 0.0 and layer.v_scale > 0.0:
            k_scale = layer.k_scale.to("cpu").tolist()
            v_scale = layer.v_scale.to("cpu").tolist()
            if current_platform.is_fp8_fnuz():
                k_scale *= 2
                v_scale *= 2
        elif layer.k_scale < 0.0 and layer.v_scale < 0.0:
            k_scale = 1.0
            v_scale = 1.0
        else:
            assert layer.k_scale > 0.0
            scale_to_duplicate = max(layer.k_scale, layer.v_scale)
            k_scale = scale_to_duplicate.to("cpu").tolist()
            v_scale = scale_to_duplicate.to("cpu").tolist()
            if current_platform.is_fp8_fnuz():
                k_scale *= 2
                v_scale *= 2

        if not isinstance(k_scale, float) or not isinstance(v_scale, float):
            raise ValueError("Only support per-tensor scaling factor for fp8 KV cache")

        if layer.q_scale < 0.0:
            layer._q_scale.copy_(k_scale)
            layer._q_scale_float = k_scale

        layer._k_scale.copy_(k_scale)
        layer._v_scale.copy_(v_scale)
        layer._k_scale_float = k_scale
        layer._v_scale_float = v_scale

    if layer.q_scale > 0.0:
        q_scale = layer.q_scale
        if current_platform.is_fp8_fnuz():
            q_scale *= 2
        layer.calculate_kv_scales = False
    else:
        q_scale = 1.0
    if layer.prob_scale > 0.0:
        prob_scale = layer.prob_scale
        if current_platform.is_fp8_fnuz():
            prob_scale *= 2
    else:
        prob_scale = 1.0

    is_singleton_float = (
        lambda x: isinstance(x, float) or isinstance(x, torch.Tensor) and x.numel() == 1 and x.is_floating_point()
    )
    if not is_singleton_float(q_scale) or not is_singleton_float(prob_scale):
        raise ValueError("Only support per-tensor scaling factor for fp8-quantized Q/prob")

    layer._q_scale.copy_(q_scale)
    layer._q_scale_float = q_scale.item() if isinstance(q_scale, torch.Tensor) else q_scale
    layer._prob_scale.copy_(prob_scale)


_patched = False


def prepare_modelopt_for_weight_reload(model, device=None):
    """Prepare ModelOpt model for weight reloading. Call ONCE before each reload cycle."""
    inner_model = model
    if hasattr(model, "model"):
        inner_model = model.model

    param_meta = ModelOptParamMetaDict(inner_model, device=device)

    param_meta.prepare_for_reload()

    for layer_name, cache_entry in param_meta._layer_meta_cache.items():
        module = cache_entry["module"]
        for param_name, pm in cache_entry["meta"].items():
            existing = getattr(module, param_name, None)
            if existing is not None:
                hf_shape = tuple(pm["shape"])
                hf_dtype = pm["dtype"]
                if (
                    tuple(existing.shape) == hf_shape
                    and existing.dtype == hf_dtype
                    and hasattr(existing, "weight_loader")
                ):
                    continue
            new_param = _create_param_from_meta(module, param_name, pm, device)
            module.register_parameter(param_name, new_param)

    inner_model._param_meta_for_restore = param_meta
    return param_meta


def modelopt_process_weights_after_loading(model):
    """Trigger weight post-processing for all quantized layers after load_weights."""
    dense_count = 0
    moe_count = 0

    actual_model = model
    if hasattr(model, "model"):
        actual_model = model.model

    for module in actual_model.modules():
        if hasattr(module, "scheme"):
            module.scheme.process_weights_after_loading(module)
            dense_count += 1

        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None and not hasattr(module, "scheme"):
            if hasattr(quant_method, "process_weights_after_loading"):
                if "KVCache" in quant_method.__class__.__name__:
                    continue
                quant_method.process_weights_after_loading(module)
                moe_count += 1

    return dense_count + moe_count


def apply_modelopt_nvfp4_patches():
    """Apply ModelOpt NVFP4 patches to support dynamic weight updates. Call before model loading."""
    global _patched

    if _patched:
        return

    from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptNvFp4FusedMoE,
        ModelOptNvFp4LinearMethod,
    )

    ModelOptNvFp4LinearMethod.process_weights_after_loading = _modelopt_dense_process_weights
    ModelOptNvFp4FusedMoE.process_weights_after_loading = _modelopt_moe_process_weights
    BaseKVCacheMethod.process_weights_after_loading = _modelopt_kv_process_weights

    _patched = True


def _get_hf_weight_names_for_vllm_module(module_name: str) -> list[str]:
    """Map a vLLM module name to its corresponding HF weight name(s).

    vLLM fuses q/k/v into qkv_proj and gate/up into gate_up_proj.
    The actor exports HF-format names (q_proj, k_proj, v_proj separately).
    Returns a list of HF base names (without ".weight" suffix) in concat order.
    """
    if module_name.endswith(".qkv_proj"):
        prefix = module_name[: -len(".qkv_proj")]
        return [f"{prefix}.q_proj", f"{prefix}.k_proj", f"{prefix}.v_proj"]
    elif module_name.endswith(".gate_up_proj"):
        prefix = module_name[: -len(".gate_up_proj")]
        return [f"{prefix}.gate_proj", f"{prefix}.up_proj"]
    else:
        # Direct mapping: o_proj, down_proj, etc.
        return [module_name]


def _collect_and_concat(weight_dict: dict, hf_names: list[str], suffix: str):
    """Collect tensors for hf_names+suffix from weight_dict and concatenate.

    Returns None if any name is missing.
    Handles 0-dim (scalar) tensors by stacking them into a 1-D tensor.
    """
    tensors = []
    for name in hf_names:
        key = f"{name}.{suffix}"
        t = weight_dict.get(key)
        if t is None:
            return None
        tensors.append(t)
    if len(tensors) == 1:
        return tensors[0]
    # Handle scalar (0-dim) tensors: stack into 1-D so max() works correctly
    if tensors[0].dim() == 0:
        return torch.stack(tensors)
    return torch.cat(tensors, dim=0)


def modelopt_marlin_direct_update(model, weights):
    """Update NVFP4 Marlin model weights without using vLLM's weight_loader.

    Instead of calling model.load_weights() (which requires HF-format params and
    weight_loader attributes), we:
    1. Collect all (name, tensor) from the weights generator into a flat dict.
    2. For each layer with _marlin_tensor_refs, merge HF-format q/k/v (or gate/up)
       weights, repack BF16-quantized NVFP4 packed tensors into Marlin format,
       and copy_ into the saved tensor refs.

    This avoids all shape/attribute mismatches from the weight_loader path.

    Note: For TP>1, this function properly slices full-dimension weights
    (from the Megatron bridge which gathers across TP ranks) to per-rank
    portions before repacking into Marlin format.
    """
    import logging as _logging

    import vllm._custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_permute_scales
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        nvfp4_marlin_process_global_scale,
        nvfp4_marlin_process_scales,
    )

    _log = _logging.getLogger(__name__)

    # Collect all weights into a flat dict: name -> tensor
    weight_dict = {}
    for name, tensor in weights:
        weight_dict[name] = tensor

    _ROWA_PARALLEL_TYPES = ("RowParallelLinear",)

    def _is_row_parallel(module) -> bool:
        return type(module).__name__ in _ROWA_PARALLEL_TYPES

    # Iterate from the top-level model so that module names include the
    # full prefix (e.g. "model.layers.0.self_attn.qkv_proj") to match the
    # HF-format weight keys from the actor (e.g. "model.layers.0.self_attn.q_proj.weight").
    updated = 0
    skipped = 0
    for module_name, module in model.named_modules():
        refs = getattr(module, "_marlin_tensor_refs", None)
        if refs is None:
            continue

        # Determine which HF weight names to collect for this vLLM module
        hf_names = _get_hf_weight_names_for_vllm_module(module_name)

        # For TP>1: the Megatron bridge gathers across TP ranks, so weights
        # from the exporter are full-dimension. We need per-rank slices.
        tp_rank = getattr(module, "tp_rank", 0)
        tp_size = getattr(module, "tp_size", 1)

        is_row_parallel = _is_row_parallel(module)

        # Collect per-rank slices of packed weight and per-block scale
        packed_parts: list[torch.Tensor] = []
        scale_parts: list[torch.Tensor] = []
        w_scale_2_parts: list[torch.Tensor] = []

        for i, hf_name in enumerate(hf_names):
            sub_packed = weight_dict.get(f"{hf_name}.weight")
            sub_w_scale = weight_dict.get(f"{hf_name}.weight_scale")
            sub_w_scale_2 = weight_dict.get(f"{hf_name}.weight_scale_2")

            if sub_packed is None or sub_w_scale is None or sub_w_scale_2 is None:
                _log.debug(
                    "modelopt_marlin_direct_update: missing sub-weight for %s "
                    "(hf_sub=%s), skipping module %s",
                    module_name,
                    hf_name,
                    module_name,
                )
                skipped += 1
                break

            if tp_size <= 1:
                # No TP: use full weights directly
                packed_parts.append(sub_packed)
                scale_parts.append(sub_w_scale)
                w_scale_2_parts.append(sub_w_scale_2)
            elif is_row_parallel:
                # Row-parallel: input dimension (dim=1) is partitioned across TP.
                # Full packed shape: (out, total_in/2)
                # Per-rank: (out, in_per_rank/2) where in_per_rank = total_in / tp
                in_per_rank = module.input_size_per_partition
                in_start = tp_rank * in_per_rank
                packed_parts.append(sub_packed[:, in_start // 2 : (in_start + in_per_rank) // 2])
                # w_scale shape: (out, total_in/16), slice along dim=1
                scale_parts.append(sub_w_scale[:, in_start // 16 : (in_start + in_per_rank) // 16])
                w_scale_2_parts.append(sub_w_scale_2)
            else:
                # Column-parallel: output dimension (dim=0) is partitioned across TP.
                # Each sub-weight's full output dim = per_rank_size * tp_size.
                # Slice along dim=0 to get the per-rank portion for this tp_rank.
                per_rank_size = module.output_partition_sizes[i] if hasattr(module, "output_partition_sizes") and i < len(module.output_partition_sizes) else (sub_packed.shape[0] // tp_size)
                out_start = tp_rank * per_rank_size
                packed_parts.append(sub_packed[out_start : out_start + per_rank_size])
                scale_parts.append(sub_w_scale[out_start : out_start + per_rank_size])
                w_scale_2_parts.append(sub_w_scale_2)

        if len(packed_parts) != len(hf_names):
            # Skip was triggered because some sub-weights were missing
            continue

        # Concatenate per-rank slices into fused per-rank weight
        packed = torch.cat(packed_parts, dim=0) if len(packed_parts) > 1 else packed_parts[0]

        device = refs["weight"].device

        # ── Rescale per-block scales for fused layers ──────────────────────
        # Each sub-weight (e.g. q/k/v) was quantized with its OWN global
        # scale (weight_scale_2).  The Marlin kernel uses a SINGLE global
        # scale for the whole fused weight.  We pick max(weight_scale_2) as
        # the common global scale and rescale each sub-weight's per-block
        # FP8 scales so the dequantized values stay correct:
        #
        #   original:  val = fp4 * per_block_scale_i * ws2_i
        #   fused:     val = fp4 * (per_block_scale_i * ws2_i / ws2_max) * ws2_max
        #
        # The adjustment factor  ws2_i / ws2_max  is applied in float32
        # BEFORE casting back to FP8 to avoid precision loss.
        if len(w_scale_2_parts) > 1:
            w_scale_2_stacked = torch.stack(w_scale_2_parts).float().to(device)
            ws2_max = w_scale_2_stacked.max()

            adjusted_scale_parts = []
            for sp, ws2_i in zip(scale_parts, w_scale_2_parts):
                ratio = ws2_i.float().to(device) / ws2_max
                # sp is FP8 → float → multiply ratio → clamp → back to FP8
                adj = (sp.float().to(device) * ratio).clamp(min=1.0 / 448.0, max=448.0)
                adjusted_scale_parts.append(adj.to(torch.float8_e4m3fn))
            w_scale = torch.cat(adjusted_scale_parts, dim=0)
            w_scale_2 = ws2_max
        else:
            w_scale = scale_parts[0].to(device)
            w_scale_2 = w_scale_2_parts[0].float().to(device)

        packed = packed.to(device)
        w_scale = w_scale.to(device)

        part_size_n = module.output_size_per_partition
        part_size_k = module.input_size_per_partition
        param_dtype = module.params_dtype
        group_size = 16

        # Repack packed FP4 weight to Marlin format
        perm = torch.empty(0, dtype=torch.int, device=device)
        qweight = packed.view(torch.int32).T.contiguous()
        marlin_weight = ops.gptq_marlin_repack(
            b_q_weight=qweight,
            perm=perm,
            size_k=part_size_k,
            size_n=part_size_n,
            num_bits=4,
        )

        # Repack per-block scale to Marlin format
        # w_scale shape: (out, in // group_size) in FP8; transpose → (in//g, out)
        weight_scale = w_scale.T.contiguous().to(param_dtype)
        weight_scale = marlin_permute_scales(
            s=weight_scale,
            size_k=part_size_k,
            size_n=part_size_n,
            group_size=group_size,
        )
        marlin_weight_scale = nvfp4_marlin_process_scales(weight_scale)

        # Global scale: use the (already max-ed) common scale
        marlin_weight_scale_2 = nvfp4_marlin_process_global_scale(
            w_scale_2.to(param_dtype) if w_scale_2.dim() == 0
            else w_scale_2.max().to(param_dtype)
        )

        # Validate shapes before copy_
        if marlin_weight.shape != refs["weight"].shape:
            _log.warning(
                "modelopt_marlin_direct_update: shape mismatch for %s "
                "weight: got %s, expected %s",
                module_name,
                marlin_weight.shape,
                refs["weight"].shape,
            )
            skipped += 1
            continue
        if marlin_weight_scale.shape != refs["weight_scale"].shape:
            _log.warning(
                "modelopt_marlin_direct_update: shape mismatch for %s "
                "weight_scale: got %s, expected %s",
                module_name,
                marlin_weight_scale.shape,
                refs["weight_scale"].shape,
            )
            skipped += 1
            continue

        # Copy into saved Marlin tensor refs (stable addresses for CUDA graphs)
        refs["weight"].copy_(marlin_weight)
        refs["weight_scale"].copy_(marlin_weight_scale)
        refs["weight_scale_2"].copy_(marlin_weight_scale_2)

        updated += 1

    _log.info(
        "modelopt_marlin_direct_update: marlin_updated=%d, marlin_skipped=%d", updated, skipped
    )

    # ── Handle non-quantized (pass-through) weights ──────────────────────────
    # The weight_dict contains HF-format names; map to model parameter names
    # and copy directly.  These include: embed_tokens, layernorms, lm_head,
    # and any sub-weights that were passed through without NVFP4 quantization.
    #
    # For TP>1, some non-quantized weights (e.g. embed_tokens, lm_head) are
    # TP-partitioned in vLLM but full-dimension in the Megatron-bridge
    # weight_dict.  We detect this by checking whether dim=0 of the full
    # weight is evenly divisible by tp_size and dim=1 matches — if so, slice
    # dim=0 to the per-rank size.
    #
    # tp_rank / tp_size are inferred from the first Marlin module encountered
    # during the loop above, or default to 1 (no TP).
    #
    # IMPORTANT: The flat copy below must NOT override parameters that were
    # already processed by the Marlin path above (e.g. weight_scale_2 for
    # non-fused layers like o_proj, down_proj).  The Marlin path already
    # applies nvfp4_marlin_process_scales / nvfp4_marlin_process_global_scale
    # to these, and the raw HF values from weight_dict would undo the
    # exponent-bias compensation — causing completely garbage output.
    marlin_processed_params: set[str] = set()
    for _mod_name, _mod in model.named_modules():
        _refs = getattr(_mod, "_marlin_tensor_refs", None)
        if _refs is not None:
            for _ref_name in _refs:
                full_param = f"{_mod_name}.{_ref_name}" if _mod_name else _ref_name
                marlin_processed_params.add(full_param)

    copied_non_marlin = 0
    skipped_non_marlin = 0
    tp_rank_nonm = 0
    tp_size_nonm = 1
    # Sniff tp_rank / tp_size from any Marlin module
    for _mod_name, _mod in model.named_modules():
        _refs = getattr(_mod, "_marlin_tensor_refs", None)
        if _refs is not None:
            tp_rank_nonm = getattr(_mod, "tp_rank", 0)
            tp_size_nonm = getattr(_mod, "tp_size", 1)
            break

    for param_name, param in model.named_parameters():
        if param_name not in weight_dict:
            continue
        # Skip parameters already handled by the Marlin path above
        if param_name in marlin_processed_params:
            _log.debug(
                "modelopt_marlin_direct_update: skipping %s (already Marlin-processed)",
                param_name,
            )
            continue
        src = weight_dict[param_name]
        if src.shape == param.shape:
            # Exact match — direct copy
            param.data.copy_(src.to(param.device, param.dtype))
            copied_non_marlin += 1
        elif (
            src.dim() == 2
            and param.dim() == 2
            and src.shape[1] == param.shape[1]
            and src.shape[0] % tp_size_nonm == 0
            and src.shape[0] // tp_size_nonm == param.shape[0]
        ):
            # TP-split along dim=0: full weight → per-rank slice
            part_size = param.shape[0]
            start = tp_rank_nonm * part_size
            param.data.copy_(
                src[start : start + part_size].to(param.device, param.dtype)
            )
            copied_non_marlin += 1
        else:
            _log.debug(
                "modelopt_marlin_direct_update: shape mismatch for non-marlin "
                "param %s: weight_dict %s vs model %s — skipping",
                param_name, src.shape, param.shape,
            )
            skipped_non_marlin += 1

    _log.info(
        "modelopt_marlin_direct_update: updated=%d, skipped=%d, "
        "non_marlin_copied=%d, non_marlin_skipped=%d",
        updated, skipped, copied_non_marlin, skipped_non_marlin,
    )
    return updated
