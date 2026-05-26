# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import json
import os

from ray._private.runtime_env.constants import RAY_JOB_CONFIG_JSON_ENV_VAR

PPO_RAY_RUNTIME_ENV = {
    "env_vars": {
        "TOKENIZERS_PARALLELISM": "true",
        "NCCL_DEBUG": "WARN",
        "VLLM_LOGGING_LEVEL": "WARN",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true",
        # symmetric memory allreduce not work properly in spmd mode
        "VLLM_ALLREDUCE_USE_SYMM_MEM": "0",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        # Anomaly detection env vars (read by dapo_ray_trainer)
        "ANOMALY_GRAD_EXPLOSION_THRESHOLD": os.environ.get("ANOMALY_GRAD_EXPLOSION_THRESHOLD", ""),
        "ANOMALY_GRAD_VANISHING_THRESHOLD": os.environ.get("ANOMALY_GRAD_VANISHING_THRESHOLD", ""),
        "ANOMALY_GRAD_EXPLOSION_RATIO": os.environ.get("ANOMALY_GRAD_EXPLOSION_RATIO", ""),
        "ANOMALY_REWARD_COLLAPSE_THRESHOLD": os.environ.get("ANOMALY_REWARD_COLLAPSE_THRESHOLD", ""),
        "ANOMALY_REWARD_COLLAPSE_WINDOW": os.environ.get("ANOMALY_REWARD_COLLAPSE_WINDOW", ""),
        # To prevent hanging or crash during synchronization of weights between actor and rollout
        # in disaggregated mode. See:
        # https://docs.vllm.ai/en/latest/usage/troubleshooting.html?h=nccl_cumem_enable#known-issues
        # https://github.com/vllm-project/vllm/blob/c6b0a7d3ba03ca414be1174e9bd86a97191b7090/vllm/worker/worker_base.py#L445
        "NCCL_CUMEM_ENABLE": "0",
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "FLASHINFER_DISABLE_VERSION_CHECK": "1",
    },
}


def get_ppo_ray_runtime_env():
    """
    A filter function to return the PPO Ray runtime environment.
    To avoid repeat of some environment variables that are already set.
    """
    working_dir = (
        json.loads(os.environ.get(RAY_JOB_CONFIG_JSON_ENV_VAR, "{}")).get("runtime_env", {}).get("working_dir", None)
    )

    runtime_env = {
        "env_vars": PPO_RAY_RUNTIME_ENV["env_vars"].copy(),
        **({"working_dir": None} if working_dir is None else {}),
    }
    # Remove env vars that are already set in the parent process,
    # except PYTHONPATH and FLASHINFER_DISABLE_VERSION_CHECK which must be propagated to Ray workers
    for key in list(runtime_env["env_vars"].keys()):
        if key in ("PYTHONPATH", "FLASHINFER_DISABLE_VERSION_CHECK",
                   "ANOMALY_GRAD_EXPLOSION_THRESHOLD", "ANOMALY_GRAD_VANISHING_THRESHOLD",
                   "ANOMALY_GRAD_EXPLOSION_RATIO",
                   "ANOMALY_REWARD_COLLAPSE_THRESHOLD", "ANOMALY_REWARD_COLLAPSE_WINDOW"):
            continue
        if os.environ.get(key) is not None:
            runtime_env["env_vars"].pop(key, None)
    return runtime_env
