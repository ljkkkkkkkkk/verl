"""Anomaly detection for gradient explosion/vanishing and reward collapse.

Lightweight module used by the verl trainer to detect and react to
training anomalies: save checkpoint, print alert, exit.
"""

import logging
import os
import sys
from collections import deque
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Per-experiment reward history (keyed by experiment name)
# ---------------------------------------------------------------------------
_reward_history: dict[str, deque[float]] = {}


def check_gradient_explosion(grad_norm: float, threshold: float) -> bool:
    """Return True if grad_norm exceeds the explosion threshold."""
    if grad_norm > threshold:
        logger.warning(
            f"[Anomaly] Gradient EXPLOSION detected! grad_norm={grad_norm:.4f} > threshold={threshold:.4f}"
        )
        return True
    return False


def check_gradient_vanishing(grad_norm: float, threshold: float) -> bool:
    """Return True if grad_norm is non-zero but below the vanishing threshold."""
    if 0 < grad_norm < threshold:
        logger.warning(
            f"[Anomaly] Gradient VANISHING detected! grad_norm={grad_norm:.8f} < threshold={threshold:.8f}"
        )
        return True
    return False


def check_reward_collapse(
    exp_name: str,
    current_mean_reward: float,
    threshold: float,
    window_size: int = 5,
) -> bool:
    """Return True if the current mean reward has collapsed relative to recent history.

    Maintains a sliding window of mean rewards keyed by experiment name.
    """
    if exp_name not in _reward_history:
        _reward_history[exp_name] = deque(maxlen=window_size)

    history = _reward_history[exp_name]

    if len(history) < min(3, window_size):
        history.append(current_mean_reward)
        return False

    historical_mean = float(np.mean(history))
    drop_ratio = (historical_mean - current_mean_reward) / max(abs(historical_mean), 1e-8)

    if drop_ratio > threshold:
        logger.warning(
            f"[Anomaly] Reward COLLAPSE detected! "
            f"current_mean={current_mean_reward:.4f}, historical_mean={historical_mean:.4f}, "
            f"drop_ratio={drop_ratio:.4f} > threshold={threshold:.4f}"
        )
        history.append(current_mean_reward)
        return True

    history.append(current_mean_reward)
    return False


def emit_anomaly_exit(
    anomaly_type: str,
    ckpt_path: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Print a prominent exit banner and terminate training cleanly."""
    msg = (
        f"\n{'='*70}\n"
        f"  ANOMALY DETECTED — CHECKPOINT SAVED — EXITING\n"
        f"  Type:    {anomaly_type}\n"
        f"  Saved:   {ckpt_path}\n"
    )
    if metadata:
        for k, v in metadata.items():
            msg += f"  {k}: {v}\n"
    msg += f"{'='*70}\n"
    logger.warning(msg)
    print(msg, flush=True)
    sys.exit(0)


def reset_reward_history(exp_name: str) -> None:
    """Clear reward history for a specific experiment."""
    _reward_history.pop(exp_name, None)


# ---------------------------------------------------------------------------
# Ratio-based gradient explosion detection (sliding window vs historical mean)
# ---------------------------------------------------------------------------
_grad_norm_history: deque[float] = deque(maxlen=10)


def check_gradient_explosion_ratio(
    grad_norm: float,
    explosion_ratio: float = 100.0,
    window_size: int = 5,
    min_history: int = 10,
) -> bool:
    """Return True if grad_norm exceeds the historical mean by explosion_ratio.

    First ``min_history`` steps record stats only (no detection).
    After that, compares against a rolling mean of the last ``window_size`` steps.
    """
    if len(_grad_norm_history) < min_history:
        _grad_norm_history.append(grad_norm)
        return False

    hist_mean = float(np.mean(list(_grad_norm_history)[-window_size:]))
    if hist_mean <= 0:
        _grad_norm_history.append(grad_norm)
        return False

    ratio = grad_norm / hist_mean
    if ratio > explosion_ratio:
        logger.warning(
            f"[Anomaly] Gradient EXPLOSION (ratio) detected! "
            f"grad_norm={grad_norm:.4f}, hist_mean={hist_mean:.4f}, "
            f"ratio={ratio:.2f}x > threshold={explosion_ratio}x"
        )
        _grad_norm_history.append(grad_norm)
        return True

    _grad_norm_history.append(grad_norm)
    return False


def reset_grad_norm_history() -> None:
    """Clear gradient norm history."""
    _grad_norm_history.clear()
