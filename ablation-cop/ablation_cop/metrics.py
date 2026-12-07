"""Detection metrics and paired temporal block-bootstrap utilities."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def auroc(negative: np.ndarray, positive: np.ndarray) -> float:
    """P(positive energy > negative energy), ties counted as one half."""
    ordered = np.sort(np.asarray(negative, dtype=np.float64))
    pos = np.asarray(positive, dtype=np.float64)
    less = np.searchsorted(ordered, pos, side="left")
    less_equal = np.searchsorted(ordered, pos, side="right")
    return float(np.mean((less + less_equal) / (2.0 * len(ordered))))


def average_precision(negative: np.ndarray, positive: np.ndarray) -> float:
    labels = np.r_[np.zeros(len(negative)), np.ones(len(positive))]
    return float(average_precision_score(labels, np.r_[negative, positive]))


def temporal_blocks(run_ids: np.ndarray, length: int) -> list[np.ndarray]:
    """Consecutive window indices, never spanning a source-gap run boundary."""
    blocks = []
    for run in dict.fromkeys(run_ids.tolist()):
        idx = np.flatnonzero(run_ids == run)
        blocks.extend(idx[i:i + length] for i in range(0, len(idx), length))
    return blocks


def resample(blocks: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    pick = rng.integers(len(blocks), size=len(blocks))
    return np.concatenate([blocks[i] for i in pick])


def percentile_interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.quantile(values, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
