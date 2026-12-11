"""Forecast quality metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted absolute percentage error: sum|e| / sum(y). Robust to zero days."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.abs(y_true - y_pred).sum() / y_true.sum())


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Signed bias: sum(pred - true) / sum(true). Negative means under-forecasting."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float((y_pred - y_true).sum() / y_true.sum())


def pinball(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    diff = np.asarray(y_true, float) - np.asarray(y_pred, float)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def bootstrap_diff_by_group(
    groups: np.ndarray,
    num_a: np.ndarray,
    num_b: np.ndarray,
    den: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Bootstrap CI for (sum num_a - sum num_b) / sum den, resampling whole groups.

    Used with groups = stores: days of the same store are correlated, so
    resampling stores rather than rows gives an honest interval.
    num_a / num_b are per-row losses (|error| or newsvendor cost), den is demand.
    """
    codes, _ = pd.factorize(groups)
    n = codes.max() + 1
    a = np.bincount(codes, weights=num_a, minlength=n)
    b = np.bincount(codes, weights=num_b, minlength=n)
    d = np.bincount(codes, weights=den, minlength=n)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = (a[idx].sum(1) - b[idx].sum(1)) / d[idx].sum(1)
    point = (a.sum() - b.sum()) / d.sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "ci95": [float(lo), float(hi)], "share_boot_a_better": float((diffs < 0).mean())}
