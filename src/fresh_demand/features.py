"""Feature construction for a direct 1-7 day ahead forecast.

The panel is complete (every series has a row for every date), so series are
reshaped into a (n_series, n_days) matrix and lags are plain column shifts.

All history features use values at least 7 days before the target date, so one
model serves every horizon from 1 to 7 days without looking into the future.
Calendar, promo and weather columns are treated as known in advance
(promo plans and the holiday calendar are; weather assumes a forecast close to actual).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import CATEGORICAL, SERIES_KEYS

MIN_LAG = 7
KNOWN_AHEAD = [
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
]


def _to_matrix(df: pd.DataFrame, col: str, n_series: int) -> np.ndarray:
    return df[col].to_numpy(dtype=np.float64).reshape(n_series, -1)


def _shift(m: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(m, np.nan)
    out[:, k:] = m[:, :-k]
    return out


def _rolling(m: np.ndarray, window: int, func) -> np.ndarray:
    """Statistic over columns [t-window+1, t]; NaN while the window is incomplete."""
    out = np.full_like(m, np.nan)
    for t in range(window - 1, m.shape[1]):
        out[:, t] = func(m[:, t - window + 1 : t + 1], axis=1)
    return out


def build_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """df must be sorted by series then date and contain `target_col` and `stockout_share`."""
    n_series = df.groupby(SERIES_KEYS, sort=False).ngroups
    y = _to_matrix(df, target_col, n_series)
    so = _to_matrix(df, "stockout_share", n_series)
    disc = _to_matrix(df, "discount", n_series)

    feats: dict[str, np.ndarray] = {}
    for k in (7, 14, 21, 28):
        feats[f"lag_{k}"] = _shift(y, k)
    y7 = _shift(y, MIN_LAG)
    for w in (7, 14, 28):
        feats[f"mean_{w}"] = _rolling(y7, w, np.mean)
    feats["std_28"] = _rolling(y7, 28, np.std)
    feats["max_28"] = _rolling(y7, 28, np.max)
    same_dow = np.stack([feats[f"lag_{k}"] for k in (7, 14, 21, 28)])
    n_valid = (~np.isnan(same_dow)).sum(axis=0)
    feats["same_dow_mean_4"] = np.where(n_valid > 0, np.nansum(same_dow, axis=0) / np.maximum(n_valid, 1), np.nan)
    feats["dow_ratio"] = feats["same_dow_mean_4"] / (feats["mean_28"] + 1e-3)
    feats["trend_7_28"] = feats["mean_7"] / (feats["mean_28"] + 1e-3)
    so7 = _shift(so, MIN_LAG)
    feats["stockout_mean_7"] = _rolling(so7, 7, np.mean)
    feats["stockout_mean_28"] = _rolling(so7, 28, np.mean)
    disc_mean = _rolling(_shift(disc, MIN_LAG), 28, np.mean)
    feats["discount_vs_28"] = np.where(disc_mean > 0, disc / np.where(disc_mean > 0, disc_mean, 1.0), np.nan)

    out = pd.DataFrame({k: v.ravel() for k, v in feats.items()}, index=df.index)
    for c in KNOWN_AHEAD:
        out[c] = df[c].to_numpy()
    out["dow"] = df["dt"].dt.dayofweek.to_numpy()
    for c in CATEGORICAL:
        out[c] = df[c].astype("category")
    return out
