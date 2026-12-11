"""Recovering latent (uncensored) daily demand on days with stockouts.

Idea: when a product is out of stock for part of the day, observed sales are
lower than demand. Each series has a typical intraday profile: the share of
daily demand that falls into each hour. If the product was available only in
hours that usually carry 60% of demand, the day's demand is estimated as
observed in-stock sales divided by 0.6.

The profile is estimated from in-stock hours only and is shrunk towards the
profile of the product's third-level category, so that series with few
in-stock observations do not get a noisy profile.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import OPEN_HOURS


@dataclass
class HourlyProfile:
    series_index: pd.Index      # unique series ids (row i of `rate`)
    rate: np.ndarray            # (n_series, 16) expected sales per open hour, smoothed
    shrinkage: float

    @property
    def shares(self) -> np.ndarray:
        total = self.rate.sum(axis=1, keepdims=True)
        n_hours = self.rate.shape[1]
        return np.divide(self.rate, total, out=np.full_like(self.rate, 1.0 / n_hours), where=total > 0)


def _group_sums(codes: np.ndarray, n_groups: int, values: np.ndarray) -> np.ndarray:
    out = np.zeros((n_groups, values.shape[1]), dtype=np.float64)
    np.add.at(out, codes, values)
    return out


def fit_profile(
    series_id: np.ndarray,
    category_id: np.ndarray,
    sales: np.ndarray,
    stock: np.ndarray,
    shrinkage: float = 10.0,
) -> HourlyProfile:
    """Estimate per-series hourly demand rates from in-stock hours.

    rate[s, h] = (sum of sales at hour h on days in stock at h + k * prior[s, h]) / (n_in_stock[s, h] + k)
    where prior = series level * category hourly shares.
    """
    s_open = sales[:, OPEN_HOURS].astype(np.float64)
    in_stock = (stock[:, OPEN_HOURS] == 0).astype(np.float64)

    s_codes, s_index = pd.factorize(series_id)
    c_codes, _ = pd.factorize(category_id)
    n_s, n_c = len(s_index), c_codes.max() + 1

    sum_sales = _group_sums(s_codes, n_s, s_open * in_stock)
    n_obs = _group_sums(s_codes, n_s, in_stock)

    cat_sales = _group_sums(c_codes, n_c, s_open * in_stock)
    cat_obs = _group_sums(c_codes, n_c, in_stock)
    cat_rate = np.divide(cat_sales, cat_obs, out=np.zeros_like(cat_sales), where=cat_obs > 0)
    cat_share = cat_rate / np.maximum(cat_rate.sum(axis=1, keepdims=True), 1e-12)

    # category of each series (series belong to exactly one category)
    series_cat = np.zeros(n_s, dtype=np.int64)
    series_cat[s_codes] = c_codes

    level = sum_sales.sum(axis=1) / np.maximum(n_obs.sum(axis=1), 1.0)   # mean sales per in-stock hour
    prior = level[:, None] * s_open.shape[1] * cat_share[series_cat]

    denom = n_obs + shrinkage
    # an hour never seen in stock (possible only without shrinkage) falls back to the prior
    rate = np.where(denom > 0, (sum_sales + shrinkage * prior) / np.maximum(denom, 1e-12), prior)
    return HourlyProfile(series_index=pd.Index(s_index), rate=rate, shrinkage=shrinkage)


def recover_demand(
    profile: HourlyProfile,
    series_id: np.ndarray,
    sales: np.ndarray,
    stock: np.ndarray,
    min_coverage: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (recovered daily demand, coverage) for each row.

    coverage = share of the typical open-hours demand that falls into hours
    when the product was in stock. Below `min_coverage` the in-stock window
    carries too little information, and the series' typical daily demand
    (sum of hourly rates) is used instead.
    Recovered demand is never below observed sales.
    """
    rows = profile.series_index.get_indexer(series_id)
    if (rows < 0).any():
        raise ValueError("Some series were not seen when fitting the profile.")
    shares = profile.shares[rows]
    s_open = sales[:, OPEN_HOURS].astype(np.float64)
    in_stock = stock[:, OPEN_HOURS] == 0

    observed_total = sales.sum(axis=1).astype(np.float64)
    observed_open = s_open.sum(axis=1)
    observed_closed_hours = observed_total - observed_open

    coverage = (shares * in_stock).sum(axis=1)
    in_stock_sales = (s_open * in_stock).sum(axis=1)

    scaled = np.divide(in_stock_sales, coverage, out=np.zeros_like(in_stock_sales), where=coverage > 0)
    typical_day = profile.rate[rows].sum(axis=1)
    open_est = np.where(coverage >= min_coverage, scaled, typical_day)
    open_est = np.maximum(open_est, observed_open)

    demand = observed_closed_hours + open_est
    return demand, coverage
