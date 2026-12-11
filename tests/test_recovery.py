import numpy as np

from fresh_demand.recovery import fit_profile, recover_demand


def _day(open_sales, stock_open):
    sales = np.zeros(24, dtype=np.float32)
    stock = np.zeros(24, dtype=np.int8)
    sales[6:22] = open_sales
    stock[6:22] = stock_open
    return sales, stock


def test_full_stock_day_is_unchanged():
    rng = np.random.default_rng(0)
    rows = [_day(rng.uniform(0, 1, 16), np.zeros(16)) for _ in range(30)]
    sales = np.stack([r[0] for r in rows])
    stock = np.stack([r[1] for r in rows])
    series = np.zeros(30, dtype=int)
    prof = fit_profile(series, series, sales, stock)
    demand, coverage = recover_demand(prof, series, sales, stock)
    np.testing.assert_allclose(demand, sales.sum(axis=1), rtol=1e-6)
    np.testing.assert_allclose(coverage, 1.0)


def test_flat_profile_half_day_stockout_doubles_sales():
    # flat profile: every open hour sells 1 unit when in stock
    full = [_day(np.ones(16), np.zeros(16)) for _ in range(50)]
    half_stock = np.r_[np.zeros(8), np.ones(8)]
    cens = _day(np.r_[np.ones(8), np.zeros(8)], half_stock)
    sales = np.stack([r[0] for r in full] + [cens[0]])
    stock = np.stack([r[1] for r in full] + [cens[1]])
    series = np.zeros(len(sales), dtype=int)
    prof = fit_profile(series, series, sales, stock)
    demand, coverage = recover_demand(prof, series, sales, stock)
    assert abs(coverage[-1] - 0.5) < 1e-9
    assert abs(demand[-1] - 16.0) < 1e-6


def test_recovered_never_below_observed():
    rng = np.random.default_rng(1)
    sales = rng.uniform(0, 2, (200, 24)).astype(np.float32)
    stock = (rng.uniform(size=(200, 24)) < 0.3).astype(np.int8)
    series = rng.integers(0, 5, 200)
    prof = fit_profile(series, series % 2, sales, stock)
    demand, _ = recover_demand(prof, series, sales, stock)
    assert (demand >= sales.sum(axis=1) - 1e-9).all()
