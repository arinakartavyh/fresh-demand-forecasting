import numpy as np

from fresh_demand.metrics import bias, wape
from fresh_demand.newsvendor import CostScenario, daily_cost


def test_critical_ratio_equals_margin_without_goodwill():
    for m in (0.3, 0.5, 0.7):
        assert abs(CostScenario("x", margin=m).critical_ratio - m) < 1e-12


def test_quantile_order_minimises_expected_cost():
    rng = np.random.default_rng(0)
    demand = rng.gamma(2.0, 5.0, 200_000)
    sc = CostScenario("x", margin=0.3)
    grid = np.quantile(demand, np.linspace(0.05, 0.95, 91))
    costs = [daily_cost(demand, np.full_like(demand, q), sc).mean() for q in grid]
    best = np.linspace(0.05, 0.95, 91)[int(np.argmin(costs))]
    assert abs(best - sc.critical_ratio) <= 0.02


def test_metrics():
    y = np.array([1.0, 2.0, 3.0])
    assert wape(y, y) == 0
    assert abs(bias(y, y * 0.9) + 0.1) < 1e-12
