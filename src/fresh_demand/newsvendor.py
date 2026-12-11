"""Newsvendor model for a perishable product.

A unit that is not sold by the end of the day is written off. With price p and
unit cost c (no salvage value):
  underage cost  c_u = p - c  (lost margin per unit of unmet demand)
  overage cost   c_o = c      (cost of a unit written off)
The optimal order is the demand quantile at the critical ratio c_u / (c_u + c_o).
With gross margin m = (p - c) / p, the critical ratio equals m.
A goodwill penalty g per unmet unit (customer lost to a competitor) adds to c_u.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostScenario:
    name: str
    margin: float           # gross margin as share of price
    goodwill: float = 0.0   # extra penalty per unmet unit, as share of price

    @property
    def underage(self) -> float:
        return self.margin + self.goodwill

    @property
    def overage(self) -> float:
        return 1.0 - self.margin

    @property
    def critical_ratio(self) -> float:
        return self.underage / (self.underage + self.overage)


def daily_cost(demand: np.ndarray, order: np.ndarray, scenario: CostScenario) -> np.ndarray:
    """Cost in price units: unmet demand * c_u + written-off units * c_o."""
    demand, order = np.asarray(demand, float), np.asarray(order, float)
    short = np.maximum(demand - order, 0.0)
    excess = np.maximum(order - demand, 0.0)
    return scenario.underage * short + scenario.overage * excess


def summarize(demand: np.ndarray, order: np.ndarray, scenario: CostScenario) -> dict:
    demand, order = np.asarray(demand, float), np.asarray(order, float)
    total = demand.sum()
    return {
        "cost_per_100_units": float(100 * daily_cost(demand, order, scenario).sum() / total),
        "fill_rate": float(np.minimum(demand, order).sum() / total),
        "writeoff_share": float(np.maximum(order - demand, 0).sum() / order.sum()),
        "stockout_day_share": float((order < demand).mean()),
    }
