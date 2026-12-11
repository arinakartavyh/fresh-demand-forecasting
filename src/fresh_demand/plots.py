"""Figures for the report."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, GREY = "#2a6fb0", "#d9822b", "#8a8a8a"


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def hourly_profile(sales: np.ndarray, stock: np.ndarray, path: Path) -> None:
    hours = np.arange(24)
    share_sales = sales.sum(axis=0) / sales.sum()
    share_out = stock.mean(axis=0)
    fig, ax1 = plt.subplots(figsize=(8, 3.6))
    ax1.bar(hours, share_sales * 100, color=BLUE, label="Share of daily sales, %")
    ax1.set_xlabel("Hour of day")
    ax1.set_ylabel("Share of daily sales, %")
    ax2 = ax1.twinx()
    ax2.plot(hours, share_out * 100, color=ORANGE, marker="o", ms=3, label="Rows out of stock, %")
    ax2.set_ylabel("Out of stock, % of store-product-days")
    ax1.axvspan(5.5, 21.5, color=GREY, alpha=0.08)
    ax1.set_title("Intraday sales and stockouts (train period; shaded: 6:00-22:00)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=8)
    _save(fig, path)


def recovery_by_coverage(rows: list[dict], path: Path) -> None:
    df = pd.DataFrame(rows)
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(x - 0.2, df["wape_observed"] * 100, 0.4, color=GREY, label="Observed (censored) sales")
    ax.bar(x + 0.2, df["wape_recovered"] * 100, 0.4, color=BLUE, label="Recovered demand")
    ax.set_xticks(x, [f"{c}\n({s:.0%} of days)" for c, s in zip(df["coverage"], df["share_of_days"])])
    ax.set_xlabel("Share of typical daily demand falling into in-stock hours")
    ax.set_ylabel("WAPE vs true daily sales, %")
    ax.set_title("Demand recovery on simulated stockouts")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


def feature_importance(imp: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    imp = imp.iloc[::-1]
    ax.barh(imp.index, imp.values * 100, color=BLUE)
    ax.set_xlabel("Share of total gain, %")
    ax.set_title("LightGBM feature importance (recovered-demand model)")
    _save(fig, path)


def newsvendor_costs(nv: dict, path: Path) -> None:
    scen = list(nv)
    policies = ["point_forecast_sales_model", "point_forecast_demand_model", "quantile"]
    labels = ["Point forecast, sales target", "Point forecast, demand target", "Quantile at critical ratio"]
    colors = [GREY, ORANGE, BLUE]
    x = np.arange(len(scen))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, (pol, lab, col) in enumerate(zip(policies, labels, colors)):
        vals = []
        for s in scen:
            key = pol if pol != "quantile" else next(k for k in nv[s]["policies"] if k.startswith("quantile"))
            vals.append(nv[s]["policies"][key]["in_stock_days"]["cost_per_100_units"])
        ax.bar(x + (i - 1) * 0.27, vals, 0.27, color=col, label=lab)
    ax.set_xticks(x, [f"{s.replace('_', ' ')}\n(critical ratio {nv[s]['critical_ratio']:.2f})" for s in scen])
    ax.set_ylabel("Cost per 100 units of demand\n(in units of price)")
    ax.set_title("Newsvendor cost on test week, fully in-stock days")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    _save(fig, path)
