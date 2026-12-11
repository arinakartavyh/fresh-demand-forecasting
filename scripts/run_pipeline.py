"""Full pipeline: demand recovery check, forecasting, newsvendor evaluation.

Usage:
    python scripts/run_pipeline.py --data-dir data --out reports

Writes reports/metrics.json and figures to reports/figures.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fresh_demand import plots  # noqa: E402
from fresh_demand.data import OPEN_HOURS, SERIES_KEYS, hourly_arrays, load_all  # noqa: E402
from fresh_demand.features import build_features  # noqa: E402
from fresh_demand.metrics import bias, bootstrap_diff_by_group, pinball, wape  # noqa: E402
from fresh_demand.newsvendor import CostScenario, daily_cost, summarize  # noqa: E402
from fresh_demand.recovery import fit_profile, recover_demand  # noqa: E402

SEED = 42
VALID_CUT = pd.Timestamp("2024-06-18")   # last day used for fitting in the validation stage
TEST_CUT = pd.Timestamp("2024-06-25")    # last day of the official train split
HORIZON = 7
FIRST_TRAIN_DAY_OFFSET = 35              # lags need 28 + 7 days of history

LGB_PARAMS = dict(
    objective="tweedie",
    tweedie_variance_power=1.2,
    learning_rate=0.05,
    num_leaves=127,
    min_data_in_leaf=200,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    max_cat_to_onehot=4,
    cat_smooth=20,
    verbose=-1,
    seed=SEED,
    num_threads=0,
    deterministic=True,
    force_row_wise=True,
)
SCENARIOS = [
    CostScenario("margin_30", margin=0.30),
    CostScenario("margin_50", margin=0.50),
    CostScenario("margin_70", margin=0.70),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- recovery check
def evaluate_recovery(df, sales, stock, rng) -> dict:
    """Simulated censoring on fully in-stock days of the test week.

    Profiles are fitted on the train split only. Each fully in-stock test day
    gets the open-hours stockout mask of a randomly drawn real stockout day,
    so the simulated censoring follows the real stockout patterns.
    Truth is the real daily sales of that day.
    """
    fit_mask = (df["dt"] <= TEST_CUT).to_numpy()
    series = df["series_id"].to_numpy()
    cat = df["third_category_id"].to_numpy()

    target_rows = np.where((~fit_mask) & (df["stock_hour6_22_cnt"].to_numpy() == 0))[0]
    donor_rows = np.where(fit_mask & (df["stock_hour6_22_cnt"].to_numpy() > 0))[0]
    donors = rng.choice(donor_rows, size=len(target_rows), replace=True)

    sim_stock = stock[target_rows].copy()
    sim_stock[:, OPEN_HOURS] = stock[donors][:, OPEN_HOURS]
    sim_sales = sales[target_rows] * np.where(sim_stock == 1, 0.0, 1.0)  # sales vanish while out of stock
    truth = sales[target_rows].sum(axis=1)
    censored = sim_sales.sum(axis=1)

    results = {"n_days": int(len(target_rows)), "methods": {}}
    variants = {
        "observed_sales": None,
        "category_profile_only": 1e9,
        "series_profile_no_shrinkage": 0.0,
        "series_profile_shrinkage_10": 10.0,
    }
    coverage_ref = None
    for name, k in variants.items():
        if k is None:
            est = censored
        else:
            prof = fit_profile(series[fit_mask], cat[fit_mask], sales[fit_mask], stock[fit_mask], shrinkage=k)
            est, cov = recover_demand(prof, series[target_rows], sim_sales, sim_stock)
            if k == 10.0:
                coverage_ref = cov
        results["methods"][name] = {"wape": wape(truth, est), "bias": bias(truth, est)}

    # error by coverage bucket for the main method and observed sales
    prof = fit_profile(series[fit_mask], cat[fit_mask], sales[fit_mask], stock[fit_mask], shrinkage=10.0)
    est, _ = recover_demand(prof, series[target_rows], sim_sales, sim_stock)
    bins = [0, 0.15, 0.5, 0.8, 0.95, 1.0001]
    labels = ["<15%", "15-50%", "50-80%", "80-95%", "95-100%"]
    bucket = pd.cut(coverage_ref, bins=bins, labels=labels, right=False)
    by_bucket = []
    for lab in labels:
        m = (bucket == lab)
        if m.sum() == 0:
            continue
        by_bucket.append({
            "coverage": lab,
            "share_of_days": float(m.mean()),
            "wape_observed": wape(truth[m], censored[m]),
            "wape_recovered": wape(truth[m], est[m]),
        })
    results["by_coverage"] = by_bucket
    return results


# ---------------------------------------------------------------- forecasting
def prepare_stage(df, sales, stock, cut):
    """Recover demand with a profile fitted on days <= cut; build feature tables."""
    fit_mask = (df["dt"] <= cut).to_numpy()
    prof = fit_profile(
        df.loc[fit_mask, "series_id"].to_numpy(),
        df.loc[fit_mask, "third_category_id"].to_numpy(),
        sales[fit_mask], stock[fit_mask], shrinkage=10.0,
    )
    demand, coverage = recover_demand(prof, df["series_id"].to_numpy(), sales, stock)
    stage = df.copy()
    stage["demand"] = demand
    stage["coverage"] = coverage
    # history may only use data up to the cut: blank out targets after it so no lag can leak
    stage.loc[~fit_mask, ["sale_amount", "demand"]] = np.nan
    X_sales = build_features(stage, "sale_amount")
    X_demand = build_features(stage, "demand")
    return stage, X_sales, X_demand, demand


def train_rows(df, cut):
    first = df["dt"].min() + pd.Timedelta(days=FIRST_TRAIN_DAY_OFFSET)
    return ((df["dt"] >= first) & (df["dt"] <= cut)).to_numpy()


def horizon_rows(df, cut):
    return ((df["dt"] > cut) & (df["dt"] <= cut + pd.Timedelta(days=HORIZON))).to_numpy()


def fit_lgb(X, y, params, rounds, X_val=None, y_val=None):
    dtrain = lgb.Dataset(X, y, free_raw_data=False)
    if X_val is None:
        return lgb.train(params, dtrain, num_boost_round=rounds)
    dval = lgb.Dataset(X_val, y_val, reference=dtrain)
    return lgb.train(
        params, dtrain, num_boost_round=rounds, valid_sets=[dval],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    metrics: dict = {}

    log("loading data")
    df = load_all(Path(args.data_dir))
    sales, stock = hourly_arrays(df)
    df = df.drop(columns=["hours_sale", "hours_stock_status"])
    df["series_id"] = df["store_id"].astype(np.int64) * 10_000 + df["product_id"].astype(np.int64)
    df["stockout_share"] = df["stock_hour6_22_cnt"] / 16.0
    is_train = (df["dt"] <= TEST_CUT).to_numpy()

    metrics["data"] = {
        "rows": int(len(df)),
        "series": int(df["series_id"].nunique()),
        "stores": int(df["store_id"].nunique()),
        "products": int(df["product_id"].nunique()),
        "train_days": int(df.loc[is_train, "dt"].nunique()),
        "test_days": int(df.loc[~is_train, "dt"].nunique()),
        "train_period": [str(df.loc[is_train, "dt"].min().date()), str(TEST_CUT.date())],
        "test_period": [str((TEST_CUT + pd.Timedelta(days=1)).date()), str(df["dt"].max().date())],
        "share_days_with_stockout": float((df.loc[is_train, "stock_hour6_22_cnt"] > 0).mean()),
        "share_days_full_stockout": float((df.loc[is_train, "stock_hour6_22_cnt"] == 16).mean()),
        "mean_stockout_hours_when_stockout": float(
            df.loc[is_train & (df["stock_hour6_22_cnt"] > 0).to_numpy(), "stock_hour6_22_cnt"].mean()
        ),
    }
    plots.hourly_profile(sales[is_train], stock[is_train], out / "figures" / "hourly_profile.png")

    log("evaluating demand recovery on simulated stockouts")
    metrics["recovery_simulation"] = evaluate_recovery(df, sales, stock, rng)
    plots.recovery_by_coverage(metrics["recovery_simulation"]["by_coverage"], out / "figures" / "recovery_by_coverage.png")
    log(json.dumps(metrics["recovery_simulation"]["methods"], indent=1))

    # ---------------- validation stage: choose number of boosting rounds
    log("validation stage")
    st_v, Xs_v, Xd_v, demand_v = prepare_stage(df, sales, stock, VALID_CUT)
    tr_v, va_v = train_rows(df, VALID_CUT), horizon_rows(df, VALID_CUT)
    best_rounds = {}
    for name, X, target_col in (("sales", Xs_v, "sale_amount"), ("demand", Xd_v, "demand")):
        y_tr = st_v.loc[tr_v, target_col].to_numpy()
        # validation targets come from the unblanked data (they are NaN inside st_v)
        y_va = (df["sale_amount"].to_numpy() if target_col == "sale_amount" else demand_v)[va_v]
        model = fit_lgb(X[tr_v], y_tr, LGB_PARAMS, 3000, X[va_v], y_va)
        best_rounds[name] = int(model.best_iteration)
        log(f"  {name}: best iteration {model.best_iteration}")
    metrics["best_rounds"] = best_rounds

    # ---------------- test stage: refit on everything up to TEST_CUT, forecast the eval week
    log("test stage")
    st, Xs, Xd, demand_all = prepare_stage(df, sales, stock, TEST_CUT)
    tr, te = train_rows(df, TEST_CUT), horizon_rows(df, TEST_CUT)

    y_sales_te = df.loc[te, "sale_amount"].to_numpy()
    demand_te = demand_all[te]  # recovered with a profile fitted on train only
    in_stock_te = (df.loc[te, "stock_hour6_22_cnt"] == 0).to_numpy()

    preds: dict[str, np.ndarray] = {}
    # baselines
    preds["naive_same_weekday_last_week"] = Xs.loc[te, "lag_7"].to_numpy()
    last_week = df.loc[(df["dt"] > TEST_CUT - pd.Timedelta(days=7)) & (df["dt"] <= TEST_CUT)]
    lw_sales = last_week.groupby("series_id")["sale_amount"].mean()
    lw_demand = st.loc[last_week.index].groupby("series_id")["demand"].mean()
    te_series = df.loc[te, "series_id"]
    preds["mean_last_7_days_sales"] = te_series.map(lw_sales).to_numpy()
    preds["mean_last_7_days_recovered_demand"] = te_series.map(lw_demand).to_numpy()

    models = {}
    for name, X, target_col in (("sales", Xs, "sale_amount"), ("demand", Xd, "demand")):
        y_tr = st.loc[tr, target_col].to_numpy()
        rounds = int(best_rounds[name] * 1.1)
        log(f"  fitting lightgbm on {name}, {rounds} rounds")
        models[name] = fit_lgb(X[tr], y_tr, LGB_PARAMS, rounds)
        preds[f"lightgbm_target_{name}"] = models[name].predict(X[te])

    forecast = {}
    for name, p in preds.items():
        forecast[name] = {
            "in_stock_days": {"wape": wape(y_sales_te[in_stock_te], p[in_stock_te]),
                              "bias": bias(y_sales_te[in_stock_te], p[in_stock_te])},
            "all_days_vs_observed_sales": {"wape": wape(y_sales_te, p), "bias": bias(y_sales_te, p)},
            "all_days_vs_recovered_demand": {"wape": wape(demand_te, p), "bias": bias(demand_te, p)},
        }
    metrics["forecast"] = forecast

    # store-level bootstrap: is the demand-target model really better on in-stock days?
    stores_in = df.loc[te, "store_id"].to_numpy()[in_stock_te]
    y_in = y_sales_te[in_stock_te]
    err = {k: np.abs(y_in - v[in_stock_te]) for k, v in preds.items()}
    metrics["forecast_bootstrap_in_stock_days"] = {
        "lightgbm_demand_minus_lightgbm_sales_wape": bootstrap_diff_by_group(
            stores_in, err["lightgbm_target_demand"], err["lightgbm_target_sales"], y_in),
        "lightgbm_demand_minus_mean_last_7_days_sales_wape": bootstrap_diff_by_group(
            stores_in, err["lightgbm_target_demand"], err["mean_last_7_days_sales"], y_in),
    }
    metrics["test_in_stock_day_share"] = float(in_stock_te.mean())
    log(json.dumps(forecast, indent=1))

    imp = pd.Series(models["demand"].feature_importance("gain"), index=Xd.columns)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    metrics["feature_importance_gain_demand_model"] = {k: float(v) for k, v in imp.head(15).items()}
    plots.feature_importance(imp.head(15), out / "figures" / "feature_importance.png")

    # ---------------- newsvendor: quantile models on recovered demand
    log("newsvendor")
    q_preds = {}
    y_tr_d = st.loc[tr, "demand"].to_numpy()
    for sc in SCENARIOS:
        q = round(sc.critical_ratio, 2)
        params = dict(LGB_PARAMS, objective="quantile", alpha=q)
        params.pop("tweedie_variance_power")
        log(f"  quantile {q}")
        m = fit_lgb(Xd[tr], y_tr_d, params, int(best_rounds["demand"] * 1.1))
        q_preds[q] = np.maximum(m.predict(Xd[te]), 0.0)

    nv = {}
    for sc in SCENARIOS:
        q = round(sc.critical_ratio, 2)
        policies = {
            "point_forecast_sales_model": preds["lightgbm_target_sales"],
            "point_forecast_demand_model": preds["lightgbm_target_demand"],
            f"quantile_{q}_demand_model": q_preds[q],
        }
        res = {"critical_ratio": sc.critical_ratio, "policies": {}}
        for pname, order in policies.items():
            res["policies"][pname] = {
                "in_stock_days": summarize(y_sales_te[in_stock_te], order[in_stock_te], sc),
                "all_days_recovered_demand": summarize(demand_te, order, sc),
                "pinball_in_stock_days": pinball(y_sales_te[in_stock_te], order[in_stock_te], q),
            }
        qkey = f"quantile_{q}_demand_model"
        res["bootstrap_in_stock_days_cost_per_unit"] = {
            f"{qkey}_minus_{other}": bootstrap_diff_by_group(
                stores_in,
                daily_cost(y_in, policies[qkey][in_stock_te], sc),
                daily_cost(y_in, policies[other][in_stock_te], sc),
                y_in,
            )
            for other in ("point_forecast_sales_model", "point_forecast_demand_model")
        }
        nv[sc.name] = res
    metrics["newsvendor"] = nv
    plots.newsvendor_costs(nv, out / "figures" / "newsvendor_costs.png")

    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    log("done")


if __name__ == "__main__":
    main()
