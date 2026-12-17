# Fresh Demand Forecasting with Stockout Censoring

[![tests](https://github.com/arinakartavyh/fresh-demand-forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/arinakartavyh/fresh-demand-forecasting/actions/workflows/tests.yml)

Daily demand forecasting and order quantity optimisation for perishable goods, using
FreshRetailNet-50K: 50,000 store-product series with hourly sales and hourly stock status.

## Business problem

A store orders a perishable product every day. Units left at the end of the day are
written off; units that are missing cost the margin of a lost sale. Two things make the
order decision harder than a standard forecast:

1. **Sales are not demand.** When a product runs out at 15:00, the sales record shows
   only what was sold before 15:00. A model trained on raw sales learns to repeat past
   stockouts and systematically under-orders.
2. **The best order is not the expected demand.** With a 30% margin, a written-off unit
   costs more than a lost sale, so the store should order below the median demand; with
   a 70% margin, above it.

The project addresses both: it recovers latent demand on stockout days, forecasts that
demand, and converts the forecast into an order quantity with the newsvendor model.

## Data

[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)
(Dingdong-Inc, CC BY 4.0). Sales quantities are globally normalised by the data provider,
so all quantities and costs below are in relative units.

| | |
|---|---|
| Rows (store-product-days) | 4,850,000 |
| Series / stores / products | 50,000 / 898 / 865 |
| Train period | 2024-03-28 to 2024-06-25 (90 days) |
| Test period | 2024-06-26 to 2024-07-02 (7 days, official eval split) |
| Days with at least one stockout hour (6:00-22:00) | 44.3% |
| Days out of stock for the whole 6:00-22:00 window | 4.0% |
| Mean stockout hours on a day with a stockout | 7.2 |

![Intraday profile](reports/figures/hourly_profile.png)

## Approach

### 1. Latent demand recovery

Each series has a typical intraday demand profile: the share of daily demand that falls
into each hour. It is estimated from in-stock hours only and shrunk towards the profile
of the product's category (pseudo-count of 10 days), so that series with few in-stock
observations do not get a noisy profile.

On a day with a stockout, `coverage` is the share of typical demand that falls into the
hours when the product was available. Recovered demand = in-stock sales / coverage.
When coverage is below 15%, the in-stock window carries too little information and the
series' typical daily demand is used instead. Recovered demand is never below observed sales.

**Validation by simulation.** True demand on a stockout day is never observed, so the
method is checked on days where it is known: every fully in-stock day of the test week
(206,562 days) receives the stockout mask of a randomly drawn real stockout day from the
train period. Sales in masked hours are removed and then recovered. Profiles are fitted
on the train period only.

| Method | WAPE vs true sales | Bias |
|---|---|---|
| Observed (censored) sales, no correction | 38.4% | -38.4% |
| Category profile only | 21.2% | -1.1% |
| Series profile, no shrinkage | 20.5% | -0.9% |
| Series profile, shrinkage to category (used) | 20.5% | -1.0% |

Recovery removes almost all of the bias and halves the absolute error. Shrinkage gives
no measurable gain over the raw series profile here: with 90 days per series, most
hourly estimates already have enough observations. The error grows as coverage falls:

![Recovery by coverage](reports/figures/recovery_by_coverage.png)

### 2. Forecasting

- One global LightGBM model (Tweedie loss) for all 50,000 series, direct forecast for
  horizons 1 to 7 days. All history features use data at least 7 days old, so the same
  model serves every horizon without leakage.
- Features: lags 7/14/21/28, rolling means over 7/14/28 days, same-weekday mean,
  trend and weekday ratios, recent stockout share, discount and discount relative to its
  28-day mean, holiday and promo flags, weather, store and product hierarchy as categorical.
- Two targets are compared: raw sales and recovered demand.
- Number of boosting rounds is chosen by early stopping on the last train week
  (2024-06-19 to 06-25, with profiles and features built only from data up to 06-18).
  The model is then refitted on the full train period and evaluated once on the test week.

**Evaluation.** On a stockout day the true demand is unknown, so the main metric is
computed on test days that were fully in stock between 6:00 and 22:00 (59.0% of test
rows), where sales equal demand.

| Model | WAPE, in-stock days | Bias, in-stock days | WAPE, all days vs observed sales |
|---|---|---|---|
| Same weekday last week | 38.9% | -0.8% | 41.8% |
| Mean of last 7 days, sales | 32.5% | -1.3% | 36.1% |
| Mean of last 7 days, recovered demand | 36.2% | +16.6% | 41.7% |
| LightGBM, target = sales | 31.3% | -10.9% | 33.7% |
| **LightGBM, target = recovered demand** | **29.9%** | **+4.9%** | 34.5% |

Store-level bootstrap (898 stores, 1,000 resamples) of the WAPE difference on in-stock days:

- demand-target model vs sales-target model: -1.38 p.p., 95% CI [-1.58; -1.19];
- demand-target model vs best baseline (mean of last 7 days): -2.65 p.p., 95% CI [-2.89; -2.41].

The sales-target model under-forecasts by 10.9% even on days when nothing ran out: it
has learned the stockouts. On all days measured against observed sales, it looks slightly
better (33.7% vs 34.5%), because that metric rewards predicting the censored value.
This is why evaluating a fresh-goods forecast against raw sales is misleading.

The three most important feature groups by gain are the same-weekday mean (41%) and the
7- and 14-day rolling means (18% and 14%); see `reports/figures/feature_importance.png`.

### 3. Order quantity: newsvendor

With price p, unit cost c and no salvage value, a unit of unmet demand costs p - c and a
written-off unit costs c. The optimal order is the demand quantile at the critical ratio
(p - c) / p, which equals the gross margin. Three margin scenarios are evaluated; for
each, a LightGBM quantile model on recovered demand is trained at the critical ratio
and compared with ordering the point forecast.

Cost per 100 units of demand, in units of price, test week, fully in-stock days:

| Margin (critical ratio) | Point forecast, sales target | Point forecast, demand target | Quantile at critical ratio |
|---|---|---|---|
| 30% (0.30) | 13.45 | 15.92 | **12.01** |
| 50% (0.50) | 15.63 | 14.94 | **14.54** |
| 70% (0.70) | 17.81 | 13.96 | **13.43** |

Bootstrap 95% CIs for the cost difference of the quantile policy vs the sales-target
point forecast, per 100 units: -1.44 [-1.49; -1.38] at 30%, -1.09 [-1.17; -1.00] at 50%,
-4.37 [-4.53; -4.22] at 70%. Against the demand-target point forecast: -3.90, -0.40, -0.53,
all with CIs excluding zero.

![Newsvendor costs](reports/figures/newsvendor_costs.png)

What the quantile policy changes in practice (in-stock days):

| Margin | Fill rate | Share of ordered units written off |
|---|---|---|
| 30% | 76.2% | 8.4% |
| 50% | 85.5% | 14.5% |
| 70% | 92.5% | 22.7% |

As a robustness check, the same policies were scored on all test days against recovered
demand. The quantile policy is cheapest at 30% and 70% margin; at 50% it is slightly more
expensive than the demand-target point forecast (15.77 vs 15.49). Full numbers are in
`reports/metrics.json`.

## Limitations

- **Selection of in-stock days.** Days without a stockout are not a random sample: they
  tend to be days when demand was low relative to stock. This favours models that
  forecast low and likely explains part of the positive bias of the demand-target model.
- **Recovery assumptions.** The intraday profile is assumed stable across days (no
  weekday-specific profiles), and a stockout is assumed to lose demand rather than shift
  it to other hours or substitute products.
- **One test week.** The bootstrap resamples stores, not time periods; results for other
  seasons may differ.
- **Weather** is used as known in advance, which assumes an accurate weather forecast.
- **Costs** use a simplified newsvendor (no salvage value, no goodwill penalty,
  no shelf life beyond one day, no lead time) and relative units because sales are normalised.

## Possible extensions

- Weekday-specific intraday profiles and a probabilistic recovery model.
- Conformal calibration of the quantile forecasts.
- Comparison with the baselines from the dataset's technical report.

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py --data-dir data      # ~115 MB
python scripts/run_pipeline.py --data-dir data --out reports
pytest                                               # unit tests, no data needed
```

The full pipeline runs in about 6 minutes on a 4-core machine with 16 GB RAM.
LightGBM runs in deterministic mode; two consecutive runs produced identical metrics.

## Project structure

```
src/fresh_demand/
  data.py        loading, hourly arrays
  recovery.py    intraday profiles and latent demand recovery
  features.py    lag and calendar features for the 1-7 day forecast
  metrics.py     WAPE, bias, pinball loss, store-level bootstrap
  newsvendor.py  cost scenarios and order evaluation
  plots.py       report figures
scripts/
  download_data.py
  run_pipeline.py
tests/           unit tests for recovery, newsvendor and metrics
reports/         metrics.json and figures
```

## Data licence and citation

FreshRetailNet-50K is distributed under CC BY 4.0 by Dingdong-Inc.

Wang Y. et al. FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for
Latent Demand Recovery and Forecasting in Fresh Retail. arXiv:2505.16319, 2025.
