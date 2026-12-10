# FreshCast

**Censored-demand forecasting and shelf-life-aware replenishment for 10-minute grocery dark stores.**

Every night, a quick-commerce company has to decide how much milk, coriander and bread to send to
each of thousands of dark stores. Order too little and the customer switches apps within seconds.
Order too much and perishables expire, which wastes money and, in India, has led state food regulators
to suspend dark-store licences.

The hard part is that **sales data lies**. When a SKU sells out at 7 PM, recorded sales after 7 PM
are zero, but demand is not. A model trained on raw sales learns that "nobody buys at 8 PM", orders
less, causes more stockouts, and spirals down. FreshCast recovers the demand hidden by stockouts,
forecasts it with calibrated uncertainty, and turns the forecast into orders that account for shelf
life and capacity. Every choice is scored in money, not just forecast error.

![Stockouts climb all evening](reports/fig_hourly_stockouts.png)

## Data

[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) (Dingdong, CC BY 4.0,
[paper](https://arxiv.org/abs/2505.16319)). Dingdong runs "front warehouses", the same model as Indian
dark stores, with ~30-minute delivery.

- 50,000 store × product series, 898 stores, 18 cities, 863 perishable SKUs
- 90 training days (28 Mar to 25 Jun 2024) plus an official 7-day eval week
- **Hourly sales and hourly in-stock / out-of-stock status**, plus discount, holiday, promotion and weather
- In operating hours (6:00–22:59), 21% of SKU-hours are out of stock; by 8–10 PM it is ~39–42%

## Results

### Forecast accuracy, official eval week (never used for fitting or tuning)

| Model | WAPE, fully-stocked days ↓ | Bias, fully-stocked days | WAPE vs raw sales |
|---|---|---|---|
| Seasonal naive | 39.0% | -0.4% | 41.8% |
| 7-day moving average | 32.6% | -1.0% | 36.1% |
| LightGBM on raw sales | 30.1% | -7.5% | 32.6% |
| **LightGBM on recovered demand** | 28.4% | +4.4% | 33.1% |

*Fully-stocked days* (58% of SKU-days) are the only days where recorded sales equal true demand, so
they are the fair test. Scored against raw sales, which includes the censored days, the recovered-demand
model is penalised for predicting demand that couldn't be sold.

### Rolling-origin backtest: 5 weekly origins, refit at each

Clean-day WAPE for the 7 days after each origin; every model is refit on the days before it. Takes
97 min on a laptop (RTX 3050 for Chronos-2 and N-HiTS).

| Model | day 62 | day 69 | day 76 | day 83 | day 90 |
|---|---|---|---|---|---|
| LightGBM, raw sales | 30.2% | 32.7% | 30.3% | 30.8% | 29.8% |
| LightGBM, recovered demand | 32.3% | 33.5% | 30.5% | 29.1% | 28.2% |
| N-HiTS | 34.6% | 35.7% | 34.6% | 30.8% | 29.1% |
| Chronos-2 (zero-shot) | – | – | – | 31.5% | 30.4% |
| Ensemble (val-weighted) | – | 33.3% | 30.6% | 29.1% | 27.8% |
| Ensemble + MinT | – | 33.6% | 30.7% | 29.1% | 27.8% |

- **Recovered vs raw is a wash on average** (30.7% vs 30.8%
  over 5 weeks). The trend matters more: recovery loses at early origins (less clean history to learn
  the recovery from) and wins by 1.6–1.7 points at the two latest ones.
- **The ensemble is the best model when it has a validation week to set its weights**: 27.8% at day 90.
  MinT reconciliation keeps SKU-level accuracy unchanged while making store and city totals coherent.
- **Chronos-2 zero-shot is competitive at aggregate level, not at SKU level.** Forecasting store and city
  totals directly, it beats LightGBM bottom-up in 3 of 5 weeks. At SKU level it trails by 2 points.

<details><summary>Store / city totals: direct vs bottom-up</summary>

| Level | Week | Chronos-2 direct | LightGBM bottom-up | Ensemble + MinT bottom-up |
|---|---|---|---|---|
| store | day 62 | 7.6% | 8.8% | – |
| city | day 62 | 5.5% | 6.8% | – |
| store | day 69 | 11.0% | 9.8% | 10.0% |
| city | day 69 | 9.4% | 7.8% | 8.2% |
| store | day 76 | 7.7% | 10.1% | 9.5% |
| city | day 76 | 5.2% | 8.4% | 7.7% |
| store | day 83 | 13.4% | 13.1% | 13.1% |
| city | day 83 | 12.4% | 11.7% | 11.7% |
| store | day 90 | 8.0% | 8.8% | 8.5% |
| city | day 90 | 6.1% | 6.7% | 6.4% |

</details>

### Ordering decisions, simulated on the eval week across all 50,000 SKU-stores

Policies are tuned on the validation week. Each is scored twice: against recovered demand (our estimate
of the truth) and against raw sales (a lower bound on demand).

| Shelf life | Truth | Policy | Availability | Waste | Profit vs heuristic |
|---|---|---|---|---|---|
| 1d | recovered demand | Heuristic: k × 7-day avg | 86.4% | 18.6% | baseline |
| 1d | recovered demand | LightGBM raw + conformal | 85.8% | 14.3% | +43.4% |
| 1d | recovered demand | **LightGBM recovered + conformal** | 89.3% | 15.0% | +57.0% |
| 1d | raw sales | Heuristic: k × 7-day avg | 89.3% | 25.7% | baseline |
| 1d | raw sales | LightGBM raw + conformal | 89.1% | 21.6% | +227.9% |
| 1d | raw sales | **LightGBM recovered + conformal** | 91.5% | 23.1% | +193.2% |
| 2d | recovered demand | Heuristic: k × 7-day avg | 96.3% | 4.9% | baseline |
| 2d | recovered demand | LightGBM raw + conformal | 96.2% | 2.7% | +8.6% |
| 2d | recovered demand | **LightGBM recovered + conformal** | 97.5% | 2.3% | +13.5% |
| 2d | raw sales | Heuristic: k × 7-day avg | 97.4% | 9.3% | baseline |
| 2d | raw sales | LightGBM raw + conformal | 97.2% | 6.1% | +16.8% |
| 2d | raw sales | **LightGBM recovered + conformal** | 98.1% | 6.2% | +19.1% |
| 3d | recovered demand | Heuristic: k × 7-day avg | 97.4% | 0.9% | baseline |
| 3d | recovered demand | LightGBM raw + conformal | 98.0% | 0.7% | +5.6% |
| 3d | recovered demand | **LightGBM recovered + conformal** | 98.8% | 0.6% | +8.7% |
| 3d | raw sales | Heuristic: k × 7-day avg | 98.3% | 2.4% | baseline |
| 3d | raw sales | LightGBM raw + conformal | 98.5% | 2.1% | +8.1% |
| 3d | raw sales | **LightGBM recovered + conformal** | 99.1% | 2.2% | +9.8% |

The recovered-demand policy beats the heuristic at every shelf life and under both truths. Against the
raw-sales LightGBM policy it wins under recovered truth, but loses slightly under raw-sales truth with a
1-day shelf life. (With a 1-day shelf life the heuristic barely makes money, so its percentages are large.)

**Cost sensitivity (35 scenarios: unit cost × goodwill × shelf life).** The recovered policy beats the
heuristic in 35/35
(median +13.5%) under recovered truth, and in
32/33 under raw-sales
truth. It beats the raw-sales policy in 35/35
and 24/34 scenarios respectively.
(Scenarios where the heuristic's profit is ≤ 0 are dropped from the ratio.)

### Decision-focused learning vs predict-then-optimise

A small network adjusts the 7 daily order-up-to levels per SKU, trained end to end through a
differentiable copy of the inventory simulator (softplus-smoothed min and max, sharpness annealed).
Trained on the weeks from days 69 and 76, early-stopped on day 83, tested on the eval week.

| Truth | Policy | Availability | Waste | Profit vs heuristic |
|---|---|---|---|---|
| recovered | Heuristic | 96.3% | 4.9% | baseline |
| recovered | Predict-then-optimise (conformal quantile) | 98.5% | 3.2% | +11.8% |
| recovered | Decision-focused (differentiable simulator) | 98.4% | 3.4% | +12.3% |
| raw sales | Heuristic | 97.4% | 9.3% | baseline |
| raw sales | Predict-then-optimise (conformal quantile) | 98.8% | 7.8% | +11.7% |
| raw sales | Decision-focused (differentiable simulator) | 98.8% | 8.4% | +11.6% |

**DFL does not beat a well-tuned predict-then-optimise policy here.** An earlier run showed DFL at +11%
over PTO, but that came from a bug in the evaluation, not from learning. Leftover stock at the end of
the test week was refunded at full cost. DFL learned to dump orders into the last days, finished with 5×
the normal inventory, and had its waste written off for free. Now leftover stock is credited only up to
one day's demand (the rest would expire with a 2-day shelf life) in both simulators. With that fix the
gap disappears, and a regression test (`test_end_of_window_overstock_is_not_refunded`) keeps it closed.

### Capacity-constrained ordering (MIP)

When the van or cold room can't take every order, a sample-average-approximation MIP (HiGHS, 30 demand
scenarios, case packs) chooses which SKUs to short. The baseline cuts every order pro rata. Results on
120 stores (6,186 series):

| Capacity (share of unconstrained orders) | Pro-rata cut | MIP (SAA, HiGHS) | Fill pro-rata → MIP |
|---|---|---|---|
| 100% | -0.8% | -1.3% | 96.2% → 97.1% |
| 90% | -5.1% | -1.7% | 93.5% → 95.8% |
| 80% | -14.3% | -5.9% | 88.8% → 92.9% |
| 70% | -30.7% | -15.9% | 81.1% → 87.8% |

The MIP loses half as much profit as pro-rata cuts once capacity binds. With no constraint it is
slightly worse than the plain quantile policy, because it optimises sampled scenarios and rounds to case
packs.

### Markdowns for near-expiry stock

Stock on its last day gets a discount chosen from a price elasticity, estimated per category with
store × SKU fixed effects plus promotion and holiday controls (median about −1.8).

| Shelf life | Profit change | Waste rate, no markdown → markdown | If elasticity is 0.5× / 1.5× the estimate |
|---|---|---|---|
| 2d | +0.1% | 2.3% → 2.0% | -0.3% / +0.4% |
| 3d | +0.1% | 0.6% → 0.5% | -0.0% / +0.2% |

**Markdowns cut waste but barely move profit.** Inventory is already tight under the conformal policy,
so little stock reaches its last day. The result also depends on the elasticity estimate: if true
elasticity is half the estimate, markdowns lose money.

## How it works

```
hourly sales + stock status
   │
   ├─ 1. Demand recovery (recovery.py, recovery_ml.py)
   │     LightGBM imputer over hour, weekday, local clean-day level, in-stock hours of the same day
   │     →  estimated demand during out-of-stock hours (profile method kept as a baseline)
   │
   ├─ 2. Forecasting (features.py, models.py, neural.py, foundation.py)
   │     direct multi-horizon LightGBM (h = 1..7, scale-free target, volume-weighted L1 = WAPE),
   │     N-HiTS, Chronos-2 zero-shot; simplex-weighted ensemble; MinT-WLS reconciliation (reconcile.py)
   │
   ├─ 3. Calibration (calibrate.py)
   │     split-conformal residual quantiles by volume bucket → any quantile, coverage-checked
   │
   ├─ 4. Ordering (pipeline.py, optimize.py, dfl.py, markdown.py)
   │     order-up-to = conformal quantile at a cost-tuned alpha; MIP under capacity;
   │     decision-focused variant; last-day markdowns
   │
   ├─ 5. Simulation (simulate.py)  FIFO stock, shelf-life expiry, lost sales, profit in money
   │
   └─ 6. Ops (orchestration.py, tracking.py, monitoring.py, api.py, dashboard.py)
         Dagster assets and nightly schedule, MLflow, PSI drift and bias alerts, FastAPI what-if, Streamlit
```

### Things worth knowing (each was measured, not assumed)

- **Testing the recovery.** True demand is never observed during a stockout. So take fully-stocked
  days, overlay a *real* stockout pattern copied from another day, hide those hours, and see whether
  each method recovers them. Bias on the hidden hours: doing nothing −100%, hourly average +11.9%,
  profile method −1.8%, **LightGBM imputer −0.4%** (hidden-hour WAPE 41.0% vs 43.8% for the profile method).
- **High-cardinality IDs overfit.** Store and product IDs as LightGBM categoricals dominated importance,
  and validation WAPE got worse. Dropping them (level comes from lags) improved WAPE by 1.2 points.
- **Validation protocol.** Recovery, models, conformal residuals and policy knobs are all fitted on
  days < 83 and tuned on days 83–89. The model is then refit on all 90 days and scored once on the eval week.
- **Evaluation can be gamed by the thing being evaluated.** See the DFL section above. The end-of-horizon
  stock value is now part of the simulator contract and is tested.

### Honest caveats

- **The simulator's truth is partly our own estimate.** That's why every decision result is reported
  under both recovered demand and raw sales.
- **Economics are assumptions.** The data is anonymised, with no prices, costs or shelf lives. Defaults:
  price 1, unit cost 0.70, lost-sale goodwill 0.30, shelf life 2 days. The cost sweep above shows how
  far the conclusions hold.
- **Weather is treated as known.** Target-day weather uses the realised values, standing in for a
  next-day forecast.
- **Elasticity is observational.** Discounts in the data aren't randomised. Controls reduce confounding
  but don't remove it; some categories still hit the −4 clip.
- **Paper comparison.** The FreshRetailNet paper reports TFT WAPE 31.75% (raw) → 29.02% (with TimesNet
  recovery), but its exact evaluation set isn't clear enough to claim a like-for-like win.

## Run it

```bash
uv sync
./scripts/download_data.sh            # ~115 MB from Hugging Face
uv run python -m freshcast.pipeline   # ~25 min on a 12-core laptop, CPU only
uv run python -m freshcast.report     # charts into reports/
uv run pytest -q                      # 24 tests
./run_all.sh                          # everything incl. backtest + benchmarks, ~2–3 h
```

Outputs: `reports/results.json`, `reports/*.png`, and `data/outputs/eval_week_forecast.parquet`
(P10/P50/P90 plus recommended order-up-to level per SKU-store-day).

## Layout

```
src/freshcast/
  data.py          dense [series, day, hour] tensors + data contracts + npz cache
  recovery.py      profile recovery + hidden-stockout evaluation
  recovery_ml.py / recovery_nn.py   learned imputers (LightGBM, masked MLP)
  features.py      direct multi-horizon feature builder
  models.py        baselines + global LightGBM
  neural.py        N-HiTS (neuralforecast, GPU if available)
  foundation.py    Chronos-2 zero-shot
  reconcile.py     MinT-WLS reconciliation (blend weights live in backtest.py)
  metrics.py       WAPE / bias / MASE / pinball
  calibrate.py     split-conformal quantiles
  simulate.py      shelf-life inventory simulator (+ terminal stock value)
  optimize.py      capacity-constrained ordering MIP (HiGHS)
  dfl.py           differentiable simulator + decision-focused order network
  markdown.py      elasticity estimation + markdown simulation
  pipeline.py      end-to-end run with validation → test protocol
  backtest.py      rolling-origin backtest with per-week checkpoints
  monitoring.py / tracking.py / orchestration.py   drift, MLflow, Dagster
  api.py / dashboard.py   FastAPI what-if, Streamlit planner view
  experiments/     capacity, markdown, cost-sensitivity, DFL benchmarks
tests/             unit tests (metrics, recovery, simulator, conformal, MIP, DFL twin, API)
```

## Roadmap

- [x] **Phase 1:** recovery, global LightGBM, conformal quantiles, shelf-life simulator
- [x] **Phase 2:** learned recovery (LightGBM and masked-MLP imputers) on the same hidden-stockout test
- [x] **Phase 3:** Chronos-2, N-HiTS, ensemble, MinT reconciliation, rolling multi-week backtest
- [x] **Phase 4:** capacity-constrained ordering MIP; markdowns for near-expiry stock
- [x] **Phase 5:** decision-focused learning; cost-sensitivity analysis
- [x] **Phase 6:** Dagster schedule, MLflow, FastAPI what-if endpoint, drift monitoring, planner dashboard, Docker
- [ ] Probabilistic DFL (train the quantile, not a level adjustment); multi-echelon (warehouse → store)
