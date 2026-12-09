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

## Results (official eval week, never used for any fitting or tuning)

| Model | WAPE, fully-stocked days ↓ | Bias, fully-stocked days | WAPE vs raw sales ↓ |
|---|---|---|---|
| Seasonal naive | 39.0% | −0.4% | 41.8% |
| 7-day moving average | 32.6% | −1.0% | 36.1% |
| LightGBM on raw sales | 30.1% | −7.5% | **32.7%** |
| **LightGBM on recovered demand** | **28.6%** | +5.4% | 33.5% |

*Fully-stocked days* (58% of SKU-days) are the only days where recorded sales equal true demand, so they
are the fair test. Scored against raw sales, which includes the censored days, the recovered-demand
model is penalised for predicting demand that couldn't be sold.

**Simulated eval week across all 50,000 SKU-stores** (2-day shelf life, policies tuned on the validation week):

| Policy | Availability | Waste | Profit vs heuristic |
|---|---|---|---|
| Heuristic: k × 7-day average | 92.6% | 2.3% | baseline |
| LightGBM raw + conformal quantile | 95.8% | 2.7% | +6.7% |
| **LightGBM recovered + conformal quantile** | **98.3%** | 3.3% | **+10.4%** |

![Simulation](reports/fig_simulation.png)

> Numbers above are from the phase-1 run. `reports/results.json` is the source of truth; re-run to reproduce.

## How it works

```
hourly sales + stock status
   │
   ├─ 1. Demand recovery (recovery.py)
   │     intraday demand shape × local leave-one-out level prior, shrunk with the same day's
   │     in-stock sales  →  estimated demand during out-of-stock hours
   │
   ├─ 2. Global forecasting (features.py, models.py)
   │     direct multi-horizon LightGBM (h = 1..7), scale-free target, volume-weighted L1 (= WAPE),
   │     lags / rolling stats / same-weekday means / stockout history / promo & weather covariates
   │
   ├─ 3. Calibration (calibrate.py)
   │     split-conformal residual quantiles by volume bucket → any quantile, coverage-checked
   │
   ├─ 4. Ordering (pipeline.py)   order-up-to level = conformal quantile at a cost-tuned alpha
   │
   └─ 5. Simulation (simulate.py)  FIFO stock, shelf-life expiry, lost sales, profit in money
```

### Things worth knowing (each was measured, not assumed)

- **Testing the recovery.** True demand is never observed during a stockout. So take fully-stocked
  days, overlay a *real* stockout pattern copied from another day, hide those hours, and see whether
  each method recovers them. Results on 200K days:
  doing nothing loses 100% of the hidden volume; filling with the hourly average over-recovers (+12%
  bias); FreshCast's profile method is nearly unbiased (−1.6%).
- **The same day's in-stock hours add little.** Shrinkage sweeps showed a good *local* demand level
  (clean days within ±7 days, leave-one-out) beats inferring the level from the few in-stock hours of the
  censored day. Hourly sales are too noisy.
- **High-cardinality IDs overfit.** Store and product IDs as LightGBM categoricals dominated importance,
  and validation WAPE got worse. Dropping them (level comes from lags) improved WAPE by 1.2 points.
- **Validation protocol.** Recovery profiles, models, conformal residuals and the policy knobs
  (order quantile, heuristic multiplier) are all fitted on days < 83 and tuned on days 83–89. The
  model is then refit on all 90 days and scored once on the eval week.

### Honest caveats

- **The simulator's truth is partly our own estimate.** The main simulation uses recovered demand as
  truth, which favours the recovery-based policy. Scored against raw sales (a lower bound on demand),
  the recovered policy's profit is slightly *below* the raw policy's. Both are reported in `results.json`.
- **Eval-week bias flipped sign.** The recovered model was unbiased in validation (−0.2%) but +5.4% on
  the eval week. That week was unusually close to the trailing averages: even naive models were
  unbiased there, but −10% in validation. One week is a small sample; rolling multi-week backtests
  are on the roadmap.
- **Weather is treated as known.** Target-day weather uses the realised values, standing in for a
  next-day forecast.
- **Economics are assumptions.** The data is anonymised, with no prices, costs or shelf lives.
  Defaults: price 1, unit cost 0.70, lost-sale goodwill 0.30, shelf life 2 days. Results for 1- and
  3-day shelf life are in `results.json`.
- **Paper comparison.** The FreshRetailNet paper reports TFT WAPE 31.75% (raw) → 29.02% (with TimesNet
  recovery), but its exact evaluation set isn't clear enough to claim a like-for-like win.

## Run it

```bash
uv sync
./scripts/download_data.sh            # ~115 MB from Hugging Face
uv run python -m freshcast.pipeline   # ~25 min on a 12-core laptop, CPU only
uv run python -m freshcast.report     # charts into reports/
uv run pytest -q
```

Outputs: `reports/results.json`, `reports/*.png`, and `data/outputs/eval_week_forecast.parquet`
(P10/P50/P90 plus recommended order-up-to level per SKU-store-day).

## Layout

```
src/freshcast/
  data.py        dense [series, day, hour] tensors + data contracts + npz cache
  recovery.py    demand recovery + hidden-stockout evaluation
  recovery_ml.py / recovery_nn.py   learned imputers (LightGBM, masked MLP)      [phase 2]
  features.py    direct multi-horizon feature builder
  models.py      baselines + global LightGBM
  calibrate.py   split-conformal quantiles
  optimize.py    capacity-constrained ordering MIP (HiGHS)                       [phase 4]
  simulate.py    shelf-life inventory simulator
  pipeline.py    end-to-end run with validation → test protocol
  report.py      charts
  experiments/   benchmarks for each phase
tests/           unit tests (metrics, recovery invariants, simulator, conformal, MIP)
```

## Roadmap

- [x] **Phase 1:** recovery, global LightGBM, conformal quantiles, shelf-life simulator
- [ ] **Phase 2:** learned recovery (LightGBM and masked-MLP imputers) on the same hidden-stockout test
- [ ] **Phase 3:** Chronos-2 / TimesFM, N-HiTS, ensemble, MinT reconciliation, rolling multi-week backtests
- [ ] **Phase 4:** capacity-constrained ordering (truck, cold storage, case packs) as a MIP; markdowns for near-expiry stock
- [ ] **Phase 5:** decision-focused learning (train on the cost of the orders) and cost-sensitivity analysis
- [ ] **Phase 6:** Dagster schedule, MLflow, FastAPI what-if endpoint, drift monitoring, planner dashboard
