# FreshCast study guide

A walk through every part of the system in the order data flows through it. Each section covers
what the module does, why it was built that way, and the questions an interviewer is likely to
ask, with short answers. Read the code next to it: every claim here points at a file.

---

## 0. The problem in one paragraph

A quick-commerce dark store stocks a few thousand SKUs, many perishable (1–3 days of shelf life).
Every night a planner decides how much of each SKU to order for tomorrow. Order too little and
customers find the item missing: the sale is lost and they may churn. Order too much and it
rots. The catch is that **sales are not demand**. When an item sells out at 7 PM, the data shows
low sales, not high demand. A model trained on raw sales learns to under-order the very items
that run out, which causes more stockouts: a feedback loop. FreshCast:

1. recovers true demand,
2. forecasts it with honest uncertainty,
3. turns forecasts into orders that respect trucks, cold storage and case packs, and
4. proves the money impact in a simulator.

---

## 1. Data: `data.py`

- FreshRetailNet-50K: 50,000 store×SKU series, 90 train days + 7 eval days, **hourly** sales
  and **hourly stock status** (1 = out of stock). Plus discount, promotion and holiday flags,
  and weather.
- Stored as dense tensors `[series, day, hour]` (float32 / int8). An npz cache cuts load time
  from ~60 s and 8 GB peak to 1 s and 0.8 GB.
- `validate()` is a data contract (non-negative sales, stock in {0,1}, no NaNs). It runs before
  anything else in the nightly job.

**Q: Why tensors and not a dataframe?** Most operations are per-hour vectorised maths across
50k series (shares, masks, cumulative sums). A `[S, D, 24]` array makes them one numpy line and
roughly 100× faster than group-bys.

**Q: How bad is censoring?** In open hours, 21% of SKU-hours are out of stock; at 8–10 PM about
40%. Evening demand is the most hidden.

---

## 2. Demand recovery: `recovery.py`, `recovery_ml.py`, `recovery_nn.py`

### Phase-1 method: profile-scale
For each series, learn an intraday **share** curve: what fraction of a day's demand falls in
each hour. It's a blend of the series' own curve and its product's curve, shrunk when the
series has little data. On a censored day, the in-stock hours reveal the day's level:
`level = observed_in_stock_sales / share_of_in_stock_hours`. That level fills the hidden
hours. With few in-stock hours the estimate is noisy, so it is shrunk toward a local
leave-one-out prior (the series' mean on nearby clean days) with weight τ = 4:
`level = (obs_in + τ·prior) / (in_share + τ)`.

### Phase-2: learned imputers
**Self-supervised trick:** take fully-stocked days (where we know true demand for every hour),
paste on a *real* stockout pattern from another series-day (a "donor mask"), hide those
hours, and train a model to predict them. This is how SAITS / masked autoencoders train. The
mask distribution matches reality, so the training task matches the real task.
- `LGBMImputer`: one row per hidden hour. Features: hour, day of week, share, prior, the
  profile-scale estimate, sales observed before the stockout began, hours since onset,
  covariates, category. The target is divided by the prior (scale-free) and weighted by the
  prior, so the l2 loss matches volume-weighted error.
- `MLPImputer`: a residual MLP with a category embedding. It draws fresh donor masks every
  epoch, a form of augmentation.

### How recovery is evaluated (the most important design choice)
You can't score recovery on real stockouts: the truth is unknown. So evaluation uses the same
masking on a **disjoint** pool of clean days. Metrics:
- **WAPE on hidden hours.** Reported for short gaps (< 3 h) and long gaps separately.
- **Bias.** Systematic under- or over-recovery is what hurts ordering.

| method | hidden-hour WAPE | bias |
|---|---|---|
| observed (do nothing) | 1.000 | −100% |
| hour-mean | 0.499 | +11.9% |
| profile-scale | 0.438 | −1.8% |
| **LightGBM imputer** | **0.410** | −0.4% |
| MLP imputer | 0.431 | −0.2% |

**Q: Why not a Tobit / censored-likelihood model?** Tobit needs the censoring point: the
inventory level at which sales were capped. The dataset doesn't record opening inventory, and
sales during stockout hours are ≈0. So the likelihood degenerates and the model isn't
identifiable. The masking approach needs no inventory data.

**Q: Isn't masking clean days biased? Clean days may be low-demand days.** Yes. Items that
never stock out tend to be slower movers or better-stocked. That's a real selection effect,
and it's listed under caveats. The leave-one-out local prior limits it, because it anchors to
the same series' nearby days.

**Q: Why did LightGBM beat the MLP?** Tabular features with strong, hand-made signals (the
profile-scale estimate is already a good prior). Gradient boosting wins on tabular data unless
the network gets raw sequences and lots of tuning.

---

## 3. Forecasting: `features.py`, `models.py`

- **Direct multi-horizon global model.** One LightGBM for all 50k series and all horizons
  h = 1..7 (h is a feature). "Direct" means no recursion, so errors don't compound.
- **Scale-free target.** Predict `y / (rm28 + ε)`, where rm28 is the 28-day mean, and weight
  each row by `rm28 + ε`. The L1 loss on the scaled target, weighted that way, equals WAPE on
  the original scale. The model optimises exactly the metric we report.
- **Dropped store_id / product_id.** High-cardinality categoricals overfit (validation WAPE
  33.9 → 32.7 after dropping them). Their information still enters through lags and rolling means.
- Features: 14 lags, rolling means and std, zero fraction, raw-sales rolling mean (so the model
  sees censoring), recent stockout fraction, day of week, and **known-future covariates**
  (target-day discount, promo, holiday and weather; in production, weather would be a forecast).

**Q: Why recovered target but evaluate on raw sales?** On fully-stocked days, sales = demand,
so those days are an unbiased evaluation set. Raw-target models look fine on overall WAPE
because they learn censored behaviour. On clean days they are biased low (−7.5%), and that
bias is what causes stockouts.

### Phase 3: rolling backtest: `backtest.py`
Five forecast weeks (starting days 62, 69, 76, 83, 90). Everything is refitted with only the
past each time. Models: LightGBM raw/recovered, **N-HiTS** (`neural.py`: a deep global model
with multi-rate pooling), and **Chronos-2** (`foundation.py`: a pretrained time-series
foundation model, zero-shot).
- **Ensemble weights** come from the previous week only, never the week being scored.
- **MinT reconciliation** (`reconcile.py`). Forecasts at series, store, city and total level
  should add up. MinT-WLS finds the adjusted bottom forecasts closest to all base forecasts,
  weighting each by its inverse error variance. With 50k series, the normal equations are
  solved by preconditioned conjugate gradient rather than inverting a 50k × 50k matrix.

**Q: What does a foundation model add here?** It gives a strong zero-shot baseline with no
training. It's useful for new SKUs (cold start) and as an ensemble member with different
errors. On CPU it's slow (~11 min per 50k-series week), which is a real production cost.

**Q: Why is one backtest week not enough?** Week-to-week variance between models is often
larger than the gap between them. Five origins show whether a win is consistent.

---

## 4. Uncertainty: `calibrate.py`

**Split conformal** quantiles. Residuals `(actual − pred) / scale` on a calibration week are
grouped into 5 volume buckets. The α-quantile of the residuals, with the finite-sample
correction, gives `pred + q_α · scale`. Coverage is guaranteed on average if the calibration and
test weeks are exchangeable.

**Q: Why not quantile regression directly?** You could, but you'd need one model per α, and it
still mis-calibrates. Conformal wraps any point model and lets us tune α against profit
later, without retraining.

---

## 5. Decisions: `simulate.py`, `optimize.py`, `markdown.py`

### Simulator
FIFO inventory with shelf life L (units expire after L days), daily order-up-to policy, lost
sales (no backorders in quick commerce).
`profit = price·sold − cost·ordered − goodwill·lost + cost·leftover`.
Truth is recovered demand: raw sales would make any policy that stocks more look pointless,
because censored days never show the extra demand.

**Newsvendor.** For L = 1 the optimal order quantile is the critical ratio
`(price − cost + goodwill) / (price + goodwill)`. With L > 1 leftovers carry over, so the
best α is higher. We **tune α on the validation week** rather than trusting the formula.

### Capacity MIP: `optimize.py`
Per store: integer case-packs n_i, with truck volume and cold-storage limits. Objective: mean
profit over 30 demand scenarios (sample average approximation). The variables sold and left
per scenario linearise `min(stock, demand)`. Solved with HiGHS through `scipy.optimize.milp`.
Compared with "order unconstrained, then cut everything pro-rata", the MIP cuts the SKUs with
the lowest marginal value per unit of capacity first.

### Markdowns: `markdown.py`
Estimate price elasticity per category with a fixed-effects log-log regression (within-series
demeaning removes each series' baseline). Each evening, for units expiring tomorrow, pick a
price ratio r to maximise `r·min(q_old, D·r^β) − min(q_old, D)`: extra revenue minus
cannibalised full-price sales. A stress test runs decisions with the estimated β while
customers respond with 0.5× or 1.5× that β.

**Q: Is the elasticity causal?** No. Discounts weren't randomised, so it's observational and
probably biased toward zero. Production would confirm it with store-level price tests. The
stress test shows how wrong β can be before markdowns stop paying.

---

## 6. Decision-focused learning: `dfl.py`

Predict-then-optimise gives every SKU the same α. DFL learns a per-SKU-day correction to the
order level by **back-propagating profit through a differentiable simulator**. `min` and
`max(·, 0)` are replaced with softplus-smoothed versions whose sharpness is annealed, so by the
end the training objective matches the real simulator. A unit test checks that the smooth
simulator equals the exact one at high sharpness. Trained on backtest weeks 69 and 76,
early-stopped on week 83, scored once on week 90.

**Q: Why initialise at predict-then-optimise?** The last layer is zero-initialised, so training
starts exactly at the PTO policy and can only move away when the profit gradient says so. That
makes the method safe: worst case, it does nothing.

**Q: What is the bug the unit test caught?** The sharpness tensor was `[N, 1]`, and broadcasting
against `[N]` silently made every intermediate `[N, N]`. The simulation was wrong by a factor
of N. A test against a reference implementation caught it immediately.

### Cost sensitivity: `experiments/cost_sensitivity.py`
Prices and costs aren't in the data. Sweep unit cost (0.5–0.8), goodwill (0–0.6) and shelf life
(1–3 days). Re-tune every policy per scenario on validation, then score on test. The headline
holds only if the recovered-demand policy wins across most of the grid.

---

## 7. Production: `orchestration.py`, `tracking.py`, `api.py`, `monitoring.py`, `dashboard.py`

- **Dagster** assets: `raw_panel → nightly_plan → drift_report`, plus a weekly backtest.
  Schedules run at 01:30 and 03:00 Monday IST. Assets (not tasks) make lineage visible: you can
  see which data produced which plan.
- **MLflow** logs every run's params, metrics, reports and git SHA.
- **FastAPI**: `/forecast/{store}/{sku}` returns P10/P50/P90 plus the order-up-to level;
  `/whatif` changes discount, rain, holiday or promo for chosen days and re-scores the same
  production model with the same calibrator, so answers match the nightly plan.
- **Monitoring**: PSI for input drift (< 0.1 stable, 0.1–0.25 watch, > 0.25 investigate) and
  forecast bias by city and category on fully-stocked days. An overall WAPE can hide one city
  being 15% under-forecast.
- **Streamlit dashboard** calls the API, so it shows exactly what production serves.
- **Docker / compose** run the API and dashboard as separate services.

**Q: How would this scale to 500k series?** Steps 1–4 are embarrassingly parallel by store, so
they shard by city. LightGBM trains on a sample of series-origins (it already uses only ~13
origins). Chronos inference needs a GPU or only runs for cold-start SKUs. The MIP is per store,
so it parallelises trivially.

**Q: What would you do first in a real company?** Get opening inventory and price data, which
makes Tobit identifiable and elasticities causal. Then run an A/B test on stores, recovered
policy versus the current one, measuring availability, waste and profit.
