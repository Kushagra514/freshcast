"""Latent demand recovery: estimate what would have sold during out-of-stock hours.

Observed sales are *censored*: when a SKU is out of stock, recorded sales are ~0 even though
customers wanted it. Training a forecaster on censored sales teaches it that demand is lower
than it is, which leads to smaller orders, more stockouts, and a downward spiral.

Methods (all fitted on training days only, so nothing leaks from the evaluation week):

* ``observed``      - no recovery (the naive baseline).
* ``hour_mean``     - fill each out-of-stock hour with the series' average in-stock sales for that hour.
* ``profile_scale`` - (default) use the sales seen in the in-stock hours *of that same day* to infer
                      the day's demand level, via the series' intraday demand shape.
                      A rainy day where 30% of demand sold before 11am and then the SKU ran out
                      implies a much bigger day than the series' long-run average. Days that were
                      mostly out of stock carry little information, so the estimate is shrunk
                      towards the series' long-run level (a gamma-Poisson style posterior mean).

Notation: y = hourly sales [.., 24], s = hourly stock status (1 = out of stock),
p = intraday demand share of the series (sums to 1), L = series' typical daily demand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from freshcast.data import OPEN_HOURS, Panel

METHODS = ("observed", "hour_mean", "profile_scale")


@dataclass
class Profiles:
    share: np.ndarray  # [S, 24] intraday demand share, rows sum to 1
    hour_mean: np.ndarray  # [S, 24] mean sales in in-stock hours
    level: np.ndarray  # [S] typical daily demand when in stock
    day_level: np.ndarray  # [S, D] local prior: clean-day demand around day d (leave-one-out)


def fit_profiles(panel: Panel, fit_days: int, prior_days: float = 20.0, window: int = 7) -> Profiles:
    """Estimate intraday demand shapes from in-stock hours of the first ``fit_days`` days.

    Sparse series borrow strength from the same product across all stores
    (weight n_clean / (n_clean + prior_days)).
    """
    y = panel.sales[:, :fit_days].astype(np.float64)
    instock = 1 - panel.stock[:, :fit_days].astype(np.float64)

    hour_sum = (y * instock).sum(axis=1)  # [S, 24]
    hour_cnt = instock.sum(axis=1)
    hour_mean = np.divide(hour_sum, hour_cnt, out=np.zeros_like(hour_sum), where=hour_cnt > 0)

    # product-level shape: pool all stores selling the product
    prod = panel.ids["product_id"].to_numpy()
    _, inv = np.unique(prod, return_inverse=True)
    n_prod = inv.max() + 1
    p_sum = np.zeros((n_prod, 24))
    p_cnt = np.zeros((n_prod, 24))
    np.add.at(p_sum, inv, hour_sum)
    np.add.at(p_cnt, inv, hour_cnt)
    p_mean = np.divide(p_sum, p_cnt, out=np.zeros_like(p_sum), where=p_cnt > 0)
    global_mean = hour_sum.sum(0) / np.maximum(hour_cnt.sum(0), 1)

    def normalise(m: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        tot = m.sum(axis=-1, keepdims=True)
        return np.where(tot > 0, m / np.where(tot > 0, tot, 1), fallback / fallback.sum())

    share_global = global_mean / global_mean.sum()
    share_prod = normalise(p_mean, share_global)[inv]
    share_series = normalise(hour_mean, share_global)

    clean_days = (panel.stock[:, :fit_days, OPEN_HOURS].sum(axis=2) == 0).sum(axis=1)
    w = (clean_days / (clean_days + prior_days))[:, None]
    share = w * share_series + (1 - w) * share_prod
    share /= share.sum(axis=1, keepdims=True)

    # typical in-stock daily demand. Clean-day mean if available, else sum of hourly means.
    daily = y.sum(axis=2)
    clean = panel.stock[:, :fit_days, OPEN_HOURS].sum(axis=2) == 0
    clean_mean = np.divide((daily * clean).sum(1), clean.sum(1), out=np.zeros(len(daily)), where=clean.sum(1) > 0)
    level = np.where(clean.sum(1) >= 5, clean_mean, hour_mean.sum(1))
    day_level = local_level(daily * clean, clean, level, panel.n_days, window, prior_days=2.0)
    return Profiles(
        share.astype(np.float32), hour_mean.astype(np.float32), level.astype(np.float32), day_level.astype(np.float32)
    )


def local_level(
    clean_sales: np.ndarray, clean: np.ndarray, level: np.ndarray, n_days: int, window: int, prior_days: float
) -> np.ndarray:
    """Mean demand of fully-in-stock days within +-window of each day, excluding the day itself.

    Shrunk towards the long-run ``level`` with ``prior_days`` pseudo-observations. Only fitting days
    contribute, so evaluation days only ever see the past.
    """
    S, F = clean_sales.shape
    cs = np.concatenate([np.zeros((S, 1)), np.cumsum(clean_sales, 1)], 1)
    cc = np.concatenate([np.zeros((S, 1)), np.cumsum(clean, 1)], 1)
    d = np.arange(n_days)
    lo = np.clip(d - window, 0, F)
    hi = np.clip(d + window + 1, 0, F)
    tot = cs[:, hi] - cs[:, lo]
    cnt = cc[:, hi] - cc[:, lo]
    inside = d < F  # leave-one-out for fitting days
    own_s = np.zeros((S, n_days))
    own_c = np.zeros((S, n_days))
    own_s[:, inside] = clean_sales
    own_c[:, inside] = clean
    return (tot - own_s + prior_days * level[:, None]) / (cnt - own_c + prior_days)


def recover_hours(
    y: np.ndarray,
    s: np.ndarray,
    share: np.ndarray,
    hour_mean: np.ndarray,
    level: np.ndarray,
    method: str = "profile_scale",
    tau: float = 4.0,
) -> np.ndarray:
    """Recover hourly demand for a batch of days.

    y, s: [N, 24]; share, hour_mean: [N, 24]; level: [N]. Returns recovered hourly demand [N, 24].
    In-stock hours are always kept as observed; recovered values never go below observed sales.
    """
    out_mask = s.astype(bool)
    if method == "observed":
        return y.copy()
    if method == "hour_mean":
        return np.where(out_mask, np.maximum(y, hour_mean), y)
    if method != "profile_scale":
        raise ValueError(f"unknown method {method!r}")

    in_share = (share * ~out_mask).sum(axis=1)  # fraction of daily demand that falls in in-stock hours
    obs_in = (y * ~out_mask).sum(axis=1)
    # posterior-mean daily level: data term (obs_in / in_share) shrunk to the prior L with weight tau
    day_level = (obs_in + tau * level) / (in_share + tau)
    fill = day_level[:, None] * share
    return np.where(out_mask, np.maximum(y, fill), y).astype(np.float32)


def recover_panel(panel: Panel, profiles: Profiles, method: str = "profile_scale", **kw) -> np.ndarray:
    """Recovered daily demand [S, D] for every series and day (train and eval)."""
    S, D, H = panel.sales.shape
    out = np.empty((S, D), dtype=np.float32)
    for d in range(D):  # loop over days keeps peak memory at one [S, 24] slice
        rec = recover_hours(
            panel.sales[:, d],
            panel.stock[:, d],
            profiles.share,
            profiles.hour_mean,
            profiles.day_level[:, d],
            method,
            **kw,
        )
        out[:, d] = rec.sum(axis=1)
    return out


@dataclass
class CensoringEval:
    method: str
    wape_lost: float  # error on the volume that was hidden, relative to that volume
    wpe_lost: float  # bias on hidden volume (negative = under-recovery)
    wape_day: float  # error on the daily total
    n_days: int


def artificial_censoring_eval(
    panel: Panel,
    profiles: Profiles,
    fit_days: int,
    n: int = 200_000,
    seed: int = 0,
    methods: tuple[str, ...] = METHODS,
    **recover_kw,
) -> list[CensoringEval]:
    """True demand is never observed during real stockouts, so we can't score recovery directly.

    Instead take days that were fully in stock (ground truth known), overlay a *real* stockout
    pattern borrowed from a random censored day, hide those hours, and check how well each method
    reconstructs the hidden sales.
    """
    rng = np.random.default_rng(seed)
    open_out = panel.stock[:, :fit_days, OPEN_HOURS].sum(axis=2)
    clean_idx = np.argwhere(open_out == 0)
    cens_idx = np.argwhere(open_out > 0)
    pick = clean_idx[rng.choice(len(clean_idx), size=min(n, len(clean_idx)), replace=False)]
    donor = cens_idx[rng.choice(len(cens_idx), size=len(pick), replace=True)]

    y_true = panel.sales[pick[:, 0], pick[:, 1]].astype(np.float32)
    mask = panel.stock[donor[:, 0], donor[:, 1]].astype(np.int8)
    y_obs = y_true * (1 - mask)
    rows = pick[:, 0]
    hidden_true = (y_true * mask).sum(1)
    keep = hidden_true.sum()

    results = []
    for m in methods:
        rec = recover_hours(
            y_obs,
            mask,
            profiles.share[rows],
            profiles.hour_mean[rows],
            profiles.day_level[rows, pick[:, 1]],
            m,
            **(recover_kw if m == "profile_scale" else {}),
        )
        hidden_rec = (rec * mask).sum(1)
        results.append(
            CensoringEval(
                method=m,
                wape_lost=float(np.abs(hidden_rec - hidden_true).sum() / keep),
                wpe_lost=float((hidden_rec - hidden_true).sum() / keep),
                wape_day=float(np.abs(rec.sum(1) - y_true.sum(1)).sum() / y_true.sum()),
                n_days=len(pick),
            )
        )
    return results
