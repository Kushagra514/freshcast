"""Learned demand-recovery models, trained by self-supervised masking.

Why not a classical censored (Tobit) likelihood? A Tobit model needs a censoring *bound*: "demand
was at least X". Here, sales during an out-of-stock hour are ~0, so the bound says only
"demand >= 0", which carries no information. The informative signal is *when* the stock ran out,
but turning that into a likelihood needs opening inventory, which the dataset does not record.

Instead we train imputers the way masked models such as SAITS are trained: take days that were
fully in stock (so every hour's true demand is known), overlay a *real* stockout pattern copied
from a censored day, and learn to predict the hidden hours. Masks are real stockout patterns, not
random ones, so the model sees the same shapes it must fill at inference time (evening run-outs,
mid-day gaps).

Known bias (documented in README): fully-stocked days are themselves a selected sample, since
the busiest days are the ones that stock out. Pool-level shrinkage and the profile prior partly
offset this; the evaluation measures it with the same masking protocol.

Two learned imputers:
  * ``lgbm_imputer`` - LightGBM on hand-built per-hour context features.
  * ``mlp_imputer``  - a small PyTorch network over the whole 24-hour day (see recovery_nn.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import polars as pl

from freshcast.data import OPEN_HOURS, Panel
from freshcast.recovery import Profiles

TAU = 4.0
COV_COLS = ["discount", "holiday_flag", "activity_flag", "precpt", "avg_temperature"]
CAT_COLS = ["first_category_id", "second_category_id", "management_group_id", "city_id"]


@dataclass
class DayBatch:
    """A batch of (series, day) pairs with an observed hourly vector and an out-of-stock mask."""

    y_obs: np.ndarray  # [N, 24] observed sales (hidden hours set to 0)
    mask: np.ndarray  # [N, 24] 1 = hidden / out of stock
    rows: np.ndarray  # [N] series index
    days: np.ndarray  # [N] day index


def sample_masked_days(panel: Panel, fit_days: int, n: int, seed: int, pool: np.ndarray | None = None):
    """Clean days with real donor stockout masks applied. Returns (batch, y_true)."""
    rng = np.random.default_rng(seed)
    open_out = panel.stock[:, :fit_days, OPEN_HOURS].sum(axis=2)
    clean_idx = np.argwhere(open_out == 0) if pool is None else pool
    cens_idx = np.argwhere(open_out > 0)
    pick = clean_idx[rng.choice(len(clean_idx), size=min(n, len(clean_idx)), replace=False)]
    donor = cens_idx[rng.choice(len(cens_idx), size=len(pick), replace=True)]
    y_true = panel.sales[pick[:, 0], pick[:, 1]].astype(np.float32)
    mask = panel.stock[donor[:, 0], donor[:, 1]].astype(np.int8)
    return DayBatch(y_true * (1 - mask), mask, pick[:, 0], pick[:, 1]), y_true


def split_clean_pool(panel: Panel, fit_days: int, seed: int = 0, frac_train: float = 0.5):
    """Split fully-stocked (series, day) pairs into disjoint train / eval pools for the imputers."""
    open_out = panel.stock[:, :fit_days, OPEN_HOURS].sum(axis=2)
    clean_idx = np.argwhere(open_out == 0)
    rng = np.random.default_rng(seed)
    is_train = rng.random(len(clean_idx)) < frac_train
    return clean_idx[is_train], clean_idx[~is_train]


def hour_features(panel: Panel, prof: Profiles, b: DayBatch) -> tuple[pl.DataFrame, np.ndarray]:
    """One feature row per hidden hour. Returns (features, flat index into [N, 24])."""
    share = prof.share[b.rows]
    prior = prof.day_level[b.rows, b.days]
    instock = 1 - b.mask
    in_share = (share * instock).sum(1)
    obs_in = (b.y_obs * instock).sum(1)
    ps_level = (obs_in + TAU * prior) / (in_share + TAU)  # profile-scale estimate of the day level
    cum_obs = np.cumsum(b.y_obs * instock, axis=1) - b.y_obs * instock  # in-stock sales before hour h
    cum_share = np.cumsum(share * instock, axis=1) - share * instock
    masked_open = b.mask[:, OPEN_HOURS]
    onset = np.where(masked_open.any(1), masked_open.argmax(1) + OPEN_HOURS.start, 24)
    n_hidden_open = masked_open.sum(1)

    nidx, hidx = np.nonzero(b.mask)
    dows = ((panel.dates[b.days].astype("int64") - 4) % 7)[nidx]
    cols = {
        "hour": hidx.astype(np.int8),
        "dow": dows.astype(np.int8),
        "share_h": share[nidx, hidx],
        "hour_mean_h": prof.hour_mean[b.rows[nidx], hidx],
        "prior": prior[nidx],
        "prior_h": prior[nidx] * share[nidx, hidx],
        "ps_level": ps_level[nidx],
        "ps_h": ps_level[nidx] * share[nidx, hidx],
        "in_share": in_share[nidx],
        "obs_in": obs_in[nidx],
        "obs_before": cum_obs[nidx, hidx],
        "share_before": cum_share[nidx, hidx],
        "rate_before": cum_obs[nidx, hidx] / np.maximum(cum_share[nidx, hidx], 1e-3),
        "hours_since_onset": (hidx - onset[nidx]).astype(np.int8),
        "n_hidden_open": n_hidden_open[nidx].astype(np.int8),
        "long_level": prof.level[b.rows[nidx]],
    }
    for c in COV_COLS:
        cols[c] = panel.cov[c][b.rows[nidx], b.days[nidx]]
    for c in CAT_COLS:
        cols[c] = panel.ids[c].to_numpy()[b.rows[nidx]]
    df = pl.DataFrame(cols).with_columns(pl.col(pl.Float64).cast(pl.Float32))
    return df, nidx * 24 + hidx


class LGBMImputer:
    """Predicts hidden-hour demand as a multiple of the profile prior (scale-free target)."""

    params = dict(
        objective="l2",
        learning_rate=0.05,
        num_leaves=63,
        min_data_in_leaf=500,
        feature_fraction=0.8,
        bagging_fraction=0.7,
        bagging_freq=1,
        verbose=-1,
    )

    def __init__(self, rounds: int = 400):
        self.rounds = rounds
        self.booster: lgb.Booster | None = None

    @staticmethod
    def _scale(df: pl.DataFrame) -> np.ndarray:
        return df["prior_h"].to_numpy() + 1e-3

    def fit(self, panel: Panel, prof: Profiles, fit_days: int, pool: np.ndarray, n: int = 400_000, seed: int = 1):
        b, y_true = sample_masked_days(panel, fit_days, n, seed, pool)
        X, flat = hour_features(panel, prof, b)
        y = y_true.ravel()[flat]
        sc = self._scale(X)
        ds = lgb.Dataset(X.to_pandas(), y / sc, weight=sc, categorical_feature=CAT_COLS)
        self.booster = lgb.train(self.params, ds, self.rounds)
        return self

    def recover(self, panel: Panel, prof: Profiles, b: DayBatch) -> np.ndarray:
        """Recovered hourly demand [N, 24] (observed hours kept, hidden hours imputed)."""
        X, flat = hour_features(panel, prof, b)
        out = b.y_obs.astype(np.float32).copy().ravel()
        pred = np.maximum(self.booster.predict(X.to_pandas()), 0) * self._scale(X)
        out[flat] = np.maximum(out[flat], pred)
        return out.reshape(b.y_obs.shape)


def recover_panel_with(imputer, panel: Panel, prof: Profiles, chunk_days: int = 8) -> np.ndarray:
    """Apply a learned imputer to every real stockout in the panel -> recovered daily demand [S, D]."""
    S, D, _ = panel.sales.shape
    out = np.empty((S, D), dtype=np.float32)
    rows_all = np.arange(S)
    for d0 in range(0, D, chunk_days):
        ds = np.arange(d0, min(d0 + chunk_days, D))
        rows = np.repeat(rows_all, len(ds))
        days = np.tile(ds, S)
        mask = panel.stock[rows, days].astype(np.int8)
        y_obs = panel.sales[rows, days] * (1 - mask)
        observed_out = (panel.sales[rows, days] * mask).sum(1)  # small residual sales in stockout hours
        rec = imputer.recover(panel, prof, DayBatch(y_obs, mask, rows, days))
        total = np.maximum(rec.sum(1), y_obs.sum(1) + observed_out)
        out[rows, days] = total
    return out
