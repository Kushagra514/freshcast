"""Direct multi-horizon feature builder for global (cross-series) forecasting models.

One row = (series, forecast origin o, horizon h). The model sees only information available at
the end of day o, plus "known-in-advance" covariates for the target day t = o + h
(planned discount/promotion, holiday calendar, and the weather forecast, approximated here by
the realised weather; see README for that caveat).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from freshcast.data import OPEN_HOURS, Panel

CAT_FEATURES = [
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
]
N_LAGS = 14
EPS = 0.05


def _window_mean(x: np.ndarray, end: int, n: int) -> np.ndarray:
    return x[:, max(end - n + 1, 0) : end + 1].mean(axis=1)


def build(panel: Panel, target: np.ndarray, origins: list[int], horizons: range = range(1, 8)) -> pl.DataFrame:
    """target: [S, D] daily series the model learns from (raw sales or recovered demand).

    Rows whose target day lies beyond the panel are still built (y = NaN) so the same code
    produces training data and the final forecast frame.
    """
    S, D = target.shape
    raw = panel.daily_sales
    so = panel.stock[:, :, OPEN_HOURS].sum(axis=2) / (OPEN_HOURS.stop - OPEN_HOURS.start)
    dows = (panel.dates.astype("datetime64[D]").view("int64") - 4) % 7  # 0 = Monday
    ids = {c: panel.ids[c].to_numpy() for c in CAT_FEATURES}
    frames = []
    for o in origins:
        base = {
            **{f"lag_{k}": target[:, o - k] for k in range(N_LAGS)},
            "rm7": _window_mean(target, o, 7),
            "rm14": _window_mean(target, o, 14),
            "rm28": _window_mean(target, o, 28),
            "rm56": _window_mean(target, o, 56),
            "std28": target[:, max(o - 27, 0) : o + 1].std(axis=1),
            "zero_frac28": (target[:, max(o - 27, 0) : o + 1] < 1e-6).mean(axis=1),
            "raw_rm7": _window_mean(raw, o, 7),
            "stockout_frac7": _window_mean(so, o, 7),
            "stockout_frac1": so[:, o],
            "disc_rm28": _window_mean(panel.cov["discount"], o, 28),
            "precpt_rm7": _window_mean(panel.cov["precpt"], o, 7),
            "temp_rm7": _window_mean(panel.cov["avg_temperature"], o, 7),
        }
        for h in horizons:
            t = o + h
            same_dow = [t - 7 * k for k in range(1, 5) if t - 7 * k <= o]
            cols = dict(base)
            cols.update(
                {
                    "h": np.full(S, h, np.int8),
                    "dow": np.full(S, dows[t] if t < D else (dows[o] + h) % 7, np.int8),
                    "dow_mean4": target[:, same_dow].mean(axis=1),
                    "lag_dow1": target[:, t - 7],
                }
            )
            for c in [
                "discount",
                "holiday_flag",
                "activity_flag",
                "precpt",
                "avg_temperature",
                "avg_humidity",
                "avg_wind_level",
            ]:
                cols[f"{c}_t"] = panel.cov[c][:, t] if t < D else np.full(S, np.nan, np.float32)
            cols["disc_rel"] = cols["discount_t"] / np.maximum(cols["disc_rm28"], 1e-3)
            cols["precpt_rel"] = cols["precpt_t"] - cols["precpt_rm7"]
            cols["y"] = target[:, t] if t < D else np.full(S, np.nan, np.float32)
            cols["series"] = np.arange(S, dtype=np.int32)
            cols["origin"] = np.full(S, o, np.int16)
            cols.update(ids)
            frames.append(pl.DataFrame({k: np.asarray(v) for k, v in cols.items()}))
    df = pl.concat(frames)
    return df.with_columns(pl.col(c).cast(pl.Float32) for c in df.columns if df[c].dtype == pl.Float64)


def feature_names(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("y", "series", "origin")]
