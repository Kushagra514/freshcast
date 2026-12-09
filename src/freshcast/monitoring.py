"""Production monitoring: input drift (PSI) and forecast bias by segment.

Two failure modes matter for a replenishment model:
  1. **Input drift**: the world the model sees has shifted (a heatwave, a new discount policy,
     a wave of stockouts). Measured with the Population Stability Index of each input between the
     reference window (training) and the latest week. Rule of thumb: PSI < 0.1 stable,
     0.1-0.25 watch, > 0.25 investigate.
  2. **Forecast bias by segment**: the overall error can look fine while one city or category is
     systematically under-forecast, which shows up as stockouts there. Tracked as WPE on
     fully-stocked days (where sales = true demand), per city and per top-level category.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from freshcast.data import OPEN_HOURS, Panel


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant feature: compare share of the dominant value instead
        v = np.median(ref)
        p, q = np.mean(ref == v), np.mean(cur == v)
        p, q = np.clip([p, 1 - p], 1e-4, None), np.clip([q, 1 - q], 1e-4, None)
        return float(np.sum((q - p) * np.log(q / p)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def status(v: float) -> str:
    return "stable" if v < 0.1 else ("watch" if v < 0.25 else "investigate")


def drift_report(
    panel: Panel,
    ref_days: slice,
    cur_days: slice,
    forecast: np.ndarray | None = None,
    bias_threshold: float = 0.10,
    truth: np.ndarray | None = None,
) -> dict:
    """forecast: [S, len(cur_days)] point forecast for the current week (for bias by segment).

    truth: [S, len(cur_days)] recovered demand. If given, bias is measured on all days against it.
    Otherwise it is measured on fully-stocked days only, which over-states bias: a day stays
    fully stocked more often when demand was low, so those days are a biased sample.
    """
    sales = panel.daily_sales
    stockout = panel.stock[:, :, OPEN_HOURS].mean(axis=2)
    inputs = {
        "daily_sales": sales,
        "stockout_rate": stockout,
        **{c: panel.cov[c] for c in ("discount", "precpt", "avg_temperature", "avg_humidity", "activity_flag")},
    }
    feats = {}
    for name, arr in inputs.items():
        v = psi(arr[:, ref_days].ravel(), arr[:, cur_days].ravel())
        feats[name] = {
            "psi": v,
            "status": status(v),
            "ref_mean": float(arr[:, ref_days].mean()),
            "cur_mean": float(arr[:, cur_days].mean()),
        }
    out = {
        "inputs": feats,
        "alerts": [f"input drift: {k} (PSI {v['psi']:.2f})" for k, v in feats.items() if v["psi"] >= 0.25],
    }

    if forecast is not None:
        if truth is not None:
            actual, clean = truth, np.ones_like(truth, dtype=bool)
        else:
            actual = sales[:, cur_days]
            clean = panel.stock[:, cur_days, OPEN_HOURS].sum(axis=2) == 0
        seg = {}
        for col in ("city_id", "first_category_id"):
            ids = panel.ids[col].to_numpy()
            df = pl.DataFrame(
                {
                    "seg": np.repeat(ids, actual.shape[1]),
                    "a": (actual * clean).ravel(),
                    "f": (forecast * clean).ravel(),
                }
            )
            g = df.group_by("seg").agg(pl.col("a").sum(), pl.col("f").sum()).filter(pl.col("a") > 0)
            g = g.with_columns(((pl.col("f") - pl.col("a")) / pl.col("a")).alias("bias")).sort("bias")
            seg[col] = g.select("seg", "bias", "a").rename({"a": "volume"}).to_dicts()
            for r in seg[col]:
                if abs(r["bias"]) > bias_threshold and r["volume"] > 0.002 * actual[clean].sum():
                    direction = "under" if r["bias"] < 0 else "over"
                    out["alerts"].append(f"{direction}-forecast in {col}={r['seg']}: bias {r['bias']:+.1%}")
        out["bias_by_segment"] = seg
        out["bias_basis"] = "recovered_all_days" if truth is not None else "clean_days"
        out["overall_bias"] = float((forecast[clean].sum() - actual[clean].sum()) / actual[clean].sum())
    return out
