"""Forecast metrics. All take arrays of identical shape and aggregate over everything."""

from __future__ import annotations

import numpy as np


def wape(actual: np.ndarray, pred: np.ndarray) -> float:
    """Weighted absolute percentage error: sum|e| / sum(actual). Volume-weighted, robust to zeros."""
    return float(np.abs(pred - actual).sum() / max(actual.sum(), 1e-9))


def wpe(actual: np.ndarray, pred: np.ndarray) -> float:
    """Weighted percentage error (bias): sum(pred - actual) / sum(actual). Negative = under-forecast."""
    return float((pred - actual).sum() / max(actual.sum(), 1e-9))


def mase(actual: np.ndarray, pred: np.ndarray, history: np.ndarray, season: int = 7) -> float:
    """Mean absolute scaled error, per-series scale = in-sample seasonal-naive MAE.

    actual/pred: [S, H]; history: [S, T]. Series with a zero scale are dropped.
    """
    scale = np.abs(history[:, season:] - history[:, :-season]).mean(axis=1)
    ok = scale > 0
    return float((np.abs(pred - actual).mean(axis=1)[ok] / scale[ok]).mean())


def pinball(actual: np.ndarray, pred_q: np.ndarray, q: float) -> float:
    """Quantile (pinball) loss normalised by total actual volume (comparable to WAPE/2 at q=0.5)."""
    diff = actual - pred_q
    loss = np.maximum(q * diff, (q - 1) * diff)
    return float(loss.sum() / max(actual.sum(), 1e-9))


def coverage(actual: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(((actual >= lo) & (actual <= hi)).mean())


def summary(actual: np.ndarray, pred: np.ndarray, history: np.ndarray | None = None) -> dict[str, float]:
    out = {"wape": wape(actual, pred), "wpe": wpe(actual, pred)}
    if history is not None:
        out["mase"] = mase(actual, pred, history)
    return out
