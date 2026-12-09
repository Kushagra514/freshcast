"""Turn point forecasts into calibrated quantiles with split-conformal residuals.

On a held-out calibration week, compute scaled residuals e = (actual - pred) / scale. Within
volume buckets (slow, medium, fast movers behave differently), the empirical alpha-quantile of e
gives the alpha-quantile forecast: q_alpha = pred + scale * Q_alpha(e | bucket).

Guarantee (split conformal): if the calibration and test weeks are exchangeable, the upper
quantile has marginal coverage >= alpha. Drift between weeks breaks exchangeability, which is
why coverage is reported on the test week rather than assumed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ConformalQuantiles:
    edges: np.ndarray  # bucket edges on scale
    residuals: list[np.ndarray]  # sorted scaled residuals per bucket

    @classmethod
    def fit(cls, actual: np.ndarray, pred: np.ndarray, scale: np.ndarray, n_buckets: int = 5) -> ConformalQuantiles:
        edges = np.quantile(scale, np.linspace(0, 1, n_buckets + 1)[1:-1])
        b = np.digitize(scale, edges)
        res = [np.sort((actual[b == i] - pred[b == i]) / scale[b == i]) for i in range(n_buckets)]
        return cls(edges, res)

    def quantile(self, pred: np.ndarray, scale: np.ndarray, alpha: float) -> np.ndarray:
        b = np.digitize(scale, self.edges)
        out = np.empty_like(pred)
        for i, r in enumerate(self.residuals):
            n = len(r)
            k = min(int(np.ceil((n + 1) * alpha)) - 1, n - 1)  # finite-sample conformal index
            out[b == i] = pred[b == i] + scale[b == i] * r[max(k, 0)]
        return np.maximum(out, 0)
