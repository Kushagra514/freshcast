"""Zero-shot forecasting with the Chronos-2 time-series foundation model.

Chronos-2 (Amazon, 2025) was pretrained on a large corpus of real and synthetic series and supports
known-future covariates. We give it each series' recovered daily demand as context, plus the
covariates that are known ahead (discount, promotion, holiday, and weather standing in for a
forecast), and ask for 7-day quantiles. No training on our data: this is the "does a generic
pretrained model beat a tuned domain model?" baseline that interviewers ask about.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from freshcast.data import Panel

COVS = ["discount", "activity_flag", "holiday_flag", "precpt", "avg_temperature"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class Chronos2:
    def __init__(self, model_id: str = "amazon/chronos-2", batch_size: int = 512, threads: int | None = None):
        from chronos import Chronos2Pipeline

        if threads:
            torch.set_num_threads(threads)
        self.pipe = Chronos2Pipeline.from_pretrained(model_id, device_map=DEVICE, dtype=torch.float32)
        self.batch_size = batch_size

    def forecast(
        self,
        panel: Panel,
        target: np.ndarray,  # [S, D] series to forecast (e.g. recovered demand)
        origin: int,  # last observed day index
        horizon: int = 7,
        rows: np.ndarray | None = None,
        use_covariates: bool = True,
        verbose: bool = True,
    ) -> dict[str, np.ndarray]:
        """Returns {"median": [S, H], "mean": [S, H], "quantiles": [S, H, 9]} for the selected rows."""
        rows = np.arange(target.shape[0]) if rows is None else rows
        ctx = slice(0, origin + 1)
        fut = slice(origin + 1, origin + 1 + horizon)
        t0 = time.time()
        qs, means = [], []
        chunk = 8192
        for i in range(0, len(rows), chunk):
            r = rows[i : i + chunk]
            if use_covariates:
                inputs = [
                    {
                        "target": target[s, ctx].astype(np.float32),
                        "past_covariates": {c: panel.cov[c][s, ctx] for c in COVS},
                        "future_covariates": {c: panel.cov[c][s, fut] for c in COVS},
                    }
                    for s in r
                ]
            else:
                inputs = torch.from_numpy(target[r, ctx].astype(np.float32))[:, None, :]
            q, m = self.pipe.predict_quantiles(
                inputs, prediction_length=horizon, quantile_levels=QUANTILES, batch_size=self.batch_size
            )
            qs.append(torch.stack([x[0] for x in q]).numpy())
            means.append(torch.stack([x[0] for x in m]).numpy())
            if verbose:
                done = min(i + chunk, len(rows))
                print(f"    chronos-2: {done:,}/{len(rows):,} series ({time.time() - t0:.0f}s)", flush=True)
        quant = np.maximum(np.concatenate(qs), 0)
        return {
            "quantiles": quant,
            "median": quant[..., QUANTILES.index(0.5)],
            "mean": np.maximum(np.concatenate(means), 0),
        }
