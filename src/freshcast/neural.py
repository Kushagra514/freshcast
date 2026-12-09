"""N-HiTS (Challu et al., 2023) global deep forecaster via Nixtla neuralforecast.

Trained per backtest week on recovered demand of all 50k series, with the known-future
covariates as exogenous inputs. N-HiTS stacks MLP blocks that each forecast at a different time
resolution (pooling + interpolation), which makes it cheap enough for CPU training.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import torch

from freshcast.data import Panel

FUTR = ["discount", "activity_flag", "holiday_flag", "precpt", "avg_temperature"]


def _long(panel: Panel, target: np.ndarray, days: slice, with_y: bool = True) -> pd.DataFrame:
    S = target.shape[0]
    idx = np.arange(days.start, days.stop)
    df = pd.DataFrame(
        {
            "unique_id": np.repeat(np.arange(S), len(idx)),
            "ds": np.tile(panel.dates[idx].astype("datetime64[ns]"), S),
        }
    )
    if with_y:
        df["y"] = target[:, idx].ravel().astype(np.float32)
    for c in FUTR:
        df[c] = panel.cov[c][:, idx].ravel()
    return df


def nhits_forecast(
    panel: Panel,
    target: np.ndarray,
    origin: int,
    horizon: int = 7,
    max_steps: int = 600,
    seed: int = 0,
    verbose: bool = True,
) -> np.ndarray:
    """Train on days <= origin, return [S, H] forecasts for origin+1 .. origin+H."""
    from neuralforecast import NeuralForecast
    from neuralforecast.losses.pytorch import MAE
    from neuralforecast.models import NHITS

    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    t0 = time.time()
    model = NHITS(
        h=horizon,
        input_size=28,
        loss=MAE(),
        futr_exog_list=FUTR,
        scaler_type="robust",
        max_steps=max_steps,
        batch_size=512,
        windows_batch_size=2048,
        learning_rate=1e-3,
        random_seed=seed,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
    )
    nf = NeuralForecast(models=[model], freq="D")
    nf.fit(_long(panel, target, slice(0, origin + 1)))
    fut = _long(panel, target, slice(origin + 1, origin + 1 + horizon), with_y=False)
    pred = nf.predict(futr_df=fut)
    out = pred.sort_values(["unique_id", "ds"])["NHITS"].to_numpy().reshape(target.shape[0], horizon)
    if verbose:
        print(f"    n-hits trained + predicted in {time.time() - t0:.0f}s", flush=True)
    return np.maximum(out, 0)
