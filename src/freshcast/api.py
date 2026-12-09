"""FastAPI service: forecasts, recommended orders, and what-if scenarios for planners.

    uv run uvicorn freshcast.api:app --port 8000
    GET  /health
    GET  /forecast/{store_id}/{product_id}      7-day P10/P50/P90 + order-up-to level
    POST /whatif                                change discount / rain / holiday / promo for target days,
                                                re-score the model, return new forecast + order delta
    GET  /drift                                 latest monitoring report

The what-if endpoint re-runs the *production* LightGBM model on the same feature rows with the
changed known-future covariates. The quantile comes from the same conformal calibrator, so the
answer is consistent with the nightly plan.
"""

from __future__ import annotations

import json
import pickle
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from freshcast import features as F
from freshcast.data import load_panel

ART = Path("data/artifacts")
HORIZON = 7


class WhatIf(BaseModel):
    store_id: int
    product_id: int
    discount: float | None = Field(None, ge=0.3, le=1.2, description="price ratio, 0.8 = 20% off")
    precpt: float | None = Field(None, ge=0, le=100, description="rain (mm)")
    holiday_flag: int | None = Field(None, ge=0, le=1)
    activity_flag: int | None = Field(None, ge=0, le=1)
    days: list[int] = Field(default_factory=lambda: list(range(1, 8)), description="horizons 1..7 to change")


class State:
    def __init__(self) -> None:
        self.panel = load_panel()
        meta = json.loads((ART / "serving.json").read_text())
        self.alpha = meta["alpha"]
        self.origin = meta["origin"]
        self.features = meta["features"]
        self.booster = lgb.Booster(model_file=str(ART / meta["model_file"]))
        with open(ART / "calibrators.pkl", "rb") as f:
            self.cal = pickle.load(f)["rec"]
        target = np.load(ART / meta["target_file"])["target"]
        self.frame = F.build(self.panel, target, [self.origin])
        ids = self.panel.ids
        self.index = {
            (int(s), int(p)): i for i, (s, p) in enumerate(zip(ids["store_id"], ids["product_id"], strict=True))
        }
        self.drift_path = Path("reports/drift.json")

    def rows(self, store_id: int, product_id: int) -> pl.DataFrame:
        i = self.index.get((store_id, product_id))
        if i is None:
            raise HTTPException(404, f"unknown store/product {store_id}/{product_id}")
        return self.frame.filter(pl.col("series") == i).sort("h")

    def score(self, rows: pl.DataFrame) -> dict:
        scale = rows["rm28"].to_numpy() + F.EPS
        p50 = np.maximum(self.booster.predict(rows.select(self.features).to_pandas()), 0) * scale
        q = lambda a: self.cal.quantile(p50, scale, a).round(4).tolist()  # noqa: E731
        dates = (self.panel.dates[self.origin] + rows["h"].to_numpy().astype("timedelta64[D]")).astype(str)
        return {
            "dates": dates.tolist(),
            "p10": q(0.1),
            "p50": p50.round(4).tolist(),
            "p90": q(0.9),
            "order_up_to": q(self.alpha),
        }


@lru_cache(maxsize=1)
def state() -> State:
    return State()


app = FastAPI(title="FreshCast", version="0.6.0", description="Dark-store demand forecasts and replenishment")


@app.get("/health")
def health() -> dict:
    s = state()
    return {"status": "ok", "series": s.panel.n_series, "forecast_origin": str(s.panel.dates[s.origin])}


@app.get("/forecast/{store_id}/{product_id}")
def forecast(store_id: int, product_id: int) -> dict:
    s = state()
    return {"store_id": store_id, "product_id": product_id, **s.score(s.rows(store_id, product_id))}


@app.post("/whatif")
def whatif(req: WhatIf) -> dict:
    s = state()
    rows = s.rows(req.store_id, req.product_id)
    base = s.score(rows)
    sel = pl.col("h").is_in(req.days)
    changed = rows
    for c in ("discount", "precpt", "holiday_flag", "activity_flag"):
        v = getattr(req, c)
        if v is not None:
            changed = changed.with_columns(
                pl.when(sel).then(pl.lit(float(v))).otherwise(pl.col(f"{c}_t")).alias(f"{c}_t")
            )
    changed = changed.with_columns(
        (pl.col("discount_t") / pl.col("disc_rm28").clip(1e-3)).alias("disc_rel"),
        (pl.col("precpt_t") - pl.col("precpt_rm7")).alias("precpt_rel"),
    )
    new = s.score(changed)
    delta = (np.array(new["order_up_to"]) - np.array(base["order_up_to"])).round(4).tolist()
    return {
        "request": req.model_dump(),
        "baseline": base,
        "scenario": new,
        "order_delta": delta,
        "demand_change_pct": float(np.sum(new["p50"]) / max(np.sum(base["p50"]), 1e-9) - 1),
    }


@app.get("/drift")
def drift() -> dict:
    p = state().drift_path
    if not p.exists():
        raise HTTPException(404, "no drift report yet; run the monitoring job")
    return json.loads(p.read_text())
