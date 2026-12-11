"""Export what the FreshCast API serves to static JSON for the Cloudflare demo (no server, no model at view time).

Run from the repo root after the pipeline has written data/artifacts and data/processed:
    uv run --extra serve python deploy/cloudflare/precompute.py --out deploy/cloudflare/public/data

Every forecast is produced by `freshcast.api.State.score`, the code path behind GET /forecast. What-if scenarios
are a fixed grid (price ratio x rain x holiday x promotion, applied to all 7 days) for the series with the
highest recent sales, computed exactly as POST /whatif computes them.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl

from freshcast import features as F
from freshcast.api import State

DISCOUNTS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
RAIN = [0.0, 10.0, 25.0, 40.0]


def score_frame(s: State, frame: pl.DataFrame) -> dict[str, np.ndarray]:
    """State.score, vectorised over many rows (same booster, calibrator and scale)."""
    scale = frame["rm28"].to_numpy() + F.EPS
    p50 = np.maximum(s.booster.predict(frame.select(s.features).to_pandas()), 0) * scale
    return {
        "p50": p50,
        "p10": s.cal.quantile(p50, scale, 0.1),
        "p90": s.cal.quantile(p50, scale, 0.9),
        "order_up_to": s.cal.quantile(p50, scale, s.alpha),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="deploy/cloudflare/public/data")
    ap.add_argument("--whatif-series", type=int, default=200)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "stores").mkdir(parents=True, exist_ok=True)
    (out / "whatif").mkdir(parents=True, exist_ok=True)

    s = State()
    ids = s.panel.ids
    frame = s.frame.sort(["series", "h"])
    sc = score_frame(s, frame)
    series = frame["series"].to_numpy()
    h = frame["h"].to_numpy()
    dates = (s.panel.dates[s.origin] + np.arange(1, 8).astype("timedelta64[D]")).astype(str).tolist()
    assert (h.reshape(-1, 7) == np.arange(1, 8)).all(), "expected 7 horizons per series"

    # check the vectorised path against the API's own per-series path on a few series
    for i in [0, 1234, 49999]:
        sid, pid = int(ids["store_id"][i]), int(ids["product_id"][i])
        ref = s.score(s.rows(sid, pid))
        assert np.allclose(ref["order_up_to"], np.round(sc["order_up_to"][series == i], 4), atol=1e-3)

    def r(x):
        return np.round(x, 3).tolist()

    by_store: dict[int, dict] = {}
    for i in range(len(ids)):
        m = series == i
        st, pr = int(ids["store_id"][i]), int(ids["product_id"][i])
        by_store.setdefault(st, {"city_id": int(ids["city_id"][i]), "products": {}})["products"][str(pr)] = {
            k: r(sc[k][m]) for k in ("p10", "p50", "p90", "order_up_to")
        } | {"category": int(ids["first_category_id"][i])}
    for st, d in by_store.items():
        (out / "stores" / f"{st}.json").write_text(json.dumps(d, separators=(",", ":")))

    # what-if grid on the busiest series (recent 28-day mean sales)
    rm28 = frame.filter(pl.col("h") == 1).sort("series")["rm28"].to_numpy()
    top = np.argsort(-rm28)[: a.whatif_series]
    grid = list(itertools.product(DISCOUNTS, RAIN, [0, 1], [0, 1]))
    sub = frame.filter(pl.col("series").is_in(top.tolist()))
    frames = []
    for g, (disc, rain, hol, promo) in enumerate(grid):
        frames.append(
            sub.with_columns(
                pl.lit(float(disc)).alias("discount_t"),
                pl.lit(float(rain)).alias("precpt_t"),
                pl.lit(float(hol)).alias("holiday_flag_t"),
                pl.lit(float(promo)).alias("activity_flag_t"),
                pl.lit(g).alias("_g"),
            ).with_columns(
                (pl.col("discount_t") / pl.col("disc_rm28").clip(1e-3)).alias("disc_rel"),
                (pl.col("precpt_t") - pl.col("precpt_rm7")).alias("precpt_rel"),
            )
        )
    big = pl.concat(frames).sort(["series", "_g", "h"])
    wsc = score_frame(s, big)
    bser, bg = big["series"].to_numpy(), big["_g"].to_numpy()
    wi_index = []
    for i in top:
        i = int(i)
        st, pr = int(ids["store_id"][i]), int(ids["product_id"][i])
        base_p50 = sc["p50"][series == i].sum()
        scen = {}
        for g, key in enumerate(grid):
            m = (bser == i) & (bg == g)
            scen["|".join(str(x) for x in key)] = {
                "order_up_to": r(wsc["order_up_to"][m]),
                "demand_change_pct": round(float(wsc["p50"][m].sum() / max(base_p50, 1e-9) - 1), 4),
            }
        (out / "whatif" / f"{st}_{pr}.json").write_text(json.dumps(scen, separators=(",", ":")))
        wi_index.append([st, pr])

    meta = {
        "series": int(s.panel.n_series),
        "forecast_origin": str(s.panel.dates[s.origin]),
        "dates": dates,
        "alpha": s.alpha,
        "stores": sorted(by_store),
        "whatif_series": wi_index,
        "grid": {"discount": DISCOUNTS, "rain": RAIN},
    }
    (out / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))
    drift = Path("reports/drift.json")
    if drift.exists():
        (out / "drift.json").write_text(drift.read_text())
    print(f"{len(by_store)} stores, {len(ids)} series, what-if for {len(wi_index)} series x {len(grid)} scenarios")


if __name__ == "__main__":
    main()
