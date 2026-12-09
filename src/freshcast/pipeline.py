"""End-to-end phase-1 pipeline: recovery -> forecasting -> calibration -> ordering -> simulation.

Protocol (no information from the test week is used for any choice):
  * validation stage: everything fitted on train days < 83, scored on days 83-89 (last train week).
    Hyper-choices (order quantile alpha, heuristic multiplier) are tuned here.
  * test stage: refit on all 90 train days, forecast the official eval week (days 90-96) once.

Run:  uv run python -m freshcast.pipeline
"""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from freshcast import features as F
from freshcast import models as M
from freshcast.calibrate import ConformalQuantiles
from freshcast.data import OPEN_HOURS, Panel, load_panel
from freshcast.metrics import coverage, mase, pinball, summary
from freshcast.recovery import artificial_censoring_eval, fit_profiles, recover_panel
from freshcast.simulate import Economics, simulate

VALID_START = 83  # first validation day index (= last 7 train days)
HORIZON = 7
DROP = ("store_id", "product_id")  # high-cardinality ids overfit (see README); levels come from lags
ALPHAS = [0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99]
HEURISTIC_MULTS = [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5]
OUT = Path("reports")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def origins(last_origin: int, first: int = 55, step: int = 3) -> list[int]:
    return list(range(last_origin, first - 1, -step))[::-1]


def frame(panel: Panel, target: np.ndarray, origs: list[int]) -> pl.DataFrame:
    return F.build(panel, target, origs).drop(list(DROP))


def fit_model(train: pl.DataFrame, rounds: int) -> M.GlobalLGBM:
    old = M.CAT_FEATURES
    M.CAT_FEATURES = [c for c in old if c not in DROP]
    try:
        return M.GlobalLGBM(rounds=rounds).fit(train)
    finally:
        M.CAT_FEATURES = old


def to_matrix(df: pl.DataFrame, values: np.ndarray, n_series: int) -> np.ndarray:
    """Reshape a single-origin forecast frame into [S, H]."""
    out = np.zeros((n_series, HORIZON), dtype=np.float64)
    out[df["series"].to_numpy(), df["h"].to_numpy() - 1] = values
    return out


RECOVERY = "lgbm_imputer"  # phase-2 benchmark winner; "profile_scale" is the phase-1 method


def recover(panel: Panel, fit_days: int, method: str = RECOVERY):
    """Recovered daily demand [S, D] using only days < fit_days for fitting."""
    prof = fit_profiles(panel, fit_days)
    if method == "profile_scale":
        return prof, recover_panel(panel, prof)
    if method == "lgbm_imputer":
        from freshcast.recovery_ml import LGBMImputer, recover_panel_with, split_clean_pool

        cache = Path("data/processed") / f"recovered_{method}_{fit_days}.npy"
        if cache.exists():
            log(f"  recovery cache hit: {cache.name}")
            return prof, np.load(cache)
        t0 = time.time()
        pool, _ = split_clean_pool(panel, fit_days, frac_train=1.0)
        imputer = LGBMImputer().fit(panel, prof, fit_days, pool)
        log(f"  imputer trained in {time.time() - t0:.0f}s")
        t0 = time.time()
        rec = recover_panel_with(imputer, panel, prof)
        log(f"  imputer applied to all stockouts in {time.time() - t0:.0f}s")
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, rec)
        return prof, rec
    raise ValueError(method)


def stage(panel: Panel, fit_days: int, rounds: int, first_origin: int = 55, recovery: str = RECOVERY) -> dict:
    """Fit recovery + both models on days < fit_days; forecast days fit_days .. fit_days+6."""
    t0 = time.time()
    prof, rec = recover(panel, fit_days, recovery)
    log(f"  recovery ({recovery}) fitted in {time.time() - t0:.0f}s")
    raw = panel.daily_sales
    origin = fit_days - 1
    train_origs = origins(origin - HORIZON, first=first_origin)
    out = {"profiles": prof, "recovered": rec, "origin": origin}
    for name, target in (("raw", raw), ("rec", rec)):
        t0 = time.time()
        model = fit_model(frame(panel, target, train_origs), rounds)
        test = frame(panel, target, [origin])
        pred = to_matrix(test, model.predict(test), panel.n_series)
        scale = to_matrix(test, test["rm28"].to_numpy() + F.EPS, panel.n_series)
        out[name] = {
            "model": model,
            "pred": pred,
            "scale": scale,
            "rm7_raw": to_matrix(test, test["raw_rm7"].to_numpy(), panel.n_series),
        }
        log(f"  fitted {name}-target model on {len(train_origs)} origins in {time.time() - t0:.0f}s")
    return out


def days(stage_out: dict) -> slice:
    o = stage_out["origin"]
    return slice(o + 1, o + 1 + HORIZON)


def forecast_metrics(panel: Panel, st: dict) -> dict:
    d = days(st)
    raw = panel.daily_sales
    actual = raw[:, d]
    truth_rec = st["recovered"][:, d]
    clean = panel.stock[:, d, OPEN_HOURS].sum(axis=2) == 0
    hist = raw[:, : d.start]
    res = {"clean_day_share": float(clean.mean())}
    preds = {
        "seasonal_naive": raw[:, d.start - 7 : d.start],
        "moving_avg_7": np.repeat(raw[:, d.start - 7 : d.start].mean(1, keepdims=True), HORIZON, 1),
        "lgbm_raw_target": st["raw"]["pred"],
        "lgbm_recovered_target": st["rec"]["pred"],
    }
    for name, p in preds.items():
        res[name] = {
            "vs_raw_sales": {**summary(actual, p), "mase": mase(actual, p, hist)},
            "vs_true_demand_clean_days": summary(actual[clean], p[clean]),
            "vs_recovered_demand": summary(truth_rec, p),
        }
    return res


def policies(panel: Panel, st: dict, cal: dict, alphas: dict[str, float], mult: float) -> dict[str, np.ndarray]:
    """Order-up-to levels [S, H] for each policy."""
    out = {"heuristic_ma7": mult * st["raw"]["rm7_raw"]}
    for name in ("raw", "rec"):
        m = st[name]
        out[f"lgbm_{name}_conformal"] = cal[name].quantile(m["pred"], m["scale"], alphas[name])
    return out


def tune(panel: Panel, val: dict, cal: dict, econ: Economics) -> tuple[dict[str, float], float]:
    """Pick each policy's knob by validation-week profit (truth = recovered demand)."""
    truth = val["recovered"][:, days(val)]
    best_alpha = {}
    for name in ("raw", "rec"):
        m = val[name]
        profits = [simulate(truth, cal[name].quantile(m["pred"], m["scale"], a), econ).profit for a in ALPHAS]
        best_alpha[name] = ALPHAS[int(np.argmax(profits))]
    profits = [simulate(truth, k * val["raw"]["rm7_raw"], econ).profit for k in HEURISTIC_MULTS]
    return best_alpha, HEURISTIC_MULTS[int(np.argmax(profits))]


ARTIFACTS = Path("data/artifacts")


def save_artifacts(val: dict, test: dict, cal: dict, sims: dict) -> None:
    """Persist forecasts, recovered demand, calibrators and models for downstream modules."""
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for tag, st in (("val", val), ("test", test)):
        arrays[f"{tag}_recovered"] = st["recovered"]
        arrays[f"{tag}_origin"] = np.array(st["origin"])
        for name in ("raw", "rec"):
            for key in ("pred", "scale", "rm7_raw"):
                arrays[f"{tag}_{name}_{key}"] = st[name][key]
    np.savez_compressed(ARTIFACTS / "forecasts.npz", **arrays)
    with open(ARTIFACTS / "calibrators.pkl", "wb") as f:
        pickle.dump(cal, f)
    test["rec"]["model"].booster.save_model(str(ARTIFACTS / "lgbm_rec.txt"))
    test["raw"]["model"].booster.save_model(str(ARTIFACTS / "lgbm_raw.txt"))
    # serving bundle for the API / dashboard: model, its feature list, the recovered target it was
    # built on, and the decision quantile tuned for a 2-day shelf life
    np.savez_compressed(ARTIFACTS / "serving_target.npz", target=test["recovered"].astype(np.float32))
    (ARTIFACTS / "serving.json").write_text(
        json.dumps(
            {
                "model_file": "lgbm_rec.txt",
                "target_file": "serving_target.npz",
                "features": test["rec"]["model"].features,
                "origin": int(test["origin"]),
                "alpha": sims["shelf_life_2d"]["tuned_alpha"]["rec"],
            },
            indent=2,
        )
    )
    (ARTIFACTS / "policy.json").write_text(
        json.dumps(
            {
                k: {"tuned_alpha": v["tuned_alpha"], "tuned_heuristic_mult": v["tuned_heuristic_mult"]}
                for k, v in sims.items()
            },
            indent=2,
        )
    )


def load_artifacts() -> tuple[dict, dict]:
    z = np.load(ARTIFACTS / "forecasts.npz")
    with open(ARTIFACTS / "calibrators.pkl", "rb") as f:
        cal = pickle.load(f)
    return {k: z[k] for k in z.files}, cal


def main(rounds: int = 450) -> dict:
    OUT.mkdir(exist_ok=True)
    results: dict = {}
    log("loading panel")
    panel = load_panel()
    results["data"] = {
        "series": panel.n_series,
        "days": panel.n_days,
        "train_days": panel.n_train_days,
        "stockout_hour_share_open": float(panel.stock[:, : panel.n_train_days, OPEN_HOURS].mean()),
        "stockout_share_by_hour": panel.stock[:, : panel.n_train_days].mean(axis=(0, 1)).round(4).tolist(),
        "sales_share_by_hour": (
            panel.sales[:, : panel.n_train_days].sum(axis=(0, 1)) / panel.sales[:, : panel.n_train_days].sum()
        )
        .round(4)
        .tolist(),
    }

    log("stage 1/3: validation fit (train days < 83)")
    val = stage(panel, VALID_START, rounds)
    results["recovery_eval"] = [asdict(r) for r in artificial_censoring_eval(panel, val["profiles"], VALID_START)]
    results["validation_forecast"] = forecast_metrics(panel, val)

    # conformal calibration on the validation week, each pipeline against its own notion of truth
    vd = days(val)
    cal = {
        "raw": ConformalQuantiles.fit(
            panel.daily_sales[:, vd].ravel(), val["raw"]["pred"].ravel(), val["raw"]["scale"].ravel()
        ),
        "rec": ConformalQuantiles.fit(
            val["recovered"][:, vd].ravel(), val["rec"]["pred"].ravel(), val["rec"]["scale"].ravel()
        ),
    }

    log("stage 2/3: test fit (all 90 train days) -> official eval week")
    test = stage(panel, panel.n_train_days, rounds)
    results["test_forecast"] = forecast_metrics(panel, test)
    results["feature_importance_rec"] = test["rec"]["model"].importance(15)

    td = days(test)
    truth_rec = test["recovered"][:, td]
    raw_eval = panel.daily_sales[:, td]
    clean = panel.stock[:, td, OPEN_HOURS].sum(axis=2) == 0
    m = test["rec"]
    q10 = cal["rec"].quantile(m["pred"], m["scale"], 0.10)
    q90 = cal["rec"].quantile(m["pred"], m["scale"], 0.90)
    results["calibration_test"] = {
        "p10_p90_coverage_vs_recovered": coverage(truth_rec, q10, q90),
        "p10_p90_coverage_clean_days": coverage(raw_eval[clean], q10[clean], q90[clean]),
        "p90_upper_coverage_clean_days": float((raw_eval[clean] <= q90[clean]).mean()),
        "pinball_p90_clean_days": pinball(raw_eval[clean], q90[clean], 0.9),
    }

    log("stage 3/3: ordering policies + simulation")
    sims = {}
    for life in (1, 2, 3):
        econ = Economics(shelf_life=life)
        alphas, mult = tune(panel, val, cal, econ)
        pol = policies(panel, test, cal, alphas, mult)
        sims[f"shelf_life_{life}d"] = {
            "critical_ratio": econ.critical_ratio,
            "tuned_alpha": alphas,
            "tuned_heuristic_mult": mult,
            "truth_recovered_demand": {k: simulate(truth_rec, v, econ).as_dict() for k, v in pol.items()},
            "truth_raw_sales": {k: simulate(raw_eval, v, econ).as_dict() for k, v in pol.items()},
        }
    results["simulation"] = sims
    results["economics_default"] = asdict(Economics())

    # export the recommended orders for the eval week (shelf life 2 days)
    alphas = sims["shelf_life_2d"]["tuned_alpha"]
    order = cal["rec"].quantile(m["pred"], m["scale"], alphas["rec"])
    S = panel.n_series
    export = panel.ids.with_columns(pl.Series("series", np.arange(S))).join(
        pl.DataFrame(
            {
                "series": np.repeat(np.arange(S), HORIZON),
                "date": np.tile(panel.dates[td], S),
                "p10": q10.ravel(),
                "p50": m["pred"].ravel(),
                "p90": q90.ravel(),
                "order_up_to": order.ravel(),
            }
        ),
        on="series",
    )
    Path("data/outputs").mkdir(parents=True, exist_ok=True)
    export.write_parquet("data/outputs/eval_week_forecast.parquet")

    save_artifacts(val, test, cal, sims)
    # monitoring report for the eval week (reference = the 4 weeks before it)
    from freshcast.monitoring import drift_report

    drift = drift_report(
        panel, slice(td.start - 28, td.start), td, forecast=test["rec"]["pred"], truth=test["recovered"][:, td]
    )
    (OUT / "drift.json").write_text(json.dumps(drift, indent=2, default=float))
    results["monitoring_alerts"] = drift["alerts"]

    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float))
    from freshcast.tracking import log_run

    log_run(
        "pipeline",
        {"rounds": rounds, "recovery": RECOVERY, "drop": DROP, "alphas": ALPHAS, **asdict(Economics())},
        {
            k: v
            for k, v in results.items()
            if k in ("validation_forecast", "test_forecast", "calibration_test", "simulation")
        },
        [OUT / "results.json", OUT / "drift.json"],
    )
    log("wrote reports/results.json, data/outputs/eval_week_forecast.parquet and data/artifacts/")
    return results


if __name__ == "__main__":
    main()
