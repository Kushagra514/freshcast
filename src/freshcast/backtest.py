"""Phase 3: rolling-origin backtest over five forecast weeks.

Weeks start on day 62, 69, 76, 83 (inside the training period) and 90 (the official eval week).
For each week, everything (recovery profiles, models) is fitted only on days before it.

Models per week:
  * lgbm_raw / lgbm_rec : global LightGBM on raw sales / recovered demand        (all weeks)
  * nhits               : N-HiTS on recovered demand, covariates as exogenous    (all weeks)
  * chronos2            : Chronos-2 zero-shot on recovered demand                (weeks 83, 90; ~11 min/week on CPU)
  * ensemble            : convex blend whose weights are fitted on *earlier* weeks only
  * ensemble_mint       : ensemble reconciled with store/city/total forecasts (MinT-WLS), using
                          error variances measured on the previous week

Scoring: fully-stocked days (observed sales = true demand) and recovered demand on all days.
Outputs: reports/backtest.json, data/artifacts/backtest.npz

Run:  uv run python -m freshcast.backtest  [--fast]
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import time
from pathlib import Path

import numpy as np

from freshcast.data import OPEN_HOURS, Panel, load_panel
from freshcast.metrics import summary
from freshcast.pipeline import HORIZON, log, recover, stage
from freshcast.reconcile import Hierarchy, mint_wls

WEEKS = [62, 69, 76, 83, 90]
CHRONOS_WEEKS = {83, 90}
ART = Path("data/artifacts")


def first_origin_for(fit_days: int) -> int:
    """Use up to 13 training origins (every 3 days), never earlier than day 28 (needs 4 weeks of lags)."""
    return max(28, fit_days - 1 - HORIZON - 36)


def blend_weights(preds: list[np.ndarray], truth: np.ndarray, mask: np.ndarray, step: float = 0.05) -> np.ndarray:
    """Convex weights minimising WAPE on (truth, mask) by simplex grid search (k <= 3 models)."""
    k = len(preds)
    grid = np.arange(0, 1 + 1e-9, step)
    best, best_w = np.inf, np.ones(k) / k
    for w in itertools.product(grid, repeat=k - 1):
        if sum(w) > 1 + 1e-9:
            continue
        ww = np.array([*w, 1 - sum(w)])
        p = sum(wi * pi for wi, pi in zip(ww, preds, strict=True))
        err = np.abs(p - truth)[mask].sum()
        if err < best:
            best, best_w = err, ww
    return best_w


def score(panel: Panel, pred: np.ndarray, fit_days: int, truth_rec: np.ndarray) -> dict:
    d = slice(fit_days, fit_days + HORIZON)
    raw = panel.daily_sales[:, d]
    clean = panel.stock[:, d, OPEN_HOURS].sum(axis=2) == 0
    return {
        "clean_days": summary(raw[clean], pred[clean]),
        "recovered_all_days": summary(truth_rec, pred),
        "raw_all_days": summary(raw, pred),
    }


def aggregate_forecasts(panel: Panel, h: Hierarchy, target: np.ndarray, origin: int, chronos) -> dict[str, np.ndarray]:
    """Base forecasts for store / city / total levels with Chronos-2 on the aggregated series."""
    out = {}
    for name, A in h.levels.items():
        agg = np.asarray(A @ target)  # [n_l, D]
        out[name] = chronos.forecast(panel, agg, origin, HORIZON, use_covariates=False, verbose=False)["median"]
    return out


def main(fast: bool = False, rounds: int = 450, nhits_steps: int = 600) -> dict:
    t_start = time.time()
    panel = load_panel()
    weeks = WEEKS[-2:] if fast else WEEKS
    hier = Hierarchy.from_ids(panel.ids["city_id"].to_numpy(), panel.ids["store_id"].to_numpy())

    from freshcast.foundation import Chronos2
    from freshcast.neural import nhits_forecast

    chronos = Chronos2()

    # Truth for weeks inside the training period: recovery fitted on all 90 train days.
    truth_all = recover(panel, panel.n_train_days)[1]

    store: dict[int, dict] = {}
    ckpt_dir = ART / "backtest_weeks"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for F in weeks:
        ckpt = ckpt_dir / f"week_{F}.pkl"
        if ckpt.exists():  # resume after a crash / restart
            with open(ckpt, "rb") as f:
                store[F] = pickle.load(f)
            log(f"week {F}: loaded checkpoint")
            continue
        log(f"week starting day {F}: fitting on days < {F}")
        st = stage(panel, F, rounds, first_origin=first_origin_for(F))
        preds = {"lgbm_raw": st["raw"]["pred"], "lgbm_rec": st["rec"]["pred"]}
        preds["nhits"] = nhits_forecast(panel, st["recovered"], F - 1, HORIZON, max_steps=nhits_steps)
        if F in CHRONOS_WEEKS:
            preds["chronos2"] = chronos.forecast(panel, st["recovered"], F - 1, HORIZON, use_covariates=False)["median"]
        agg = aggregate_forecasts(panel, hier, st["recovered"], F - 1, chronos)
        truth = truth_all[:, F : F + HORIZON] if F < panel.n_train_days else st["recovered"][:, F : F + HORIZON]
        store[F] = {
            "preds": preds,
            "agg": agg,
            "truth": truth,
            "scale": st["rec"]["scale"],
            "rm7_raw": st["rec"]["rm7_raw"],
            "recovered": st["recovered"],
        }
        with open(ckpt, "wb") as f:
            pickle.dump(store[F], f, protocol=pickle.HIGHEST_PROTOCOL)
        log(f"  week {F} done ({(time.time() - t_start) / 60:.0f} min elapsed)")

    results: dict = {"weeks": {}}
    for i, F in enumerate(weeks):
        w = store[F]
        d = slice(F, F + HORIZON)
        clean = panel.stock[:, d, OPEN_HOURS].sum(axis=2) == 0
        prev = [store[G] for G in weeks[:i]]

        # ensemble weights from earlier weeks only (clean days, where truth is observed)
        members = [m for m in ("lgbm_rec", "nhits", "chronos2") if m in w["preds"]]
        usable = [m for m in members if all(m in p["preds"] for p in prev)] if prev else []
        if prev and len(usable) >= 2:
            last = prev[-1]
            Fp = weeks[i - 1]
            dp = slice(Fp, Fp + HORIZON)
            cl = panel.stock[:, dp, OPEN_HOURS].sum(axis=2) == 0
            wts = blend_weights([last["preds"][m] for m in usable], panel.daily_sales[:, dp], cl)
            w["preds"]["ensemble"] = sum(wt * w["preds"][m] for wt, m in zip(wts, usable, strict=True))
            w["ensemble_weights"] = dict(zip(usable, wts.round(3).tolist(), strict=True))

            # MinT: error variances per node from the previous week's base forecasts vs its truth
            base_prev = last["preds"].get("ensemble", last["preds"]["lgbm_rec"])
            var_b = ((base_prev - last["truth"]) ** 2).mean(1) + 1e-4
            agg_truth_prev = hier.aggregate(last["truth"])
            var_l = {k: ((last["agg"][k] - agg_truth_prev[k]) ** 2).mean(1) + 1e-4 for k in hier.levels}
            rec = mint_wls(hier, w["preds"]["ensemble"], w["agg"], var_b, var_l)
            w["preds"]["ensemble_mint"] = np.maximum(rec, 0)

        wk = {"clean_day_share": float(clean.mean()), "models": {}}
        for name, p in w["preds"].items():
            wk["models"][name] = score(panel, p, F, w["truth"])
        # aggregate-level accuracy: bottom-up sum vs MinT vs Chronos direct
        agg_truth = hier.aggregate(w["truth"])
        wk["aggregate_wape"] = {}
        for lvl in ("store", "city"):
            row = {"chronos_direct": summary(agg_truth[lvl], w["agg"][lvl])["wape"]}
            for name in ("lgbm_rec", "ensemble", "ensemble_mint"):
                if name in w["preds"]:
                    row[f"{name}_bottom_up"] = summary(agg_truth[lvl], np.asarray(hier.levels[lvl] @ w["preds"][name]))[
                        "wape"
                    ]
            wk["aggregate_wape"][lvl] = row
        if "ensemble_weights" in w:
            wk["ensemble_weights"] = w["ensemble_weights"]
        results["weeks"][str(F)] = wk
        log(f"week {F}: " + "  ".join(f"{m}={v['clean_days']['wape']:.3f}" for m, v in wk["models"].items()))

    # mean over in-sample weeks for models present in all of them
    results["summary_clean_wape"] = {}
    for m in {m for F in weeks for m in store[F]["preds"]}:
        vals = [
            results["weeks"][str(F)]["models"][m]["clean_days"]["wape"]
            for F in weeks
            if m in results["weeks"][str(F)]["models"]
        ]
        results["summary_clean_wape"][m] = {"mean": float(np.mean(vals)), "weeks": len(vals)}
    results["seconds"] = time.time() - t_start

    ART.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for F in weeks:
        for m, p in store[F]["preds"].items():
            arrays[f"w{F}_{m}"] = p.astype(np.float32)
        arrays[f"w{F}_truth"] = store[F]["truth"].astype(np.float32)
        arrays[f"w{F}_scale"] = store[F]["scale"].astype(np.float32)
        arrays[f"w{F}_rm7_raw"] = store[F]["rm7_raw"].astype(np.float32)
    np.savez_compressed(ART / "backtest.npz", **arrays)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/backtest.json").write_text(json.dumps(results, indent=2))
    log(f"backtest done in {results['seconds'] / 60:.0f} min")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="only the last two weeks")
    args = ap.parse_args()
    main(fast=args.fast)
