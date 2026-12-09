"""Phase 2 benchmark: compare demand-recovery methods on the hidden-stockout test.

Fully-stocked days are split into disjoint pools. Learned imputers train on pool A, and every
method is scored on pool B with real donor stockout masks.

Run:  uv run python -m freshcast.experiments.recovery_benchmark
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from freshcast.data import OPEN_HOURS, load_panel
from freshcast.recovery import fit_profiles, recover_hours
from freshcast.recovery_ml import LGBMImputer, sample_masked_days, split_clean_pool
from freshcast.recovery_nn import MLPImputer

FIT_DAYS = 83


def score(rec: np.ndarray, y_true: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    hidden_true = (y_true * mask).sum(1)
    hidden_rec = (rec * mask).sum(1)
    tot = hidden_true.sum()
    hidden_frac = mask[:, OPEN_HOURS].mean(1)
    out = {
        "wape_hidden": float(np.abs(hidden_rec - hidden_true).sum() / tot),
        "bias_hidden": float((hidden_rec - hidden_true).sum() / tot),
        "wape_day": float(np.abs(rec.sum(1) - y_true.sum(1)).sum() / y_true.sum()),
    }
    for name, sel in [("short_gap", hidden_frac <= 0.25), ("long_gap", hidden_frac > 0.25)]:
        t = hidden_true[sel].sum()
        out[f"bias_hidden_{name}"] = float((hidden_rec[sel] - hidden_true[sel]).sum() / max(t, 1e-9))
        out[f"wape_hidden_{name}"] = float(np.abs(hidden_rec[sel] - hidden_true[sel]).sum() / max(t, 1e-9))
    return out


def main() -> dict:
    t0 = time.time()
    panel = load_panel()
    prof = fit_profiles(panel, FIT_DAYS)
    pool_train, pool_eval = split_clean_pool(panel, FIT_DAYS)
    print(f"clean-day pools: train {len(pool_train):,} / eval {len(pool_eval):,}", flush=True)

    print("training LightGBM imputer", flush=True)
    lgbm = LGBMImputer().fit(panel, prof, FIT_DAYS, pool_train)
    print("training MLP imputer", flush=True)
    mlp = MLPImputer().fit(panel, prof, FIT_DAYS, pool_train)

    b, y_true = sample_masked_days(panel, FIT_DAYS, 200_000, seed=7, pool=pool_eval)
    share, hm, prior = prof.share[b.rows], prof.hour_mean[b.rows], prof.day_level[b.rows, b.days]
    methods = {
        "observed": recover_hours(b.y_obs, b.mask, share, hm, prior, "observed"),
        "hour_mean": recover_hours(b.y_obs, b.mask, share, hm, prior, "hour_mean"),
        "profile_scale": recover_hours(b.y_obs, b.mask, share, hm, prior, "profile_scale"),
        "lgbm_imputer": lgbm.recover(panel, prof, b),
        "mlp_imputer": mlp.recover(panel, prof, b),
    }
    methods["ensemble_lgbm_mlp"] = (methods["lgbm_imputer"] + methods["mlp_imputer"]) / 2
    results = {name: score(rec, y_true, b.mask) for name, rec in methods.items()}
    results["_meta"] = {
        "eval_days": len(b.rows),
        "fit_days": FIT_DAYS,
        "mlp_loss_history": mlp.history,
        "seconds": time.time() - t0,
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/recovery_benchmark.json").write_text(json.dumps(results, indent=2))
    for k, v in results.items():
        if not k.startswith("_"):
            print(f"{k:20s} " + "  ".join(f"{m}={x:+.3f}" for m, x in v.items()))
    return results


if __name__ == "__main__":
    main()
