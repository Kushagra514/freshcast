"""Phase 5a benchmark: predict-then-optimise vs decision-focused learning.

Uses out-of-sample forecasts from the rolling backtest (data/artifacts/backtest.npz).
  * train weeks: 69, 76     (conformal residuals from 62, 69)
  * val week:    83         (PTO alpha tuned here; DFL early-stops here)
  * test week:   90         (official eval week; scored once)

Run:  uv run python -m freshcast.experiments.dfl_benchmark
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from freshcast.data import load_panel
from freshcast.dfl import features, predict_levels, pto_levels, train_dfl
from freshcast.pipeline import ALPHAS, HEURISTIC_MULTS
from freshcast.simulate import Economics, simulate

MODEL = "lgbm_rec"
PREV = {69: 62, 76: 69, 83: 76, 90: 83}


def main(shelf_life: int = 2) -> dict:
    panel = load_panel()
    z = np.load("data/artifacts/backtest.npz")
    econ = Economics(shelf_life=shelf_life)

    def week(F, alpha):
        G = PREV[F]
        pred, scale, truth = z[f"w{F}_{MODEL}"], z[f"w{F}_scale"], z[f"w{F}_truth"]
        pto = pto_levels(z[f"w{G}_{MODEL}"], z[f"w{G}_truth"], z[f"w{G}_scale"], pred, scale, alpha)
        return {"x": features(pred, pto, scale, z[f"w{F}_rm7_raw"]), "pto": pto, "scale": scale, "demand": truth}

    # 1. tune PTO alpha and the heuristic on the validation week
    val_truth = z["w83_truth"]
    alpha = ALPHAS[int(np.argmax([simulate(val_truth, week(83, a)["pto"], econ).profit for a in ALPHAS]))]
    kmult = HEURISTIC_MULTS[
        int(np.argmax([simulate(val_truth, k * z["w83_rm7_raw"], econ).profit for k in HEURISTIC_MULTS]))
    ]
    print(f"PTO alpha tuned on week 83: {alpha}; heuristic multiplier {kmult}", flush=True)

    # 2. DFL: start from PTO at the tuned alpha and learn adjustments
    net, history = train_dfl([week(69, alpha), week(76, alpha)], week(83, alpha), econ)

    # 3. score once on the eval week
    test = week(90, alpha)
    levels = {
        "heuristic": kmult * z["w90_rm7_raw"],
        "pto_conformal": test["pto"],
        "dfl": predict_levels(net, test),
    }
    raw = panel.daily_sales[:, 90:97]
    out = {"alpha": alpha, "heuristic_mult": kmult, "history": history, "test": {}}
    for truth_name, truth in (("recovered", test["demand"]), ("raw_sales", raw)):
        res = {k: simulate(truth, v, econ).as_dict() for k, v in levels.items()}
        base = res["heuristic"]["profit"]
        for v in res.values():
            v["profit_vs_heuristic"] = v["profit"] / base - 1
        out["test"][truth_name] = res
        print(
            truth_name,
            {k: (round(v["profit"]), round(v["fill_rate"], 4), round(v["waste_rate"], 4)) for k, v in res.items()},
        )
    adj = levels["dfl"] / np.maximum(levels["pto_conformal"], 1e-6)
    out["dfl_adjustment_ratio_quantiles"] = np.quantile(adj, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist()
    Path("reports/dfl_benchmark.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
