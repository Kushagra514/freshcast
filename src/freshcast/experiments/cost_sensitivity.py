"""Phase 5b: how sensitive are the conclusions to the (assumed) economics?

The dataset has no prices, costs or shelf lives, so every money number rests on assumptions.
Sweep unit cost (margin), lost-sale goodwill and shelf life. For each scenario:
re-tune every policy's knob on the validation week, then score once on the eval week.
If the recovered-demand policy wins across the grid, the conclusion doesn't depend on our guesses.

Run:  uv run python -m freshcast.experiments.cost_sensitivity   (needs data/artifacts)
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from freshcast.data import load_panel
from freshcast.pipeline import ALPHAS, HEURISTIC_MULTS, load_artifacts
from freshcast.simulate import Economics, simulate

UNIT_COSTS = [0.5, 0.6, 0.7, 0.8]
GOODWILL = [0.0, 0.3, 0.6]
SHELF_LIFE = [1, 2, 3]
# Low-margin scenarios have critical ratios as low as 0.2, below the pipeline's default grids,
# so the sweep searches wider grids (otherwise no policy could order lean enough).
GRID_ALPHAS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, *ALPHAS]
GRID_MULTS = [0.3, 0.4, 0.5, 0.6, 0.7, *HEURISTIC_MULTS]


def best(fn, grid, truth, econ):
    profits = [simulate(truth, fn(x), econ).profit for x in grid]
    return grid[int(np.argmax(profits))]


def main() -> dict:
    panel = load_panel()
    a, cal = load_artifacts()
    vo, to = int(a["val_origin"]), int(a["test_origin"])
    val_truth = a["val_recovered"][:, vo + 1 : vo + 8]
    test_truth = a["test_recovered"][:, to + 1 : to + 8]
    test_raw = panel.daily_sales[:, to + 1 : to + 8]

    def pol(tag, name):
        return lambda alpha: cal[name].quantile(a[f"{tag}_{name}_pred"], a[f"{tag}_{name}_scale"], alpha)

    def heur(tag):
        return lambda k: k * a[f"{tag}_raw_rm7_raw"]

    rows = []
    for c, g, life in itertools.product(UNIT_COSTS, GOODWILL, SHELF_LIFE):
        econ = Economics(unit_cost=c, goodwill=g, shelf_life=life)
        k = best(heur("val"), GRID_MULTS, val_truth, econ)
        ar = best(pol("val", "raw"), GRID_ALPHAS, val_truth, econ)
        ac = best(pol("val", "rec"), GRID_ALPHAS, val_truth, econ)
        res = {}
        for truth_name, truth in (("recovered", test_truth), ("raw_sales", test_raw)):
            h = simulate(truth, heur("test")(k), econ)
            r = simulate(truth, pol("test", "raw")(ar), econ)
            v = simulate(truth, pol("test", "rec")(ac), econ)
            res[truth_name] = {
                "heuristic_profit": h.profit,
                "raw_profit": r.profit,
                "rec_profit": v.profit,
                "rec_vs_heuristic": v.profit / h.profit - 1 if h.profit > 0 else float("nan"),
                "rec_vs_raw": v.profit / r.profit - 1 if r.profit > 0 else float("nan"),
                "fill": {"heuristic": h.fill_rate, "raw": r.fill_rate, "rec": v.fill_rate},
                "waste": {"heuristic": h.waste_rate, "raw": r.waste_rate, "rec": v.waste_rate},
            }
        rows.append(
            {
                "unit_cost": c,
                "goodwill": g,
                "shelf_life": life,
                "critical_ratio": econ.critical_ratio,
                "alpha_raw": ar,
                "alpha_rec": ac,
                "heuristic_mult": k,
                **res,
            }
        )
        rr = res["recovered"]
        print(
            f"c={c} g={g} L={life}  rec vs heur {rr['rec_vs_heuristic']:+.1%}  rec vs raw {rr['rec_vs_raw']:+.1%}"
            f"  (raw-sales truth: {res['raw_sales']['rec_vs_raw']:+.1%})",
            flush=True,
        )

    def share(key, truth):
        vals = [r[truth][key] for r in rows if np.isfinite(r[truth][key])]
        return {"wins": int(sum(v > 0 for v in vals)), "of": len(vals), "median": float(np.median(vals))}

    summary = {
        t: {"rec_vs_heuristic": share("rec_vs_heuristic", t), "rec_vs_raw": share("rec_vs_raw", t)}
        for t in ("recovered", "raw_sales")
    }
    out = {"summary": summary, "grid": rows}
    Path("reports/cost_sensitivity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))
    return out


if __name__ == "__main__":
    main()
