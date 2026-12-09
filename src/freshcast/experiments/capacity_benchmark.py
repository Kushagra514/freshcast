"""Phase 4 benchmark: what to cut when the truck or the cold room is too small.

For a random sample of dark stores, replay the eval week. Each morning the unconstrained policy
wants to top every SKU up to its calibrated order-up-to level. We then shrink capacity to
100% / 90% / 80% / 70% of that wish and compare:
  * pro-rata  - cut every SKU by the same percentage (a common spreadsheet rule)
  * MIP       - choose the cuts that maximise expected profit over forecast scenarios

Truth = recovered demand of the eval week. Capacity and pack sizes are synthetic but reproducible
(the dataset does not record them); see README "Assumptions".

Run:  uv run python -m freshcast.experiments.capacity_benchmark  (needs data/artifacts from the pipeline)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from freshcast.data import load_panel
from freshcast.optimize import StoreProblem, chilled_categories, pack_sizes, prorata_cut, solve_store, store_index
from freshcast.pipeline import load_artifacts
from freshcast.simulate import Economics, simulate

N_STORES = 120
N_SCEN = 30
CAP_FRACS = [1.0, 0.9, 0.8, 0.7]


def scenario_sampler(cal, pred: np.ndarray, scale: np.ndarray, rng: np.random.Generator, m: int) -> np.ndarray:
    """Draw m demand scenarios per SKU from the conformal residual distribution: [m, K]."""
    b = np.digitize(scale, cal.edges)
    out = np.empty((m, len(pred)))
    for i, r in enumerate(cal.residuals):
        sel = np.nonzero(b == i)[0]
        if len(sel):
            draws = r[rng.integers(0, len(r), size=(m, len(sel)))]
            out[:, sel] = pred[sel] + scale[sel] * draws
    return np.maximum(out, 0)


def run_store(idx, truth, pred, scale, up_to, pack, chilled, cal, econ, frac, rng) -> dict[str, dict]:
    caps: dict[int, tuple[float, float]] = {}

    def wish(t, inv):
        return np.maximum(up_to[idx, t] - inv.sum(1), 0)

    def capacity(t, inv):
        if t not in caps:  # capacity is fixed per day from the *unconstrained* plan
            w = wish(t, inv)
            caps[t] = (frac * w.sum(), (inv.sum(1) * chilled).sum() + frac * (w * chilled).sum())
        return caps[t]

    def problem(t, inv):
        truck, cold = capacity(t, inv)
        sc = scenario_sampler(cal, pred[idx, t], scale[idx, t], rng, N_SCEN)
        return StoreProblem(sc, inv.sum(1), pack, chilled, truck, cold)

    def unconstrained(t, inv):
        return np.round(wish(t, inv) / pack) * pack

    def prorata(t, inv):
        return prorata_cut(wish(t, inv), problem(t, inv))

    def mip(t, inv):
        return solve_store(problem(t, inv), econ).order

    out = {}
    for name, fn in (("unconstrained", unconstrained), ("prorata", prorata), ("mip", mip)):
        caps.clear()
        out[name] = simulate(truth[idx], None, econ, order_fn=fn).as_dict()
    return out


def main() -> dict:
    t0 = time.time()
    panel = load_panel()
    arts, cal_all = load_artifacts()
    cal = cal_all["rec"]
    policy = json.loads(Path("data/artifacts/policy.json").read_text())
    econ = Economics(shelf_life=2)
    alpha = policy["shelf_life_2d"]["tuned_alpha"]["rec"]

    o = int(arts["test_origin"])
    truth = arts["test_recovered"][:, o + 1 : o + 8]
    pred, scale = arts["test_rec_pred"], arts["test_rec_scale"]
    up_to = cal.quantile(pred, scale, alpha)
    pack = pack_sizes(arts["test_rec_rm7_raw"][:, 0])
    chilled = chilled_categories(panel.ids["first_category_id"].to_numpy())

    stores = store_index(panel.ids["store_id"].to_numpy())
    rng = np.random.default_rng(0)
    sample = [stores[i] for i in rng.choice(len(stores), size=N_STORES, replace=False)]

    results = {}
    for frac in CAP_FRACS:
        agg: dict[str, dict[str, float]] = {}
        for idx in sample:
            res = run_store(
                idx,
                truth,
                pred,
                scale,
                up_to,
                pack[idx],
                chilled[idx],
                cal,
                econ,
                frac,
                np.random.default_rng(int(idx[0])),
            )
            for pol, r in res.items():
                a = agg.setdefault(pol, {})
                for k in ("demand", "sold", "lost", "ordered", "wasted", "end_inventory", "profit"):
                    a[k] = a.get(k, 0.0) + r[k]
        for a in agg.values():
            a["fill_rate"] = a["sold"] / a["demand"]
            a["waste_rate"] = a["wasted"] / max(a["ordered"], 1e-9)
        base = agg["unconstrained"]["profit"]
        for a in agg.values():
            a["profit_vs_unconstrained"] = a["profit"] / base - 1
        results[f"capacity_{int(frac * 100)}pct"] = agg
        print(
            f"capacity {frac:.0%}: "
            + "  ".join(
                f"{p}: profit {a['profit']:.0f} fill {a['fill_rate']:.3f} waste {a['waste_rate']:.3f}"
                for p, a in agg.items()
            ),
            flush=True,
        )
    results["_meta"] = {
        "stores": N_STORES,
        "series": int(sum(len(i) for i in sample)),
        "scenarios": N_SCEN,
        "alpha": alpha,
        "seconds": time.time() - t0,
    }
    Path("reports/capacity_benchmark.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
