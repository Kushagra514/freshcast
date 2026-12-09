"""Phase 4b benchmark: does a last-day markdown cut waste and add profit on the eval week?

Elasticities are fitted on the 90 training days. Order levels are the tuned recovered-demand
policy from the pipeline artifacts. Both arms share the same orders; only the markdown differs.
Also reports a +/-50% elasticity stress test, because the observational estimate is uncertain.

Run:  uv run python -m freshcast.experiments.markdown_benchmark   (needs data/artifacts)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from freshcast.data import load_panel
from freshcast.markdown import estimate_elasticity, simulate_with_markdown
from freshcast.pipeline import load_artifacts
from freshcast.simulate import Economics


def main() -> dict:
    panel = load_panel()
    a, cal = load_artifacts()
    pol = json.loads(Path("data/artifacts/policy.json").read_text())
    to = int(a["test_origin"])
    rec = a["test_recovered"]
    truth = rec[:, to + 1 : to + 8]
    pred, scale = a["test_rec_pred"], a["test_rec_scale"]
    betas = estimate_elasticity(panel, rec, panel.n_train_days)
    cats = panel.ids["first_category_id"].to_numpy()
    beta = np.array([betas[int(c)] for c in cats])
    print("elasticity by category:", {k: round(v, 2) for k, v in sorted(betas.items())})

    out = {"elasticity_by_category": betas, "shelf_life": {}}
    for life in (2, 3):
        econ = Economics(shelf_life=life)
        alpha = pol[f"shelf_life_{life}d"]["tuned_alpha"]["rec"]
        levels = cal["rec"].quantile(pred, scale, alpha)
        base, _ = simulate_with_markdown(truth, levels, pred, beta, econ, markdown=False)
        row = {"alpha": alpha, "no_markdown": base.as_dict()}
        for name, mult in (("markdown", 1.0), ("markdown_beta_x0.5", 0.5), ("markdown_beta_x1.5", 1.5)):
            # decisions use the estimated beta; reality uses beta * mult (stress test)
            res, info = simulate_with_markdown(truth, levels, pred, beta * mult, econ, beta_decide=beta)
            d = res.as_dict()
            d.update(
                info, profit_uplift=res.profit / base.profit - 1, waste_cut=1 - res.wasted / max(base.wasted, 1e-9)
            )
            row[name] = d
        out["shelf_life"][f"{life}d"] = row
        m = row["markdown"]
        print(
            f"L={life}: profit {m['profit_uplift']:+.2%}, waste -{m['waste_cut']:.1%}, "
            f"stress x0.5 {row['markdown_beta_x0.5']['profit_uplift']:+.2%}, "
            f"x1.5 {row['markdown_beta_x1.5']['profit_uplift']:+.2%}"
        )
    Path("reports/markdown_benchmark.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    main()
