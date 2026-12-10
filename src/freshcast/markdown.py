"""Phase 4b: markdown (discount) suggestions for stock that expires tomorrow.

1. Elasticity. log demand = series effect + day-of-week effect + beta_c * log(price ratio)
   + promotion and holiday effects + noise,
   estimated per top-level category on recovered demand by within-series demeaning (a fixed-effects
   regression). The dataset's `discount` column is the realised price ratio (1 = full price), so
   beta < 0 means discounts lift sales. Caveat: discounts are not randomised (they may be run
   when demand is expected to be weak), so beta is an observational estimate and likely biased
   toward zero. A production system would validate it with store-level price tests.

2. Decision. Each evening, units with one day of life left will be wasted if unsold. Offering
   them at ratio r lifts demand for those units from D to D * r^beta, but customers who would have
   bought at full price now pay r (cannibalisation). Choose r on a grid to maximise
       r * min(q_old, D * r^beta)  -  1 * min(q_old, D)
   i.e. the extra revenue from the old batch versus selling it at full price (unit cost is sunk).

3. Evaluation: `simulate_with_markdown` extends the FIFO simulator with this option.
"""

from __future__ import annotations

import numpy as np

from freshcast.data import OPEN_HOURS, Panel
from freshcast.simulate import Economics, SimResult, terminal_value

RATIOS = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])


def estimate_elasticity(panel: Panel, demand: np.ndarray, fit_days: int, min_obs: int = 2000) -> dict[int, float]:
    """Per first_category_id elasticity beta (clipped to [-4, 0]). demand: recovered [S, D]."""
    y = np.log(demand[:, :fit_days] + 0.05)
    x = np.log(np.clip(panel.cov["discount"][:, :fit_days], 0.2, 1.5))
    # controls: promotions and holidays coincide with discounts; leaving them out would credit
    # the promotion's lift to the price cut (omitted-variable bias)
    ctrl = [panel.cov[c][:, :fit_days].astype(np.float64) for c in ("activity_flag", "holiday_flag")]
    dow = (np.arange(fit_days) + panel.dates[0].astype("datetime64[D]").astype(int) + 3) % 7
    for k in range(7):  # remove global day-of-week means
        y[:, dow == k] -= y[:, dow == k].mean()

    def within(a):  # series fixed effects
        return a - a.mean(axis=1, keepdims=True)

    y, x, ctrl = within(y), within(x), [within(c) for c in ctrl]
    cats = panel.ids["first_category_id"].to_numpy()
    out = {}
    for c in np.unique(cats):
        m = cats == c
        X = np.column_stack([x[m].ravel()] + [z[m].ravel() for z in ctrl])
        if (np.abs(X[:, 0]) > 1e-6).sum() < min_obs:
            out[int(c)] = 0.0
            continue
        beta = np.linalg.lstsq(X, y[m].ravel(), rcond=None)[0][0]
        out[int(c)] = float(np.clip(beta, -4.0, 0.0))
    return out


def best_ratio(q_old: np.ndarray, d: np.ndarray, beta: np.ndarray, ratios: np.ndarray = RATIOS) -> np.ndarray:
    """Vectorised choice of markdown ratio per row (1.0 = no markdown)."""
    gains = np.stack([r * np.minimum(q_old, d * r**beta) - np.minimum(q_old, d) for r in ratios])
    return ratios[np.argmax(gains, axis=0)]


def simulate_with_markdown(
    demand: np.ndarray,  # [S, T] true full-price demand
    order_up_to: np.ndarray,  # [S, T]
    forecast: np.ndarray,  # [S, T] demand forecast used for the markdown decision
    beta: np.ndarray,  # [S] true elasticity per series (how customers respond)
    econ: Economics,
    markdown: bool = True,
    beta_decide: np.ndarray | None = None,  # elasticity the planner believes (default: the true one)
) -> tuple[SimResult, dict]:
    """FIFO shelf-life simulation where the oldest batch can be discounted on its last day."""
    S, T = demand.shape
    L = econ.shelf_life
    inv = np.zeros((S, L))
    tot = dict(sold=0.0, lost=0.0, wasted=0.0, ordered=0.0, revenue=0.0, demand=0.0, md_units=0.0, md_rows=0)
    for t in range(T):
        q = np.maximum(order_up_to[:, t] - inv.sum(1), 0)
        inv[:, L - 1] += q
        D = demand[:, t].astype(float)
        r = np.ones(S)
        if markdown and L > 1:
            r = best_ratio(inv[:, 0], forecast[:, t], beta if beta_decide is None else beta_decide)
        # old batch: demand for it is lifted by the markdown; it is sold first (FIFO)
        d_old = D * r**beta
        sold_old = np.minimum(inv[:, 0], d_old)
        # customers who would have come anyway (D) are served first by the old batch
        regular_served_by_old = np.minimum(sold_old, D)
        remaining = D - regular_served_by_old
        inv[:, 0] -= sold_old
        sold = sold_old.copy()
        revenue = r * sold_old * econ.price
        for j in range(1, L):
            take = np.minimum(inv[:, j], remaining)
            inv[:, j] -= take
            remaining -= take
            sold += take
            revenue += take * econ.price
        tot["sold"] += sold.sum()
        tot["lost"] += remaining.sum()
        tot["wasted"] += inv[:, 0].sum()
        tot["ordered"] += q.sum()
        tot["revenue"] += revenue.sum()
        tot["demand"] += D.sum()
        tot["md_units"] += sold_old[r < 1].sum()
        tot["md_rows"] += int((r < 1).sum())
        inv = np.concatenate([inv[:, 1:], np.zeros((S, 1))], axis=1)
    profit = (
        tot["revenue"]
        - econ.unit_cost * tot["ordered"]
        - econ.goodwill * tot["lost"]
        + terminal_value(inv.sum(1), demand[:, -1], econ)
    )
    res = SimResult(
        demand=float(tot["sold"] + tot["lost"]),  # includes markdown-induced extra demand
        sold=float(tot["sold"]),
        lost=float(tot["lost"]),
        ordered=float(tot["ordered"]),
        wasted=float(tot["wasted"]),
        end_inventory=float(inv.sum()),
        profit=float(profit),
    )
    return res, {"markdown_sku_days": tot["md_rows"], "markdown_units": float(tot["md_units"])}


def stockout_free(panel: Panel, days: slice) -> np.ndarray:
    return panel.stock[:, days, OPEN_HOURS].sum(axis=2) == 0
