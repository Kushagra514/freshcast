"""Shelf-life-aware inventory simulator: what an ordering policy actually costs in money.

Each morning (the dataset shows a ~6 AM restock), every dark store receives an order that tops
the SKU up to a target level. Stock is sold oldest-first (FIFO). Units that reach the end of their
shelf life are thrown away. Demand that finds no stock is lost.

Vectorised over all series: inventory is an [S, L] array where column j holds units with j+1
days of shelf life left.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def terminal_value(end_stock: np.ndarray, last_day_demand: np.ndarray, econ: Economics) -> float:
    """Value of stock left when the evaluation window closes.

    Refunding all of it at cost lets a policy dump orders into the last days for free (an earlier
    DFL result exploited exactly this). With a short shelf life only about one day of demand can
    still sell, so stock is credited at cost up to the last day's demand per SKU; the rest is
    treated as written off.
    """
    return float(econ.unit_cost * np.minimum(end_stock, np.asarray(last_day_demand, dtype=np.float64)).sum())


@dataclass(frozen=True)
class Economics:
    price: float = 1.0  # revenue per unit (data is in normalised units, so price = 1)
    unit_cost: float = 0.70  # purchase cost per unit: ~30% gross margin on fresh produce
    goodwill: float = 0.30  # extra cost of a lost sale (customer switches app, may churn)
    shelf_life: int = 2  # days a unit can sit in the dark store before it must be discarded

    @property
    def critical_ratio(self) -> float:
        """Single-period newsvendor optimum: P(demand <= order) = cu / (cu + co)."""
        cu = self.price - self.unit_cost + self.goodwill
        co = self.unit_cost
        return cu / (cu + co)


@dataclass
class SimResult:
    demand: float
    sold: float
    lost: float
    ordered: float
    wasted: float
    end_inventory: float
    profit: float

    @property
    def fill_rate(self) -> float:
        return self.sold / max(self.demand, 1e-9)

    @property
    def waste_rate(self) -> float:
        return self.wasted / max(self.ordered, 1e-9)

    def as_dict(self) -> dict[str, float]:
        d = asdict(self)
        d.update(fill_rate=self.fill_rate, waste_rate=self.waste_rate)
        return d


def step(inv: np.ndarray, q: np.ndarray, demand: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Advance one day. inv: [N, L] units by days of shelf life left (column 0 = expires tonight).

    Receives q fresh units, sells FIFO against demand, discards what expires, ages the rest.
    Returns the new inventory and per-row flows (sold, lost, wasted).
    """
    inv = inv.copy()
    inv[:, -1] += q
    need = demand.astype(np.float64).copy()
    for j in range(inv.shape[1]):  # FIFO: oldest (fewest days left) first
        take = np.minimum(inv[:, j], need)
        inv[:, j] -= take
        need -= take
    flows = {"sold": demand - need, "lost": need, "wasted": inv[:, 0].copy()}
    inv = np.concatenate([inv[:, 1:], np.zeros((inv.shape[0], 1))], axis=1)
    return inv, flows


def simulate(demand: np.ndarray, order_up_to: np.ndarray, econ: Economics = Economics(), order_fn=None) -> SimResult:
    """demand, order_up_to: [S, T]. Returns totals over all series and days.

    By default each day's order tops the SKU up to ``order_up_to``. ``order_fn(t, inv)`` can
    override that (for example, a capacity-constrained optimiser) and must return units to ship [S].
    End-of-horizon inventory is valued at purchase cost, so a policy isn't rewarded for simply
    running stock down on the last day.
    """
    S, T = demand.shape
    inv = np.zeros((S, econ.shelf_life), dtype=np.float64)
    tot = dict(sold=0.0, lost=0.0, ordered=0.0, wasted=0.0)
    for t in range(T):
        q = order_fn(t, inv) if order_fn is not None else np.maximum(order_up_to[:, t] - inv.sum(1), 0)
        inv, flows = step(inv, q, demand[:, t])
        tot["ordered"] += float(q.sum())
        for k, v in flows.items():
            tot[k] += float(v.sum())
    end_inv = inv.sum()
    profit = (
        econ.price * tot["sold"]
        - econ.unit_cost * tot["ordered"]
        - econ.goodwill * tot["lost"]
        + terminal_value(inv.sum(1), demand[:, -1], econ)
    )
    return SimResult(demand=float(demand.sum()), end_inventory=float(end_inv), profit=float(profit), **tot)
