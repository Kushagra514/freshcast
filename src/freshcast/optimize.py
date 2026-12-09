"""Capacity-constrained replenishment as a mixed-integer program (sample-average approximation).

Per dark store and day, the unconstrained policy wants to top each SKU up to its order-up-to
level. Reality adds limits:
  * truck / picking capacity per store per day   (sum of units shipped <= C_store)
  * cold-storage space per store                 (on-hand + shipped chilled units <= K_store)
  * case packs                                   (ship whole packs: q = pack * n, n integer)

When capacity binds, *which* SKUs to cut matters. Cutting a SKU whose demand is far below its
safety stock costs almost nothing; cutting a fast seller that will stock out costs a lot. The MIP
picks the cuts by maximising expected profit over demand scenarios drawn from the calibrated
forecast distribution:

  max  1/M * sum_m sum_k [ (p + g) * sold_mk ]  -  sum_k c * q_k  -  g * E[D_k]   (+ salvage of leftovers)
  s.t. sold_mk <= D_mk,   sold_mk <= inv_k + q_k,   q_k = pack_k * n_k,  n_k in Z+,  capacity rows.

(p = price, c = unit cost, g = goodwill cost of a lost sale. Leftovers that survive another day
keep a salvage value; with a 1-day shelf life they are worth nothing.)

Solved with HiGHS through scipy.optimize.milp. Typical store: ~56 SKUs x 30 scenarios -> ~1.7k vars.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix

from freshcast.simulate import Economics


@dataclass
class StoreProblem:
    scenarios: np.ndarray  # [M, K] demand scenarios for the K SKUs of one store
    on_hand: np.ndarray  # [K] usable units already in the store
    pack: np.ndarray  # [K] case-pack size (units)
    chilled: np.ndarray  # [K] bool, uses cold storage
    truck_cap: float  # max units shipped today
    cold_cap: float  # max chilled units on hand after delivery


@dataclass
class StoreSolution:
    order: np.ndarray  # [K] units to ship
    expected_profit: float
    status: str


def solve_store(
    pb: StoreProblem, econ: Economics, salvage_frac: float | None = None, time_limit: float = 5.0
) -> StoreSolution:
    M, K = pb.scenarios.shape
    p, c, g = econ.price, econ.unit_cost, econ.goodwill
    if salvage_frac is None:  # unsold units can be sold tomorrow if shelf life allows
        salvage_frac = 0.0 if econ.shelf_life <= 1 else 0.85
    v = salvage_frac * c

    # variables: n_k (integer packs) [K], sold_mk [M*K], left_mk [M*K]
    nv = K + 2 * M * K
    cost = np.zeros(nv)
    cost[:K] = c * pb.pack  # minimise negative profit
    cost[K : K + M * K] = -(p + g) / M
    cost[K + M * K :] = -v / M

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for m in range(M):
        for k in range(K):
            s_idx = K + m * K + k
            l_idx = K + M * K + m * K + k
            # sold + left - pack*n = on_hand   (stock balance)
            rows += [r, r, r]
            cols += [s_idx, l_idx, k]
            vals += [1.0, 1.0, -pb.pack[k]]
            lo.append(pb.on_hand[k])
            hi.append(pb.on_hand[k])
            r += 1
    A_bal = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    cons = [LinearConstraint(A_bal, lo, hi)]

    truck = np.zeros(nv)
    truck[:K] = pb.pack
    cold = np.zeros(nv)
    cold[:K] = pb.pack * pb.chilled
    cons.append(LinearConstraint(csr_matrix(truck), -np.inf, pb.truck_cap))
    cons.append(LinearConstraint(csr_matrix(cold), -np.inf, max(pb.cold_cap - (pb.on_hand * pb.chilled).sum(), 0)))

    ub = np.concatenate([np.full(K, np.inf), pb.scenarios.ravel(), np.full(M * K, np.inf)])
    integrality = np.concatenate([np.ones(K), np.zeros(2 * M * K)])
    res = milp(
        cost,
        constraints=cons,
        bounds=Bounds(np.zeros(nv), ub),
        integrality=integrality,
        options={"time_limit": time_limit, "mip_rel_gap": 1e-3},
    )
    if res.x is None:
        return StoreSolution(np.zeros(K), float("nan"), res.message)
    n = np.round(res.x[:K])
    profit = -res.fun - g * pb.scenarios.mean(0).sum()
    return StoreSolution(n * pb.pack, float(profit), "optimal" if res.status == 0 else res.message)


def prorata_cut(desired: np.ndarray, pb: StoreProblem) -> np.ndarray:
    """Baseline: scale every SKU's order by the same factor until capacities hold, round down to packs."""
    q = np.maximum(desired, 0)
    f = 1.0
    tot = q.sum()
    if tot > pb.truck_cap:
        f = min(f, pb.truck_cap / tot)
    chilled_room = max(pb.cold_cap - (pb.on_hand * pb.chilled).sum(), 0)
    tot_c = (q * pb.chilled).sum()
    if tot_c > chilled_room:
        f = min(f, chilled_room / tot_c)
    return np.floor(q * f / pb.pack) * pb.pack


def expected_profit(order: np.ndarray, pb: StoreProblem, econ: Economics, salvage_frac: float = 0.85) -> float:
    """Single-day expected profit of an order over the scenarios (same objective as the MIP)."""
    v = (0.0 if econ.shelf_life <= 1 else salvage_frac) * econ.unit_cost
    stock = pb.on_hand + order
    sold = np.minimum(pb.scenarios, stock)
    lost = pb.scenarios - sold
    left = stock - sold
    return float((econ.price * sold - econ.goodwill * lost + v * left).mean(0).sum() - econ.unit_cost * order.sum())


# 1 = chilled/frozen. Category semantics are anonymised in the dataset, so we assign a
# reproducible pseudo-random half of first-level categories to cold storage (documented assumption).
def chilled_categories(first_category_ids: np.ndarray, seed: int = 0) -> np.ndarray:
    cats = np.unique(first_category_ids)
    rng = np.random.default_rng(seed)
    cold = set(rng.choice(cats, size=len(cats) // 2, replace=False).tolist())
    return np.isin(first_category_ids, list(cold))


def pack_sizes(daily_level: np.ndarray) -> np.ndarray:
    """Pack size ~ 1/4 of typical daily demand, rounded to a 'nice' unit (data units are normalised)."""
    raw = np.maximum(daily_level / 4, 0.1)
    nice = np.array([0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0])
    return nice[np.abs(nice[None, :] - raw[:, None]).argmin(1)]


def store_index(store_ids: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(store_ids, kind="stable")
    _, starts = np.unique(store_ids[order], return_index=True)
    return np.split(order, starts[1:])
