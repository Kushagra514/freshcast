"""Hierarchical reconciliation (MinT with a diagonal weight matrix, a.k.a. WLS-var).

Hierarchy: total -> city -> store -> SKU-store series (50,000 bottom series).
Aggregate series are smoother and easier to forecast, so a store-level forecast carries real
information about its SKUs. MinT combines forecasts made independently at every level into one
coherent set (SKUs add up to stores, stores to cities) that minimises total error variance:

    b~ = (S' W^-1 S)^-1 S' W^-1 y^          (S = summing matrix, W = diag of base-forecast error variances)

A dense solve is impossible at 50k bottoms (the total row makes S'W^-1S dense), but its
mat-vec is cheap: x -> W_b^-1 x + sum_l A_l' W_l^-1 A_l x, where A_l aggregates bottoms to
level l. So we solve with preconditioned conjugate gradients, one solve per horizon.

Full MinT (shrinkage covariance) is out of reach at this size; the diagonal version is the
standard scalable choice (Wickramasuriya et al., 2019).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg


def aggregator(group_ids: np.ndarray) -> tuple[csr_matrix, np.ndarray]:
    """Sparse [n_groups, n_bottom] 0/1 matrix summing bottoms into their group, plus group keys."""
    keys, inv = np.unique(group_ids, return_inverse=True)
    n = len(group_ids)
    return csr_matrix((np.ones(n), (inv, np.arange(n))), shape=(len(keys), n)), keys


@dataclass
class Hierarchy:
    levels: dict[str, csr_matrix]  # name -> A_l  (aggregate levels only; bottom is implicit)

    @classmethod
    def from_ids(cls, city: np.ndarray, store: np.ndarray) -> Hierarchy:
        n = len(city)
        return cls(
            {
                "total": csr_matrix(np.ones((1, n))),
                "city": aggregator(city)[0],
                "store": aggregator(store)[0],
            }
        )

    def aggregate(self, bottom: np.ndarray) -> dict[str, np.ndarray]:
        """bottom: [S, H] -> {level: [n_l, H]}"""
        return {k: np.asarray(A @ bottom) for k, A in self.levels.items()}


def mint_wls(
    h: Hierarchy,
    base_bottom: np.ndarray,  # [S, H]
    base_levels: dict[str, np.ndarray],  # level -> [n_l, H]
    var_bottom: np.ndarray,  # [S] error variance of bottom base forecasts
    var_levels: dict[str, np.ndarray],  # level -> [n_l]
    tol: float = 1e-8,
    maxiter: int = 500,
) -> np.ndarray:
    """Reconciled bottom forecasts [S, H] (aggregate by summing; coherent by construction)."""
    eps = 1e-9
    wb = 1.0 / np.maximum(var_bottom, eps)
    wl = {k: 1.0 / np.maximum(v, eps) for k, v in var_levels.items()}
    S, H = base_bottom.shape

    def matvec(x):
        out = wb * x
        for k, A in h.levels.items():
            out = out + A.T @ (wl[k] * (A @ x))
        return out

    # Jacobi preconditioner: diag(S'W^-1S) = wb + sum_l w_l[group of bottom]
    diag = wb.copy()
    for k, A in h.levels.items():
        diag += A.T @ wl[k]
    op = LinearOperator((S, S), matvec=matvec, dtype=np.float64)
    prec = LinearOperator((S, S), matvec=lambda x: x / diag, dtype=np.float64)

    out = np.empty_like(base_bottom, dtype=np.float64)
    for j in range(H):
        rhs = wb * base_bottom[:, j]
        for k, A in h.levels.items():
            rhs = rhs + A.T @ (wl[k] * base_levels[k][:, j])
        sol, info = cg(op, rhs, x0=base_bottom[:, j].astype(np.float64), rtol=tol, maxiter=maxiter, M=prec)
        if info > 0:
            raise RuntimeError(f"CG did not converge for horizon {j} ({info} iterations)")
        out[:, j] = sol
    return out
