"""Phase 5: decision-focused learning (DFL), training on the cost of the orders, not forecast error.

Predict-then-optimise (PTO), the standard approach:  forecast -> calibrated quantile at one
tuned alpha -> order. Every SKU gets the same alpha. But the best safety stock depends on things
the single-period newsvendor ignores: units carried over with 1–2 days of shelf life left, how
much the forecast's errors are correlated across the week, and how slow a SKU is (packs, zeros).

DFL learns the order-up-to level directly. A small network adjusts each SKU-day's PTO level,
and is trained by back-propagating *profit* through a differentiable version of the
shelf-life simulator (FIFO selling, expiry, lost sales). Hard min/max are replaced by smooth
versions whose sharpness is annealed during training, so that by the end the training
objective matches the real simulator.

Protocol: train on backtest weeks 69 & 76, early-stop on week 83, score once on the eval week 90
with the exact (non-smooth) simulator. Conformal quantiles for each week come from the previous
week's residuals only.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from freshcast.calibrate import ConformalQuantiles
from freshcast.simulate import Economics


def smooth_relu(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    return nn.functional.softplus(x * k) / k


def smooth_min(a: torch.Tensor, b: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    return a - smooth_relu(a - b, k)


def diff_simulate(order_up_to: torch.Tensor, demand: torch.Tensor, econ: Economics, k: torch.Tensor) -> torch.Tensor:
    """Differentiable twin of simulate.simulate. Profit per row [N]; end stock credited as in terminal_value."""
    N, T = demand.shape
    L = econ.shelf_life
    k = k.reshape(-1)  # one sharpness per row; a [N, 1] tensor would broadcast to [N, N]
    if k.numel() != N:
        raise ValueError("k must have one value per row")
    inv = [torch.zeros(N, dtype=demand.dtype) for _ in range(L)]  # inv[j]: units with j+1 days left
    profit = torch.zeros(N, dtype=demand.dtype)
    for t in range(T):
        q = smooth_relu(order_up_to[:, t] - sum(inv), k)
        inv[L - 1] = inv[L - 1] + q
        need = demand[:, t]
        sold = torch.zeros(N, dtype=demand.dtype)
        for j in range(L):
            take = smooth_min(inv[j], need, k)
            take = torch.clamp(take, min=0)
            inv[j] = inv[j] - take
            need = need - take
            sold = sold + take
        profit = profit + econ.price * sold - econ.unit_cost * q - econ.goodwill * need
        inv = inv[1:] + [torch.zeros(N, dtype=demand.dtype)]  # inv[0] (expired) dropped = waste
    return profit + econ.unit_cost * torch.clamp(smooth_min(sum(inv), demand[:, -1], k), min=0)


class OrderNet(nn.Module):
    """Per SKU-week: 7 PTO levels + context -> 7 multiplicative/additive adjustments."""

    def __init__(self, n_in: int, d: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 7))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, pto: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return nn.functional.softplus(pto / scale + self.net(x)) * scale  # starts ~ PTO (softplus(z) ~ z for z >~ 2)


def features(pred: np.ndarray, pto: np.ndarray, scale: np.ndarray, rm7_raw: np.ndarray) -> np.ndarray:
    """[N, 7] arrays -> [N, F] standardised-ish features (all scale-free)."""
    s = scale
    return np.concatenate(
        [
            np.log1p(pred / s),
            np.log1p(pto / s),
            np.log1p(rm7_raw[:, :1] / s[:, :1]),
            np.log(s[:, :1]),
            (pred.std(1, keepdims=True) / (pred.mean(1, keepdims=True) + 1e-3)),
        ],
        axis=1,
    ).astype(np.float32)


def pto_levels(prev_pred, prev_truth, prev_scale, pred, scale, alpha):
    cal = ConformalQuantiles.fit(prev_truth.ravel(), prev_pred.ravel(), prev_scale.ravel())
    return cal.quantile(pred, scale, alpha)


def train_dfl(
    train_sets: list[dict],
    val_set: dict,
    econ: Economics,
    epochs: int = 30,
    batch: int = 4096,
    lr: float = 3e-3,
    seed: int = 0,
    verbose: bool = True,
) -> tuple[OrderNet, list[dict]]:
    """Each set: dict(x [N,F], pto [N,7], scale [N,7], demand [N,7]) as numpy arrays."""
    torch.manual_seed(seed)
    cat = {k: torch.from_numpy(np.concatenate([s[k] for s in train_sets]).astype(np.float32)) for k in train_sets[0]}
    val = {k: torch.from_numpy(v.astype(np.float32)) for k, v in val_set.items()}
    net = OrderNet(cat["x"].shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    n = len(cat["x"])
    history, best_state, best_val = [], None, -np.inf
    for ep in range(epochs):
        temp = 0.2 * (0.02 / 0.2) ** (ep / max(epochs - 1, 1))  # anneal smoothness: 0.2 -> 0.02 of scale
        perm = torch.randperm(n)
        net.train()
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            k = 1.0 / (temp * cat["scale"][idx, :1])
            S = net(cat["x"][idx], cat["pto"][idx], cat["scale"][idx])
            profit = diff_simulate(S, cat["demand"][idx], econ, k)
            loss = -profit.sum() / cat["demand"][idx].sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            from freshcast.simulate import simulate

            S_val = net(val["x"], val["pto"], val["scale"]).numpy()
            vp = simulate(val["demand"].numpy(), S_val, econ).profit
        history.append({"epoch": ep + 1, "temp": temp, "val_profit": vp})
        if vp > best_val:
            best_val, best_state = vp, {k: v.clone() for k, v in net.state_dict().items()}
        if verbose:
            print(f"    dfl epoch {ep + 1}/{epochs} temp {temp:.3f} val profit {vp:,.0f}", flush=True)
    net.load_state_dict(best_state)
    return net, history


@torch.no_grad()
def predict_levels(net: OrderNet, s: dict) -> np.ndarray:
    net.eval()
    t = {k: torch.from_numpy(v.astype(np.float32)) for k, v in s.items() if k != "demand"}
    return net(t["x"], t["pto"], t["scale"]).numpy()
