"""Neural masked imputer: one network fills all hidden hours of a day jointly.

Training follows SAITS-style masked modelling: each epoch draws *fresh* real stockout masks for
the fully-stocked training days, so the network never sees the same (day, mask) pair twice.
Inputs are scale-free (divided by the series' prior daily level), so one network serves fast and
slow SKUs alike; the loss is volume-weighted to match WAPE.

Architecture: residual MLP over the 24-hour vector + context, with a learned product-category
embedding. Small enough to train on CPU in minutes.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from freshcast.data import Panel
from freshcast.recovery import Profiles
from freshcast.recovery_ml import DayBatch, sample_masked_days

EPS = 1e-3
N_CTX = 6 + 7  # log prior, discount, holiday, activity, precpt, temp, + day-of-week one-hot


def _inputs(panel: Panel, prof: Profiles, b: DayBatch):
    prior = prof.day_level[b.rows, b.days].astype(np.float32) + EPS
    share = prof.share[b.rows]
    hm = prof.hour_mean[b.rows] / prior[:, None]
    yo = b.y_obs / prior[:, None]
    dow = (panel.dates[b.days].astype("int64") - 4) % 7
    ctx = np.column_stack(
        [
            np.log(prior),
            panel.cov["discount"][b.rows, b.days],
            panel.cov["holiday_flag"][b.rows, b.days],
            panel.cov["activity_flag"][b.rows, b.days],
            np.log1p(panel.cov["precpt"][b.rows, b.days]),
            panel.cov["avg_temperature"][b.rows, b.days] / 30,
            np.eye(7, dtype=np.float32)[dow],
        ]
    )
    x = np.concatenate([yo, b.mask, share * 24, hm, ctx], axis=1).astype(np.float32)
    cat = panel.ids["first_category_id"].to_numpy()[b.rows]
    return torch.from_numpy(x), torch.from_numpy(cat.astype(np.int64)), prior


class Block(nn.Module):
    def __init__(self, d: int, p: float):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(p), nn.Linear(d * 2, d))

    def forward(self, x):
        return x + self.net(x)


class MaskedImputerNet(nn.Module):
    def __init__(self, n_cat: int, d: int = 192, depth: int = 3, p: float = 0.1):
        super().__init__()
        self.emb = nn.Embedding(n_cat, 8)
        self.inp = nn.Linear(24 * 4 + N_CTX + 8, d)
        self.blocks = nn.Sequential(*[Block(d, p) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 24), nn.Softplus())

    def forward(self, x, cat):
        return self.out(self.blocks(self.inp(torch.cat([x, self.emb(cat)], 1))))


class MLPImputer:
    def __init__(
        self, epochs: int = 8, days_per_epoch: int = 400_000, batch: int = 2048, lr: float = 2e-3, seed: int = 0
    ):
        self.epochs, self.days_per_epoch, self.batch, self.lr, self.seed = epochs, days_per_epoch, batch, lr, seed
        self.net: MaskedImputerNet | None = None
        self.history: list[float] = []

    def fit(self, panel: Panel, prof: Profiles, fit_days: int, pool: np.ndarray, verbose: bool = True):
        torch.manual_seed(self.seed)
        torch.set_num_threads(max(torch.get_num_threads(), 1))
        n_cat = int(panel.ids["first_category_id"].max()) + 1
        self.net = MaskedImputerNet(n_cat)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        steps = self.epochs * (self.days_per_epoch // self.batch + 1)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        for ep in range(self.epochs):
            b, y_true = sample_masked_days(panel, fit_days, self.days_per_epoch, self.seed + 100 + ep, pool)
            x, cat, prior = _inputs(panel, prof, b)
            target = torch.from_numpy(y_true / prior[:, None])
            m = torch.from_numpy(b.mask.astype(np.float32))
            w = torch.from_numpy(prior)
            perm = torch.randperm(len(x))
            self.net.train()
            tot = 0.0
            for i in range(0, len(x), self.batch):
                idx = perm[i : i + self.batch]
                pred = self.net(x[idx], cat[idx])
                # volume-weighted squared error on hidden hours only (in original units / prior)
                err = ((pred - target[idx]) ** 2 * m[idx]).sum(1) * w[idx]
                loss = err.sum() / (m[idx].sum(1) * w[idx]).sum().clamp_min(1.0)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += loss.item() * len(idx)
            self.history.append(tot / len(x))
            if verbose:
                print(f"    mlp imputer epoch {ep + 1}/{self.epochs} loss {self.history[-1]:.4f}", flush=True)
        return self

    @torch.no_grad()
    def recover(self, panel: Panel, prof: Profiles, b: DayBatch, chunk: int = 200_000) -> np.ndarray:
        self.net.eval()
        out = np.empty_like(b.y_obs, dtype=np.float32)
        for i in range(0, len(b.rows), chunk):
            sl = slice(i, i + chunk)
            sub = DayBatch(b.y_obs[sl], b.mask[sl], b.rows[sl], b.days[sl])
            x, cat, prior = _inputs(panel, prof, sub)
            pred = self.net(x, cat).numpy() * prior[:, None]
            out[sl] = np.where(sub.mask == 1, np.maximum(sub.y_obs, pred), sub.y_obs)
        return out
