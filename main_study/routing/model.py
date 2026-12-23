"""Neural router and its training objectives.

BCE        prediction-focused: soft-label binary cross-entropy per (query, model).
DECISION   BCE + alpha * soft expected regret. For lambda drawn log-uniformly from the
           evaluation range, the soft policy pi = softmax((p - lambda * c_hat) / tau) pays the
           realised utility it would lose to the best model for that query.
CENTRED    BCE + gamma * squared error between query-centred predictions and labels.
Difficulty shared by all models cancels in both added terms, so their gradient goes only
to *differences* between models, which is all that routing can use. CENTRED keeps a dense
target for every model; the regret term
acts on every model to which the softened policy gives weight, most strongly near the preferred one.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .policy import query_utility, sweep


@dataclass
class RouterConfig:
    hidden: int = 256          # 0 gives multi-output logistic regression
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-3
    alpha: float = 0.0         # weight of the regret term; 0 is plain BCE
    gamma: float = 0.0         # weight of the centred-difference term
    bce_weight: float = 1.0
    tau: float = 0.1
    batch_size: int = 512
    max_epochs: int = 40
    patience: int = 6
    seed: int = 0


class NeuralRouter(nn.Module):
    """Predict one success logit per candidate model from query features."""

    def __init__(self, in_dim: int, n_models: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Linear(in_dim, n_models) if hidden == 0 else nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_models))

    def forward(self, x):
        return self.net(x)

    def head(self) -> nn.Linear:
        return self.net if isinstance(self.net, nn.Linear) else self.net[-1]


def soft_regret(logits, c_hat, quality, cost, lam, tau):
    """Mean utility lost by the softmax policy relative to the per-query best model."""
    lam = lam[:, None]
    pi = torch.softmax((torch.sigmoid(logits) - lam * c_hat) / tau, 1)
    u = quality - lam * cost
    return (u.max(1).values - (pi * u).sum(1)).mean()


def centred_error(logits, quality):
    p = torch.sigmoid(logits)
    return ((p - p.mean(1, keepdim=True)) - (quality - quality.mean(1, keepdim=True))).square().mean()


def train_router(x, quality, cost, c_hat, tr, va, lams, cfg: RouterConfig):
    """Fit on `tr`; keep the epoch with the best validation utility on `va`.

    Every objective uses the same stopping rule. The regret loss draws its lambdas from the generator
    that also shuffles batches, so from the second epoch its batch order differs from BCE's at the same seed. Returns (predicted probabilities for every row of x, model, history).
    """
    torch.manual_seed(cfg.seed)
    rng = torch.Generator().manual_seed(cfg.seed)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32)
    X, Q, C, CH = T(x), T(quality), T(cost), T(c_hat)
    tr_t = torch.as_tensor(tr)
    net = NeuralRouter(x.shape[1], quality.shape[1], cfg.hidden, cfg.dropout)
    with torch.no_grad():  # start at each model's training mean
        m = Q[tr_t].mean(0).clamp(.01, .99)
        net.head().bias.copy_(torch.log(m / (1 - m)))
        net.head().weight.mul_(.1)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    lo, hi = np.log(lams[0]), np.log(lams[-1])
    best, best_state, bad, hist = -np.inf, None, 0, []
    for epoch in range(cfg.max_epochs):
        net.train()
        perm, tot = tr_t[torch.randperm(len(tr_t), generator=rng)], 0.
        for b in perm.split(cfg.batch_size):
            z = net(X[b])
            loss = cfg.bce_weight * F.binary_cross_entropy_with_logits(z, Q[b])
            if cfg.alpha:
                lam = torch.exp(lo + (hi - lo) * torch.rand(len(b), generator=rng))
                loss = loss + cfg.alpha * soft_regret(z, CH[b], Q[b], C[b], lam, cfg.tau)
            if cfg.gamma:
                loss = loss + cfg.gamma * centred_error(z, Q[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            zv = net(X[va])
            vb = F.binary_cross_entropy_with_logits(zv, Q[va]).item()
        vu = query_utility(sweep(torch.sigmoid(zv).numpy(), c_hat[va], quality[va], cost[va], lams), lams).mean()
        hist.append(dict(epoch=epoch, train_loss=tot / len(tr), val_bce=vb, val_utility=float(vu)))
        if vu > best + 1e-6:
            best, best_state, bad = vu, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    net.load_state_dict(best_state)
    with torch.no_grad():
        p = torch.sigmoid(net(X)).numpy().astype(np.float64)
    info = dict(config=asdict(cfg), best_val_utility=float(best), history=hist,
                n_params=sum(t.numel() for t in net.parameters()))
    return p, net, info
