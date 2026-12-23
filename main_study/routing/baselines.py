"""Reference policies. Each returns (q_hat, c_hat) for every query, fitted on `tr` only."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge


def zero_router(quality, cost, tr):
    """Best fixed model per lambda from training means: at a given lambda this is the vertex of the
    cost-quality hull (RouterBench's Zero router) that maximises utility."""
    n = len(quality)
    return np.tile(quality[tr].mean(0), (n, 1)), np.tile(cost[tr].mean(0), (n, 1))


def group_lookup(quality, cost, tr, groups, prior: float = 20.0):
    """Training mean per group, shrunk to the global mean with `prior` pseudo-counts."""
    gq, gc = quality[tr].mean(0), cost[tr].mean(0)
    q, c = zero_router(quality, cost, tr)
    for g in np.unique(groups):
        rows, fit = groups == g, tr[groups[tr] == g]
        w = len(fit) / (len(fit) + prior)
        if len(fit):
            q[rows] = w * quality[fit].mean(0) + (1 - w) * gq
            c[rows] = w * cost[fit].mean(0) + (1 - w) * gc
    return q, c


def length_bins(log_chars, tr, bins: int = 10):
    edges = np.quantile(log_chars[tr], np.linspace(0, 1, bins + 1)[1:-1])
    return np.digitize(log_chars, edges)


def clusters(emb, tr, k: int, seed: int = 0):
    return KMeans(k, n_init=3, random_state=seed).fit(emb[tr]).predict(emb)


def knn(emb, quality, tr, k: int, batch: int = 2048):
    """Cosine kNN mean of training outcomes; a training query never votes for itself."""
    T, Q = emb[tr], quality[tr]
    pos = np.full(len(emb), -1); pos[tr] = np.arange(len(tr))
    out = np.empty((len(emb), quality.shape[1]))
    for i in range(0, len(emb), batch):
        s = emb[i:i + batch] @ T.T
        own = pos[i:i + batch]; r = np.flatnonzero(own >= 0)
        s[r, own[r]] = -np.inf
        nb = np.argpartition(-s, k, 1)[:, :k]
        out[i:i + batch] = Q[nb].mean(1)
    return out


def predict_cost(x, cost, tr, alpha: float = 100.0, in_tokens=None, out_tokens=None, prices=None):
    """Expected cost of each model before calling it.

    With token counts, only the output length is unknown: predict log(1 + output tokens) by ridge
    and price it; the input length is known in advance. Otherwise predict log cost directly.
    A per-model factor then matches the mean prediction to the mean actual value on training rows (marginal
    mean calibration). It is not Duan's smearing estimator and does not guarantee conditional unbiasedness.
    """
    target = np.log1p(out_tokens) if out_tokens is not None else np.log(cost)
    pred = Ridge(alpha=alpha).fit(x[tr], target[tr]).predict(x)
    lo, hi = target[tr].min(0), target[tr].max(0)
    pred = np.exp(np.clip(pred, lo, hi))
    actual = np.exp(target)
    pred *= actual[tr].mean(0) / pred[tr].mean(0)
    if out_tokens is None:
        return pred
    return (in_tokens * prices[:, 0] + np.maximum(pred - 1, 0) * prices[:, 1]) / 1e3
