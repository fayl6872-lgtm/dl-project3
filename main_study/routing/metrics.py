"""Metrics: gain over the Zero router, matched-cost quality, discrimination, calibration, bootstrap."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def gain(u: np.ndarray, u_zero: np.ndarray) -> float:
    return float((u - u_zero).mean())


def captured(u, u_zero, u_oracle) -> float:
    """Share of the Zero-to-oracle utility gap that a policy recovers."""
    return float((u - u_zero).mean() / (u_oracle - u_zero).mean())


def bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Percentile interval for the mean of paired per-query differences."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return tuple(np.quantile(means, [.025, .975]).tolist())


def quality_at_cost(costs, quals, budget: float) -> float:
    """Best expected quality at mean cost <= budget, mixing two operating points if useful.

    Works on the upper concave hull of the (mean cost, mean quality) points, which is what a
    router that randomises between two lambdas can attain.
    """
    hull = upper_hull(costs, quals)
    x, y = hull[:, 0], hull[:, 1]
    return float("nan") if budget < x[0] else float(np.interp(budget, x, y))


def upper_hull(costs, quals) -> np.ndarray:
    pts = sorted(set(zip(map(float, costs), map(float, quals))))
    hull: list[tuple[float, float]] = []
    for p in pts:
        while len(hull) >= 2 and _cross(hull[-2], hull[-1], p) >= 0:
            hull.pop()
        hull.append(p)
    # Keep only the non-decreasing part.
    out = [hull[0]]
    for p in hull[1:]:
        if p[1] > out[-1][1]:
            out.append(p)
    return np.array(out)


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    pos = y.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(s)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pooled_and_within_auroc(quality, q_hat, source) -> dict:
    """Mean over models of AUROC, pooled over all queries and averaged within source."""
    y = quality >= .5
    pooled = np.nanmean([auroc(y[:, m], q_hat[:, m]) for m in range(y.shape[1])])
    names, n = np.unique(source, return_counts=True)
    per = {s: float(np.nanmean([auroc(y[source == s, m], q_hat[source == s, m]) for m in range(y.shape[1])]))
           for s in names}
    return dict(pooled=float(pooled), within=float(np.average([per[s] for s in names], weights=n)), per_source=per)


def pair_auroc(quality, q_hat) -> float:
    """Pairwise ordering accuracy over model pairs, ties counted half (not an AUROC; the name is kept for old CSVs).

    Can predictions order *models* on the queries where they differ? 0.5 = chance.

    This is the routing-relevant counterpart of AUROC: common difficulty cancels.
    """
    M, num, den = quality.shape[1], 0., 0.
    for a in range(M):
        for b in range(a):
            d = quality[:, a] - quality[:, b]
            k = d != 0
            s = np.sign(q_hat[k, a] - q_hat[k, b]) * np.sign(d[k])
            num += (s > 0).sum() + .5 * (s == 0).sum(); den += k.sum()
    return float(num / den)


def ece(quality, q_hat, bins: int = 15) -> float:
    """Expected calibration error over all (query, model) cells, equal-mass bins."""
    p, y = q_hat.ravel(), quality.ravel()
    order = np.argsort(p)
    return float(sum(abs(p[b].mean() - y[b].mean()) * len(b) for b in np.array_split(order, bins)) / len(p))
