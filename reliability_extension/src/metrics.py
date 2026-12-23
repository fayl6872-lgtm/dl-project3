"""Routing decisions and quality-cost evaluation.

A router outputs predicted quality P[n, m]. For a cost penalty lam it picks
    a(n) = argmax_m  P[n, m] - lam * C_hat[n, m]
and is evaluated with the TRUE quality Y and TRUE cost C of the chosen models.
Sweeping lam traces a quality-cost curve. Randomly mixing two routing policies achieves any
point on the segment between them, so we summarise a curve by its upper convex hull and the
area under it (AIQ, as in RouterBench), normalised by the cost range.
"""
import numpy as np

LAMBDAS = np.concatenate([[0.0], np.logspace(-3, 2, 61)])


def decide(P, C_hat, lam):
    return np.argmax(P - lam * C_hat, axis=1)


def evaluate_choice(a, Y, C):
    r = np.arange(len(a))
    return float(Y[r, a].mean()), float(C[r, a].mean())


def curve(P, Y, C, C_hat, lambdas=LAMBDAS):
    pts = [evaluate_choice(decide(P, C_hat, l), Y, C) for l in lambdas]
    return np.array([(c, q) for q, c in pts])            # columns: cost, quality


def single_model_points(Y, C):
    return np.stack([C.mean(0), Y.mean(0)], 1)


def oracle_curve(Y, C, lambdas=LAMBDAS):
    return np.array([(c, q) for q, c in (evaluate_choice(np.argmax(Y - l * C, 1), Y, C) for l in lambdas)])


def upper_hull(points):
    """Non-decreasing upper convex hull of (cost, quality) points, sorted by cost."""
    pts = np.unique(np.round(points, 12), axis=0)
    pts = pts[np.argsort(pts[:, 0])]
    hull = []
    for p in pts:
        if hull and p[1] <= hull[-1][1]:
            continue                                     # dominated: costs more, no better
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:
                hull.pop()                                # hull[-1] lies under the chord
            else:
                break
        hull.append(tuple(p))
    return np.array(hull)


def hull_quality_at(hull, c):
    """Best quality reachable at average cost <= c by mixing hull policies."""
    xs, ys = hull[:, 0], hull[:, 1]
    if c < xs[0] - 1e-9:
        return np.nan
    return float(np.interp(c, xs, ys))                    # flat beyond the last point


def aiq(points, c_lo, c_hi, anchor=None, n=400):
    """Normalised area under the upper hull on [c_lo, c_hi]; anchor = cheapest single model point."""
    pts = points if anchor is None else np.vstack([points, anchor])
    h = upper_hull(pts)
    grid = np.linspace(c_lo, c_hi, n)
    vals = np.array([hull_quality_at(h, g) for g in grid])
    return float(np.trapezoid(vals, grid) / (c_hi - c_lo))


def cost_to_reach(points, target, anchor=None):
    """Smallest average cost at which the hull reaches quality >= target (nan if never)."""
    pts = points if anchor is None else np.vstack([points, anchor])
    h = upper_hull(pts)
    if h[-1, 1] < target:
        return np.nan
    return float(np.interp(target, h[:, 1], h[:, 0]))


def ece(P, Y, bins=10):
    """Expected calibration error of predicted vs. true score, pooled over models."""
    p, y = P.ravel(), Y.ravel()
    edges = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[k == b].mean() - y[k == b].mean()) * (k == b).mean() for b in range(bins) if (k == b).any()))
