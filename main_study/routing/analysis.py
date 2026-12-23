"""Decomposition of a router's gain, contrasts and summaries shared by all scripts."""
from __future__ import annotations

import numpy as np

from . import metrics as M


def group_mean(a: np.ndarray, groups: np.ndarray, ix: np.ndarray) -> np.ndarray:
    """Replace each evaluated row by the mean *prediction* of its group: keeps only group-level signal."""
    out = a.copy()
    for g in np.unique(groups[ix]):
        i = ix[groups[ix] == g]
        out[i] = a[i].mean(0)
    return out


def permute_within(q, c, groups, ix, rng):
    """Give each query the prediction of a random query from the same group."""
    qq, cc = q.copy(), c.copy()
    for g in np.unique(groups[ix]):
        i = ix[groups[ix] == g]; j = rng.permutation(i)
        qq[i], cc[i] = q[j], c[j]
    return qq, cc


def decompose(ctx, q, c, ix, groups=None, n_perm: int = 5) -> dict[str, np.ndarray]:
    """Per-query utilities when quality and cost predictions keep global / benchmark / query detail."""
    g = ctx.source if groups is None else groups
    zq, zc = ctx.zero
    qs, cs = group_mean(q, g, ix), group_mean(c, g, ix)
    U = lambda a, b: ctx.utility(a, b, ix)
    rng = np.random.default_rng(0)
    perm = np.mean([U(*permute_within(q, c, g, ix, rng)) for _ in range(n_perm)], 0)
    return dict(q_global_c_global=U(zq, zc), q_bench_c_bench=U(qs, cs), q_query_c_bench=U(q, cs),
                q_bench_c_query=U(qs, c), q_query_c_query=U(q, c), permuted_within=perm)


def difficulty_split(quality, q_hat, groups) -> dict:
    """Split within-benchmark outcome variance into difficulty shared by all models and the
    model-specific remainder, and measure how well predictions explain each (R^2)."""
    y, p = quality.copy(), q_hat.copy()
    total = ((y - y.mean(0)) ** 2).mean()
    for g in np.unique(groups):
        i = groups == g
        y[i] -= y[i].mean(0); p[i] -= p[i].mean(0)
    yd, pd_ = y.mean(1, keepdims=True), p.mean(1, keepdims=True)
    yr, pr = y - yd, p - pd_
    r2 = lambda t, h: float(1 - ((t - h) ** 2).mean() / (t ** 2).mean())
    return dict(total_var=float(total), share_between_benchmarks=float(1 - (y ** 2).mean() / total),
                share_common_difficulty=float((yd ** 2).mean() / total),
                share_model_specific=float((yr ** 2).mean() / total),
                r2_common_difficulty=r2(yd, pd_), r2_model_specific=r2(yr, pr))


def contrast(name, a, b, n_boot=2000) -> dict:
    d = a - b
    lo, hi = M.bootstrap_ci(d, n_boot)
    return dict(contrast=name, diff=float(d.mean()), ci_low=lo, ci_high=hi, n=len(d))


def operating_points(ctx, q, c, ix_val, ix_eval) -> dict:
    """Pick lambda on validation, then report quality and cost on the evaluation rows.

    match:  cheapest lambda whose validation quality is at least that of the best single model.
    b10/b25/b50: best validation quality with mean cost within 10/25/50 % of that model's cost.
    """
    best = int(ctx.Q[ix_val].mean(0).argmax())
    q0, c0 = ctx.Q[ix_val, best].mean(), ctx.C[ix_val, best].mean()
    sv, st = ctx.sweep(q, c, ix_val), ctx.sweep(q, c, ix_eval)
    vq, vc = sv["quality"].mean(1), sv["cost"].mean(1)
    out = dict(best_single=ctx.d.models[best], single_quality=float(ctx.Q[ix_eval, best].mean()),
               single_cost=float(ctx.C[ix_eval, best].mean()))
    ok = np.flatnonzero(vq >= q0)
    rules = {"match": ok[np.argmin(vc[ok])] if len(ok) else None}
    for b in (10, 25, 50):
        ok = np.flatnonzero(vc <= c0 * b / 100)
        rules[f"b{b}"] = ok[np.argmax(vq[ok])] if len(ok) else None
    for k, l in rules.items():
        out |= {f"{k}_lambda": np.nan, f"{k}_quality": np.nan, f"{k}_cost": np.nan} if l is None else {
            f"{k}_lambda": float(ctx.lams[l]), f"{k}_quality": float(st["quality"][l].mean()),
            f"{k}_cost": float(st["cost"][l].mean())}
    return out
