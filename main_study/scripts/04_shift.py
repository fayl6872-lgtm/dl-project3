"""Leave one benchmark family out: train without it, test on it.

`in_dist` is the same model trained on all families, scored on the same test rows. The Zero router is
also fitted without the held-out family, so both sides face the shift.
Repair tested: shrink predictions towards global means when a query is far from the training set.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from routing import baselines as B, metrics as M
from routing.experiment import Context


def nearest_similarity(E, tr, rows, k=20):
    out = np.empty(len(rows))
    for i in range(0, len(rows), 2048):
        out[i:i + 2048] = np.sort(np.partition(E[rows[i:i + 2048]] @ E[tr].T, -k, 1)[:, -k:], 1).mean(1)
    return out


def work(job):
    torch.set_num_threads(1)
    name, fam, best = job
    alpha = best["cost_ridge"]["alpha"]; full = Context(name, cost_alpha=alpha)
    tr = full.tr[full.source[full.tr] != fam]; va = full.va[full.source[full.va] != fam]; te = full.te[full.source[full.te] == fam]
    ctx = Context(name, train_idx=tr, cost_alpha=alpha); rows, util = [], {}
    uz, uo = ctx.utility(*ctx.zero, te), ctx.utility(ctx.Q, ctx.C, te)
    best_fixed = max(M.gain(ctx.utility(np.tile(np.eye(len(ctx.d.models))[m], (len(ctx.Q), 1)), ctx.C * 0, te), uz) for m in range(len(ctx.d.models)))
    # Distance gate: full trust above the 50th percentile of validation similarity, none below the 1st.
    lo, hi = np.quantile(nearest_similarity(ctx.E, tr, va), [.01, .5])
    w = np.zeros(len(ctx.Q)); w[te] = np.clip((nearest_similarity(ctx.E, tr, te) - lo) / (hi - lo), 0, 1); w = w[:, None]
    def add(m, s, q, c):
        u = ctx.utility(q, c, te); util.setdefault(m, []).append(u)
        rows.append(dict(family=fam, n=len(te), method=m, seed=s, gain=M.gain(u, uz), captured=M.captured(u, uz, uo), oracle_gain=M.gain(uo, uz)))
    add("zero", 0, *ctx.zero); add("knn", 0, B.knn(ctx.E, ctx.Q, tr, best["knn"]["k"]), ctx.c_hat)
    add("lookup_in_dist", 0, *B.group_lookup(full.Q, full.C, full.tr, full.source))
    for s in ctx.cfg["seeds"][:3]:
        for m in ("logistic", "mlp", "mlp_regret"):
            q = ctx.neural(best[m], s, tr=tr, va=va)[0]; add(m, s, q, ctx.c_hat)
            if m == "mlp": add("mlp_gated", s, ctx.zero[0] + w * (q - ctx.zero[0]), ctx.zero[1] + w * (ctx.c_hat - ctx.zero[1]))
        add("mlp_in_dist", s, full.neural(best["mlp"], s)[0], full.c_hat)
    for m, v in util.items():
        ci = M.bootstrap_ci(np.mean(v, 0) - uz)
        for r in rows:
            if r["method"] == m: r |= dict(ci_low=ci[0], ci_high=ci[1], gate_mean=float(w[te].mean()), best_fixed_gain=best_fixed)
    return rows


if __name__ == "__main__":
    for name in sys.argv[1:] or ["sprout", "routerbench"]:
        out = Path("results") / name; best = json.loads((out / "best_configs.json").read_text())
        src = Context(name).source; fams = [f for f in np.unique(src) if f != "mtbench"]
        with ProcessPoolExecutor(3) as ex: rows = sum(ex.map(work, [(name, f, best) for f in fams]), [])
        df = pd.DataFrame(rows); df.to_csv(out / "shift.csv", index=False)
        t = df.groupby(["family", "method"])["gain"].mean().unstack(); t.loc["macro mean"] = t.mean(); print(name); print(t.round(4))
