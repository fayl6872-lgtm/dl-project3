"""Exploratory (motivated by the without-OpenHermes sensitivity result).

A. Which benchmark families supply the MLP's query-level gain?
B. How fine must a grouping be to reproduce the MLP? Prompts are clustered inside each family with
   k-means fitted on training prompts; the MLP's predictions are then averaged inside each group.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from routing import analysis as A, baselines as B, metrics as M
from routing.experiment import Context


def run(name):
    torch.set_num_threads(1)
    out = Path("results") / name; best = json.loads((out / "best_configs.json").read_text())
    ctx = Context(name, cost_alpha=best["cost_ridge"]["alpha"]); te = ctx.te; z = np.load(f"cache/preds_{name}.npz")
    src, seeds = ctx.source[te], ctx.cfg["seeds"]; P_ = [z[f"mlp_{s}"].astype(float) for s in seeds]
    uz = ctx.utility(*ctx.zero, te); full = np.mean([ctx.utility(p, ctx.c_hat, te) for p in P_], 0)
    def coll(groups): return np.mean([ctx.utility(A.group_mean(p, groups, te), A.group_mean(ctx.c_hat, groups, te), te) for p in P_], 0)
    base = coll(ctx.source); rows = []
    for f in np.unique(src):
        k = src == f; c = A.contrast(f, full[k], base[k])
        rows.append(dict(family=f, n=int(k.sum()), weight=k.mean(), benchmark_part=float((base - uz)[k].mean()), query_part=c["diff"],
                         ci_low=c["ci_low"], ci_high=c["ci_high"], contribution=float((full - base)[k].sum() / len(te))))
    pd.DataFrame(rows).to_csv(out / "family_parts.csv", index=False)
    gran = [dict(clusters_per_family=1, groups=len(np.unique(src)), averaged_gain=M.gain(base, uz), lookup_gain=M.gain(ctx.utility(*B.group_lookup(ctx.Q, ctx.C, ctx.tr, ctx.source), te), uz), seed=0)]
    for K in (3, 10, 30, 100):
        for s in range(3):
            g = np.zeros(len(ctx.Q), int)
            for j, f in enumerate(np.unique(ctx.source)):
                r = np.flatnonzero(ctx.source == f); tr = ctx.tr[ctx.source[ctx.tr] == f]; k = min(K, max(1, len(tr) // 20))
                from sklearn.cluster import KMeans
                g[r] = 1000 * j + KMeans(k, n_init=1, random_state=s).fit(ctx.E[tr]).predict(ctx.E[r])
            gran.append(dict(clusters_per_family=K, groups=len(np.unique(g[te])), averaged_gain=M.gain(coll(g), uz), lookup_gain=M.gain(ctx.utility(*B.group_lookup(ctx.Q, ctx.C, ctx.tr, g), te), uz), seed=s))
    pd.DataFrame(gran).assign(full_gain=M.gain(full, uz)).to_csv(out / "granularity.csv", index=False)
    return f"{name}\n{pd.DataFrame(rows).round(4).to_string()}\n{pd.DataFrame(gran).groupby('clusters_per_family').mean().round(4)}\nfull {M.gain(full, uz):.4f}"


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex: print("\n".join(ex.map(run, sys.argv[1:] or ["sprout", "routerbench"])))
