"""Controlled experiments. Each changes one factor and keeps the frozen configuration for the rest.

  features  surface / embedding / both, by encoder, for logistic regression and MLP
  size      number of training queries, for MLP, logistic, kNN and benchmark lookup
  width     hidden units (0 = logistic regression)
  loss      weight of the regret and centred terms, all else equal to the MLP's configuration
Usage: python scripts/03_controls.py sprout [features size width loss]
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

JOBS = 3


def score(ctx, q, c, **tags):
    te = ctx.te; uz, uo = ctx.utility(*ctx.zero, te), ctx.utility(ctx.Q, ctx.C, te)
    d = A.decompose(ctx, q, c, te, n_perm=1)
    return dict(**tags, gain=M.gain(d["q_query_c_query"], uz), captured=M.captured(d["q_query_c_query"], uz, uo),
                bench_gain=M.gain(d["q_bench_c_bench"], uz), val_gain=M.gain(ctx.utility(q, c, ctx.va), ctx.utility(*ctx.zero, ctx.va)),
                within=M.pooled_and_within_auroc(ctx.Q[te], q[te], ctx.source[te])["within"], pair_auroc=M.pair_auroc(ctx.Q[te], q[te]))


def work(job):
    torch.set_num_threads(1)
    kind, name, kw, best = job
    alpha = best["cost_ridge"]["alpha"]; full = Context(name, cost_alpha=alpha); rows = []
    seeds = full.cfg["seeds"][:3]
    if kind == "features":
        # The cost predictor is held at the main experiment's so only the quality model's input changes.
        ctx = Context(name, encoder=kw["encoder"], use_embedding=kw["emb"], use_surface=kw["surf"], cost_alpha=alpha)
        ctx.__dict__["c_hat"] = full.c_hat
        for m in ("logistic", "mlp"):
            rows += [score(ctx, ctx.neural(best[m], s)[0], full.c_hat, model=m, seed=s, **kw) for s in seeds]
        if kw["emb"] and not kw["surf"]:
            rows.append(score(ctx, B.knn(ctx.E, ctx.Q, ctx.tr, best["knn"]["k"]), full.c_hat, model="knn", seed=0, **kw))
    if kind == "size":
        for s in seeds:
            tr = np.random.default_rng(100 + s).permutation(full.tr)[: kw["n"]]
            ctx = Context(name, train_idx=tr, cost_alpha=alpha)
            ctx.__dict__["zero"] = full.zero  # one fixed reference for every size
            for m in ("logistic", "mlp"):
                rows.append(score(ctx, ctx.neural(best[m], s)[0], ctx.c_hat, model=m, seed=s, **kw))
            k = max(5, min(best["knn"]["k"], int(best["knn"]["k"] * (len(tr) / len(full.tr)) ** .5)))
            rows.append(score(ctx, B.knn(ctx.E, ctx.Q, tr, k), ctx.c_hat, model="knn", seed=s, **kw))
            rows.append(score(ctx, *B.group_lookup(ctx.Q, ctx.C, tr, ctx.source), model="benchmark_lookup", seed=s, **kw))
    if kind in ("width", "loss"):
        p = {**best["mlp"], **kw}
        for s in seeds:
            q, _, info = full.neural(p, s)
            rows.append(score(full, q, full.c_hat, seed=s, n_params=info["n_params"], epochs=len(info["history"]), **kw))
    return kind, rows


if __name__ == "__main__":
    name, kinds = sys.argv[1], sys.argv[2:] or ["features", "size", "width", "loss"]
    out = Path("results") / name; best = json.loads((out / "best_configs.json").read_text()); jobs = []
    if "features" in kinds:
        encs = [e for e in ("minilm", "bge", "qwen") if Path(f"cache/{name}_{e}.npy").exists()]
        jobs += [("features", name, dict(encoder="minilm", emb=False, surf=True), best)]
        jobs += [("features", name, dict(encoder=e, emb=True, surf=s), best) for e in encs for s in (False, True)]
    if "size" in kinds: jobs += [("size", name, dict(n=n), best) for n in (300, 1000, 3000, 10000, 100000)]
    if "width" in kinds: jobs += [("width", name, dict(hidden=h), best) for h in (0, 16, 64, 256, 1024)]
    if "loss" in kinds:
        jobs += [("loss", name, dict(alpha=a, gamma=0., tau=.1), best) for a in (0., .3, 1., 3., 10.)]
        jobs += [("loss", name, dict(alpha=0., gamma=g, tau=.1), best) for g in (.3, 1., 3., 10.)]
        jobs += [("loss", name, dict(alpha=1., gamma=0., tau=.1, bce_weight=0.), best)]
    res = {}
    with ProcessPoolExecutor(JOBS) as ex:
        for kind, rows in ex.map(work, jobs): res.setdefault(kind, []).extend(rows)
    for k, rows in res.items():
        df = pd.DataFrame(rows); df.to_csv(out / f"control_{k}.csv", index=False)
        keys = [c for c in df.columns if c in ("model", "encoder", "emb", "surf", "n", "hidden", "alpha", "gamma", "bce_weight")]
        print(k); print(df.groupby(keys, dropna=False)[["gain", "bench_gain", "captured", "val_gain", "within", "pair_auroc"]].mean().round(4))
