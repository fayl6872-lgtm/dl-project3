"""Main comparison on the test split with frozen configurations (results/<dataset>/best_configs.json)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from routing import analysis as A, metrics as M
from routing.experiment import NEURAL, Context, fit_method

torch.set_num_threads(1)
SEEDED = ["cluster", *NEURAL]


def run(name):
    out = Path("results") / name
    best = json.loads((out / "best_configs.json").read_text())
    ctx = Context(name, cost_alpha=best["cost_ridge"]["alpha"])
    te, src, seeds = ctx.te, ctx.source[ctx.te], ctx.cfg["seeds"]
    uz, uo = ctx.utility(*ctx.zero, te), ctx.utility(ctx.Q, ctx.C, te)
    rows, curves, util, preds, logs = [], [], {}, {}, {}

    def record(method, seed, q, c, info):
        u, sw = ctx.utility(q, c, te), ctx.sweep(q, c, te)
        util.setdefault(method, []).append(u)
        rows.append(dict(method=method, seed=seed, utility=u.mean(), gain=M.gain(u, uz), captured=M.captured(u, uz, uo),
                         macro_gain=float(np.mean([(u - uz)[src == s].mean() for s in np.unique(src)])),
                         pair_auroc=M.pair_auroc(ctx.Q[te], q[te]), ece=M.ece(ctx.Q[te], q[te]),
                         **{k: v for k, v in M.pooled_and_within_auroc(ctx.Q[te], q[te], src).items() if k != "per_source"},
                         n_params=info.get("n_params", 0), **A.operating_points(ctx, q, c, ctx.va, te)))
        for i, l in enumerate(ctx.lams):
            share = np.bincount(sw["choice"][i], minlength=len(ctx.d.models)) / len(te)
            curves.append(dict(method=method, seed=seed, lam=l, quality=sw["quality"][i].mean(), cost=sw["cost"][i].mean(),
                               utility=(sw["quality"][i] - l * sw["cost"][i]).mean(), **dict(zip(ctx.d.models, share))))

    for m in ["zero", "length", "cost_only", "benchmark_lookup", "knn", *SEEDED, "oracle"]:
        for s in (seeds if m in SEEDED else [0]):
            q, c, info = fit_method(ctx, m, best, s)
            record(m, s, q, c, info)
            preds[f"{m}_{s}"] = q.astype(np.float32)
            if "history" in info: logs[f"{m}_{s}"] = info
    record("mlp_ensemble", 0, np.mean([preds[f"mlp_{s}"] for s in seeds], 0).astype(float), ctx.c_hat, {})
    ub = np.stack([ctx.utility(np.tile(ctx.Q[ctx.tr].mean(0), (len(ctx.Q), 1)), ctx.zero[1], te)])  # sanity: equals Zero
    assert np.allclose(ub[0], uz)

    U = {k: np.mean(v, 0) for k, v in util.items()}  # average over seeds, then pair over queries
    pairs = [("mlp", "zero"), ("mlp", "length"), ("mlp", "benchmark_lookup"), ("mlp", "cluster"), ("mlp", "knn"),
             ("mlp", "logistic"), ("mlp_regret", "mlp"), ("mlp_centred", "mlp"), ("mlp_ensemble", "mlp"),
             ("benchmark_lookup", "zero"), ("knn", "benchmark_lookup"), ("cost_only", "zero"), ("oracle", "mlp")]
    cons = [A.contrast(f"{a} - {b}", U[a], U[b]) for a, b in pairs]

    dec, split = [], []
    for m in NEURAL + ["knn"]:
        for s in (seeds if m in SEEDED else [0]):
            q = preds[f"{m}_{s}"].astype(float)
            d = A.decompose(ctx, q, ctx.c_hat, te)
            dec.append(dict(method=m, seed=s, **{k: M.gain(v, uz) for k, v in d.items()}))
            split.append(dict(method=m, seed=s, **A.difficulty_split(ctx.Q[te], q[te], src)))
            if m == "mlp": U.setdefault("_dec", []).append(d)
    mean_d = {k: np.mean([d[k] for d in U["_dec"]], 0) for k in U["_dec"][0]}
    cons += [A.contrast("mlp query-level (full - benchmark-averaged)", mean_d["q_query_c_query"], mean_d["q_bench_c_bench"]),
             A.contrast("mlp query-level quality (cost at benchmark level)", mean_d["q_query_c_bench"], mean_d["q_bench_c_bench"]),
             A.contrast("mlp query-level cost (quality at query level)", mean_d["q_query_c_query"], mean_d["q_query_c_bench"])]
    pd.DataFrame(rows).to_csv(out / "main_by_seed.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "curves.csv", index=False)
    pd.DataFrame(cons).to_csv(out / "contrasts.csv", index=False)
    pd.DataFrame(dec).to_csv(out / "decomposition.csv", index=False)
    pd.DataFrame(split).to_csv(out / "difficulty_split.csv", index=False)
    (out / "training_logs.json").write_text(json.dumps(logs))
    np.savez_compressed(f"cache/preds_{name}.npz", c_hat=ctx.c_hat.astype(np.float32), **preds)
    df = pd.DataFrame(rows)
    g = df.groupby("method", sort=False)
    summ = g[["utility", "gain", "captured", "macro_gain", "pair_auroc", "within", "pooled", "ece", "match_quality",
              "match_cost", "b10_quality", "b25_quality", "b50_quality"]].agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.to_csv(out / "main_summary.csv")
    print(summ[["gain_mean", "gain_std", "captured_mean", "match_quality_mean", "match_cost_mean", "within_mean", "ece_mean"]].round(4))
    print(pd.DataFrame(cons).round(4).to_string()); print(pd.DataFrame(dec).groupby("method").mean().round(4).T)
    print(pd.DataFrame(split).groupby("method").mean().round(3).T)


for n in sys.argv[1:] or ["sprout", "routerbench"]:
    print("=====", n); run(n)
