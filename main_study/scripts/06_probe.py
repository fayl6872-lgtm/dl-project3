"""Study 2: probe-then-route. One cheap model answers first; its answer informs the routing decision.

direct        the main MLP on prompt features
probe_blind   pays for the probe but ignores its answer (cost of the detour)
probe_surface adds surface statistics of the answer and its token count
probe_full    adds the embedding of the answer's tail as well
switch        per lambda, whichever of direct / probe_full has the higher validation utility
Every variant uses the MLP's frozen hyperparameters. The probe's realised cost is always charged.
Usage: python scripts/06_probe.py sprout
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from routing import analysis as A, baselines as B, features as FT, metrics as M, policy as P
from routing.experiment import Context
from routing.model import RouterConfig, train_router
from routing.probe import PROBES


def work(job):
    torch.set_num_threads(1)
    name, key, variant, seed, best = job
    ctx = Context(name, cost_alpha=best["cost_ridge"]["alpha"]); lams = ctx.lams
    j = ctx.d.models.index(PROBES[name][key][1]) if key else None
    if variant == "direct": x, C, paid = ctx.X, ctx.C, np.zeros(len(ctx.C))
    else:
        R = np.load(f"cache/{name}_probe_{key}.npy"); extra = R[:, 384:]
        if ctx.d.out_tokens is not None: extra = np.column_stack([extra, np.log1p(ctx.d.out_tokens[:, j])])
        else: extra = np.column_stack([extra, np.log(ctx.C[:, j])])  # its cost is known once it has answered
        blocks = {"probe_blind": [], "probe_surface": [extra], "probe_full": [R[:, :384], extra]}[variant]
        x = np.concatenate([ctx.X] + [FT.build(b.astype(np.float32), None, ctx.tr) for b in blocks], 1)
        C, paid = ctx.C.copy(), ctx.C[:, j].copy(); C[:, j] = 0.  # keeping the probe's answer costs nothing more
    c_hat = B.predict_cost(x, ctx.C, ctx.tr, ctx.cost_alpha, ctx.d.in_tokens, ctx.d.out_tokens, ctx.prices)
    if j is not None: c_hat[:, j] = 0.
    t = ctx.cfg["train"]
    q, _, info = train_router(x, ctx.Q, C, c_hat, ctx.tr, ctx.va, lams, RouterConfig(
        seed=seed, max_epochs=t["max_epochs"], patience=t["patience"], batch_size=t["batch_size"], **best["mlp"]))
    res = {}
    for split, ix in (("va", ctx.va), ("te", ctx.te)):
        sw = P.sweep(q[ix], c_hat[ix], ctx.Q[ix], C[ix], lams); cost = sw["cost"] + paid[ix]
        res[split] = dict(quality=sw["quality"], cost=cost, u=sw["quality"] - lams[:, None] * cost,
                          kept=(sw["choice"] == j).mean(1) if j is not None else np.zeros(len(lams)))
    te = ctx.te
    diag = dict(within=M.pooled_and_within_auroc(ctx.Q[te], q[te], ctx.source[te])["within"], pair_auroc=M.pair_auroc(ctx.Q[te], q[te]),
                **{k: v for k, v in A.difficulty_split(ctx.Q[te], q[te], ctx.source[te]).items() if k.startswith("r2")})
    return key, variant, seed, res, diag


if __name__ == "__main__":
    for name in sys.argv[1:] or ["sprout"]:
        out = Path("results") / name; best = json.loads((out / "best_configs.json").read_text())
        ctx = Context(name); te, va, lams = ctx.te, ctx.va, ctx.lams
        uz, uo = ctx.utility(*ctx.zero, te), ctx.utility(ctx.Q, ctx.C, te); uzv = ctx.utility(*ctx.zero, va)
        keys = [k for k in PROBES[name] if Path(f"cache/{name}_probe_{k}.npy").exists()]; seeds = ctx.cfg["seeds"]
        jobs = [(name, None, "direct", s, best) for s in seeds] + [(name, k, v, s, best) for k in keys
                for v in ("probe_blind", "probe_surface", "probe_full") for s in seeds]
        with ProcessPoolExecutor(3) as ex: R = {(k, v, s): (r, d) for k, v, s, r, d in ex.map(work, jobs)}
        rows, curves, U = [], [], {}
        def add(k, v, s, r, diag):
            u = r["te"]["u"].mean(0); U.setdefault((k, v), []).append(u)
            rows.append(dict(probe=k or "", variant=v, seed=s, gain=M.gain(u, uz), captured=M.captured(u, uz, uo),
                             val_gain=M.gain(r["va"]["u"].mean(0), uzv), **diag))
            for i, l in enumerate(lams):
                curves.append(dict(probe=k or "", variant=v, seed=s, lam=l, quality=r["te"]["quality"][i].mean(), cost=r["te"]["cost"][i].mean(),
                                   kept_probe=r["te"]["kept"][i], val_quality=r["va"]["quality"][i].mean(), val_cost=r["va"]["cost"][i].mean()))
        for (k, v, s), (r, d) in R.items(): add(k, v, s, r, d)
        for k in keys:
            for s in seeds:
                a, b = R[(None, "direct", s)][0], R[(k, "probe_full", s)][0]
                use = (b["va"]["u"].mean(1) > a["va"]["u"].mean(1))[:, None]
                add(k, "switch", s, {sp: {**{f: np.where(use, b[sp][f], a[sp][f]) for f in ("quality", "cost", "u")},
                                          "kept": np.where(use[:, 0], b[sp]["kept"], 0)} for sp in ("va", "te")}, dict(probe_lambda_share=float(use.mean())))
        cons = [A.contrast(f"{v}[{k}] - direct", np.mean(U[(k, v)], 0), np.mean(U[(None, "direct")], 0)) for k in keys
                for v in ("probe_blind", "probe_surface", "probe_full", "switch")]
        df = pd.DataFrame(rows); df.to_csv(out / "probe.csv", index=False); pd.DataFrame(curves).to_csv(out / "probe_curves.csv", index=False)
        pd.DataFrame(cons).to_csv(out / "probe_contrasts.csv", index=False)
        print(name); print(df.groupby(["probe", "variant"]).mean(numeric_only=True).drop(columns="seed").round(4).to_string()); print(pd.DataFrame(cons).round(4).to_string())
