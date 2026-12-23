"""Failure analysis of the main MLP (seed 0) at the operating point chosen on validation.

Correct means score >= 0.5. The four outcomes are exclusive and exhaustive:
  all_fail            no candidate is correct
  missed_opportunity  the chosen model is wrong but another candidate is correct
  over_routing        correct, but a correct model at most half as expensive existed
  efficient           correct, and no correct model was that much cheaper
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from routing import analysis as A, baselines as B
from routing.experiment import Context

ORDER = ["efficient", "over_routing", "missed_opportunity", "all_fail"]


def categorise(ok, cost, pick):
    n = np.arange(len(ok)); chosen_ok = ok[n, pick]
    cheapest = np.where(ok, cost, np.inf).min(1)
    return np.where(~ok.any(1), "all_fail", np.where(~chosen_ok, "missed_opportunity",
                    np.where(cheapest <= .5 * cost[n, pick], "over_routing", "efficient")))


for name in sys.argv[1:] or ["sprout", "routerbench"]:
    out = Path("results") / name; best = json.loads((out / "best_configs.json").read_text())
    ctx = Context(name, cost_alpha=best["cost_ridge"]["alpha"]); te = ctx.te; z = np.load(f"cache/preds_{name}.npz")
    policies = {"mlp": (z["mlp_0"].astype(float), z["c_hat"].astype(float)),
                "benchmark_lookup": B.group_lookup(ctx.Q, ctx.C, ctx.tr, ctx.source)}
    rows, ok = [], ctx.Q[te] >= .5
    op = A.operating_points(ctx, *policies["mlp"], ctx.va, te); lam = op["match_lambda"]
    policies["best_single"] = (np.tile(np.eye(len(ctx.d.models))[ctx.d.models.index(op["best_single"])] * 1e9, (len(ctx.Q), 1)), ctx.C * 0)
    for p, (q, c) in policies.items():
        pick = (q[te] - lam * c[te]).argmax(1); cat = categorise(ok, ctx.C[te], pick)
        for fam in ["ALL", *np.unique(ctx.source)]:
            k = np.ones(len(te), bool) if fam == "ALL" else ctx.source[te] == fam
            rows += [dict(policy=p, lam=lam, family=fam, category=o, count=int((cat[k] == o).sum()), denominator=int(k.sum())) for o in ORDER]
        if p == "mlp": pick_m, cat_m = pick, cat
    df = pd.DataFrame(rows); df["share"] = df["count"] / df["denominator"]; df.to_csv(out / "failures.csv", index=False)
    print(name, op); print(df[df.family == "ALL"].pivot(index="policy", columns="category", values="count"))
    # Reliability of the MLP's probabilities, pooled and per family.
    q, y, rel = policies["mlp"][0][te], ctx.Q[te], []
    for fam in ["ALL", *np.unique(ctx.source)]:
        k = np.ones(len(te), bool) if fam == "ALL" else ctx.source[te] == fam
        p, t = q[k].ravel(), y[k].ravel(); o = np.argsort(p)
        rel += [dict(family=fam, bin=i, predicted=p[b].mean(), observed=t[b].mean(), cells=len(b)) for i, b in enumerate(np.array_split(o, 10))]
    pd.DataFrame(rel).to_csv(out / "calibration.csv", index=False)
    # Real cases: among short prompts, those where the wrong choice was made with most confidence, one per family.
    n = np.arange(len(te)); conf = q[n, pick_m]; short = ctx.d.queries["prompt"].iloc[te].str.len().to_numpy() < 450; cases = []
    for c in ("missed_opportunity", "all_fail", "over_routing"):
        i = np.flatnonzero((cat_m == c) & short); i = i[np.argsort(-conf[i])]; seen = set()
        for r in i:
            f = ctx.source[te[r]]
            if f in seen or len(seen) == 3: continue
            seen.add(f); w = ctx.d.queries.iloc[te[r]]
            cases.append(dict(category=c, id=w["id"], family=f, prompt=w["prompt"], reference_answer=str(w["answer"])[:300], chosen=ctx.d.models[pick_m[r]],
                              predicted_success=round(float(conf[r]), 3), chosen_score=float(y[r, pick_m[r]]), chosen_cost=float(ctx.C[te[r], pick_m[r]]),
                              correct_models=[ctx.d.models[m] for m in np.flatnonzero(ok[r])]))
    (out / "failure_cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False))
