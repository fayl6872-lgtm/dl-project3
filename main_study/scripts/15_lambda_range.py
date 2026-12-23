"""Exploratory: does the benchmark share depend on the lambda range that defines the primary metric?"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from routing import analysis as A
from routing.experiment import Context

for name in ("sprout", "routerbench"):
    out = Path("results") / name; best = json.loads((out / "best_configs.json").read_text())
    ctx = Context(name, cost_alpha=best["cost_ridge"]["alpha"]); te, L = ctx.te, ctx.lams[:, None]; z = np.load(f"cache/preds_{name}.npz")
    def U(q, c): s = ctx.sweep(q, c, te); return (s["quality"] - L * s["cost"]).mean(1)
    c, zero = ctx.c_hat, U(*ctx.zero); qs = [z[f"mlp_{s}"].astype(float) for s in ctx.cfg["seeds"]]; cb = A.group_mean(c, ctx.source, te)
    full = np.mean([U(q, c) for q in qs], 0) - zero; bench = np.mean([U(A.group_mean(q, ctx.source, te), cb) for q in qs], 0) - zero
    pd.DataFrame(dict(lam=ctx.lams, mlp_gain=full, benchmark_part=bench)).to_csv(out / "lambda_profile.csv", index=False)
    rows = [dict(low=lo, high=hi, mlp_gain=full[k].mean(), benchmark_part=bench[k].mean(), benchmark_share=bench[k].mean() / full[k].mean())
            for lo, hi in ((.001, 1), (.001, .01), (.01, .1), (.1, 1)) for k in [(ctx.lams >= lo * .999) & (ctx.lams <= hi * 1.001)]]
    df = pd.DataFrame(rows); df.to_csv(out / "lambda_range.csv", index=False); print(name); print(df.round(4).to_string())
