"""POST HOC: utility lost to the oracle by failure category (seed 0, validation-matched lambda, as in 07_failures.py).

Usage: python posthoc/failure_utility.py AUDIT_DATA_DIR RESULTS_DIR   writes RESULTS_DIR/<dataset>/failure_utility.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

data, results = map(Path, sys.argv[1:3]); names = ["efficient", "over_routing", "missed_opportunity", "all_fail"]
for n in ("sprout", "routerbench"):
    z = np.load(data / f"{n}_test.npz"); Q, C, c, p = (z[k].astype(float) for k in ("quality", "cost", "c_hat", "pred__mlp_0")); i = np.arange(len(Q))
    f = pd.read_csv(results / n / "failures.csv").query("policy == 'mlp' and family == 'ALL'").set_index("category"); lam = f.lam.iloc[0]
    j = (p - lam * c).argmax(1); u = Q - lam * C; loss = u.max(1) - u[i, j]; ok = Q >= .5
    cat = np.select([~ok.any(1), ~ok[i, j], np.where(ok, C, np.inf).min(1) <= .5 * C[i, j]], [3, 2, 1], 0)
    d = pd.DataFrame([dict(category=a, lam=lam, prompts=(cat == k).sum(), prompt_share=(cat == k).mean(), mean_loss=loss[cat == k].mean(), loss_share=loss[cat == k].sum() / loss.sum()) for k, a in enumerate(names)])
    assert (d.set_index("category").prompts == f["count"]).all(); d.to_csv(results / n / "failure_utility.csv", index=False); print(n); print(d.round(4).to_string())
