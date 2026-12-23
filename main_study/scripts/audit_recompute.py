"""Independent recomputation of the headline numbers. Needs only numpy and audit_data/; imports nothing from routing/.

Usage: python scripts/audit_recompute.py path/to/audit_data
The length and cluster lookups use their own cost estimates, read from results/. Fine-tuned predictions are optional: a CPU-only
run does not produce them, and the comparison is then skipped with a message.
"""
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1] if len(sys.argv) > 1 else "audit_data"); LAM = np.geomspace(1e-3, 1, 31)


def utility(q, c, Q, C):
    r, u = np.arange(len(Q)), np.zeros(len(Q))
    for l in LAM:
        m = (q - l * c).argmax(1); u += Q[r, m] - l * C[r, m]
    return u / len(LAM)


def by_source(a, g): m = {s: a[g == s].mean(0) for s in np.unique(g)}; return np.stack([m[s] for s in g])
def ci(d): rng = np.random.default_rng(0); b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]; return f"{d.mean():+.4f} [{np.quantile(b, .025):.4f}, {np.quantile(b, .975):.4f}]"


for n in ("sprout", "routerbench"):
    z = np.load(root / f"{n}_test.npz"); Q, C, c, g = z["quality"].astype(float), z["cost"].astype(float), z["c_hat"].astype(float), z["source"]; N = len(Q)
    zero = utility(np.tile(z["train_mean_quality"], (N, 1)), np.tile(z["train_mean_cost"], (N, 1)), Q, C); oracle = utility(Q, C, Q, C)
    fam = lambda k, seeds: [z[f"pred__{k}_{s}"].astype(float) for s in seeds]; U = lambda ps: np.mean([utility(p, c, Q, C) for p in ps], 0)
    mlp = fam("mlp", range(5)); u = U(mlp); b = np.mean([utility(by_source(p, g), by_source(c, g), Q, C) for p in mlp], 0)
    print(f"== {n}: {N} test queries\nMLP - Zero          {ci(u - zero)}   captured {100 * (u - zero).mean() / (oracle - zero).mean():.1f}%")
    print(f"lookup - Zero       {ci(utility(z['lookup_quality'], z['lookup_cost'], Q, C) - zero)}\nbenchmark part      {(b - zero).mean():.4f} = {100 * (b - zero).mean() / (u - zero).mean():.0f}% of the gain\nquery-level part    {ci(u - b)}")
    print(f"kNN - Zero          {ci(U(fam('knn', [0])) - zero)}\nregret - MLP        {ci(U(fam('mlp_regret', range(5))) - u)}")
    for k, seeds in (("length", [0]), ("cluster", range(5))):
        f = Path(__file__).resolve().parents[1] / "results" / n / f"{k}_costs_test.npz"
        if not f.exists(): print(f"{k:8s} - Zero     SKIPPED: {f.name} not found (written by scripts/18_cost_exports.py)"); continue
        k_c = np.load(f); print(f"{k:8s} - Zero     {ci(np.mean([utility(z[f'pred__{k}_{s}'].astype(float), k_c[f'seed_{s}'].astype(float), Q, C) for s in seeds], 0) - zero)}")
    if n == "sprout" and not all(f"pred__finetuned_{s}" in z.files for s in range(3)): print("fine-tuned - frozen SKIPPED: this export has no fine-tuned predictions (they need scripts/finetune_encoder.py)")
    elif n == "sprout": print(f"fine-tuned - frozen {ci(U(fam('finetuned', range(3))) - U(mlp[:3]))}   (seeds 0 to 2 of each)")
