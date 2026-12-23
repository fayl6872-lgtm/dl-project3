"""Files that later steps need but `02_main.py` does not write.

cache/<dataset>_chat.npy                    shared cost prediction (read by finetune_encoder.py; formerly written only when tuning)
results/<dataset>/length_costs_test.npz     the length rule's own cost estimate on test rows
results/<dataset>/cluster_costs_test.npz    cluster lookup's own cost estimate per seed on test rows, needed to recompute that
                                            policy: neither lookup uses the shared cost prediction
A re-export, not an experiment: it rebuilds the length bins and refits k-means with the frozen k and seeds, then checks that the saved main results are reproduced.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from routing import metrics as M
from routing.experiment import Context, fit_method

for n in sys.argv[1:] or ["sprout", "routerbench"]:
    best = json.loads(Path(f"results/{n}/best_configs.json").read_text()); ctx = Context(n, cost_alpha=best["cost_ridge"]["alpha"]); te = ctx.te
    chat = Path(f"cache/{n}_chat.npy")
    if not chat.exists(): np.save(chat, ctx.c_hat)
    print(n, "max |saved - refitted cost prediction|", abs(np.load(chat) - ctx.c_hat).max())
    uz = ctx.utility(*ctx.zero, te); main = pd.read_csv(f"results/{n}/main_by_seed.csv"); saved = main[main.method == "cluster"].set_index("seed").gain; costs = {}
    q, c, _ = fit_method(ctx, "length", best); g, s = M.gain(ctx.utility(q, c, te), uz), main[main.method == "length"].gain.iloc[0]
    print(f"  length: gain {g:.6f}, saved {s:.6f}"); assert abs(g - s) < 1e-9
    np.savez_compressed(f"results/{n}/length_costs_test.npz", seed_0=c[te])
    for s in ctx.cfg["seeds"]:
        q, c, _ = fit_method(ctx, "cluster", best, s); g = M.gain(ctx.utility(q, c, te), uz); costs[f"seed_{s}"] = c[te].astype(np.float32)
        print(f"  seed {s}: gain {g:.6f}, saved {saved[s]:.6f}"); assert abs(g - saved[s]) < 1e-9
    np.savez_compressed(f"results/{n}/cluster_costs_test.npz", **costs)
