"""Export what an auditor needs to recompute the main numbers without downloading anything.

audit_data/<dataset>_splits.csv.gz   id, source, sub-source, split, near-duplicate flag for every query (no prompt text)
audit_data/<dataset>_validation.npz  validation-row outcomes, cost predictions and MLP predictions (lambda choice, difficulty slopes)
audit_data/<dataset>_test.npz        test-row outcomes, cost predictions, training means, and every method's test predictions
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from routing import baselines as B
from routing.data import load

out = Path(sys.argv[1] if len(sys.argv) > 1 else "audit_data"); out.mkdir(parents=True, exist_ok=True)
for n in ("sprout", "routerbench"):
    d = load(n); te, tr = d.index("test"), d.index("train"); z = np.load(f"cache/preds_{n}.npz"); q = d.queries[["id", "source", "subsource", "split"]].copy()
    q["near_duplicate_of_train_or_validation"] = np.load(f"cache/{n}_neardup.npy"); q.to_csv(out / f"{n}_splits.csv.gz", index=False)
    look = B.group_lookup(d.quality, d.cost, tr, d.source)
    P = {f"pred__{k}": z[k][te].astype(np.float32) for k in z.files if k not in ("c_hat", "zero_0", "oracle_0", "cost_only_0", "benchmark_lookup_0")}
    if n == "sprout" and Path("ft").is_dir(): P |= {f"pred__finetuned_{s}": np.load(f"ft/sprout_minilm_s{s}.npz")["p"][te].astype(np.float32) for s in range(3)}
    # Per-method cost estimates: lookups use training means of their group; learned models share c_hat.
    np.savez_compressed(out / f"{n}_test.npz", id=q["id"].to_numpy()[te].astype(str), source=d.source[te].astype(str), models=np.array(d.models), quality=d.quality[te].astype(np.float32), cost=d.cost[te].astype(np.float32),
                        c_hat=z["c_hat"][te], train_mean_quality=d.quality[tr].mean(0), train_mean_cost=d.cost[tr].mean(0), lookup_quality=look[0][te], lookup_cost=look[1][te], **P)
    va = d.index("validation")
    np.savez_compressed(out / f"{n}_validation.npz", id=q["id"].to_numpy()[va].astype(str), source=d.source[va].astype(str), quality=d.quality[va].astype(np.float32), cost=d.cost[va].astype(np.float32), c_hat=z["c_hat"][va],
                        **{f"pred__mlp_{s}": z[f"mlp_{s}"][va].astype(np.float32) for s in range(5)})
