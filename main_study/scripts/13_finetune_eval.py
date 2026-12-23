"""Score the encoders fine-tuned end to end (scripts/finetune_encoder.py, run on the Mac) against the frozen-encoder MLP."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from routing import analysis as A, metrics as M
from routing.experiment import Context

name = "sprout"; out = Path("results") / name; best = json.loads((out / "best_configs.json").read_text())
ctx = Context(name, cost_alpha=best["cost_ridge"]["alpha"]); te = ctx.te; z = np.load(f"cache/preds_{name}.npz"); uz = ctx.utility(*ctx.zero, te)
seeds = [s for s in range(5) if Path(f"ft/{name}_minilm_s{s}.npz").exists()]; ft = [np.load(f"ft/{name}_minilm_s{s}.npz")["p"].astype(float) for s in seeds]
frozen = [z[f"mlp_{s}"].astype(float) for s in seeds]; rows, D = [], {}
for lab, qs in (("fine-tuned", ft), ("frozen MLP", frozen), ("average of both", [(a + b) / 2 for a, b in zip(ft, frozen)])):
    d = [A.decompose(ctx, q, ctx.c_hat, te, n_perm=1) for q in qs]; D[lab] = {k: np.mean([x[k] for x in d], 0) for k in d[0]}
    for s, q, x in zip(seeds, qs, d):
        rows.append(dict(model=lab, seed=s, gain=M.gain(x["q_query_c_query"], uz), benchmark_part=M.gain(x["q_bench_c_bench"], uz), val_gain=M.gain(ctx.utility(q, ctx.c_hat, ctx.va), ctx.utility(*ctx.zero, ctx.va)),
                         within=M.pooled_and_within_auroc(ctx.Q[te], q[te], ctx.source[te])["within"], pair_auroc=M.pair_auroc(ctx.Q[te], q[te]), **{k: v for k, v in A.difficulty_split(ctx.Q[te], q[te], ctx.source[te]).items() if k.startswith("r2")}))
f = "q_query_c_query"; cons = [A.contrast("fine-tuned - zero", D["fine-tuned"][f], uz), A.contrast("fine-tuned - frozen MLP", D["fine-tuned"][f], D["frozen MLP"][f]),
        A.contrast("average of both - frozen MLP", D["average of both"][f], D["frozen MLP"][f]), A.contrast("fine-tuned query-level part", D["fine-tuned"][f], D["fine-tuned"]["q_bench_c_bench"])]
pd.DataFrame(rows).to_csv(out / "finetune_by_seed.csv", index=False); pd.DataFrame(cons).to_csv(out / "finetune.csv", index=False)
print(pd.DataFrame(rows).groupby("model").mean().round(4).to_string()); print(pd.DataFrame(cons).round(4).to_string())
