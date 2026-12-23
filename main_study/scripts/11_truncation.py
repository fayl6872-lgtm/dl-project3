"""Added after the test results were seen (15:45): is "mostly benchmark recognition" caused by truncation?

MiniLM reads the first 256 tokens, so a question placed after a long context may never be encoded.
Two checks: (a) the main decomposition on untruncated / truncated test prompts separately;
(b) retraining with a second vector for the last 1,000 characters of each truncated prompt.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from routing import analysis as A, features as FT, metrics as M
from routing.encoder import encode, load_encoder
from routing.experiment import Context

torch.set_num_threads(2)
for name in sys.argv[1:] or ["sprout", "routerbench"]:
    out = Path("results") / name; best = json.loads((out / "best_configs.json").read_text())
    ctx = Context(name, cost_alpha=best["cost_ridge"]["alpha"]); te = ctx.te; z = np.load(f"cache/preds_{name}.npz")
    enc, prompts = load_encoder("minilm"), ctx.d.queries["prompt"].tolist()
    n_tok = np.array([len(i) for i in enc.tokenizer([p[:20000] for p in prompts], truncation=False)["input_ids"]]); cut = n_tok > 256
    tp = Path(f"cache/{name}_minilm_tail.npy")
    if not tp.exists():
        T = ctx.E.copy(); r = np.flatnonzero(cut); T[r] = encode(enc, [prompts[i][-1000:] for i in r]); np.save(tp, T)
    x = np.concatenate([ctx.X, FT.build(np.load(tp), None, ctx.tr)], 1); seeds = ctx.cfg["seeds"]
    q_tail = [ctx.neural(best["mlp"], s, x=x)[0] for s in seeds]; q_main = [z[f"mlp_{s}"].astype(float) for s in seeds]; rows, U = [], {}
    for lab, qs in (("main", q_main), ("with_tail_vector", q_tail)):
        for sub, k in (("all", np.ones(len(te), bool)), ("untruncated", ~cut[te]), ("truncated", cut[te])):
            ix = te[k]; uz = ctx.utility(*ctx.zero, ix); d = [A.decompose(ctx, q, ctx.c_hat, ix, n_perm=1) for q in qs]
            f, b = np.mean([a["q_query_c_query"] for a in d], 0), np.mean([a["q_bench_c_bench"] for a in d], 0); c = A.contrast("", f, b); U[lab, sub] = f
            rows.append(dict(features=lab, subset=sub, n=len(ix), gain=M.gain(f, uz), benchmark_part=M.gain(b, uz), query_part=c["diff"], ci_low=c["ci_low"], ci_high=c["ci_high"], benchmark_share=M.gain(b, uz) / M.gain(f, uz)))
    for sub in ("all", "truncated"):
        c = A.contrast("", U["with_tail_vector", sub], U["main", sub]); rows.append(dict(features="tail minus main", subset=sub, n=c["n"], gain=c["diff"], ci_low=c["ci_low"], ci_high=c["ci_high"]))
    pd.DataFrame(rows).to_csv(out / "truncation.csv", index=False)
    print(name, "truncated share by family", {f: round(float(cut[ctx.source == f].mean()), 3) for f in np.unique(ctx.source)}); print(pd.DataFrame(rows).round(4).to_string())
