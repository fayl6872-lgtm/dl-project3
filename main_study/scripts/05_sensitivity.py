"""Do the main conclusions survive known data problems? Each variant retrains with the frozen configuration."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from routing import analysis as A, baselines as B, metrics as M
from routing.data import SPROUT_PRICES
from routing.experiment import Context

PRICE = np.array(list(SPROUT_PRICES.values()))


def drop_rows(d, mask, splits=("train", "validation", "test")):
    m = mask & d.queries["split"].isin(splits).to_numpy()
    d.queries.loc[m, "split"] = "dropped"


def drop_models(d, names):
    k = np.array([i for i, m in enumerate(d.models) if m not in names]); assert len(k) == len(d.models) - len(names)
    d.models, d.quality, d.cost, d.kept_models = [d.models[i] for i in k], d.quality[:, k], d.cost[:, k], k
    if d.in_tokens is not None: d.in_tokens, d.out_tokens = d.in_tokens[:, k], d.out_tokens[:, k]


def cap(d, limit=2048):
    d.out_tokens = np.minimum(d.out_tokens, limit)
    d.cost = (d.in_tokens * PRICE[:, 0] + d.out_tokens * PRICE[:, 1]) / 1e3


def hard(d): d.quality = (d.quality >= .5).astype(float)


VARIANTS = {
    "sprout": {
        "as_released": lambda d: None,
        "output_cost_capped_2048": cap,
        "runaway_prompts_removed": lambda d: drop_rows(d, (d.out_tokens >= 8192).any(1)),
        "near_duplicates_removed_from_test": lambda d: drop_rows(d, np.load("cache/sprout_neardup.npy"), ("test",)),
        "judge_model_removed_from_pool": lambda d: drop_models(d, ["Llama-3.1-70B"]),
        "scores_thresholded_at_0.5": hard,
        "without_openhermes": lambda d: drop_rows(d, d.source == "OpenHermes"),
    },
    "routerbench": {
        "as_released": lambda d: None,
        "without_gsm8k": lambda d: drop_rows(d, d.source == "grade-school-math"),
        "near_duplicates_removed_from_test": lambda d: drop_rows(d, np.load("cache/routerbench_neardup.npy"), ("test",)),
        "broken_mmlu_models_removed": lambda d: drop_models(d, ["llama-2-70b-chat", "code-llama-instruct-34b-chat"]),
        "scores_thresholded_at_0.5": hard,
    }}


def work(job):
    torch.set_num_threads(1)
    name, v, best = job
    ctx = Context(name, outcomes=VARIANTS[name][v], cost_alpha=best["cost_ridge"]["alpha"]); te = ctx.te; rows = []
    uz, uo = ctx.utility(*ctx.zero, te), ctx.utility(ctx.Q, ctx.C, te)
    look = ctx.utility(*B.group_lookup(ctx.Q, ctx.C, ctx.tr, ctx.source), te); fulls, colls, nob = [], [], []
    for s in ctx.cfg["seeds"][:3]:
        d = A.decompose(ctx, ctx.neural(best["mlp"], s)[0], ctx.c_hat, te, n_perm=1)
        fulls.append(d["q_query_c_query"]); colls.append(d["q_bench_c_bench"]); nob.append(d["q_query_c_bench"])
    f, c, qb = np.mean(fulls, 0), np.mean(colls, 0), np.mean(nob, 0)
    con = A.contrast("", f, c)
    return dict(variant=v, n_test=len(te), oracle_gap=M.gain(uo, uz), lookup_gain=M.gain(look, uz), mlp_gain=M.gain(f, uz),
                mlp_gain_std=float(np.std([M.gain(x, uz) for x in fulls], ddof=1)), mlp_captured=M.captured(f, uz, uo),
                benchmark_part=M.gain(c, uz), query_quality_part=float((qb - c).mean()), query_cost_part=float((f - qb).mean()),
                query_part=con["diff"], query_ci_low=con["ci_low"], query_ci_high=con["ci_high"],
                benchmark_share=M.gain(c, uz) / M.gain(f, uz))


if __name__ == "__main__":
    for name in sys.argv[1:] or ["sprout", "routerbench"]:
        out = Path("results") / name; best = json.loads((out / "best_configs.json").read_text())
        with ProcessPoolExecutor(3) as ex: df = pd.DataFrame(ex.map(work, [(name, v, best) for v in VARIANTS[name]]))
        df.to_csv(out / "sensitivity.csv", index=False); print(name); print(df.round(4).to_string())
