"""Build the routing table from the SPROUT parquet files (CARROT-LLM-Routing/SPROUT on Hugging Face).

Keeps only what routing needs: prompt, task family, and for each open-weight model the judge
score (0-1) and its input/output token counts. Model responses and judge texts are dropped.
Cost of a query on model m = active parameters of m (billions) x (input + output tokens),
proportional to inference FLOPs (~2 N per token). Output: data/routing.parquet + data/meta.json.
"""
import argparse, json, re
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc

# Open-weight models in SPROUT with their (active) parameter counts in billions.
MODELS = {
    "wxai-llama-3-2-1b-instruct": 1.24,
    "wxai-granite-3-2b-instruct-8k-max-tokens": 2.5,
    "wxai-llama-3-2-3b-instruct": 3.21,
    "wxai-llama-3-1-8b-instruct": 8.03,
    "wxai-granite-3-8b-instruct-8k-max-tokens": 8.1,
    "wxai-mixtral-8x7b-instruct-v01": 12.9,   # 46.7B total, ~12.9B active per token
    "wxai-llama-3-1-70b-instruct": 70.6,
    "wxai-llama-3-3-70b-instruct": 70.6,
    "wxai-llama-3-405b-instruct": 405.0,
}
SHORT = {m: re.sub(r"^wxai-|-instruct.*$|-v01$", "", m) for m in MODELS}

def family(name):
    for key, fam in [("MMLU-Pro", "mmlu-pro"), ("MATH", "math"), ("gpqa", "gpqa"), ("MuSR", "musr"),
                     ("ragbench", "ragbench"), ("openhermes", "openhermes")]:
        if key in name:
            return fam
    return "other"

def load(split_files):
    """Read base columns, then each model's score/token subfields separately (their leaf names collide)."""
    base = pa.concat_tables([pq.read_table(f, columns=["key", "dataset", "dataset_level", "prompt"]) for f in split_files])
    per_model = {}
    for m in MODELS:
        sub = pa.concat_tables([pq.read_table(f, columns=[f"{m}.score", f"{m}.num_input_tokens", f"{m}.num_output_tokens"])
                                for f in split_files])
        per_model[m] = sub
    return base, per_model

def main(raw, out):
    raw = Path(raw); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    parts = []
    for split, pattern in [("train", "train-*.parquet"), ("val", "validation-*.parquet"), ("test", "test-*.parquet")]:
        files = sorted(raw.glob(pattern)); assert files, pattern
        t, per_model = load(files)
        d = {"key": t["key"].to_pylist(), "dataset": t["dataset"].to_pylist(), "level": t["dataset_level"].to_pylist(),
             "prompt": t["prompt"].to_pylist(), "split": [split] * t.num_rows}
        for m in MODELS:
            s = SHORT[m]
            sub = per_model[m]
            d[f"score__{s}"] = sub["score"].to_pylist()
            d[f"tin__{s}"] = sub["num_input_tokens"].to_pylist()
            d[f"tout__{s}"] = sub["num_output_tokens"].to_pylist()
        parts.append(pa.table(d))
    t = pa.concat_tables(parts)
    n0 = t.num_rows
    # drop rows where any model is missing a score or token count
    mask = np.ones(n0, bool)
    for m in MODELS:
        s = SHORT[m]
        for c in (f"score__{s}", f"tin__{s}", f"tout__{s}"):
            mask &= ~np.array(pc.is_null(t[c]).to_pylist())
    t = t.filter(pa.array(mask))
    # Remove val/test rows whose exact prompt also appears in train (47 test, some val), to avoid leakage.
    prompts = t["prompt"].to_pylist(); splits = t["split"].to_pylist()
    train_prompts = {p for p, s in zip(prompts, splits) if s == "train"}
    keep = np.array([s == "train" or p not in train_prompts for p, s in zip(prompts, splits)])
    n_leak = int((~keep).sum())
    t = t.filter(pa.array(keep))
    fam = [family(x) for x in t["dataset"].to_pylist()]
    t = t.append_column("family", pa.array(fam))
    pq.write_table(t, out / "routing.parquet")
    # prompts in the same row order, as JSON lines, for the embedding step (no pyarrow needed there)
    with open(out / "prompts.jsonl", "w", encoding="utf8") as f:
        for k, p in zip(t["key"].to_pylist(), t["prompt"].to_pylist()):
            f.write(json.dumps({"key": k, "prompt": p}) + "\n")
    meta = {"models": [SHORT[m] for m in MODELS], "params_b": [MODELS[m] for m in MODELS],
            "full_names": list(MODELS), "rows_before_filter": n0, "removed_eval_rows_duplicating_train_prompts": n_leak, "rows": t.num_rows,
            "source": "https://huggingface.co/datasets/CARROT-LLM-Routing/SPROUT"}
    json.dump(meta, open(out / "meta.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))
    import collections
    for sp in ("train", "val", "test"):
        idx = [i for i, x in enumerate(t["split"].to_pylist()) if x == sp]
        print(sp, len(idx), collections.Counter(fam[i] for i in idx))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data_raw/sprout/data")
    ap.add_argument("--out", default="data")
    a = ap.parse_args(); main(a.raw, a.out)
