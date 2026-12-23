"""Download, clean and split the two public multi-model outcome datasets.

A processed dataset is a directory with
    queries.parquet   one row per query: id, source, level, split, prompt, answer
    outcomes.npz      quality (n x M), cost (n x M, USD per 1,000 queries),
                      in_tokens / out_tokens (n x M, SPROUT only)
    meta.json         model names, prices, audit counts
Raw responses are never used as features: they do not exist at routing time.
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
SPROUT = dict(
    repo="CARROT-LLM-Routing/SPROUT",
    rev="d54e3cda2189ca1ed13a877a44ed34736c4b6920",
    files=[
        "data/train-00000-of-00003.parquet",
        "data/train-00001-of-00003.parquet",
        "data/train-00002-of-00003.parquet",
        "data/validation-00000-of-00001.parquet",
        "data/test-00000-of-00001.parquet",
    ],
)
ROUTERBENCH = dict(
    repo="withmartian/routerbench",
    rev="784021482c3f320c6619ed4b3bb3b41a21424fcb",
    files=["routerbench_0shot.pkl"],
)

# USD per 1M (input, output) tokens: Table 2 of CARROT (arXiv:2502.03261).
SPROUT_PRICES = {
    "S01": (3.0, 15.0),
    "aws-titan-text-premier-v1": (0.5, 1.5),
    "S03": (2.5, 10.0),
    "S04": (0.15, 0.6),
    "wxai-granite-3-2b-instruct-8k-max-tokens": (0.1, 0.1),
    "wxai-granite-3-8b-instruct-8k-max-tokens": (0.2, 0.2),
    "wxai-llama-3-1-70b-instruct": (0.9, 0.9),
    "wxai-llama-3-1-8b-instruct": (0.2, 0.2),
    "wxai-llama-3-2-1b-instruct": (0.06, 0.06),
    "wxai-llama-3-2-3b-instruct": (0.06, 0.06),
    "wxai-llama-3-3-70b-instruct": (0.9, 0.9),
    "wxai-llama-3-405b-instruct": (3.5, 3.5),
    "wxai-mixtral-8x7b-instruct-v01": (0.6, 0.6),
}
SHORT = {
    "S01": "S01",
    "aws-titan-text-premier-v1": "Titan-Premier",
    "S03": "S03",
    "S04": "S04",
    "wxai-granite-3-2b-instruct-8k-max-tokens": "Granite-3-2B",
    "wxai-granite-3-8b-instruct-8k-max-tokens": "Granite-3-8B",
    "wxai-llama-3-1-70b-instruct": "Llama-3.1-70B",
    "wxai-llama-3-1-8b-instruct": "Llama-3.1-8B",
    "wxai-llama-3-2-1b-instruct": "Llama-3.2-1B",
    "wxai-llama-3-2-3b-instruct": "Llama-3.2-3B",
    "wxai-llama-3-3-70b-instruct": "Llama-3.3-70B",
    "wxai-llama-3-405b-instruct": "Llama-3-405B",
    "wxai-mixtral-8x7b-instruct-v01": "Mixtral-8x7B",
}


# Stable public labels for selected proprietary candidates. The numbers are
# one-based positions in the frozen model pools. Match SPROUT by the unique
# suffix of its source column, including when a shard reorders columns.
SPROUT_SUFFIX = {"S01": "-3-5-sonnet-v1", "S03": "-4o", "S04": "-4o-mini"}
RB_SUFFIX = ("-3.5-turbo-1106", "-instant-v1", "-v1", "-v2", "-4-1106-preview")


def sprout_column(label: str, columns) -> str:
    if label not in SPROUT_SUFFIX:
        return label
    matches = [x for x in columns if x.endswith(SPROUT_SUFFIX[label])]
    if len(matches) != 1:
        raise ValueError(f"Expected one source field for {label}, found {len(matches)}")
    return matches[0]


def display_models(dataset, names):
    """Accept either original metadata or metadata prepared with public labels."""
    out = list(names)
    if dataset == "sprout":
        for label, suffix in SPROUT_SUFFIX.items():
            i = int(label[1:]) - 1
            if out[i] != label and not out[i].lower().replace(".", "-").endswith(suffix.removesuffix("-v1")):
                raise ValueError(f"Unexpected model order at {label}")
            out[i] = label
    elif dataset == "routerbench":
        for i, suffix in enumerate(RB_SUFFIX):
            label = f"R{i + 1:02d}"
            if out[i] != label and not out[i].endswith(suffix):
                raise ValueError(f"Unexpected model order at {label}")
            out[i] = label
    return out


@dataclass
class RoutingData:
    name: str
    models: list[str]
    queries: pd.DataFrame
    quality: np.ndarray
    cost: np.ndarray
    in_tokens: np.ndarray | None
    out_tokens: np.ndarray | None

    @property
    def source(self) -> np.ndarray:
        return self.queries["source"].to_numpy()

    def index(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.queries["split"].to_numpy() == split)


def normalise_prompt(prompts: pd.Series) -> pd.Series:
    """Case- and whitespace-insensitive key used for duplicate detection."""
    return prompts.str.lower().str.split().str.join(" ")


def drop_leaking_duplicates(q: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Keep one row per distinct prompt, preferring test, then validation.

    Removing the copy from *training* (not from test) keeps the official test
    set intact except for duplicates inside the test set itself.
    """
    key = normalise_prompt(q["prompt"])
    rank = q["split"].map({"test": 0, "validation": 1, "train": 2}).to_numpy()
    order = np.argsort(rank, kind="stable")
    first = ~key.iloc[order].duplicated().to_numpy()
    keep = np.zeros(len(q), bool)
    keep[order[first]] = True
    audit = {
        "rows_before": int(len(q)),
        "rows_after": int(keep.sum()),
        "duplicate_rows_removed": int((~keep).sum()),
        "prompts_shared_across_splits": int(q.groupby(key)["split"].nunique().gt(1).sum()),
        "removed_by_split": {s: int(((~keep) & (q["split"] == s)).sum()) for s in q["split"].unique()},
    }
    return keep, audit


def download(spec: dict, raw_dir: Path) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for path in spec["files"]:
        target = raw_dir / Path(path).name
        if not target.exists():
            url = HF.format(repo=spec["repo"], rev=spec["rev"], path=path)
            print("downloading", url)
            tmp = target.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(target)
        out.append(target)
    return out


def _save(out: Path, q: pd.DataFrame, arrays: dict, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    q.reset_index(drop=True).to_parquet(out / "queries.parquet")
    np.savez_compressed(out / "outcomes.npz", **{k: v.astype(np.float32) for k, v in arrays.items()})
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


def build_sprout(raw_dir: Path, out: Path) -> None:
    frames = []
    for f in download(SPROUT, raw_dir):
        df = pd.read_parquet(f)
        df["split"] = f.name.split("-")[0]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    models = list(SPROUT_PRICES)
    fields = {m: sprout_column(m, df.columns) for m in models}
    get = lambda field: np.stack([df[fields[m]].map(lambda r: r[field]).to_numpy(float) for m in models], 1)
    quality, tin, tout = get("score"), get("num_input_tokens"), get("num_output_tokens")
    # The RAGBench sub-tasks are small (150-220 rows), as are the MuSR ones: pool each family.
    def family(s: str) -> str:
        if "ragbench" in s: return "RAGBench"
        if "MuSR" in s: return "MuSR"
        if "MATH" in s: return "MATH"
        return {"Idavidrein/gpqa/gpqa_extended": "GPQA", "TIGER-Lab/MMLU-Pro": "MMLU-Pro",
                "openhermes/teknium": "OpenHermes"}[s]
    q = pd.DataFrame(dict(id=df["key"], source=df["dataset"].map(family), subsource=df["dataset"],
                          level=df["dataset_level"], split=df["split"], prompt=df["prompt"],
                          answer=df["golden_answer"]))
    price = np.array([SPROUT_PRICES[m] for m in models])
    cost = (tin * price[:, 0] + tout * price[:, 1]) / 1e6 * 1e3  # USD per 1,000 queries
    keep, audit = drop_leaking_duplicates(q)
    audit.update(missing_scores=int(np.isnan(quality).sum()),
                 score_out_of_range=int(((quality < 0) | (quality > 1)).sum()),
                 fractional_score_share=float(((quality > 0) & (quality < 1)).mean()),
                 zero_output_tokens={SHORT[m]: int((tout[:, i] <= 0).sum()) for i, m in enumerate(models) if (tout[:, i] <= 0).any()},
                 output_at_token_cap=int((tout >= 8192).sum()))
    _save(out, q[keep], dict(quality=quality[keep], cost=cost[keep], in_tokens=tin[keep], out_tokens=tout[keep]),
          dict(name="sprout", models=[SHORT[m] for m in models], prices_per_1M=SPROUT_PRICES,
               source=SPROUT, audit=audit, source_columns={SHORT[m]: fields[m] for m in models}))


class _SafeUnpickler(pickle.Unpickler):
    """RouterBench ships as a pickle; allow only array / DataFrame constructors."""
    ALLOWED = ("numpy", "pandas")
    ALLOWED_NAMES = {"ndarray", "dtype", "DataFrame", "_reconstruct", "_frombuffer", "_new_Index", "Index",
                     "_unpickle_block", "BlockManager", "RangeIndex"}

    def find_class(self, module, name):
        if (module, name) == ("builtins", "slice"):
            return slice
        if module.split(".")[0] in self.ALLOWED and name in self.ALLOWED_NAMES:
            return super().find_class(module.replace("numpy.core", "numpy._core"), name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def build_routerbench(raw_dir: Path, out: Path, seed: int = 20261222) -> None:
    path = download(ROUTERBENCH, raw_dir)[0]
    df = _SafeUnpickler(io.BytesIO(path.read_bytes())).load()
    models = [c[: -len("|total_cost")] for c in df.columns if c.endswith("|total_cost")]
    quality = df[models].to_numpy(float)
    cost = df[[m + "|total_cost" for m in models]].to_numpy(float) * 1e3

    def family(s: str) -> str:
        for k in ("mmlu", "arc", "hellaswag", "winogrande", "grade-school-math", "mbpp", "mtbench"):
            if s.lower().replace("-", "").startswith(k.replace("-", "")): return k
        return "other"
    prompt = df["prompt"].map(_prompt_text)
    q = pd.DataFrame(dict(id=df["sample_id"].astype(str), source=df["eval_name"].map(family),
                          subsource=df["eval_name"], level="", prompt=prompt, answer=""))
    # The release has no split. Assign it per distinct prompt, stratified by source.
    key = normalise_prompt(q["prompt"])
    uniq = pd.DataFrame(dict(key=key, source=q["source"])).drop_duplicates("key")
    rng = np.random.default_rng(seed)
    assign = {}
    for _, g in uniq.groupby("source"):
        k = g["key"].to_numpy()[rng.permutation(len(g))]
        a, b = int(.7 * len(k)), int(.85 * len(k))
        assign.update({x: "train" for x in k[:a]}); assign.update({x: "validation" for x in k[a:b]})
        assign.update({x: "test" for x in k[b:]})
    q["split"] = key.map(assign)
    keep, audit = drop_leaking_duplicates(q)
    bad = np.isnan(quality).any(1) | np.isnan(cost).any(1)
    audit.update(rows_missing_outcome=int(bad.sum()), zero_cost_cells=int((cost <= 0).sum()),
                 fractional_score_share=float(((quality > 0) & (quality < 1)).mean()))
    keep &= ~bad
    labels = display_models("routerbench", [m.split("/")[-1] for m in models])
    _save(out, q[keep], dict(quality=quality[keep], cost=cost[keep]),
          dict(name="routerbench", models=labels, source=ROUTERBENCH, source_columns=dict(zip(labels, models)),
               split_seed=seed, audit=audit))


def _prompt_text(p) -> str:
    """RouterBench stores prompts as the string form of a list of messages."""
    s = str(p)
    if s.startswith("["):
        import ast
        try:
            v = ast.literal_eval(s)
            if isinstance(v, list):
                return "\n".join(map(str, v))
        except (ValueError, SyntaxError):
            pass
    return s


def load(name: str, root: str | Path = "data") -> RoutingData:
    d = Path(root) / name
    meta = json.loads((d / "meta.json").read_text())
    z = np.load(d / "outcomes.npz")
    get = lambda k: z[k].astype(np.float64) if k in z.files else None
    return RoutingData(name, display_models(name, meta["models"]), pd.read_parquet(d / "queries.parquet"),
                       get("quality"), get("cost"), get("in_tokens"), get("out_tokens"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    a = ap.parse_args()
    root = Path(a.root)
    build_sprout(root / "raw_sprout", root / "sprout")
    build_routerbench(root / "raw_routerbench", root / "routerbench")
    for n in ("sprout", "routerbench"):
        print(n, json.dumps(json.loads((root / n / "meta.json").read_text())["audit"], indent=1))
