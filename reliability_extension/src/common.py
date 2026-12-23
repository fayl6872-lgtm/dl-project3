"""Shared data loading: quality matrix Y, cost matrices, features and splits."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
FAMILIES = ["openhermes", "mmlu-pro", "math", "ragbench", "musr", "gpqa"]


class Routing:
    """Everything a router experiment needs, aligned by row.

    Y[n, m]      judge score of model m on prompt n (0..1)
    C[n, m]      true cost: active params (B) x (input + output tokens), divided by the mean
                 training cost of the most expensive model so that numbers are unit-free
    C_hat[n, m]  cost a router can know before generation: params x (input tokens of n +
                 mean training output tokens of m)
    """

    def __init__(self, data=DATA):
        data = Path(data)
        self.df = pd.read_parquet(data / "routing.parquet")
        meta = json.load(open(data / "meta.json"))
        self.models = meta["models"]
        self.params = np.array(meta["params_b"], dtype=float)
        df = self.df
        self.split = df["split"].to_numpy()
        self.family = df["family"].to_numpy()
        self.Y = np.stack([df[f"score__{m}"].to_numpy(float) for m in self.models], 1)
        tin = np.stack([df[f"tin__{m}"].to_numpy(float) for m in self.models], 1)
        tout = np.stack([df[f"tout__{m}"].to_numpy(float) for m in self.models], 1)
        raw = self.params * (tin + tout)
        train = self.split == "train"
        self.scale = raw[train].mean(0).max()
        self.C = raw / self.scale
        mean_out = tout[train].mean(0)
        self.C_hat = self.params * (tin + mean_out) / self.scale
        self.tin = tin
        self.idx = {s: np.where(self.split == s)[0] for s in ("train", "val", "test")}

    def embedding(self, name):
        return np.load(DATA / f"emb_{name}.npy").astype(np.float32)

    def length_features(self):
        p = self.df["prompt"]
        f = np.stack([
            np.log1p(p.str.len().to_numpy(float)),
            np.log1p(self.tin[:, 0]),                         # input tokens (Llama tokenizer)
            np.log1p(p.str.count(r"\d").to_numpy(float)),     # digits
            np.log1p(p.str.count("\n").to_numpy(float)),      # line breaks
            np.log1p(p.str.count(r"[\$\\^=]").to_numpy(float)),  # math-like symbols
        ], 1)
        mu, sd = f[self.idx["train"]].mean(0), f[self.idx["train"]].std(0) + 1e-6
        return ((f - mu) / sd).astype(np.float32)

    def task_onehot(self):
        return np.stack([(self.family == f).astype(np.float32) for f in FAMILIES], 1)

    def features(self, spec):
        """spec like 'minilm', 'minilm+len', 'len', 'task', 'bge+task'."""
        parts = []
        for name in spec.split("+"):
            if name == "len":
                parts.append(self.length_features())
            elif name == "task":
                parts.append(self.task_onehot())
            else:
                parts.append(self.embedding(name))
        return np.concatenate(parts, 1)
