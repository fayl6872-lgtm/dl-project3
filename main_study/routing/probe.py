"""Probe-then-route (Study 2): buy information with one cheap call before routing.

The probe model answers first. Its answer (tail embedding), surface statistics of the answer and
its token count become extra features. The policy may keep the probe's answer at no further cost or
pay for another model on top. The probe's realised cost is always charged.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D

PROBES = {  # dataset -> {key: (raw column, name in meta.json)}
    "sprout": {"llama3b": ("wxai-llama-3-2-3b-instruct", "Llama-3.2-3B"),
               "S04": ("S04", "S04")},
    "routerbench": {"mistral7b": ("mistralai/mistral-7b-chat", "mistral-7b-chat"),
                    "mixtral": ("mistralai/mixtral-8x7b-chat", "mixtral-8x7b-chat")},
}
TAIL_CHARS = 1000  # final answers sit at the end of a response


def responses(name: str, column: str, root="data") -> list[str]:
    """Probe responses in queries.parquet order."""
    d = D.load(name, root)
    raw = Path(root) / f"raw_{name}"
    if name == "sprout":
        import pyarrow.parquet as pq
        shards = sorted(raw.glob("*.parquet"))
        column = D.sprout_column(column, pq.read_schema(shards[0]).names)
        df = pd.concat([pd.read_parquet(f, columns=["key", column]) for f in shards])
        s = pd.Series([r["response"] or "" for r in df[column]], index=df["key"])
    else:
        df = D._SafeUnpickler(open(raw / "routerbench_0shot.pkl", "rb")).load()
        s = pd.Series(df[column + "|model_response"].map(D._prompt_text).to_numpy(), index=df["sample_id"].astype(str))
    assert s.index.is_unique
    return s.loc[d.queries["id"]].tolist()


def cached_probe(name: str, key: str, root="cache") -> np.ndarray:
    """[tail embedding | response surface features] for each query."""
    # Plotting only needs PROBES. Load the encoder stack for cache creation.
    from .encoder import encode, load_encoder
    from .features import surface_features

    path = Path(root) / f"{name}_probe_{key}.npy"
    if path.exists():
        return np.load(path)
    r, t = responses(name, PROBES[name][key][0]), time.time()
    e = encode(load_encoder("minilm"), [("" if not x else x[-TAIL_CHARS:]) or " " for x in r])
    out = np.concatenate([e, surface_features(r)], 1).astype(np.float32)
    np.save(path, out)
    path.with_suffix(".json").write_text(json.dumps(dict(seconds=time.time() - t, n=len(out))))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--datasets", nargs="+", default=list(PROBES))
    for n in ap.parse_args().datasets:
        for k in PROBES[n]:
            print(n, k, cached_probe(n, k).shape, flush=True)
