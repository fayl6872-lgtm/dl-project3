"""Frozen sentence encoders with an on-disk cache.

Embeddings are computed from the prompt alone, so encoding every split together
cannot leak labels. All fitted preprocessing happens later, on train only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

ENCODERS = {
    # key: (HF id, max tokens)
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", 256),
    "bge": ("BAAI/bge-small-en-v1.5", 512),
    "qwen": ("Qwen/Qwen3-Embedding-0.6B", 512),
}


def load_encoder(key: str):
    from sentence_transformers import SentenceTransformer
    name, max_len = ENCODERS[key]
    m = SentenceTransformer(name, device="mps" if torch.backends.mps.is_available() else "cpu")
    m.max_seq_length = max_len
    return m


def encode(model, prompts: list[str], batch_size: int = 32) -> np.ndarray:
    # Long prompts are cut before tokenisation; 12 characters per token is a safe margin.
    prompts = [p[: 12 * model.max_seq_length] for p in prompts]
    bf16 = torch.backends.mkldnn.is_available() and model.device.type == "cpu"
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16, enabled=bf16):
        e = model.encode(prompts, batch_size=batch_size, normalize_embeddings=True,
                         convert_to_tensor=True, show_progress_bar=False)
    return e.float().cpu().numpy()


def cached(key: str, dataset, root: str | Path = "cache") -> np.ndarray:
    path = Path(root) / f"{dataset.name}_{key}.npy"
    if path.exists():
        e = np.load(path)
        assert len(e) == len(dataset.queries), f"stale cache {path}"
        return e
    path.parent.mkdir(parents=True, exist_ok=True)
    model, t = load_encoder(key), time.time()
    prompts, out = dataset.queries["prompt"].tolist(), []
    for i in range(0, len(prompts), 4096):
        out.append(encode(model, prompts[i:i + 4096]))
        print(f"{dataset.name}/{key} {i + len(out[-1])}/{len(prompts)} {time.time() - t:.0f}s", flush=True)
    e = np.concatenate(out).astype(np.float32)
    np.save(path, e)
    path.with_suffix(".json").write_text(json.dumps(dict(encoder=ENCODERS[key], seconds=time.time() - t, n=len(e))))
    return e


if __name__ == "__main__":
    from .data import load
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["minilm", "bge"])
    ap.add_argument("--datasets", nargs="+", default=["sprout", "routerbench"])
    a = ap.parse_args()
    for enc in a.encoders:
        for ds in a.datasets:
            print(ds, enc, cached(enc, load(ds)).shape)
