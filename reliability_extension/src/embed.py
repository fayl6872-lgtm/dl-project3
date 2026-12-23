"""Embed every prompt with a frozen sentence encoder (run on a GPU machine).

Reads data/prompts.jsonl (written by prepare_data.py) and writes data/emb_<name>.npy (float16,
L2-normalised, same row order). Encoders are used frozen; nothing is trained here.
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModel, AutoTokenizer

ENCODERS = {  # name -> (hub id, pooling, max tokens)
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "mean", 256),
    "bge": ("BAAI/bge-small-en-v1.5", "cls", 512),
    "bge_base": ("BAAI/bge-base-en-v1.5", "cls", 512),
    "bge_large": ("BAAI/bge-large-en-v1.5", "cls", 512),
}

@torch.no_grad()
def embed(texts, hub_id, pooling, max_len, batch=128, device="cuda"):
    tok = AutoTokenizer.from_pretrained(hub_id)
    model = AutoModel.from_pretrained(hub_id).to(device).eval().half()
    order = np.argsort([-len(t) for t in texts])          # length-sorted batches are much faster
    out = np.zeros((len(texts), model.config.hidden_size), np.float16)
    for i in range(0, len(texts), batch):
        idx = order[i:i + batch]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state.float()
        if pooling == "mean":
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp(min=1)
        else:
            v = h[:, 0]
        v = torch.nn.functional.normalize(v, dim=-1)
        out[idx] = v.cpu().numpy().astype(np.float16)
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--encoders", nargs="+", default=list(ENCODERS))
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(Path(a.data) / "prompts.jsonl", encoding="utf8")]
    texts = [r["prompt"] for r in rows]
    for name in a.encoders:
        t0 = time.time()
        e = embed(texts, *ENCODERS[name])
        np.save(Path(a.data) / f"emb_{name}.npy", e)
        print(name, e.shape, f"{time.time() - t0:.0f}s", flush=True)
