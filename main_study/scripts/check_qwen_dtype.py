"""Agreement of MPS float16 with CPU float32, plus throughput on a random sample."""
import json, time, numpy as np, torch
from common import *
from routing.encoder import encode
for ds, n in (("sprout", 43944), ("routerbench", 36481)):
    q = queries(ds); assert len(q) == n; print(ds, len(q), q["split"].value_counts().to_dict(), flush=True)
q = queries("sprout"); rng = np.random.default_rng(0); idx = rng.choice(len(q), 256, replace=False)
P = q["prompt"].iloc[idx].tolist()
m = load("qwen", "mps", torch.float16)
tl = [min(512, len(m.tokenizer(p)["input_ids"])) for p in P]; print("tokens mean/median", np.mean(tl), np.median(tl))
encode(m, P[:16]); r = {"mean_tokens": float(np.mean(tl))}
for bs in (8, 32):
    t = time.time(); e = encode(m, P, bs); r[f"prompts_per_s_bs{bs}"] = 256 / (time.time() - t)
r["nan"] = int(np.isnan(e).sum())
c = load("qwen", "cpu", torch.float32); ref = encode(c, P[:24], 8)
cos = (ref * e[:24]).sum(1); r.update(dim=e.shape[1], cos_min=float(cos.min()), cos_mean=float(cos.mean()), n_compared=24)
json.dump({**r, "hardware": hw()}, open(ROOT / "results/qwen_dtype_check.json", "w"), indent=1); print(r)
