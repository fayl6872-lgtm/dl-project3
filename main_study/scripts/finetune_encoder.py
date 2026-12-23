"""End-to-end fine-tuning of a small encoder with the multi-output success head (GPU / Apple MPS).

Usage: python scripts/finetune_encoder.py --dataset sprout --encoder minilm --seed 0
Reads data/<dataset>/ and cache/<dataset>_chat.npy (the shared cost prediction), writes
ft/<dataset>_<encoder>_s<seed>.npz with success probabilities for ALL rows in queries.parquet order,
plus a JSON log. The epoch is selected on validation utility only. Test labels are never read:
they are blanked out right after loading.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from routing import data
from routing.encoder import ENCODERS
from routing.policy import query_utility, sweep

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="sprout"); ap.add_argument("--encoder", default="minilm")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--max-len", type=int, default=256); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

from transformers import AutoModel, AutoTokenizer
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
d = data.load(a.dataset); tr, va, te = d.index("train"), d.index("validation"), d.index("test")
d.quality[te] = np.nan; d.cost[te] = np.nan
c_hat = np.load(f"cache/{a.dataset}_chat.npy"); lams = np.geomspace(1e-3, 1, 31)
name = ENCODERS[a.encoder][0]
tok, enc = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(dev)
head = torch.nn.Sequential(torch.nn.Dropout(.1), torch.nn.Linear(enc.config.hidden_size, len(d.models))).to(dev)
m0 = d.quality[tr].mean(0).clip(.01, .99)
with torch.no_grad(): head[1].bias.copy_(torch.tensor(np.log(m0 / (1 - m0)), dtype=torch.float32))
ids = tok([p[: 12 * a.max_len] for p in d.queries["prompt"]], truncation=True, max_length=a.max_len)["input_ids"]
lens = np.array([len(i) for i in ids])
if a.limit: tr = rng.permutation(tr)[: a.limit]; va = va[:500]


def forward(rows):
    b = tok.pad({"input_ids": [ids[i] for i in rows]}, return_tensors="pt", pad_to_multiple_of=32).to(dev)
    h, k = enc(**b).last_hidden_state, b["attention_mask"][..., None].float()
    return head((h * k).sum(1) / k.sum(1))


def predict(rows):
    enc.eval(); head.eval(); out = np.empty((len(rows), len(d.models))); o = np.argsort(lens[rows])
    with torch.inference_mode():
        for i in range(0, len(o), 128): out[o[i:i + 128]] = torch.sigmoid(forward(rows[o[i:i + 128]])).float().cpu().numpy()
    return out


steps = a.epochs * (len(tr) // a.batch)
opt = torch.optim.AdamW([{"params": enc.parameters(), "lr": a.lr}, {"params": head.parameters(), "lr": 1e-3}], weight_decay=.01)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (.06 * steps), max(0., (steps - s) / (.94 * steps))))
best, best_p, log, t0 = -9, None, [], time.time()
for ep in range(a.epochs):
    enc.train(); head.train(); perm = rng.permutation(tr); batches = []
    for i in range(0, len(perm), a.batch * 50):  # bucket by length inside random chunks
        c = perm[i:i + a.batch * 50]; c = c[np.argsort(lens[c])]
        batches += [c[j:j + a.batch] for j in range(0, len(c), a.batch)]
    tot = 0.
    for i in rng.permutation(len(batches)):
        if len(batches[i]) < a.batch: continue
        loss = F.binary_cross_entropy_with_logits(forward(batches[i]), torch.tensor(d.quality[batches[i]], dtype=torch.float32, device=dev))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([*enc.parameters(), *head.parameters()], 1.)
        opt.step(); sch.step(); tot += loss.item()
    pv = predict(va); u = query_utility(sweep(pv, c_hat[va], d.quality[va], d.cost[va], lams), lams).mean()
    log.append(dict(epoch=ep, train_bce=tot / len(batches), val_utility=float(u), seconds=time.time() - t0)); print(log[-1], flush=True)
    if u > best:
        best = u; state = {k: v.detach().cpu().clone() for k, v in [*enc.state_dict().items(), *[("H." + k, v) for k, v in head.state_dict().items()]]}
enc.load_state_dict({k: v for k, v in state.items() if not k.startswith("H.")}); head.load_state_dict({k[2:]: v for k, v in state.items() if k.startswith("H.")})
Path("ft").mkdir(exist_ok=True); out = f"ft/{a.dataset}_{a.encoder}_s{a.seed}"
np.savez_compressed(out + ".npz", p=predict(np.arange(len(ids))).astype(np.float32))
Path(out + ".json").write_text(json.dumps(dict(args=vars(a), device=dev, torch=torch.__version__, history=log), indent=1))
