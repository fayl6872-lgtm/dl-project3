"""Supplementary evidence for the audit: fine-tuning curves with the selected epoch, and truncation counts per encoder."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from routing.data import load
from routing.encoder import ENCODERS

rows = []
for s in (0, 1, 2):
    h = json.loads(Path(f"results/finetune_logs/sprout_minilm_s{s}.json").read_text())["history"]; best = int(np.argmax([x["val_utility"] for x in h]))
    rows += [dict(seed=s, epoch=x["epoch"] + 1, train_bce=x["train_bce"], val_utility=x["val_utility"], selected=i == best, seconds=x["seconds"]) for i, x in enumerate(h)]
df = pd.DataFrame(rows); df.to_csv("results/sprout/finetune_validation_curve.csv", index=False); print(df[df.selected])
rows = []
for enc, (hf, lim) in ENCODERS.items():
    tok = AutoTokenizer.from_pretrained(hf)
    for name in ("sprout", "routerbench"):
        if enc == "bge" and name == "routerbench": continue  # BGE was only run on SPROUT
        d = load(name); cut = np.array([len(i) for i in tok([p[: 12 * lim] for p in d.queries["prompt"]], truncation=False)["input_ids"]]) > lim
        te = np.zeros(len(cut), bool); te[d.index("test")] = True
        rows += [dict(encoder=hf, max_tokens=lim, dataset=name, family=f, prompts=int(k.sum()), truncated=int(cut[k].sum()), test_prompts=int((k & te).sum()), test_truncated=int((cut & k & te).sum()))
                 for f in ["ALL", *np.unique(d.source)] for k in [np.ones(len(cut), bool) if f == "ALL" else d.source == f]]
df = pd.DataFrame(rows); df.to_csv("results/truncation_counts.csv", index=False); print(df[df.family == "ALL"].to_string())
