"""Exploratory: is the model-specific part of outcomes just sampling noise?

After removing benchmark means and common difficulty, noise alone gives every model pair a residual
correlation near -1/(M-1). Sibling models (same family and generation) that correlate clearly above
that baseline show that a reproducible model-specific signal exists, whether or not prompts reveal it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from routing.data import load

SIB = {"sprout": [("Llama-3.1-70B", "Llama-3.3-70B"), ("Llama-3.2-1B", "Llama-3.2-3B"), ("S03", "S04"), ("Granite-3-2B", "Granite-3-8B")],
       "routerbench": [("R03", "R04"), ("R03", "R02"), ("llama-2-70b-chat", "code-llama-instruct-34b-chat")]}
for n, pairs in SIB.items():
    d = load(n); te = d.index("test"); y = d.quality[te].copy(); s = d.source[te]
    for g in np.unique(s): y[s == g] -= y[s == g].mean(0)
    y -= y.mean(1, keepdims=True); C = np.corrcoef(y.T); M = len(d.models); off = C[~np.eye(M, dtype=bool)]
    rows = [dict(pair=f"{a} / {b}", residual_corr=C[d.models.index(a), d.models.index(b)]) for a, b in pairs]
    rows += [dict(pair="mean over all pairs", residual_corr=off.mean()), dict(pair="noise baseline -1/(M-1)", residual_corr=-1 / (M - 1))]
    df = pd.DataFrame(rows); df.to_csv(f"results/{n}/sibling_models.csv", index=False); print(n); print(df.round(3).to_string())
