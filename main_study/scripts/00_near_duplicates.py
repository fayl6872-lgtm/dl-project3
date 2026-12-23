"""Flag test prompts whose TF-IDF cosine to a train/validation prompt of the same family exceeds 0.95."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from routing.data import load

for name in ("sprout", "routerbench"):
    d = load(name); te, rest = d.index("test"), np.flatnonzero(d.queries["split"] != "test")
    text, flag, rep = d.queries["prompt"].str[:20000].to_numpy(), np.zeros(len(d.queries), bool), {}
    for s in np.unique(d.source):
        a, b = te[d.source[te] == s], rest[d.source[rest] == s]
        v = TfidfVectorizer(sublinear_tf=True, dtype=np.float32).fit(text[b]); B = v.transform(text[b]).T.tocsr()
        for i in range(0, len(a), 500):
            flag[a[i:i + 500]] = (v.transform(text[a[i:i + 500]]) @ B).max(1).toarray().ravel() > .95
        rep[s] = dict(n_test=len(a), flagged=int(flag[a].sum()))
    np.save(f"cache/{name}_neardup.npy", flag)
    Path(f"results/{name}").mkdir(parents=True, exist_ok=True); Path(f"results/{name}/near_duplicates.json").write_text(json.dumps(rep, indent=1)); print(name, rep)
