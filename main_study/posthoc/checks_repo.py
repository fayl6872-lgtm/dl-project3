"""POST HOC checks that also need the repository's data/ and cache/ folders (read only). Trains no router.

Usage: python checks_repo.py REPO_DIR OUT_DIR   (run from anywhere)
The scalar-difficulty check fits only least-squares slopes on validation rows; it is a diagnostic, not a new router.
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm, ttest_1samp
repo, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); sys.path.insert(0, str(repo)); os.chdir(repo)
from routing.data import load
from sklearn.feature_extraction.text import TfidfVectorizer
L = np.geomspace(1e-3, 1, 31); res = {}


def ci(d, n=2000):
    r = np.random.default_rng(0); return d.mean(), *np.quantile([d[r.integers(0, len(d), len(d))].mean() for _ in range(n)], [.025, .975])


def cluster_se(d, lab):  # cluster-robust standard error of a mean; nothing is resampled
    s = np.bincount(lab, d - d.mean()); return (s ** 2).sum() ** .5 / len(d)


for name in ("sprout", "routerbench"):
    print("==", name); d = load(name); tr, va, te = (d.index(s) for s in ("train", "validation", "test")); z = np.load(f"cache/preds_{name}.npz"); g = d.source; ch = z["c_hat"].astype(float)
    Q, C, gt = d.quality[te], d.cost[te], g[te]; i = np.arange(len(te)); show = lambda k, *v: (res.__setitem__(name + ": " + k, [float(x) for x in np.ravel(v)]), print(f"  {k:62s}", *(f"{x:+.6f}" for x in np.ravel(v))))
    U = lambda p, c: np.mean([(lambda j: Q[i, j] - l * C[i, j])((p - l * c).argmax(1)) for l in L], 0)
    def avg(a):
        o = np.empty_like(a)
        for k in np.unique(gt): o[gt == k] = a[gt == k].mean(0)
        return o
    n1 = np.ones((len(te), 1)); zero = U(n1 * d.quality[tr].mean(0), n1 * d.cost[tr].mean(0)); c = ch[te]; cb = avg(c)
    P = {m: [z[f"{m}_{s}"][te].astype(float) for s in range(5)] for m in ("mlp", "mlp_regret", "mlp_centred")}
    # 2x2: benchmark level from one loss, within-benchmark deviations from the other
    for m in ("mlp_regret", "mlp_centred"):
        X = {(b, w): np.mean([U(avg(P[b][s]) + P[w][s] - avg(P[w][s]), c) for s in range(5)], 0) for b in ("mlp", m) for w in ("mlp", m)}
        show(f"{m}: new deviations on the BCE benchmark level", *ci(X["mlp", m] - X["mlp", "mlp"])); show(f"{m}: new deviations on its own benchmark level", *ci(X[m, m] - X[m, "mlp"]))
        show(f"{m}: new benchmark level under BCE deviations", *ci(X[m, "mlp"] - X["mlp", "mlp"])); show(f"{m}: mean within-benchmark sd of p-hat, BCE then new", *[np.mean([(p - avg(p)).std() for p in P[k]]) for k in ("mlp", m)])
        F = {k: np.array([U(p, c) for p in P[k]]) for k in ("mlp", m)}; B = {k: np.array([U(avg(p), cb) for p in P[k]]) for k in ("mlp", m)}
        E = F[m] - F["mlp"] - B[m] + B["mlp"]; t = ttest_1samp(E.mean(1), 0); show(f"{m}: D, seed-level paired t and p (n=5)", t.statistic, t.pvalue)
        Dq = E.mean(0); res[name + m] = Dq
        tab = pd.DataFrame(dict(g=gt, dF=(F[m] - F["mlp"]).mean(0), dB=(B[m] - B["mlp"]).mean(0), D=Dq)).groupby("g").sum() / len(te); tab.to_csv(out / f"h3_family_{name}_{m}.csv"); print(tab.round(5).to_string())
    # near-duplicate clusters inside the test split
    text = d.queries["prompt"].str[:20000].to_numpy()[te]; lab = np.arange(len(te)); nxt = 0
    for s in np.unique(gt):
        r = np.flatnonzero(gt == s); V = TfidfVectorizer(sublinear_tf=True, dtype=np.float32).fit_transform(text[r]); S = V @ V.T; S.data = (S.data > .95).astype(np.float32); S.eliminate_zeros(); k, l = connected_components(S, directed=False); lab[r] = l + nxt; nxt += k
    pd.DataFrame(dict(id=d.queries["id"].to_numpy()[te], near_duplicate_group=lab)).to_csv(out / f"near_duplicate_groups_{name}.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    show("near-duplicate clusters, prompts, largest", nxt, len(te), np.bincount(lab).max())
    f, b = (np.mean([U(p, k) if q else U(avg(p), k) for p in P["mlp"]], 0) for q, k in ((1, c), (0, cb)))
    for k, v in (("F", f - zero), ("F-B", f - b), ("D regret", res.pop(name + "mlp_regret")), ("D centred", res.pop(name + "mlp_centred"))): show(f"{k}: plain se, clustered se, clustered p", v.std() / len(v) ** .5, cluster_se(v, lab), 2 * norm.sf(abs(v.mean()) / cluster_se(v, lab)))
    # does the scalar shared-difficulty prediction, with model slopes fitted on validation, already route?
    a = [z[f"mlp_{s}"].astype(float) for s in range(5)]; UU = []; BB = []; R2 = []
    yr = Q - avg(Q); yr = yr - yr.mean(1, keepdims=True)
    for p in a:
        h, e = np.zeros_like(Q), np.zeros_like(Q)
        for s in np.unique(g):
            t, v = te[g[te] == s], va[g[va] == s]; x = p[v].mean(1, keepdims=True); mu = d.quality[tr[g[tr] == s]].mean(0); sl = ((x - x.mean()) * (d.quality[v] - d.quality[v].mean(0))).sum(0) / (((x - x.mean()) ** 2).sum() + 1.); w = gt == s
            e[w] = mu; h[w] = mu + (p[t].mean(1, keepdims=True) - x.mean()) * sl
        UU.append(U(h, cb)); BB.append(U(e, cb)); q = h - avg(h); q = q - q.mean(1, keepdims=True); R2.append(1 - ((yr - q) ** 2).mean() / (yr ** 2).mean())
    UU, BB = np.mean(UU, 0), np.mean(BB, 0); hq = np.mean([U(p[te], cb) for p in a], 0)
    show("benchmark means; + scalar difficulty x model slope; full MLP quality (all bench cost), gain", (BB - zero).mean(), (UU - zero).mean(), (hq - zero).mean()); show("  scalar difficulty minus benchmark means", *ci(UU - BB)); show("  its model-specific R2", np.mean(R2))
    # small items
    show("kNN: query-level cost part", (U(z["knn_0"][te], c) - U(z["knn_0"][te], cb)).mean()); m = pd.read_csv(f"results/{name}/main_by_seed.csv"); show("kNN b25 quality", m[m.method == "knn"].b25_quality.iloc[0])
    x = m[m.method == "mlp"].sort_values("seed"); best = d.quality[va].mean(0).argmax()
    for k in ("match", "b10", "b25"):
        j = [(P["mlp"][s] - l * c).argmax(1) for s, l in enumerate(x[k + "_lambda"])]; show(f"MLP {k}: quality, cost share, quality diff to best single", np.mean([Q[i, q].mean() for q in j]), np.mean([C[i, q].mean() for q in j]) / C[:, best].mean(), *ci(np.mean([Q[i, q] for q in j], 0) - Q[:, best]))
    s = pd.read_csv(f"results/{name}/shift.csv").groupby(["family", "method"]).agg(g=("gain", "mean"), n=("n", "first")).reset_index()
    for k in ("mlp_in_dist", "mlp", "mlp_gated"): v = s[s.method == k]; show(f"shift {k}: equal-weight, prompt-weight", v.g.mean(), np.average(v.g, weights=v.n))
    if name == "sprout": show("capped responses, Titan empty (after cleaning)", (d.out_tokens >= 8192).sum(), (d.out_tokens[:, [i for i, q in enumerate(d.models) if "titan" in q.lower()]] == 0).sum())
    else:
        w = pd.read_csv(f"results/{name}/sensitivity.csv").set_index("variant"); print(w[["mlp_gain", "benchmark_part", "benchmark_share"]])
from tokenizers import Tokenizer
import glob
tok = Tokenizer.from_file(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*/tokenizer.json"))[0]); tok.enable_truncation(256)
for name in ("sprout", "routerbench"):
    d = load(name); k = pd.Series([tuple(e.ids) for e in tok.encode_batch([t[:3072] for t in d.queries.prompt])]); s = d.queries["split"].to_numpy(); hit = [int(k[s == "test"].isin(set(k[np.isin(s, q)])).sum()) for q in (["train"], ["train", "validation"])]; print(name, "identical truncated tokens, train / train+val", hit); res[name + ": token collisions"] = hit
json.dump(res, open(out / "checks_repo.json", "w"), indent=1)
