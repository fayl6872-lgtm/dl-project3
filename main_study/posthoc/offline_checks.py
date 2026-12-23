"""POST HOC checks that need only the exported predictions.

Usage: python posthoc/offline_checks.py AUDIT_DATA_DIR RESULTS_DIR OUT_DIR

1. p-values of the 32 main contrasts from per-prompt differences, instead of from the width of their bootstrap intervals.
   The 16 probe contrasts keep the approximation: their per-prompt differences were not saved.
2. Lambda choice on validation, the difficulty-slope policy and cluster-robust standard errors, recomputed from exported rows
   and compared with outputs/checks_repo.json, which was made from the full prediction cache.
Trains no router.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm

data, results, out = map(Path, sys.argv[1:4]); L = np.geomspace(1e-3, 1, 31); K = json.loads((out / "checks_repo.json").read_text()); S = {}; diffs = {}; worst = 0.


def holm(p): p = np.asarray(p); o = np.argsort(p); a = np.empty(len(p)); a[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])); return a
def bh(p): p = np.asarray(p); o = np.argsort(p)[::-1]; a = np.empty(len(p)); a[o] = np.minimum(1, np.minimum.accumulate(len(p) / np.arange(len(p), 0, -1) * p[o])); return a


def agree(name, new, old):
    """Exports are float32, so agreement is to rounding, not to the last bit."""
    global worst
    e = float(np.max(np.abs(np.asarray(new, float) - np.asarray(old, float)))); worst = max(worst, e); print(f"  {name:62s} max difference {e:.1e}"); assert e < 2e-5, name


for n in ("sprout", "routerbench"):
    print("==", n); z = np.load(data / f"{n}_test.npz"); Q, C, c = (z[k].astype(float) for k in ("quality", "cost", "c_hat")); g = z["source"]; N = len(Q); i = np.arange(N); one = np.ones((N, 1))
    U = lambda p, k: np.mean([(lambda j: Q[i, j] - l * C[i, j])((p - l * k).argmax(1)) for l in L], 0)
    def avg(a):
        o = np.empty_like(a)
        for s in np.unique(g): o[g == s] = a[g == s].mean(0)
        return o
    P = lambda m, s: z[f"pred__{m}_{s}"].astype(float); mlp = [P("mlp", s) for s in range(5)]; cb = avg(c); cl, le = (np.load(results / n / f"{k}_costs_test.npz") for k in ("cluster", "length"))
    q0, c0 = one * z["train_mean_quality"], one * z["train_mean_cost"]
    u = {m: np.mean([U(P(m, s), c) for s in range(5)], 0) for m in ("mlp", "mlp_regret", "mlp_centred", "logistic")}
    u |= dict(zero=U(q0, c0), oracle=U(Q, C), cost_only=U(q0, c), knn=U(P("knn", 0), c), length=U(P("length", 0), le["seed_0"].astype(float)), benchmark_lookup=U(z["lookup_quality"], z["lookup_cost"]),
              cluster=np.mean([U(P("cluster", s), cl[f"seed_{s}"].astype(float)) for s in range(5)], 0), mlp_ensemble=U(np.mean([z[f"pred__mlp_{s}"] for s in range(5)], 0).astype(float), c))
    b, h = np.mean([U(avg(p), cb) for p in mlp], 0), np.mean([U(p, cb) for p in mlp], 0)
    for name in pd.read_csv(results / n / "contrasts.csv").contrast:
        d = u["mlp"] - b if "(full" in name else h - b if "level quality" in name else u["mlp"] - h if "level cost" in name else u[name.split(" - ")[0]] - u[name.split(" - ")[1]]
        diffs[n, name] = d
    # lambda choice, difficulty slopes
    v = np.load(data / f"{n}_validation.npz"); Qv, Cv, cv, gv = v["quality"].astype(float), v["cost"].astype(float), v["c_hat"].astype(float), v["source"]; iv = np.arange(len(Qv)); best = Qv.mean(0).argmax(); r = {k: [] for k in ("match", "b10", "b25")}; sl_u, bm_u = [], []
    for s, p in enumerate(mlp):
        pv = v[f"pred__mlp_{s}"].astype(float); a = [(lambda j: (Qv[iv, j].mean(), Cv[iv, j].mean()))((pv - l * cv).argmax(1)) for l in L]; q, k = np.array(a).T
        ok = np.flatnonzero(q >= Qv[:, best].mean()); pick = dict(match=ok[k[ok].argmin()]); pick |= {f"b{t}": (lambda o: o[q[o].argmax()])(np.flatnonzero(k <= t / 100 * Cv[:, best].mean())) for t in (10, 25)}
        for t, x in pick.items(): j = (p - L[x] * c).argmax(1); r[t].append((Q[i, j].mean(), C[i, j].mean()))
        H, E = np.zeros_like(Q), np.zeros_like(Q)
        for f in np.unique(g):
            t, w = g == f, gv == f; m = pv[w].mean(1, keepdims=True)
            # training mean of the family, recovered from the shrunken lookup (prior weight 20)
            nt = (pd.read_csv(data / f"{n}_splits.csv.gz", usecols=["source", "split"]).query("split == 'train'").source == f).sum(); mu = (z["lookup_quality"][t][0] * (nt + 20) - 20 * z["train_mean_quality"]) / nt
            b1 = ((m - m.mean()) * (Qv[w] - Qv[w].mean(0))).sum(0) / (((m - m.mean()) ** 2).sum() + 1.); E[t] = mu; H[t] = mu + (p[t].mean(1, keepdims=True) - m.mean()) * b1
        sl_u.append(U(H, cb)); bm_u.append(U(E, cb))
    for t, x in r.items(): x = np.array(x).mean(0); agree(f"lambda chosen on validation, {t}: quality, cost ratio", [x[0], x[1] / C[:, best].mean()], K[f"{n}: MLP {t}: quality, cost share, quality diff to best single"][:2])
    agree("benchmark means, + difficulty slope, full quality", [np.mean(bm_u) - u["zero"].mean(), np.mean(sl_u) - u["zero"].mean(), h.mean() - u["zero"].mean()], K[n + ": benchmark means; + scalar difficulty x model slope; full MLP quality (all bench cost), gain"])
    lab = pd.read_csv(out / f"near_duplicate_groups_{n}.csv.gz", dtype={"id": str}); assert (lab.id.to_numpy() == z["id"]).all(); lab = lab.near_duplicate_group.to_numpy()
    for k, d in (("F", u["mlp"] - u["zero"]), ("F-B", u["mlp"] - b)): agree(f"plain and cluster-robust standard error, {k}", [d.std() / N ** .5, (np.bincount(lab, d - d.mean()) ** 2).sum() ** .5 / N], K[f"{n}: {k}: plain se, clustered se, clustered p"][:2])

old = pd.read_csv(out / "all_contrasts_adjusted.csv"); h3 = pd.read_csv(out / "h3_tests.csv"); new = old.rename(columns=dict(p="p_from_interval", holm="holm_from_interval", bh="bh_from_interval")); pv = []
for r in old.itertuples():
    d = diffs.get((r.ds, r.contrast)); pv.append(r.p if d is None else 2 * norm.sf(abs(d.mean()) / (d.std(ddof=1) / len(d) ** .5)))
    if d is not None: x = old["diff"][r.Index]; worst = max(worst, abs(d.mean() - x)); assert abs(d.mean() - x) < 2e-5, r.contrast
new["p"] = pv; new["p_source"] = ["interval width / 3.92" if (r.ds, r.contrast) not in diffs else "per-prompt differences" for r in old.itertuples()]
A = np.r_[h3.p_norm, pv]; new["holm"], new["bh"] = holm(A)[4:], bh(A)[4:]; new.to_csv(out / "all_contrasts_direct.csv", index=False)
pd.DataFrame(dict(dataset=h3.dataset, loss=h3.loss, p=h3.p_norm, holm52=holm(A)[:4], bh52=bh(A)[:4], holm52_from_interval=h3.holm_all, bh52_from_interval=h3.bh_all)).to_csv(out / "h3_family52_direct.csv", index=False)
print("family of", len(A), "=", len(h3), "H3 +", len(diffs), "main +", len(old) - len(diffs), "probe"); print(pd.read_csv(out / "h3_family52_direct.csv").round(4).to_string())
print("changed at 5%: Holm", new.contrast[(new.holm < .05) != (new.holm_from_interval < .05)].tolist(), "BH", [(a, b) for a, b in new[(new.bh < .05) != (new.bh_from_interval < .05)][["ds", "contrast"]].values]); print(new[new.contrast.isin(["mlp - knn", "switch[mixtral] - direct"])][["ds", "contrast", "p_from_interval", "p", "holm", "bh"]].round(4).to_string()); print(f"largest difference from saved values {worst:.1e}")
