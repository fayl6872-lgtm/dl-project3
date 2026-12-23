"""Post-hoc analysis of saved test predictions. No model fitting.

Usage: python reanalysis.py AUDIT_DATA_DIR REPO_RESULTS_DIR OUT_DIR
Needs numpy, pandas, scipy only.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm, t as tdist

data, results, out = map(Path, sys.argv[1:4]); out.mkdir(exist_ok=True)
L = np.geomspace(1e-3, 1, 31); NB = 20000


def ci(d, n=2000, seed=0):
    r = np.random.default_rng(seed)
    m = np.array([d[r.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return d.mean(), *np.quantile(m, [.025, .975])


def boot_p(d, seed=1):
    """Two-sided p-value: bootstrap distribution of the mean, shifted to zero."""
    r = np.random.default_rng(seed); c = d - d.mean()
    m = np.concatenate([c[r.integers(0, len(d), (200, len(d)))].mean(1) for _ in range(NB // 200)])
    return (1 + (abs(m) >= abs(d.mean())).sum()) / (NB + 1)


def norm_p(d): return 2 * norm.sf(abs(d.mean()) / (d.std(ddof=1) / len(d) ** .5))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); a = np.empty(len(p)); a[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])); return a


def bh(p):
    p = np.asarray(p); o = np.argsort(p)[::-1]; a = np.empty(len(p)); a[o] = np.minimum(1, np.minimum.accumulate(len(p) / np.arange(len(p), 0, -1) * p[o])); return a


class D:
    def __init__(s, name):
        z = s.z = np.load(data / f"{name}_test.npz"); s.name = name
        s.Q, s.C, s.c = (z[k].astype(float) for k in ("quality", "cost", "c_hat")); s.g = z["source"]; s.n, s.M = s.Q.shape; s.i = np.arange(s.n)
        s.q0, s.c0 = (np.tile(z[k], (s.n, 1)) for k in ("train_mean_quality", "train_mean_cost")); s.zero = s.U(s.q0, s.c0)
        s.cb = s.avg(s.c); s.P = {m: [z[f"pred__{m}_{k}"].astype(float) for k in range(5)] for m in ("mlp", "mlp_regret", "mlp_centred")}
    def U(s, p, c, lam=False):
        u = np.stack([(lambda j: s.Q[s.i, j] - l * s.C[s.i, j])((p - l * c).argmax(1)) for l in L]); return u if lam else u.mean(0)
    def avg(s, a, g=None):
        g = s.g if g is None else g; o = np.empty_like(a)
        for k in np.unique(g): o[g == k] = a[g == k].mean(0)
        return o
    def G(s, p, c): return s.U(p, c) - s.zero


H3, allp, summ = [], [], {}
for name in ("sprout", "routerbench"):
    d = D(name); S = summ[name] = {}; f = lambda k, *v: (S.__setitem__(k, [float(x) for x in np.ravel(v)]), print(f"  {k:58s}", *(f"{x:+.6f}" for x in np.ravel(v))))
    print("==", name)
    F = {m: np.array([d.G(p, d.c) for p in P]) for m, P in d.P.items()}; B = {m: np.array([d.G(d.avg(p), d.cb) for p in P]) for m, P in d.P.items()}
    f0, b0 = F["mlp"].mean(0), B["mlp"].mean(0)
    # --- H3
    lq, lc = d.z["lookup_quality"], d.z["lookup_cost"]
    com = {m: np.array([d.G(lq + p - d.avg(p), d.c) for p in P]) for m, P in d.P.items()}
    comc = {m: np.array([d.G(lq + p - d.avg(p), d.cb) for p in P]) for m, P in d.P.items()}
    for m in ("mlp_regret", "mlp_centred"):
        dF, dB = F[m] - F["mlp"], B[m] - B["mlp"]; Dq = (dF - dB).mean(0)
        f(f"{m}: D=(F-B) change", *ci(Dq)); f(f"{m}:   dF", *ci(dF.mean(0))); f(f"{m}:   -dB", *ci(-dB.mean(0)))
        f(f"{m}:   share of D from -dB", -dB.mean() / (dF - dB).mean()); f(f"{m}: D by seed", (dF - dB).mean(1))
        f(f"{m}: common benchmark level, gain change", *ci((com[m] - com["mlp"]).mean(0)))
        f(f"{m}: same, benchmark-level cost", *ci((comc[m] - comc["mlp"]).mean(0)))
        r = np.random.default_rng(2); E = dF - dB; bs = np.array([E[r.integers(0, 5, 5)][:, r.integers(0, d.n, d.n)].mean() for _ in range(4000)])
        se2 = bs.std(); f(f"{m}: D interval also resampling seeds; p", *np.quantile(bs, [.025, .975]), 2 * norm.sf(abs(E.mean()) / se2))
        H3.append(dict(dataset=name, loss=m, D=Dq.mean(), dF=dF.mean(), minus_dB=-dB.mean(), p_boot=boot_p(Dq), p_norm=norm_p(Dq), p_seed_and_query=2 * norm.sf(abs(E.mean()) / se2),
                       p_total=norm_p(dF.mean(0)), p_common_level=norm_p((com[m] - com["mlp"]).mean(0)), p_minus_dB=norm_p(dB.mean(0)), total=dF.mean(), common_level=(com[m] - com["mlp"]).mean()))
        for g in np.unique(d.g): S[f"{m}: D in {g}"] = [float((d.g == g).mean()), float(Dq[d.g == g].mean()), float(Dq[d.g == g].sum() / d.n)]
        top = sorted(((S[f"{m}: D in {g}"][2], g) for g in np.unique(d.g)), reverse=True)[:4]; print("   largest family contributions to D", top)
    def parts(v): r = v - d.avg(v); a = r.mean(1, keepdims=True); return a, r - a
    ya, yr = parts(d.Q); tot = d.Q.var(0).mean()
    for m, P in d.P.items(): f(f"{m}: R2 shared, model-specific", *[1 - np.mean([(t - parts(p)[k]) ** 2 for p in P]) / (t ** 2).mean() for k, t in enumerate((ya, yr))])
    f("variance shares: between, shared, specific", 1 - (ya ** 2).mean() / tot - (yr ** 2).mean() / tot, (ya ** 2).mean() / tot, (yr ** 2).mean() / tot)
    # --- attribution
    qs = lambda p: (d.q0, d.avg(p), p); cs = (d.c0, d.cb, d.c)
    T = np.mean([[[d.G(a, b).mean() for b in cs] for a in qs(p)] for p in d.P["mlp"]], 0); pd.DataFrame(T, ["q_global", "q_bench", "q_query"], ["c_global", "c_bench", "c_query"]).to_csv(out / f"levels_{name}.csv"); print(np.round(T, 6))
    paths = []
    for o in sorted(set(itertools.permutations("qqcc"))):
        x = [0, 0]; v = dict(q_bench=0, q_query=0, c_bench=0, c_query=0)
        for h in o:
            k = "qc".index(h); a = T[tuple(x)]; x[k] += 1; v[h + ("_bench", "_query")[x[k] - 1]] = T[tuple(x)] - a
        paths.append(dict(path="".join(o), **v, benchmark_share=(v["q_bench"] + v["c_bench"]) / T[2, 2]))
    pp = pd.DataFrame(paths); pp.to_csv(out / f"paths_{name}.csv", index=False); print(pp.round(5).to_string()); print("  path mean", pp.drop(columns="path").mean().round(5).to_dict())
    names = ["q_bench", "q_within", "c_bench", "c_within"]; V = {}
    for s in itertools.product((0, 1), repeat=4):
        V[s] = np.mean([d.G(d.q0 + s[0] * (d.avg(p) - d.q0) + s[1] * (p - d.avg(p)), d.c0 + s[2] * (d.cb - d.c0) + s[3] * (d.c - d.cb)).mean() for p in d.P["mlp"]])
    sh = dict.fromkeys(names, 0.); shares = []
    for o in itertools.permutations(range(4)):
        s = [0] * 4; b = 0
        for k in o:
            a = V[tuple(s)]; s[k] = 1; inc = V[tuple(s)] - a; sh[names[k]] += inc / 24; b += inc * (k in (0, 2))
        shares.append(b / T[2, 2])
    f("free Shapley q_bench,q_within,c_bench,c_within", *sh.values()); f("free Shapley benchmark share, min and max over 24 orders", (sh["q_bench"] + sh["c_bench"]) / T[2, 2], min(shares), max(shares))
    W = V[0, 1, 0, 1]; f("two-block: within first, benchmark added last, mean share", W, T[2, 2] - W, (T[1, 1] + T[2, 2] - W) / 2 / T[2, 2])
    f("F, B, F-B", T[2, 2], T[1, 1], T[2, 2] - T[1, 1])
    r = np.random.default_rng(0); I = [r.integers(0, d.n, d.n) for _ in range(2000)]
    f("B/F with interval (group means fixed)", b0.mean() / f0.mean(), *np.quantile([b0[i].mean() / f0[i].mean() for i in I], [.025, .975]))
    fam = pd.DataFrame(dict(g=d.g, F=f0, B=b0)).groupby("g").agg(n=("F", "size"), F=("F", "mean"), B=("B", "mean")); fam["share"] = fam.B / fam.F; fam["part_of_remainder"] = fam.n * (fam.F - fam.B) / (d.n * (f0 - b0).mean()); fam.to_csv(out / f"families_{name}.csv"); print(fam.round(4).to_string())
    f("B/F equal family weights", fam.B.mean() / fam.F.mean())
    if name == "sprout":
        k = d.g == "OpenHermes"
        for w in (.7, .8): f(f"B/F, OpenHermes weight {w}", (w * b0[k].mean() + (1 - w) * b0[~k].mean()) / (w * f0[k].mean() + (1 - w) * f0[~k].mean()))
    ul = lambda p, c: d.U(p, c, True).mean(1); zl = ul(d.q0, d.c0); Fl = np.mean([ul(p, d.c) for p in d.P["mlp"]], 0) - zl; Bl = np.mean([ul(d.avg(p), d.cb) for p in d.P["mlp"]], 0) - zl
    pd.DataFrame(dict(lam=L, F=Fl, B=Bl, share=Bl / Fl)).to_csv(out / f"lambda_{name}.csv", index=False); print("  per-lambda share", np.round(Bl / Fl, 2), "\n  below half at", np.round(L[Bl / Fl < .5], 3))
    Qb, Cb = d.avg(d.Q), d.avg(d.C); f("exact within-family shuffle", np.mean([[(Qb[d.i, j] - l * Cb[d.i, j]).mean() for l in L for j in [(p - l * d.c).argmax(1)]] for p in d.P["mlp"]]) - d.zero.mean())
    f("decision agreement of averaged policy with lookup", np.mean([[((d.avg(p) - l * d.cb).argmax(1) == (lq - l * lc).argmax(1)).mean() for l in L] for p in d.P["mlp"]]))
    # --- noise and difficulty
    p = np.mean(d.P["mlp"], 0); r = np.random.default_rng(3); pair = dict(sprout=[(6, 10), (2, 3)]).get(name)
    f("noise share in the shared part under equal independent noise (1/M)", 1 / d.M)
    sim = []; nz = []
    for _ in range(50):
        y = (r.random(p.shape) < p).astype(float); a, s = parts(y); e = y - p; nz.append([(e.mean(1) ** 2).mean() / (e ** 2).mean()])
        if pair: K = np.corrcoef(s.T); sim.append([K[i] for i in pair] + [K[np.triu_indices(d.M, 1)].mean(), 1 - ((s - parts(p)[1]) ** 2).mean() / (s ** 2).mean()])
    f("simulated Bernoulli(p_hat): noise share in shared part", np.mean(nz))
    if pair:
        K = np.corrcoef(yr.T); print("  pairs", [(str(d.z["models"][i]), str(d.z["models"][j])) for i, j in pair]); f("observed pair correlations", *[K[i] for i in pair]); f("null (independent, heteroscedastic): pair1, pair2, mean pair, model-specific R2", *np.mean(sim, 0)); f("null sd", *np.std(sim, 0)[:2])
    # Can predicted *shared* difficulty alone order models? model- and family-specific slopes, 5-fold on test (descriptive only).
    fold = r.integers(0, 5, d.n); hq, rr = np.zeros_like(d.Q), np.zeros_like(d.Q); a = parts(p)[0]
    for k in range(5):
        for g in np.unique(d.g):
            tr, te = (fold != k) & (d.g == g), (fold == k) & (d.g == g); mu = d.Q[tr].mean(0); x = a[tr]; am = x.mean(); sl = ((x - am) * (d.Q[tr] - mu)).sum(0) / (((x - am) ** 2).sum() + 1.); hq[te] = mu + (a[te] - am) * sl
            rr[te] = mu
    f("cross-fitted: benchmark means; + scalar difficulty with slopes (bench cost)", d.G(rr, d.cb).mean(), d.G(hq, d.cb).mean()); f("  difference", *ci(d.G(hq, d.cb) - d.G(rr, d.cb))); f("  model-specific R2 of it", 1 - ((yr - parts(hq)[1]) ** 2).mean() / (yr ** 2).mean())
    # --- failure categories in utility
    ms = pd.read_csv(results / name / "main_by_seed.csv"); lam = ms[(ms.method == "mlp") & (ms.seed == 0)].match_lambda.iloc[0]
    j = (d.P["mlp"][0] - lam * d.c).argmax(1); u = d.Q - lam * d.C; loss = u.max(1) - u[d.i, j]; ok = d.Q >= .5
    cat = np.select([~ok.any(1), ~ok[d.i, j], np.where(ok, d.C, np.inf).min(1) <= .5 * d.C[d.i, j]], [3, 2, 1], 0)
    for k, nm in enumerate(("efficient", "over-routed", "missed", "all fail")): f(f"failure at lam={lam:.4f}: {nm} n, share of utility loss, of which cost", (cat == k).sum(), loss[cat == k].sum() / loss.sum(), lam * (d.C[d.i, j] - d.C[d.i, u.argmax(1)])[cat == k].sum() / loss.sum())
    for m in ("mlp_regret", "mlp_centred"): pass
h = pd.DataFrame(H3)
for c in ("p_boot", "p_norm", "p_seed_and_query"): h["holm4_" + c] = holm(h[c])
h["holm_by_dataset"] = np.concatenate([holm(h.p_norm[:2]), holm(h.p_norm[2:])]); h["holm8_with_total"] = holm(np.r_[h.p_norm, h.p_total])[:4]; h["holm8_total"] = holm(np.r_[h.p_norm, h.p_total])[4:]
fam = [pd.read_csv(results / n / f).assign(ds=n) for n in ("sprout", "routerbench") for f in ("contrasts.csv", "probe_contrasts.csv")]; al = pd.concat(fam)
al["p"] = 2 * norm.sf(abs(al["diff"]) / ((al.ci_high - al.ci_low) / 3.92)); P = np.r_[h.p_norm, al.p]; h["holm_all"] = holm(P)[:4]; h["bh_all"] = bh(P)[:4]; al["holm"] = holm(P)[4:]; al["bh"] = bh(P)[4:]
h.to_csv(out / "h3_tests.csv", index=False); al.to_csv(out / "all_contrasts_adjusted.csv", index=False); print(len(P), "tests in family C"); print(h.T.to_string()); print(al[["ds", "contrast", "diff", "p", "holm", "bh"]].to_string())
for n in ("sprout", "routerbench"):   # controlled sweep: three seeds, summaries only
    x = pd.read_csv(results / n / "control_loss.csv"); x["rem"] = x.gain - x.bench_gain; b = x[(x.alpha == 0) & (x.gamma == 0)].set_index("seed")
    for (a, g, w), y in x.groupby([x.alpha, x.gamma, x.bce_weight.fillna(1)]):
        if a or g:
            e = y.set_index("seed")[["rem", "gain", "bench_gain"]] - b[["rem", "gain", "bench_gain"]]; t = e.mean() / (e.std() / 3 ** .5); print(n, f"alpha={a} gamma={g} bce={w}", "dRem %+.5f dF %+.5f dB %+.5f" % tuple(e.mean()), "seed-t p(rem)=%.3f p(F)=%.3f" % tuple(2 * tdist.sf(abs(t.iloc[:2]), 2)))
json.dump(summ, open(out / "summary.json", "w"), indent=1)
