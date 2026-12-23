"""Run every experiment in the report and save results/ (JSON + CSV). CPU is enough (~30 min).

  python src/run_experiments.py --exp all          # or: main features arch direct lodo size calib failure
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

import metrics as M
import routers as R
from common import FAMILIES, Routing

OUT = Path(__file__).resolve().parent.parent / "results"
SEEDS = (0, 1, 2)
torch.set_num_threads(2)


def save(name, obj):
    OUT.mkdir(exist_ok=True)
    json.dump(obj, open(OUT / f"{name}.json", "w"), indent=1, default=float)


class Ctx:
    def __init__(self):
        self.d = d = Routing()
        self.tr, self.va, self.te = d.idx["train"], d.idx["val"], d.idx["test"]
        self.Y, self.C, self.Ch = d.Y, d.C, d.C_hat
        self.feat_cache = {}
        sp = M.single_model_points(self.Y[self.te], self.C[self.te])
        self.single = sp
        self.cheap = sp[np.argmin(sp[:, 0])]
        self.i_ref = self.reference_model(self.te)            # best single model chosen on VALIDATION (llama-3.3-70b)
        self.best = sp[self.i_ref]                            # its test (cost, score): the reference point
        self.lo, self.hi = self.cheap[0], self.best[0]

    def reference_model(self, rows):
        """Index of the best single model on the validation prompts of the same task families as `rows`.
        Choosing it on validation keeps test labels out of every reference point."""
        fams = np.unique(self.d.family[rows])
        v = self.va[np.isin(self.d.family[self.va], fams)]
        return int(np.argmax(self.Y[v].mean(0)))

    def X(self, spec):
        if spec not in self.feat_cache:
            self.feat_cache[spec] = self.d.features(spec)
        return self.feat_cache[spec]

    def summary(self, P, rows=None, single=None):
        """Quality-cost summary on rows (default: test) for predicted quality P (already restricted to rows)."""
        rows = self.te if rows is None else rows
        Y, C, Ch = self.Y[rows], self.C[rows], self.Ch[rows]
        sp = M.single_model_points(Y, C) if single is None else single
        cheap, best = sp[np.argmin(sp[:, 0])], sp[self.reference_model(rows)]
        pts = M.curve(P, Y, C, Ch)
        h = M.upper_hull(np.vstack([pts, cheap]))
        orc_h = M.upper_hull(np.vstack([M.oracle_curve(Y, C), cheap]))
        ctb = M.cost_to_reach(pts, best[1], cheap)
        q25 = M.hull_quality_at(h, 0.25 * best[0])
        return {
            "aiq": M.aiq(pts, cheap[0], best[0], cheap),
            "quality_lam0": float(pts[0, 1]), "cost_lam0": float(pts[0, 0]),
            "cost_to_best": ctb,
            "cost_saving": float(1 - ctb / best[0]) if np.isfinite(ctb) else np.nan,
            "q_at_10pct": M.hull_quality_at(h, 0.10 * best[0]),
            "q_at_25pct": q25,
            "regret_lam0": float((Y.max(1) - Y[np.arange(len(Y)), P.argmax(1)]).mean()),
            "regret_at_25pct": M.hull_quality_at(orc_h, 0.25 * best[0]) - q25,
            "curve": pts.tolist(),
        }

    def fit_mlp(self, spec, seed, rows_tr=None, rows_va=None, **kw):
        X = self.X(spec)
        rows_tr = self.tr if rows_tr is None else rows_tr
        rows_va = self.va if rows_va is None else rows_va
        if kw.get("hidden", (256, 256)) == ():
            kw.setdefault("epochs", 300)          # the linear router converges slowly; allow more epochs
        return R.fit_score_router(X[rows_tr], self.Y[rows_tr], X[rows_va], self.Y[rows_va], seed=seed, **kw)

    def tune_knn(self, spec="minilm", ks=(10, 25, 50, 100, 200)):
        E = self.X(spec)
        best = None
        for k in ks:
            P = R.knn_predict(E[self.tr], self.Y[self.tr], E[self.va], k)
            a = self.summary(P, self.va)["aiq"]
            if best is None or a > best[1]:
                best = (k, a)
        return best[0]


def agg(runs):
    """Mean and std over seeds of every scalar metric; keep the first seed's curve."""
    keys = [k for k in runs[0] if k != "curve"]
    out = {k: float(np.nanmean([r[k] for r in runs])) for k in keys}
    out.update({k + "_std": float(np.nanstd([r[k] for r in runs])) for k in keys})
    out["curve"] = runs[0]["curve"]
    out["seeds"] = len(runs)
    return out


# ---------------------------------------------------------------------------- experiments
def exp_main(c):
    te = c.te
    Yt = c.Y[te]
    res = {"reference_model": c.d.models[c.i_ref], "reference_point": c.best.tolist(),
           "single_models": {m: {"cost": float(c.single[i, 0]), "quality": float(c.single[i, 1]),
                                 "regret": float((Yt.max(1) - Yt[:, i]).mean())} for i, m in enumerate(c.d.models)}}
    rq = []
    for s in SEEDS:                                       # random routing: a uniformly random model per prompt
        a = np.random.default_rng(s).integers(0, Yt.shape[1], len(te))
        q, cost = M.evaluate_choice(a, Yt, c.C[te])
        rq.append({"quality": q, "cost": cost, "regret": float((Yt.max(1) - Yt[np.arange(len(a)), a]).mean())})
    res["random"] = agg([dict(r, curve=[]) for r in rq]); res["random"].pop("curve")
    res["zero_router"] = {"aiq": M.aiq(c.single, c.lo, c.hi), "curve": M.upper_hull(c.single).tolist()}
    orc = M.oracle_curve(c.Y[te], c.C[te])
    res["oracle"] = {"aiq": M.aiq(orc, c.lo, c.hi, c.cheap), "quality_lam0": float(orc[0, 1]),
                     "cost_to_best": M.cost_to_reach(orc, c.best[1], c.cheap), "curve": orc.tolist(),
                     "q_at_10pct": M.hull_quality_at(M.upper_hull(np.vstack([orc, c.cheap])), 0.10 * c.hi),
                     "q_at_25pct": M.hull_quality_at(M.upper_hull(np.vstack([orc, c.cheap])), 0.25 * c.hi)}
    res["global_prior"] = c.summary(R.global_prior(c.Y[c.tr])(len(te)))
    # length heuristic: send prompts longer than a threshold to the best model, the rest to the cheapest
    tin = c.d.tin[:, 0]
    i_cheap, i_best = int(np.argmin(c.single[:, 0])), c.i_ref
    pts = []
    for qtl in np.linspace(0, 1, 41):
        thr = np.quantile(tin[c.tr], qtl)
        a = np.where(tin[te] > thr, i_best, i_cheap)
        q, cost = M.evaluate_choice(a, c.Y[te], c.C[te])
        pts.append((cost, q))
    pts = np.array(pts)
    res["length_heuristic"] = {"aiq": M.aiq(pts, c.lo, c.hi, c.cheap), "curve": pts.tolist(),
                               "cost_to_best": M.cost_to_reach(pts, c.best[1], c.cheap)}
    res["task_prior"] = c.summary(R.task_prior(c.Y[c.tr], c.d.family[c.tr], c.d.family[te]))
    k = c.tune_knn("minilm")
    E = c.X("minilm")
    res["knn"] = c.summary(R.knn_predict(E[c.tr], c.Y[c.tr], E[te], k)); res["knn"]["k"] = k
    preds = {}
    for name, spec, hidden in [("linear", "minilm", ()), ("mlp", "minilm", (256, 256)),
                               ("mlp_len", "minilm+len", (256, 256))]:
        runs, hist = [], None
        for s in SEEDS:
            f = c.fit_mlp(spec, s, hidden=hidden)
            P = f(c.X(spec)[te])
            preds[f"{name}_seed{s}"] = P.astype(np.float32)
            r = c.summary(P); r["ece"] = M.ece(P, c.Y[te]); r["epochs"] = len(f.history)
            runs.append(r)
            hist = hist or f.history
        res[name] = agg(runs); res[name]["history"] = hist; res[name]["n_params"] = f.n_params
    np.savez_compressed(OUT / "test_predictions.npz", test_rows=te, **preds)
    save("main", res)
    return res


def exp_features(c):
    res = {}
    for spec in ["len", "task", "minilm", "bge", "minilm+len", "minilm+task", "bge+len"]:
        runs = []
        for s in SEEDS:
            f = c.fit_mlp(spec, s)
            runs.append(c.summary(f(c.X(spec)[c.te])))
        res[spec] = agg(runs)
        print("features", spec, round(res[spec]["aiq"], 4), flush=True)
    save("features", res)


def exp_encoders(c):
    """Frozen encoder used for features: MiniLM-L6 (22M), BGE-small (33M), BGE-base (110M), BGE-large (335M)."""
    res = {}
    for spec in ["minilm", "bge", "bge_base", "bge_large"]:
        if not (c.d.df is not None and (Path(__file__).resolve().parent.parent / "data" / f"emb_{spec}.npy").exists()):
            continue
        runs = [c.summary(c.fit_mlp(spec, s)(c.X(spec)[c.te])) for s in SEEDS]
        res[spec] = agg(runs)
        print("encoder", spec, round(res[spec]["aiq"], 4), flush=True)
    save("encoders", res)


def exp_arch(c):
    res = {}
    E = c.X("minilm")
    for k in (10, 25, 50, 100, 200):
        res[f"knn_k{k}"] = c.summary(R.knn_predict(E[c.tr], c.Y[c.tr], E[c.te], k))
    for name, hidden, drop in [("linear", (), 0.0), ("mlp_64", (64,), 0.1), ("mlp_256x2", (256, 256), 0.1),
                               ("mlp_1024x2", (1024, 1024), 0.1), ("mlp_256x2_nodrop", (256, 256), 0.0)]:
        runs = []
        for s in SEEDS:
            f = c.fit_mlp("minilm", s, hidden=hidden, dropout=drop)
            r = c.summary(f(E[c.te])); r["n_params"] = f.n_params; runs.append(r)
        res[name] = agg(runs)
        print("arch", name, round(res[name]["aiq"], 4), flush=True)
    save("arch", res)


def exp_direct(c, lambdas=(0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4)):
    """H2: one multi-output score router vs. one direct classifier per lambda (same features/arch)."""
    E = c.X("minilm")
    res = {"lambdas": list(lambdas), "direct": {}, "score": {}}
    score_models = [c.fit_mlp("minilm", s) for s in SEEDS]
    for lam in lambdas:
        lab_tr = R.best_model_labels(c.Y[c.tr], c.C[c.tr], lam)
        lab_va = R.best_model_labels(c.Y[c.va], c.C[c.va], lam)
        dpts, spts = [], []
        for s, sm in zip(SEEDS, score_models):
            ch = R.fit_direct_router(E[c.tr], lab_tr, E[c.va], lab_va, len(c.d.models), seed=s)
            q, cost = M.evaluate_choice(ch(E[c.te]), c.Y[c.te], c.C[c.te]); dpts.append((cost, q))
            a = M.decide(sm(E[c.te]), c.Ch[c.te], lam)
            q, cost = M.evaluate_choice(a, c.Y[c.te], c.C[c.te]); spts.append((cost, q))
        res["direct"][str(lam)] = np.array(dpts).mean(0).tolist() + np.array(dpts).std(0).tolist()
        res["score"][str(lam)] = np.array(spts).mean(0).tolist() + np.array(spts).std(0).tolist()
        print("direct", lam, res["direct"][str(lam)][:2], res["score"][str(lam)][:2], flush=True)
    for key in ("direct", "score"):
        pts = np.array([v[:2] for v in res[key].values()])
        res[key + "_aiq"] = M.aiq(pts, c.lo, c.hi, c.cheap)
    save("direct", res)


def exp_lodo(c):
    """Leave one task family out of training; test only on that family."""
    E = c.X("minilm")
    res = {}
    for fam in FAMILIES:
        tr = c.tr[c.d.family[c.tr] != fam]; va = c.va[c.d.family[c.va] != fam]
        te = c.te[c.d.family[c.te] == fam]
        Y, C = c.Y[te], c.C[te]
        sp = M.single_model_points(Y, C)
        cheap, best = sp[np.argmin(sp[:, 0])], sp[c.reference_model(te)]
        r = {"n_test": int(len(te)), "reference_model": c.d.models[c.reference_model(te)],
             "zero_router_aiq": M.aiq(sp, cheap[0], best[0]),
             "oracle_aiq": M.aiq(M.oracle_curve(Y, C), cheap[0], best[0], cheap)}
        r["global_prior"] = c.summary(R.global_prior(c.Y[tr])(len(te)), te)
        r["knn"] = c.summary(R.knn_predict(E[tr], c.Y[tr], E[te], 50), te)
        r["mlp_heldout"] = agg([c.summary(c.fit_mlp("minilm", s, tr, va)(E[te]), te) for s in SEEDS])
        r["mlp_seen"] = agg([c.summary(c.fit_mlp("minilm", s)(E[te]), te) for s in SEEDS])
        res[fam] = r
        print("lodo", fam, {k: round(v["aiq"], 4) for k, v in r.items() if isinstance(v, dict)}, flush=True)
    save("lodo", res)


def exp_size(c, fracs=(0.02, 0.05, 0.1, 0.25, 0.5, 1.0)):
    rng = np.random.default_rng(0)
    perm = rng.permutation(c.tr)
    res = {}
    for f in fracs:
        rows = perm[: int(round(f * len(perm)))]
        runs = [c.summary(c.fit_mlp("minilm", s, rows)(c.X("minilm")[c.te])) for s in SEEDS]
        E = c.X("minilm")
        knn = c.summary(R.knn_predict(E[rows], c.Y[rows], E[c.te], min(50, len(rows))))
        task = c.summary(R.task_prior(c.Y[rows], c.d.family[rows], c.d.family[c.te]))
        res[str(f)] = {"n": int(len(rows)), "mlp": agg(runs), "knn": knn, "task_prior": task}
        print("size", f, round(res[str(f)]["mlp"]["aiq"], 4), round(knn["aiq"], 4), round(task["aiq"], 4), flush=True)
    save("size", res)


def exp_calib(c):
    E = c.X("minilm")
    preds = {"mlp": c.fit_mlp("minilm", 0)(E[c.te]), "linear": c.fit_mlp("minilm", 0, hidden=())(E[c.te]),
             "knn": R.knn_predict(E[c.tr], c.Y[c.tr], E[c.te], 50),
             "task_prior": R.task_prior(c.Y[c.tr], c.d.family[c.tr], c.d.family[c.te])}
    Y = c.Y[c.te]
    res = {}
    edges = np.linspace(0, 1, 11)
    for name, P in preds.items():
        k = np.clip(np.digitize(P.ravel(), edges) - 1, 0, 9)
        rel = [(float(P.ravel()[k == b].mean()), float(Y.ravel()[k == b].mean()), int((k == b).sum()))
               for b in range(10) if (k == b).any()]
        # how well does P rank models within a prompt? fraction of prompts where the predicted best
        # model is truly among the best-scoring models
        hit = float(np.mean(Y[np.arange(len(Y)), P.argmax(1)] >= Y.max(1) - 1e-9))
        res[name] = {"ece": M.ece(P, Y), "reliability": rel, "top1_is_best": hit,
                     "mse": float(((P - Y) ** 2).mean())}
    save("calib", res)


def exp_failure(c):
    """Operating point: lambda chosen on validation so that the router's average cost is about 25% of
    the best single model's cost. Classify every test decision."""
    E = c.X("minilm")
    f = c.fit_mlp("minilm", 0)
    Pv, Pt = f(E[c.va]), f(E[c.te])
    sp_v = M.single_model_points(c.Y[c.va], c.C[c.va]); target = 0.25 * sp_v[np.argmax(sp_v[:, 1]), 0]
    costs = [M.evaluate_choice(M.decide(Pv, c.Ch[c.va], l), c.Y[c.va], c.C[c.va])[1] for l in M.LAMBDAS]
    lam = float(M.LAMBDAS[int(np.argmin([abs(x - target) for x in costs]))])
    Y, C = c.Y[c.te], c.C[c.te]
    a = M.decide(Pt, c.Ch[c.te], lam)
    r = np.arange(len(a))
    got, best = Y[r, a], Y.max(1)
    cheaper_also_best = np.array([any(Y[n, m] >= best[n] - 1e-9 and C[n, m] < C[n, a[n]] for m in range(Y.shape[1]))
                                  for n in r])
    better = Y > got[:, None] + 1e-9
    pricier_better = (better & (C > C[r, a][:, None])).any(1)
    cat = np.full(len(a), "correct", dtype=object)
    cat[(got >= best - 1e-9) & cheaper_also_best] = "over-routed"      # right answer, but a cheaper model also had it
    cat[(got < best - 1e-9) & pricier_better] = "under-routed"         # a more expensive model would have done better
    cat[(got < best - 1e-9) & ~pricier_better] = "mis-routed"          # only cheaper models did better
    cat[best < 0.5] = "unsolvable"                                     # no model reaches a passing score
    fams = c.d.family[c.te]
    i_best_single = c.i_ref                               # validation-chosen reference model
    out = {"lambda": lam, "target_cost": float(target), "test_cost": float(C[r, a].mean()),
           "test_quality": float(got.mean()), "best_single_quality": float(Y[:, i_best_single].mean()),
           "best_single_model": c.d.models[i_best_single], "best_single_cost": float(C[:, i_best_single].mean()),
           "oracle_quality": float(best.mean()),
           "categories": {k: int((cat == k).sum()) for k in np.unique(cat)},
           "model_share": {m: float((a == i).mean()) for i, m in enumerate(c.d.models)},
           "per_family": {}}
    for fam in FAMILIES:
        s = fams == fam
        out["per_family"][fam] = {"n": int(s.sum()), "router": float(got[s].mean()),
                                  "best_single": float(Y[s, i_best_single].mean()), "oracle": float(best[s].mean()),
                                  "router_cost": float(C[r, a][s].mean()), "best_single_cost": float(C[s, i_best_single].mean()),
                                  "under_routed": float((cat[s] == "under-routed").mean()),
                                  "over_routed": float((cat[s] == "over-routed").mean()),
                                  "model_share": {m: float((a[s] == i).mean()) for i, m in enumerate(c.d.models)}}
    # examples of the largest under-routing losses
    loss = best - got
    ex = []
    prompts = c.d.df["prompt"].to_numpy()[c.te]
    for n in np.argsort(-loss)[:40]:
        if cat[n] == "under-routed":
            ex.append({"family": fams[n], "prompt": prompts[n][:300], "chosen": c.d.models[a[n]],
                       "chosen_score": float(got[n]), "best_models": [c.d.models[m] for m in np.where(Y[n] >= best[n] - 1e-9)[0]],
                       "predicted": dict(zip(c.d.models, np.round(Pt[n], 3).tolist()))})
        if len(ex) >= 8:
            break
    out["examples_under_routed"] = ex
    save("failure", out)


def exp_direct_variants(c, lambdas=(0.0, 0.2, 1.6)):
    """Is the direct classifier's collapse caused by tie-breaking or class imbalance?"""
    E = c.X("minilm")
    res = {"label_share": {}, "variants": {}}
    for lam in lambdas:
        for ties in ("cheap", "strong"):
            lab_tr = R.best_model_labels(c.Y[c.tr], c.C[c.tr], lam, ties)
            lab_va = R.best_model_labels(c.Y[c.va], c.C[c.va], lam, ties)
            res["label_share"][f"{lam}|{ties}"] = (np.bincount(lab_tr, minlength=len(c.d.models)) / len(lab_tr)).tolist()
            for balanced in (False, True):
                pts = []
                for s in SEEDS:
                    ch = R.fit_direct_router(E[c.tr], lab_tr, E[c.va], lab_va, len(c.d.models), seed=s, balanced=balanced)
                    q, cost = M.evaluate_choice(ch(E[c.te]), c.Y[c.te], c.C[c.te]); pts.append((cost, q))
                key = f"{lam}|{ties}|{'balanced' if balanced else 'plain'}"
                res["variants"][key] = np.array(pts).mean(0).tolist() + np.array(pts).std(0).tolist()
                print("direct variant", key, np.round(res["variants"][key][:2], 4), flush=True)
    save("direct_variants", res)


EXPS = {"direct_variants": exp_direct_variants, "main": exp_main, "features": exp_features, "encoders": exp_encoders, "arch": exp_arch, "direct": exp_direct,
        "lodo": exp_lodo, "size": exp_size, "calib": exp_calib, "failure": exp_failure}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["all"])
    a = ap.parse_args()
    names = list(EXPS) if a.exp == ["all"] else a.exp
    c = Ctx()
    for n in names:
        t = time.time()
        EXPS[n](c)
        print(f"== {n} done in {time.time() - t:.0f}s", flush=True)
