"""Additional analyses for the report (run after run_experiments.py; CPU, ~10 min).

  python src/extra_experiments.py --exp all     # or: complementarity allocation latency fallback

complementarity  per-family x per-model scores, oracle gap, how often cheaper models suffice
allocation       which models the router calls as the cost penalty lambda changes
latency          router size and inference time (CPU); encoder throughput from logs/embed*.log
fallback         H4: confidence-aware fallback for prompts from task families unseen in training
"""
import argparse, json, re, time
from pathlib import Path

import numpy as np
import torch

import metrics as M
import routers as R
from common import FAMILIES
from run_experiments import SEEDS, Ctx, agg, save

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------- experiments
def exp_complementarity(c):
    te = c.te
    Y, C, fam = c.Y[te], c.C[te], c.d.family[te]
    models = c.d.models
    best = Y.max(1)
    is_best = Y >= best[:, None] - 1e-9
    order = np.argsort(C.mean(0))                                   # cheapest first
    cheapest_best = order[np.argmax(is_best[:, order], 1)]         # oracle's cheapest optimal model
    res = {"models": models, "families": FAMILIES, "score": {}, "oracle": {}, "n": {},
           "cheapest_optimal_share": {}}
    for f in FAMILIES + ["all"]:
        s = np.ones(len(te), bool) if f == "all" else fam == f
        res["score"][f] = Y[s].mean(0).tolist()
        res["oracle"][f] = float(best[s].mean())
        res["n"][f] = int(s.sum())
        res["cheapest_optimal_share"][f] = np.bincount(cheapest_best[s], minlength=len(models)).astype(float).tolist()
        res["cheapest_optimal_share"][f] = (np.array(res["cheapest_optimal_share"][f]) / s.sum()).tolist()
    small = [i for i, p in enumerate(c.d.params) if p <= 8.1]       # models up to 8B
    i70 = models.index("llama-3-1-70b")
    res["stats"] = {
        "frac_some_model_le8b_optimal": float(is_best[:, small].any(1).mean()),
        "frac_cheapest_model_optimal": float(is_best[:, order[0]].mean()),
        "frac_l31_70b_not_optimal_but_smaller_is": float((~is_best[:, i70] & is_best[:, small].any(1)).mean()),
        "frac_all_models_zero": float((Y.max(1) == 0).mean()),
        "frac_all_models_optimal": float(is_best.all(1).mean()),
        "mean_models_tied_best": float(is_best.sum(1).mean()),
        "frac_1b_beats_405b": float((Y[:, models.index("llama-3-2-1b")] > Y[:, models.index("llama-3-405b")]).mean()),
        "frac_405b_beats_1b": float((Y[:, models.index("llama-3-405b")] > Y[:, models.index("llama-3-2-1b")]).mean()),
        "frac_scores_binary": float(np.isin(np.round(Y, 6), [0, 1]).mean()),
    }
    print("complementarity", {k: round(v, 3) for k, v in res["stats"].items()}, flush=True)
    save("complementarity", res)


def exp_allocation(c):
    te = c.te
    Y, C, Ch = c.Y[te], c.C[te], c.Ch[te]
    X = c.X("minilm+len")
    shares, oshares = [], []
    for s in SEEDS:
        P = c.fit_mlp("minilm+len", s)(X[te])
        shares.append([np.bincount(M.decide(P, Ch, l), minlength=Y.shape[1]) / len(te) for l in M.LAMBDAS])
    pts = M.curve(P, Y, C, Ch)                                          # last seed, for the cost axis
    for l in M.LAMBDAS:
        oshares.append(np.bincount(np.argmax(Y - l * C, 1), minlength=Y.shape[1]) / len(te))
    sh = np.array(shares)
    res = {"lambdas": M.LAMBDAS.tolist(), "models": c.d.models, "params_b": c.d.params.tolist(),
           "router_share_mean": sh.mean(0).tolist(), "router_share_std": sh.std(0).tolist(),
           "router_cost": pts[:, 0].tolist(), "router_quality": pts[:, 1].tolist(),
           "oracle_share": np.array(oshares).tolist(),
           "oracle_curve": M.oracle_curve(Y, C).tolist()}
    save("allocation", res)
    print("allocation saved", flush=True)


def exp_latency(c):
    torch.set_num_threads(2)
    X = c.X("minilm+len")
    te = c.te
    f = c.fit_mlp("minilm+len", 0)
    E = c.X("minilm")
    res = {"hardware": "2-core cloud CPU (no GPU), PyTorch %s, %d threads" % (torch.__version__, torch.get_num_threads()),
           "router_params": {"linear (MiniLM)": 384 * 9 + 9,
                             "MLP 256x2 (MiniLM)": f.n_params - 5 * 256,
                             "MLP 256x2 (MiniLM+len)": f.n_params,
                             "kNN k=200 (stores train set)": f"{len(c.tr)} x 384 embeddings"}}

    def timeit(fn, reps):
        fn()                                                            # warm-up
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t) / reps

    one = X[te[:1]]
    batch = X[te[:1024]]
    res["mlp_ms_per_prompt_batch1"] = 1e3 * timeit(lambda: f(one), 2000)
    res["mlp_ms_per_prompt_batch1024"] = 1e3 * timeit(lambda: f(batch), 50) / 1024
    Etr, Ytr = E[c.tr], c.Y[c.tr]
    res["knn_ms_per_prompt_batch1"] = 1e3 * timeit(lambda: R.knn_predict(Etr, Ytr, E[te[:1]], 200), 200)
    res["knn_ms_per_prompt_batch1024"] = 1e3 * timeit(lambda: R.knn_predict(Etr, Ytr, E[te[:1024]], 200), 5) / 1024
    P = f(batch); Ch = c.Ch[te[:1024]]
    res["decision_ms_per_prompt_batch1024"] = 1e3 * timeit(lambda: M.decide(P, Ch, 0.5), 2000) / 1024
    # encoder throughput, measured on the GPU machine while embedding all 44,145 prompts (logs/embed*.log)
    enc = {}
    for log in sorted((ROOT / "logs").glob("embed*.log")):
        for name, n, sec in re.findall(r"^(\w+) \((\d+), \d+\) (\d+)s", log.read_text(errors="ignore"), re.M):
            enc[name] = {"prompts": int(n), "seconds_total": int(sec), "ms_per_prompt": 1e3 * int(sec) / int(n)}
    res["encoder_gpu"] = {"hardware": "NVIDIA RTX 4090, fp16, batches of 128 length-sorted prompts "
                                      "(wall time incl. tokenization)", "per_encoder": enc}
    # what the router saves: mean cost and the share of FLOPs of always calling the reference model
    print("latency", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
                      if k.endswith("1") or k.endswith("4")}, flush=True)
    save("latency", res)


def max_sim(E_train, E_query, k=10, batch=2048):
    """Mean cosine similarity of each query to its k nearest training prompts (embeddings are L2-normalised)."""
    Et = torch.as_tensor(E_train)
    out = []
    for i in range(0, len(E_query), batch):
        S = torch.as_tensor(E_query[i:i + batch]) @ Et.T
        out.append(S.topk(k, dim=1).values.mean(1).numpy())
    return np.concatenate(out)


def auroc(score_pos, score_neg):
    """Probability that a positive (unseen-family) prompt scores higher than a negative one."""
    s = np.concatenate([score_pos, score_neg]); y = np.r_[np.ones(len(score_pos)), np.zeros(len(score_neg))]
    r = s.argsort().argsort() + 1
    return float((r[y == 1].sum() - len(score_pos) * (len(score_pos) + 1) / 2) / (len(score_pos) * len(score_neg)))


def exp_fallback(c, pcts=(5, 10, 20)):
    """H4. Train without family F. At test time, flag a prompt as out-of-distribution when its
    novelty (low similarity to training prompts) or the disagreement of a 3-seed ensemble is above the
    (100-p)-th percentile on in-distribution validation prompts, and replace the router's prediction for
    flagged prompts with the global prior (average training scores). Evaluated on F's test prompts and,
    to measure the cost of false alarms, on the in-distribution test prompts."""
    E = c.X("minilm")
    res = {}
    for fam in FAMILIES:
        tr = c.tr[c.d.family[c.tr] != fam]; va = c.va[c.d.family[c.va] != fam]
        te_out = c.te[c.d.family[c.te] == fam]; te_in = c.te[c.d.family[c.te] != fam]
        fits = [c.fit_mlp("minilm", s, tr, va) for s in SEEDS]
        prior = R.global_prior(c.Y[tr])(1)[0]

        def ens(rows):
            Ps = np.stack([f(E[rows]) for f in fits])
            return Ps.mean(0), Ps.std(0).mean(1)
        Pv, dv = ens(va); Po, do = ens(te_out); Pi, di = ens(te_in)
        nov = {k: -max_sim(E[tr], E[rows]) for k, rows in (("va", va), ("out", te_out), ("in", te_in))}
        dis = {"va": dv, "out": do, "in": di}

        def summ(P, rows):
            r = c.summary(P, rows); r.pop("curve")
            r["ece"] = M.ece(P, c.Y[rows])
            return r
        r = {"n_out": int(len(te_out)),
             "auroc_novelty": auroc(nov["out"], nov["in"]), "auroc_disagreement": auroc(dis["out"], dis["in"]),
             "ensemble": {"out": summ(Po, te_out), "in": summ(Pi, te_in)},
             "global_prior": {"out": summ(np.tile(prior, (len(te_out), 1)), te_out),
                              "in": summ(np.tile(prior, (len(te_in), 1)), te_in)}}
        for sig, sc in (("novelty", nov), ("disagreement", dis)):
            for p in pcts:
                thr = np.percentile(sc["va"], 100 - p)
                fo, fi = sc["out"] > thr, sc["in"] > thr
                Pof = np.where(fo[:, None], prior, Po); Pif = np.where(fi[:, None], prior, Pi)
                r[f"fallback_{sig}_p{p}"] = {"flag_rate_out": float(fo.mean()), "flag_rate_in": float(fi.mean()),
                                             "out": summ(Pof, te_out), "in": summ(Pif, te_in)}
        res[fam] = r
        print("fallback", fam, "auroc nov %.3f dis %.3f" % (r["auroc_novelty"], r["auroc_disagreement"]),
              "aiq out: ens %.4f prior %.4f nov10 %.4f dis10 %.4f" % (
                  r["ensemble"]["out"]["aiq"], r["global_prior"]["out"]["aiq"],
                  r["fallback_novelty_p10"]["out"]["aiq"], r["fallback_disagreement_p10"]["out"]["aiq"]), flush=True)
    save("fallback", res)


EXPS = {"complementarity": exp_complementarity, "allocation": exp_allocation,
        "latency": exp_latency, "fallback": exp_fallback}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["all"])
    a = ap.parse_args()
    c = Ctx()
    for n in (list(EXPS) if a.exp == ["all"] else a.exp):
        t = time.time()
        EXPS[n](c)
        print(f"== {n} done in {time.time() - t:.0f}s", flush=True)
