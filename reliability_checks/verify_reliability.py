"""Check the reliability numbers of the paper's Section 6 against the extension's saved files. Trains nothing and imports none of its code.

usage: python verify_reliability.py [--ext DIR] [--scores FILE] [--out FILE]

--ext     the reliability_extension folder (default: next to this folder)
--scores  per-prompt scores and token counts: data/routing.parquet, written by the extension's prepare_data.py.
          Default: that file inside --ext, if it exists. Without it, the first part below is skipped and the script says so.

Two levels of evidence:
  recomputed  global prior and hindsight fixed-model mix, from per-prompt scores and token counts
  aggregated  everything that involves a trained router: no per-prompt held-out predictions were saved
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--ext", type=Path, default=HERE.parent / "reliability_extension")
ap.add_argument("--scores", type=Path)
ap.add_argument("--out", type=Path, default=HERE / "reliability_numbers.json")
args = ap.parse_args()
if args.scores and not args.scores.exists():
    ap.error(f"no such file: {args.scores}")
table = args.scores or args.ext / "data/routing.parquet"
read = lambda p: json.loads((args.ext / p).read_text())
fb, lo = read("results/fallback.json"), read("results/lodo.json")
LAM = np.r_[0, np.logspace(-3, 2, 61)]


def hull_area(points, lo_c, hi_c, grid=400):
    h = []
    for p in sorted(points):
        if h and p[1] <= h[-1][1]:
            continue
        while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) >= (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]):
            h.pop()
        h.append(p)
    h, x = np.array(h), np.linspace(lo_c, hi_c, grid)
    return np.trapezoid(np.interp(x, h[:, 0], h[:, 1]), x) / (hi_c - lo_c)


def recompute():
    """Compare the two reference policies with their saved values. Returns mismatches and the leak check per family."""
    import pandas as pd
    df, meta = pd.read_parquet(table), read("data/meta.json")
    models, size = meta["models"], np.array(meta["params_b"])
    block = lambda p: np.stack([df[f"{p}__{m}"].to_numpy(float) for m in models], 1)
    Y, tin, tout = block("score"), block("tin"), block("tout")
    split, fam = df["split"].to_numpy(), df["family"].to_numpy()
    train, val, test = (split == s for s in ("train", "val", "test"))
    raw = size * (tin + tout)
    scale = raw[train].mean(0).max()
    cost, cost_hat = raw / scale, size * (tin + tout[train].mean(0)) / scale
    n_bad, shift = 0, {}
    print("RECOMPUTED FROM PER-PROMPT SCORES (saved -> recomputed)")
    for f in fb:
        te = test & (fam == f)
        y, c, ch, r = Y[te], cost[te], cost_hat[te], np.arange(te.sum())
        single = list(zip(c.mean(0), y.mean(0)))
        cheap = min(single)
        ref = c.mean(0)[Y[val & (fam == f)].mean(0).argmax()]
        prior = Y[train & (fam != f)].mean(0)
        area = lambda k: hull_area([(c[r, a].mean(), y[r, a].mean()) for a in ((prior - l * k).argmax(1) for l in LAM)] + [cheap], cheap[0], ref)
        new = dict(global_prior=area(ch), fixed_mix=hull_area(single, cheap[0], ref))
        old = dict(global_prior=fb[f]["global_prior"]["out"]["aiq"], fixed_mix=lo[f]["zero_router_aiq"])
        ok = all(abs(new[k] - old[k]) < 5e-4 for k in new) and len(r) == fb[f]["n_out"]
        n_bad += not ok
        # Leak check: only the mean output lengths are replaced; the cost scale stays the original one.
        shift[f] = area(size * (tin[te] + tout[train & (fam != f)].mean(0)) / scale) - new["global_prior"]
        print(f"  {f:11s} n={len(r):5d}  prior {old['global_prior']:.4f} -> {new['global_prior']:.4f}   fixed mix {old['fixed_mix']:.4f} -> {new['fixed_mix']:.4f}"
              f"  {'ok' if ok else 'MISMATCH'}   prior without the leak {shift[f]:+.9f}")
    print(f"  Largest change of the global prior's AIQ: {max(map(abs, shift.values())):.9f}. This covers the global prior only, with the original cost scale.\n"
          "  The effect of the leak on the learned router and on the fallback is unknown.")
    return n_bad, shift


n_bad, shift = 0, None
if table.exists():
    n_bad, shift = recompute()
else:
    print(f"SKIPPED: {table} not found, so the global prior and the fixed mix are read from saved results, not recomputed.")
F = list(fb)
KEYS = ["ensemble"] + [f"fallback_{s}_p{p}" for s in ("novelty", "disagreement") for p in (5, 10, 20)] + ["global_prior"]
out = {"families": {}, "mean": {}, "prompt_weighted": {}, "global_prior_change_without_leak": shift}
for f in F:
    v = fb[f]
    out["families"][f] = dict(n=v["n_out"], auroc_novelty=v["auroc_novelty"], auroc_disagreement=v["auroc_disagreement"], flag_out_p10=v["fallback_novelty_p10"]["flag_rate_out"],
                              ece_unseen=v["ensemble"]["out"]["ece"], ece_seen=v["ensemble"]["in"]["ece"], fixed_mix=lo[f]["zero_router_aiq"],
                              single_seed_mean_held_out=lo[f]["mlp_heldout"]["aiq"], single_seed_mean_seen=lo[f]["mlp_seen"]["aiq"], **{k: v[k]["out"]["aiq"] for k in KEYS})
w = np.array([fb[f]["n_out"] for f in F])
get = lambda k, side="out": np.array([fb[f][k][side]["aiq"] for f in F])
print("\nAGGREGATED FROM SAVED JSON (cannot be recomputed; router rows score one three-seed ensemble)\n  policy                      unseen, equal  unseen, by prompt  seen, equal")
for k in KEYS:
    u, s = get(k), get(k, "in")
    out["mean"][k], out["prompt_weighted"][k] = dict(unseen=u.mean(), seen=s.mean()), u @ w / w.sum()
    print(f"  {k:26s} {u.mean():12.4f} {u @ w / w.sum():17.4f} {s.mean():13.4f}")
z = np.array([lo[f]["zero_router_aiq"] for f in F])
out["mean"]["fixed_mix"], out["prompt_weighted"]["fixed_mix"] = dict(unseen=z.mean()), z @ w / w.sum()
print(f"  {'fixed-model mix, hindsight':26s} {z.mean():12.4f} {z @ w / w.sum():17.4f}")
g, m = get("fallback_novelty_p10") - get("ensemble"), np.array(F) != "musr"
out["novelty_p10_gain"] = dict(zip(F, g)) | dict(mean=g.mean(), mean_without_musr=g[m].mean(), prompt_weighted=g @ w / w.sum(), prompt_weighted_without_musr=g[m] @ w[m] / w[m].sum(),
                                               fraction_of_gap_to_prior=g.mean() / (get("global_prior") - get("ensemble")).mean())
print("\nDistance fallback at p=10% minus no fallback")
for f, x in zip(F, g):
    print(f"  {f:11s} {x:+.6f}")
G = out["novelty_p10_gain"]
print(f"  six families, equal weight        {G['mean']:+.6f}\n  five without MuSR, equal weight   {G['mean_without_musr']:+.6f}\n  six families, by {w.sum():,} prompts   {G['prompt_weighted']:+.6f}"
      f"\n  five without MuSR, by {w[m].sum():,} prompts {G['prompt_weighted_without_musr']:+.6f}\n  fraction of the gap to the prior  {G['fraction_of_gap_to_prior']:.6f}")
E = {k: [out["families"][f][k] for f in F] for k in ("ece_seen", "ece_unseen", "auroc_novelty", "auroc_disagreement", "flag_out_p10")}
print("\nRanges over the six families")
for k, v in E.items():
    print(f"  {k:20s} {min(v):.9f} to {max(v):.9f}")
v = out["families"]["musr"]
print(f"\nMuSR: mean AIQ of three single-seed MLPs {v['single_seed_mean_held_out']:.4f} held out, {v['single_seed_mean_seen']:.4f} seen; one three-seed ensemble {v['ensemble']:.4f} held out; prior {v['global_prior']:.4f}")
args.out.write_text(json.dumps(out, indent=1, default=float))
print("\nmismatches:", n_bad if shift else "not checked")
sys.exit(bool(n_bad))
