"""Experiment context, tuning and the registry of routing methods.

Stages (see scripts/): tune on validation -> freeze configs -> one evaluation on test.
"""
from __future__ import annotations

import json
import time
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import baselines as B
from . import data as D
from . import features as FT
from . import metrics as M
from . import policy as P
from .model import RouterConfig, train_router


class Context:
    """One dataset with features, cost predictions and reference policies fitted on `tr`."""

    def __init__(self, name, encoder=None, train_idx=None, use_embedding=True, use_surface=True,
                 outcomes=None, cost_alpha=None, cfg_path="configs/default.yaml"):
        self.cfg = yaml.safe_load(open(cfg_path))
        self.lams = P.lambda_grid(self.cfg)
        self.d = D.load(name)
        if outcomes is not None:  # sensitivity analyses may replace quality / cost / token matrices
            outcomes(self.d)
        self.Q, self.C, self.source = self.d.quality, self.d.cost, self.d.source
        self.tr = self.d.index("train") if train_idx is None else train_idx
        self.va, self.te = self.d.index("validation"), self.d.index("test")
        self.E = np.load(f"cache/{name}_{encoder or self.cfg['encoder']}.npy").astype(np.float32)
        sp = Path(f"cache/{name}_surface.npy")
        if not sp.exists():
            np.save(sp, FT.surface_features(self.d.queries["prompt"].tolist()))
        self.S = np.load(sp)
        self.X = FT.build(self.E if use_embedding else None, self.S if use_surface else None, self.tr)
        self.cost_alpha = cost_alpha or self.cfg.get("cost_alpha", {}).get(name, 1000.0)

    @property
    def prices(self):
        if self.d.in_tokens is None:
            return None
        return np.array(list(D.SPROUT_PRICES.values()))[getattr(self.d, "kept_models", slice(None))]

    def cost_model(self, alpha):
        return B.predict_cost(self.X, self.C, self.tr, alpha, self.d.in_tokens, self.d.out_tokens, self.prices)

    @cached_property
    def c_hat(self):
        return self.cost_model(self.cost_alpha)

    @cached_property
    def zero(self):
        return B.zero_router(self.Q, self.C, self.tr)

    def sweep(self, q, c, ix):
        return P.sweep(q[ix], c[ix], self.Q[ix], self.C[ix], self.lams)

    def utility(self, q, c, ix):
        return P.query_utility(self.sweep(q, c, ix), self.lams)

    def neural(self, params: dict, seed=0, x=None, tr=None, va=None):
        t = self.cfg["train"]
        rc = RouterConfig(seed=seed, max_epochs=t["max_epochs"], patience=t["patience"],
                          batch_size=t["batch_size"], **params)
        return train_router(self.X if x is None else x, self.Q, self.C, self.c_hat,
                            self.tr if tr is None else tr, self.va if va is None else va, self.lams, rc)


def sample_configs(method: str, n: int, seed: int = 7) -> list[dict]:
    """`n` random configurations; neural variants share the draws of their common parameters."""
    r = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        base = dict(lr=float(10 ** r.uniform(-3.5, -2.3)), weight_decay=float(10 ** r.uniform(-4, -.5)))
        net = dict(hidden=int(r.choice([64, 128, 256, 512])), dropout=float(r.choice([.1, .3, .5])))
        weight, tau = float(10 ** r.uniform(-1, 1)), float(r.choice([.03, .1, .3]))
        out.append({"logistic": {**base, "hidden": 0, "dropout": 0.0},
                    "mlp": {**base, **net},
                    "mlp_regret": {**base, **net, "alpha": weight, "tau": tau},
                    "mlp_centred": {**base, **net, "gamma": weight}}[method])
    return out


KNN_GRID = [10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 600, 800]
CLUSTER_GRID = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 600]
NEURAL = ["logistic", "mlp", "mlp_regret", "mlp_centred"]


def tune(ctx: Context, out: Path) -> dict:
    """Twelve validation trials for every learned method. Test rows are never touched."""
    rows, best = [], {}
    va, u0 = ctx.va, ctx.utility(*ctx.zero, ctx.va)
    for a in (10., 100., 1e3, 1e4):
        c = ctx.cost_model(a)
        rows.append(dict(method="cost_ridge", params=json.dumps(dict(alpha=a)),
                         val_gain=M.gain(ctx.utility(ctx.zero[0], c, va), u0),
                         cost_mae=float(np.abs(c[va] - ctx.C[va]).mean())))
    ctx.cost_alpha = json.loads(max(rows, key=lambda r: r["val_gain"])["params"])["alpha"]
    ctx.__dict__.pop("c_hat", None)
    best["cost_ridge"] = dict(alpha=ctx.cost_alpha)

    def trial(method, params, q, c):
        t0 = time.time()
        rows.append(dict(method=method, params=json.dumps(params), val_gain=M.gain(ctx.utility(q, c, va), u0)))
    for k in KNN_GRID:
        trial("knn", dict(k=k), B.knn(ctx.E, ctx.Q, ctx.tr, k), ctx.c_hat)
    for k in CLUSTER_GRID:
        trial("cluster", dict(k=k), *B.group_lookup(ctx.Q, ctx.C, ctx.tr, B.clusters(ctx.E, ctx.tr, k)))
    for m in NEURAL:
        for params in sample_configs(m, ctx.cfg["tune_trials"]):
            p, _, info = ctx.neural(params)
            trial(m, params, p, ctx.c_hat); rows[-1]["epochs"] = len(info["history"])
        print(m, max(r["val_gain"] for r in rows if r["method"] == m), flush=True)
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "tuning.csv", index=False)
    for m, g in df.groupby("method"):
        best[m] = json.loads(g.loc[g["val_gain"].idxmax(), "params"])
    (out / "best_configs.json").write_text(json.dumps(best, indent=1))
    return best


def fit_method(ctx: Context, method: str, best: dict, seed: int = 0):
    """Return (q_hat, c_hat, info) for any registered method."""
    z = ctx.zero
    if method == "zero": return *z, {}
    if method == "oracle": return ctx.Q, ctx.C, {}
    if method == "length": return *B.group_lookup(ctx.Q, ctx.C, ctx.tr, B.length_bins(ctx.S[:, 0], ctx.tr)), {}
    if method == "benchmark_lookup": return *B.group_lookup(ctx.Q, ctx.C, ctx.tr, ctx.source), {}
    if method == "cost_only": return z[0], ctx.c_hat, {}
    if method == "cluster":
        return *B.group_lookup(ctx.Q, ctx.C, ctx.tr, B.clusters(ctx.E, ctx.tr, best["cluster"]["k"], seed)), {}
    if method == "knn": return B.knn(ctx.E, ctx.Q, ctx.tr, best["knn"]["k"]), ctx.c_hat, {}
    p, net, info = ctx.neural(best[method], seed)
    return p, ctx.c_hat, info
