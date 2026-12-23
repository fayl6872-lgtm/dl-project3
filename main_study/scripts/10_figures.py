"""Draw the main study figures from aggregates and, where required, prepared data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from routing import metrics as M
from routing.data import load

R, F = Path("results"), Path("figures"); F.mkdir(exist_ok=True)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COL = dict(mlp="#257de0", benchmark_lookup="#f47230", knn="#00b894", logistic="#f2a600", mlp_regret="#6a4ce2", zero=INK2, oracle=INK)
NAME = dict(mlp="MLP router", benchmark_lookup="Benchmark lookup", knn="kNN", logistic="Logistic", mlp_regret="MLP + regret loss",
            mlp_centred="MLP + centred loss", cluster="Cluster lookup", length="Length rule", zero="Zero router", oracle="Oracle",
            cost_only="Cost prediction only", mlp_ensemble="MLP ensemble")
DS = dict(sprout="SPROUT", routerbench="RouterBench")
FAM = {"grade-school-math": "GSM8K", "hellaswag": "HellaSwag", "winogrande": "WinoGrande", "mmlu": "MMLU", "arc": "ARC", "mbpp": "MBPP", "mtbench": "MT-Bench", "other": "Other"}
BLUES = LinearSegmentedColormap.from_list("b", ["#f3f8fe", "#84b9f3", "#257de0", "#0e3d7e"])
plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
                     "xtick.major.width": .6, "ytick.major.width": .6, "axes.titlesize": 8, "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "legend.frameon": False, "legend.fontsize": 7, "pdf.fonttype": 42, "axes.axisbelow": True, "lines.linewidth": 1.6})


def save(fig, name):
    fig.savefig(F / f"{name}.pdf", bbox_inches="tight"); fig.savefig(F / f"{name}.png", dpi=200, bbox_inches="tight"); plt.close(fig); print(name)


def grid(ax, axis="y"): ax.grid(axis=axis, color=GRID, lw=.6)


def complementarity():
    d = load("sprout"); te = d.index("test"); fams = ["OpenHermes", "RAGBench", "MuSR", "MMLU-Pro", "MATH", "GPQA"]
    o = np.argsort(d.cost[te].mean(0)); H = np.array([d.quality[te][d.source[te] == f].mean(0)[o] for f in fams])
    H = np.vstack([H, d.quality[te].mean(0)[o]]); best = np.array([d.quality[te][d.source[te] == f].max(1).mean() for f in fams] + [d.quality[te].max(1).mean()])
    fig, ax = plt.subplots(figsize=(6.9, 2.5)); G = np.column_stack([H, best]); ax.imshow(G, cmap=BLUES, vmin=.1, vmax=1, aspect="auto")
    for i in range(G.shape[0]):
        for j in range(G.shape[1]):
            top = j < H.shape[1] and G[i, j] == H[i].max()
            ax.text(j, i, f"{G[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if G[i, j] > .58 else INK, fontweight="bold" if top else "normal")
            if top: ax.add_patch(plt.Rectangle((j - .47, i - .45), .94, .9, fill=False, ec="#f47230", lw=1.4, clip_on=False, zorder=5))
    ax.axvline(H.shape[1] - .5, color="white", lw=4); ax.axhline(len(fams) - .5, color="white", lw=4)
    ax.set_xticks(range(G.shape[1]), [f"{d.models[m]}\n${d.cost[te][:, m].mean():.2f}" for m in o] + ["Oracle"], rotation=40, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(G)), [f"{f} ({(d.source[te] == f).sum():,})" for f in fams] + ["All"]); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    save(fig, "fig1_complementarity")


def curves():
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.7))
    for ax, n in zip(axs, DS):
        c = pd.read_csv(R / n / "curves.csv").groupby(["method", "lam"])[["quality", "cost"]].mean().reset_index(); d = load(n); te = d.index("test")
        ax.scatter(d.cost[te].mean(0), d.quality[te].mean(0), s=14, color=AXIS, zorder=2)
        top = d.quality[te].mean(0).argmax(); ax.annotate(d.models[top].replace("-1106-preview", ""), (d.cost[te].mean(0)[top], d.quality[te].mean(0)[top]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=6.5, color=INK2)
        for m in ("oracle", "mlp", "knn", "benchmark_lookup", "zero"):
            # Mixing two points is linear in cost, so a hull edge is a curve on the log axis: draw it through many points.
            g = c[c.method == m]; h = M.upper_hull(*((d.cost[te].mean(0), d.quality[te].mean(0)) if m == "zero" else (g.cost, g.quality)))
            x = np.unique(np.r_[h[:, 0], np.geomspace(h[0, 0], h[-1, 0], 300)]); h = np.column_stack([x, np.interp(x, h[:, 0], h[:, 1])])
            ax.plot(h[:, 0], h[:, 1], color=COL[m], ls={"zero": "--", "oracle": ":"}.get(m, "-"), label="Fixed-model hull (test set)" if m == "zero" else NAME[m], zorder=4 if m == "mlp" else 3)
        ax.set_xscale("log"); ax.set_title(DS[n]); ax.set_xlabel("Mean cost (USD per 1,000 queries, log scale)"); grid(ax, "both"); ax.set_ylim(.6 if n == "sprout" else .5, 1)
    axs[0].set_ylabel("Mean quality on test"); h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(.5, -.09)); fig.tight_layout(); save(fig, "fig2_quality_cost")


def decomposition():
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.0), sharex=True, sharey=True); ms = ["mlp_regret", "mlp_centred", "mlp", "logistic", "knn"][::-1]
    parts = [("Benchmark level", "#f47230"), ("+ query-level quality (added first)", "#257de0"), ("+ query-level cost (added second)", "#00b894")]
    for ax, n in zip(axs, DS):
        g = pd.read_csv(R / n / "decomposition.csv").groupby("method").mean(numeric_only=True)
        for i, m in enumerate(ms):
            r = g.loc[m]; v = [r.q_bench_c_bench, r.q_query_c_bench - r.q_bench_c_bench, r.q_query_c_query - r.q_query_c_bench]; left = right = 0; note = ""
            for (lab, c), x in zip(parts, v):
                if x >= 0: ax.barh(i, x, left=left, color=c, height=.62, edgecolor="white", lw=1.2, label=lab if i == 0 else None)
                else:  # a negative part is drawn back from the running total, unfilled
                    ax.barh(i, x, left=left, facecolor="white", edgecolor=c, height=.62, lw=1, zorder=4)
                    note = f", cost part {x:+.4f}"
                left += x; right = max(right, left)
            ax.text(right + .0005, i, f"{r.q_query_c_query:.3f}  ({100 * v[0] / r.q_query_c_query:.0f}% retained{note})", va="center", fontsize=6.5, color=INK2)
        ax.set_yticks(range(len(ms)), [NAME[m] for m in ms]); ax.set_title(DS[n]); ax.set_xlabel("Utility gain over Zero router"); grid(ax, "x"); ax.set_xlim(0, .052)
    h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.55, -.13)); fig.tight_layout(); save(fig, "fig3_gain_decomposition")


def difficulty():
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 1.55), sharey=True)
    for ax, n in zip(axs, DS):
        r = pd.read_csv(R / n / "difficulty_split.csv").query("method == 'mlp'").mean(numeric_only=True)
        for i, (s, e) in enumerate([(r.share_model_specific, r.r2_model_specific), (r.share_common_difficulty, r.r2_common_difficulty), (r.share_between_benchmarks, None)]):
            ax.barh(i, s, color="#cce3fd", height=.62, label="Outcome variance" if i == 0 else None)
            if e is None: ax.text(s + .01, i, f"{100 * s:.0f}% of variance", va="center", fontsize=6.5, color=INK2); continue
            ax.barh(i, s * e, color="#257de0", height=.6, label="Explained by the MLP" if i == 0 else None)
            ax.text(s + .01, i, f"{100 * e:.0f}% explained", va="center", fontsize=6.5, color=INK2)
        ax.set_yticks([0, 1, 2], ["Model-specific", "Shared difficulty", "Between benchmarks"]); ax.set_xlim(0, 1.05); ax.set_title(DS[n]); ax.set_xlabel("Share of outcome variance"); grid(ax, "x")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(.55, -.17)); fig.tight_layout(); save(fig, "fig4_difficulty_vs_model_specific")


def controls():
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.3), gridspec_kw=dict(width_ratios=[1, 1, 1])); n = "sprout"
    ax = axs[0]; s = pd.read_csv(R / n / "control_size.csv"); s["n"] = s["n"].clip(upper=30702)
    for m in ("mlp", "knn", "logistic", "benchmark_lookup"):
        g = s[s.model == m].groupby("n")["gain"].agg(["mean", "std"]); ax.errorbar(g.index, g["mean"], g["std"], color=COL[m], marker="o", ms=3.5, capsize=2, elinewidth=.8, label=NAME[m])
    ax.axhline(0, color=INK2, lw=.8, ls="--"); ax.set_xscale("log"); ax.set_xlabel("Training prompts"); ax.set_ylabel("Utility gain over Zero"); ax.set_title("a  Training size"); ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(.45, -.34), ncol=2, columnspacing=.8); grid(ax)
    ax = axs[1]; f = pd.read_csv(R / n / "control_features.csv"); g = f[f.model.isin(["mlp", "logistic"])].groupby(["encoder", "emb", "surf", "model"])["gain"].agg(["mean", "std"])
    encs = [e for e in ("minilm", "bge", "qwen") if e in f.encoder.unique()]; en = dict(minilm="MiniLM", bge="BGE-small", qwen="Qwen3-0.6B")
    rows = [("Surface only", ("minilm", False, True)), ("MiniLM only", ("minilm", True, False))] + [(f"{en[e]} + surface", (e, True, True)) for e in encs]
    for i, (lab, k) in enumerate(rows):
        for m, dy in (("logistic", .14), ("mlp", -.14)): v = g.loc[(*k, m)]; ax.errorbar(v["mean"], i + dy, xerr=v["std"], fmt="o", ms=4.5, color=COL[m], elinewidth=.8, capsize=2, label=NAME[m] if i == 0 else None)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0); ax.set_xlabel("Utility gain over Zero"); ax.set_title("b  Quality-head inputs"); ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(.3, -.34), ncol=2); grid(ax, "x")
    ax = axs[2]; l = pd.read_csv(R / n / "control_loss.csv"); l = l[l.get("bce_weight", pd.Series(np.nan, l.index)).isna()]
    b = l[(l.alpha == 0) & (l.gamma == 0)].gain; ax.axhspan(b.mean() - b.std(), b.mean() + b.std(), color="#cce3fd", lw=0); ax.axhline(b.mean(), color=COL["mlp"], lw=1.2)
    for c, k, lab in (("alpha", "#6a4ce2", "Regret loss"), ("gamma", "#ee7fac", "Centred loss")):
        g = l[l[c] > 0].groupby(c)["gain"].agg(["mean", "std"]); ax.errorbar(g.index, g["mean"], g["std"], color=k, marker="o", ms=3.5, capsize=2, elinewidth=.8, label=lab)
    ax.set_xscale("log"); ax.set_xlabel("Weight of the added loss"); ax.set_title("c  Added losses"); ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(.5, -.34), ncol=2); grid(ax); fig.tight_layout(); save(fig, "fig5_controls")


def shift():
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.5))
    for ax, n in zip(axs, DS):
        g = pd.read_csv(R / n / "shift.csv").groupby(["family", "method"])["gain"].mean().unstack(); g = g.sort_values("mlp_in_dist"); N = pd.read_csv(R / n / "shift.csv").groupby("family").n.first().reindex(g.index); eq, wt = g.mean(), g.mul(N, axis=0).sum() / N.sum(); g.loc["Mean, equal weight"] = eq; g.loc["Mean, by prompts"] = wt
        for i, f in enumerate(g.index):
            ax.plot([g.loc[f, "mlp"], g.loc[f, "mlp_in_dist"]], [i, i], color=AXIS, lw=1.2, zorder=1)
        for m, c, mk, lab in (("mlp_in_dist", "#257de0", "o", "MLP, family in training"), ("mlp", "#f47230", "o", "MLP, family held out"), ("mlp_gated", "#00b894", "D", "Held out, distance-gated")):
            ax.scatter(g[m], range(len(g)), s=20 if mk == "o" else 13, color=c, marker=mk, label=lab, zorder=3, edgecolor="white", lw=.5)
        ax.axvline(0, color=INK2, lw=.8, ls="--"); ax.set_yticks(range(len(g)), [FAM.get(f, f) for f in g.index]); ax.set_title(DS[n]); ax.set_xlabel("Utility gain over Zero router"); grid(ax, "x")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.09)); fig.tight_layout(); save(fig, "fig6_leave_family_out")


def probe():
    names = [n for n in DS if (R / n / "probe_curves.csv").exists()]
    if not names: return
    fig, axs = plt.subplots(1, len(names), figsize=(3.45 * len(names), 2.6), squeeze=False); pal = ["#6a4ce2", "#00b894"]
    for ax, n in zip(axs[0], names):
        c = pd.read_csv(R / n / "probe_curves.csv").fillna({"probe": ""}); z = pd.read_csv(R / n / "curves.csv"); z = z[z.method == "zero"].groupby("lam")[["quality", "cost"]].mean()
        base = (z.quality - z.index * z.cost); from routing.probe import PROBES
        def line(k, v, col, lab, ls="-"):
            g = c[(c.probe == k) & (c.variant == v)].groupby(["seed", "lam"])[["quality", "cost"]].mean().reset_index(); g["g"] = g.quality - g.lam * g.cost - base.reindex(g.lam).to_numpy()
            s = g.groupby("lam")["g"].agg(["mean", "std"]); ax.plot(s.index, s["mean"], color=col, ls=ls, label=lab); ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], color=col, alpha=.15, lw=0)
        line("", "direct", "#257de0", "No probe (main MLP)")
        for k, col in zip([k for k in PROBES[n] if k in set(c.probe)], pal): line(k, "probe_full", col, f"Probe {PROBES[n][k][1]}")
        ax.axhline(0, color=INK2, lw=.8, ls="--"); ax.set_xscale("log"); ax.set_title(DS[n]); ax.set_xlabel(r"Cost sensitivity $\lambda$ (log scale)"); ax.legend(fontsize=6.3, loc="upper center", bbox_to_anchor=(.5, -.22), ncol=2); grid(ax)
    axs[0][0].set_ylabel("Utility gain over Zero,\nprobe cost included"); fig.tight_layout(); save(fig, "fig7_probe_then_route")


def allocation():
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.4), sharey=True); pal = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    for ax, n in zip(axs, DS):
        ms = load(n).models; g = pd.read_csv(R / n / "curves.csv").query("method == 'mlp'").groupby("lam")[ms].mean(); top = g.mean().nlargest(6).index.tolist()
        ax.stackplot(g.index, *[g[m] for m in top], 1 - g[top].sum(axis=1), colors=pal + [AXIS], labels=[m.replace("-1106-preview", "") for m in top] + ["All others"], edgecolor="white", lw=.8)
        ax.set_xscale("log"); ax.set_xlim(g.index.min(), g.index.max()); ax.set_ylim(0, 1); ax.set_title(DS[n]); ax.set_xlabel(r"Cost sensitivity $\lambda$ (log scale)"); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.42), ncol=3, fontsize=6.3)
    axs[0].set_ylabel("Share of test queries"); fig.tight_layout(); save(fig, "fig8_allocation")


def failures():
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.4)); cats = [("efficient", "#cce3fd", "Correct, no much cheaper option"), ("over_routing", "#f2a600", "Correct, but over-routed"), ("missed_opportunity", "#f47230", "Wrong, another model was right"), ("all_fail", INK2, "No model was right")]
    for ax, n in zip(axs, DS):
        d = pd.read_csv(R / n / "failures.csv").query("policy == 'mlp'"); g = d.pivot(index="family", columns="category", values="share"); N = d.groupby("family").denominator.first(); o = g.drop("ALL").sort_values("missed_opportunity").index.tolist() + ["ALL"]; left = np.zeros(len(o))
        for c, col, lab in cats:
            v = g.loc[o, c].to_numpy(); ax.barh(range(len(o)), v, left=left, color=col, edgecolor="white", lw=1.1, height=.68, label=lab)
            for i, x in enumerate(v):
                if x > .07: ax.text(left[i] + x / 2, i, f"{100 * x:.0f}", ha="center", va="center", fontsize=7, color="white" if c == "all_fail" else INK)
            left += v
        u = pd.read_csv(R / n / "failure_utility.csv").set_index("category"); y = len(o) + .35; left = 0
        for c, col, lab in cats:
            x = u.loc[c, "loss_share"]; ax.barh(y, x, left=left, color=col, edgecolor="white", lw=1.1, height=.68)
            if x > .07: ax.text(left + x / 2, y, f"{100 * x:.0f}", ha="center", va="center", fontsize=7, color=INK)
            left += x
        ax.set_yticks([*range(len(o)), y], [f"{'All' if f == 'ALL' else FAM.get(f, f)} ({N[f]:,})" for f in o] + ["All, by utility loss"]); ax.set_xlim(0, 1); ax.set_title(DS[n]); ax.set_xlabel("Share of prompts (top bar: of utility loss)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.09), fontsize=6.5); fig.tight_layout(); save(fig, "fig9_failures")


def calibration_and_learning():
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.2)); pal = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    c = pd.read_csv(R / "sprout/calibration.csv"); ax = axs[0]; ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
    for f, k in zip(["ALL", "MATH", "MMLU-Pro", "GPQA"], pal): g = c[c.family == f]; ax.plot(g.predicted, g.observed, marker="o", ms=3, color=k, label="All" if f == "ALL" else f, lw=1.2)
    ax.set_xlabel("Predicted score"); ax.set_ylabel("Observed mean score"); ax.set_title("a  Calibration (seed 0, 10 bins)"); ax.legend(fontsize=6.3); grid(ax, "both")
    L = json.loads((R / "sprout/training_logs.json").read_text())
    for ax, k, t in ((axs[1], "val_bce", "b  Validation BCE"), (axs[2], "val_utility", "c  Validation utility")):
        for m in ("logistic", "mlp", "mlp_regret"):
            for s in range(5): h = L[f"{m}_{s}"]["history"]; ax.plot([x["epoch"] + 1 for x in h], [x[k] for x in h], color=COL[m], lw=1, alpha=.7, label=NAME[m] if s == 0 else None)
        ax.set_xlabel("Epoch"); ax.set_title(t); grid(ax)
    axs[1].legend(fontsize=6.3); fig.tight_layout(); save(fig, "fig10_calibration_learning")


def granularity():
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
    for ax, n in zip(axs, DS):
        g = pd.read_csv(R / n / "granularity.csv").groupby("clusters_per_family")[["groups", "averaged_gain", "full_gain"]].mean()
        ax.axhline(g.full_gain.iloc[0], color="#257de0", lw=1.2); ax.plot(g.groups, g.averaged_gain, color="#f47230", marker="o", ms=3.5); ax.set_xscale("log"); ax.set_ylim(0, .041); ax.set_title(DS[n]); ax.set_xlabel("Number of groups"); grid(ax)
        if n == "sprout": ax.text(6, g.full_gain.iloc[0] + .001, "full MLP", fontsize=6.5, color=INK2); ax.text(9, .012, "predictions averaged\nwithin each group", fontsize=6.5, color=INK2)
    axs[0].set_ylabel("Utility gain over Zero"); fig.tight_layout(); save(fig, "fig11_granularity")


if __name__ == "__main__":
    for f in (complementarity, curves, decomposition, difficulty, controls, shift, probe, allocation, failures, calibration_and_learning, granularity):
        if len(sys.argv) > 1 and f.__name__ not in sys.argv[1:]: continue
        try: f()
        except FileNotFoundError as e: print("skipped", f.__name__, e)
