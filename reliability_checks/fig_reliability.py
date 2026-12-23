"""Draw the report's Figure 7 from the output of verify_reliability.py. No number is typed in here.
usage: python fig_reliability.py   (reads reliability_numbers.json in this folder and writes the figure here)"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
d = json.loads((HERE / "reliability_numbers.json").read_text())
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GREEN, PURPLE = "#257de0", "#f47230", "#00b894", "#6a4ce2"
plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
                     "axes.titlesize": 8, "axes.titlelocation": "left", "axes.titleweight": "bold", "legend.frameon": False, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "axes.axisbelow": True})
NAME = {"openhermes": "OpenHermes", "mmlu-pro": "MMLU-Pro", "math": "MATH", "ragbench": "RAGBench", "musr": "MuSR", "gpqa": "GPQA"}
rows = [("Mean, by prompts", d["prompt_weighted"]), ("Mean, equal weight", {k: v["unseen"] for k, v in d["mean"].items()})]
rows += [(f"{NAME[f]} ({v['n']:,})", v) for f, v in sorted(d["families"].items(), key=lambda t: -t[1]["n"])]
series = [("fixed_mix", "Fixed-model mix (hindsight)", INK2, "D"), ("global_prior", "Global prior everywhere", GREEN, "s"),
          ("ensemble", "Router, no fallback", BLUE, "o"), ("fallback_novelty_p10", "Distance fallback, 10%", ORANGE, "o")]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.35), gridspec_kw={"width_ratios": [1.45, 1]})
for i, (_, v) in enumerate(rows):
    y = len(rows) - 1 - i
    a.plot([v["ensemble"], v["fallback_novelty_p10"]], [y, y], color=ORANGE, lw=1.2, alpha=.5, zorder=2)
    for k, lab, c, m in series:
        hollow = k in ("fixed_mix", "global_prior")          # references are outlines on top, so that equal values stay visible
        a.scatter(v[k], y, s=dict(D=22, s=46).get(m, 15), facecolor="none" if hollow else c, edgecolor=c, linewidth=1.2, marker=m,
                  label=lab if i == 0 else None, zorder=4 if hollow else 3)
a.axhline(len(rows) - 2.5, color=AXIS, lw=.7)
a.set_yticks(range(len(rows))[::-1], [r[0] for r in rows]); a.tick_params(axis="y", length=0)
a.set_xlabel("AIQ on the unseen family"); a.set_title("a  Unseen families"); a.grid(axis="x", color=GRID, lw=.6)
M = d["mean"]
for sig, c, m, lab in (("novelty", ORANGE, "o", "Distance fallback"), ("disagreement", PURPLE, "^", "Disagreement fallback")):
    p = [M[f"fallback_{sig}_p{q}"] for q in (5, 10, 20)]
    b.plot([x["seen"] for x in p], [x["unseen"] for x in p], color=c, marker=m, ms=4, lw=1.2, label=lab)
    if sig == "novelty":
        for x, q in zip(p, (5, 10, 20)):
            b.annotate(f"{q}%", (x["seen"], x["unseen"]), xytext=(5, 1) if q < 20 else (-2, 5), textcoords="offset points", fontsize=6.3, color=INK2)
b.scatter(M["ensemble"]["seen"], M["ensemble"]["unseen"], color=BLUE, s=24, zorder=4)
b.annotate("No fallback", (M["ensemble"]["seen"], M["ensemble"]["unseen"]), xytext=(-6, 6), textcoords="offset points", fontsize=6.5, color=INK2)
b.scatter(M["global_prior"]["seen"], M["global_prior"]["unseen"], color=GREEN, marker="s", s=24, zorder=4)
b.annotate("Global prior", (M["global_prior"]["seen"], M["global_prior"]["unseen"]), xytext=(6, -2), textcoords="offset points", fontsize=6.5, color=INK2)
b.set_xlim(.735, .793); b.set_ylim(.663, .716)
b.set_xlabel("Mean AIQ, seen families"); b.set_ylabel("Mean AIQ, unseen family"); b.set_title("b  Trade-off"); b.grid(color=GRID, lw=.6)
b.legend(loc="center left", fontsize=6.3)
h, l = a.get_legend_handles_labels()
fig.tight_layout(w_pad=1.5); fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(.5, .02), handletextpad=.2, columnspacing=1.2)
for e in ("pdf", "png"):
    fig.savefig(HERE / f"fig12_reliability.{e}", bbox_inches="tight", dpi=200)
