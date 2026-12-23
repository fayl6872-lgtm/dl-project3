# Cost-aware LLM routing under task shift

**How much does a router gain by reading each prompt?** We trained lightweight models to choose an LLM before generation, then measured what happens when the router loses information about individual prompts or encounters a task family it never trained on.

[Reproduce the results](#quick-start) · [Report figures and supplementary plots](docs/RESULTS.md) · [Main study](main_study/README.md) · [Reliability extension](reliability_extension/README.md) · [Data sources](docs/DATA.md)

## What we found

A small MLP outperformed a fixed policy on both datasets. Averaging its quality and cost predictions within each benchmark preserved most of that gain. The result depends on the task mix and cost weights. For example, excluding GSM8K from RouterBench reduced the retained fraction to **38%**.

| Main evaluation | SPROUT | RouterBench |
|---|---:|---:|
| Candidate LLMs | 13 | 11 |
| Test prompts | 6,633 | 5,476 |
| MLP utility gain over the fixed policy | +0.0329 | +0.0345 |
| Gain after averaging predictions within benchmarks | +0.0245 | +0.0235 |
| Fraction retained | **74%** | **68%** |
| Gain with a family held out of training, averaged equally over families | −0.0003 | +0.0040 |

![Figure 3. Utility gain over the fixed router, split into benchmark-level, prompt quality and prompt cost components.](docs/figures/figure-03.png)

Selected candidate labels use [dataset-specific IDs](docs/DATA.md#candidate-labels) across plots and result files. The orange segment uses the true benchmark labels for a diagnostic. Its size measures how much performance survives averaging. It cannot establish what the network learned internally. The last row of the table uses a separate leave-one-family-out protocol and a refitted baseline. [See the comparison details](docs/RESULTS.md).

## Quick start

Use Python 3.12 from the repository root. The first two commands below create and activate a virtual environment on macOS or Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --output build/report
```

After installation the command works offline on CPU. It reads the saved aggregates, checks key numbers at the paper's precision, and writes two Markdown summaries, a reliability JSON and **nine figures** in PDF and PNG. It requires no model weights, API keys, benchmark downloads or training. Use `python reproduce.py` for a temporary check, or choose a new output directory to keep the files.

The other three plots require prepared datasets. The [figure index](docs/RESULTS.md) maps the eight report figures to their files and lists four supplementary plots. Generated filenames follow the repository index. Rebuilding the tables checks consistency across saved files. It cannot recover individual predictions, rerun a paired bootstrap or establish that a new training run will match.

## How the router works

1. **Encode the request.** Combine a frozen MiniLM embedding with 14 surface features. Fit preprocessing on training rows.
2. **Predict each model's outcome.** A multi-output network estimates quality. A separate model estimates cost. The [policy](main_study/routing/policy.py) selects the largest predicted quality minus the cost weight times predicted cost.
3. **Score the decision.** Look up the recorded outcome for the chosen model. Sweep 31 cost weights, compare against simple baselines, and inspect the [decomposition](main_study/routing/analysis.py) and [held-out families](main_study/scripts/04_shift.py).

The experiment uses existing model answers. It does not serve live LLM traffic. We found no reliable overall advantage over k-nearest neighbors after correction. On SPROUT, fine-tuning MiniLM with a different head changed utility by −0.0002 (95% interval −0.0023 to +0.0020).

## When should the router fall back?

An independent nine-model experiment measures quality across a compute budget using AIQ. A distance detector switches flagged prompts to a global prior based on training scores. At the 10% validation threshold, mean AIQ improved from **0.673 to 0.706** on held-out families and fell from **0.780 to 0.777** on seen families. Always using the prior scored **0.711** and **0.739**, respectively.

![Figure 7. Fallback has its largest gains on MuSR and MATH. The second panel shows the trade-off between seen and held-out families.](docs/figures/figure-05.png)

On the ordinary test split, the extension estimates **48% lower compute cost** with MiniLM and length features and **46%** with MiniLM alone at the reference quality. [Check the saved estimates](reliability_extension/README.md#compute-savings) separately from the held-out experiment.

The extension uses different models, splits and cost units. Its AIQ cannot be compared numerically with the main study's utility gains. Held-out families contribute to cost statistics. The impact on the learned router is unknown, and only aggregate held-out results survive. [Protocol and limitations](reliability_extension/README.md)

## Repository guide

| Location | Start here for |
|---|---|
| [`reproduce.py`](reproduce.py) | Offline checks and figure generation from frozen results |
| [`main_study/`](main_study/README.md) | Training, baselines, controls, tests, configs and both datasets' results |
| [`reliability_extension/`](reliability_extension/README.md) | Independent leave-one-family-out routing and fallback experiments |
| [`reliability_checks/`](reliability_checks/README.md) | Aggregation of six families and optional local checks of reference policies |
| [`docs/`](docs/RESULTS.md) | Figure gallery, table sources, statistical limits and data access |

For full runs, follow the separate study guides in a **fresh workspace**. They include training and can overwrite results. Keep local data, model responses, per-prompt exports and regenerated failure examples out of version control.

## Acknowledgment

We used AI coding assistance during development. The accompanying course report describes tool use and individual contributions.
