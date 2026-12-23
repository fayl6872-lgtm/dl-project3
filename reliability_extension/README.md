# Reliability under task shift

[Project](../README.md) · [Results and Figure 7](../docs/RESULTS.md) · [Aggregation](../reliability_checks/README.md)

This independent experiment asks whether a router can detect a held-out task family and fall back to a simple policy. It uses nine open-weight models from SPROUT, its own splits and compute-based costs. The main study uses a different router and utility measure.

## What the saved runs show

At a 10% validation flag rate, replace the ensemble's predicted quality for flagged prompts with per-model mean training scores. The table averages the six folds equally. AIQ is the normalized area under the quality–cost frontier over the evaluation budget range.

| Policy | Held-out family | Other five families |
|---|---:|---:|
| Three-seed ensemble | 0.673 | 0.780 |
| Distance fallback | 0.706 | 0.777 |
| Global prior everywhere | 0.711 | 0.739 |

Distance fallback gained 0.034 over the ensemble using unrounded fold values. The gain was 0.011 without MuSR and 0.009 when weighting all six families by prompt count. On MuSR the mean of three single-seed MLPs scored 0.500 with that family held out and 0.573 with it in training, below the 0.642 prior in both cases. The held-out ensemble scored 0.496. Unfamiliarity alone cannot explain the difference.

### Protocol and limits

- [Preparation](src/prepare_data.py) removes validation and test prompts that exactly match training prompts. The resulting train, validation and test sizes are 30,968, 6,587 and 6,590.
- [Routing](src/routers.py) uses frozen MiniLM features and two hidden layers of 256 units. [The evaluation driver](src/run_experiments.py) uses seeds 0, 1 and 2. [Fallback](src/extra_experiments.py) compares mean cosine similarity to ten neighbors against seed disagreement at 5%, 10% and 20% thresholds. The timing of the decision to highlight 10% is unconfirmed.
- [Cost estimation](src/common.py) uses active parameters times token counts. Both normalization and mean output lengths include all training families, including the held-out one. The [AIQ](src/metrics.py) upper budget uses the mean test cost of the best model on the evaluated families' validation rows. This limits claims about previously unseen tasks.
- A prior-only check replaced output-length means while keeping the original normalization. The largest absolute AIQ change was about 0.00103. Effects on learned routing and fallback remain unknown. The aggregate-only command does not repeat this check.
- The available archive lacks held-out prompt-level predictions, flags and thresholds. The comparisons are descriptive. They do not establish significance.

## Compute savings

Section 6 also reports an ordinary test-split comparison. The validation-selected reference is Llama-3.3-70B, with test quality 0.805695. For each seed, the [evaluation driver](src/run_experiments.py) estimates the lowest cost that reaches this quality by [interpolating the test frontier](src/metrics.py). Compute cost is a normalized proxy based on active parameters and token counts.

| Router | Key in [main.json](results/main.json) | Mean cost to match the reference | Mean saving |
|---|---|---:|---:|
| MiniLM with length features | `mlp_len` | 0.096482 | 48.03% |
| MiniLM only | `mlp` | 0.100002 | 46.13% |

The reference cost is 0.185651. Each saving averages three individual seed estimates. The held-out fallback study instead averages predictions before routing. These savings describe the test frontier and do not guarantee a fixed operating point or a reduction in billed dollars.

Run this separate offline check from the repository root with Python 3. It verifies the arithmetic using saved means. The file retains only the first seed's curve, so it cannot reconstruct all three frontiers.

```bash
python3 - <<'CHECK'
import json, math
from pathlib import Path
data = json.loads(Path("reliability_extension/results/main.json").read_text())
cost, quality = data["reference_point"]
for name, expected in [("mlp_len", 48), ("mlp", 46)]:
    run = data[name]
    saving = 1 - run["cost_to_best"] / cost
    assert run["seeds"] == 3 and math.isclose(saving, run["cost_saving"], abs_tol=1e-12)
    assert round(100 * saving) == expected
    print(f"{name} at quality {quality:.6f} saves {saving:.2%}")
CHECK
```

## Inspect or rebuild

Use `python reproduce.py` from the project root for the saved [fallback](results/fallback.json) and [leave-one-family-out](results/lodo.json) aggregates. The release uses JSON `null` for undefined cost-to-target and saving fields, including undefined standard deviations. The original writers use Python `NaN` for those missing values. Finite values are unchanged.

For a separate rebuild, review [input terms](../docs/DATA.md) and start at the repository root in a new shell. The following setup copies just the implementation and tests to a private working directory. The download uses the revision identified by the original download metadata.

```bash
work=$(mktemp -d)
cp -R reliability_extension/src reliability_extension/tests reliability_extension/requirements.txt "$work/"
cd "$work"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('CARROT-LLM-Routing/SPROUT', repo_type='dataset', revision='d54e3cda2189ca1ed13a877a44ed34736c4b6920', local_dir='data_raw/sprout')"
python src/prepare_data.py --raw data_raw/sprout/data --out data
```

The embedding step requires an NVIDIA GPU with CUDA-enabled PyTorch. It uses FP16 and a 256-token limit. The documented embedding device was an RTX 4090. Exact embedding software versions are unavailable. Router training runs on CPU.

```bash
python src/embed.py --encoders minilm
python src/run_experiments.py --exp lodo
python src/run_experiments.py --exp main
python src/extra_experiments.py --exp fallback
```

Run these commands in order. The `lodo` run creates the results directory. The `main` run writes `results/main.json` and **private** row-level predictions in `results/test_predictions.npz`. Keep the predictions local. The `fallback` run produces the detector comparisons. Avoid the general `--exp all` mode. Other experiments require additional encoders and can write case text or row-level predictions. The test suite runs with `python -m pytest -q tests` and includes miniature model fits. Five tests require prepared inputs. Never publish the run directory.
