# Main study · predicting quality and cost

[Project](../README.md) · [Paper results](../docs/RESULTS.md) · [Input revisions](../docs/DATA.md)

## Quick check

From the repository root, install its lightweight requirements and run `python reproduce.py`. That path uses the frozen aggregates only. The two [SPROUT](results/sprout/) and [RouterBench](results/routerbench/) directories contain the selected settings, validation trials and test summaries. The [post-hoc folder](posthoc/outputs/) adds uncertainty, sensitivity and attribution checks.

## Method and code map

| Stage | Entry point | Design |
|---|---|---|
| Prepare | [data.py](routing/data.py), [near duplicates](scripts/00_near_duplicates.py) | Normalize case and whitespace, keep the test copy of duplicates, flag near repeats separately. Cleaned sizes are 43,944 and 36,481 prompts. |
| Encode | [encoder.py](routing/encoder.py), [features.py](routing/features.py) | MiniLM, 256 tokens, plus 14 surface features. Training rows determine preprocessing. |
| Learn | [model.py](routing/model.py), [baselines.py](routing/baselines.py), [experiment.py](routing/experiment.py) | Compare multi-output BCE, centred and regret losses against fixed, length, lookup, kNN, logistic and cluster policies. |
| Select | [shared settings](configs/default.yaml), [tuning](scripts/01_tune.py) | Twelve validation trials per learned method. Use each dataset's `best_configs.json` for test runs. |
| Evaluate | [policy.py](routing/policy.py), [main comparison](scripts/02_main.py) | Mean realized quality minus λ times cost in USD per 1,000 queries. Use 31 log-spaced λ values from 0.001 to 1. Main seeds are 0–4. |
| Diagnose | [analysis.py](routing/analysis.py), [controls](scripts/03_controls.py), [shift](scripts/04_shift.py), [sensitivity](scripts/05_sensitivity.py), [probes](scripts/06_probe.py) | Split utility gain, compare capacity and features, leave out task families and charge for extra probes. |
| Report | [summaries](scripts/12_summary.py), [post-hoc tables](posthoc/make_tables.py), [plots](scripts/10_figures.py) | The root runner stages aggregate inputs in isolation and checks the expected outputs. |

The initial experiments used Linux, Python 3.13.18, four Xeon vCPUs and 15 GB RAM. Routers used float32 and one CPU thread each. Optional Qwen embeddings and fine-tuning ran on an Apple M4 Pro with 24 GB and Python 3.12.7. The [full requirements](requirements.txt) record main-run versions. Check wheel availability for your platform. The optional CPU timing uses a real encoder and random heads of matching size. It excludes the selected LLM.

## Full rebuild with training

Review [data access](../docs/DATA.md) first. Use a fresh, private directory. A full rebuild writes prompts, scores, failure cases, group identifiers and model outputs. Do not run it in the release checkout. Run this setup from the repository root in a new shell.

```bash
work=$(mktemp -d)
mkdir -p "$work/main_study/posthoc"
cp -R main_study/routing main_study/scripts main_study/tests main_study/configs "$work/main_study/"
cp main_study/requirements.txt main_study/run.sh "$work/main_study/"
cp main_study/posthoc/*.py main_study/posthoc/run.sh "$work/main_study/posthoc/"
for ds in sprout routerbench; do
    mkdir -p "$work/main_study/results/$ds"
    cp "main_study/results/$ds/best_configs.json" "$work/main_study/results/$ds/"
done
cd "$work/main_study"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The following command downloads data and encoders, fits routers, evaluates them and runs reporting. It uses the fixed settings. Keep `RETUNE` unset. Set `LATENCY=1` only for optional local timing.

```bash
unset RETUNE
bash run.sh
```

- `python -m routing.data` is the preparation stage alone. `bash run.sh analysis` assumes the data, embeddings, response features and near-duplicate flags already exist.
- Keep the default Hugging Face cache for the MiniLM tokenizer. [Post-hoc checks](posthoc/run.sh) also rely on local estimates of strategy costs, validation and test exports and cluster assignments. A skipped stage can leave a later table without inputs. Inspect stage messages and missing files before claiming a complete rebuild.
- `python scripts/audit_recompute.py audit_data` uses local prediction exports. It skips some comparisons without method-specific costs or fine-tuned predictions. These inputs are excluded from the release.
- `OMP_NUM_THREADS=1 python -m pytest -q tests` includes small synthetic fits. Data-dependent checks require both processed datasets.

## Optional encoder work

Use a fresh cache when moving from older label conventions. The SPROUT probe key S04 follows the [dataset ID mapping](../docs/DATA.md#candidate-labels).

The standard run does not compute Qwen embeddings or fine-tune MiniLM. For the historical MPS path, use a fresh cache with data in the same cleaned row order. The device scripts use macOS hardware queries and require MPS. Keep all chunks private. After the base run, these commands build the Qwen cache and rerun the two feature comparisons.

```bash
python scripts/check_qwen_dtype.py
python scripts/run_qwen_embed.py
python scripts/03_controls.py sprout features
python scripts/03_controls.py routerbench features
```

The encoder uses FP16, batch size 8 and a 512-token limit. The cache reference is optional metadata. It does not pin the loaded model. A missing cache can cause the feature comparison to omit an encoder.

For SPROUT fine-tuning, the base run must have created `cache/sprout_chat.npy` and the frozen predictions. [The fine-tuning script](scripts/finetune_encoder.py) supports MPS, CUDA and CPU. It uses AdamW, learning rate 5e−5, batch size 32 and five epochs. Run the commands only in the private workspace.

```bash
mkdir -p results/finetune_logs
for seed in 0 1 2; do
    python scripts/finetune_encoder.py --dataset sprout --encoder minilm --seed "$seed"
    cp "ft/sprout_minilm_s$seed.json" results/finetune_logs/
done
python scripts/13_finetune_eval.py
python scripts/16_finetune_curves_truncation.py
python scripts/12_summary.py
python scripts/10_figures.py
```

The [validation history](results/sprout/finetune_validation_curve.csv) records the selected second epoch in each run. The original pipeline saved predictions and histories without retaining final checkpoint weights. A new training run cannot recover the exact historical state. The comparison also changes the head and inputs.
