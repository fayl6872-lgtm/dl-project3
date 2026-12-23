#!/usr/bin/env bash
# Full rerun from raw downloads: 2 to 4 hours on 4 CPU cores, most of it encoding. To check the saved numbers in under a
# minute instead, see "Quick check" in README.md.
# Not run by default: Qwen3 embeddings and encoder fine-tuning (need a GPU or Apple MPS; see README.md). Steps that read
# their outputs run only if those files exist. LATENCY=1 also times the router path.
set -euo pipefail
cd "$(dirname "$0")"; export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"; mkdir -p logs
stage() { echo "== $1"; shift; "$@"; }
if [ "${1:-all}" != "analysis" ]; then
  stage "data" python -m routing.data
  OMP_NUM_THREADS=4 stage "embeddings" python -m routing.encoder --encoders minilm --datasets sprout routerbench
  OMP_NUM_THREADS=4 stage "BGE embeddings" python -m routing.encoder --encoders bge --datasets sprout
  OMP_NUM_THREADS=4 stage "probe answers" python -m routing.probe
  stage "near duplicates" python scripts/00_near_duplicates.py
fi
[ -n "${RETUNE:-}" ] && stage "tuning" python scripts/01_tune.py          # otherwise use the committed configurations
stage "main comparison" python scripts/02_main.py
stage "cost predictions" python scripts/18_cost_exports.py
for d in sprout routerbench; do
  stage "controls $d" python scripts/03_controls.py $d size width loss
  stage "shift $d" python scripts/04_shift.py $d
  stage "sensitivity $d" python scripts/05_sensitivity.py $d
  stage "probe $d" python scripts/06_probe.py $d
done
stage "feature control" python scripts/03_controls.py sprout features
[ -f cache/routerbench_qwen.npy ] && stage "feature control, RouterBench" python scripts/03_controls.py routerbench features
stage "failures" python scripts/07_failures.py
[ -n "${LATENCY:-}" ] && stage "latency" python scripts/08_latency.py
stage "granularity" python scripts/09_granularity.py
stage "truncation" python scripts/11_truncation.py
stage "lambda range" python scripts/15_lambda_range.py
stage "siblings" python scripts/14_sibling_models.py
[ -d ft ] && stage "fine-tuned encoders" python scripts/13_finetune_eval.py
[ -d ft ] && stage "truncation counts, fine-tuning curves" python scripts/16_finetune_curves_truncation.py
stage "audit export" python scripts/17_export_audit_data.py audit_data
stage "post-hoc analyses" bash posthoc/run.sh audit_data
stage "summary" python scripts/12_summary.py
stage "figures" python scripts/10_figures.py
