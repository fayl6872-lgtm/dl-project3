#!/usr/bin/env bash
# Post-hoc analyses. Usage: posthoc/run.sh AUDIT_DATA_DIR. About 1 minute; trains no router.
# Prints which parts were recomputed now and which numbers come from saved output.
set -euo pipefail
cd "$(dirname "$0")/.."; export OMP_NUM_THREADS=1; mkdir -p posthoc/outputs; O=posthoc/outputs
python posthoc/reanalysis.py "$1" results $O > $O/reanalysis.log; echo "RECOMPUTED  reanalysis.py: retention, both orders, H3, noise simulation"
python posthoc/failure_utility.py "$1" results > /dev/null; echo "RECOMPUTED  failure_utility.py: utility loss by failure category"
missing=(); for n in sprout routerbench; do for f in data/$n/queries.parquet data/$n/outcomes.npz data/$n/meta.json cache/preds_$n.npz; do [ -f "$f" ] || missing+=("$f"); done; done
compgen -G "$HOME/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*/tokenizer.json" > /dev/null || missing+=("MiniLM tokenizer in the Hugging Face cache")
if [ ${#missing[@]} -eq 0 ]; then
  python posthoc/checks_repo.py . $O > $O/checks_repo.log; echo "RECOMPUTED  checks_repo.py: loss swaps, prompt clusters, token collisions, cleaning counts"
else
  echo "SAVED ONLY  checks_repo.py not run, missing: ${missing[*]}"
  echo "            Loss swaps, near-duplicate groups, token collisions and cleaning counts below come from the saved $O/checks_repo.json."
fi
if [ -f "$1/sprout_validation.npz" ] && [ -f "$1/routerbench_validation.npz" ] && [ -f "$O/near_duplicate_groups_sprout.csv.gz" ] && [ -f "$O/near_duplicate_groups_routerbench.csv.gz" ]; then
  python posthoc/offline_checks.py "$1" results $O > $O/offline_checks.log; echo "RECOMPUTED  offline_checks.py: direct p-values, lambda choice, difficulty slopes, clustered standard errors"
else echo "SAVED ONLY  offline_checks.py not run: needs *_validation.npz in $1 and near_duplicate_groups_*.csv.gz in $O (written by checks_repo.py)"; fi
python posthoc/make_tables.py
