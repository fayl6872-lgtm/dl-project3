# Checking the reliability extension

The [root runner](../reproduce.py) invokes these scripts in a temporary directory and copies only the two approved summaries. It always uses the aggregate path.

| Mode | Inputs | What it checks |
|---|---|---|
| Aggregate | [fallback.json](../reliability_extension/results/fallback.json) and [lodo.json](../reliability_extension/results/lodo.json) | Per-family AIQ, calibration and detection summaries, equal and prompt-weighted averages, gains with and without MuSR, and Figure 7 |
| Additional private checks | Both JSON files, a local `data/routing.parquet` and `data/meta.json` | Held-out global prior, hindsight mixtures, row counts and prior sensitivity to replacing output-length means at the original scale |

Both modes need the JSON inputs. The second mode does not recover individual router decisions or independently recompute the seen-family prior.

To check a separate local rebuild, start from the project root in a fresh shell. Set `EXT` to the absolute path of the [extension workspace](../reliability_extension/README.md) containing `results/` and `data/`. This workflow copies the scripts so their outputs stay outside the checkout.

```bash
: "${EXT:?Set EXT to the private extension workspace}"
checks=$(mktemp -d)
cp reliability_checks/*.py reliability_checks/requirements.txt "$checks/"
cd "$checks"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_reliability.py --ext "$EXT"
python fig_reliability.py
```

The plotter reads `reliability_numbers.json` next to itself and writes `fig12_reliability` in PDF and PNG. That internal name corresponds to report Figure 7 and repository file [figure-05.png](../docs/figures/figure-05.png). If the program reports a skipped score check, all reference numbers came from the summaries. A zero mismatch count applies only to the two reference policies and counts tested.
