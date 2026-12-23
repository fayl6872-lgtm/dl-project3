# Paper figures and reproducibility

[Quick start](../README.md#quick-start) · [Main study](../main_study/README.md) · [Extension](../reliability_extension/README.md)

The links use the paper's figure numbers. The original plot scripts have different internal filenames. The [offline runner](../reproduce.py) maps those names to the paper order and requires every expected output to exist.

| Figure | What to look for | Plot entry | Source |
|---|---|---|---|
| [1 · Complementarity](figures/figure-01.png) | The best model varies across task families | `complementarity` | Prepared SPROUT |
| [2 · Quality and cost](figures/figure-02.png) | The dashed line is a hindsight mixture of fixed models on test | `curves` | Both prepared datasets and `curves.csv` |
| [3 · Utility decomposition](figures/figure-03.png) | Prompt-level cost depends on decomposition order | `decomposition` | `decomposition.csv` |
| [4 · Leave one family out](figures/figure-04.png) | Equal and prompt-weighted means differ | `shift` | `shift.csv` |
| [5 · Fallback](figures/figure-05.png) | The prior remains a strong comparator | [Extension plotter](../reliability_checks/fig_reliability.py) | Two extension JSON files via [aggregation](../reliability_checks/verify_reliability.py) |
| [6 · Failure types](figures/figure-06.png) | The most common error differs from the largest utility loss | `failures` | `failures.csv` and `failure_utility.csv` |
| [7 · Controls](figures/figure-07.png) | Training size, features and loss weights | `controls` | SPROUT `control_size.csv`, `control_features.csv` and `control_loss.csv` |
| [8 · Group size](figures/figure-08.png) | Exploratory within-family clustering | `granularity` | `granularity.csv` |
| [9 · Predictability](figures/figure-09.png) | Shared difficulty is easier to predict than model-specific deviations | `difficulty` | `difficulty_split.csv` |
| [10 · Model allocation](figures/figure-10.png) | Cost sensitivity shifts model use | `allocation` | Both prepared datasets and `curves.csv` |
| [11 · Paid probes](figures/figure-11.png) | The gain accounts for the extra model call | `probe` | `probe_curves.csv` and `curves.csv` |
| [12 · Calibration and learning](figures/figure-12.png) | Calibration bins and validation histories | `calibration_and_learning` | SPROUT `calibration.csv` and `training_logs.json` |

Figures 1, 2 and 10 were rendered from locally prepared data using the [candidate IDs](DATA.md#candidate-labels). After authorized preparation, the [main plotter](../main_study/scripts/10_figures.py) can draw them with `python scripts/10_figures.py complementarity curves allocation` from a main-study workspace with both sets of saved curves. The remaining nine images were rebuilt from the included aggregates. Figures 7 and 8 incorporate the final draft's annotation edits.

## Tables and claims

The main CSV paths below are relative to the [SPROUT](../main_study/results/sprout/) and [RouterBench](../main_study/results/routerbench/) results folders. The [post-hoc outputs](../main_study/posthoc/outputs/) store additional checks.

| Paper table | Reproduction path |
|---|---|
| 1 · Main results | `main_summary.csv` for policies, `main_by_seed.csv` for operating points, `contrasts.csv` for paired intervals. See [summary generator](../main_study/scripts/12_summary.py). |
| 2 · Order of attribution | `paths_sprout.csv` and `paths_routerbench.csv`, rows `qcqc` and `cqcq`, with `levels_*.csv` for intermediate values. See [table generator](../main_study/posthoc/make_tables.py). |
| 3 · Sensitivity | `sensitivity.csv` uses a three-seed comparison, so the unmodified baseline can differ from Table 1. |
| 4 · Examples | The type descriptions were written by hand. The [local analysis](../main_study/scripts/07_failures.py) produces private cases. The release provides aggregate categories only. |
| 5 · Family results | [Fallback](../reliability_extension/results/fallback.json) and [held-out runs](../reliability_extension/results/lodo.json) supply the inputs to the aggregation script. |
| Appendix · Settings | `best_configs.json` and `tuning.csv` in each dataset folder, plus [shared settings](../main_study/configs/default.yaml). |

### Reading the main results

- **Utility.** The fixed policy selects the best training-set mean utility at each cost weight. The oracle sees realized outcomes for every candidate. Neither a hindsight test-set mixture nor an oracle represents the deployed router.
- **Averaging.** With full gain F and benchmark-averaged gain B, the retained fraction is B/F and the within-benchmark gain is F − B. On SPROUT, equal weighting across families gives 106%, while assigning OpenHermes 80% of prompts gives 46%. The ratio can exceed one if averaging improves utility. On the two ordering paths in Table 2, the SPROUT cost term changes from +0.0011 to −0.0007. The split is order-dependent.
- **Loss functions.** Regret loss increased F − B by 0.0022 and 0.0020. The four-test family was chosen post hoc. Its Holm values were 0.030 and 0.022. Resampling seeds with prompts gives about 0.13 in both datasets. Neither comparison passes Holm correction across 52 contrasts. Use [the direct H3 table](../main_study/posthoc/outputs/h3_family52_direct.csv) for the expanded family. The 16 probe comparisons in [the companion table](../main_study/posthoc/outputs/all_contrasts_direct.csv) approximate standard errors from interval widths. The evidence does not establish a robust total gain.
- **Task shift.** The main study excludes the target family from training and early stopping. Model selection used all validation families. The fixed reference excludes the held-out family on both sides of this comparison. Family-average gains fell from 0.0405 to −0.0003 on SPROUT and from 0.0743 to 0.0040 on RouterBench. The separate extension has [additional protocol limits](../reliability_extension/README.md).
- **Availability.** The generated reports preserve historical descriptions of analyses that used private inputs. The offline command reads saved estimates for those analyses. It does not recalculate row-level statistics.
