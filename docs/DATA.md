# Data sources and redistribution boundaries

This project evaluates routing on previously recorded model outcomes. Download data directly from its providers only if your intended use is permitted. Review the underlying benchmarks, model terms and any applicable access requirements. The repository contains code and aggregate research outputs. It does not grant rights to upstream data or models.

| Input | Revision used for rebuilding | Role |
|---|---|---|
| [CARROT / SPROUT](https://huggingface.co/datasets/CARROT-LLM-Routing/SPROUT) | [d54e3cda](https://huggingface.co/datasets/CARROT-LLM-Routing/SPROUT/tree/d54e3cda2189ca1ed13a877a44ed34736c4b6920) | Thirteen models in the main study, nine open-weight models in the extension. Main-study token prices follow Table 2 of the [CARROT paper](https://arxiv.org/abs/2502.03261). |
| [Martian / RouterBench](https://huggingface.co/datasets/withmartian/routerbench) | [78402148](https://huggingface.co/datasets/withmartian/routerbench/tree/784021482c3f320c6619ed4b3bb3b41a21424fcb) | Main study only, zero-shot results for eleven models. Use the trusted source in an isolated environment because the original artifact is a pickle. |

The main study pins both revisions in [routing/data.py](../main_study/routing/data.py). The extension's original download was unpinned. Its archived metadata identifies the five SPROUT files at the revision above. Cleaning rules differ between studies.

### Candidate labels

Selected proprietary candidates have stable short IDs. The letter identifies the dataset and the number gives the one-based model position in its frozen evaluation order. SPROUT uses S01, S03 and S04. RouterBench uses R01 through R05. S04 also identifies the smaller paid probe. The IDs change labels only. They are public references to the original dataset fields.

[Data preparation](../main_study/routing/data.py) resolves SPROUT fields by unique column suffix and checks the RouterBench cost-column order. Each newly prepared local `data/<dataset>/meta.json` includes `source_columns` mapping the display labels to the exact upstream model IDs. Run this in a private main-study workspace after preparing both datasets to cross-reference the paper.

```bash
python -c "from pathlib import Path; import json; print({p.parent.name: json.loads(p.read_text())['source_columns'] for p in Path('data').glob('*/meta.json')})"
```

### Model sources

- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) is the default encoder. The main run recorded revision `1110a24`.
- [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) is a SPROUT control. The main run recorded `5c38ec7`.
- [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) is an optional control. The device cache recorded a reference beginning `97b0c614`, but the loader did not pin a commit. An exact revision match is unconfirmed.

### Keep these files local

The [GPQA access conditions](https://huggingface.co/datasets/Idavidrein/gpqa) restrict online disclosure of examples, including images. SPROUT includes GPQA and other tasks with distinct sources. Do not attach benchmark examples to issues, notebooks or screenshots.

- Both `routing.parquet` and `prompts.jsonl` in the extension contain prompts. Removing just one leaves the text in the other.
- The main data loader produces `queries.parquet`, response fields and outcome arrays. Failure scripts can write text, identifiers, scores and cost information. Audit exports, embeddings, cached model outputs and test indices can be linkable even without text.
- Keep downloads, caches, logs, credentials, model weights, row-level files and experimental workspaces private. The aggregate release includes small group counts, but no case records or per-prompt keys.
- The root ignore file allows selected paths only. It cannot protect a tracked file replaced in place. Run rebuilds outside the checkout and review the exact staged diff before sharing.

[Back to the project](../README.md)
