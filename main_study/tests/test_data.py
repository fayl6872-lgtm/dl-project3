"""Checks on the processed datasets; skipped until `python -m routing.data` has run."""
from pathlib import Path

import numpy as np
import pytest

from routing.data import load, normalise_prompt

ROOT = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.parametrize("name,models", [("sprout", 13), ("routerbench", 11)])
def test_processed_dataset(name, models):
    if not (ROOT / name / "outcomes.npz").exists():
        pytest.skip("data not built")
    d = load(name, ROOT)
    assert d.quality.shape == d.cost.shape == (len(d.queries), models)
    assert np.isfinite(d.quality).all() and d.quality.min() >= 0 and d.quality.max() <= 1 and (d.cost > 0).all()
    assert normalise_prompt(d.queries["prompt"]).is_unique  # hence no prompt is in two splits
    assert set(d.queries["split"]) == {"train", "validation", "test"}
