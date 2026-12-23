"""Decision rule and its evaluation. Prediction lives elsewhere.

utility(i, m; lam) = quality[i, m] - lam * cost[i, m]
A policy sees only *predicted* quality and cost. Realised values are used
solely to score the choice after it has been made.
"""
from __future__ import annotations

import numpy as np


def lambda_grid(cfg: dict) -> np.ndarray:
    g = cfg["lambda_grid"]
    return np.geomspace(g["low"], g["high"], g["num"])


def choose(q_hat: np.ndarray, c_hat: np.ndarray, lam: float) -> np.ndarray:
    return np.argmax(q_hat - lam * c_hat, axis=1)


def sweep(q_hat, c_hat, quality, cost, lams) -> dict[str, np.ndarray]:
    """Per-query realised quality, cost and choice for each lambda (L x n arrays)."""
    rows = np.arange(len(quality))
    pick = np.stack([choose(q_hat, c_hat, l) for l in lams])
    return dict(choice=pick, quality=quality[rows, pick], cost=cost[rows, pick])


def query_utility(sw: dict, lams: np.ndarray) -> np.ndarray:
    """Utility of each query averaged over the lambda grid: the primary metric's per-query term."""
    return (sw["quality"] - lams[:, None] * sw["cost"]).mean(0)
