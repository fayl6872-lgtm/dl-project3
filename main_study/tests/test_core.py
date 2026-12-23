"""Hand-checkable tests for the decision rule, metrics, splits and leakage guards."""
import numpy as np
import pandas as pd
import pytest
import torch

from routing import analysis as A, baselines as B, metrics as M, policy as P
from routing.data import drop_leaking_duplicates
from routing.model import RouterConfig, soft_regret, train_router

Q = np.array([[1., 0., 1.], [0., 1., 1.]])
C = np.array([[1., 2., 4.], [1., 2., 4.]])


def test_lambda_zero_is_max_probability_and_large_lambda_is_cheapest():
    p = np.array([[.72, .87, .96]]); c = np.array([[.12, .42, 1.]])
    assert P.choose(p, c, 0.)[0] == 2
    assert [P.choose(p, c, l)[0] for l in (0., .3, .8)] == [2, 1, 0]  # worked example, Delivery Plan p. 6


def test_utility_by_hand():
    lams = np.array([0., .1])
    sw = P.sweep(np.array([[.9, .1, .1], [.9, .1, .1]]), C, Q, C, lams)  # always model 0
    assert np.allclose(P.query_utility(sw, lams), [((1 - 0) + (1 - .1)) / 2, ((0 - 0) + (0 - .1)) / 2])


def test_oracle_dominates_every_policy():
    r = np.random.default_rng(0); q, c = r.random((200, 5)), r.random((200, 5)); lams = np.geomspace(.01, 1, 7)
    uo = P.query_utility(P.sweep(q, c, q, c, lams), lams)
    for _ in range(5):
        assert (P.query_utility(P.sweep(r.random(q.shape), c, q, c, lams), lams) <= uo + 1e-12).all()


def test_zero_router_picks_hull_vertex():
    q, c = B.zero_router(Q, C, np.array([0, 1]))
    assert np.allclose(q[0], [.5, .5, 1.]) and np.allclose(c[0], [1, 2, 4])
    assert P.choose(q, c, .01)[0] == 2 and P.choose(q, c, 1.)[0] == 0


def test_hull_and_matched_cost_interpolation():
    h = M.upper_hull([1, 2, 3, 2.5], [.5, .6, .9, .4])
    assert h.tolist() == [[1, .5], [3, .9]]
    assert M.quality_at_cost([1, 3], [.5, .9], 2) == pytest.approx(.7)


def test_auroc_and_pair_auroc():
    assert M.auroc(np.array([0, 0, 1, 1]), np.array([.1, .4, .35, .8])) == pytest.approx(.75)
    assert M.pair_auroc(Q, Q) == 1. and M.pair_auroc(Q, np.zeros_like(Q)) == .5


def test_pair_auroc_ignores_common_difficulty():
    r = np.random.default_rng(0); q = (r.random((100, 4)) > .5).astype(float); p = r.random((100, 4))
    assert M.pair_auroc(q, p) == M.pair_auroc(q, p + r.random((100, 1)))


def test_duplicates_never_cross_splits_and_test_copy_is_kept():
    q = pd.DataFrame(dict(prompt=["a  B", "A b", "c", "c", "d"], split=["train", "test", "train", "validation", "train"]))
    keep, audit = drop_leaking_duplicates(q)
    assert keep.tolist() == [False, True, False, True, True] and audit["prompts_shared_across_splits"] == 2


def test_knn_excludes_self():
    e = np.eye(4, dtype=np.float32); y = np.arange(4.)[:, None]
    out = B.knn(e, y, np.arange(4), 3)
    assert np.allclose(out[:, 0], [(6 - i) / 3 for i in range(4)])


def test_group_mean_and_permutation_keep_group_level_only():
    r = np.random.default_rng(0); a, g, ix = r.random((40, 3)), np.repeat([0, 1], 20), np.arange(40)
    m = A.group_mean(a, g, ix)
    assert np.allclose(m[:20], a[:20].mean(0)) and np.allclose(m[20:], a[20:].mean(0))
    p, _ = A.permute_within(a, a, g, ix, r)
    assert np.allclose(np.sort(p[:20], 0), np.sort(a[:20], 0))


def test_regret_ignores_shared_difficulty_gradient():
    """A shift common to all probabilities leaves the policy, hence the loss, unchanged."""
    p = torch.tensor([[.2, .3, .4]]); q = torch.tensor([[0., 1., 1.]]); c = torch.zeros(1, 3); lam = torch.tensor([.1])
    a = soft_regret(torch.logit(p), c, q, c, lam, .1); b = soft_regret(torch.logit(p + .3), c, q, c, lam, .1)
    assert a.item() == pytest.approx(b.item(), abs=1e-6)


def _toy(n=600):
    r = np.random.default_rng(1); x = r.normal(size=(n, 6)).astype(np.float32)
    pr = 1 / (1 + np.exp(-2 * x[:, :3])); q = (r.random((n, 3)) < pr).astype(float)
    return x, q, np.ones((n, 3)) * .1, np.arange(400), np.arange(400, 500), np.arange(500, n), np.geomspace(.01, 1, 5)


def test_training_is_deterministic_learns_and_never_reads_test_labels():
    x, q, c, tr, va, te, lams = _toy()
    cfg = RouterConfig(hidden=16, max_epochs=15, batch_size=64, lr=1e-2, alpha=1.)
    p, _, _ = train_router(x, q, c, c, tr, va, lams, cfg)
    q2 = q.copy(); q2[te] = 1 - q2[te]
    p2, _, _ = train_router(x, q2, c, c, tr, va, lams, cfg)
    assert np.array_equal(p, p2) and p.shape == q.shape
    assert M.pair_auroc(q[te], p[te]) > .6


def test_cost_prediction_never_reads_evaluation_outcomes():
    r = np.random.default_rng(0); x = r.normal(size=(300, 5)).astype(np.float32); tr = np.arange(200)
    tin, tout = r.integers(5, 50, (300, 2)).astype(float), np.exp(3 + x[:, :1] + r.normal(size=(300, 2)) * .1)
    pr = np.array([[1., 2.], [3., 4.]]); cost = (tin * pr[:, 0] + tout * pr[:, 1]) / 1e3
    a = B.predict_cost(x, cost, tr, 1., tin, tout, pr)
    t2 = tout.copy(); t2[200:] = 1e5
    assert np.array_equal(a, B.predict_cost(x, cost * 0 + 7, tr, 1., tin, t2, pr))
    assert np.corrcoef(a[200:, 0], cost[200:, 0])[0, 1] > .9
