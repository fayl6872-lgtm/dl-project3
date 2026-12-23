"""Correctness checks for data, routers, decision rule and metrics.   Run:  pytest -q tests/"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import metrics as M          # noqa: E402
import routers as R          # noqa: E402
from common import DATA, Routing   # noqa: E402

HAVE_DATA = (DATA / "routing.parquet").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="run src/prepare_data.py first")


# ---------------------------------------------------------------- data
@pytest.fixture(scope="module")
def d():
    return Routing()


@needs_data
def test_splits_disjoint_and_complete(d):
    tr, va, te = (set(d.idx[s]) for s in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr) + len(va) + len(te) == len(d.df)
    assert (len(tr), len(va), len(te)) == (30968, 6587, 6590)


@needs_data
def test_no_prompt_shared_across_splits(d):
    p = d.df["prompt"].to_numpy()
    tr = set(p[d.idx["train"]])
    assert not tr & set(p[d.idx["val"]])
    assert not tr & set(p[d.idx["test"]])


@needs_data
def test_matrices_aligned_and_valid(d):
    n, m = len(d.df), len(d.models)
    assert d.Y.shape == d.C.shape == d.C_hat.shape == (n, m) == (n, 9)
    assert np.isfinite(d.Y).all() and (d.Y >= 0).all() and (d.Y <= 1).all()
    assert (d.C > 0).all() and (d.C_hat > 0).all()
    tr = d.idx["train"]
    assert np.argmax(d.C[tr].mean(0)) == int(np.argmax(d.params))
    assert abs(d.C[tr].mean(0).max() - 1.0) < 1e-9                    # normalised to the largest model


@needs_data
def test_cost_definition(d):
    """C = params x (input + output tokens) / scale, recomputed for one row by hand."""
    row, mi = 123, 4
    m = d.models[mi]
    raw = d.params[mi] * (d.df[f"tin__{m}"].iloc[row] + d.df[f"tout__{m}"].iloc[row])
    assert d.C[row, mi] == pytest.approx(raw / d.scale)


@needs_data
def test_features_shapes(d):
    assert d.length_features().shape == (len(d.df), 5)
    assert d.task_onehot().sum(1).max() == 1 and d.task_onehot().sum(1).min() == 1


# ---------------------------------------------------------------- decision rule and metrics
def test_decide_lambda0_is_argmax():
    P = np.array([[0.2, 0.9, 0.5], [0.7, 0.1, 0.6]])
    Ch = np.array([[0.1, 1.0, 0.5], [0.1, 1.0, 0.5]])
    assert M.decide(P, Ch, 0.0).tolist() == [1, 0]


def test_decide_large_lambda_picks_cheapest():
    P = np.random.default_rng(0).random((50, 4))
    Ch = np.tile([0.4, 0.1, 0.9, 0.2], (50, 1))
    assert (M.decide(P, Ch, 1e6) == 1).all()


def test_decide_hand_example():
    """The worked example: p - lam*c for three models."""
    P = np.array([[0.72, 0.87, 0.96]]); Ch = np.array([[0.12, 0.42, 1.00]])
    assert M.decide(P, Ch, 0.0)[0] == 2      # 0.720, 0.870, 0.960
    assert M.decide(P, Ch, 0.3)[0] == 1      # 0.684, 0.744, 0.660
    assert M.decide(P, Ch, 0.8)[0] == 0      # 0.624, 0.534, 0.160


def test_evaluate_choice_by_hand():
    Y = np.array([[1, 0], [0, 1], [0.5, 0.5]]); C = np.array([[1, 2], [1, 2], [1, 2]])
    q, c = M.evaluate_choice(np.array([0, 1, 1]), Y, C)
    assert q == pytest.approx((1 + 1 + 0.5) / 3) and c == pytest.approx((1 + 2 + 2) / 3)


def test_upper_hull_drops_dominated_and_concave_points():
    pts = np.array([[0.0, 0.0], [1.0, 0.4], [2.0, 1.0], [3.0, 0.9], [1.5, 0.2]])
    h = M.upper_hull(pts)
    assert h.tolist() == [[0.0, 0.0], [2.0, 1.0]]


def test_aiq_of_flat_and_linear_hulls():
    flat = np.array([[0.0, 0.5], [1.0, 0.5]])
    assert M.aiq(flat, 0.0, 1.0) == pytest.approx(0.5, abs=1e-6)
    line = np.array([[0.0, 0.0], [1.0, 1.0]])
    assert M.aiq(line, 0.0, 1.0) == pytest.approx(0.5, abs=1e-3)


def test_cost_to_reach_interpolates():
    pts = np.array([[0.0, 0.0], [1.0, 1.0]])
    assert M.cost_to_reach(pts, 0.25) == pytest.approx(0.25)
    assert np.isnan(M.cost_to_reach(pts, 1.5))


def test_oracle_dominates_every_single_model():
    rng = np.random.default_rng(1)
    Y = rng.random((200, 5)); C = np.tile(np.linspace(0.1, 1, 5), (200, 1))
    orc = M.oracle_curve(Y, C)
    assert orc[0, 1] >= Y.mean(0).max() - 1e-12                       # lambda = 0: per-prompt max
    h = M.upper_hull(orc)
    for c, q in M.single_model_points(Y, C):
        assert M.hull_quality_at(h, c) >= q - 1e-9


def test_ece_zero_for_perfect_predictions():
    Y = np.random.default_rng(2).integers(0, 2, (100, 3)).astype(float)
    assert M.ece(Y, Y) == pytest.approx(0.0)


# ---------------------------------------------------------------- routers
def _toy(n=400, d=8, m=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    Y = (1 / (1 + np.exp(-X[:, :m]))).astype(np.float32)
    return X, Y


def test_score_router_shape_range_and_seed_reproducibility():
    X, Y = _toy()
    f1 = R.fit_score_router(X[:300], Y[:300], X[300:], Y[300:], seed=0, epochs=5)
    f2 = R.fit_score_router(X[:300], Y[:300], X[300:], Y[300:], seed=0, epochs=5)
    P = f1(X[300:])
    assert P.shape == (100, 3) and (P >= 0).all() and (P <= 1).all()
    assert np.allclose(P, f2(X[300:]))


def test_linear_router_parameter_count():
    X, Y = _toy(d=384, m=9)
    f = R.fit_score_router(X[:300], Y[:300], X[300:], Y[300:], hidden=(), epochs=2)
    assert f.n_params == 384 * 9 + 9


def test_score_router_learns_toy_signal():
    X, Y = _toy(n=2000)
    f = R.fit_score_router(X[:1500], Y[:1500], X[1500:], Y[1500:], seed=0, epochs=60)
    err = np.abs(f(X[1500:]) - Y[1500:]).mean()
    assert err < np.abs(Y[1500:] - Y[:1500].mean(0)).mean()          # better than the global prior


def test_global_and_task_prior():
    Y = np.array([[1, 0], [0, 1], [1, 1]], float)
    assert R.global_prior(Y)(2).tolist() == [[2 / 3, 2 / 3]] * 2
    fam = np.array(["a", "a", "b"])
    P = R.task_prior(Y, fam, np.array(["b", "a"]))
    assert P.tolist() == [[1, 1], [0.5, 0.5]]


def test_knn_returns_neighbour_average():
    E = np.eye(3, dtype=np.float32); Y = np.array([[1, 0], [0, 1], [0.5, 0.5]], np.float32)
    P = R.knn_predict(E, Y, E[:1], k=1)
    assert P.tolist() == [[1, 0]]


def test_best_model_labels_tie_breaking():
    Y = np.array([[1.0, 1.0, 0.0]]); C = np.array([[0.1, 0.9, 0.5]])
    assert R.best_model_labels(Y, C, 0.0, "cheap")[0] == 0
    assert R.best_model_labels(Y, C, 0.0, "strong")[0] == 1
