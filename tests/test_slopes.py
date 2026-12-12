import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit

from bootstrap import cpu, cuda, loop, metal, simulate

BATCHED = [pytest.param(v, id=v.__name__.split(".")[-1],
                        marks=pytest.mark.skipif(not v.available(), reason="needs hardware this machine does not have"))
           for v in (cpu, metal, cuda)]


@pytest.fixture(scope="module")
def problem():
    rng = np.random.default_rng(1)
    x, y, group = simulate.data(rng, groups=60, per_group=30)
    weights = simulate.resample(rng, 60, 200)
    return x, y, group, weights, loop.slopes(x, y, group, weights)


def test_loop_matches_a_general_optimizer(problem):
    x, y, group, weights, expected = problem
    w = weights[0][group]

    def loss(t):
        z = t[0] + t[1] * x
        return (w * (np.logaddexp(0, z) - y * z)).sum()
    assert minimize(loss, [0, 0], tol=1e-10).x[1] == pytest.approx(expected[0], abs=1e-4)


def test_weights_mean_repeated_groups(problem):
    x, y, group, weights, expected = problem
    rows = np.concatenate([np.flatnonzero(group == g) for g, n in enumerate(weights[0]) for _ in range(n)])
    assert loop.fit(x[rows], y[rows], np.ones(len(rows))) == pytest.approx(expected[0], abs=1e-9)


@pytest.mark.parametrize("version", BATCHED)
def test_batched_matches_loop(version, problem):
    *args, expected = problem
    assert np.abs(version.slopes(*args) - expected).max() < 1e-5


@pytest.mark.parametrize("version", BATCHED)
# One resample at a time, uneven pieces (7 resamples for CUDA, which counts groups; 7 for the others, which count rows),
# everything at once.
@pytest.mark.parametrize("batch", [1, 7 * 60, 7 * 1800, 10**9])
def test_batch_size_does_not_change_the_answer(version, batch, problem):
    *args, expected = problem
    result = version.slopes(*args, batch=batch)
    assert result.shape == expected.shape and np.abs(result - expected).max() < 1e-5


@pytest.mark.parametrize("version", BATCHED)
def test_rows_in_any_order(version, problem):
    x, y, group, weights, expected = problem
    order = np.random.default_rng(2).permutation(len(x))
    assert np.abs(version.slopes(x[order], y[order], group[order], weights) - expected).max() < 1e-5


@pytest.mark.parametrize("version", BATCHED)
def test_moving_x_does_not_change_the_slope(version, problem):
    x, *rest, expected = problem
    assert np.abs(version.slopes(x + 2, *rest) - expected).max() < 1e-4  # 32-bit rounding is a little worse here


def test_loop_stopped_early_is_nan(problem):
    x, y, group, weights, _ = problem
    assert np.isnan(loop.fit(x, y, weights[0][group], max_steps=2))


@pytest.mark.parametrize("version", [loop, *BATCHED])
def test_no_answer_is_nan_not_a_wrong_number(version):
    x = np.linspace(-1, 1, 40)
    group = np.arange(40) % 4
    ones = np.ones((1, 4), dtype=int)
    assert np.isnan(version.slopes(x, (x > 0).astype(float), group, ones)).all()  # perfectly separated: slope is infinite
    assert np.isnan(version.slopes(np.ones(40), (x > 0).astype(float), group, ones)).all()  # x never varies


def test_bootstrap_agrees_with_the_textbook_formula():
    """Spread of the slopes against the cluster-robust ("sandwich") standard error, a separate method."""
    rng = np.random.default_rng(3)
    x, y, group = simulate.data(rng, groups=300, per_group=20)
    b = cpu.slopes(x, y, group, simulate.resample(rng, 300, 4000))
    X = np.column_stack([np.ones(len(x)), x])
    theta = minimize(lambda t: (np.logaddexp(0, X @ t) - y * (X @ t)).sum(), [0, 0]).x
    p = expit(X @ theta)
    inverse = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X)
    scores = np.zeros((300, 2))
    np.add.at(scores, group, X * (y - p)[:, None])
    robust = np.sqrt((inverse @ scores.T @ scores @ inverse)[1, 1])
    assert b.std() == pytest.approx(robust, rel=0.1)


def test_each_resample_draws_as_many_groups_as_there_are():
    weights = simulate.resample(np.random.default_rng(0), 50, 20)
    assert weights.shape == (20, 50) and (weights.sum(axis=1) == 50).all()
