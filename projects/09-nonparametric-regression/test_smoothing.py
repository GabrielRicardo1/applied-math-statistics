import numpy as np
import pytest
from statsmodels.nonparametric.smoothers_lowess import lowess as lowess_sm

import smoothing


def _series(n=100, seed=0):
    rng = np.random.default_rng(seed)
    x = np.arange(1, n + 1, dtype=float)
    return x, 5 + 3 * np.sin(x / 10) + rng.normal(0, 1.5, n)


@pytest.mark.parametrize('frac', [0.1, 0.3, 2 / 3])
@pytest.mark.parametrize('iterations', [0, 3])
def test_matches_statsmodels(frac, iterations):
    x, y = _series()
    expected = lowess_sm(y, x, frac=frac, it=iterations, return_sorted=False)
    assert np.allclose(smoothing.lowess(x, y, frac, iterations), expected, atol=1e-8)


def test_straight_line_stays_straight():
    x = np.linspace(0, 10, 50)
    assert np.allclose(smoothing.lowess(x, 2 * x + 1, frac=0.3), 2 * x + 1)


def test_robustness_ignores_outlier():
    x = np.linspace(0, 10, 60)
    y = x + np.random.default_rng(4).normal(0, 0.05, 60)
    y[30] = 100
    without = smoothing.lowess(x, y, frac=0.3, iterations=0)
    with_robust = smoothing.lowess(x, y, frac=0.3, iterations=3)
    assert abs(without[29] - x[29]) > 5 and abs(with_robust[29] - x[29]) < 0.1


def test_evaluate_off_the_data_points():
    x = np.linspace(0, 10, 50)
    assert smoothing.lowess(x, 3 * x, frac=0.4, x_eval=[2.5, 7.25]) == pytest.approx([7.5, 21.75])


def test_cross_validation_prefers_intermediate_window():
    x, y = _series(200, seed=3)
    errors = {f: smoothing.cv_error(x, y, f) for f in (0.03, 0.2, 0.9)}
    assert errors[0.2] < errors[0.03] and errors[0.2] < errors[0.9]
