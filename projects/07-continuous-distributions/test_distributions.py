import numpy as np
import pytest
from scipy import stats
from scipy.integrate import quad

import distributions as ds


def test_simpson_exact_on_cubic_polynomial():
    # Simpson integrates cubics with no error
    assert ds.integral(lambda x: x**3 - 2 * x, 0, 3, n=2) == pytest.approx(81 / 4 - 9)


def test_normal_area_between_minus_1_and_1():
    area = ds.integral(stats.norm.pdf, -1, 1)
    assert area == pytest.approx(quad(stats.norm.pdf, -1, 1)[0], abs=1e-12)
    assert area == pytest.approx(stats.norm.cdf(1) - stats.norm.cdf(-1), abs=1e-12)


def test_riemann_converges():
    exact = stats.norm.cdf(1) - stats.norm.cdf(-1)
    errors = [abs(ds.riemann_sum(stats.norm.pdf, -1, 1, n) - exact) for n in (4, 40, 400)]
    assert errors[0] > errors[1] > errors[2] and errors[2] < 1e-6


def test_empirical_rule_on_normal_sample():
    x = np.random.default_rng(0).normal(5, 2, 200_000)
    t = ds.empirical_rule(x, ks=(1, 2, 3))
    assert np.allclose(t['within (sample)'], [0.6827, 0.9545, 0.9973], atol=0.003)


def test_normal_quantiles_match_on_normal_sample():
    x = np.random.default_rng(1).normal(0, 0.01, 100_000)
    q = ds.tail_quantiles(x, levels=(0.05, 0.01))
    assert np.allclose(q['historical'], q['normal'], rtol=0.03)


def test_waiting_times():
    assert ds.waiting_times([0, 1, 0, 0, 1, 1, 0, 1]).tolist() == [3, 1, 2]
