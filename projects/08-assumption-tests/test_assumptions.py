import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

import assumptions as asm


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(10, 2, n)
    b = 0.8 * a + rng.normal(0, 1, n)
    c = rng.uniform(100, 200, n)
    return pd.DataFrame({'a': a, 'b': b, 'c': c})


def test_vif_with_constant_matches_statsmodels():
    X = _data()
    exog = sm.add_constant(X).values
    expected = [variance_inflation_factor(exog, i) for i in range(1, 4)]
    assert np.allclose(asm.vif(X), expected)


def test_vif_without_constant_is_the_course_calculation():
    X = _data()
    expected = [variance_inflation_factor(X.values, i, standardize=False) for i in range(3)]
    assert np.allclose(asm.vif(X, constant=False), expected)
    # without a constant, a column far from zero looks collinear with the others
    assert asm.vif(X, constant=False)['c'] > 5 > asm.vif(X)['c']


def test_vif_does_not_depend_on_scale():
    X = _data()
    assert np.allclose(asm.vif(X), asm.vif(X * [1, 1000, 0.01]))


def test_durbin_watson_matches_statsmodels_and_detects_ar1():
    rng = np.random.default_rng(1)
    e = np.zeros(5000)
    for t in range(1, len(e)):
        e[t] = 0.7 * e[t - 1] + rng.normal()
    assert asm.durbin_watson(e) == pytest.approx(durbin_watson(e))
    assert asm.durbin_watson(e) == pytest.approx(2 * (1 - 0.7), abs=0.05)


def test_breusch_pagan_detects_growing_variance():
    rng = np.random.default_rng(2)
    x = rng.uniform(1, 10, 1000)
    constant = sm.OLS(2 + x + rng.normal(0, 1, 1000), sm.add_constant(x)).fit()
    funnel = sm.OLS(2 + x + rng.normal(0, 1, 1000) * x, sm.add_constant(x)).fit()
    key = 'constant variance (Breusch-Pagan), p-value'
    assert asm.diagnose(constant)[key] > 0.05
    assert asm.diagnose(funnel)[key] < 1e-6


def test_percent_effect():
    assert asm.percent_effect(np.log(1.1)) == pytest.approx(0.1)
