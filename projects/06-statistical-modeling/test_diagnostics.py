import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

import diagnostics as dg


def test_load_with_course_names():
    df = dg.load_life_expectancy()
    assert df.shape == (2938, 19)
    assert {'life_expectancy', 'adult_mortality', 'hiv', 'school'} <= set(df.columns)


def test_iqr_filter_matches_course_material():
    df = dg.load_life_expectancy()
    columns = ['population', 'hepatitisB', 'gdp', 'total_expenditure', 'alcohol', 'school']
    # the course material's computation, line by line
    new = df[columns]
    q1, q3 = new.quantile(0.25), new.quantile(0.75)
    iqr = q3 - q1
    material = df[~((new < (q1 - 1.5 * iqr)) | (new > (q3 + 1.5 * iqr))).any(axis=1)]
    assert dg.iqr_filter(df, columns).sum() == len(material) == 2044


def test_out_of_scale_catches_dropped_digit():
    df = pd.DataFrame({'country': ['A'] * 5 + ['B'] * 3,
                       'population': [175e6, 1.77e6, 180e6, 182e6, 184e6, 10e6, 11e6, 12e6]})
    flagged = dg.out_of_scale(df, 'population')
    assert flagged.tolist() == [False, True, False, False, False, False, False, False]


def test_sensitivity_recovers_known_betas():
    rng = np.random.default_rng(0)
    n = 2000
    ibov = rng.normal(0, 0.02, n)
    usd = -0.5 * ibov + rng.normal(0, 0.01, n)
    stock = 1.2 * ibov + 0.4 * usd + rng.normal(0, 0.01, n)
    r = dg.sensitivity(pd.DataFrame({'X': stock, 'IBOV': ibov, 'USD': usd}), 'X')
    assert abs(r['beta_ibov'] - 1.2) < 0.03 and abs(r['beta_usd'] - 0.4) < 0.05


def test_vif_matches_statsmodels():
    rng = np.random.default_rng(1)
    a = rng.normal(size=300)
    df = pd.DataFrame({'a': a, 'b': a + rng.normal(size=300), 'c': rng.normal(size=300)})
    X = sm.add_constant(df).to_numpy()
    expected = [variance_inflation_factor(X, i) for i in range(1, 4)]
    assert np.allclose(dg.vif(df).to_numpy(), expected)
