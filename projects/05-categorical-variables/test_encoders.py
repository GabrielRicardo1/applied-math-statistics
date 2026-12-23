from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats.contingency import association
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

import encoders as enc

HERE = Path(__file__).parent


def _data():
    return pd.read_csv(HERE / 'data' / 'course_sales.csv')


def test_one_hot_matches_sklearn():
    df = _data()[['status_entrega', 'area_urbana', 'cliente_local']]
    mine = enc.OneHot().fit_transform(df)
    sk = OneHotEncoder(drop='first', sparse_output=False).fit_transform(df)
    assert np.array_equal(mine, sk)


def test_one_hot_does_not_depend_on_the_batch():
    train = pd.DataFrame({'c': ['a', 'b', 'c', 'a']})
    oh = enc.OneHot().fit(train)
    # a batch with only 'c' and an unseen category: same columns as in training
    batch = oh.transform(pd.DataFrame({'c': ['c', 'z']}))
    assert batch.tolist() == [[0, 1], [0, 0]]
    assert oh.feature_names() == ['c_b', 'c_c']


def test_ordinal_default_is_alphabetical_like_sklearn():
    df = _data()[['status_entrega']]
    assert np.array_equal(enc.Ordinal().fit_transform(df), OrdinalEncoder().fit_transform(df))


def test_ordinal_with_given_order():
    df = pd.DataFrame({'s': ['Ruim', 'Bom', 'Medio']})
    x = enc.Ordinal({'s': ['Ruim', 'Medio', 'Bom']}).fit_transform(df)
    assert x.ravel().tolist() == [0, 2, 1]


def test_target_encoding_without_leakage():
    # one category per row: without cross-fitting the value would be the target itself
    df = pd.DataFrame({'id': [f'i{k}' for k in range(200)]})
    y = np.random.default_rng(1).integers(0, 2, 200)
    leaky = enc.naive_target_encoding(df, y, smoothing=0)
    assert np.array_equal(leaky.ravel(), y)
    clean = enc.TargetEncoding(smoothing=0).fit_transform(df, y)
    # categories missing from the other folds get the fold mean
    assert np.corrcoef(clean.ravel(), y)[0, 1] < 0.2


def test_target_encoding_smooths_and_handles_unseen_category():
    df = pd.DataFrame({'c': ['a'] * 2 + ['b'] * 98})
    y = np.r_[1, 1, np.zeros(98)]
    te = enc.TargetEncoding(smoothing=10).fit(df, y)
    # 'a' has mean 1 over 2 rows, but is pulled toward the global mean (0.02)
    assert abs(te.means_['c']['a'] - (2 + 10 * 0.02) / 12) < 1e-12
    assert te.transform(pd.DataFrame({'c': ['new']}))[0, 0] == 0.02


def test_cramers_v_matches_scipy():
    df = _data()
    table = pd.crosstab(df['status_entrega'], df['area_urbana']).to_numpy()
    assert np.isclose(enc.cramers_v(df['status_entrega'], df['area_urbana']),
                      association(table, method='cramer', correction=False))
