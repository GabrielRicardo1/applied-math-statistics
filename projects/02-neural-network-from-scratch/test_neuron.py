import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import credit
from neuron import Neuron, sigmoid

X = np.array([[1, 2.5], [2, 3], [3, 5], [1, 4], [5, 6], [6, 7]])
y = np.array([0, 0, 1, 0, 1, 1])


def test_sigmoid_without_overflow():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert np.allclose(sigmoid(np.array([-1000.0, 0.0, 1000.0])), [0, 0.5, 1])


def test_gradient_matches_numerical_derivative():
    m = Neuron(regularization=0.1)
    m.weights, m.bias = np.array([0.3, -0.7]), 0.2
    dw, db = m.gradients(X, y)
    eps = 1e-6
    for j in range(2):
        m.weights[j] += eps
        plus = m.loss(X, y)
        m.weights[j] -= 2 * eps
        minus = m.loss(X, y)
        m.weights[j] += eps
        assert np.isclose(dw[j], (plus - minus) / (2 * eps), atol=1e-7)


def test_weights_match_sklearn():
    rng = np.random.default_rng(1)
    Xr = rng.normal(size=(200, 4))
    yr = (Xr @ [1, -2, 0.5, 0] + rng.normal(size=200) > 0).astype(int)
    lam = 0.05
    m = Neuron(0.5, 3000, lam).fit(Xr, yr)
    sk = LogisticRegression(alpha=lam * len(yr), tol=1e-10, max_iter=10000).fit(Xr, yr)
    assert np.allclose(m.weights, sk.coef_[0], atol=1e-4)
    assert np.isclose(m.bias, sk.intercept_[0], atol=1e-4)


def test_loss_decreases_during_training():
    m = Neuron(0.1, 500).fit(X, y)
    assert m.history[-1] < m.history[0]
    assert (m.predict(X) == y).all()


def test_save_and_load(tmp_path):
    m = Neuron(0.1, 200).fit(X, y)
    m.save(tmp_path / 'm.json', threshold=0.3)
    m2, extras = Neuron.load(tmp_path / 'm.json')
    assert np.allclose(m.predict_proba(X), m2.predict_proba(X))
    assert extras == {'threshold': 0.3}


def test_preprocessing_handles_category_missing_from_batch():
    df, _ = credit.load_dataset()
    prep = credit.fit_preprocessing(df)
    one = credit.apply_preprocessing(df.head(1), prep)
    assert one.shape == (1, len(prep['columns']))
    assert np.allclose(one, credit.apply_preprocessing(df, prep)[:1])


def test_prediction_from_saved_model():
    applications = pd.read_csv(credit.PROJECT_DIR / 'examples' / 'new_applications.csv')
    out = credit.predict(applications)
    assert list(out.columns) == ['prob_bad', 'decision']
    assert out['prob_bad'].between(0, 1).all()
