import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

import suposicoes as sp


def _dados(n=400, semente=0):
    rng = np.random.default_rng(semente)
    a = rng.normal(10, 2, n)
    b = 0.8 * a + rng.normal(0, 1, n)
    c = rng.uniform(100, 200, n)
    return pd.DataFrame({'a': a, 'b': b, 'c': c})


def test_vif_com_constante_igual_ao_statsmodels():
    X = _dados()
    exog = sm.add_constant(X).values
    esperado = [variance_inflation_factor(exog, i) for i in range(1, 4)]
    assert np.allclose(sp.vif(X), esperado)


def test_vif_sem_constante_e_a_conta_do_material():
    X = _dados()
    esperado = [variance_inflation_factor(X.values, i, standardize=False) for i in range(3)]
    assert np.allclose(sp.vif(X, constante=False), esperado)
    # sem constante, uma coluna longe do zero parece colinear com as outras
    assert sp.vif(X, constante=False)['c'] > 5 > sp.vif(X)['c']


def test_vif_nao_depende_da_escala():
    X = _dados()
    assert np.allclose(sp.vif(X), sp.vif(X * [1, 1000, 0.01]))


def test_durbin_watson_igual_ao_statsmodels_e_detecta_ar1():
    rng = np.random.default_rng(1)
    e = np.zeros(5000)
    for t in range(1, len(e)):
        e[t] = 0.7 * e[t - 1] + rng.normal()
    assert sp.durbin_watson(e) == pytest.approx(durbin_watson(e))
    assert sp.durbin_watson(e) == pytest.approx(2 * (1 - 0.7), abs=0.05)


def test_breusch_pagan_ve_variancia_que_cresce():
    rng = np.random.default_rng(2)
    x = rng.uniform(1, 10, 1000)
    constante = sm.OLS(2 + x + rng.normal(0, 1, 1000), sm.add_constant(x)).fit()
    funil = sm.OLS(2 + x + rng.normal(0, 1, 1000) * x, sm.add_constant(x)).fit()
    chave = 'variância constante (Breusch-Pagan), p-valor'
    assert sp.diagnostico(constante)[chave] > 0.05
    assert sp.diagnostico(funil)[chave] < 1e-6


def test_efeito_percentual():
    assert sp.efeito_percentual(np.log(1.1)) == pytest.approx(0.1)
