import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import credito
from neuronio import Neuronio, sigmoide

X = np.array([[1, 2.5], [2, 3], [3, 5], [1, 4], [5, 6], [6, 7]])
y = np.array([0, 0, 1, 0, 1, 1])


def test_sigmoide_sem_overflow():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert np.allclose(sigmoide(np.array([-1000.0, 0.0, 1000.0])), [0, 0.5, 1])


def test_gradiente_bate_com_derivada_numerica():
    m = Neuronio(regularizacao=0.1)
    m.pesos, m.bias = np.array([0.3, -0.7]), 0.2
    dw, db = m.gradientes(X, y)
    eps = 1e-6
    for j in range(2):
        m.pesos[j] += eps
        mais = m.perda(X, y)
        m.pesos[j] -= 2 * eps
        menos = m.perda(X, y)
        m.pesos[j] += eps
        assert np.isclose(dw[j], (mais - menos) / (2 * eps), atol=1e-7)


def test_pesos_iguais_ao_sklearn():
    rng = np.random.default_rng(1)
    Xr = rng.normal(size=(200, 4))
    yr = (Xr @ [1, -2, 0.5, 0] + rng.normal(size=200) > 0).astype(int)
    lam = 0.05
    m = Neuronio(0.5, 3000, lam).fit(Xr, yr)
    sk = LogisticRegression(alpha=lam * len(yr), tol=1e-10, max_iter=10000).fit(Xr, yr)
    assert np.allclose(m.pesos, sk.coef_[0], atol=1e-4)
    assert np.isclose(m.bias, sk.intercept_[0], atol=1e-4)


def test_perda_cai_no_treino():
    m = Neuronio(0.1, 500).fit(X, y)
    assert m.historico[-1] < m.historico[0]
    assert (m.predict(X) == y).all()


def test_salvar_e_carregar(tmp_path):
    m = Neuronio(0.1, 200).fit(X, y)
    m.salvar(tmp_path / 'm.json', limiar=0.3)
    m2, extras = Neuronio.carregar(tmp_path / 'm.json')
    assert np.allclose(m.predict_proba(X), m2.predict_proba(X))
    assert extras == {'limiar': 0.3}


def test_preparo_aceita_categoria_ausente_no_lote():
    df, _ = credito.carregar_base()
    preparo = credito.ajustar_preparo(df)
    um = credito.aplicar_preparo(df.head(1), preparo)
    assert um.shape == (1, len(preparo['colunas']))
    assert np.allclose(um, credito.aplicar_preparo(df, preparo)[:1])


def test_previsao_pelo_modelo_salvo():
    pedidos = pd.read_csv(credito.PASTA / 'exemplos' / 'novos_pedidos.csv')
    saida = credito.prever(pedidos)
    assert list(saida.columns) == ['prob_mau_pagador', 'decisao']
    assert saida['prob_mau_pagador'].between(0, 1).all()
