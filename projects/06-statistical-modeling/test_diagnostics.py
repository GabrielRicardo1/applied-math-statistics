import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

import diagnostico as dg


def test_carregar_com_os_nomes_do_curso():
    df = dg.carregar_expectativa()
    assert df.shape == (2938, 19)
    assert {'life_expectancy', 'adult_mortality', 'hiv', 'school'} <= set(df.columns)


def test_filtro_iqr_igual_ao_do_material():
    df = dg.carregar_expectativa()
    colunas = ['population', 'hepatitisB', 'gdp', 'total_expenditure', 'alcohol', 'school']
    # a conta do material, linha por linha
    novo = df[colunas]
    q1, q3 = novo.quantile(0.25), novo.quantile(0.75)
    iqr = q3 - q1
    material = df[~((novo < (q1 - 1.5 * iqr)) | (novo > (q3 + 1.5 * iqr))).any(axis=1)]
    assert dg.filtro_iqr(df, colunas).sum() == len(material) == 2044


def test_fora_da_escala_pega_digito_perdido():
    df = pd.DataFrame({'country': ['A'] * 5 + ['B'] * 3,
                       'population': [175e6, 1.77e6, 180e6, 182e6, 184e6, 10e6, 11e6, 12e6]})
    marcado = dg.fora_da_escala(df, 'population')
    assert marcado.tolist() == [False, True, False, False, False, False, False, False]


def test_sensibilidade_recupera_betas_conhecidos():
    rng = np.random.default_rng(0)
    n = 2000
    ibov = rng.normal(0, 0.02, n)
    usd = -0.5 * ibov + rng.normal(0, 0.01, n)
    acao = 1.2 * ibov + 0.4 * usd + rng.normal(0, 0.01, n)
    r = dg.sensibilidade(pd.DataFrame({'X': acao, 'IBOV': ibov, 'USD': usd}), 'X')
    assert abs(r['beta_ibov'] - 1.2) < 0.03 and abs(r['beta_usd'] - 0.4) < 0.05


def test_vif_igual_ao_statsmodels():
    rng = np.random.default_rng(1)
    a = rng.normal(size=300)
    df = pd.DataFrame({'a': a, 'b': a + rng.normal(size=300), 'c': rng.normal(size=300)})
    X = sm.add_constant(df).to_numpy()
    esperado = [variance_inflation_factor(X, i) for i in range(1, 4)]
    assert np.allclose(dg.vif(df).to_numpy(), esperado)
