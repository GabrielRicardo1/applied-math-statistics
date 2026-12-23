"""Funções de apoio do Projeto 6: leitura da base de expectativa de vida com os
nomes usados no curso, o filtro de outliers do material, a detecção de valores
fora da escala do próprio país e a regressão de uma ação no Ibovespa e no dólar."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

DADOS = Path(__file__).parent / 'dados'

# nome original (com os espaços do arquivo) -> nome usado no curso
COLUNAS = {
    'Country': 'country', 'Life expectancy ': 'life_expectancy', 'Year': 'year', 'Status': 'status',
    'Adult Mortality': 'adult_mortality', 'infant deaths': 'inf_death', 'Alcohol': 'alcohol',
    'Hepatitis B': 'hepatitisB', 'Measles ': 'measles', ' BMI ': 'bmi', 'Polio': 'polio',
    'Diphtheria ': 'diphtheria', ' HIV/AIDS': 'hiv', 'GDP': 'gdp', 'Total expenditure': 'total_expenditure',
    ' thinness  1-19 years': 'thinness_till19', ' thinness 5-9 years': 'thinness_till9',
    'Schooling': 'school', ' Population': 'population',
}


def carregar_expectativa():
    """A base do curso só com as colunas que o material usa, renomeadas."""
    bruto = pd.read_csv(DADOS / 'expectativa_vida.csv')
    return bruto[list(COLUNAS)].rename(columns=COLUNAS)


def filtro_iqr(df, colunas, k=1.5):
    """True nas linhas sem nenhum valor fora de [Q1 - k*IQR, Q3 + k*IQR].

    Valores ausentes não contam como outlier, como no material."""
    q1, q3 = df[colunas].quantile(0.25), df[colunas].quantile(0.75)
    iqr = q3 - q1
    fora = (df[colunas] < q1 - k * iqr) | (df[colunas] > q3 + k * iqr)
    return ~fora.any(axis=1)


def fora_da_escala(df, coluna, grupo='country', fator=5):
    """True nos valores mais de `fator` vezes acima ou abaixo da mediana do
    próprio grupo. Pega dígito perdido ou vírgula deslocada: a população do
    Brasil não vai de 175 milhões para 1,8 milhão de um ano para o outro."""
    razao = df[coluna] / df.groupby(grupo)[coluna].transform('median')
    return (razao > fator) | (razao < 1 / fator)


def sensibilidade(retornos, ticker, defasagens=4):
    """Regressão do retorno da ação no Ibovespa e no dólar, com erro-padrão de
    Newey-West (robusto a autocorrelação e heterocedasticidade).

    O coeficiente do dólar é a sensibilidade ao câmbio com o Ibovespa
    constante, e o do Ibovespa é o beta com o câmbio constante."""
    dados = retornos[[ticker, 'IBOV', 'USD']].dropna().rename(columns={ticker: 'acao'})
    comum = smf.ols('acao ~ IBOV + USD', data=dados).fit()
    robusto = smf.ols('acao ~ IBOV + USD', data=dados).fit(cov_type='HAC', cov_kwds={'maxlags': defasagens})
    return {
        'ticker': ticker, 'n': int(robusto.nobs),
        'beta_ibov': robusto.params['IBOV'], 'beta_usd': robusto.params['USD'],
        't_usd_comum': comum.tvalues['USD'], 't_usd_hac': robusto.tvalues['USD'],
        'r2': robusto.rsquared,
    }


def vif(df):
    """Fator de inflação da variância de cada coluna: 1 / (1 - R²) da regressão
    dessa coluna em todas as outras. 1 é nenhuma colinearidade."""
    X = np.c_[np.ones(len(df)), df.to_numpy(float)]
    saida = {}
    for j, c in enumerate(df.columns, start=1):
        outras = np.delete(X, j, axis=1)
        coef = np.linalg.lstsq(outras, X[:, j], rcond=None)[0]
        resid = X[:, j] - outras @ coef
        r2 = 1 - resid.var() / X[:, j].var()
        saida[c] = 1 / (1 - r2)
    return pd.Series(saida)
