"""Funções do Projeto 8: VIF escrito à mão (com e sem constante), Durbin-Watson
e a bateria de testes das suposições da regressão linear, cada teste com o nome
da suposição que ele de fato testa."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.stats.api as sms
from scipy import stats

DADOS = Path(__file__).parent / 'dados'

# o que cada coluna do dataset do curso é no Boston Housing original
ORIGINAL = {
    'taxa_criminalidade': 'CRIM', 'proporcao_lotes': 'ZN', 'proporcao_empresas': 'INDUS',
    'rio_no_bairro': 'CHAS', 'taxa_poluicao': 'NOX', 'numero_medio_quartos_por_residencia': 'RM',
    'idade_media_residencias': 'AGE', 'distancia_centro': 'DIS', 'index_acessibilidade': 'RAD',
    'imposto_residencial': 'TAX', 'taxa_professores': 'PTRATIO', 'consumo_medio_energia': 'B',
    'taxa_desabrigados': 'LSTAT', 'taxa_ocupacao': 'MEDV',
}


def carregar():
    return pd.read_csv(DADOS / 'imoveis.csv')


def vif(X, constante=True):
    """VIF de cada coluna: 1 / (1 - R²) da regressão dela nas outras.

    Com constante=False, a regressão auxiliar não tem intercepto e o R² é o
    não centrado, que é a conta que o material fez sem perceber."""
    A = np.asarray(X, dtype=float)
    valores = []
    for j in range(A.shape[1]):
        alvo = A[:, j]
        outras = np.delete(A, j, axis=1)
        if constante:
            outras = np.column_stack([np.ones(len(A)), outras])
        coef, *_ = np.linalg.lstsq(outras, alvo, rcond=None)
        residuo = alvo - outras @ coef
        total = ((alvo - alvo.mean()) ** 2).sum() if constante else (alvo ** 2).sum()
        valores.append(total / (residuo ** 2).sum())
    nomes = X.columns if hasattr(X, 'columns') else range(A.shape[1])
    return pd.Series(valores, index=nomes, name='VIF')


def durbin_watson(residuos):
    """Soma dos quadrados das diferenças sobre a soma dos quadrados. Perto de 2,
    sem autocorrelação; perto de 0, resíduos vizinhos parecidos."""
    e = np.asarray(residuos, dtype=float)
    return (np.diff(e) ** 2).sum() / (e ** 2).sum()


def diagnostico(modelo):
    """Testes das suposições de um OLS já ajustado. O rainbow ordena pela
    distância ao centro dos dados, que não depende da ordem das linhas; o
    Durbin-Watson usa a ordem em que os resíduos estão. Devolve o p-valor de
    cada teste (o DW não tem p-valor, vai o valor)."""
    resid, exog = modelo.resid, modelo.model.exog
    return pd.Series({
        'linearidade (rainbow), p-valor': sms.linear_rainbow(modelo, use_distance=True)[1],
        'variância constante (Breusch-Pagan), p-valor': sms.het_breuschpagan(resid, exog)[1],
        'normalidade (Jarque-Bera), p-valor': stats.jarque_bera(resid).pvalue,
        'independência (Durbin-Watson), valor': durbin_watson(resid),
    })


def efeito_percentual(coef):
    """Num modelo com o alvo em log, o coeficiente b vira exp(b) - 1 de variação."""
    return np.expm1(coef)
