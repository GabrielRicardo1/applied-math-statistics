"""Volatilidade diária a partir da máxima e da mínima do pregão, e os modelos
de referência para prevê-la: passeio aleatório, EWMA e HAR.

As cotações vêm do Lastro, a plataforma de dados de mercado que montei a partir
do COTAHIST oficial da B3: https://gabrielricardo1.github.io/lastro/"""

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL_LASTRO = 'https://gabrielricardo1.github.io/lastro/data/ativos/{}.json'
DADOS = Path(__file__).parent / 'dados'
DIAS_UTEIS = 252


def baixar_cotacoes(ticker='BOVA11', destino=None):
    with urllib.request.urlopen(URL_LASTRO.format(ticker), timeout=60) as r:
        bruto = json.load(r)['cotacoes']
    df = pd.DataFrame(bruto['dados'], columns=bruto['colunas'])
    df['data'] = pd.to_datetime(df['data'])
    if destino:
        df.to_csv(destino, index=False)
    return df


def carregar(ticker='BOVA11'):
    return pd.read_csv(DADOS / f'{ticker.lower()}.csv', parse_dates=['data'])


def variancia_parkinson(maxima, minima):
    """Estimador de Parkinson (1980): ln(H/L)^2 / (4 ln 2).

    Usa a amplitude do dia em vez do fechamento contra fechamento, e por isso
    é bem menos ruidoso que o retorno ao quadrado."""
    return np.log(np.asarray(maxima) / np.asarray(minima)) ** 2 / (4 * np.log(2))


def montar_base(cotacoes):
    """Uma linha por pregão com o retorno e a log-variância de Parkinson.

    Dias com máxima igual à mínima (variância zero) recebem o menor valor
    positivo da série, para o log existir."""
    df = cotacoes[['data', 'maxima', 'minima', 'fechamento_ajustado']].copy()
    df['retorno'] = np.log(df['fechamento_ajustado']).diff()
    var = variancia_parkinson(df['maxima'], df['minima'])
    var = np.where(var > 0, var, var[var > 0].min())
    df['log_var'] = np.log(var)
    return df.dropna().reset_index(drop=True)


def vol_anual(log_var):
    """Log-variância diária -> volatilidade anualizada."""
    return np.sqrt(np.exp(log_var) * DIAS_UTEIS)


def atributos_har(log_var):
    """Médias da log-variância em 1, 5 e 22 pregões (dia, semana, mês).

    O HAR de Corsi (2009) prevê a volatilidade de amanhã com essas três
    médias: os participantes de horizontes diferentes deixam marcas em
    escalas de tempo diferentes."""
    s = pd.Series(log_var)
    return np.c_[s, s.rolling(5).mean(), s.rolling(22).mean()]


class HAR:
    """log_var[t+1] = b0 + b1 * dia + b2 * semana + b3 * mês, por mínimos quadrados."""

    def fit(self, A, y):
        self.coef_ = np.linalg.lstsq(np.c_[np.ones(len(A)), A], y, rcond=None)[0]
        return self

    def predict(self, A):
        return np.c_[np.ones(len(A)), A] @ self.coef_


def ewma(log_var, lam=0.94):
    """Média exponencial da variância (RiskMetrics), em log, para comparar na mesma escala."""
    var = pd.Series(np.exp(log_var)).ewm(alpha=1 - lam, adjust=False).mean()
    return np.log(var.to_numpy())


def qlike(log_var_real, log_var_prevista):
    """Perda QLIKE: real/previsto - ln(real/previsto) - 1.

    É a perda padrão para comparar previsões de variância: pune mais subestimar
    o risco do que superestimar, e é zero quando a previsão é exata."""
    r = np.exp(np.asarray(log_var_real) - np.asarray(log_var_prevista))
    return float(np.mean(r - np.log(r) - 1))
