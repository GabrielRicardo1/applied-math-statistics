"""Funções do Projeto 7: integral numérica de uma densidade e comparação de uma
amostra real com a distribuição normal (regra empírica, caudas e esperas entre
eventos)."""

import numpy as np
import pandas as pd
from scipy import stats


def integral(f, a, b, n=1000):
    """Regra de Simpson com n subintervalos (n é arredondado para par)."""
    n += n % 2
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())


def soma_riemann(f, a, b, n):
    """Soma de retângulos pelo ponto médio, a forma mais simples de aproximar a área."""
    largura = (b - a) / n
    meios = a + largura * (np.arange(n) + 0.5)
    return (f(meios) * largura).sum()


def regra_empirica(x, ks=(1, 2, 3, 4, 5)):
    """Fração da amostra a até k desvios da média, contra o que a normal prevê."""
    x = np.asarray(x, dtype=float)
    z = (x - x.mean()) / x.std(ddof=1)
    linhas = []
    for k in ks:
        fora = int((np.abs(z) > k).sum())
        linhas.append({'k': k,
                       'dentro (amostra)': (np.abs(z) <= k).mean(),
                       'dentro (normal)': 2 * stats.norm.cdf(k) - 1,
                       'fora (dias)': fora,
                       'fora (esperado na normal)': len(z) * 2 * stats.norm.sf(k)})
    return pd.DataFrame(linhas).set_index('k')


def quantis_cauda(x, niveis=(0.05, 0.01, 0.001)):
    """Quantis da cauda esquerda: histórico, normal e t de Student ajustadas à amostra."""
    x = np.asarray(x, dtype=float)
    media, dp = x.mean(), x.std(ddof=1)
    gl, loc, escala = stats.t.fit(x)
    return pd.DataFrame({
        'histórico': [np.quantile(x, a) for a in niveis],
        'normal': [stats.norm.ppf(a, media, dp) for a in niveis],
        't de Student': [stats.t.ppf(a, gl, loc, escala) for a in niveis],
    }, index=pd.Index(niveis, name='nível'))


def esperas(eventos):
    """Número de períodos entre eventos consecutivos de uma série booleana."""
    posicoes = np.flatnonzero(np.asarray(eventos, dtype=bool))
    return np.diff(posicoes)
