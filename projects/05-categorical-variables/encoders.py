"""Codificação de variáveis categóricas escrita à mão: one-hot, ordinal e
target encoding com validação cruzada interna. Mais o V de Cramér para medir
associação entre duas categóricas."""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


class OneHot:
    """Uma coluna 0/1 por categoria. Com descartar_primeira=True, a primeira
    categoria vista no treino vira a referência e não ganha coluna.

    As categorias ficam fixas no fit: no transform, uma categoria nova vira
    tudo zero e a ordem das colunas não depende do lote recebido."""

    def __init__(self, descartar_primeira=True):
        self.descartar_primeira = descartar_primeira

    def fit(self, df):
        self.categorias_ = {c: sorted(df[c].unique()) for c in df.columns}
        return self

    def colunas(self):
        nomes = []
        for c, cats in self.categorias_.items():
            usadas = cats[1:] if self.descartar_primeira else cats
            nomes += [f'{c}_{v}' for v in usadas]
        return nomes

    def transform(self, df):
        blocos = []
        for c, cats in self.categorias_.items():
            usadas = cats[1:] if self.descartar_primeira else cats
            valores = df[c].to_numpy()
            blocos.append(np.column_stack([valores == v for v in usadas]).astype(float))
        return np.hstack(blocos)

    def fit_transform(self, df):
        return self.fit(df).transform(df)


class Ordinal:
    """Troca cada categoria pela sua posição numa ordem informada.

    Sem ordem informada, usa a ordem alfabética, que é o que o OrdinalEncoder
    do scikit-learn faz por padrão. Categoria fora da ordem vira NaN."""

    def __init__(self, ordens=None):
        self.ordens = ordens or {}

    def fit(self, df):
        self.ordens_ = {c: list(self.ordens.get(c, sorted(df[c].unique()))) for c in df.columns}
        return self

    def transform(self, df):
        cols = []
        for c, ordem in self.ordens_.items():
            posicao = {v: i for i, v in enumerate(ordem)}
            cols.append(df[c].map(posicao).astype(float).to_numpy())
        return np.column_stack(cols)

    def fit_transform(self, df):
        return self.fit(df).transform(df)


def _medias_suavizadas(x, y, media_global, m):
    """Média do alvo por categoria puxada para a média global.

    (soma + m * media_global) / (n + m): categoria com poucas linhas fica
    perto da média global, categoria com muitas fica perto da própria média."""
    g = pd.DataFrame({'x': x, 'y': y}).groupby('x')['y'].agg(['sum', 'count'])
    return (g['sum'] + m * media_global) / (g['count'] + m)


class TargetEncoding:
    """Troca cada categoria pela média do alvo naquela categoria.

    No fit_transform do treino, cada linha recebe a média calculada nas outras
    dobras (cross-fitting), para que o próprio alvo da linha não entre no valor
    que a descreve. No transform de dados novos, usa as médias do treino todo.
    Categoria nova recebe a média global."""

    def __init__(self, suavizacao=10, dobras=5, semente=0):
        self.suavizacao = suavizacao
        self.dobras = dobras
        self.semente = semente

    def fit(self, df, y):
        y = np.asarray(y, dtype=float)
        self.media_global_ = y.mean()
        self.medias_ = {c: _medias_suavizadas(df[c].to_numpy(), y, self.media_global_, self.suavizacao)
                        for c in df.columns}
        return self

    def transform(self, df):
        return np.column_stack([
            df[c].map(self.medias_[c]).astype(float).fillna(self.media_global_).to_numpy()
            for c in self.medias_
        ])

    def fit_transform(self, df, y):
        y = np.asarray(y, dtype=float)
        self.fit(df, y)
        saida = np.empty((len(df), df.shape[1]))
        dobra = np.random.default_rng(self.semente).permutation(len(df)) % self.dobras
        for k in range(self.dobras):
            treino, fora = dobra != k, dobra == k
            media = y[treino].mean()
            for j, c in enumerate(df.columns):
                medias = _medias_suavizadas(df[c].to_numpy()[treino], y[treino], media, self.suavizacao)
                saida[fora, j] = df[c].iloc[fora].map(medias).astype(float).fillna(media).to_numpy()
        return saida


def target_encoding_ingenuo(df, y, suavizacao=10):
    """A versão com vazamento: a média de cada categoria inclui o alvo da
    própria linha. Serve só para mostrar o problema."""
    y = np.asarray(y, dtype=float)
    return TargetEncoding(suavizacao).fit(df, y).transform(df)


def v_cramer(a, b):
    """V de Cramér entre duas categóricas: 0 sem associação, 1 associação total.

    V = sqrt(chi2 / (n * (min(linhas, colunas) - 1)))"""
    tabela = pd.crosstab(a, b)
    chi2 = chi2_contingency(tabela, correction=False)[0]
    n = tabela.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(tabela.shape) - 1))))
