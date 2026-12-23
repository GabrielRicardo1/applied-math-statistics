"""PCA a partir da matriz de covariância, com autovalores e autovetores do NumPy."""
import numpy as np


class PCA:
    def __init__(self, n_componentes=None, padronizar=True):
        self.n_componentes = n_componentes
        self.padronizar = padronizar

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.media = X.mean(axis=0)
        self.escala = X.std(axis=0, ddof=1) if self.padronizar else np.ones(X.shape[1])
        Z = (X - self.media) / self.escala
        cov = Z.T @ Z / (len(Z) - 1)
        # eigh: para matriz simétrica, autovalores reais e autovetores ortonormais (em ordem crescente)
        autovalores, autovetores = np.linalg.eigh(cov)
        ordem = np.argsort(autovalores)[::-1]
        autovalores = np.clip(autovalores[ordem], 0, None)   # os "zeros" saem como -1e-15
        autovetores = autovetores[:, ordem]
        # o sinal de um autovetor é arbitrário; fixo o maior componente de cada um como positivo
        sinais = np.sign(autovetores[np.abs(autovetores).argmax(axis=0), range(autovetores.shape[1])])
        autovetores = autovetores * sinais
        k = self.n_componentes or X.shape[1]
        self.covariancia = cov
        self.autovalores = autovalores
        self.variancia_explicada = autovalores / autovalores.sum()
        self.componentes = autovetores[:, :k]
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.media) / self.escala @ self.componentes

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, scores):
        return scores @ self.componentes.T * self.escala + self.media

    def n_para(self, fracao):
        """Quantos componentes são necessários para explicar a fração pedida da variância."""
        return int(np.searchsorted(np.cumsum(self.variancia_explicada), fracao - 1e-12) + 1)
