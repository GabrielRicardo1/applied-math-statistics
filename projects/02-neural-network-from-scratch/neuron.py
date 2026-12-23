"""Um neurônio com ativação sigmoide, treinado por gradiente descendente só com NumPy.

Matematicamente é uma regressão logística:
    z = X @ w + b          (forward)
    p = sigmoide(z)
    perda = log loss média + (regularizacao / 2) * ||w||^2
    dw = X.T @ (p - y) / n + regularizacao * w    (backward)
    db = média de (p - y)
"""
import json
from pathlib import Path

import numpy as np


def sigmoide(z):
    # o clip evita overflow no exp quando z é muito negativo; fora de [-500, 500] o resultado já é 0 ou 1
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def log_loss(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


class Neuronio:
    def __init__(self, taxa_aprendizado=0.01, iteracoes=1000, regularizacao=0.0):
        self.taxa_aprendizado = taxa_aprendizado
        self.iteracoes = iteracoes
        self.regularizacao = regularizacao
        self.pesos = None
        self.bias = None

    def perda(self, X, y):
        p = sigmoide(X @ self.pesos + self.bias)
        return log_loss(y, p) + self.regularizacao / 2 * self.pesos @ self.pesos

    def gradientes(self, X, y):
        n = X.shape[0]
        p = sigmoide(X @ self.pesos + self.bias)
        erro = p - y
        dw = X.T @ erro / n + self.regularizacao * self.pesos
        db = erro.mean()
        return dw, db

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.pesos = np.zeros(X.shape[1])
        self.bias = 0.0
        self.historico = []
        for _ in range(self.iteracoes):
            self.historico.append(self.perda(X, y))
            dw, db = self.gradientes(X, y)
            self.pesos -= self.taxa_aprendizado * dw
            self.bias -= self.taxa_aprendizado * db
        self.historico.append(self.perda(X, y))
        return self

    def predict_proba(self, X):
        return sigmoide(np.asarray(X, dtype=float) @ self.pesos + self.bias)

    def predict(self, X, limiar=0.5):
        return (self.predict_proba(X) >= limiar).astype(int)

    def salvar(self, caminho, **extras):
        estado = {'pesos': self.pesos.tolist(), 'bias': self.bias,
                  'taxa_aprendizado': self.taxa_aprendizado, 'iteracoes': self.iteracoes,
                  'regularizacao': self.regularizacao, **extras}
        Path(caminho).write_text(json.dumps(estado, indent=2, ensure_ascii=False), encoding='utf-8')

    @classmethod
    def carregar(cls, caminho):
        estado = json.loads(Path(caminho).read_text(encoding='utf-8'))
        modelo = cls(estado.pop('taxa_aprendizado'), estado.pop('iteracoes'), estado.pop('regularizacao'))
        modelo.pesos = np.array(estado.pop('pesos'))
        modelo.bias = estado.pop('bias')
        return modelo, estado
