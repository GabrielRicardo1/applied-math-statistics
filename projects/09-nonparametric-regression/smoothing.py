"""LOWESS escrito à mão e a escolha da largura da janela por validação cruzada.

Para cada ponto onde se quer a curva, a ideia é: pegar os k vizinhos mais
próximos (k = frac * n), dar peso maior aos mais perto (peso tricúbico) e
ajustar uma reta só com eles. A curva é a junção dessas retas locais. As
iterações de robustez refazem o ajuste dando peso menor aos pontos com resíduo
grande, para que um outlier não puxe a curva."""

import numpy as np


def _tricubo(u):
    u = np.clip(np.abs(u), 0, 1)
    return (1 - u ** 3) ** 3


def _bisquare(u):
    u = np.clip(np.abs(u), 0, 1)
    return (1 - u ** 2) ** 2


def _reta_local(x, y, pesos, x0):
    """Mínimos quadrados ponderados de y em (1, x), avaliado em x0."""
    soma = pesos.sum()
    mx = (pesos * x).sum() / soma
    my = (pesos * y).sum() / soma
    var = (pesos * (x - mx) ** 2).sum()
    if var <= 1e-12 * soma:  # vizinhos todos no mesmo x: fica a média
        return my
    inclinacao = (pesos * (x - mx) * (y - my)).sum() / var
    return my + inclinacao * (x0 - mx)


def lowess(x, y, frac=2 / 3, iteracoes=3, x_avaliar=None):
    """Curva LOWESS de y em x. Devolve os valores ajustados em x_avaliar
    (por padrão, nos próprios x)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    k = max(int(frac * n + 1e-10), 2)
    robustez = np.ones(n)

    def ajustar(pontos):
        saida = np.empty(len(pontos))
        for i, x0 in enumerate(pontos):
            dist = np.abs(x - x0)
            raio = np.partition(dist, k - 1)[k - 1]
            pesos = _tricubo(dist / raio) * robustez if raio > 0 else (dist == 0) * robustez
            if pesos.sum() == 0:  # janela pequena demais: média simples dos k vizinhos
                pesos = (dist <= raio).astype(float)
            saida[i] = _reta_local(x, y, pesos, x0)
        return saida

    for _ in range(iteracoes):
        residuo = y - ajustar(x)
        escala = np.median(np.abs(residuo))
        if escala == 0:
            break
        robustez = _bisquare(residuo / (6 * escala))

    return ajustar(x if x_avaliar is None else np.asarray(x_avaliar, dtype=float))


def erro_validacao(x, y, frac, dobras=5, iteracoes=3):
    """Erro quadrático médio fora da amostra em k dobras intercaladas: cada
    ponto é previsto por uma curva que não o viu."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ordem = np.argsort(x)
    erros = []
    for d in range(dobras):
        teste = ordem[d::dobras]
        treino = np.setdiff1d(ordem, teste)
        previsto = lowess(x[treino], y[treino], frac, iteracoes, x_avaliar=x[teste])
        erros.append((y[teste] - previsto) ** 2)
    return float(np.concatenate(erros).mean())
