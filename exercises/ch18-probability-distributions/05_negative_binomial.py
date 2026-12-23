# Cada teste de QA passa com 80% de chance. Chance de precisar de exatamente 5 testes.
#
# O enunciado diz "3 testes consecutivos com sucesso", mas a distribuição do capítulo
# (binomial negativa) conta o 3º sucesso, consecutivo ou não. As duas leituras dão
# respostas diferentes, então resolvo as duas e confiro por simulação.
from itertools import product
from math import comb

import numpy as np
from scipy.stats import nbinom

p, r, n = 0.8, 3, 5

# Leitura 1: o 3º sucesso acontece no 5º teste (2 falhas em qualquer lugar dos 4 primeiros)
formula = comb(n - 1, r - 1) * p ** r * (1 - p) ** (n - r)
print(f"3º sucesso no 5º teste: {formula:.4f} (scipy: {nbinom.pmf(n - r, r, p):.4f})")


# Leitura 2: a primeira sequência de 3 sucessos seguidos termina no 5º teste
def primeira_sequencia(resultados, tamanho=3):
    seguidos = 0
    for i, ok in enumerate(resultados, start=1):
        seguidos = seguidos + 1 if ok else 0
        if seguidos == tamanho:
            return i
    return None


exata = sum(
    np.prod([p if ok else 1 - p for ok in seq])
    for seq in product([True, False], repeat=n)
    if primeira_sequencia(seq) == n
)
print(f"3 sucessos seguidos completados no 5º teste: {exata:.4f}")
# Só acontece com falha no 2º teste e sucesso no 3º, 4º e 5º: 0,2 * 0,8^3 = 0,1024

rng = np.random.default_rng(0)
amostras = rng.random((200_000, 10)) < p
# leitura 1: 3 sucessos até o 5º teste e o 5º foi um deles
terceiro_no_quinto = (amostras[:, :n].sum(axis=1) == r) & amostras[:, n - 1]
print("simulação, leitura 1:", terceiro_no_quinto.mean())
print("simulação, leitura 2:", np.mean([primeira_sequencia(a) == n for a in amostras[:50_000]]))
