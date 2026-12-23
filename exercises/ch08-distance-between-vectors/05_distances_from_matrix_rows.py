# Distância de cada linha de uma matriz até um vetor de referência.
# É o que um KNN faz para achar os vizinhos de um ponto novo.
import numpy as np


def distancias_loop(matriz, referencia):
    resultado = []
    for linha in matriz:
        resultado.append(float(np.linalg.norm(np.subtract(linha, referencia))))
    return resultado


def distancias_vetorizado(matriz, referencia):
    # broadcasting: a referência (n,) é subtraída de cada linha da matriz (m, n)
    return np.linalg.norm(np.asarray(matriz) - np.asarray(referencia), axis=1)


clientes = [
    [25, 3000, 1],
    [40, 8000, 3],
    [33, 5000, 2],
    [58, 12000, 0],
]
novo_cliente = [30, 4500, 2]

print(distancias_loop(clientes, novo_cliente))
print(distancias_vetorizado(clientes, novo_cliente))

# A segunda coluna (renda) domina a distância porque está numa escala muito maior.
# Padronizando cada coluna (média 0, desvio 1) todas passam a pesar parecido.
m = np.asarray(clientes, dtype=float)
media, desvio = m.mean(axis=0), m.std(axis=0)
print(distancias_vetorizado((m - media) / desvio, (np.asarray(novo_cliente) - media) / desvio))
