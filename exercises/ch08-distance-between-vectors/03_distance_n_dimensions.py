# A fórmula não depende do número de dimensões. Com NumPy a conta fica vetorizada:
# a diferença é um vetor e a distância é a norma L2 dele.
import numpy as np


def distancia_euclidiana(u, v):
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    if u.shape != v.shape:
        raise ValueError(f"shapes diferentes: {u.shape} e {v.shape}")
    return np.sqrt(np.sum((u - v) ** 2))


print(distancia_euclidiana([0, 0], [3, 4]))                  # 5, o triângulo 3-4-5
print(distancia_euclidiana([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]))

# conferindo com a função pronta do NumPy
a, b = np.random.default_rng(42).random((2, 100))
print(np.isclose(distancia_euclidiana(a, b), np.linalg.norm(a - b)))
