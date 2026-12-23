# Determinante por expansão de Laplace na primeira linha (recursivo).
# det(M) = soma de (-1)^j * m_0j * det(menor_0j)
import time

import numpy as np


def menor(M, i, j):
    return [linha[:j] + linha[j + 1:] for k, linha in enumerate(M) if k != i]


def determinante(M):
    n = len(M)
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    return sum((-1) ** j * M[0][j] * determinante(menor(M, 0, j)) for j in range(n))


M = [[6, 1, 1],
     [4, -2, 5],
     [2, 8, 7]]

print("Laplace:", determinante(M))
print("NumPy:  ", np.linalg.det(M))

# Laplace faz da ordem de n! operações. O NumPy usa decomposição LU, da ordem de n^3.
rng = np.random.default_rng(0)
for n in (6, 8, 9):
    X = rng.integers(-5, 5, (n, n)).tolist()
    t = time.perf_counter()
    d = determinante(X)
    print(f"n={n}: {d} em {time.perf_counter() - t:.3f}s (NumPy: {np.linalg.det(X):.1f})")
