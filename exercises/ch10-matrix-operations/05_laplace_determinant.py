# Determinant by Laplace expansion along the first row (recursive).
# det(M) = sum of (-1)^j * m_0j * det(minor_0j)
import time

import numpy as np


def minor(M, i, j):
    return [row[:j] + row[j + 1:] for k, row in enumerate(M) if k != i]


def determinant(M):
    n = len(M)
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    return sum((-1) ** j * M[0][j] * determinant(minor(M, 0, j)) for j in range(n))


M = [[6, 1, 1],
     [4, -2, 5],
     [2, 8, 7]]

print("Laplace:", determinant(M))
print("NumPy:  ", np.linalg.det(M))

# Laplace takes on the order of n! operations. NumPy uses an LU decomposition, on the order of n^3.
rng = np.random.default_rng(0)
for n in (6, 8, 9):
    X = rng.integers(-5, 5, (n, n)).tolist()
    t = time.perf_counter()
    d = determinant(X)
    print(f"n={n}: {d} in {time.perf_counter() - t:.3f}s (NumPy: {np.linalg.det(X):.1f})")
