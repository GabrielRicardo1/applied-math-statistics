# Trace: sum of the main diagonal of a square matrix.
# A useful property: the trace equals the sum of the eigenvalues.
import numpy as np


def trace(M):
    if any(len(row) != len(M) for row in M):
        raise ValueError("the trace is only defined for a square matrix")
    return sum(M[i][i] for i in range(len(M)))


M = [[2, 1, 0],
     [1, 3, 1],
     [0, 1, 4]]

print("without NumPy:", trace(M))
print("with NumPy:", np.trace(M))
print("sum of the eigenvalues:", np.linalg.eigvals(M).sum().real.round(10))
