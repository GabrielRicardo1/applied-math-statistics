# Traço: soma da diagonal principal de uma matriz quadrada.
# Uma propriedade útil: o traço é igual à soma dos autovalores.
import numpy as np


def traco(M):
    if any(len(linha) != len(M) for linha in M):
        raise ValueError("o traço só existe para matriz quadrada")
    return sum(M[i][i] for i in range(len(M)))


M = [[2, 1, 0],
     [1, 3, 1],
     [0, 1, 4]]

print("sem NumPy:", traco(M))
print("com NumPy:", np.trace(M))
print("soma dos autovalores:", np.linalg.eigvals(M).sum().real.round(10))
