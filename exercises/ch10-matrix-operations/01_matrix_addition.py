# Soma de matrizes: elemento a elemento, só faz sentido com o mesmo shape
import numpy as np

A = [[1, 2, 3],
     [4, 5, 6]]
B = [[7, 8, 9],
     [1, 2, 3]]


def soma(A, B):
    if len(A) != len(B) or any(len(a) != len(b) for a, b in zip(A, B)):
        raise ValueError("as matrizes precisam ter o mesmo tamanho")
    return [[x + y for x, y in zip(linha_a, linha_b)] for linha_a, linha_b in zip(A, B)]


print("sem NumPy:", soma(A, B))
print("com NumPy:\n", np.array(A) + np.array(B))
