# Produto de matrizes: (m x n) @ (n x p) = (m x p)
# Cada elemento c_ij é o produto escalar da linha i de A com a coluna j de B.
import numpy as np


def multiplicar(A, B):
    if len(A[0]) != len(B):
        raise ValueError(f"colunas de A ({len(A[0])}) diferente de linhas de B ({len(B)})")
    C = [[0] * len(B[0]) for _ in range(len(A))]
    for i in range(len(A)):
        for j in range(len(B[0])):
            for k in range(len(B)):
                C[i][j] += A[i][k] * B[k][j]
    return C


def multiplicar_zip(A, B):
    # zip(*B) percorre B por colunas
    return [[sum(a * b for a, b in zip(linha, coluna)) for coluna in zip(*B)] for linha in A]


A = [[1, 2, 3],
     [4, 5, 6]]          # 2 x 3
B = [[7, 8],
     [9, 10],
     [11, 12]]           # 3 x 2

print(multiplicar(A, B))
print(multiplicar_zip(A, B))
print(np.array(A) @ np.array(B))

# A ordem importa: B @ A existe (3 x 3) mas é outra matriz
print(np.array(B) @ np.array(A))

try:
    multiplicar(A, A)
except ValueError as erro:
    print("Erro:", erro)
