# Matrix product: (m x n) @ (n x p) = (m x p)
# Each element c_ij is the dot product of row i of A with column j of B.
import numpy as np


def multiply(A, B):
    if len(A[0]) != len(B):
        raise ValueError(f"columns of A ({len(A[0])}) differ from rows of B ({len(B)})")
    C = [[0] * len(B[0]) for _ in range(len(A))]
    for i in range(len(A)):
        for j in range(len(B[0])):
            for k in range(len(B)):
                C[i][j] += A[i][k] * B[k][j]
    return C


def multiply_zip(A, B):
    # zip(*B) walks through B column by column
    return [[sum(a * b for a, b in zip(row, column)) for column in zip(*B)] for row in A]


A = [[1, 2, 3],
     [4, 5, 6]]          # 2 x 3
B = [[7, 8],
     [9, 10],
     [11, 12]]           # 3 x 2

print(multiply(A, B))
print(multiply_zip(A, B))
print(np.array(A) @ np.array(B))

# Order matters: B @ A exists (3 x 3) but it is a different matrix
print(np.array(B) @ np.array(A))

try:
    multiply(A, A)
except ValueError as error:
    print("Error:", error)
