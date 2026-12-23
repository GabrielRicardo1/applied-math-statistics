# Matrix addition: element by element, only defined for the same shape
import numpy as np

A = [[1, 2, 3],
     [4, 5, 6]]
B = [[7, 8, 9],
     [1, 2, 3]]


def add(A, B):
    if len(A) != len(B) or any(len(a) != len(b) for a, b in zip(A, B)):
        raise ValueError("the matrices must have the same shape")
    return [[x + y for x, y in zip(row_a, row_b)] for row_a, row_b in zip(A, B)]


print("without NumPy:", add(A, B))
print("with NumPy:\n", np.array(A) + np.array(B))
