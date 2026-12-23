# A matrix has an inverse only if its determinant is nonzero
import numpy as np

M = np.array([[1, 1, 1],
              [2, 2, 2],
              [3, 3, 3]])

det = np.linalg.det(M)
print("determinant:", det)

# The rows are multiples of each other: the rank is 1, and the matrix flattens 3D space onto a line.
print("rank:", np.linalg.matrix_rank(M))
print("invertible?", not np.isclose(det, 0))
