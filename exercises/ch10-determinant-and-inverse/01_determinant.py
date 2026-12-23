# Determinant of the 3x3 matrix with 1 to 9
import numpy as np

M = [[1, 2, 3],
     [4, 5, 6],
     [7, 8, 9]]

det = np.linalg.det(M)
print(det)

# The third row is 2 * (second) - (first), so the determinant is 0.
# Here it came out as 0.0, but NumPy computes it through an LU decomposition in floating point and,
# depending on the version and the linear algebra library, something like 6.66e-16 is common.
# That is why the check uses a tolerance (np.isclose) instead of == 0.
print("determinant is zero?", np.isclose(det, 0))
print("matrix rank:", np.linalg.matrix_rank(M))
