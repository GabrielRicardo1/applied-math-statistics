import numpy as np

M = np.array([[1, 0, 2, -1],
              [3, 0, 0, 5],
              [2, 1, 4, -3],
              [1, 0, 5, 0]])

det = np.linalg.det(M)
print("determinant:", round(det, 6))

if np.isclose(det, 0):
    print("singular matrix, no inverse")
else:
    inv = np.linalg.inv(M)
    print(inv.round(4))
    print("is M @ inv the identity?", np.allclose(M @ inv, np.eye(4)))

# In practice the inverse is almost never computed to solve M x = b.
# np.linalg.solve solves the system directly, faster and with less numerical error.
b = np.array([1, 2, 3, 4])
print(np.linalg.solve(M, b), inv @ b)
