# 3x3 inverse with NumPy, handling the singular case
import numpy as np


def invert(M):
    try:
        return np.linalg.inv(M)
    except np.linalg.LinAlgError:
        print("singular matrix, no inverse")
        return None


M = np.array([[1, 2, 3],
              [0, 1, 4],
              [5, 6, 0]])
inv = invert(M)
print(inv)
print(np.allclose(M @ inv, np.eye(3)))

invert(np.array([[1, 1], [2, 2]]))

# Nearly singular: the inverse exists, but any small error in the data becomes a huge error in the result.
# The condition number measures this.
Q = np.array([[1, 1], [1, 1 + 1e-10]])
print("condition number:", np.linalg.cond(Q))
print(invert(Q))
