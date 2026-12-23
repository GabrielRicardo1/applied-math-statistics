# The formula does not depend on the number of dimensions. With NumPy the computation is vectorized:
# the difference is a vector and the distance is its L2 norm.
import numpy as np


def euclidean_distance(u, v):
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    if u.shape != v.shape:
        raise ValueError(f"different shapes: {u.shape} and {v.shape}")
    return np.sqrt(np.sum((u - v) ** 2))


print(euclidean_distance([0, 0], [3, 4]))                  # 5, the 3-4-5 triangle
print(euclidean_distance([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]))

# checking against NumPy's built-in function
a, b = np.random.default_rng(42).random((2, 100))
print(np.isclose(euclidean_distance(a, b), np.linalg.norm(a - b)))
