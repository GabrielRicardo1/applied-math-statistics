# Which of two vectors is closer to a reference vector
import numpy as np


def closest(reference, v1, v2):
    d1 = np.linalg.norm(np.subtract(reference, v1))
    d2 = np.linalg.norm(np.subtract(reference, v2))
    print(f"distance to v1: {d1:.3f}")
    print(f"distance to v2: {d2:.3f}")
    if np.isclose(d1, d2):
        return "tie"
    return "v1" if d1 < d2 else "v2"


print(closest([1, 2, 3], [2, 3, 4], [10, 10, 10]))
