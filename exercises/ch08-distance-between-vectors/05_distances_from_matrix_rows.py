# Distance from each row of a matrix to a reference vector.
# This is what KNN does to find the neighbors of a new point.
import numpy as np


def distances_loop(matrix, reference):
    result = []
    for row in matrix:
        result.append(float(np.linalg.norm(np.subtract(row, reference))))
    return result


def distances_vectorized(matrix, reference):
    # broadcasting: the reference (n,) is subtracted from every row of the matrix (m, n)
    return np.linalg.norm(np.asarray(matrix) - np.asarray(reference), axis=1)


customers = [
    [25, 3000, 1],
    [40, 8000, 3],
    [33, 5000, 2],
    [58, 12000, 0],
]
new_customer = [30, 4500, 2]

print(distances_loop(customers, new_customer))
print(distances_vectorized(customers, new_customer))

# The second column (income) dominates the distance because it is on a much larger scale.
# After standardizing each column (mean 0, standard deviation 1) they all carry similar weight.
m = np.asarray(customers, dtype=float)
mean, std = m.mean(axis=0), m.std(axis=0)
print(distances_vectorized((m - mean) / std, (np.asarray(new_customer) - mean) / std))
