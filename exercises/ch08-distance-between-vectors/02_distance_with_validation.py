# Same function, but rejecting vectors of different lengths.
# Without the check, zip would silently truncate the longer vector and the result would be wrong.
import math


def euclidean_distance(u, v):
    if len(u) != len(v):
        raise ValueError(f"vectors have different dimensions: {len(u)} and {len(v)}")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(u, v)))


print(euclidean_distance([1, 2, 3], [4, 5, 6]))

try:
    euclidean_distance([1, 2, 3], [4, 5])
except ValueError as error:
    print("Error:", error)
