# Euclidean distance between two vectors of the same dimension
# d(u, v) = square root of the sum of (u_i - v_i)^2
import math


def euclidean_distance(u, v):
    total = 0
    for a, b in zip(u, v):
        total += (a - b) ** 2
    return math.sqrt(total)


u = [1, 2, 3]
v = [4, 5, 6]

# every coordinate differs by 3, so d = sqrt(3 * 9) = sqrt(27)
print(euclidean_distance(u, v))
