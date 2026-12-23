# Inverse of a 2x2 without NumPy:
# [[a, b], [c, d]]^-1 = 1/det * [[d, -b], [-c, a]]


def inverse_2x2(M):
    (a, b), (c, d) = M
    det = a * d - b * c
    if det == 0:
        raise ValueError("singular matrix, no inverse")
    return [[d / det, -b / det],
            [-c / det, a / det]]


M = [[4, 7],
     [2, 6]]
inv = inverse_2x2(M)
print(inv)

# check: M @ inv must give the identity
product = [[sum(M[i][k] * inv[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
print(product)
