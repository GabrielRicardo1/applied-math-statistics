# Inversa de uma 2x2 sem NumPy:
# [[a, b], [c, d]]^-1 = 1/det * [[d, -b], [-c, a]]


def inversa_2x2(M):
    (a, b), (c, d) = M
    det = a * d - b * c
    if det == 0:
        raise ValueError("matriz singular, não tem inversa")
    return [[d / det, -b / det],
            [-c / det, a / det]]


M = [[4, 7],
     [2, 6]]
inv = inversa_2x2(M)
print(inv)

# conferindo: M @ inv tem que dar a identidade
produto = [[sum(M[i][k] * inv[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
print(produto)
