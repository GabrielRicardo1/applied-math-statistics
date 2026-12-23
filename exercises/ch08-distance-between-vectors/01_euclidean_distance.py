# Distância euclidiana entre dois vetores de mesma dimensão
# d(u, v) = raiz da soma de (u_i - v_i)^2
import math


def distancia_euclidiana(u, v):
    soma = 0
    for a, b in zip(u, v):
        soma += (a - b) ** 2
    return math.sqrt(soma)


u = [1, 2, 3]
v = [4, 5, 6]

# cada coordenada difere em 3, então d = raiz(3 * 9) = raiz(27)
print(distancia_euclidiana(u, v))
