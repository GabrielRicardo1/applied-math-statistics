# Mesma função, mas recusando vetores de tamanhos diferentes.
# Sem a validação o zip cortaria o vetor maior em silêncio e o resultado sairia errado.
import math


def distancia_euclidiana(u, v):
    if len(u) != len(v):
        raise ValueError(f"vetores com dimensões diferentes: {len(u)} e {len(v)}")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(u, v)))


print(distancia_euclidiana([1, 2, 3], [4, 5, 6]))

try:
    distancia_euclidiana([1, 2, 3], [4, 5])
except ValueError as erro:
    print("Erro:", erro)
