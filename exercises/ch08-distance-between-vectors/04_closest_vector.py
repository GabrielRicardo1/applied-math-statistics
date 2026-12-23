# Qual de dois vetores está mais perto de um vetor de referência
import numpy as np


def mais_proximo(referencia, v1, v2):
    d1 = np.linalg.norm(np.subtract(referencia, v1))
    d2 = np.linalg.norm(np.subtract(referencia, v2))
    print(f"distância até v1: {d1:.3f}")
    print(f"distância até v2: {d2:.3f}")
    if np.isclose(d1, d2):
        return "empate"
    return "v1" if d1 < d2 else "v2"


print(mais_proximo([1, 2, 3], [2, 3, 4], [10, 10, 10]))
