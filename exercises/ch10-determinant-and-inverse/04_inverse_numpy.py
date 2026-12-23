# Inversa 3x3 com NumPy, tratando o caso de matriz singular
import numpy as np


def inverter(M):
    try:
        return np.linalg.inv(M)
    except np.linalg.LinAlgError:
        print("matriz singular, não tem inversa")
        return None


M = np.array([[1, 2, 3],
              [0, 1, 4],
              [5, 6, 0]])
inv = inverter(M)
print(inv)
print(np.allclose(M @ inv, np.eye(3)))

inverter(np.array([[1, 1], [2, 2]]))

# Quase singular: tem inversa, mas qualquer erro pequeno nos dados vira um erro enorme no resultado.
# O número de condição mede isso.
Q = np.array([[1, 1], [1, 1 + 1e-10]])
print("condição:", np.linalg.cond(Q))
print(inverter(Q))
