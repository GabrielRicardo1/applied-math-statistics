import numpy as np

M = np.array([[1, 0, 2, -1],
              [3, 0, 0, 5],
              [2, 1, 4, -3],
              [1, 0, 5, 0]])

det = np.linalg.det(M)
print("determinante:", round(det, 6))

if np.isclose(det, 0):
    print("matriz singular, não tem inversa")
else:
    inv = np.linalg.inv(M)
    print(inv.round(4))
    print("M @ inv é a identidade?", np.allclose(M @ inv, np.eye(4)))

# Na prática quase nunca se calcula a inversa para resolver M x = b.
# np.linalg.solve resolve o sistema direto, mais rápido e com menos erro numérico.
b = np.array([1, 2, 3, 4])
print(np.linalg.solve(M, b), inv @ b)
