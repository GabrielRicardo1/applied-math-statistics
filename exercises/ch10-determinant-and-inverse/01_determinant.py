# Determinante da matriz 3x3 de 1 a 9
import numpy as np

M = [[1, 2, 3],
     [4, 5, 6],
     [7, 8, 9]]

det = np.linalg.det(M)
print(det)

# A terceira linha é 2 * (segunda) - (primeira), então o determinante é 0.
# Aqui saiu 0.0, mas o NumPy calcula por decomposição LU em ponto flutuante e, dependendo
# da versão e da biblioteca de álgebra linear, é comum sair algo como 6.66e-16.
# Por isso a checagem usa tolerância (np.isclose) em vez de == 0.
print("determinante é zero?", np.isclose(det, 0))
print("posto da matriz:", np.linalg.matrix_rank(M))
