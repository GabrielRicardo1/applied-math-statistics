# Uma matriz só tem inversa se o determinante for diferente de zero
import numpy as np

M = np.array([[1, 1, 1],
              [2, 2, 2],
              [3, 3, 3]])

det = np.linalg.det(M)
print("determinante:", det)

# As linhas são múltiplas umas das outras: o posto é 1, a matriz achata o espaço 3D numa reta.
print("posto:", np.linalg.matrix_rank(M))
print("tem inversa?", not np.isclose(det, 0))
