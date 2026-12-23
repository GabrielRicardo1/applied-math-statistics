# Cada teste com usuário tem 10% de chance de feedback positivo.
# Chance de o primeiro positivo vir só no 5º teste: 4 negativos e depois 1 positivo.
from scipy.stats import geom

p = 0.10
print(f"fórmula: {(1 - p) ** 4 * p:.4f}")
print(f"scipy:   {geom.pmf(5, p):.4f}")
print(f"testes esperados até o primeiro positivo: {1 / p:.0f}")
print(f"chance de precisar de mais de 20 testes: {geom.sf(20, p):.2%}")
