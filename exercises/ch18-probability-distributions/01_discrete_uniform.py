# Uma análise gratuita por mês, sorteada entre 5 setores com a mesma chance.
# "Probabilidade de cada setor ser escolhido ao longo de um ano" admite três leituras,
# e calculo as três.
import numpy as np
from scipy.stats import binom

setores = ['tecnologia', 'saúde', 'finanças', 'energia', 'varejo']
p = 1 / len(setores)
meses = 12

print(f"em um mês qualquer: {p:.0%} para cada setor")
print(f"vezes esperadas no ano: {meses * p:.1f} para cada setor")
print(f"chance de ser escolhido pelo menos uma vez no ano: {1 - (1 - p) ** meses:.2%}")

# O número de vezes que um setor sai no ano é binomial(12, 1/5)
for k in range(6):
    print(f"  sair exatamente {k} vezes: {binom.pmf(k, meses, p):.2%}")

# Conferência por simulação
rng = np.random.default_rng(0)
anos = rng.integers(0, len(setores), size=(100_000, meses))
print("simulação, pelo menos uma vez:", (anos == 0).any(axis=1).mean())
