# Média de 12 pedidos por hora: chance de exatamente 15 numa hora
from scipy.stats import poisson

lam = 12
print(f"P(X = 15) = {poisson.pmf(15, lam):.4f}")

# Para dimensionar a operação, a pergunta útil costuma ser "quantos pedidos cobrem 95% das horas"
for q in (0.90, 0.95, 0.99):
    print(f"em {q:.0%} das horas chegam no máximo {poisson.ppf(q, lam):.0f} pedidos")
print(f"P(X > 15) = {poisson.sf(15, lam):.4f}")
