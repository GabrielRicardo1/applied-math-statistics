# 100 e-mails com taxa de abertura de 20%: chance de pelo menos 25 aberturas
from scipy.stats import binom, norm

n, p = 100, 0.20
prob = binom.sf(24, n, p)   # P(X >= 25) = P(X > 24)
print(f"P(X >= 25) = {prob:.4f}")

# Erro comum: binom.sf(25, ...) dá P(X > 25) e deixa o 25 de fora
print(f"P(X > 25)  = {binom.sf(25, n, p):.4f}")

# Aproximação normal com correção de continuidade, para comparar
media, dp = n * p, (n * p * (1 - p)) ** 0.5
print(f"aproximação normal: {norm.sf(24.5, media, dp):.4f}")
print(f"esperado: {media:.0f} aberturas, desvio padrão {dp:.0f}")
