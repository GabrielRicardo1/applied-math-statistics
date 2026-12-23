# 100 emails with a 20% open rate: chance of at least 25 opens
from scipy.stats import binom, norm

n, p = 100, 0.20
prob = binom.sf(24, n, p)   # P(X >= 25) = P(X > 24)
print(f"P(X >= 25) = {prob:.4f}")

# Common mistake: binom.sf(25, ...) gives P(X > 25) and leaves 25 out
print(f"P(X > 25)  = {binom.sf(25, n, p):.4f}")

# Normal approximation with continuity correction, for comparison
mean, sd = n * p, (n * p * (1 - p)) ** 0.5
print(f"normal approximation: {norm.sf(24.5, mean, sd):.4f}")
print(f"expected: {mean:.0f} opens, standard deviation {sd:.0f}")
