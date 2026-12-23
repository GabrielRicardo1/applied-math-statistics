# One free analysis per month, drawn among 5 sectors with equal chance.
# "Probability of each sector being chosen over a year" has three readings,
# and I compute all three.
import numpy as np
from scipy.stats import binom

sectors = ['technology', 'healthcare', 'finance', 'energy', 'retail']
p = 1 / len(sectors)
months = 12

print(f"in any given month: {p:.0%} for each sector")
print(f"expected times in the year: {months * p:.1f} for each sector")
print(f"chance of being chosen at least once in the year: {1 - (1 - p) ** months:.2%}")

# The number of times a sector is drawn in the year is binomial(12, 1/5)
for k in range(6):
    print(f"  drawn exactly {k} times: {binom.pmf(k, months, p):.2%}")

# Check by simulation
rng = np.random.default_rng(0)
years = rng.integers(0, len(sectors), size=(100_000, months))
print("simulation, at least once:", (years == 0).any(axis=1).mean())
