# Each user test has a 10% chance of positive feedback.
# Chance that the first positive comes only on the 5th test: 4 negatives and then 1 positive.
from scipy.stats import geom

p = 0.10
print(f"formula: {(1 - p) ** 4 * p:.4f}")
print(f"scipy:   {geom.pmf(5, p):.4f}")
print(f"expected tests until the first positive: {1 / p:.0f}")
print(f"chance of needing more than 20 tests: {geom.sf(20, p):.2%}")
