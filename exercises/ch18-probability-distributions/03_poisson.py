# Average of 12 orders per hour: chance of exactly 15 in one hour
from scipy.stats import poisson

lam = 12
print(f"P(X = 15) = {poisson.pmf(15, lam):.4f}")

# For capacity planning, the useful question is usually "how many orders cover 95% of the hours"
for q in (0.90, 0.95, 0.99):
    print(f"in {q:.0%} of the hours at most {poisson.ppf(q, lam):.0f} orders arrive")
print(f"P(X > 15) = {poisson.sf(15, lam):.4f}")
