# Each QA test passes with 80% chance. Chance of needing exactly 5 tests.
#
# The exercise says "3 consecutive successful tests", but the chapter's distribution
# (negative binomial) counts the 3rd success, consecutive or not. The two readings give
# different answers, so I solve both and check them by simulation.
from itertools import product
from math import comb

import numpy as np
from scipy.stats import nbinom

p, r, n = 0.8, 3, 5

# Reading 1: the 3rd success happens on the 5th test (2 failures anywhere in the first 4)
formula = comb(n - 1, r - 1) * p ** r * (1 - p) ** (n - r)
print(f"3rd success on the 5th test: {formula:.4f} (scipy: {nbinom.pmf(n - r, r, p):.4f})")


# Reading 2: the first run of 3 successes in a row ends on the 5th test
def first_run(results, length=3):
    in_a_row = 0
    for i, ok in enumerate(results, start=1):
        in_a_row = in_a_row + 1 if ok else 0
        if in_a_row == length:
            return i
    return None


exact = sum(
    np.prod([p if ok else 1 - p for ok in seq])
    for seq in product([True, False], repeat=n)
    if first_run(seq) == n
)
print(f"3 successes in a row completed on the 5th test: {exact:.4f}")
# Only happens with a failure on the 2nd test and successes on the 3rd, 4th and 5th: 0.2 * 0.8^3 = 0.1024

rng = np.random.default_rng(0)
samples = rng.random((200_000, 10)) < p
# reading 1: 3 successes by the 5th test and the 5th was one of them
third_on_fifth = (samples[:, :n].sum(axis=1) == r) & samples[:, n - 1]
print("simulation, reading 1:", third_on_fifth.mean())
print("simulation, reading 2:", np.mean([first_run(a) == n for a in samples[:50_000]]))
