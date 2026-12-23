# Base-10 logarithm, defined only for positive numbers
import math


def log10(x):
    if x <= 0:
        raise ValueError("the logarithm is defined only for x > 0")
    return math.log10(x)


print(log10(1000))  # 3.0
