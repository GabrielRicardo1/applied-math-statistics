# Time for an investment to double at a compound annual rate r:
# (1 + r)^t = 2  ->  t = ln(2) / ln(1 + r)
import math


def doubling_time(rate):
    return math.log(2) / math.log(1 + rate)


print(f"{doubling_time(0.10):.2f} years at 10% a year")  # 7.27
