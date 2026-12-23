# x^2 - 5x + 6 = 0 solved with the quadratic formula
import math

a, b, c = 1, -5, 6
delta = b ** 2 - 4 * a * c
x1 = (-b + math.sqrt(delta)) / (2 * a)
x2 = (-b - math.sqrt(delta)) / (2 * a)
print(f"roots: {x1} and {x2}")  # 3.0 and 2.0
