# Roots of ax^2 + bx + c = 0 with the quadratic formula
# cmath keeps it working when the discriminant is negative (complex roots)
import cmath


def quadratic_roots(a, b, c):
    if a == 0:
        raise ValueError("a = 0 is a linear equation")
    root_of_delta = cmath.sqrt(b ** 2 - 4 * a * c)
    return (-b + root_of_delta) / (2 * a), (-b - root_of_delta) / (2 * a)


print(quadratic_roots(1, -5, 6))  # (3+0j), (2+0j)
print(quadratic_roots(1, 0, 1))   # 1j, -1j
