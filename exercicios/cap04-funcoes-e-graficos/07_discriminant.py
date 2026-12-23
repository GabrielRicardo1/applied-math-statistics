# The sign of the discriminant tells how many real roots ax^2 + bx + c = 0 has
def real_roots(a, b, c):
    delta = b ** 2 - 4 * a * c
    if delta > 0:
        return "two distinct real roots"
    if delta == 0:
        return "one double real root"
    return "no real roots"


print(real_roots(1, -5, 6))  # two distinct real roots
print(real_roots(1, 2, 1))   # one double real root
print(real_roots(1, 0, 1))   # no real roots
