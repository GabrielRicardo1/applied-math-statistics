# Root of ax + b = 0
def solve_linear(a, b):
    if a == 0:
        # 0x + b = 0: every x works if b is zero, none otherwise
        return "infinite solutions" if b == 0 else "no solution"
    return -b / a


print(solve_linear(2, -8))  # 4.0
print(solve_linear(0, 3))   # no solution
