# n! = n * (n - 1) * ... * 1, with 0! = 1
def factorial(n):
    if n < 0:
        raise ValueError("factorial is defined for n >= 0")
    return 1 if n == 0 else n * factorial(n - 1)


print(factorial(5))  # 120
