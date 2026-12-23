# Celsius and Fahrenheit: F = C * 9/5 + 32
def celsius_to_fahrenheit(c):
    return c * 9 / 5 + 32


def fahrenheit_to_celsius(f):
    return (f - 32) * 5 / 9


print(celsius_to_fahrenheit(100))  # 212.0
print(fahrenheit_to_celsius(212))  # 100.0
