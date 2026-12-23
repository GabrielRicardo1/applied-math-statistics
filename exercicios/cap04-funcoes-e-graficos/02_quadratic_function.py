import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(-2, 6, 200)
plt.plot(x, x ** 2 - 4 * x + 4)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Quadratic function: y = x² - 4x + 4 (vertex at x = 2)")
plt.grid(True)
plt.show()
