import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(0, 2 * np.pi, 200)
plt.plot(x, np.sin(x))
plt.xlabel("x")
plt.ylabel("y")
plt.title("Sine function: y = sin(x), one period")
plt.grid(True)
plt.show()
