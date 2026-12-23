import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(-5, 10, 200)
plt.plot(x, 2 * x + 3)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Linear function: y = 2x + 3")
plt.grid(True)
plt.show()
