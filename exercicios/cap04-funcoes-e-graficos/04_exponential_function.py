import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(-2, 2, 200)
plt.plot(x, np.exp(x))
plt.xlabel("x")
plt.ylabel("y")
plt.title("Exponential function: y = eˣ")
plt.grid(True)
plt.show()
