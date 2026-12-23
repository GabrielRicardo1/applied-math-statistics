import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(0.1, 10, 200)
plt.plot(x, np.log(x))
plt.xlabel("x")
plt.ylabel("y")
plt.title("Natural logarithm: y = ln(x)")
plt.grid(True)
plt.show()
