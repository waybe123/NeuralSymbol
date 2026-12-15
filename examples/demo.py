import numpy as np

from neuralsymbol import search

x = np.linspace(-1, 1, 50)
print(search(x, 2 * x + 1)["best"])
