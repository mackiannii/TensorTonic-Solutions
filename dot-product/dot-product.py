import numpy as np

def dot_product(x: list, y: list) -> float:
    """
    Returns the dot product as a float.
    """
    x = np.array(x)
    y = np.array(y)
    total = 0

    if len(x) and len(y) == 0: 
        return false

    for i in range(len(y)):
        total += x[i] * y[i]

    return total