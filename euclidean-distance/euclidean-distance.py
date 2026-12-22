import numpy as np

def euclidean_distance(x: list, y: list) -> float:
    """
    Returns the Euclidean distance as a Python float.
    """
    x = np.array(x, dtype = float)
    y = np.array(y, dtype = float)

    vectorized_subtraction = np.linalg.norm(x-y)

    return float(vectorized_subtraction)
    

    