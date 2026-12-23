import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """

    A = np.array(A)
    rows, cols = A.shape 
    result = np.zeros((cols, rows), dtype=A.dtype)

    for i in range(rows): 
        for j in range(cols): 
            result[j, i] = A[i, j]

    return result