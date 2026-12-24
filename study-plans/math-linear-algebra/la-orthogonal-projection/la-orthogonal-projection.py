import numpy as np

def projection_matrix(A: list) -> np.ndarray:
    A = np.array(A, dtype=np.float64)

    gram = A.T @ A
    solution = np.linalg.solve(gram, A.T)

    return A @ solution