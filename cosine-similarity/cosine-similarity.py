import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)

    if len(a) != len(b):
        return float(0)

    dot_product = a @ b
    norma = np.linalg.norm(a)
    normb = np.linalg.norm(b)

    if norma == 0 or normb == 0:
        return 0.0

    solution = dot_product / ( norma * normb )

    return float(solution)
    
        