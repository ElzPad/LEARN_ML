import numpy as np

def is_linearly_independent(vectors: list[list[float]]) -> bool:
    """
    Check if a set of vectors is linearly independent.
    
    Args:
        vectors: List of vectors, where each vector is a list of floats.
                 All vectors must have the same dimension.
        
    Returns:
        True if vectors are linearly independent, False otherwise.
    """
    V = np.array(vectors)
    V_rank = np.linalg.matrix_rank(V)
    return V.shape[0] == V_rank

if __name__ == "__main__":
    result = is_linearly_independent([[1, 0], [0, 1], [1, 1]])
    print(result) # Expected output: False