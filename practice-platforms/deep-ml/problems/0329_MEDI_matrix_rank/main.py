import numpy as np

def matrix_rank(A: np.ndarray, tol: float = 1e-10) -> int:
    """
    Compute the rank of a matrix.
    
    Args:
        A: Input matrix of shape (m, n)
        tol: Tolerance for considering values as zero
    
    Returns:
        The rank of the matrix (integer)
    """
    return np.linalg.matrix_rank(A, tol=tol)

if __name__ == "__main__":
    matrix = np.array([[1, 2], [3, 4]])
    result = matrix_rank(matrix)
    print(result) # Expected output: 2