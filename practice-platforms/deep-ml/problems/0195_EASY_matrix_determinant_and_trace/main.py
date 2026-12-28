import numpy as np

def matrix_determinant_and_trace(matrix: list[list[float]]) -> tuple[float, float]:
    """
    Compute the determinant and trace of a square matrix.
    
    Args:
        matrix: A square matrix (n x n) represented as list of lists
    
    Returns:
        Tuple of (determinant, trace)
    """
    M = np.array(matrix)
    return (np.linalg.det(M), M.trace())

if __name__ == "__main__":
    det, trace = matrix_determinant_and_trace([[1, 0], [0, 1]])
    result = round(float(det), 4), round(float(trace), 4)
    print(result) # Expected output: 1.0 2.0