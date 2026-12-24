import numpy as np

def calculate_dot_product(vec1, vec2):
    """
    Calculate the dot product of two vectors.
    Args:
        vec1 (numpy.ndarray): 1D array representing the first vector.
        vec2 (numpy.ndarray): 1D array representing the second vector.
    Returns:
        The dot product of the two vectors.
    """
    return np.sum(vec1 * vec2)

if __name__ == "__main__":
    result = calculate_dot_product(np.array([1, 2, 3]), np.array([4, 5, 6]))
    print(result) # Expected output: 32