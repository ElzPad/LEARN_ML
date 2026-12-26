import numpy as np

def compute_norm(v):
    return np.sqrt(np.sum(np.pow(v, 2)))

def cosine_similarity(v1, v2):
    """
    Calculate the cosine_similarity of two vectors.
    Args:
        vec1 (numpy.ndarray): 1D array representing the first vector.
        vec2 (numpy.ndarray): 1D array representing the second vector.
    Returns:
        The cosine_similarity of the two vectors.
    """
    norm1, norm2 = compute_norm(v1), compute_norm(v2)
    return v1 @ v2 / (norm1 * norm2)

if __name__ == "__main__":
    v1 = np.array([1, 2, 3])
    v2 = np.array([2, 4, 6])
    result = round(cosine_similarity(v1, v2), 3)
    print(result) # Expected output: 1.0