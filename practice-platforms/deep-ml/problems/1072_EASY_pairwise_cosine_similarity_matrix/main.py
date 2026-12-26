import numpy as np

def pairwise_cosine_similarity(X):
    """
    Compute the pairwise cosine similarity between rows of X.

    Parameters
    X : np.ndarray of shape (n_samples, n_features)
        Input matrix where each row represents a feature vector.

    Returns
    np.ndarray of shape (n_samples, n_samples)
        Pairwise cosine similarity matrix, where each entry (i, j)
        represents the cosine similarity between rows i and j of X.
        Values range from -1 to 1 for nonzero vectors.
    """
    eps = 1e-12
    X = np.array(X)
    normalized_X = X / (np.sqrt(np.sum(X ** 2, axis=1, keepdims=True)) + eps)
    return normalized_X @ normalized_X.T

if __name__ == "__main__":
    result = pairwise_cosine_similarity([[1, 0, 0], [0, 1, 0], [1, 1, 0], [-1, 0, 0]])
    print(result) # Expected output: [[1.0, 0.0, 0.7071, -1.0], [0.0, 1.0, 0.7071, 0.0], [0.7071, 0.7071, 1.0, -0.7071], [-1.0, 0.0, -0.7071, 1.0]]