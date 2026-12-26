import numpy as np

def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> list:
    """
    L2-normalize x along the given axis.

    Args:
        x: input NumPy array
        axis: axis along which to normalize
        eps: small constant for numerical stability

    Returns:
        Normalized array as a nested Python list.
    """
    return x / (np.sqrt(np.sum(x ** 2, axis=axis, keepdims=True)) + eps)

if __name__ == "__main__":
    result = [round(v, 4) for v in l2_normalize(np.array([3.0, 4.0]), axis=0)]
    print(result) # Expected output: [0.6, 0.8]