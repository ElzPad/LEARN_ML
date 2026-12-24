import numpy as np

def compute_norm(arr: np.ndarray, norm_type: str) -> float:
    """
    Compute the specified norm of the input array.

    'l1', 'l2' and 'linf' are entrywise norms and accept a 1D or 2D array.
    'frobenius' is a matrix norm and must raise a ValueError if arr is not 2D.

    Args:
        arr: Input numpy array (1D or 2D)
        norm_type: Type of norm ('l1', 'l2', 'linf', or 'frobenius')

    Returns:
        The computed norm as a float
    """
    match norm_type:
        case 'l1':
            return np.sum(np.abs(arr))
        case 'l2':
            return np.sqrt(np.sum(np.pow(arr, 2)))
        case 'linf':
            return np.max(np.abs(arr))
        case 'frobenius':
            if arr.ndim != 2:
                raise ValueError
            return np.sqrt(np.sum(np.pow(arr, 2)))

    raise ValueError

if __name__ == "__main__":
    print(compute_norm(np.array([1, -2, 3]), 'l1')) # Expected output: 6.0

    print(compute_norm(np.array([3, 4]), 'l2')) # Expected output: 5.0

    print(compute_norm(np.array([-2, 5, -7, 1]), 'linf')) # Expected output: 7.0

    print(round(compute_norm(np.array([[1, 2], [3, 4]]), 'frobenius'), 4)) # Expected output: 5.4772