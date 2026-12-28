import numpy as np

def transform_matrix(A: list[list[int|float]], T: list[list[int|float]], S: list[list[int|float]]) -> list[list[int|float]]:
    A, S, T = np.array(A), np.array(S), np.array(T)

    def is_invertible(X):
        r, c = X.shape
        if r != c or np.linalg.det(X) == 0:
            return False
        return True

    if not is_invertible(S) or not is_invertible(T):
        return -1

    T_inverse = np.linalg.inv(T)
    return T_inverse @ A @ S

if __name__ == "__main__":
    result = transform_matrix([[1, 2], [3, 4]], [[2, 0], [0, 2]], [[1, 1], [0, 1]])
    print(result) # Expected output: [[0.5, 1.5], [1.5, 3.5]]