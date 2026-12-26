import numpy as np

def reshape_matrix(a: list[list[int|float]], new_shape: tuple[int, int]) -> list[list[int|float]]:
    dim0, dim1 = len(a), len(a[0])
    new_dim0, new_dim1 = new_shape
    result = []

    if dim0 * dim1 != new_dim0 * new_dim1:
        return result

    for new_i in range(new_dim0):
        result.append([])

        for new_j in range(new_dim1):
            idx = (new_i) * new_dim1 + new_j
            i, j = idx // dim1, idx % dim1
            result[-1].append(a[i][j])
    return result

if __name__ == "__main__":
    result = reshape_matrix([[1,2,3,4],[5,6,7,8]], (2, 4))
    print(result) # Expected output: [[1, 2, 3, 4], [5, 6, 7, 8]]