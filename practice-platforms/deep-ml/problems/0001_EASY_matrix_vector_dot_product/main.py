def matrix_dot_vector(a: list[list[int|float]], b: list[int|float]) -> list[int|float]:
    """
    Return a list where each element is the dot product of a row of 'a' with 'b'.
    
    If the number of columns in 'a' does not match the length of 'b', return -1.
    """
    n_rows, n_cols = len(a), len(a[0])
    if n_rows == 0 or n_cols != len(b):
        return -1
    
    res = []
    for i in range(n_rows):
        item = 0
        for j in range(n_cols):
            item += a[i][j] * b[j]
        res.append(item)

    return res

if __name__ == "__main__":
    result = matrix_dot_vector([[1.5, 2.5], [3.0, 4.0]], [2, 1])
    print(result) # Expected output: [5.5, 10.0]