def compute_minor_matrix(matrix: list[list[int|float]], row_idx: int, col_idx: int) -> list[list[int|float]]:
    """
    Return the minor matrix obtained by removing the specified
    row and column from the input matrix.

    Args:
        matrix: A list of lists containing integers or floats.
        row_idx: Index of the row to remove.
        col_idx: Index of the column to remove.

    Returns:
        list[list[int | float]]: The resulting minor matrix.
    """
    res = [
        [entry for c, entry in enumerate(row) if c != col_idx]
        for r, row in enumerate(matrix) if r != row_idx
    ]
    return res

def determinant_4x4(matrix: list[list[int|float]]) -> float:
    """
    Calculate the determinant of a 4x4 matrix using Laplace's expansion
    and recursively computing its minor determinants.

    Args:
        matrix: A 4x4 list of lists containing integers or floats.

    Returns:
        float: The determinant of the matrix.
    """
    n_rows = len(matrix)
    
    if n_rows == 1:
        return matrix[0][0]
    if n_rows == 2:
        return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]

    res = 0
    i = 0
    for j in range(len(matrix[0])):
        sign = -1 if (i+j)%2 else 1
        minor_matrix = compute_minor_matrix(matrix, i, j)
        res += sign * matrix[i][j] * determinant_4x4(minor_matrix)
    return res        

if __name__ == "__main__":
    result = determinant_4x4([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]])
    print(result) # Expeceted output: 0