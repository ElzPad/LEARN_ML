def transpose_matrix(a: list[list[int|float]]) -> list[list[int|float]]:
    """
    Transpose a 2D matrix by swapping rows and columns.
    
    Args:
        a: A 2D matrix of shape (m, n)
    
    Returns:
        The transposed matrix of shape (n, m)
    """
    transpose = []
    for j in range(len(a[0])):
        transpose.append([])
        
        for i in range(len(a)):
            transpose[-1].append(a[i][j])
    return transpose

if __name__ == "__main__":
    result = transpose_matrix([[1, 2], [3, 4], [5, 6]])
    print(result) # Expected output: [[1, 3, 5], [2, 4, 6]]