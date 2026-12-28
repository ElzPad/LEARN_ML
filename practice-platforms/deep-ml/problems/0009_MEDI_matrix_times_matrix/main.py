def matrixmul(a:list[list[int|float]],
              b:list[list[int|float]])-> list[list[int|float]]:
    """
    Return the result of a matrix multiplication between two matrices.
    
    If the dimensions of the matrices are not compatible return -1.
    """
    if len(a) != 0 and len(a[0]) != len(b):
        return -1

    n_rows, n_cols, n_items = len(a), len(b[0]), len(a[0])
    res = []

    # Naive implementation (cubic time complexity)
    for i in range(n_rows):
        res_row = []
        for j in range(n_cols):
            res_entry = 0
            for k in range(n_items):
                res_entry += a[i][k] * b[k][j]
            res_row.append(res_entry)
        res.append(res_row)
    return res

if __name__ == "__main__":
    result = matrixmul([[0,0],[2,4],[1,2]],[[0,0],[2,4]])
    print(result) # Expected output: [[0, 0], [8, 16], [4, 8]]