def scalar_multiply(matrix: list[list[int|float]], scalar: int|float) -> list[list[int|float]]:
    r = len(matrix)
    c = len(matrix[0])
    
    return [[matrix[i][j]*scalar for j in range(c)] for i in range(r)]

if __name__ == "__main__":
    result = scalar_multiply([[1.5, -2.0], [0.0, 3.5]], 2)
    print(result) # Expected output: [[3.0, -4.0], [0.0, 7.0]]