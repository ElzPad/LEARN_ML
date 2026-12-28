import numpy as np

def calculate_matrix_mean(matrix: list[list[float]], mode: str) -> list[float]:
    if mode == "row":
        return [sum(row)/len(row) for row in matrix]
    elif mode == "column":
        matrix_t = list(zip(*matrix))
        return [sum(row)/len(row) for row in matrix_t]
    else:
        return []

if __name__ == "__main__":
    result = calculate_matrix_mean([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 'column')
    print(result) # Expected output: [4.0, 5.0, 6.0]

    result = calculate_matrix_mean([[1, 2, 3, 4], [5, 6, 7, 8]], 'row')
    print(result) # Expected output: [2.5, 6.5]