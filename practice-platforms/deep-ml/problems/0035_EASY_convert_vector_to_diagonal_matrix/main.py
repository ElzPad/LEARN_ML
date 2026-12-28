import numpy as np

def make_diagonal(x):
    matrix = np.diag(x)
    return matrix

if __name__ == "__main__":
    result = make_diagonal(np.array([1, 2, 3]))
    print(result) # Expected output: [[1., 0., 0.], [0., 2., 0.], [0., 0., 3.]]