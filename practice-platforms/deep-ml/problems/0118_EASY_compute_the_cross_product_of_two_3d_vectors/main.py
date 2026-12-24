def cross_product(a: list[int|float], b: list[int|float]) -> list[int|float]:
    """
    Calculate the cross product of two vectors.
    """
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]

if __name__ == "__main__":
    result = cross_product([1, 2, 3], [4, 5, 6])
    print(result) # Expected output: [-3, 6, -3]