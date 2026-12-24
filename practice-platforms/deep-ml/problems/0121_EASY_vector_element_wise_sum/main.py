def vector_sum(a: list[int|float], b: list[int|float]) -> list[int|float]:
    # Return the element-wise sum of vectors 'a' and 'b'.
    # If vectors have different lengths, return -1.
    if len(a) != len(b):
        return -1

    v_sum = [a[i] + b[i] for i in range(len(a))]
    return v_sum

if __name__ == "__main__":
    result = vector_sum([1, 2, 3], [4, 5, 6])
    print(result) # Expected output: [5, 7, 9]