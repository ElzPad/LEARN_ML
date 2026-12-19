import torch

def flatten_then_reshape(x: torch.Tensor, new_shape) -> torch.Tensor:
    return x.reshape(-1).reshape(new_shape)

def transpose_last_two(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(-2, -1)


if __name__ == "__main__":
    x = torch.arange(6)
    print(flatten_then_reshape(x, (2, 3)).tolist()) # Expected output: [[0, 1, 2], [3, 4, 5]]

    x = torch.tensor([[1, 2, 3], [4, 5, 6]])
    print(transpose_last_two(x).tolist()) # Expected output: [[1, 4], [2, 5], [3, 6]]