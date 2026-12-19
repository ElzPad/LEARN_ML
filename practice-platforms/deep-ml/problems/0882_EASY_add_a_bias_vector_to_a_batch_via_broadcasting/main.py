import torch

def add_bias(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return x + b.reshape((1, b.numel()))

if __name__ == "__main__":
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = torch.tensor([10.0, 20.0, 30.0])
    print(add_bias(x, b).tolist()) # Expected output: [[11.0, 22.0, 33.0], [14.0, 25.0, 36.0]]