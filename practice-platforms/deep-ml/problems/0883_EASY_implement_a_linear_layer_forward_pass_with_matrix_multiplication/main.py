import torch

def linear_forward(x: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    W_T = W.transpose(-2, -1)
    return x @ W_T + b.reshape((1, b.numel()))

if __name__ == "__main__":
    x = torch.tensor([[1.0, 2.0]])
    W = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    b = torch.tensor([0.0, 0.0, 0.0])
    print(linear_forward(x, W, b).tolist()) # Expected output: [[1.0, 2.0, 3.0]]