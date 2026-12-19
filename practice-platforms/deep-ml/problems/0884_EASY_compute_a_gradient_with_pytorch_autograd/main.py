import torch

def grad_of_quadratic(x_value: float) -> float:
    x = torch.tensor(x_value, requires_grad = True)
    y = torch.pow(x, 2) + 3 * x + 2
    gradient = y.backward()
    return x.grad.item()

if __name__ == "__main__":
    print(grad_of_quadratic(2.0)) # Expected output: 7.0