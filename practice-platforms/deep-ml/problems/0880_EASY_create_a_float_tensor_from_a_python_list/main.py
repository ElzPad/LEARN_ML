import torch

def to_float_tensor(values):
    return torch.tensor(values, dtype=torch.float32)

if __name__ == "__main__":
    print(to_float_tensor([1, 2, 3]).tolist()) # Expected output: [1.0, 2.0, 3.0]