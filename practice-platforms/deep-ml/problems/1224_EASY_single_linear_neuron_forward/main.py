import torch
import torch.nn as nn

def single_neuron_forward(x):
    """Forward pass of one fixed linear neuron.

    Args:
        x: torch.Tensor of shape (1, 3).

    Returns:
        Python float, the neuron output.
    """
    linear_layer = nn.Linear(3, 1)

    with torch.no_grad():
        linear_layer.weight.copy_(torch.tensor([[0.5, -0.2, 0.3]]))
        linear_layer.bias.copy_(torch.tensor([0.1]))

    output = linear_layer(x)
    return output.item()

if __name__ == "__main__":
    print(single_neuron_forward(torch.tensor([[1.0, 2.0, 3.0]]))) # Expected output: 1.1