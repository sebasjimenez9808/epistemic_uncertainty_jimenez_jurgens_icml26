from typing import List
import torch
import numpy as np

def get_mean_loss(losses: list):
    return torch.mean(torch.tensor(losses)).item()


def chunk_squeeze_last(x: torch.Tensor) -> List[torch.Tensor]:
    """
    Splits the provided tensor into individual elements along the last dimension and returns the
    items with the last dimension squeezed.

    Args:
        x: The tensor to chunk.

    Returns:
        The squeezed chunks.
    """
    chunks = x.chunk(x.size(-1), dim=-1)
    list_chunks = [c.squeeze(-1) for c in chunks]
    return list_chunks


def clamp_preserve_gradients(
    x: torch.Tensor, lower: float, upper: float
) -> torch.Tensor:
    """
    Clamps the values of the tensor into ``[lower, upper]`` but keeps the gradients.

    Args:
        x: The tensor whose values to constrain.
        lower: The lower limit for the values.
        upper: The upper limit for the values.

    Returns:
        The clamped tensor.
    """
    return x + (x.clamp(min=lower, max=upper) - x).detach()

def torch_to_array(x: torch.Tensor) -> np.array:
    """ reduce one dimension if necessary """
    return x.cpu().detach().squeeze().numpy()

def array_to_torch(x: np.array, device: str = 'cpu') -> torch.Tensor:
    return torch.tensor(x).to(device)

def torch_to_list(x: torch.Tensor) -> List:
    return x.cpu().detach().numpy().tolist()

def list_to_array(x: List) -> np.array:
    return np.array(x)

def get_activation_function_by_name(activation_name: str):
    """
    Get the activation function by its name.
    Args:
        activation_name (str): Name of the activation function.
    Returns:
        callable: The activation function.
    """
    if activation_name == "relu":
        return torch.nn.ReLU()
    elif activation_name == "sigmoid":
        return torch.nn.Sigmoid()
    elif activation_name == "tanh":
        return torch.nn.Tanh()
    elif activation_name == "softmax":
        return torch.nn.Softmax(dim=1)
    elif activation_name == "softplus":
        return torch.nn.Softplus()

    else:
        raise ValueError(f"Unknown activation function: {activation_name}")