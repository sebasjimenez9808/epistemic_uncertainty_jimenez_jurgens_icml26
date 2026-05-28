import torch
import numpy as np
import random

def set_seed(seed: int):
    """Set seed for reproducibility across libraries."""
    random.seed(seed)                  # Python's built-in random module
    np.random.seed(seed)               # Numpy
    torch.manual_seed(seed)            # PyTorch
    torch.cuda.manual_seed(seed)       # If using CUDA
    torch.cuda.manual_seed_all(seed)   # If using multi-GPU
    torch.backends.cudnn.deterministic = True  # Ensures deterministic behavior
    torch.backends.cudnn.benchmark = False