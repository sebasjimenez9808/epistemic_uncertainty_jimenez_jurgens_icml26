import numpy as np
from scipy.stats import wasserstein_distance
import torch

from src.utils.useful_operations import array_to_torch


def normalized_inner_product_scalars(truth: float, estimated: float) -> float:
    """
    Compute the normalized inner product of two vectors.
    """
    truth = np.array(truth)
    estimated = np.array(estimated)
    return np.abs(truth - estimated) / truth


def average_normalized_inner_product_scalars(truth: np.array, estimated: np.array) -> np.floating:
    """
    Compute the average normalized inner product of two vectors.
    """
    return np.mean(normalized_inner_product_scalars(truth, estimated))


def calculate_wasserstein_distance(truth_mean: float, truth_std: float, estimated_mean: float,
                         estimated_std: float) -> float:
    """
    Compute the Wasserstein distance between two vectors.
    """
    truth_mean = array_to_torch(np.array(truth_mean))
    truth_std = array_to_torch(np.array(truth_std))
    estimated_mean = array_to_torch(np.array(estimated_mean))
    estimated_std = array_to_torch(np.array(estimated_std))
    dist_truth = torch.distributions.Normal(truth_mean, truth_std)
    dist_estimated = torch.distributions.Normal(estimated_mean, estimated_std)

    total_wasserstein_distance = wasserstein_distance(dist_truth.sample((1000,)).numpy().flatten(),
                                                      dist_estimated.sample((1000,)).numpy().flatten())
    return total_wasserstein_distance


def average_wasserstein_distance(truth_mean: np.array, truth_std: np.array, estimated_mean: np.array,
                                 estimated_std: np.array) -> np.floating:
    """
    Compute the average Wasserstein distance between two vectors.
    """
    distances = []
    for i in range(len(truth_mean)):
        distances.append(calculate_wasserstein_distance(truth_mean[i], truth_std[i], estimated_mean[i], estimated_std[i]))
    return np.mean(distances)
