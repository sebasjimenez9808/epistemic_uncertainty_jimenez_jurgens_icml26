import warnings

import numpy as np
from typing import Callable

def get_uniform_data(from_val: float, to_val: float, num_points: int,
                     seed: int = 42):
    """
    Initialize a random number generator and generate a set of random numbers with uniform distribution.
    """
    rng = np.random.default_rng(seed=seed)
    return rng.uniform(from_val, to_val, num_points)

def get_beta_samples(a: float, b: float, num_points: int,
                       seed: int = 42):
    """
    Generate beta distributed data.
    """
    rng = np.random.default_rng(seed=seed)
    return rng.beta(a, b, num_points) + 0.16

def generate_function_dependent_data(x: np.ndarray, fct: Callable, noise: str,
                                     constant: float = 0.3, noise_std: float = 3,
                                     increase_at_center: bool = True,
                                     seed: int = 42, noise_fct: Callable = None):
    """
    Generate data that is dependent on a given function.
    """
    if noise == "normal":
        return fct(x) + generate_normal_noise(mean=0, std_dev=1, num_points=len(x),
                                              seed=seed)
    elif noise == "variable":
        return fct(x) + generate_variable_noise(x, constant=constant, eps_std=noise_std,
                                                increase_at_center=increase_at_center,
                                                seed=seed)
    elif noise == "custom":
        return fct(x) + generate_custom_noise(x, noise_fct=noise_fct)
    return fct(x)

def generate_function_dependent_binary_data(x: np.ndarray, fct: Callable, seed: int):
    probabilities = fct(x)
    # check if probabilities are within 0 and 1
    probabilities_oob = probabilities[np.where(probabilities < 0) or np.where(probabilities > 1)]
    if len(probabilities_oob) > 0:
        x_oob = x[np.where(probabilities < 0) or np.where(probabilities > 1)]
        warnings.warn(
            f"Probabilities are out of bounds: {probabilities_oob} (at x={x_oob})"
        )
    random_generator = np.random.default_rng(seed=seed)
    binary_data = random_generator.binomial(n=1, p=probabilities)
    return binary_data


def generate_normal_noise(mean: float, std_dev: float, num_points: int,
                          seed: int = 42):
    """
    Generate normally distributed noise.
    """
    rng = np.random.default_rng(seed=seed)
    return rng.normal(mean, std_dev, num_points)

def generate_variable_noise(x: np.ndarray, constant: float, eps_std: float,
                            increase_at_center: bool = True, seed: int = 42,
                            return_only_noise: bool = False):
    """
    Generate heteroscedastic noise.
    - constant: The constant value that is added to the noise. The minimum value of the noise.
    """
    from_val = min(x)
    to_val = max(x)
    distance = np.round(np.abs(x - np.mean(np.array([from_val, to_val]))), 1)
    if increase_at_center:
        distance = np.abs(to_val - distance)
    std = constant + (eps_std * distance)
    if return_only_noise:
        return std
    return generate_normal_noise(mean=0, std_dev=std, num_points=len(x),
                                                       seed=seed)

def generate_custom_noise(x: np.ndarray, noise_fct: callable, return_only_noise: bool = False):
    """
    Generate custom noise based on the specified type.
    """
    std = noise_fct(x)
    if return_only_noise:
        return std
    return generate_normal_noise(mean=0, std_dev=std, num_points=len(x))