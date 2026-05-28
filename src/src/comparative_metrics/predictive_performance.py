import numpy as np
from scipy.stats.stats import pearsonr

def mean_squared_error(truth: np.array, estimated: np.array) -> np.floating:
    """
    Compute the mean squared error between two vectors.
    """
    truth = np.array(truth)
    estimated = np.array(estimated)
    return np.mean((truth - estimated) ** 2)

def predictive_bias(truth: np.array, estimated: np.array, vectorized: bool) -> np.floating:
    """
    Compute the predictive bias between two vectors.
    """
    truth = np.array(truth)
    estimated = np.array(estimated)
    bias = truth - estimated
    if vectorized:
        bias = np.mean(bias)
    return bias

def correlation_between_uncertainties(aleatoric: np.ndarray, epistemic: np.ndarray) -> float:
    """
    Compute the correlation between aleatoric and epistemic uncertainties.
    """
    aleatoric = np.array(aleatoric)
    epistemic = np.array(epistemic)
    return pearsonr(aleatoric, epistemic)[0]