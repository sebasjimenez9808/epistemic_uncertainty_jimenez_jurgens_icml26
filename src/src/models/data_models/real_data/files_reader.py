from typing import Optional

import numpy as np
import pandas as pd
import os


def read_taxi_train_data(file_name: str) -> pd.DataFrame:
    """
    Read the taxi trip duration training data from a CSV file.

    Args:
        file_path (str): Path to the CSV file containing the training data.

    Returns:
        pd.DataFrame: DataFrame containing the training data.
    """

    try:
        return pd.read_csv(f"external_data/{file_name}", index_col=0)
    except:
        return pd.read_csv(f"../external_data/{file_name}", index_col=0)


def subset_of_data_without_replacement(
        data: pd.DataFrame,
        seed: int,
        frac: float = 1.0
) -> pd.DataFrame:
    """
    Get a subset of the data without replacement.

    Args:
        data (pd.DataFrame): The original data.
        frac (float): Fraction of the data to sample.
        seed (Optional[int]): Random seed for reproducibility.

    Returns:
        pd.DataFrame: Subset of the original data.
    """
    if frac >= 1.0:
        return data.copy()

    rng = np.random.RandomState(42)
    indices = np.arange(data.shape[0])
    rng.shuffle(indices)
    folds = np.array_split(indices, int(1 / frac))
    fold = folds[seed - 42]
    idx = rng.choice(fold, size=int(len(data) * frac), replace=False)

    return data.loc[idx].reset_index(drop=True)