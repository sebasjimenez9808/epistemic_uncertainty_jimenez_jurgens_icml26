import copy
from typing import Dict, Union, List

from torch.utils.data import DataLoader, TensorDataset
import torch
import lightning as pl

from .real_data.taxi_trip_duration_data import TaxiTripDurationDataModule
from .toy_data.binary_data import BinaryDataModule
from .toy_data.data_config import DatasetConfig
from .toy_data.sine_data import SineDataModule
from .toy_data.syntethic_data_models import RegressionData, RegressionDataset
from ...utils.sampler import sample_bootstrap_data, modify_data_for_hmc


def _init_data(
        dataset: str,
        **kwargs
) -> Union[RegressionData, TaxiTripDurationDataModule | SineDataModule | BinaryDataModule]:
    if dataset == "cubic_data":
        return RegressionData(**kwargs)
    elif dataset == "sine_data":
        return SineDataModule(**kwargs)
    elif dataset == "binary_data":
        return BinaryDataModule(**kwargs)
    elif dataset == "taxi_data":
        return TaxiTripDurationDataModule(**kwargs)
    elif dataset == 'concrete':
        raise NotImplementedError("Concrete dataset not implemented as DataModule yet")
        #return ConcreteStrengthData(**kwargs)
    else:
        raise ValueError(f"Dataset {dataset} not recognized")


def get_data_loader(
        x_data: torch.Tensor,
        y_data: torch.Tensor,
        generator: torch.Generator,
        batch_size: int,
        shuffle: bool = True
) -> DataLoader:

    return DataLoader(TensorDataset(x_data, y_data),
                             generator=generator, shuffle=shuffle,
                             batch_size=batch_size)

def _init_data_loader(
        dataset: str,
        **kwargs
) -> pl.LightningDataModule:

    data = _init_data(dataset, **kwargs)

    return data

def _init_bootstrap_data_loaders(
        n_samples: int,
        bootstrap_size: float,
        replacement: bool,
        resample: bool,
        dataset_config: DatasetConfig
) -> List[pl.LightningDataModule]:
    n_samples = max(n_samples, 1)
    base_seed = dataset_config.seed_train
    dataset_kwargs = dataset_config.model_dump(exclude_none=True)

    data_modules = []
    # check n_samples is not 0
    if n_samples < 1:
        raise ValueError("n_samples must be greater than 0 to create bootstrap samples")

    for i in range(n_samples):
        offset = i * 10
        data_seed = base_seed + offset if resample and dataset_config.dataset!="taxi_data" else base_seed

        # Initialize dataset with adjusted seed
        dataset_kwargs["seed_train"] = data_seed
        data = _init_data(**dataset_kwargs)

        # Bootstrap sampling
        data = sample_bootstrap_data(data, bootstrap_size=bootstrap_size,
                                     replacement=replacement, seed=base_seed + offset)
        data_modules.append(data)

    return data_modules

def _init_hmc_data(
        data: pl.LightningDataModule,
        steps_per_sample: int,
        seed: int
) -> pl.LightningDataModule:
    return modify_data_for_hmc(data, seed, steps_per_sample)