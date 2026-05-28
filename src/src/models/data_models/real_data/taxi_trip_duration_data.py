from typing import Optional
import torch
import numpy as np
from functools import partial
from torch.utils.data import DataLoader

from src.models.data_models.base_data_model import (
    AbstractDataset,
    AbstractLightningDataModule,
)
from src.models.data_models.real_data.files_reader import read_taxi_train_data, subset_of_data_without_replacement
from src.models.data_models.toy_data.data_generator import generate_function_dependent_data, get_beta_samples


class TaxiTripDurationDataset(AbstractDataset):
    """
    Dataset for taxi trip duration data.
    """

    def __init__(
            self,
            seed: int,
            train: bool,
            train_subset: float = 1.0,
            **kwargs,
    ):
        self.x_data = read_taxi_train_data("train_non_outliers.csv")
        if train:
            self.x_data = self.x_data[self.x_data["month"] < 6].reset_index(drop=True)
            self.x_data = subset_of_data_without_replacement(data=self.x_data, seed=seed, frac=train_subset)
        else:
            self.x_data = self.x_data[self.x_data["month"] >= 6].reset_index(drop=True)
        self.y_data = self.x_data["log_trip_duration"].values
        self.x_data = self.x_data.drop(columns=["log_trip_duration"])

        X_np = self.x_data.to_numpy(dtype=np.float32, copy=False)
        self.x_data = torch.from_numpy(X_np)

        self.y_data = self.y_data.astype(np.float32, copy=False)
        self.y_data = torch.from_numpy(self.y_data)

        #self.x_data = self.x_data.unsqueeze(-1)
        self.y_data = self.y_data.unsqueeze(-1)

    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        return {
            "x": self.x_data[idx, :],
            "y": self.y_data[idx],
        }

    @property
    def x(self):
        return self.x_data

    @property
    def y(self):
        return self.y_data

    @x.setter
    def x(self, value: torch.Tensor):
        self.x_data = value

    @y.setter
    def y(self, value: torch.Tensor):
        self.y_data = value


class TaxiTripDurationDataModule(AbstractLightningDataModule):
    """
    Lightning DataModule for the TaxiTripDurationDataset.
    """

    def __init__(
            self,
            seed_train: int = 42,
            train_subset: float = 1.0,
            batch_size: int = 32,
            **kwargs,
    ):
        super().__init__()
        self.seed = seed_train
        self.train_subset = train_subset
        self.batch_size = batch_size

        self._val_data = None
        self._test_data = None

        self.train_dataset = TaxiTripDurationDataset(
            seed=self.seed,
            train=True,
            train_subset=self.train_subset,
        )

        self._test_data = TaxiTripDurationDataset(
            seed=self.seed,
            train=False,
        )

        self._val_data = TaxiTripDurationDataset(
            seed=self.seed,
            train=False,
            train_subset=self.train_subset,
        )

        self.n_batches = len(self.train_dataset) // self.batch_size
        self.shuffle_train = True

    @property
    def train_data(self) -> AbstractDataset:
        return self.train_dataset

    @property
    def val_data(self) -> Optional[AbstractDataset]:
        return self._val_data

    @property
    def test_data(self) -> AbstractDataset:
        return self._test_data

    def train_dataloader(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        return DataLoader(self.train_data, batch_size=self.batch_size, shuffle=self.shuffle_train,
                            generator=generator, num_workers=5)

    def test_dataloader(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        return DataLoader(self._test_data, batch_size=self.batch_size, shuffle=False, generator=generator)

    def val_dataloader(self):
        if self._val_data is not None:
            generator = torch.Generator()
            generator.manual_seed(self.seed)
            return DataLoader(self._val_data, batch_size=self.batch_size, shuffle=False, generator=generator,
                              num_workers=5)
        return None

    def predict_dataloader(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        return DataLoader(self._test_data, batch_size=self.batch_size, shuffle=False, generator=generator)
