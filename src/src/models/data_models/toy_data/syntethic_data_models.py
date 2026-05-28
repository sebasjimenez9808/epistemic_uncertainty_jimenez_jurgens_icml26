from typing import Optional

from torch.utils.data import Dataset, DataLoader
import torch

from src.models.data_models.base_data_model import AbstractDataset, AbstractData, AbstractLightningDataModule
from src.models.data_models.toy_data.data_generator import get_uniform_data, generate_function_dependent_data


class RegressionDataset(AbstractDataset):
    def __init__(
            self,
            from_val: int,
            to_val: int,
            num_points: int,
            noise: str,
            increase_at_center: bool = True,
            fct=lambda x: x ** 3,
            seed: int = 42,
            noise_std: float = 1.0,
    ):
        self._x = get_uniform_data(
            from_val=from_val, to_val=to_val, num_points=num_points, seed=seed
        )
        self._y = generate_function_dependent_data(
            self._x,
            fct=fct,
            noise=noise,
            increase_at_center=increase_at_center,
            seed=seed,
            noise_std=noise_std,
        )
        # when transforming to tensor, it comes in double type, but it has to be float
        self._x = torch.from_numpy(self._x).float()
        self._y = torch.from_numpy(self._y).float()
        self._x = self._x.unsqueeze(-1)
        self._y = self._y.unsqueeze(-1)

    @property
    def x(self):
        return self._x

    @property
    def y(self):
        return self._y

    def __len__(self):
        return len(self._x)

    def __getitem__(self, idx):
        return {
            "x": self._x[idx],
            "y": self._y[idx],
        }

    # define setter for x and y
    @x.setter
    def x(self, x):
        self._x = x

    @y.setter
    def y(self, y):
        self._y = y



class RegressionData(AbstractLightningDataModule):
    def __init__(self, n_samples_train: int, n_samples_val: int, n_samples_test: int,
                 seed_train: int = 42, seed_val: int = 43, seed_test: int = 44,
                 batch_size: int = 32, **kwargs):
        super().__init__()
        self.batch_size = batch_size
        self.seed_train = seed_train
        self.seed_val = seed_val
        self.seed_test = seed_test
        self.train_dataset = RegressionDataset(
            from_val=kwargs.get("from_val"),
            to_val=kwargs.get("to_val"),
            num_points=n_samples_train,
            noise=kwargs.get("noise"),
            increase_at_center=kwargs.get("increase_at_center"),
            fct=kwargs.get("data_fct"),
            seed=seed_train,
            noise_std=kwargs.get("noise_std"),
        )
        self._test_data = RegressionDataset(
            from_val=kwargs.get("from_val_test"),
            to_val=kwargs.get("to_val_test"),
            num_points=n_samples_test,
            noise=kwargs.get("noise_test"),
            increase_at_center=kwargs.get("increase_at_center_test"),
            fct=kwargs.get("data_fct_test"),
            seed=seed_test,
            noise_std=kwargs.get("noise_std"),
        )
        self._val_data = RegressionDataset(
            from_val=kwargs.get("from_val"),
            to_val=kwargs.get("to_val"),
            num_points=n_samples_val,
            noise=kwargs.get("noise"),
            increase_at_center=kwargs.get("increase_at_center"),
            fct=kwargs.get("data_fct"),
            seed=seed_val,
            noise_std=kwargs.get("noise_std"),
        )
        self.n_batches = len(self.train_dataset) // self.batch_size
        self.shuffle_train = True

    @property
    def train_data(self) -> AbstractDataset:
        return self.train_dataset

    @property
    def test_data(self) -> AbstractDataset:
        return self._test_data

    @property
    def val_data(self) -> Optional[AbstractDataset]:
        return self._val_data
    #
    # @train_data.setter
    # def train_data(self, value):
    #     self._train_data = value

    def train_dataloader(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed_train)
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=self.shuffle_train,
                          generator=generator)

    def val_dataloader(self):
        if self._val_data is not None:
            generator = torch.Generator()
            generator.manual_seed(self.seed_val)
            return DataLoader(self._val_data, batch_size=self.batch_size, shuffle=False, generator=generator)
        return None

    def test_dataloader(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed_test)
        return DataLoader(self._test_data, batch_size=self.batch_size, shuffle=False, generator=generator)

    def predict_dataloader(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed_test)
        return DataLoader(self._test_data, batch_size=self.batch_size, shuffle=False, generator=generator)

