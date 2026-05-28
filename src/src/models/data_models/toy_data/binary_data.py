from typing import Optional
import torch
import numpy as np
from functools import partial
from torch.utils.data import DataLoader

from src.models.data_models.base_data_model import (
    AbstractDataset,
    AbstractLightningDataModule,
)
from src.models.data_models.toy_data.data_generator import generate_function_dependent_data, get_beta_samples, \
    generate_function_dependent_binary_data, get_uniform_data


class BinaryDataset(AbstractDataset):
    """
    Dataset for generating sinusiodal data as proposed in the paper "Integrating Uncertainty
    Awareness into Conformalized Quantile Regression", 2024.
    """

    def __init__(
        self,
        n_samples: int,
        seed: int,
        p: int = 1,
        cond_exp=None,
        noise_sd_fn=None,
        x_dist=None,
        a: float = 1.2,
        b: float = 0.5,
        sine_exp: int = 3,
        sine_factor: int = 5,
            is_test: bool = False,
        **kwargs,
    ):
        """_summary_

        Parameters
        ----------
        n_samples : int
            number of samples
        seed : int
            seed for reproducibility
        p : int, optional
            numer of dimensions, by default 1
        cond_exp : callable, optional
            conditional expectation for y, by default None. If None, it is set to
            lambda x: np.sin(1 / (x[:, 0] ** 3))
        noise_sd_fn : underlying function for the noise, optional
            , by default None. If None, it is set to lambda x: (x[:, 0] ** 3)
        x_dist : callable, optional
            distribution of the instances, by default None. If None, it is set to
            partial(np.random.beta, a=1 + 0.2, b=0.5)
        a: float, optional
            first parameter for the beta distribution, by default 1.2
        b: float, optional
            second parameter for the beta distribution, by default 0.5
        """
        # For brevity, define defaults inline if not provided
        if cond_exp is not None:
            raise ValueError("cond_exp cannot be None")
        cond_exp = lambda x: 0.5 * (np.sin(1 / (sine_factor * (x ** sine_exp))) + 1)
        self.cond_exp = cond_exp


        self.noise_sd_fn = noise_sd_fn
        if x_dist is not None:
            self.x_data = x_dist(n_samples)
        else:
            # Build inputs
            if not is_test:
                self.x_data = get_beta_samples(a=a, b=b, num_points=n_samples, seed=seed)
            else:
                self.x_data = get_uniform_data(from_val=0.16, to_val=1.16, num_points=n_samples, seed=seed)

        self.y_data = generate_function_dependent_binary_data(
            self.x_data,
            fct=cond_exp,
            seed=seed,
        )

        self.x_data = torch.from_numpy(self.x_data).float()
        self.y_data = torch.from_numpy(self.y_data).float()
        self.x_data = self.x_data.unsqueeze(-1)
        self.y_data = self.y_data.unsqueeze(-1)


    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        return {
            "x": self.x_data[idx],
            "y": self.y_data[idx],
        }

    @property
    def x(self):
        return self.x_data

    @property
    def y(self):
        return self.y_data

    @x.setter
    def x(self, x):
        self._x = x

    @y.setter
    def y(self, y):
        self._y = y


class BinaryDataModule(AbstractLightningDataModule):
    """
    Lightning DataModule for the SineDataset.
    """

    def __init__(
        self,
        n_samples_train: int,
        n_samples_val: int,
        n_samples_test: int,
        seed_train: int = 42,
        seed_val: int = 43,
        seed_test: int = 44,
        p: int = 1,
        batch_size: int = 32,
        **kwargs
    ):
        """_summary_

        Parameters
        ----------
        n_samples_train : int
            number of training samples
        n_samples_val : int
            number of validation samples
        n_samples_test : int
            number of test samples
        seed_train : int, optional
            seed for reproducibility, by default 42
        seed_val : int, optional
            seed for validation set, by default 43
        seed_test : int, optional
            seed for test set, by default 44
        p : int, optional
            dimension of instances, by default 1
        batch_size : int, optional
            batch size in all dataloaders, by default 32
        a: float, optional
            first parameter for the beta distribution, by default 1.2
        b: float, optional
            second parameter for the beta distribution, by default 0.5
        """
        super().__init__()
        self.n_samples_train = n_samples_train
        self.n_samples_val = n_samples_val
        self.n_samples_test = n_samples_test
        self.seed_train = seed_train
        self.seed_val = seed_val
        self.seed_test = seed_test
        self.p = p
        self.batch_size = batch_size
        self.dataset_kwargs = kwargs

        self._train_data = None
        self._val_data = None
        self._test_data = None

        self.train_dataset = BinaryDataset(
            n_samples_train, seed_train, p, **self.dataset_kwargs
        )
        self._val_data = BinaryDataset(n_samples_val, seed_val, p, **self.dataset_kwargs)

        self._test_data = BinaryDataset(
            n_samples_test, seed_test, p,
            **self.dataset_kwargs, is_test=True,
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
