from typing import Callable
from pydantic import BaseModel, Field


class DatasetConfig(BaseModel):
    from_val: int
    to_val: int
    n_samples_train: int
    from_val_test: int
    to_val_test: int
    n_samples_test: int
    n_samples_val: int
    increase_at_center: bool
    increase_at_center_test: bool
    data_fct: Callable
    data_fct_test: Callable
    noise: str
    noise_test: str
    seed_train: int
    seed_test: int
    seed_val: int
    batch_size: int
    dataset: str
    noise_std: float
    input_dim: int = Field(default=1)

class SineDatasetConfig(BaseModel):
    n_samples_train: int = Field(default=1000)
    n_samples_val: int = Field(default=1000)
    n_samples_test: int = Field(default=10000)
    seed_train: int = Field(default=42)
    seed_val: int = Field(default=43)
    seed_test: int = Field(default=44)
    p: int = Field(default=1)
    batch_size: int = Field(default=32)
    dataset: str = Field(default="sine_data")
    input_dim: int = Field(default=1)
    noise_sd_fn: Callable = Field(default=lambda x: (x ** 4))
    from_val: float = Field(default=0.0)
    to_val: float = Field(default=1.0)

class TaxiDatasetConfig(BaseModel):
    seed_train: int = Field(default=43)
    batch_size: int = Field(default=32)
    dataset: str = Field(default="taxi_data")
    input_dim: int = Field(default=12)
    train_subset: float = Field(default=1.0)
    n_samples_train: int = Field(default=1000)

class BinaryDatasetConfig(BaseModel):
    n_samples_train: int = Field(default=1000)
    n_samples_val: int = Field(default=1000)
    n_samples_test: int = Field(default=10000)
    seed_train: int = Field(default=42)
    seed_val: int = Field(default=43)
    seed_test: int = Field(default=44)
    p: int = Field(default=1)
    batch_size: int = Field(default=32)
    dataset: str = Field(default="binary_data")
    input_dim: int = Field(default=1)
    noise_sd_fn: Callable = Field(default=lambda x: (x ** 4))
    from_val: float = Field(default=0.0)
    to_val: float = Field(default=1.0)