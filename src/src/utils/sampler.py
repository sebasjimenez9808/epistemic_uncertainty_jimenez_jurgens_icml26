import numpy as np
import lightning as pl
import torch

from src.models.data_models import RegressionData


def sample_bootstrap_data(datamodule: pl.LightningDataModule | RegressionData, bootstrap_size: float, replacement: bool,
                          seed: int) -> RegressionData:
    rng = np.random.default_rng(seed=seed)
    indices = rng.choice(len(datamodule.train_data.x),
                         int(len(datamodule.train_data.x) * bootstrap_size), replace=replacement)
    datamodule.train_dataset.x = datamodule.train_dataset.x[indices]
    datamodule.train_dataset.y = datamodule.train_dataset.y[indices]
    return datamodule

def modify_data_for_hmc(datamodule: pl.LightningDataModule | RegressionData, seed: int,
                        steps_per_sample: int):
    """ For HMC in a batch-way, we need to perform one 'step' per sample.
    Every step is done over a batch, so every step there is one training step
    in pytorch lighting logic. In order to have the correct amount of steps
    and preserve stochasticity in the process we need this function to
    sample from the data."""
    rng = np.random.default_rng(seed=seed)
    indices = rng.choice(datamodule.n_batches, steps_per_sample, replace=True)

    selected_batches = []
    train_dataloader = datamodule.train_dataloader()

    for i in indices:
        for j, batch in enumerate(train_dataloader):
            if j == i:
                selected_batches.append(batch)

    all_inputs = torch.cat([batch['x'] for batch in selected_batches], dim=0)
    all_targets = torch.cat([batch['y'] for batch in selected_batches], dim=0)

    datamodule.train_dataset.x = all_inputs
    datamodule.train_dataset.y = all_targets

    datamodule.shuffle_train = False

    return datamodule