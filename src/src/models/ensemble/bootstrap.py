from typing import List
import copy

from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from tqdm import tqdm
import torch
import lightning as pl

from src.models.base_model import GeneralCallbacks
from src.models.ensemble.mc_dropout import MCDropoutNet
from src.models.parameters_models.model_config import ModelConfig
from src.models.uncertainty_measures.regression_measures import (
    UncertaintyMeasuresRegression,
)


class Bootstrap:
    def __init__(self, model_config: ModelConfig):
        self.predictions_sigma = None
        self.predictions_mu = None
        self.dataset = None
        self.n_models = model_config.prediction_samples
        self.model_name = copy.deepcopy(model_config.model_name)
        self.model_type = copy.deepcopy(model_config.model_type)
        self.models = self.initialize_models(copy.deepcopy(model_config))
        self.version = f"lr_{model_config.learning_rate}_ps_{model_config.prediction_samples}_me_{model_config.max_epochs}"
        self.trainers = self.initialize_trainers(self.n_models, max_epochs=model_config.max_epochs,
                                                 model_name=model_config.model_name,
                                                 version=self.version,
                                                 model_type=self.model_type,
                                                 check_val_every_n_epoch=model_config.check_val_every_n_epoch,
                                                 dataset=model_config.dataset,
                                                 devices=model_config.devices, accelerator=model_config.accelerator,
                                                 fine_tuning_mode=model_config.fine_tuning_mode,
                                                 early_stopping=model_config.early_stopping)

        self.uncertainty_measures = UncertaintyMeasuresRegression()
        self.hidden_dim = model_config.hidden_dim
        self.hidden_layers = model_config.hidden_layers
        self.prediction_samples = model_config.prediction_samples
        self.output_dim = model_config.latent_dim

    @staticmethod
    def initialize_trainers(n_generators: int, max_epochs: int, model_name: str,
                            check_val_every_n_epoch: int,
                            early_stopping: bool,
                            version: str, model_type: str,
                            devices: int, dataset: str, accelerator: str,
                            fine_tuning_mode: bool) -> List[pl.Trainer]:
        """
        Initialize pytorch lighting trainers for each model in the ensemble
        """
        loggers = [
            TensorBoardLogger(save_dir=f"../models_logs/{dataset}/{model_type}/{model_name}",
                              version=version,
                              name=f"{model_name}_{i}") for i in range(n_generators)
        ]
        callbacks = [GeneralCallbacks(),
                     ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=1,
                                     filename="val_loss_{epoch:02d}"),
                     ModelCheckpoint(monitor="val_mse", mode="min", save_top_k=1,
                                     filename="val_mse_{epoch:02d}")
                     ]
        if early_stopping:
            callbacks.append(EarlyStopping(monitor="val_loss", mode="min", patience=5))
        return [pl.Trainer(max_epochs=max_epochs,
                           callbacks=callbacks,
                           logger=logger,
                           gradient_clip_val=1.0,
                           check_val_every_n_epoch=10 if not fine_tuning_mode else check_val_every_n_epoch,
                           accelerator=accelerator, devices="auto" if accelerator == "cpu" else [devices],
                           strategy="auto",
                           enable_progress_bar=True) for _, logger in enumerate(loggers)]

    def initialize_models(self, model_config: ModelConfig):
        """
        Initialize the models for the ensemble. The seed for each model is set to 42 + i * 10, this always
        guarantees that the models are initialized with different weights.
        The seed for training data is only set to 42 + i * 10 if resample is set to True, that is for the reference
        distribution. Otherwise, the seed is set to 42 for all models.
        """
        neural_networks = []
        # Make sure we only have one prediction from each model
        setattr(model_config, "prediction_samples", 1)
        for i in range(self.n_models):
            setattr(model_config, "model_name", f"{model_config.model_name}{i + 1}")
            setattr(model_config, "seed_model", 42 + i * 10)
            # MC Dropout but with dropout rate 0
            neural_networks.append(
                MCDropoutNet(model_config=model_config)
            )
        return neural_networks

    def train_model_list(
            self,
            data_modules: List[pl.LightningDataModule]
    ):
        """Calls the training step for each model in the ensemble, progress bar is disabled
        because the ensemble training is already wrapped in a progress bar."""
        for i, model in tqdm(
                enumerate(self.models),
                total=len(self.models),
                desc="Training per model",
        ):
            self.trainers[i].fit(self.models[i], data_modules[i])

    def predict(self, data_module: pl.LightningDataModule):
        for i, model in enumerate(self.models):
            self.trainers[i].predict(self.models[i], data_module, return_predictions=True)

    def calculate_uncertainties(self):
        """
        Stack predictions from all models and calculate the uncertainty measures to be stored
        in the uncertainty_measures object
        """
        self.predictions_mu = torch.stack([model.predictions_mu for model in self.models], dim=0)
        if self.output_dim == 2:
            self.predictions_sigma = torch.stack([model.predictions_sigma for model in self.models], dim=0)
            self.uncertainty_measures.calculate_uncertainties(self.predictions_mu, self.predictions_sigma)


    def predict_second_order(self, inputs):
        pass
