from typing import Dict

import torch
from src.distributions import SecondOrderPosterior
from src.losses import mean_squared_error
from src.models.base_model import UncertaintyModel
from src.models.parameters_models.model_config import ModelConfig
from src.models.uncertainty_measures.regression_measures import UncertaintyMeasuresRegression


class MCDropoutNet(UncertaintyModel):
    def __init__(self, model_config: ModelConfig):
        super().__init__(**model_config.model_dump())
        self.predictions_sigma = None
        self.predictions_mu = None
        self.prediction_samples = model_config.prediction_samples
        self.uncertainty_measures = UncertaintyMeasuresRegression()
        self.losses = []
        self.version = f"lr_{model_config.learning_rate}_dr_{model_config.dropout_rate}"

    def calculate_uncertainties(self):
        """
        Make predictions on the test data and calculate the uncertainty measures to be stored
        in the uncertainty_measures object
        """
        if self.output_dim == 2:
            self.uncertainty_measures.calculate_uncertainties(self.predictions_mu, self.predictions_sigma)

    def predict_second_order(self, inputs) -> SecondOrderPosterior:
        pass

    def step(self, batch: Dict):
        x = batch["x"]
        y = batch["y"]
        pred = self.model(x)
        loss = self.loss_fct(pred, y)
        if not torch.isfinite(loss):
            self.log("warning", "Non-finite loss detected!")
            raise ValueError(f"Non-finite loss: {loss}")
        self.losses.append(loss)
        return loss

    def _val_step(self, batch: Dict):
        x = batch["x"]
        y = batch["y"]
        pred = self.model(x)
        loss = self.loss_fct(pred, y)
        mse = mean_squared_error(pred, y)
        self.log("val_loss", loss)
        self.log("val_mse", mse)
        return loss

    def _predict_step(self, batch):
        x = batch["x"]

        predictions_mean, predictions_sigma = [], []
        self.model.enable_dropout_in_eval()
        for _ in range(self.prediction_samples):
            with torch.no_grad():
                pred = self.model(x)
            predictions_mean.append(pred[:, 0])
            if self.output_dim == 2:
                predictions_sigma.append(torch.exp(pred[:, 1]))

        self.predictions_mu = torch.stack(predictions_mean, dim=0)
        if self.output_dim == 2:
            self.predictions_sigma = torch.stack(predictions_sigma, dim=0)

