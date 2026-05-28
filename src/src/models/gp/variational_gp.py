import torch
from typing import Dict, Any
import gpytorch
from src.models.base_model import UncertaintyModel
from src.losses import mean_squared_error
from src.distributions.gp_posterior import HeteroscedasticGPPosterior
from src.models.uncertainty_measures.regression_measures import (
    UncertaintyMeasuresRegression,
)
from src.models.parameters_models.model_config import ModelConfig


class HeteroscedasticGPRegressor(UncertaintyModel):
    """
    A variational heteroscedastic GP regressor that inherits from UncertaintyModel,
    but expects the user to provide an MLL (loss_fct) or a callable that builds one.
    """

    def __init__(
        self,
        model_config: ModelConfig,
    ):
        # Initialize the parent class
        super().__init__(**model_config.model_dump())

        # smaples from the posterior
        self.predictions_mu = None  # will be shape (prediction_smaples, num_points)
        self.predictions_sigma = None

        # parameters for variance and mean prediction
        self.f_mean = None
        self.f_var = None
        self.noise_var = None
        # self.fc_dist = None

        # Define the likelihood
        self.likelihood = model_config.likelihood_cls
        self.uncertainty_measures = UncertaintyMeasuresRegression()
        self.mll = model_config.loss_fct(
            self.likelihood, self.model, num_data=model_config.num_data
        )
        self.version = f"lr_{model_config.learning_rate}_epochs_{model_config.max_epochs}_{model_config.kernel}"

    def step(self, batch: Dict) -> tuple[torch.Tensor, Dict[str, Any]]:
        """
        Single step for training/validation.

        Returns
        -------
        (loss, metrics) where loss is the negative log-likelihood,
        metrics is e.g. {"nll": loss.item()}
        """
        x = batch["x"]
        y = batch["y"]
        # squeeze if possible
        y = y.squeeze(-1) if y.dim() > 1 else y
        output_dist = self.model(x)
        loss = -self.mll(output_dist, y)  # Negative log-likelihood using MLL
        # sum if loss is more than one element
        if len(loss.shape) > 0:
            loss = loss.sum()
        self.log("train_loss", loss, on_step=True, on_epoch=True)

        return loss

    def _val_step(self, batch: Dict):

        x = batch["x"]
        y = batch["y"]
        y = y.squeeze(-1) if y.dim() > 1 else y
        output_dist = self.model(x)
        # mean prediction for f
        f_mean = output_dist.mean[0, :] 
        # mean prediction for the noise
        noise_mean = torch.exp(output_dist.mean[1, :])
        # put f_mean and noise_mean together with predictions[:,0] => f_mean
        # predictions[:,1] => noise_mean
        predictions = torch.stack([f_mean, noise_mean], dim=1)
        mse = mean_squared_error(predictions, y)
        loss = -self.mll(output_dist, y)
        if len(loss.shape) > 0:
            loss = loss.sum()
        self.log("val_mse", mse, on_step=False, on_epoch=True)

        self.log("val_loss", loss, on_step=False, on_epoch=True)
        return {"val_loss": loss}

    def _predict_step(self, batch: Dict) -> tuple[torch.Tensor, torch.Tensor]:
        """
        predicts both the variance of the two GP's, the mean prediction,
        as well as samples parameters (mu, sigma) from the posterior distribution.
        """
        x = batch["x"]
        # self.model.eval()
        with gpytorch.settings.fast_pred_var():
            dist = self.model(x)
            f_mean = dist.mean[0, :]
            f_var = dist.variance[0, :]
            log_noise = dist.mean[1, :]
            noise_var = torch.exp(log_noise)
            # sample
            samples = dist.rsample(torch.Size([self.prediction_samples]))
            # f samples: smaples for mean
            mu_samples = samples[:, 0, :]
            # sigma samples: smaples for exp(g), corresponding to the variance
            sigma_samples = torch.exp(samples[:, 1, :])
        self.predictions_mu = mu_samples.view(self.prediction_samples, -1)
        self.predictions_sigma = sigma_samples.view(self.prediction_samples, -1)
        self.f_mean = f_mean
        self.f_var = f_var
        self.noise_var = noise_var

        # return f_mean, f_var, noise_var, total_var

    def sample(self, x: torch.Tensor) -> torch.Tensor:
        """
        Sample from the posterior at input x.

        """
        self.model.eval()
        with torch.no_grad():
            fct_dist = self.model(x)
            samples = fct_dist.rsample(torch.Size([self.prediction_samples]))
            # f samples: smaples for mean
            mu_samples = samples[:, 0, :]
            # sigma samples: smaples for exp(g), corresponding to the variance
            sigma_samples = torch.exp(samples[:, 1, :])
        self.predictions_mu = mu_samples.view(self.prediction_samples, -1)
        self.predictions_sigma = sigma_samples.view(self.prediction_samples, -1)
        return mu_samples, sigma_samples

    def calculate_uncertainties(self):
        """calculates different measures for aleatoric and epistemic uncertainty based on
        sampling predictions for the mean (mu/f), and the variance (sigma^2, modeled by GP
        as log(sigma^2) = g). The measures are based on the variance decomposition, distance
        based measures, and loss based measures.
        """
        self.uncertainty_measures.calculate_uncertainties(
            self.predictions_mu, self.predictions_sigma
        )

    def predict_second_order(self, x: torch.Tensor) -> HeteroscedasticGPPosterior:

        self.model.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            dist = self.model(x)
            f_mean = dist.mean[0, :]  # shape [N]
            f_var = dist.variance[0, :]  # shape [N]
            log_noise = dist.mean[
                1, :
            ]  # shape [N], if your model's second dimension is log_noise
            noise_var = torch.exp(log_noise)  # shape [N

        return HeteroscedasticGPPosterior(f_mean, f_var, noise_var)