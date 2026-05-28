from typing import Dict, Any
import torch
import torch.nn.functional as F
import torch.nn as nn
import lightning as pl

from src.models.base_model import UncertaintyModel
from src.losses import DERLossNIG, mean_squared_error
from src.distributions.normal import NormalInverseGammaPosterior
from src.models.parameters_models.model_config import ModelConfig
from src.models.uncertainty_measures.regression_measures import (
    UncertaintyMeasuresRegression,
)


class DeepEvidentialNIGRegressor(UncertaintyModel):
    """
    A univariate Deep Evidential Regression model, using the Normal-Inverse-Gamma (NIG) distribution
    as second-order distribution.
    We expect the final layer of the architecture to output (4) parameters:
       gamma, nu, alpha, beta
    each shape [batch_size, 1] for 1D targets. The model is trained using the loss proposed in Amini et al,
    which consists ofan expected lof likelihood term plus a regularization term, based on the evidence.
    """

    def __init__(
        self,
        model_config: ModelConfig,
    ):

        super().__init__(**model_config.model_dump())

        self.predictions_mu = None
        self.predictions_sigma = None

        # predictions for NIG parameters
        self.predictions_gamma = None
        self.predictions_nu = None
        self.predictions_alpha = None
        self.predictions_beta = None

        self.uncertainty_measures = UncertaintyMeasuresRegression()
        self.version = f"lr_{model_config.learning_rate}_reg_{model_config.lambda_reg}_{model_config.reg_type}_{model_config.exp_type}"

    def step(self, batch: Dict) -> tuple[torch.Tensor, Dict[str, Any]]:
        """
        Called by training_step/validation_step. We parse the NIG parameters
        from the model's output, compute the DER loss, and return it.

        Returns
        -------
        (loss, metrics_dict).
        PyTorch Lightning will interpret the first item as the scalar to optimize.
        """
        x = batch["x"]
        y = batch["y"]  # shape [batch_size] or [batch_size, 1]

        preds = self.model(x)

        gamma = preds[..., 0:1]  # unconstrained (since it's a location parameter)
        nu = F.softplus(preds[..., 1:2])
        eps = 1e-6
        nu = torch.clamp(nu, min=eps)
        alpha = (
            F.softplus(preds[..., 2:3]) + 1.0
        )  # softplus + 1 to ensure positivity and >1
        beta = F.softplus(preds[..., 3:4])  # softplus to ensure positivity

        params_nig = [gamma, nu, alpha, beta]
        loss = self.loss_fct(params_nig, y)
        self.log("train_loss", loss, on_step=True, on_epoch=True)

        return loss

    def _predict_step(self, batch: Dict) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return a mean & total variance (like the GP approach does).
        However, the NIG approach yields an explicit 'mu' (gamma) and total variance
        from the sum of aleatoric + epistemic. We'll define how.

        For univariate NIG:
          mu = gamma
          total_variance = E[σ^2] + ??? => alpha/(nu*(alpha-1)) if alpha>1 ??? from formula
        We'll define a typical formula from the literature:
           predicted mean = gamma
           predicted var = beta / ( (alpha - 1) ), if alpha > 1
        This is the "expected noise variance." For epistemic, we might do another formula.
        """
        x = batch["x"]

        # predict second order distribution
        second_order_posterior = self.predict_second_order(x)
        # get mean and variance samples
        mu_samples, sigma2_samples = second_order_posterior.sample(
            n_samples=self.prediction_samples
        )
        self.predictions_mu = mu_samples.T
        self.predictions_sigma = sigma2_samples.T
        # get parameters of NIG distribution
        self.predictions_gamma = second_order_posterior.mu
        self.predictions_nu = second_order_posterior.lambd
        self.predictions_alpha = second_order_posterior.alpha
        self.predictions_beta = second_order_posterior.beta

    def calculate_uncertainties(self):
        # get instances from test set
        self.uncertainty_measures.calculate_uncertainties(
            self.predictions_mu, self.predictions_sigma
        )

    def _val_step(self, batch: Dict):

        x = batch["x"]
        y = batch["y"]

        # predict second order distribution
        dist = self.predict_second_order(x)
        # get parameters of normal-inverse-gamma distribution
        params_nig = [dist.mu, dist.lambd, dist.alpha, dist.beta]
        # get mean of mu and sigma
        mean_preds = dist.mean()
        assert mean_preds.shape == (x.shape[0], 2), f"mean_preds shape: {mean_preds.shape}"
        # calculate loss 
        val_loss = self.loss_fct(params_nig, y)
        # calculate mse
        mse = mean_squared_error(mean_preds, y)
        self.log("val_mse", mse, on_step=True, on_epoch=True)
        self.log("val_loss", val_loss, on_step=True, on_epoch=True)
        # log parameters of NIG distribution
        self.log("gamma", params_nig[0].mean(), on_step=True, on_epoch=True)
        self.log("nu", params_nig[1].mean(), on_step=True, on_epoch=True)
        self.log("alpha", params_nig[2].mean(), on_step=True, on_epoch=True)
        self.log("beta", params_nig[3].mean(), on_step=True, on_epoch=True)

        # log the parameters of the NIG distribution

        # preds = self.model(x)
        # gamma = preds[..., 0:1]
        # nu = F.softplus(preds[..., 1:2])
        # alpha = F.softplus(preds[..., 2:3]) + 1.0
        # beta = F.softplus(preds[..., 3:4])

        # params_nig = [gamma, nu, alpha, beta]
        # val_loss = self.loss_fct(params_nig, y)
        # mse = mean_squared_error(gamma, y) # bugfix: preds are NOT the predicted parameters, just gamma
        # self.log("val_mse", mse)

        # self.log("val_loss", val_loss)
        # # log parameters of NIG distribution
        # self.log("gamma", gamma.mean())
        # self.log("nu", nu.mean())
        # self.log("alpha", alpha.mean())
        # self.log("beta", beta.mean())

        return {"loss": val_loss}


    def predict_second_order(self, inputs: torch.Tensor):
        """predict second order posterior distribution (empirical or analytical)

        Parameters
        ----------
        inputs : torch.Tensor of shape [batch_size, input_dim]
            input to the model

        """
        # get gamma, nu, alpha, beta from model
        # self.model.eval()
    # with torch.no_grad():
        preds = self.model(inputs)
        gamma = preds[..., 0:1]
        nu = F.softplus(preds[..., 1:2])
        alpha = F.softplus(preds[..., 2:3]) + 1.0
        beta = F.softplus(preds[..., 3:4])

        return NormalInverseGammaPosterior(mu=gamma, lambd=nu, alpha=alpha, beta=beta)