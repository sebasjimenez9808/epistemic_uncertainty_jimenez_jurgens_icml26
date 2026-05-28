from typing import Dict
import torch
import lightning as pl
from lightning import Callback

from src.losses import mean_squared_error
from src.models.base_model import UncertaintyModel
from src.models.uncertainty_measures.regression_measures import UncertaintyMeasuresRegression
from src.models.parameters_models.model_config import ModelConfig
from src.utils.seed_manager import set_seed


class LaplaceNet(UncertaintyModel):
    def __init__(self, model_config: ModelConfig):
        super(LaplaceNet, self).__init__(**model_config.model_dump())
        self.laplace_approximation = None
        self.predictions_sigma = None
        self.predictions_mu = None
        self.seed_init = model_config.seed_model
        self.uncertainty_measures = UncertaintyMeasuresRegression()

        self.prior_precision = model_config.prior_precision
        self.sigma_noise = model_config.sigma_noise
        self.version = f"lr_{model_config.learning_rate}_pp_{model_config.prior_precision}_sn_{model_config.sigma_noise}_me_{model_config.max_epochs}"

    def step(self, batch: Dict):
        x = batch["x"]
        y = batch["y"]
        pred = self.model(x)
        loss = self.loss_fct(pred, y)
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
        self.model.train()
        set_seed(self.seed_init)
        torch.set_grad_enabled(True)
        preds_la, preds_map = self.laplace_approximation.linear_sampling(x, num_samples=self.prediction_samples,
                                                                         model=self.model)
        self.predictions_mu = preds_la[:, :, 0]
        if self.dataset != "binary_data":
            self.predictions_sigma = torch.exp(preds_la[:, :, 1])

    def calculate_uncertainties(self):
        if self.dataset != "binary_data":
            self.uncertainty_measures.calculate_uncertainties(
            self.predictions_mu, self.predictions_sigma
        )

class LaplaceStep:
    """ Hook for Laplace approximation with general Gauss-Newton matrix to be used
    in the callback of the training loop."""
    def __init__(self):
        self.cov = None
        self.H = None
        self.map_mean = None
        self.n_data = None
        self.sigma_noise = None
        self.prior_precision = None
        self.param_vector = None
        self.num_params = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def jacobian_params(model, data, k=True):
        """Compute Jacobian of parameters.

        model: model whose parameters to take gradient of
        data: input data to model
        Returns:
            Jacobian of model output w.r.t. to model parameters

        """
        model.zero_grad()
        output = model(data)
        Jacs = list()
        for i in range(output.shape[1]):
            jacobian = []
            for j in range(output.shape[0]):
                model.zero_grad()  # Zero the gradients before each backward pass

                # Compute the gradient of the output[j][i] with respect to the model parameters
                output[j, i].backward(retain_graph=True)

                # Collect the gradients and append to the jacobian list
                grad = torch.cat([p.grad.data.flatten() for p in model.parameters()])
                grad = grad.detach()

                jacobian.append(grad)

        Jacs.append(torch.stack(jacobian))
        Jacs = torch.cat(Jacs, dim=0)
        return Jacs.detach().squeeze(), output.detach()

    def params_to_vector(self, model: pl.LightningModule):
        param_vector = torch.cat([param.view(-1) for param in model.parameters()])
        self.num_params = param_vector.shape[0]
        return param_vector

    def compute_mean_and_cov(self, train_loader, criterion: callable,
                             model: pl.LightningModule):
        """
        Compute mean and covariance for laplace approximation with general gauss newton matrix

        train_loader: DataLoader
        criterion: Loss criterion used for training
        """
        precision = torch.eye(self.num_params, device=self.device) * self.prior_precision

        loss = 0
        self.n_data = len(train_loader.dataset)

        for batch in train_loader:
            X = batch["x"].to(self.device)
            y = batch["y"].to(self.device)
            m_out = model(X)
            batch_loss = criterion(m_out, y)
            # jac is of shape N x num_params
            jac, _ = self.jacobian_params(model, X)


            # hess is diagonal matrix of shape of NxN, where N is X.shape[0] or batch_size
            hess = torch.eye(X.shape[0], device=self.device)
            precision += jac.T @ hess @ jac

            loss += batch_loss.item()

        self.n_data = len(train_loader.dataset)
        self.map_mean = self.params_to_vector(model)
        self.H = precision
        self.cov = torch.linalg.inv(precision.to("cpu"))

    def fit_laplace(self, data_loader: torch.utils.data.DataLoader,
                    loss_fct: callable, model: pl.LightningModule,
                    prior_precision: float, sigma_noise: float):
        self.prior_precision = prior_precision
        self.sigma_noise = sigma_noise
        self.param_vector = self.params_to_vector(model=model)
        self.compute_mean_and_cov(data_loader, criterion=loss_fct, model=model)

    def linear_sampling(self, X, model: pl.LightningModule,
                        num_samples: int):
        """Prediction method with linearizing models and mc samples

        X: prediction input
        num_samples: how many mc samples to draw

        Returns:
            laplace prediction and model map prediction

        """
        theta_map = self.params_to_vector(model=model)

        jac, model_map = self.jacobian_params(model, X)

        offset = model_map - jac @ theta_map.unsqueeze(-1)

        # reparameterization trick
        covs = self.cov @ torch.randn(len(theta_map), num_samples)

        theta_samples = theta_map.to("cpu") + covs.T  # num_samples x num_params
        preds = list()

        for i in range(num_samples):
            pred = offset.to("cpu") + jac @ theta_samples[i].unsqueeze(-1)
            preds.append(pred.detach())

        preds = torch.stack(preds)

        return preds, model_map



class LaplaceCallback(Callback):
    def on_train_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        laplace_step = LaplaceStep()
        laplace_step.fit_laplace(data_loader=trainer.train_dataloader, loss_fct=pl_module.loss_fct,
                                 model=pl_module.model, prior_precision=pl_module.prior_precision,
                                 sigma_noise=pl_module.sigma_noise)
        pl_module.laplace_approximation = laplace_step