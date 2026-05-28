import copy
from functools import partial
from typing import List, Any, Dict

import torch
from collections import OrderedDict
from torch import nn
from torch import Tensor

from src.losses import mean_squared_error
from src.models.architectures.bayesian import LinearVariational
from src.models.base_model import UncertaintyModel
from src.models.parameters_models.model_config import ModelConfig
from src.models.uncertainty_measures.regression_measures import UncertaintyMeasuresRegression


def get_kl_loss(model: nn.Module) -> Tensor:
    """Compute the KL Loss of model.

    Args:
        model: pytorch model with variational layers

    Returns:
        summed kl loss of model
    """
    kl_loss = None
    for layer in model.modules():
        if hasattr(layer, "kl_loss"):
            if kl_loss is None:
                kl_loss = layer.kl_loss()
            else:
                kl_loss += layer.kl_loss()
    assert kl_loss is not None
    return kl_loss


def map_stochastic_module_names(model: nn.Module, stochastic_modules_to_transform: List[str | int] = None) -> List[str]:
    ordered_module_names: list[str] = []
    # ignore batchnorm
    for name, val in model.named_parameters():
        # module = getattr(model, )
        ordered_module_names.append(".".join(name.split(".")[:-1]))
    ordered_module_names = list(OrderedDict.fromkeys(ordered_module_names))

    # split of weight/bias
    ordered_module_params = [
        name for name, val in list(model.named_parameters())
    ]  # all
    module_names = [".".join(name.split(".")[:-1]) for name in ordered_module_params]
    # remove duplicates due to weight/bias
    module_names = list(set(module_names))

    module_names = [name for name in module_names if name != ""]  # remove empty string

    if not stochastic_modules_to_transform:  # None means fully stochastic
        part_stoch_names = module_names.copy()
    elif all(isinstance(elem, int) for elem in stochastic_modules_to_transform):
        part_stoch_names = [
            ordered_module_names[idx] for idx in stochastic_modules_to_transform
        ]  # retrieve last ones
    elif all(isinstance(elem, str) for elem in stochastic_modules_to_transform):
        assert set(stochastic_modules_to_transform).issubset(module_names), (
            f"Model only contains these parameter modules {module_names}, "
            f"and you requested {stochastic_modules_to_transform}."
        )
        part_stoch_names = stochastic_modules_to_transform
    else:
        raise ValueError
    return part_stoch_names


class VariationalInferenceELBO(UncertaintyModel):
    def __init__(self, model_config: ModelConfig):
        super(VariationalInferenceELBO, self).__init__(**model_config.model_dump())
        self.model_config = copy.deepcopy(model_config)
        self.predictions_sigma = None
        self.predictions_mu = None
        self.uncertainty_measures = UncertaintyMeasuresRegression()
        self.deterministic_to_bnn(stochastic_modules_to_transform=[-1])

        self.num_training_points = model_config.num_training_points
        self.beta = model_config.beta
        self.burn_in = model_config.burn_in
        self.num_mc_samples_train = model_config.num_mc_samples_train
        self.num_mc_samples_test = model_config.num_mc_samples_test

        self.save_hyperparameters(self.return_hparams())
        self.version = f"lr_{model_config.learning_rate}_beta_{model_config.beta}_nmc_{model_config.num_mc_samples_train}"

    def return_hparams(self):
        return {
            "weight_decay": 1e-5,
            "num_mc_samples_train": self.num_mc_samples_train,
            "num_mc_samples_test": self.num_mc_samples_test,
            "burnin_epochs": self.burn_in,
        }

    def deterministic_to_bnn(self, stochastic_modules_to_transform: List[str | int]):
        """
        Convert a deterministic model to a Bayesian Neural Network
        self.model must be a nn.Module instance
        """
        stochastic_module_names = map_stochastic_module_names(self.model, stochastic_modules_to_transform)

        for name in stochastic_module_names:
            layer_names = name.split(".")
            current_module = self.model
            for l_name in layer_names[:-1]:
                current_module = dict(current_module.named_children())[l_name]

            target_layer_name = layer_names[-1]
            current_layer = dict(current_module.named_children())[target_layer_name]

            if isinstance(current_layer, nn.Linear):
                setattr(
                    current_module,
                    target_layer_name,
                    LinearVariational(
                        in_features=current_layer.in_features,
                        out_features=current_layer.out_features,
                        bias=current_layer.bias is not None,

                    ),
                )
            else:
                pass

    def adapt_output_for_metrics(self, out: Tensor) -> Tensor:
        """Adapt model output to be compatible for metric computation.

        Args:
            out: output from the model

        Returns:
            mean output
        """
        return out[:, 0:1]

    def compute_task_loss(self, pred: Tensor, y: Tensor) -> Tensor:
        """Compute the loss for the respective task for a single sampling iteration.

        Args:
            pred: model_prediction
            y: target

        Returns:
            nll loss for the task
        """
        if self.current_epoch < self.hparams['burnin_epochs'] or isinstance(
                self.loss_fct, nn.MSELoss
        ):
            # compute mse loss with output noise scale, is like mse
            loss = torch.nn.functional.mse_loss(self.adapt_output_for_metrics(pred), y)
        else:
            # after burnin compute nll with log_sigma
            loss = self.loss_fct(predictions=pred, y=y)
        return loss

    def compute_elbo_loss(self, X: Tensor, y: Tensor) -> tuple[Tensor]:
        """Compute the ELBO loss with mse/nll.

        Args:
            X: input data
            y: target

        Returns:
            negative elbo loss and mean model output [batch_size]
            for logging
        """
        model_preds: list[Tensor] = []
        pred_losses = torch.zeros(self.hparams['num_mc_samples_train'])

        for i in range(self.hparams['num_mc_samples_train']):
            # mean prediction
            pred = self.model.forward(X)
            pred_losses[i] = self.compute_task_loss(pred, y)
            model_preds.append(self.adapt_output_for_metrics(pred).detach())

        mean_pred = torch.stack(model_preds, dim=-1).mean(-1)
        # dimension [batch_size]

        mean_pred_nll_loss = torch.mean(pred_losses)
        # shape 0, mean over batch_size, this is "the S factor":)
        # need to potentially multiply by full training set size

        mean_kl = get_kl_loss(self.model)

        negative_beta_elbo = (
                self.num_training_points * mean_pred_nll_loss + self.beta * mean_kl
        )

        return negative_beta_elbo, mean_pred

    def exclude_from_wt_decay(
            self, named_params, weight_decay: float, skip_list: list[str] = ("mu", "rho")
    ):
        """Exclude non VI parameters from weight_decay optimization.

        Args:
            named_params: named parameters of the model
            weight_decay: weight decay factor
            skip_list: list of strings that if found in parameter name
                excludes the parameter from weight decay

        Returns:
            split parameter groups for optimization with and without
            weight_decay
        """
        params = []
        excluded_params = []
        var_params = []

        for name, param in named_params:
            if not param.requires_grad:
                continue
            elif any(layer_name in name for layer_name in skip_list):
                excluded_params.append(param)
            else:
                if self.model_type == "mlp":
                    params.append(param)
                elif self.model_type == "mean-variance":
                    if "var" in name:
                        var_params.append(param)
                    else:
                        params.append(param)
        if self.model_type == "mlp":
            return [
            {"params": params, "weight_decay": weight_decay},
            {"params": excluded_params, "weight_decay": 0.0},
        ]
        elif self.model_type == "mean-variance":
            return [
                {"params": params, "weight_decay": weight_decay},
                {"params": var_params, "weight_decay": 0.2},
                {"params": excluded_params, "weight_decay": 0.0},
            ]

    def configure_optimizers(self) -> dict[str, Any]:
        """Initialize the optimizer and learning rate scheduler.

        Returns:
            a "lr dict" according to the pytorch lightning documentation
        """
        self.optimizer = partial(torch.optim.Adam, lr=self.learning_rate)
        params = self.exclude_from_wt_decay(
            self.named_parameters(), weight_decay=self.hparams['weight_decay']
        )

        optimizer = self.optimizer(params)

        return {"optimizer": optimizer}


    def step(self, batch: Dict):
        x = batch["x"]
        y = batch["y"]
        loss, _ = self.compute_elbo_loss(x, y)

        return loss

    def _val_step(self, batch: Dict):
        x = batch["x"]
        y = batch["y"]
        loss, pred = self.compute_elbo_loss(x, y)
        self.log("val_loss", loss)
        mse = mean_squared_error(pred, y)
        self.log("val_mse", mse)


        return loss

    def _predict_step(self, batch):
        x = batch["x"]

        predictions_mean, predictions_sigma = [], []
        for _ in range(self.prediction_samples):
            with torch.no_grad():
                pred = self.model(x)
            predictions_mean.append(pred[:, 0])
            if self.dataset != "binary_data":
                predictions_sigma.append(torch.sigmoid(pred[:, 1]))

        self.predictions_mu = torch.stack(predictions_mean, dim=0)
        if self.dataset != "binary_data":
            self.predictions_sigma = torch.stack(predictions_sigma, dim=0)


    def calculate_uncertainties(self):
        if self.dataset != "binary_data":

            self.uncertainty_measures.calculate_uncertainties(
            self.predictions_mu, self.predictions_sigma
        )
