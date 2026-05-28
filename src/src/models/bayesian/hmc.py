from typing import Dict, Any

from lightning import Callback
import lightning as pl

from src.models.base_model import UncertaintyModel
from src.models.hamiltonian.process import predict, sample_model_with_friction
from src.models.hamiltonian.samplers import gibbs, leapfrog_with_friction_one_step
from src.models.hamiltonian.utils import get_model_parameters, get_log_prob_wrapper, get_inverse_matrix
from src.models.uncertainty_measures.regression_measures import (
    UncertaintyMeasuresRegression,
)
from src.models.parameters_models.model_config import ModelConfig
import torch


class HMC(UncertaintyModel):
    def __init__(self, model_config: ModelConfig):
        super(HMC, self).__init__(
            **model_config.model_dump(exclude_none=True)
        )
        self.tau_out = None
        self.tau_list = None
        self.params_hmc_gpu = None
        self.uncertainty_measures = UncertaintyMeasuresRegression()
        self.input_dim = model_config.input_dim
        self.steps_per_sample = model_config.steps_per_sample
        self.burn = model_config.burn
        self.step_size = model_config.step_size
        self.tau = model_config.tau
        self.samples_to_remove = model_config.samples_to_remove
        self.version = f"sps_{model_config.steps_per_sample}_ss_{model_config.step_size}" \
               f"_burn_{model_config.burn}_tau_{model_config.tau}_str_{model_config.samples_to_remove}_me_{model_config.max_epochs}"

    def step(
            self,
            batch: Dict[str, torch.Tensor],

    ):

        x = batch["x"]
        y = batch["y"]

        log_prob_func = get_log_prob_wrapper(model=self.model, model_loss=self.loss_fct, tau_out=1.0,
                             predict=False, x=x, y=y,
                             **self.model_params_for_log_prob)

        self.params, self.momentum = leapfrog_with_friction_one_step(params=self.params, momentum=self.momentum,
                                                           step_size=self.step_size, inv_mass=self.inv_mass,
                                                           log_prob_func=log_prob_func)

    def _val_step(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        pass

    def _predict_step(self, batch: Dict[str, torch.Tensor]):
        x = batch["x"]
        y = batch["y"]

        pred_list, pred_var, log_probs_f = self.make_predictions(
            self.model,
            x=torch.Tensor(x).view(-1, self.input_dim),
            y=torch.Tensor(y).view(-1, 1),
            samples=self.params_hmc_gpu,
            model_loss=self.loss_fct,
            tau_out=self.tau_out,
            tau_list=self.tau_list,
        )
        samples_to_be_delete = self.samples_to_remove if self.max_epochs - self.burn > 100 else self.max_epochs - self.burn - 1
        self.predictions_mu = pred_list[samples_to_be_delete: ]
        if self.dataset != "binary_data":
            self.predictions_sigma = pred_var[samples_to_be_delete: ]

    def calculate_uncertainties(self):
        if self.dataset != "binary_data":
            self.uncertainty_measures.calculate_uncertainties(
            self.predictions_mu, self.predictions_sigma
        )

    def make_predictions(
        self,
        model,
        samples,
        x,
        y,
        model_loss: callable,
        tau_out=1.0,
        tau_list=None
    ):
        pred_log_prob_list, predictions = predict(model=model, x=x, y=y,
                                                  model_loss=model_loss, tau_out=tau_out,
                                                  tau_list=tau_list, samples=samples)
        pred_list = []
        pred_list_var = []
        for pred in predictions:
            num_outputs = pred.shape[1]
            if num_outputs >= 2:
                pred_list.append(pred[:, 0].detach())
                pred_list_var.append(torch.exp(pred[:, 1]).detach())
            else:
                pred_list.append(pred.detach())

        # var stack is empty for one output models
        var_stack = torch.stack(pred_list_var) if pred_list_var else pred_list_var
        return torch.stack(pred_list), var_stack, pred_log_prob_list

class HMCCallback(Callback):
    def on_train_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"):
        mass = 1.0
        pl_module.tau_out = 1.0
        """set tau to 1000 for a less bendy function"""
        tau_list = [pl_module.tau for w in pl_module.model.parameters()]
        # this sets the prior distribution for the weights
        pl_module.tau_list = torch.tensor(tau_list)
        # Set initial weights
        pl_module.params_init = torch.cat([p.flatten() for p in pl_module.model.parameters()]).clone()
        # Set the Inverse of the Mass matrix
        pl_module.inv_mass = torch.ones(pl_module.params_init.shape) / mass

        # definition of function wrappers
        pl_module.model_params_for_log_prob = get_model_parameters(model=pl_module.model, tau_list=pl_module.tau_list)

        # initial steps at sample_with_friction function
        pl_module.mass_matrix = get_inverse_matrix(pl_module.inv_mass)
        pl_module.params = pl_module.params_init.clone().requires_grad_()
        pl_module.ret_params = [pl_module.params.clone().detach()]
        pl_module.epoch_counter = 0

    def on_train_epoch_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        pl_module.momentum = gibbs(params=pl_module.params, mass=pl_module.mass_matrix)
        pl_module.momentum = pl_module.momentum.clone().detach().requires_grad_()
        pl_module.epoch_counter += 1


    def on_train_epoch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        pl_module.params = pl_module.params.detach().requires_grad_()
        if pl_module.epoch_counter > pl_module.burn:
            pl_module.ret_params.append(pl_module.params.clone())

    def on_train_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        pl_module.params_hmc_gpu = [ll for ll in pl_module.ret_params]
        pl_module.params = pl_module.params_init.clone().requires_grad_()

