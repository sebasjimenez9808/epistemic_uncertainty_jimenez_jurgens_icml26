from typing import Any
from lightning import Callback
import lightning as pl
import torch


class EvidentialCallback(Callback):
    def on_predict_start(
            self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"
    ) -> None:
        pl_module.predictions_mu_list = []
        pl_module.predictions_sigma_list = []
        # list for NIG parameters
        pl_module.predictions_gamma_list = []
        pl_module.predictions_nu_list = []
        pl_module.predictions_alpha_list = []
        pl_module.predictions_beta_list = []

    def on_predict_batch_end(
            self,
            trainer: "pl.Trainer",
            pl_module: "pl.LightningModule",
            outputs: Any,
            batch: Any,
            batch_idx: int,
            dataloader_idx: int = 0,
    ) -> None:
        pl_module.predictions_mu_list.append(pl_module.predictions_mu)
        pl_module.predictions_sigma_list.append(pl_module.predictions_sigma)
        # append NIG parameters
        pl_module.predictions_gamma_list.append(pl_module.predictions_gamma)
        pl_module.predictions_nu_list.append(pl_module.predictions_nu)
        pl_module.predictions_alpha_list.append(pl_module.predictions_alpha)
        pl_module.predictions_beta_list.append(pl_module.predictions_beta)

    def on_predict_end(
            self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"
    ) -> None:
        pl_module.predictions_mu = torch.cat(
            pl_module.predictions_mu_list, dim=1
        ).squeeze(dim=0)
        pl_module.predictions_sigma = torch.cat(
            pl_module.predictions_sigma_list, dim=1
        ).squeeze(dim=0)
        # concatenate NIG parameters
        pl_module.predictions_gamma = torch.cat(
            pl_module.predictions_gamma_list, dim=0
        ).squeeze(dim=0)
        pl_module.predictions_nu = torch.cat(
            pl_module.predictions_nu_list, dim=0
        ).squeeze(dim=0)
        pl_module.predictions_alpha = torch.cat(
            pl_module.predictions_alpha_list, dim=0
        ).squeeze(dim=0)
        pl_module.predictions_beta = torch.cat(
            pl_module.predictions_beta_list, dim=0
        ).squeeze(dim=0)