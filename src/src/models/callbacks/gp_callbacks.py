from typing import Any
from lightning import Callback
import lightning as pl
import torch


class GPCallback(Callback):
    def on_predict_start(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"
    ) -> None:
        pl_module.predictions_mu_list = []
        pl_module.predictions_sigma_list = []
        # list for GP parameters
        pl_module.f_mean_list = []
        pl_module.f_var_list = []
        pl_module.noise_var_list = []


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
        # append GP parameters
        pl_module.f_mean_list.append(pl_module.f_mean)
        pl_module.f_var_list.append(pl_module.f_var)
        pl_module.noise_var_list.append(pl_module.noise_var)

    def on_predict_end(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"
    ) -> None:
        pl_module.predictions_mu = torch.cat(
            pl_module.predictions_mu_list, dim=1
        ).squeeze(dim=0)
        pl_module.predictions_sigma = torch.cat(
            pl_module.predictions_sigma_list, dim=1
        ).squeeze(dim=0)
        # concatenate GP parameters
        pl_module.f_mean = torch.cat(
            pl_module.f_mean_list, dim=0
        ).squeeze()
        pl_module.f_var = torch.cat(
            pl_module.f_var_list, dim=0
        ).squeeze()
        pl_module.noise_var = torch.cat(
            pl_module.noise_var_list, dim=0
        ).squeeze()