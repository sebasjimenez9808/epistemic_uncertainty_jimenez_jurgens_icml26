import abc
from abc import ABC
from typing import Any, Dict

import torch
from lightning import Callback
import lightning as pl

from src.distributions import SecondOrderPosterior
from src.models.architectures import _init_model


class UncertaintyModel(pl.LightningModule, ABC):
    def __init__(
            self,
            model_type: str,
            input_dim: int,
            latent_dim: int,
            hidden_dim: int,
            hidden_layers: int,
            seed_model: int,
            learning_rate: float,
            loss_fct: callable,
            add_sigmoid_layer: bool = False,
            dropout_rate: float = None,
            **kwargs
    ):
        """initializes the BaseModel which is used as a parent class for all other existing models.

        Parameters
        ----------
        model_type : str
            architecture for the main building block. Possible choices: {"mlp", "resnet", "bayesian"}
        input_dim : int
            dimension of the input 
        latent_dim : int
        dropout_rate : float
            dropout rate for the model
        hidden_dim : int
            hidden dimension of the model
        hidden_layers : int
            number of hidden layers
        add_sigmoid_layer : bool
            whether to add a sigmoid layer at the end of the model
        seed_model : int
            seed for the model
        """
        super().__init__()
        self.model = _init_model(
            type=model_type,
            input_dim=input_dim,
            out_dim=latent_dim,
            dropout_rate=dropout_rate,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            add_sigmoid_layer=add_sigmoid_layer,
            seed_model=seed_model,
            **kwargs
        )

        self.model_name = kwargs.get("model_name")
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.model_type = model_type
        self.num_points = kwargs.get("num_points")
        self.prediction_samples = kwargs.get("prediction_samples")
        self.loss_fct = loss_fct
        self.learning_rate = learning_rate
        self.max_epochs = kwargs.get("max_epochs")
        self.dataset = kwargs.get("dataset")
        self.output_dim = latent_dim

    def predict_second_order(self, inputs) -> SecondOrderPosterior:
        """
        predict the second order distribution for a given input.

        Returns:
        ----------
        The output distribution for the given input. Must be of the form SecondOrderPosterior.
        """
        pass

    def configure_optimizers(self):
        if self.model_type == "mlp":
            return torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        elif self.model_type == "mean-variance":
            mean_params = list(self.model.layers_mean.parameters())
            var_params = list(self.model.layers_variance.parameters())
            return torch.optim.Adam([
                {"params": mean_params, "weight_decay": 0.0},
                {"params": var_params, "weight_decay": 0.0001}
            ], lr=self.learning_rate)
        else:
            return torch.optim.Adam(self.parameters(), lr=self.learning_rate)


    @abc.abstractmethod
    def step(
            self, batch: Dict
    ):
        raise NotImplementedError(
            "step must be implemented to return a loss and a dictionary of metrics"
        )

    @abc.abstractmethod
    def _predict_step(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError(
            "_predict_step must be implemented to return the mean and the variance of the prediction"
        )

    @abc.abstractmethod
    def _val_step(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError(
            "_val_step must be implemented to return the mean and the variance of the prediction"
        )

    def predict_step(self, batch) -> Any:
        return self._predict_step(batch)

    def training_step(self, batch: Dict) -> tuple[torch.Tensor, Dict[str, Any]]:
        return self.step(batch=batch)

    def test_step(self, batch: Dict) -> tuple[torch.Tensor, Dict[str, Any]]:
        return self._predict_step(batch=batch)

    def validation_step(self, batch: Dict) -> tuple[torch.Tensor, torch.Tensor]:
        return self._val_step(batch=batch)

    def save_model(self, filepath: str):
        """Save the model to a file."""
        # Save the model to a file
        torch.save(
            {
                "state_dict": self.model.state_dict(),
            },
            filepath,
        )

    def load_model(self, filepath: str, strict: bool = True):
        """
        Load the model from a given directory.
        Args:
            filepath (str): The path to the model file.
        """
        checkpoint = torch.load(filepath, map_location="cpu", weights_only=True)
        state_dict = checkpoint["state_dict"]
        state_dict = self._convert_state_dict(state_dict)
        self.model.load_state_dict(state_dict, strict=strict)

    def _convert_state_dict(self, state_dict):
        """convert state dict by removing the module prefix"""
        if list(state_dict.keys())[0].startswith("module"):
            new_state_dict = {}
            for key in state_dict.keys():
                new_state_dict[key[7:]] = state_dict[key]
            return new_state_dict


class GeneralCallbacks(Callback):
    def on_predict_start(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule"
    ) -> None:
        pl_module.predictions_mu_list = []
        pl_module.predictions_sigma_list = []

        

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
        try:
            pl_module.predictions_sigma_list.append(pl_module.predictions_sigma)
        except:
            pass

    def on_predict_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        pl_module.predictions_mu = torch.cat(pl_module.predictions_mu_list, dim=1).squeeze(dim=0)
        try:
            pl_module.predictions_sigma = torch.cat(pl_module.predictions_sigma_list, dim=1).squeeze(dim=0)
        except:
            pass

