import torch.nn as nn
import torch
from collections import OrderedDict

from src.utils.seed_manager import set_seed
from src.utils.useful_operations import get_activation_function_by_name


class MLP(nn.Sequential):

    def __init__(
            self,
            input_dim: int,
            output_dim: int,
            hidden_dim: int,
            hidden_layers: int,
            add_sigmoid_layer: bool,
            activation_function: str,
            dropout_rate: float = 0.0,
            seed_model: int = 42,
    ):
        """mlp architecture for both classification and regression tasks.

        Parameters
        ----------
        input_dim : int
            input dimension
        output_dim : int
            output dimension
        hidden_dim : int
            hidden dimension
        hidden_layers : int
            number of hidden layers
        add_sigmoid_layer : bool
            whether to add a sigmoid layer in the end
        add_dropout : bool
            whether to add dropout layer after each hidden layer
        dropout_rate : float
            dropout rate
        use_softplus : bool
            whether to use softplus activation function instead of relu
        seed_model : int
            seed for reproducibility
        """
        set_seed(seed_model)
        super(MLP, self).__init__()
        activation = get_activation_function_by_name(activation_function)
        sequential_layers = [
            nn.Linear(input_dim, hidden_dim),
            activation,
            nn.Dropout(dropout_rate),
        ]

        for i in range(hidden_layers):
            sequential_layers.append(nn.Linear(hidden_dim, hidden_dim))
            sequential_layers.append(activation)
            sequential_layers.append(nn.Dropout(dropout_rate))

        sequential_layers.append(nn.Linear(hidden_dim, output_dim))
        if add_sigmoid_layer:
            sequential_layers.append(nn.Sigmoid())
        #sequential_layers.append(nn.Sigmoid())

        self.layers = nn.Sequential(*sequential_layers)

    def forward(self, x):
        return self.layers(x)

    def enable_dropout_in_eval(self):
        """Enable dropout layers during inference."""
        for module in self.layers.modules():
            if isinstance(module, nn.Dropout):
                module.train()  # Keep only dropout layers in train mode


class MeanVariance(nn.Sequential):
    def __init__(
            self,
            input_dim: int,
            output_dim: int,
            hidden_dim: int,
            hidden_layers: int,
            add_sigmoid_layer: bool,
            dropout_rate: float = 0.0,
            seed_model: int = 42,
    ):
        set_seed(seed_model)
        super(MeanVariance, self).__init__()

        # Build named layers for the mean subnetwork
        mean_layers = OrderedDict()
        mean_layers["mean_fc0"] = nn.Linear(input_dim, hidden_dim)
        mean_layers["mean_relu0"] = nn.ReLU()
        mean_layers["mean_dropout0"] = nn.Dropout(dropout_rate)

        for i in range(hidden_layers):
            mean_layers[f"mean_fc{i + 1}"] = nn.Linear(hidden_dim, hidden_dim)
            mean_layers[f"mean_relu{i + 1}"] = nn.ReLU()
            mean_layers[f"mean_dropout{i + 1}"] = nn.Dropout(dropout_rate)

        mean_layers["mean_output"] = nn.Linear(hidden_dim, output_dim)
        if add_sigmoid_layer:
            mean_layers["mean_sigmoid"] = nn.Sigmoid()

        self.layers_mean = nn.Sequential(mean_layers)

        # Build named layers for the variance subnetwork
        var_layers = OrderedDict()
        var_layers["var_fc0"] = nn.Linear(input_dim, hidden_dim)
        var_layers["var_relu0"] = nn.ReLU()
        var_layers["var_dropout0"] = nn.Dropout(dropout_rate)

        for i in range(hidden_layers):
            var_layers[f"var_fc{i + 1}"] = nn.Linear(hidden_dim, hidden_dim)
            var_layers[f"var_relu{i + 1}"] = nn.ReLU()
            var_layers[f"var_dropout{i + 1}"] = nn.Dropout(dropout_rate)

        var_layers["var_output"] = nn.Linear(hidden_dim, output_dim)
        if add_sigmoid_layer:
            var_layers["var_sigmoid"] = nn.Sigmoid()

        self.layers_variance = nn.Sequential(var_layers)

    def forward(self, x):
        mean = self.layers_mean(x)
        variance = self.layers_variance(x)
        # stack predictions in one tensor
        predictions = torch.cat([mean, variance], dim=1)
        return predictions

    def enable_dropout_in_eval(self):
        # Enables dropout layers during eval mode
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.train()
