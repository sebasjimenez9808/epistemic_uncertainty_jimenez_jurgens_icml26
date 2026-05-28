from .mlp import MLP, MeanVariance
from .resnet import Resnet
from .bayesian import Bayesian
from .gp import HeteroscedasticApproximateGP


def _init_model(
    type: str = "resnet",
    input_dim: int = 3,
    out_dim: int = 10,
    hidden_dim: int = 128,
    hidden_layers: int = 3,
    add_sigmoid_layer: bool = False,
    seed_model: int = 42,
    dropout_rate=None,
    **kwargs,
):

    if type == "resnet":
        model = Resnet(
            output_dim=out_dim,
            dropout=dropout_rate,
            version=kwargs.get("version", "18"),
            pretrained=kwargs.get("pretrained", False),
        )

    elif type == "mlp":
        model = MLP(
            input_dim=input_dim,
            output_dim=out_dim,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            add_sigmoid_layer=add_sigmoid_layer,
            seed_model=seed_model,
            dropout_rate=dropout_rate,
            activation_function=kwargs.get("activation_function", "tanh"),

        )
    elif type == "mean-variance":
        model = MeanVariance(
            input_dim=input_dim,
            output_dim=out_dim,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            add_sigmoid_layer=add_sigmoid_layer,
            dropout_rate=dropout_rate,
            seed_model=seed_model,
        )
    elif type == "bayesian":
        model = Bayesian(
            input_dim=input_dim,
            output_dim=out_dim,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            add_sigmoid_layer=add_sigmoid_layer,
            seed_model=seed_model,
            prior_scale=kwargs.get("prior_scale", 1.0),
        )

    elif type == "variational_gp":
        # Construct your 2-output GP
        model = HeteroscedasticApproximateGP(
            input_dim=13,#input_dim,
            num_inducing=kwargs.get("num_inducing", 256),
            min_x=kwargs.get("min_x", 0.0),
            max_x=kwargs.get("max_x", 1.0),
            kernel=kwargs.get("kernel", "rbf"),
        )

    else:
        raise ValueError(f"Model type {type} not recognized.")

    return model
