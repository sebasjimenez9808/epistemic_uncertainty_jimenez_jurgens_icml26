from pydantic import BaseModel, Field
from typing import Callable, Dict, Any, Optional

class ModelConfig(BaseModel):
    model_name: str
    input_dim: int
    latent_dim: int
    hidden_dim: int
    hidden_layers: int
    dropout_rate: float = Field(default=0.0)
    add_sigmoid_layer: bool = Field(default=False)
    prediction_samples: int
    seed_model: int
    model_type: str # either bayesian, ensemble, or gp
    loss_fct: Callable
    learning_rate: float
    max_epochs: int = Field(default=400)
    check_val_every_n_epoch: int = Field(default=1)
    activation_function: str = Field(default="relu")
    dataset: Optional[str] = Field(default=None)
    early_stopping: Optional[bool] = Field(default=False)

    # extra parameters for hmc
    steps_per_sample: Optional[int] = Field(default=None)
    burn: Optional[int] = Field(default=None)
    step_size: Optional[float] = Field(default=None)
    tau: Optional[float] = Field(default=None)
    samples_to_remove: Optional[int] = Field(default=None)

    # extra parameters for laplace
    prior_precision: Optional[float] = Field(default=None)
    sigma_noise: Optional[float] = Field(default=None)

    # extra parameters for vi
    num_training_points: Optional[int] = Field(default=None)
    beta: Optional[float] = Field(default=None)
    burn_in: Optional[int] = Field(default=None)
    num_mc_samples_train: Optional[int] = Field(default=None)
    num_mc_samples_test: Optional[int] = Field(default=None)

    # extra parameters for EDL
    lambda_reg: Optional[float] = Field(default=None)
    reg_type: Optional[str] = Field(default=None)
    exp_type: Optional[str] = Field(default=None)

    # for ensembles, we need to know the following
    resample: Optional[bool] = Field(default=False)
    bootstrap_size: Optional[float] = Field(default=1.0)
    replacement: Optional[bool] = Field(default=False)
    devices: Optional[int] = Field(default=1)
    fine_tuning_mode: Optional[bool] = Field(default=True)
    accelerator: Optional[str] = Field(default="cpu")

    # extra parameters for gp
    kernel: Optional[str] = Field(default=None)
    num_data: Optional[int] = Field(default=None)
    likelihood_cls: Optional[Callable] = Field(default=None)
    min_x: Optional[float] = Field(default=None)
    max_x: Optional[float] = Field(default=None)


