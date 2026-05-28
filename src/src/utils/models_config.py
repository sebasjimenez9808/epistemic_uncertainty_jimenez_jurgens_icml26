from typing import Callable, Dict, List, Any
import lightning as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
import random
from gpytorch.mlls import VariationalELBO

from src.losses import negative_log_likelihood, negative_log_likelihood_vector, DERLossNIG, binary_loss, \
    binary_loss_vector
from src.models.base_model import GeneralCallbacks
from src.models.bayesian.bnn_vi import VariationalInferenceELBO
from src.models.bayesian.hmc import HMC, HMCCallback
from src.models.bayesian.laplace import LaplaceNet, LaplaceCallback
from src.models.callbacks import EvidentialCallback
from src.models.data_models import DatasetConfig, _init_data, _init_bootstrap_data_loaders, _init_hmc_data
from src.models.data_models.base_data_model import AbstractLightningDataModule
from src.models.data_models.toy_data.data_config import SineDatasetConfig, TaxiDatasetConfig, BinaryDatasetConfig
from src.models.ensemble.mc_dropout import MCDropoutNet
from src.models.evidential.edl import DeepEvidentialNIGRegressor
from src.models.gp.variational_gp import HeteroscedasticGPRegressor
from src.models.parameters_models.model_config import ModelConfig
from src.models.ensemble.bootstrap import Bootstrap
from src.models.callbacks import EvidentialCallback, GPCallback
from src.models.architectures.gp import HeteroscedasticLikelihood


def get_dataset_size_from_datamodule(datamodule: AbstractLightningDataModule):
    return len(datamodule.train_data)


def get_data_dimensions(datamodule: AbstractLightningDataModule):
    return datamodule.train_data.x.shape[1]


def get_data_config(dataset: str, custom_data_params: Dict[str, Any] = None) -> DatasetConfig:
    """generates the data configuration for a given dataset.

    Parameters
    ----------
    dataset : str
        name of the dataset. Can be 'cubic_data', 'sine_data', or 'concrete'.
    custom_data_params : Dict[str, Any], optional
        custom data parameters to override the default ones, by default None

    Returns
    -------
    DatasetConfig
        the data configuration for the given dataset.

    """
    if dataset == 'cubic_data':
        dataset_config = DatasetConfig(
            from_val=-4,
            to_val=4,
            noise="variable",
            noise_test="variable",
            from_val_test=-5,
            to_val_test=5,
            n_samples_train=1000,
            n_samples_test=10000,
            n_samples_val=1000,
            data_fct=lambda x: 0.5 * x ** 3,
            data_fct_test=lambda x: 0.5 * x ** 3,
            increase_at_center=True,
            increase_at_center_test=True,
            seed_train=42,
            seed_test=50,
            seed_val=52,
            dataset="cubic_data",
            noise_std=3,
            batch_size=32
        )

    elif dataset == 'sine_data':
        dataset_config = SineDatasetConfig(
            n_samples_train=1000,
            n_samples_val=1000,
            n_samples_test=10000,
            seed_train=42,
            seed_val=52,
            seed_test=50,
            dataset="sine_data",
            from_val=0.0,
            to_val=1.0,
            batch_size=32
        )

    elif dataset == 'binary_data':
        dataset_config = BinaryDatasetConfig(
            n_samples_train=1000,
            n_samples_val=1000,
            n_samples_test=10000,
            seed_train=42,
            seed_val=52,
            seed_test=50,
            dataset="binary_data",
            from_val=0.0,
            to_val=1.0,
            batch_size=32
        )

    elif dataset == 'taxi_data':
        dataset_config = TaxiDatasetConfig(
            seed_train=42,
            batch_size=32,
            dataset="taxi_data",
            input_dim=13,
            train_subset=1.0,
            n_samples_train=1000,
        )

    else:
        raise ValueError(f"Dataset {dataset} not recognized.")


    # apply overrides
    if custom_data_params:
        for key, val in custom_data_params.items():
            if not hasattr(dataset_config, key):
                raise KeyError(f"Invalid data override: {key!r}")
            setattr(dataset_config, key, val)

    return dataset_config


def get_model_config(model_name: str, input_dim: int, hidden_dim: int, latent_dim: int,
                     hidden_layers: int, dropout_rate: float, seed_model: int,
                     prediction_samples: int, model_type: str, loss_fct: Callable,
                     learning_rate: float, max_epochs: int, check_val_every_n_epoch: int,
                     activation_function: str, dataset: str,
                     **kwargs) -> ModelConfig:
    """Get the model configuration for the given model name."""
    model_dict = dict(
        model_name=model_name,
        input_dim=input_dim,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        hidden_layers=hidden_layers,
        add_sigmoid_layer=False,
        dropout_rate=dropout_rate,
        seed_model=seed_model,
        prediction_samples=prediction_samples,
        model_type=model_type,
        loss_fct=loss_fct,
        learning_rate=learning_rate,
        max_epochs=max_epochs,
        check_val_every_n_epoch=check_val_every_n_epoch,
        activation_function=activation_function,
        dataset=dataset,
    )
    if model_name == "ViELBONet":
        model_dict.update(dict(
            num_training_points=kwargs.get("num_training_points"),
            beta=kwargs.get("beta"),
            burn_in=kwargs.get("burn_in"),
            num_mc_samples_train=kwargs.get("num_mc_samples_train"),
            num_mc_samples_test=kwargs.get("num_mc_samples_test")
        ))
    if model_name == "LaplaceNet":
        model_dict.update(dict(
            prior_precision=kwargs.get("prior_precision"),
            sigma_noise=kwargs.get("sigma_noise")
        ))

    if model_name == "HMCNet":
        model_dict.update(dict(
            steps_per_sample=kwargs.get("steps_per_sample"),
            burn=kwargs.get("burn"),
            step_size=kwargs.get("step_size"),
            tau=kwargs.get("tau"),
            samples_to_remove=kwargs.get("samples_to_remove")
        ))
    if model_name in ["DeepEnsemble", "Bootstrap", "Reference"]:
        model_dict.update(dict(
            replacement=kwargs.get("replacement"),
            resample=kwargs.get("resample"),
            bootstrap_size=kwargs.get("bootstrap_size"),
            devices=kwargs.get("devices"),
            accelerator=kwargs.get("accelerator"),
        ))

    if model_name == "EDL":
        model_dict.update(dict(
            latent_dim=4,
            lambda_reg=kwargs.get("lambda_reg"),
            reg_type=kwargs.get("reg_type"),
            exp_type=kwargs.get("exp_type"),
            loss_fct=DERLossNIG(
                lambda_reg=kwargs.get("lambda_reg"),
                reg_type=kwargs.get("reg_type"),
                exp_type=kwargs.get("exp_type"),
            )
        )

        )

    if model_name == "GP":
        model_dict.update(dict(
            kernel=kwargs.get("kernel"),
            min_x=kwargs.get("min_x"),
            max_x=kwargs.get("max_x"),
            loss_fct=VariationalELBO,
            likelihood_cls=HeteroscedasticLikelihood(),
            num_data=kwargs.get("num_data", 256),

        ))

    return ModelConfig(**model_dict)


MODEL_CONFIG_BY_TYPE = {
    "latent_dim": {
        "cubic_data": {
            "mlp": 2,
            "mlp_binary": 2,
            "mean-variance": 1,
            "variational_gp": 2
        },
        "sine_data": {
            "mlp": 2,
            "mean-variance": 1,
            "variational_gp": 2
        },
        "binary_data": {
            "mlp": 1,
            "mlp_binary": 2,
            "mean-variance": 1,
            "variational_gp": 2
        },
        "taxi_data": {
            "mlp": 2,
            "mean-variance": 1,
            "variational_gp": 2
        }
    },
    "hidden_dim": {
        "cubic_data": {
            "mlp": 40,
            "mean-variance": 40,
            "variational_gp": 32
        },
        "sine_data": {
            "mlp": 100,
            "mean-variance": 100,
            "variational_gp": 32
        },
    "binary_data": {
            "mlp": 100,
            "mlp_binary": 100,
            "mean-variance": 100,
            "variational_gp": 32
        },
        "taxi_data": {
            "mlp": 300,
            "mean-variance": 100,
            "variational_gp": 32
        }
    },
    "hidden_layers": {
        "cubic_data": {
            "mlp": 1,
            "mean-variance": 2,
            "variational_gp": 1
        },
        "sine_data": {
            "mlp": 4,
            "mean-variance": 4,
            "variational_gp": 1
        },
        "binary_data": {
            "mlp": 4,
            "mlp_binary": 4,
            "mean-variance": 4,
            "variational_gp": 1
        },
        "taxi_data": {
            "mlp": 10,
            "mean-variance": 4,
            "variational_gp": 1
        }
    },
    "max_epochs": {
        "cubic_data": {
            "mlp": 400,
            "mean-variance": 400,
            "variational_gp": 1000
        },
        "sine_data": {
            "mlp": 1000,
            "mlp_binary": 1000,
            "mean-variance": 1000,
            "variational_gp": 1000
        },
        "binary_data": {
            "mlp": 1000,
            "mlp_binary": 1000,
            "mean-variance": 1000,
            "variational_gp": 1000
        },
        "taxi_data": {
            "mlp": 1000,
            "mean-variance": 1000,
            "variational_gp": 1000
        }
    },
    "check_val_every_n_epoch": {
        "cubic_data": {
            "mlp": 3,
            "mean-variance": 3,
            "variational_gp": 5
        },
        "sine_data": {
            "mlp": 5,
            "mean-variance": 5,
            "variational_gp": 300
        },
        "binary_data": {
            "mlp": 5,
            "mlp_binary": 5,
            "mean-variance": 5,
            "variational_gp": 300
        },
        "taxi_data": {
            "mlp": 5,
            "mean-variance": 5,
            "variational_gp": 300
        }
    }
}


def get_model_params(model_name: str, data_config: DatasetConfig | SineDatasetConfig,
                     model_type: str, max_epochs: int, early_stopping: bool,
                     custom_params: Dict = None,
                     devices: int = None, fine_tuning_mode: bool = True,
                     accelerator: str = None) -> Dict:
    model_params = dict(
        model_name=model_name,
        input_dim=data_config.input_dim,
        latent_dim=MODEL_CONFIG_BY_TYPE["latent_dim"][data_config.dataset][model_type],
        hidden_dim=MODEL_CONFIG_BY_TYPE["hidden_dim"][data_config.dataset][model_type],
        hidden_layers=MODEL_CONFIG_BY_TYPE["hidden_layers"][data_config.dataset][model_type],
        dropout_rate=0,
        seed_model=42,
        prediction_samples=1000,
        model_type=model_type,
        loss_fct=negative_log_likelihood,
        learning_rate=0.01,
        max_epochs=max_epochs,
        check_val_every_n_epoch=MODEL_CONFIG_BY_TYPE["check_val_every_n_epoch"][data_config.dataset][model_type],
        activation_function="relu",
        dataset=data_config.dataset,
        early_stopping=early_stopping,

    )

    if model_name == "MCDropoutNet":
        model_params.update(dict(dropout_rate=0.3))

    elif model_name == "ViELBONet":
        model_params.update(dict(
            learning_rate=0.003,
            num_training_points=data_config.n_samples_train,
            beta=10,
            burn_in=200,
            num_mc_samples_train=10,
            num_mc_samples_test=500,

        ))
    elif model_name == "LaplaceNet":
        model_params.update(dict(
            prior_precision=1.0,
            sigma_noise=2,
            max_epochs=20,
        ))
        model_params.update(dict(
            hidden_dim=100,
            hidden_layers=4,
        ))
    elif model_name == "DeepEnsemble":
        model_params.update(dict(
            replacement=False,
            resample=False,
            bootstrap_size=1,
            prediction_samples=10,
            devices=devices,
            fine_tuning_mode=fine_tuning_mode,
            accelerator=accelerator
        ))
    elif model_name == "Bootstrap":
        model_params.update(dict(
            replacement=True,
            resample=False,
            bootstrap_size=0.6,
            prediction_samples=10,
            devices=devices,
            fine_tuning_mode=fine_tuning_mode,
            accelerator=accelerator
        ))
    elif model_name == "Reference":
        model_params.update(dict(
            replacement=False,
            resample=True,
            bootstrap_size=1,
            prediction_samples=10,
            devices=devices,
            fine_tuning_mode=fine_tuning_mode,
            accelerator=accelerator
        ))
    elif model_name == "HMCNet":
        model_params.update(dict(
            steps_per_sample=100,
            step_size=0.0005,
            burn=20,
            tau=1.0,
            samples_to_remove=200,
            loss_fct=binary_loss_vector
        ))

    elif model_name == "EDL":
        model_params.update(dict(
            lambda_reg=0.01,
            reg_type="der",
            exp_type="nig",
        ))

    elif model_name == "GP":
        model_params.update(dict(
            kernel="rbf",
            min_x=0.0,
            max_x=1.0,
            num_data=1000
        ))
    else:
        raise ValueError(f"Model {model_name} not recognized when building model.")

    if data_config.dataset == "binary_data":
        model_params.update(dict(
            loss_fct=binary_loss,
        ))
        if model_name == "HMCNet":
            model_params.update(dict(
                loss_fct=binary_loss_vector
            )
            )


    if custom_params:
        for k, v in custom_params.items():
            if k in model_params:
                model_params[k] = v
            else:
                raise ValueError("Custom parameter {} not recognized.".format(k))

    return model_params


def init_models(model_config: ModelConfig):
    if model_config.model_name == "ViELBONet":
        return VariationalInferenceELBO(model_config=model_config)
    elif model_config.model_name == "LaplaceNet":
        return LaplaceNet(model_config=model_config)
    elif model_config.model_name == "HMCNet":
        return HMC(model_config=model_config)
    elif model_config.model_name in ["DeepEnsemble", "Bootstrap", "Reference"]:
        return Bootstrap(model_config=model_config)
    elif model_config.model_name == "MCDropoutNet":
        return MCDropoutNet(model_config=model_config)
    elif model_config.model_name == "EDL":
        return DeepEvidentialNIGRegressor(model_config=model_config)
    elif model_config.model_name == "GP":
        return HeteroscedasticGPRegressor(model_config=model_config)
    else:
        raise ValueError(f"Model {model_config.model_name} not recognized when building model.")



def get_trainer_version(model_config: ModelConfig):
    """ Based on the hyperparameters of each model, return the corresponding Trainer version."""
    if model_config.model_name in ["DeepEnsemble", "Bootstrap", "Reference"]:
        return f"lr_{model_config.learning_rate}_ps_{model_config.prediction_samples}"
    elif model_config.model_name in ["ViELBONet"]:
        return f"lr_{model_config.learning_rate}_beta_{model_config.beta}_nmc_{model_config.num_mc_samples_train}"
    elif model_config.model_name == "MCDropoutNet":
        return f"lr_{model_config.learning_rate}_dr_{model_config.dropout_rate}"
    elif model_config.model_name == "LaplaceNet":
        return f"lr_{model_config.learning_rate}_pp_{model_config.prior_precision}_sn_{model_config.sigma_noise}"
    elif model_config.model_name == "HMCNet":
        return f"sps_{model_config.steps_per_sample}_ss_{model_config.step_size}" \
               f"_burn_{model_config.burn}_tau_{model_config.tau}_str_{model_config.samples_to_remove}"
    elif model_config.model_name == "EDL":
        return f"lr_{model_config.learning_rate}_lambda_{model_config.lambda_reg}" \
                f"_reg_{model_config.reg_type}_exp_{model_config.exp_type}"
    elif model_config.model_name == "GP":
        return f"lr_{model_config.learning_rate}_kernel_{model_config.kernel}" \
               f"_min_x_{model_config.min_x}_max_x_{model_config.max_x}"
    else:
        raise ValueError(f"Model {model_config.model_name} not recognized when building Trainer.")

def get_early_stopping_callback(model_config: ModelConfig, patience: int = 20):
    if model_config.model_name in ["DeepEnsemble", "Bootstrap", "Reference"]:
        return None
    elif model_config.model_name in ["ViELBONet"]:
        return EarlyStopping(monitor='val_loss', mode="min", patience=patience)
    else:
        return EarlyStopping(monitor='val_loss', mode="min", patience=patience)

def get_check_val_every_n_epoch(model_config: ModelConfig):
    if model_config.model_name in ["DeepEnsemble", "Bootstrap", "Reference"]:
        return 1
    elif model_config.model_name in ["ViELBONet"]:
        return 100
    else:
        return 20

def init_trainer(model_config: ModelConfig, model_type: str, dataset: str, devices: int,
                 fine_tuning_mode: bool = True, patience: int =20,
                 accelerator: str = "gpu") -> pl.Trainer:
    """
    fine_tuning_mode: if fine tuning mode is True, then we do not use the early stopping callback
    """
    if model_config.model_name in ["DeepEnsemble", "Bootstrap", "Reference"]:
        return None
    trainer_version = get_trainer_version(model_config)

    logger = TensorBoardLogger(save_dir=f"../models_logs/{dataset}/{model_type}", name=model_config.model_name,
                               version=trainer_version)
    early_stopping_callback = get_early_stopping_callback(model_config, patience=patience)
    checkpoints = [
        ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=1, filename="val_loss_{epoch:02d}"),
        ModelCheckpoint(monitor="val_mse", mode="min", save_top_k=1, filename="val_mse_{epoch:02d}"),
    ]
    inference_mode = True
    gradient_clip_val = 5
    if model_config.model_name in ["ViELBONet", "MCDropoutNet"]:
        callbacks = [GeneralCallbacks(), ]
    elif model_config.model_name == "LaplaceNet":
        callbacks = [LaplaceCallback(), GeneralCallbacks()]
        inference_mode = False
    elif model_config.model_name == "HMCNet":
        callbacks = [GeneralCallbacks(), HMCCallback()]
        checkpoints = []
    elif model_config.model_name == "EDL":
        callbacks = [EvidentialCallback()]
    elif model_config.model_name == "GP":
        callbacks = [GPCallback()]
        checkpoints = []
        gradient_clip_val = None
    else:
        raise ValueError(f"Model {model_config.model_name} not recognized when building Trainer.")

    if not fine_tuning_mode and model_config.model_name not in ["GP", "HMCNet", "LaplaceNet"]:
        callbacks.append(early_stopping_callback)

    if model_config.model_name in ["HMCNet", "GP"]:
        accelerator = "cpu"
        devices = "auto"
    else:
        accelerator = accelerator
        devices = [devices]

    if accelerator == "cpu":
        devices = "auto"

    return pl.Trainer(
        max_epochs=model_config.max_epochs,
        callbacks=callbacks+checkpoints,
        inference_mode=inference_mode,
        logger=logger,
        gradient_clip_val=gradient_clip_val,
        check_val_every_n_epoch=get_check_val_every_n_epoch(model_config) if not fine_tuning_mode else model_config.check_val_every_n_epoch,
        accelerator=accelerator, devices=devices,
        strategy="auto",
        enable_progress_bar=True
    )


def get_modified_data_modules(datamodule: AbstractLightningDataModule, model_config: ModelConfig,
                              data_config: DatasetConfig):
    if model_config.model_name in ["DeepEnsemble", "Bootstrap", "Reference"]:
        datamodule = _init_bootstrap_data_loaders(dataset_config=data_config,
                                                  n_samples=model_config.prediction_samples,
                                                  replacement=model_config.replacement,
                                                  resample=model_config.resample,
                                                  bootstrap_size=model_config.bootstrap_size,
                                                  )
    elif model_config.model_name == "HMCNet":
        datamodule = _init_hmc_data(data=datamodule, steps_per_sample=model_config.steps_per_sample,
                                    seed=model_config.seed_model)
    return datamodule


def get_grid_search_by_model(model_name: str):
    if model_name == "MCDropoutNet":
        return {
            'dropout_rate': lambda: round(random.uniform(0.1, 0.5), 1),
            'learning_rate': lambda: round(random.uniform(0.001, 0.05), 3)
        }

    elif model_name == "ViELBONet":
        return {
            'beta': lambda: random.choice([1, 5, 10, 20]),
            'num_mc_samples_train': lambda: random.choice([10, 20, 30, 50]),
            'learning_rate': lambda: round(random.uniform(0.001, 0.05), 3)
        }

    elif model_name == "LaplaceNet":
        return {
            'prior_precision': lambda: round(random.uniform(0.5, 3.0), 1),
            'sigma_noise': lambda: round(random.uniform(1.0, 10.0), 1),
            'learning_rate': lambda: round(random.uniform(0.001, 0.05), 3)
        }

    elif model_name == "HMCNet":
        return {
            'steps_per_sample': lambda: random.choice([50, 100, 250]),
            'step_size': lambda: round(random.uniform(0.0005, 0.01), 4),
            'burn': lambda: random.choice([20, 40]),
            'tau': lambda: random.choice([1.0, 10, 100]),
            'samples_to_remove': lambda: 200  # fixed value
        }

    elif model_name in ["DeepEnsemble", "Bootstrap", "Reference"]:
        return {
            'learning_rate': lambda: round(random.uniform(0.001, 0.05), 3),
            'prediction_samples': lambda: random.choice([5, 10])
        }
    elif model_name == "EDL":
        return {
            'lambda_reg': lambda: round(random.uniform(0.01, 0.1), 2),
            'reg_type': lambda: random.choice(["evidence", "kl", "entropy"]),
            'exp_type': lambda: random.choice(["inner", "outer"]),
            'learning_rate': lambda: round(random.uniform(0.0001, 0.01), 4),
            "max_epochs": lambda: 4000
        }
    else:
        raise NotImplementedError(f"Model {model_name} not recognized for fine tuning grid search.")


def get_all_combinations_of_grid_search(grid_search: Dict, model: str) -> List[Dict]:
    samples = []
    n_iter_by_model = {
        'MCDropoutNet': 10,
        'ViELBONet': 9,
        'LaplaceNet': 20,
        'HMCNet': 30,
        'DeepEnsemble': 10,
        'Bootstrap': 10,
        'Reference': 10,
        'EDL': 25
    }
    for _ in range(n_iter_by_model[model]):
        sample = {param: sampler() for param, sampler in grid_search.items()}
        samples.append(sample)
    return samples


def get_datamodule_and_model(dataset: str,
                             model_name: str,
                             model_type: str,
                             devices: int,
                             accelerator: str,
                             max_epochs: int,
                             early_stopping: bool,
                             custom_params: Dict[str, Any] = None,
                             custom_data_params: Dict[str, Any] = None
                            ) -> Dict[str, Any]:
    """
    :param early_stopping:
    :param max_epochs:
    :param devices: int, number of devices to use for training, if only one device is used it indicates the index
    :param accelerator: str, can be "gpu" or "cpu"
    :param custom_params: custom parameters to override the default ones
    :param custom_data_params: custom data parameters to override the default ones
    :param dataset: can be cubic_data, or sine_data
    :param model_name: can be MCDropoutNet, ViELBONet, LaplaceNet, HMCNet, DeepEnsemble, Bootstrap
    :param model_type: can be mlp or mean-variance
    Here fine tune is assumed to be False as only one model is created to run
    :return:
    """
    data_config = get_data_config(dataset, custom_data_params=custom_data_params)
    datamodule = _init_data(**data_config.model_dump())
    data_config.n_samples_train = get_dataset_size_from_datamodule(datamodule)
    data_config.input_dim = get_data_dimensions(datamodule)

    model_params = get_model_params(model_name=model_name, data_config=data_config,
                                    model_type=model_type, custom_params=custom_params,
                                    devices=devices, fine_tuning_mode=False,
                                    accelerator=accelerator, max_epochs=max_epochs,
                                    early_stopping=early_stopping)

    model_config = get_model_config(**model_params)
    model = init_models(model_config=model_config)
    trainer = init_trainer(model_config=model_config, model_type=model_type, dataset=dataset,
                           devices=devices, accelerator=accelerator, fine_tuning_mode=False)
    datamodule = get_modified_data_modules(datamodule=datamodule, model_config=model_config,
                                           data_config=data_config)

    return {
        "datamodule": datamodule,
        "model": model,
        "trainer": trainer
    }


def get_datamodule_and_models_grid_search(dataset: str, model_name: str, model_type: str,
                                          devices: int) -> Dict:
    """ Return a list of models, datamodules, and trainers based on grid search parameters."""
    data_config = get_data_config(dataset)
    datamodule = _init_data(**data_config.model_dump())
    data_config.n_samples_train = get_dataset_size_from_datamodule(datamodule)
    data_config.input_dim = get_data_dimensions(datamodule)

    model_params = get_model_params(model_name=model_name, data_config=data_config,
                                    model_type=model_type, devices=devices)

    grid_search = get_grid_search_by_model(model_name=model_name)

    all_combinations = get_all_combinations_of_grid_search(grid_search, model=model_name)

    models = []
    trainers = []
    datamodules = []

    for combination in all_combinations:
        for parameter, value in combination.items():
            model_params[parameter] = value
        model_config = get_model_config(**model_params)
        model = init_models(model_config=model_config)
        trainer = init_trainer(model_config=model_config, model_type=model_type, dataset=dataset,
                               devices=devices)
        datamodule = get_modified_data_modules(datamodule=datamodule, model_config=model_config,
                                               data_config=data_config)
        models.append(model)
        trainers.append(trainer)
        datamodules.append(datamodule)

    return {
        "datamodules": datamodules,
        "models": models,
        "trainers": trainers,
    }
