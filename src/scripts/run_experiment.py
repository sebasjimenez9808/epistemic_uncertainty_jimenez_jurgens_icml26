import os
import sys
import random
import argparse
from typing import List, Dict

import lightning as pl

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.format_models_output import save_model
from src.utils.models_config import get_datamodule_and_model


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (including CUDA) for reproducibility."""
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_experiment(
        model: pl.LightningModule,
        trainer: pl.Trainer,
        datamodule: pl.LightningDataModule | List[pl.LightningDataModule],
        save_path: str,
):
    """Train a single model and persist predicted uncertainties to ``save_path``.

    For bootstrap-style models ``trainer`` is ``None`` and ``datamodule`` is a
    list of per-bootstrap datamodules.
    """
    if trainer is not None:
        trainer.fit(model=model, datamodule=datamodule)
        trainer.predict(model=model, datamodule=datamodule)
    else:
        model.train_model_list(data_modules=datamodule)
        datamodule = datamodule[0]
        model.predict(data_module=datamodule)
    model.calculate_uncertainties()
    save_model(model, save_path, datamodule=datamodule, return_output=False)
    return model


def get_custom_params_by_model(model_name: str, **kwargs) -> Dict:
    """
    Get custom parameters for a specific model.
    Args:
        model_name (str): Name of the model.
        **kwargs: Additional parameters for the model.

    Returns:
        dict: Dictionary of custom parameters for the model.
    """
    custom_params = {"learning_rate": kwargs.get("learning_rate"),
                     "max_epochs": kwargs.get("max_epochs"),
                     "early_stopping": kwargs.get("early_stopping"), }
    if model_name == "MCDropoutNet":
        custom_params["dropout_rate"] = kwargs.get("dropout_rate")
    elif model_name in ["DeepEnsemble", "Bootstrap", "Reference"]:
        custom_params["prediction_samples"] = kwargs.get("prediction_samples")
    elif model_name == "ViELBONet":
        custom_params["beta"] = kwargs.get("beta")
        custom_params["num_mc_samples_train"] = kwargs.get("num_mc_samples_train")
    elif model_name == "EDL":
        custom_params["lambda_reg"] = kwargs.get("lambda_reg")
        custom_params["reg_type"] = kwargs.get("reg_type")
        custom_params["exp_type"] = kwargs.get("exp_type")
    elif model_name == "GP":
        custom_params["prediction_samples"] = kwargs.get("prediction_samples")
        custom_params["latent_dim"] = kwargs.get("latent_dim")
        custom_params["min_x"] = kwargs.get("min_x")
        custom_params["max_x"] = kwargs.get("max_x")
        custom_params["num_data"] = kwargs.get("num_data")
    elif model_name == "LaplaceNet":
        custom_params["prior_precision"] = kwargs.get("prior_precision")
        custom_params["sigma_noise"] = kwargs.get("sigma_noise")
    elif model_name == "HMCNet":
        custom_params["steps_per_sample"] = kwargs.get("steps_per_sample")
        custom_params["step_size"] = kwargs.get("step_size")
        custom_params["burn"] = kwargs.get("burn")
        custom_params["tau"] = kwargs.get("tau")
        custom_params["samples_to_remove"] = kwargs.get("samples_to_remove")

    for key, value in custom_params.items():
        if value is None:
            raise ValueError(
                f"Parameter '{key}' cannot be None for model '{model_name}'"
            )

    return custom_params


def get_custom_data_params(dataset_name: str, **kwargs) -> Dict:
    """
    Get custom parameters for a specific dataset.
    Args:
        dataset_name (str): Name of the dataset.
        **kwargs: Additional parameters for the dataset (sample size, batch size, etc.)

    Returns:
        dict: Dictionary of custom parameters for the dataset.
    """
    custom_params = {}
    custom_params["batch_size"] = kwargs.get("batch_size", 64)
    custom_params["n_samples_train"] = kwargs.get("n_samples_train", 500)
    custom_params["n_samples_test"] = kwargs.get("n_samples_test", 1000)
    custom_params["n_samples_val"] = kwargs.get("n_samples_val", 1000)
    custom_params["seed_train"] = kwargs.get("seed_train", 52)

    if dataset_name == "sine_data" or dataset_name == "binary_data":
        custom_params["from_val"] = 0.0
        custom_params["to_val"] = 1.0

    elif dataset_name == "cubic_data":
        custom_params["from_val"] = 0.0
        custom_params["to_val"] = 4.0
    elif dataset_name == "taxi_data":
        custom_params = {
            "batch_size": kwargs.get("batch_size", 64),
            "seed_train": kwargs.get("seed_train", 42),
            "train_subset": kwargs.get("train_subset", 1.0),
        }
    else:
        raise ValueError(f"Dataset '{dataset_name}' not recognized. Choose from: 'sine_data', 'cubic_data', 'binary_data', 'taxi_data'")

    for key, value in custom_params.items():
        if value is None:
            raise ValueError(
                f"Parameter '{key}' cannot be None for dataset '{dataset_name}'"
            )

    return custom_params


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run uncertainty experiments for a specific model.")
    parser.add_argument("--model", type=str, required=True,
                        help="Model name to run. Example: 'LaplaceNet'")
    parser.add_argument("--model_type", type=str, default=None,
                        help="Optional: model type to run. Example: 'mlp' or 'mean-variance'")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Optional: dataset to run. Example: 'sine_data'")
    parser.add_argument("--devices", type=int, default=1,
                        help="Number of devices to use for training. Default is 1.")
    parser.add_argument("--accelerator", type=str, default="cpu",
                        help="Accelerator to use for training. Default is 'cpu'.")
    parser.add_argument("--learning_rate", type=float, default=None,
                        help="Learning rate for the model. Default is 0.01.")
    parser.add_argument("--max_epochs", type=int, default=100,
                        help="Number of epochs for training. Default is 100.")
    parser.add_argument("--early_stopping", type=str2bool, default=False,
                        help="Whether to use early stopping. Default is False.")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for training. Default is 64.",
    )
    parser.add_argument(
        "--n_samples_train",
        type=int,
        default=500,
        help="Number of training samples. Default is 500.",
    )
    parser.add_argument(
        "--n_samples_test",
        type=int,
        default=1000,
        help="Number of test samples. Default is 1000.",
    )
    parser.add_argument(
        "--n_samples_val",
        type=int,
        default=1000,
        help="Number of validation samples. Default is 1000.",
    )
    parser.add_argument(
        "--seed_train",
        type=int,
        default=42,
        help="Number of validation samples. Default is 1000.",
    )
    parser.add_argument(
        "--train_subset",
        type=float,
        default=1.0,
        help="Fraction of training data to use. Default is 1.0 (use all data).",
    )
    parser.add_argument("--dropout_rate", type=float, default=None,
                        help="Dropout rate for the model. Default is 0.1.")
    parser.add_argument("--prediction_samples", type=int, default=None,
                        help="Number of prediction samples. Default is 1000.")
    parser.add_argument("--beta", type=float, default=None,
                        help="Beta parameter for the model. Default is 10.")
    parser.add_argument("--num_mc_samples_train", type=int, default=None,
                        help="Number of MC samples for training. Default is 10.")
    parser.add_argument("--steps_per_sample", type=int, default=200,
                        help="Number of HMC samples for the model. Default is 10.")
    parser.add_argument("--step_size", type=float, default=0.0015,
                        help="Step size for the model. Default is 0.0005.")
    parser.add_argument("--burn", type=int, default=50,
                        help="Burn in for the model. Default is 20.")
    parser.add_argument("--tau", type=float, default=1.0,
                        help="Tau for the model. Default is 1.0.")
    parser.add_argument("--samples_to_remove", type=int, default=50,
                        help="Samples to remove for the model. Default is 10.")
    parser.add_argument("--prior_precision", type=float, default=1.0,
                        help="Prior precision for the model. Default is 1.0.")
    parser.add_argument("--sigma_noise", type=float, default=2.0,
                        help="Observation-noise standard deviation for LaplaceNet. Default is 2.0.")
    parser.add_argument("--lambda_reg", type=float, default=None,
                        help="Lambda parameter for the model. Default is 0.1.")
    parser.add_argument("--reg_type", type=str, default="kl",
                        help="Regularization type for the model. Default is 'evidence'.")
    parser.add_argument("--exp_type", type=str, default="outer",
                        help="Experiment type for the model. Default is 'outer'.")
    parser.add_argument(
        "--latent_dim",
        type=int,
        default=2,
        help="Latent dimension for the model. Default is 2.",
    )
    parser.add_argument(
        "--min_x",
        type=float,
        default=0.16,
        help="Minimum x value for the training data. Default is 0.16.",
    )
    parser.add_argument(
        "--max_x",
        type=float,
        default=1.16,
        help="Maximum x value for the training data. Default is 1.16.",
    )
    parser.add_argument(
        "--num_data",
        type=int,
        default=256,
        help="number of inducing points for the model. Default is 256.",
    )

    args = parser.parse_args()

    all_models = ["EDL", 'DeepEnsemble', 'Bootstrap', 'Reference', 'MCDropoutNet', "ViELBONet", "LaplaceNet",
                  "HMCNet", "GP"]
    model_types = ["mlp", "mean-variance", "variational_gp"]
    datasets = ["sine_data", "cubic_data", "taxi_data", "binary_data"]

    if args.model not in all_models:
        raise ValueError(f"Model '{args.model}' not recognized. Choose from: {all_models}")

    if args.model_type not in model_types:
        raise ValueError(f"Model type '{args.model_type}' not recognized. Choose from: {model_types}")

    if args.dataset not in datasets:
        raise ValueError(f"Dataset '{args.dataset}' not recognized. Choose from: {datasets}")

    if args.model == "EDL" and args.model_type == "mean-variance":
        raise ValueError("EDL does not support 'mean-variance' models")

    set_global_seed(args.seed_train)

    custom_data_params = get_custom_data_params(
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        n_samples_train=args.n_samples_train,
        n_samples_test=args.n_samples_test,
        n_samples_val=args.n_samples_val,
        seed_train=args.seed_train,
        train_subset=args.train_subset,
    )

    custom_params = get_custom_params_by_model(model_name=args.model,
                                               max_epochs=args.max_epochs,
                                               learning_rate=args.learning_rate,
                                               dropout_rate=args.dropout_rate,
                                               prediction_samples=args.prediction_samples,
                                               beta=args.beta,
                                               num_mc_samples_train=args.num_mc_samples_train,
                                               lambda_reg=args.lambda_reg,
                                               reg_type=args.reg_type,
                                               exp_type=args.exp_type,
                                               early_stopping=args.early_stopping,
                                               latent_dim=args.latent_dim,
                                               min_x=custom_data_params.get("from_val", args.min_x),
                                               max_x=custom_data_params.get("to_val", args.max_x),
                                               num_data=args.num_data,
                                               prior_precision=args.prior_precision,
                                               sigma_noise=args.sigma_noise,
                                               steps_per_sample=args.steps_per_sample,
                                               step_size=args.step_size,
                                               burn=args.burn,
                                               tau=args.tau,
                                               samples_to_remove=args.samples_to_remove,
                                               )

    model_conf = get_datamodule_and_model(dataset=args.dataset, model_name=args.model,
                                          model_type=args.model_type, devices=args.devices,
                                          accelerator=args.accelerator, custom_params=custom_params,
                                          custom_data_params=custom_data_params,
                                          early_stopping=args.early_stopping, max_epochs=args.max_epochs)
    run_experiment(model=model_conf['model'],
                   trainer=model_conf['trainer'],
                   datamodule=model_conf['datamodule'],
                   save_path=f"experiments_results/{args.dataset}/{args.model_type}/{args.model}/N={args.n_samples_train}/seed_{args.seed_train}")
