from typing import Union, Dict, Optional
import json
import os
import numpy as np

from src.models.bayesian.hmc import HMC
from src.models.bayesian.laplace import LaplaceNet
from src.models.ensemble.bootstrap import Bootstrap
from src.models.ensemble.mc_dropout import MCDropoutNet
from src.models.gp.variational_gp import HeteroscedasticGPRegressor
from src.models.evidential.edl import DeepEvidentialNIGRegressor


def format_output(
    model: Union[MCDropoutNet, Bootstrap, LaplaceNet, HMC],
    datamodule=None,
) -> Dict:
    """
    Format the output of the model for the plotting and evaluating functions.

    Parameters
    ----------
    model: Union[MCDropoutNet, Bootstrap, VariationalInference, LaplaceNet, HMC, HeteroscedasticGPRegressor,
                DeepEvidentialNIGRegressor]
        The model to format the output for.
    datamodule: lightning_datamodule
        The datamodule to extract the train/test data from.

    """

    # extract train/test data (if datamodule provided)
    if datamodule is not None:
        # SineDataModule: train_data.x, train_data.y
        x_train = datamodule.train_data.x  # torch.Tensor [N,1]
        y_train = datamodule.train_data.y  # torch.Tensor [N,1]
        x_test = datamodule.test_data.x  # torch.Tensor [M,1]

        # conditional expectation and true noise on test data
        # check if the model has these methods
        if hasattr(datamodule.train_data, "cond_exp") and hasattr(datamodule.train_data, "noise_sd_fn"):
            # if so, compute them
            cond_exp_vals = (
                datamodule.train_data.cond_exp(x_test).cpu().numpy().squeeze().tolist()
            )
            true_noise_vals = (
                datamodule.train_data.noise_sd_fn(x_test).cpu().numpy().squeeze().tolist()
            )
        else:
            # otherwise, set to None
            cond_exp_vals = None
            true_noise_vals = None

    else:
        # fallback: try model attributes or leave None
        x_train = getattr(model, "train_x", None)
        y_train = getattr(model, "train_y", None)
        x_test = getattr(model, "test_x", None)
        cond_exp_vals = None
        true_noise_vals = None

    # helper to convert tensors or leave None
    def _to_list(tensor):
        if tensor is None:
            return None
        try:
            return tensor.cpu().numpy().tolist()
        except Exception:
            return None

    return {
        "model_name": model.model_name,
        "model_type": model.model_type,
        "hidden_dim": model.hidden_dim,
        "hidden_layers": model.hidden_layers,
        "prediction_samples": getattr(model, "prediction_samples", None),
        "x_train": _to_list(x_train),
        "y_train": _to_list(y_train),
        "x_test": _to_list(x_test),
        "predictions_mean": np.asarray(
            model.uncertainty_measures.mean_predictions
        ).tolist(),
        "aleatoric_uncertainty_variance": np.asarray(
            model.uncertainty_measures.aleatoric_uncertainty
        ).tolist(),
        "epistemic_uncertainty_variance": np.asarray(
            model.uncertainty_measures.epistemic_uncertainty
        ).tolist(),
        "aleatoric_uncertainty_loss": np.asarray(
            model.uncertainty_measures.aleatoric_uncertainty_loss_based
        ).tolist(),
        "epistemic_uncertainty_loss": np.asarray(
            model.uncertainty_measures.epistemic_uncertainty_loss_based
        ).tolist(),
        "aleatoric_uncertainty_entropy": np.asarray(
            model.uncertainty_measures.aleatoric_uncertainty_entropy
        ).tolist(),
        "epistemic_uncertainty_entropy": np.asarray(
            model.uncertainty_measures.epistemic_uncertainty_entropy
        ).tolist(),
        "aleatoric_uncertainty_distance": np.asarray(
            model.uncertainty_measures.aleatoric_uncertainty_distance
        ).tolist(),
        "epistemic_uncertainty_distance": np.asarray(
            model.uncertainty_measures.epistemic_uncertainty_distance
        ).tolist(),
        "cond_exp": cond_exp_vals,
        "true_noise": true_noise_vals,
        "predictions_mu": _to_list(getattr(model, "predictions_mu", None)),
        "predictions_sigma": _to_list(getattr(model, "predictions_sigma", None)),
    }

def format_output_classification(
    model: Union[MCDropoutNet, Bootstrap, LaplaceNet, HMC],
    datamodule=None,
) -> Dict:
    """
    Format the output of the model for the plotting and evaluating functions.

    Parameters
    ----------
    model: Union[MCDropoutNet, Bootstrap, VariationalInference, LaplaceNet, HMC, HeteroscedasticGPRegressor,
                DeepEvidentialNIGRegressor]
        The model to format the output for.
    datamodule: lightning_datamodule
        The datamodule to extract the train/test data from.

    """

    # extract train/test data (if datamodule provided)
    if datamodule is not None:
        # SineDataModule: train_data.x, train_data.y
        x_train = datamodule.train_data.x  # torch.Tensor [N,1]
        y_train = datamodule.train_data.y  # torch.Tensor [N,1]
        x_test = datamodule.test_data.x  # torch.Tensor [M,1]

        # conditional expectation and true noise on test data
        # check if the model has these methods
        if hasattr(datamodule.train_data, "cond_exp") and hasattr(datamodule.train_data, "noise_sd_fn"):
            # if so, compute them
            cond_exp_vals = (
                datamodule.train_data.cond_exp(x_test).cpu().numpy().squeeze().tolist()
            )
        else:
            # otherwise, set to None
            cond_exp_vals = None
            true_noise_vals = None

    else:
        # fallback: try model attributes or leave None
        x_train = getattr(model, "train_x", None)
        y_train = getattr(model, "train_y", None)
        x_test = getattr(model, "test_x", None)
        cond_exp_vals = None
        true_noise_vals = None

    # helper to convert tensors or leave None
    def _to_list(tensor):
        if tensor is None:
            return None
        try:
            return tensor.cpu().numpy().tolist()
        except Exception:
            return None

    return {
        "model_name": model.model_name,
        "model_type": model.model_type,
        "hidden_dim": model.hidden_dim,
        "hidden_layers": model.hidden_layers,
        "prediction_samples": getattr(model, "prediction_samples", None),
        "x_train": _to_list(x_train),
        "y_train": _to_list(y_train),
        "x_test": _to_list(x_test),
        "cond_exp": cond_exp_vals,
        "predictions_mu": _to_list(getattr(model, "predictions_mu", None)),
    }


def save_model_output(obj, base_path: str, datamodule=None) -> str:
    """
    Serialize model output dict (or accept a dict) to JSON under base_path/run_i/.

    Parameters
    ----------
    obj : model or dict
        If not dict, treated as a model and passed to format_output along with datamodule.
    base_path : str
        Directory under which to create run_{i}/ and save JSON.
    datamodule : optional
        DataModule for format_output.

    Returns
    -------
    str : path to saved JSON file.
    """
    if not isinstance(obj, dict):
        output = format_output(obj, datamodule)
    else:
        output = obj

    os.makedirs(base_path, exist_ok=True)
    run_id = len([d for d in os.listdir(base_path) if d.startswith("run_")])
    folder = os.path.join(base_path, f"run_{run_id}")
    os.makedirs(folder, exist_ok=True)
    filename = os.path.join(folder, f"{output['model_name']}.json")
    with open(filename, "w") as f:
        json.dump(output, f)
    return filename


def read_model_output(path: str) -> dict:
    """
    Load a JSON output dict from a file or directory containing one JSON.

    Parameters
    ----------
    path : str
        Path to JSON file or containing directory.

    Returns
    -------
    dict
    """
    if os.path.isdir(path):
        files = [f for f in os.listdir(path) if f.endswith(".json")]
        if not files:
            raise FileNotFoundError(f"No JSON files in {path}")
        path = os.path.join(path, files[0])
    with open(path, "r") as f:
        return json.load(f)


def get_model_filename_to_save(model_dict: Dict) -> str:
    return (
        f"{model_dict['model_name']}_{model_dict['model_type']}_{model_dict['hidden_dim']}_"
        f"{model_dict['hidden_layers']}_{model_dict['prediction_samples']}"
    )


def save_model(model, path: str, datamodule=None, return_output: bool = False) -> Dict | None:
    if model.dataset == "binary_data":
        output = format_output_classification(model, datamodule)
    else:
        output = format_output(model, datamodule=datamodule)
    # save the model as json
    # check if folder exist
    os.makedirs(path, exist_ok=True)
    number_of_folders = len([f for f in os.listdir(path) if "." not in f])
    path = f"{path}/{path.split('/')[-1]}_{number_of_folders}/"
    os.makedirs(path, exist_ok=True)
    with open(f"{path}/{model.version}.json", "w") as f:
        json.dump(output, f)

    if return_output:
        return output


def read_model(model_name: str, path: str) -> Dict:
    with open(f"{path}/{model_name}.json", "r") as f:
        return json.load(f)
