from typing import Dict, List, Union, Any, Tuple
import torch
from torch import nn
from torch.func import functional_call

def get_inverse_matrix(mass: torch.Tensor) -> torch.Tensor:
    """
    Get the inverse of the mass matrix
    """
    if len(mass.shape) == 2:
        inv_mass = torch.inverse(mass)
    elif len(mass.shape) == 1:
        inv_mass = 1 / mass
    else:
        raise ValueError("Invalid mass shape")
    return inv_mass

def get_model_parameters(model: torch.nn.Module,
                         tau_list: torch.Tensor) -> Dict[str, Union[List, torch.Tensor]]:
    """
    Extract parameters and related metadata from a model.
    """
    params_shape_list, params_flattened_list = [], []
    build_tau_list = tau_list is None
    tau_list = tau_list if not build_tau_list else []
    for weights in model.parameters():
        # collect the shape of the weights (n_out, n_in)
        params_shape_list.append(weights.shape)
        # collect the number of elements in the weights (n_out * n_in)
        params_flattened_list.append(weights.numel())
        if build_tau_list:
            tau_list.append(torch.tensor(1.0))
    return {
        "params_shape_list": params_shape_list,
        "params_flattened_list": params_flattened_list,
        "tau_list": tau_list
    }


def get_params_flattened_list(params: torch.Tensor, params_flattened_list: List[int],
                              params_shape_list: List[torch.Size]) -> List[torch.Tensor]:
    """
    Unflatten model parameters based on metadata.
    """
    validate_shapes(params_flattened_list, params_shape_list, "Parameter shapes")

    total_size = sum(params_flattened_list)
    if total_size != len(params):
        raise ValueError(
            f"Total flattened size ({total_size}) does not match the length of the params tensor ({len(params)})")

    params_unflattened, i_prev = [], 0
    for shape, size in zip(params_shape_list, params_flattened_list):
        param_slice = params[i_prev: i_prev + size]
        params_unflattened.append(param_slice.view(shape))
        i_prev += size
    return params_unflattened


def get_parameters_named_dict(model: torch.nn.Module, params: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Map flattened parameters back to a named dictionary for functional calls.
    """
    param_dict, i_prev = {}, 0
    for name, param in model.named_parameters():
        size = param.numel()
        param_dict[name] = params[i_prev:i_prev + size].view(param.shape)
        i_prev += size
    return param_dict


def get_prior_loss(params: List[torch.Tensor], tau_list: List[torch.Tensor]) -> float:
    """
    Get the prior loss
    params: unflattened parameters of the model
    """
    validate_shapes(params, tau_list, "Params and Tau list")
    # Create distributions for each parameter group
    dist_list = [torch.distributions.Normal(torch.zeros_like(tau), tau.reciprocal().sqrt()) for tau in tau_list]
    # Compute the prior loss
    return sum(dist.log_prob(param).sum() for param, dist in zip(params, dist_list))


def get_model_loss(output: torch.Tensor, y: torch.Tensor,
                   model_loss: Union[callable, str], tau_out: float,
                   sum_reduction: bool = True) -> torch.Tensor:
    if model_loss == 'binary_class_linear_output':
        crit = nn.BCEWithLogitsLoss(reduction='sum')
        ll = - tau_out * (crit(output, y))
    elif model_loss == 'multi_class_linear_output':
        crit = nn.CrossEntropyLoss(reduction='sum')
        ll = - tau_out * (crit(output, y.long().view(-1)))
    elif model_loss == 'multi_class_log_softmax_output':
        ll = - tau_out * (torch.nn.functional.nll_loss(output, y.long().view(-1)))
    elif model_loss == 'regression':
        ll = - 0.5 * tau_out * ((output - y) ** 2).sum(0)
    elif callable(model_loss):
        ll = - model_loss(output, y)
    else:
        raise NotImplementedError(f"Model loss {model_loss} not implemented")
    if sum_reduction:
        return ll.sum(0)
    return ll


def log_prob_fc(params: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
                params_flattened_list: List[int], params_shape_list: List[torch.Size],
                tau_list: List[torch.Tensor], tau_out: float, model: torch.nn.Module,
                model_loss: Union[callable, str], predict: bool,
                prior_scale: float = 1.0,
                sum_reduction: bool = True) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:

    params_unflattened = get_params_flattened_list(params, params_flattened_list, params_shape_list)
    l_prior = get_prior_loss(params_unflattened, tau_list)
    parameters_named = get_parameters_named_dict(model, params)
    output = functional_call(model, parameters_named, x)
    ll = get_model_loss(output, y, model_loss, tau_out,
                        sum_reduction=sum_reduction)

    if predict:
        return (ll + l_prior / prior_scale), output
    return ll + l_prior / prior_scale


def get_log_prob_wrapper(model: torch.nn.Module, model_loss: Union[callable, str],
                         x: torch.Tensor, y: torch.Tensor,
                         params_flattened_list: List[int], params_shape_list: List[torch.Size],
                         tau_list: List[torch.Tensor], tau_out: float, predict: bool,
                         prior_scale: float = 1.0) -> callable:
    """
    Wrapper for creating a log-probability function with fixed parameters.
    """
    def log_prob_func(params, sum_reduction=True):
        return log_prob_fc(params, x, y, params_flattened_list, params_shape_list, tau_list, tau_out, model, model_loss,
                           predict, prior_scale, sum_reduction=sum_reduction)

    return log_prob_func

def validate_tensor(tensor: torch.Tensor, name: str) -> None:
    if torch.isnan(tensor).any():
        raise ValueError(f"{name} contains NaN values.")
    if torch.isinf(tensor).any():
        raise ValueError(f"{name} contains infinite values.")


def validate_shapes(tensor_list: List[Union[torch.Tensor, Any]],
                    shape_list: List[Union[torch.Size, torch.Tensor]], name: str) -> None:
    if len(tensor_list) != len(shape_list):
        raise ValueError(f"{name} length mismatch: {len(tensor_list)} != {len(shape_list)}")

def get_mini_batches_of_data(x: torch.Tensor, y: torch.Tensor,
                             mini_batches: int) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
    """
    Get m different mini batches of data
    """
    n = x.shape[0]
    indices = torch.randperm(n)
    x = x[indices]
    y = y[indices]
    mini_batches_x = torch.split(x, n // mini_batches)
    mini_batches_y = torch.split(y, n // mini_batches)
    return mini_batches_x, mini_batches_y
