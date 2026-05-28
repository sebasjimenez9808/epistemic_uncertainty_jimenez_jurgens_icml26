from tqdm import tqdm

from src.models.hamiltonian.samplers import *
from src.models.hamiltonian.utils import *


def sample(log_prob_func: callable, params_init: torch.Tensor, n_samples: int,
           n_steps: int, step_size: float, inv_mass: torch.Tensor,
           burn: int = 0, store_on_gpu: bool = False) -> List[torch.Tensor]:
    """
    Sample from the posterior distribution using Hamiltonian Monte Carlo
    log_prob_func (Callable): Log-probability function for HMC.
    params_init (torch.Tensor): Initial parameter values.
    n_samples (int): Number of samples to draw.
    n_steps (int): Number of leapfrog steps per sample.
    step_size (float): Step size for leapfrog integrator.
    inv_mass (torch.Tensor): Inverse mass matrix for HMC.
    burn (int, optional): Burn-in period. Defaults to 0.
    store_on_gpu (bool, optional): Store samples on GPU. Defaults to False.
    :return: List of samples from the posterior distribution.
    """
    device = params_init.device
    if burn > n_samples:
        raise ValueError("Burn-in period cannot be longer than the number of samples.")

    mass = get_inverse_matrix(inv_mass)
    params = params_init.clone().requires_grad_()
    param_burn_prev = params_init.clone()
    ret_params = [params.clone().detach().to("cpu" if not store_on_gpu else device)]

    num_rejected = 0
    for n in tqdm(range(n_samples), desc="Sampling"):
        momentum = gibbs(params=params, mass=mass)
        ham = hamiltonian(params=params, momentum=momentum, log_prob_func=log_prob_func,
                          inv_mass=inv_mass)
        leapfrog_params, leapfrog_momenta = leapfrog(params=params, momentum=momentum,
                                                     log_prob_func=log_prob_func,
                                                     step_size=step_size, inv_mass=inv_mass,
                                                     n_steps=n_steps)
        params = leapfrog_params[-1].to(device).detach().requires_grad_()
        momentum = leapfrog_momenta[-1].to(device)
        ham_new = hamiltonian(params=params, momentum=momentum, log_prob_func=log_prob_func,
                              inv_mass=inv_mass)
        metropolis = metropolis_hastings(old_hamiltonian=ham, new_hamiltonian=ham_new,
                                         device=device, params=params, ret_params=ret_params,
                                         step=n, burn=burn, store_on_gpu=store_on_gpu,
                                         num_rejected=num_rejected, param_burn_prev=param_burn_prev)
        ret_params = metropolis['ret_params']
        num_rejected = metropolis['num_rejected']
        param_burn_prev = metropolis['param_burn_prev']
        params = metropolis['params']

        if not store_on_gpu:
            del momentum, leapfrog_params, leapfrog_momenta
            torch.cuda.empty_cache()

    return [param.detach() for param in ret_params]


def sample_model(model: torch.nn.Module, model_loss: [callable, str], params_init: torch.Tensor, x: torch.Tensor,
                 y: torch.Tensor, n_samples: int, n_steps: int, step_size: float, device: str, inv_mass: torch.Tensor,
                 burn: int = 0, store_on_gpu: bool = False,
                 tau_out: float = 1.0, tau_list: torch.Tensor = None) -> List[torch.Tensor]:
    """
    Sample from the posterior distribution of a model using Hamiltonian Monte Carlo
    :return:
    """
    model_params = get_model_parameters(model=model, tau_list=tau_list)
    log_prob_func = get_log_prob_wrapper(model=model, model_loss=model_loss, tau_out=tau_out,
                                         predict=False, device=device, x=x, y=y,
                                         **model_params)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return sample(log_prob_func=log_prob_func, params_init=params_init,
                  n_samples=n_samples, n_steps=n_steps,
                  step_size=step_size, inv_mass=inv_mass,
                  burn=burn, store_on_gpu=store_on_gpu)


def predict(model: torch.nn.Module, model_loss: [callable, str], x: torch.Tensor,
            y: torch.Tensor, samples: torch.Tensor,
            tau_out: float = 1.0, tau_list: torch.Tensor = None) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """
    Make predictions using samples from the posterior distribution
    """
    model_params = get_model_parameters(model=model, tau_list=tau_list)
    log_prob_func = get_log_prob_wrapper(model=model, model_loss=model_loss,
                                         tau_out=tau_out, predict=True,
                                         x=x, y=y, **model_params)
    pred_log_prob_list = []
    predictions = []
    for s in samples:
        lp, pred = log_prob_func(s)
        pred_log_prob_list.append(lp.detach())
        predictions.append(pred.detach())

    return pred_log_prob_list, predictions



def sample_with_friction(log_prob_func: List[callable], params_init: torch.Tensor, n_samples: int,
           n_steps: int, step_size: float, inv_mass: torch.Tensor,
           burn: int = 0, store_on_gpu: bool = False) -> List[torch.Tensor]:
    """
    Sample from the posterior distribution using Hamiltonian Monte Carlo
    log_prob_func (Callable): Log-probability function for HMC.
    params_init (torch.Tensor): Initial parameter values.
    n_samples (int): Number of samples to draw.
    n_steps (int): Number of leapfrog steps per sample.
    step_size (float): Step size for leapfrog integrator.
    inv_mass (torch.Tensor): Inverse mass matrix for HMC.
    burn (int, optional): Burn-in period. Defaults to 0.
    store_on_gpu (bool, optional): Store samples on GPU. Defaults to False.
    :return: List of samples from the posterior distribution.
    """
    device = params_init.device
    if burn > n_samples:
        raise ValueError("Burn-in period cannot be longer than the number of samples.")

    mass = get_inverse_matrix(inv_mass)
    params = params_init.clone().requires_grad_()
    ret_params = [params.clone().detach().to("cpu" if not store_on_gpu else device)]

    for n in tqdm(range(n_samples), desc="Sampling"):
        momentum = gibbs(params=params, mass=mass)
        leapfrog_params, leapfrog_momenta = leapfrog_with_friction(params=params, momentum=momentum,
                                                     log_prob_func=log_prob_func,
                                                     step_size=step_size, inv_mass=inv_mass,
                                                     n_steps=n_steps)
        params = leapfrog_params[-1].to(device).detach().requires_grad_()
        if n > burn:
            ret_params.append(params.clone())

        if not store_on_gpu:
            del momentum, leapfrog_params, leapfrog_momenta
            torch.cuda.empty_cache()


    return [param.detach() for param in ret_params]



def sample_model_with_friction(model: torch.nn.Module, model_loss: [callable, str], params_init: torch.Tensor, x: torch.Tensor,
                 y: torch.Tensor, n_samples: int, n_steps: int, step_size: float, inv_mass: torch.Tensor,
                 burn: int = 0, store_on_gpu: bool = False, mini_batches: int = 5,
                 tau_out: float = 1.0, tau_list: torch.Tensor = None) -> List[torch.Tensor]:
    """
    Sample from the posterior distribution of a model using Hamiltonian Monte Carlo
    :return:
    """
    model_params = get_model_parameters(model=model, tau_list=tau_list)
    # get m different mini batches
    mini_batches_x, mini_batches_y = get_mini_batches_of_data(x=x, y=y, mini_batches=mini_batches)
    log_prob_funcs = [
        get_log_prob_wrapper(model=model, model_loss=model_loss, tau_out=tau_out,
                                predict=False, x=x_batch, y=y_batch,
                                **model_params) for x_batch, y_batch in zip(mini_batches_x, mini_batches_y)
    ]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return sample_with_friction(log_prob_func=log_prob_funcs, params_init=params_init,
                  n_samples=n_samples, n_steps=n_steps,
                  step_size=step_size, inv_mass=inv_mass,
                  burn=burn, store_on_gpu=store_on_gpu)

