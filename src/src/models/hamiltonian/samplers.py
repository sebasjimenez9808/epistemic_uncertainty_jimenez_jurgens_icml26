from typing import Dict, List, Tuple
import torch
from torch.func import grad

from src.models.hamiltonian.utils import validate_tensor


def gibbs(params: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    """
    Gibbs sampler for Hamiltonian Monte Carlo
    """
    if len(mass.shape) == 2:
        dist = torch.distributions.MultivariateNormal(torch.zeros_like(params), mass)
    elif len(mass.shape) == 1:
        dist = torch.distributions.Normal(torch.zeros_like(params),
                                          mass ** 0.5)  # Normal expects standard deviation so need sqrt
    else:
        raise ValueError("Invalid mass shape for Gibbs sampler")
    return dist.sample()


def hamiltonian(params: torch.Tensor, momentum: torch.Tensor,
                log_prob_func: callable,
                inv_mass: torch.Tensor) -> float:
    """
    Hamiltonian function for Hamiltonian Monte Carlo
    """
    validate_tensor(params, 'Parameters')
    potential = - log_prob_func(params)
    validate_tensor(potential, 'Potential Energy')

    if len(inv_mass.shape) == 2:
        kinetic = 0.5 * torch.matmul(momentum.view(1, -1), torch.matmul(inv_mass, momentum.view(-1, 1))).view(-1)
    elif len(inv_mass.shape) == 1:
        kinetic = 0.5 * torch.dot(momentum, inv_mass * momentum)
    else:
        raise ValueError("Invalid mass shape for Hamiltonian")

    return potential + kinetic


def update_params_leapfrog(params: torch.Tensor, momentum: torch.Tensor, step_size: float,
                           inv_mass: torch.Tensor) -> torch.Tensor:
    """
    Leapfrog integrator for Hamiltonian Monte Carlo
    """
    # full step for position
    if len(inv_mass.shape) == 1:
        params = params + step_size * inv_mass * momentum
    elif len(inv_mass.shape) == 2:
        # check if all dimensions are equal
        if inv_mass.shape[0] == inv_mass.shape[1]:
            params = params + step_size * torch.matmul(inv_mass, momentum.view(-1, 1)).view(-1)
        else:
            raise ValueError("Invalid mass shape for Leapfrog")
    else:
        raise ValueError("Invalid mass shape for Leapfrog")

    validate_tensor(params, 'Parameters')
    return params


def leapfrog(params: torch.Tensor, momentum: torch.Tensor, log_prob_func: callable,
             step_size: float, n_steps: int, inv_mass: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """
    Leapfrog integrator for Hamiltonian Monte Carlo
    """
    params = params.clone().detach().requires_grad_()
    momentum = momentum.clone().detach().requires_grad_()
    # half step for momentum
    momentum = momentum + 0.5 * step_size * grad(log_prob_func, 0)(params)
    validate_tensor(momentum, 'Momentum')

    params_per_step, momentum_per_step = [], []

    for i in range(n_steps):
        params = update_params_leapfrog(params=params, momentum=momentum, step_size=step_size,
                                        inv_mass=inv_mass)
        # full step for momentum
        momentum = momentum + step_size * grad(log_prob_func, 0)(params)
        validate_tensor(momentum, 'Momentum')
        # half step for momentum
        if i == n_steps - 1:
            momentum = momentum - 0.5 * step_size * grad(log_prob_func, 0)(params)

        params_per_step.append(params.clone())
        momentum_per_step.append(momentum.clone())

    return params_per_step, momentum_per_step


def metropolis_hastings(old_hamiltonian: float, new_hamiltonian: float,
                        device: torch.device, params: torch.Tensor, ret_params: List[torch.Tensor],
                        step: int, burn: int, store_on_gpu: bool, num_rejected: int,
                        param_burn_prev: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
    rho = min(0.0, float(old_hamiltonian - new_hamiltonian))
    u = torch.log(torch.rand(1))
    params = params.clone()

    if u <= rho:
        if step > burn:
            ret_params.append(params.detach().cpu() if not store_on_gpu else params.clone())
        else:
            param_burn_prev = params.clone()
    else:
        num_rejected += 1
        if step > burn:
            params = ret_params[-1].clone()
            ret_params.append(params)
        else:
            params = param_burn_prev.clone()

    return {
        'ret_params': ret_params,
        'num_rejected': num_rejected,
        'param_burn_prev': param_burn_prev,
        'params': params
    }


def leapfrog_with_friction(params: torch.Tensor, momentum: torch.Tensor, log_prob_func: List[callable],
                           step_size: float, n_steps: int, inv_mass: torch.Tensor) -> Tuple[
    List[torch.Tensor], List[torch.Tensor]]:
    """
    Leapfrog integrator for Hamiltonian Monte Carlo stochastic gradient Langevin dynamics
    """
    params = params.clone().detach().requires_grad_()
    momentum = momentum.clone().detach().requires_grad_()
    # half step for momentum
    params_per_step, momentum_per_step = [], []
    n_mini_batches = len(log_prob_func)
    for i in range(n_steps):
        params = update_params_leapfrog(params=params, momentum=momentum, step_size=step_size,
                                        inv_mass=inv_mass)
        # choose a random mini-batch
        # mini_batch_index = torch.randint(0, n_mini_batches, (1,))
        # loss = log_prob_func[mini_batch_index](params, sum_reduction=False)
        # square_gradient_vectors = [torch.autograd.grad(l, params, retain_graph=True) for l in loss]
        # square_gradient_vectors = [g[0] ** 2 for g in square_gradient_vectors]
        # fisher_information = torch.stack(square_gradient_vectors).mean(0)
        # grad_mini_batch = grad(log_prob_func[mini_batch_index], 0)(params, sum_reduction=True)
        # # as the loss function gives the sum of the loss over the mini-batch, we need to divide by the mini-batch size
        # # to get the expected value
        # b_matrix = 0.5 * step_size * fisher_information
        # c_matrix = b_matrix + 0.01

        # choose a random mini-batch
        mini_batch_index = torch.randint(0, n_mini_batches, (1,))
        grad_mini_batch = grad(log_prob_func[mini_batch_index], 0)(params)
        mini_batch_size = grad_mini_batch.__sizeof__()
        # as the loss function gives the sum of the loss over the mini-batch, we need to divide by the mini-batch size
        # to get the expected value
        fisher_information = (grad_mini_batch ** 2 + 1e-8) / (mini_batch_size - 1)
        b_matrix = 0.5 * step_size * fisher_information
        c_matrix = b_matrix + 0.01

        momentum = momentum + step_size * grad_mini_batch - step_size * c_matrix * inv_mass * momentum
        momentum = momentum + torch.distributions.Normal( 0, (2 * step_size * (c_matrix-b_matrix))).sample()
        validate_tensor(momentum, 'Momentum')

        params_per_step.append(params.clone())
        momentum_per_step.append(momentum.clone())

    return params_per_step, momentum_per_step

def leapfrog_with_friction_one_step(params: torch.Tensor, momentum: torch.Tensor,
                                    step_size: float, inv_mass: torch.Tensor, log_prob_func: callable):
    params = update_params_leapfrog(params=params, momentum=momentum, step_size=step_size,
                                    inv_mass=inv_mass)
    grad_mini_batch = grad(log_prob_func, 0)(params)
    mini_batch_size = grad_mini_batch.__sizeof__()
    # as the loss function gives the sum of the loss over the mini-batch, we need to divide by the mini-batch size
    # to get the expected value
    fisher_information = (grad_mini_batch ** 2 + 1e-8) / (mini_batch_size - 1)
    b_matrix = 0.5 * step_size * fisher_information
    c_matrix = b_matrix + 0.01

    momentum = momentum + step_size * grad_mini_batch - step_size * c_matrix * inv_mass * momentum
    momentum = momentum + torch.distributions.Normal(0, (2 * step_size * (c_matrix - b_matrix))).sample()
    validate_tensor(momentum, 'Momentum')
    return params, momentum