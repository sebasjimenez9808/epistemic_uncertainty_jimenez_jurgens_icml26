import torch
import numpy as np


class DERLossNIG(torch.nn.Module):
    """
    Inner expectation minimization for the NIG-prior case. It optiimzes the parameters
    of the Normal-wInverse-Gamma distribution which yields estimates of the aleatoric and epsitemic
    uncertainty as well as predictions, as described in Amini et al.
    """

    def __init__(
        self,
        lambda_reg: float = 0.01,
        epsilon: float = 0.0001,
        reg_type: str = "evidence",
        exp_type: str = "inner",
    ):
        """
        Parameters
        ----------
        lambda_reg : float
           weight factor of regulaization
        reg_type : string
            type of regularization used. Must be in {"kl", "evidence", "entropy"}
        epsilon : float, optional
            stability parameter, by default 0.0001
        reg_type : str, optional
            type of regularization, by default "evidence". Other options: {"entropy"}
        exp_type : str, optional
            type of expectation, by default "inner". Other options: {"outer"}
        """
        super().__init__()
        self.lambda_reg = lambda_reg
        self.epsilon = epsilon
        self.reg_type = reg_type
        self.exp_type = exp_type

    def forward(self, params_nig: list, y: torch.tensor):
        if self.lambda_reg > 0.0:
            if self.reg_type == "evidence":
                reg = evidence_regulizer_nig(params=params_nig, y=y)
            elif self.reg_type == "entropy":
                reg = entropy_regularizer_nig(params=params_nig)
            elif self.reg_type == "kl":
                reg = reg_kl_div_nig(params_nig, epsilon=self.epsilon)
            else:
                raise ValueError(f"Unknown regularization type: {self.reg_type}")
        else:
            reg = 0.0

        if self.exp_type == "outer":
            loss = outer_nig_loss(params_nig, y)
        elif self.exp_type == "inner":
            loss = inner_nig_loss(params_nig, y)
        else:
            raise ValueError(f"Unknown expectation type: {self.exp_type}")
        loss_final = loss + self.lambda_reg * reg

        return loss_final.mean()


def inner_nig_loss(params: list, y: torch.tensor):
    """
    secondary loss function using "inner expectation minimisation" and negative log likelihood as primary loss,
    assuming normally distributed data and a normal inverse gamma (NIG) distributed prior distribution.

    Parameters
    ----------
    params : list
        list of tensors of parameters of the NIG distribution per instance: [gamma, nu, alpha, beta]
    y : torch.tensor
        tensor of target values

    Returns
    -------
    float
        loss
    """
    device = y.device  # change from get_device()
    gamma, nu, alpha, beta = params[0], params[1], params[2], params[3]

    omega = 2 * beta * (1 + nu)
    # log terms
    log_1 = torch.log(torch.ones(len(nu)).to(device) * np.pi) - torch.log(nu)
    log_2 = torch.log(omega)
    log_3 = torch.log(((y - gamma) ** 2) * nu + omega)
    log_4 = torch.lgamma(alpha) - torch.lgamma(alpha + 0.5)

    # now put it all together
    log_loss = 0.5 * log_1 - alpha * log_2 + (alpha + 0.5) * log_3 + log_4

    return log_loss


def outer_nig_loss(params: list, y: torch.tensor):
    """secodnary loss function using "outer expectaiton minimisation" and negative log likelihood
    as primary loss, assuming normally distributed data and a normal inverse gamma (NIG) distribtued
    prior distribution.

    Parameters
    ----------
    params : list
        list of (tensors of) parameters of the NIG distribution per instance: [gamma, nu, alpha, beta]
    y : torch.tensor
        tensor of target values

    Returns
    -------
    float
        loss
    """
    gamma, nu, alpha, beta = params[0], params[1], params[2], params[3]
    device = y.device
    loss = -0.5 * (
        (-alpha / beta) * (y - gamma) ** 2
        - 1 / nu
        + torch.digamma(alpha)
        - torch.log(beta)
        - torch.log(torch.ones(len(alpha)).to(device) * np.pi)
    )

    return loss


def evidence_regulizer_nig(params, y):
    """evindece bases regularization for the Deep Evidential Regression as proposed in Amini et al.

    Parameters
    ----------
    params : list
        parameters of the NIG distribution as predicted by the model.
    y : torch.tensor
        tensor of target valeus

    Returns
    -------
    float
        regularization loss
    """

    gamma, nu, alpha = params[:-1]

    abs_dif = torch.abs(y - gamma)

    reg = abs_dif * (2 * nu + alpha)

    return reg


def entropy_regularizer_nig(params: list):
    """computes sum of entropy for parameters of the normal-ionverse-gamma distribution used as
    a regularization term in the second-order loss minimisastion.

    Parameters
    ----------
    params : list
        list containing tensors of parameters gamma, nu, alpha, beta

    Returns
    -------
    float
        sum of instance-wise entropies
    """

    entropy = entropy_NIG(params)
    return entropy.sum()


def entropy_NIG(params: list):
    """returns the entropy of a Normal-Inverse-Gamma distribution given a tensor of parameters for
    each instance.

    Parameters
    ----------
    params : list
        list containing tensors of 4 parameters gamma, nu, alpha, beta defining the distribution for
        each instance

    Returns
    -------
    torch.tensor
        differential entropy per instance
    """
    _, nu, alpha, beta = params

    return (
        0.5
        + torch.log(np.sqrt(2 * np.pi) * (beta) ** (3 / 2))
        + torch.lgamma(alpha)
        - (torch.log(nu) / 2)
        + alpha
        - (alpha + 3 / 2) * torch.digamma(alpha)
    )


def reg_kl_div_nig(params_nig: list, epsilon: float = 0.0001):
    nu, alpha = params_nig[1], params_nig[2]
    assert (
        nu.shape == alpha.shape
    ), "parameters of the normal-inverse-gamma distribution should have the same shape"

    kl_div = kl_divergergence_nig_torch(
        nu.squeeze(), alpha.squeeze(), epsilon=epsilon
    )  # tensor with value per instance

    return kl_div


def kl_divergergence_nig_torch(nu, alpha, epsilon: float = 0.001):
    """calculates the KL-divergence between an inverse digamma distribution with second and third parameters
    nu and alpha, respectively, and the (approximate zero evidnece) KL-divergence (with second parameter epsilon,
    third parameter 1 + epsilon).

    Parameters
    ----------
    nu : torch.tensor
        second parameter of the digamma distribution per instance
    alpha : torch.tensor
        third parameter of the digamma distribution per instance
    epsilon : float, optional
        parameter which allows computing the KL divergence, by default 0.001

    Returns
    -------
    torch.tensor
        kl divergence per instance
    """
    eps_tensor = torch.zeros(len(nu)) + epsilon
    psi_alpha = torch.digamma(alpha)
    log_gamma_alpha = torch.lgamma(alpha)
    log_gamma_eps = torch.lgamma(1 + eps_tensor)

    kl = (
        0.5 * (1 + eps_tensor) / nu
        - 0.5
        - log_gamma_alpha
        + log_gamma_eps
        + (alpha - (1 + eps_tensor)) * psi_alpha
    )

    return kl
