import torch
import torch.nn as nn
from pyro.nn import PyroModule, PyroSample
import pyro.distributions as dist
import numpy as np
import pyro
from torch import Tensor
import math
from torch.nn import Parameter
import torch.nn.functional as F

from src.utils.seed_manager import set_seed



def calc_log_f_hat(w: Tensor, m_W: Tensor, std_W: Tensor, prior_sigma: float) -> Tensor:
    """Compute single summand in equation 3.16.

    Args:
        w: weight matrix [num_params]
        m_W: mean weight matrix at current iteration [num_params]
        std_W: sigma weight matrix at current iteration [num_params]
        prior_sigma: Prior variance of weights

    Returns:
        log f hat summed over the parameters shape 0
    """
    v_W = std_W**2
    # natural parameters: -1/(2 sigma^2), mu/(sigma^2)
    # \lambda is (\lambda_q - \lambda_prior) / N
    # assuming prior mean is 0 and moving N calculation outside
    out = ((v_W - prior_sigma) / (2 * prior_sigma * v_W)) * (w**2) + (m_W / v_W) * w
    # sum out over all dimension except first

    # this does not support both linear anc conv layers
    # conv layers have number of filters in first dimension
    # return torch.sum(out, dim=tuple(range(1, out.ndim)))
    return torch.atleast_1d(torch.sum(out))  # keep dimension 0


def calc_log_normalizer(m_W: Tensor, std_W: Tensor) -> Tensor:
    """Compute single left summand of 3.18.

    Args:
        m_W: mean weight matrix at current iteration [num_params]
        std_W: sigma weight matrix at current iteration [num_params]

    Returns:
        log normalizer summed over all layer parameters shape 0
    """
    v_W = std_W**2
    return (0.5 * torch.log(v_W * 2 * math.pi) + 0.5 * m_W**2 / v_W).sum()

class Bayesian(PyroModule):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        hidden_layers: int,
        add_sigmoid_layer: bool,
        seed_model: int,
        prior_scale: float = 1.0
    ):
        set_seed(seed_model)
        super(Bayesian, self).__init__()
        self.activation = nn.ReLU()
        self.layer_sizes = (
            [input_dim] + [hidden_dim] * (hidden_layers + 1) + [output_dim]
        )

        layer_list = [
            PyroModule[nn.Linear](self.layer_sizes[i], self.layer_sizes[i + 1])
            for i in range(len(self.layer_sizes) - 1)
        ]
        self.layers = PyroModule[torch.nn.ModuleList](layer_list)

        for i, layer in enumerate(self.layers):
            layer.weight = PyroSample(
                dist.Normal(0.0, prior_scale * np.sqrt(2 / self.layer_sizes[i]))
                .expand([self.layer_sizes[i + 1], self.layer_sizes[i]])
                .to_event(2)
            )
            layer.bias = PyroSample(
                dist.Normal(0.0, prior_scale)
                .expand([self.layer_sizes[i + 1]])
                .to_event(1)
            )

        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.add_sigmoid_layer = add_sigmoid_layer
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.prior_scale = prior_scale

    def forward(self, x, y=None):
        x = self.activation(self.layers[0](x))
        for layer in self.layers[1:-1]:
            x = self.activation(layer(x))
        pred = self.layers[-1](x)
        mu = pred[:, 0]
        sigma = torch.exp(pred[:, 1]).squeeze(-1)
        with pyro.plate("data", x.shape[0]):
            pyro.sample(
                "obs",
                dist.Normal(mu, sigma),
                obs=y.squeeze(-1) if y is not None else None,
            )
        return mu

class BaseVariationalLayer_(nn.Module):
    """Base Variational Layer for BNN Layers."""

    valid_layer_types = ["reparameterization", "flipout"]

    def __init__(
        self,
        prior_mu: float = 0.0,
        prior_sigma: float = 1.0,
        posterior_mu_init: float = 0.0,
        posterior_rho_init: float = -3.0,
        bias: bool = True,
        layer_type: str = "reparameterization",
    ) -> None:
        """Initialize a new instance of Base Variational Layer.

        Args:
            prior_mu: mean of the prior arbitrary
                distribution to be used on the complexity cost,
            prior_sigma: variance of the prior arbitrary
                distribution to be used on the complexity cost,
            posterior_mu_init: init trainable mu parameter
                representing mean of the approximate posterior,
            posterior_rho_init: init trainable rho parameter
                representing the sigma of the approximate
                posterior through softplus function,
            bias: if set to False, the layer will not learn an additive bias.
            layer_type: reparameterization trick with
                "reparameterization" or "flipout".
        """
        super().__init__()

        self.prior_mu = prior_mu
        self.prior_sigma = prior_sigma
        self.posterior_mu_init = posterior_mu_init
        self.posterior_rho_init = posterior_rho_init
        self.bias = bias

        assert layer_type in self.valid_layer_types, (
            f"Only {self.valid_layer_types} are valid layer types but found {layer_type}"
        )
        self.layer_type = layer_type
        self.is_frozen = False

    def define_bayesian_weight_params(self):
        """Define Bayesian parameters."""
        raise NotImplementedError

    def init_parameters(self):
        """Initialize Bayesian Parameters."""
        self.prior_weight_mu.data.fill_(self.prior_mu)
        self.prior_weight_sigma.fill_(self.prior_sigma)

        self.mu_weight.data.normal_(mean=self.posterior_mu_init, std=0.1)
        self.rho_weight.data.normal_(mean=self.posterior_rho_init, std=0.0)
        if self.bias:
            self.prior_bias_mu.data.fill_(self.prior_mu)
            self.prior_bias_sigma.fill_(self.prior_sigma)
            self.mu_bias.data.normal_(mean=self.posterior_mu_init, std=0.1)
            self.rho_bias.data.normal_(mean=self.posterior_rho_init, std=0.0)

    def calc_log_Z_prior(self) -> Tensor:
        """Compute log Z prior.

        Returns:
            tensor of shape 0
        """
        n_params = self.mu_weight.numel()
        if self.bias:
            n_params += self.mu_bias.numel()
        return torch.tensor(
            0.5 * n_params * math.log(self.prior_sigma**2 * 2 * math.pi)
        )

    def log_normalizer(self):
        """Compute log terms for energy functional.

        Returns:
            log_normalizer.
        """
        # compute variance of weight from unconstrained variable rho_weight
        sigma_weight = torch.log1p(torch.exp(self.rho_weight))

        # get log_normalizer and log_f_hat for weights
        log_normalizer = calc_log_normalizer(m_W=self.mu_weight, std_W=sigma_weight)

        # get log_normalizer for biases
        if self.mu_bias is not None:
            sigma_bias = torch.log1p(torch.exp(self.rho_bias))
            log_normalizer = log_normalizer + calc_log_normalizer(
                m_W=self.mu_bias, std_W=sigma_bias
            )

        return log_normalizer

    def log_f_hat(self):
        """Compute log_f_hat for energy functional.

        Returns:
            log_f_hat.
        """
        # compute variance of weight from unconstrained variable rho_weight
        sigma_weight = torch.log1p(torch.exp(self.rho_weight))
        delta_weight = sigma_weight * self.eps_weight

        # sampling weight
        weight = self.mu_weight + delta_weight

        # get log_f_hat for weights
        log_f_hat = calc_log_f_hat(
            w=weight,
            m_W=self.mu_weight,
            std_W=sigma_weight,
            prior_sigma=self.prior_sigma,
        )

        bias = None
        # get log_f_hat for biases
        # first sample bias
        if self.mu_bias is not None:
            sigma_bias = torch.log1p(torch.exp(self.rho_bias))
            delta_bias = sigma_bias * self.eps_bias
            bias = self.mu_bias + delta_bias
            # compute log_f_hat for weights and biases
            log_f_hat = log_f_hat + calc_log_f_hat(
                w=bias, m_W=self.mu_bias, std_W=sigma_bias, prior_sigma=self.prior_sigma
            )

        return log_f_hat

    def freeze_layer(self) -> None:
        """Freeze Variational Layers.

        This is useful when using BNN+LV to fix the BNN parameters
        to sample the Latent Variables to estimate aleatoric uncertainy.
        """
        self.is_frozen = True

    def unfreeze_layer(self) -> None:
        """Unfreeze Variational Layers."""
        self.is_frozen = False

    def kl_div(
        self, mu_q: Tensor, sigma_q: Tensor, mu_p: Tensor, sigma_p: Tensor
    ) -> Tensor:
        """Compute kl divergence between two gaussians (Q || P).

        Args:
            mu_q: mu parameter of distribution Q
            sigma_q: sigma parameter of distribution Q
            mu_p: mu parameter of distribution P
            sigma_p: sigma parameter of distribution P

        Returns:
            kl divergence
        """
        kl = (
            torch.log(sigma_p)
            - torch.log(sigma_q)
            + (sigma_q**2 + (mu_q - mu_p) ** 2) / (2 * (sigma_p**2))
            - 0.5
        )
        return kl.mean()

    def kl_loss(self) -> Tensor:
        """Compute the KL Loss of the layer."""
        sigma_weight = torch.log1p(torch.exp(self.rho_weight))
        kl = self.kl_div(
            self.mu_weight, sigma_weight, self.prior_weight_mu, self.prior_weight_sigma
        )
        if self.bias:
            sigma_bias = torch.log1p(torch.exp(self.rho_bias))
            kl += self.kl_div(
                self.mu_bias, sigma_bias, self.prior_bias_mu, self.prior_bias_sigma
            )
        return kl


class LinearVariational(BaseVariationalLayer_):
    """Linear Variational Layer adapted for Alpha Divergence."""

    valid_layer_types = ["reparameterization", "flipout"]

    def __init__(
        self,
        in_features: int,
        out_features: int,
        prior_mu: float = 0.0,
        prior_sigma: float = 1.0,
        posterior_mu_init: float = 0.0,
        posterior_rho_init: float = -3.0,
        bias: bool = True,
        layer_type: str = "reparameterization",
        batched_samples: bool = False,
        max_n_samples: int | None = None,
    ):
        """Initialize a new instance of LinearVariational layer.

        Args:
            in_features: size of each input sample,
            out_features: size of each output sample,
            prior_mu: mean of the prior arbitrary
                distribution to be used on the complexity cost,
            prior_sigma: variance of the prior arbitrary
                distribution to be used on the complexity cost,
            posterior_mu_init: init trainable mu parameter
                representing mean of the approximate posterior,
            posterior_rho_init: init trainable rho parameter
                representing the sigma of the approximate
                posterior through softplus function,
            bias: if set to False, the layer will not learn an additive bias.
            layer_type: reparameterization trick with
                "reparameterization" or "flipout".
            batched_samples: bool to allow batched sampling which can
                provide significant speed ups iff your BNN is a model
                with just nn.Linear layers
            max_n_samples: maximum number of samples you intend to draw
                with a single forward pass, needs to be specified with
                *batched_samples* is True
        """
        super().__init__(
            prior_mu, prior_sigma, posterior_mu_init, posterior_rho_init, bias
        )

        if batched_samples:
            assert isinstance(max_n_samples, int), (
                "If you use `batched_samples`, you need to specify `max_n_samples`."
            )
            self.max_n_samples = max_n_samples

        assert layer_type in self.valid_layer_types, (
            f"Only {self.valid_layer_types} are valid layer types but found {layer_type}"
        )
        self.layer_type = layer_type

        self.in_features = in_features
        self.out_features = out_features
        self.batched_samples = batched_samples
        if not self.batched_samples:
            self.max_n_samples = 1

        # creat and initialize bayesian parameters
        self.define_bayesian_weight_params()

    def define_bayesian_weight_params(self) -> None:
        """Define Bayesian parameters."""
        self.mu_weight = Parameter(torch.Tensor(self.out_features, self.in_features))
        self.rho_weight = Parameter(torch.Tensor(self.out_features, self.in_features))

        self.register_buffer(
            "eps_weight",
            torch.randn(self.max_n_samples, self.out_features, self.in_features),
            persistent=False,
        )

        self.register_buffer(
            "prior_weight_mu",
            torch.Tensor(self.out_features, self.in_features),
            persistent=False,
        )
        self.register_buffer(
            "prior_weight_sigma",
            torch.Tensor(self.out_features, self.in_features),
            persistent=False,
        )
        if self.bias:
            self.mu_bias = Parameter(torch.Tensor(self.out_features))
            self.rho_bias = Parameter(torch.Tensor(self.out_features))
            self.register_buffer(
                "prior_bias_mu", torch.Tensor(self.out_features), persistent=False
            )
            self.register_buffer(
                "prior_bias_sigma", torch.Tensor(self.out_features), persistent=False
            )
            self.register_buffer(
                "eps_bias",
                torch.randn(self.max_n_samples, self.out_features),
                persistent=False,
            )

        else:
            self.register_buffer("prior_bias_mu", None, persistent=False)
            self.register_buffer("prior_bias_sigma", None, persistent=False)
            self.register_parameter("mu_bias", None)
            self.register_parameter("rho_bias", None)
            self.register_buffer("eps_bias", None, persistent=False)

        super().init_parameters()

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through layer.

        Args:
            x: input.

        Returns:
            outputs of variational layer
        """
        if self.batched_samples:
            n_samples = x.shape[0]
            assert n_samples <= self.max_n_samples, (
                "Number of samples needs to be <= max_n_samples"
                f" but found max_n_samples {self.max_n_samples} "
                f" and {n_samples} in input tensor."
            )
            assert x.dim() == 3, (
                "Expect input to be a tensor of shape "
                "[num_samples, batch_size, num_features], "
                f"but found shape {x.shape}"
            )
        else:
            n_samples = 1

        delta_weight, delta_bias = self.sample_weights(n_samples)

        # forward pass with chosen layer type
        if self.layer_type == "reparameterization":
            # sample weight via reparameterization trick
            output = x.matmul((self.mu_weight + delta_weight).transpose(-1, -2))
            if self.bias:
                output = output + (self.mu_bias + delta_bias).unsqueeze(1)
        else:
            # linear outputs
            out = F.linear(x, self.mu_weight, self.mu_bias)
            # flipout
            if self.is_frozen:
                torch.manual_seed(0)
            sign_input = x.clone().uniform_(-1, 1).sign()
            sign_output = out.clone().uniform_(-1, 1).sign()
            # get outputs+perturbed outputs
            output = out + (
                (
                    (x * sign_input).matmul(delta_weight.transpose(-1, -2))
                    + delta_bias.unsqueeze(1)
                )
                * sign_output
            )
        if not self.batched_samples:
            output = output.squeeze(0)
        return output

    def sample_weights(self, n_samples: int) -> tuple[Tensor, Tensor]:
        """Sample variational weights for batched sampling.

        Args:
            n_samples: number of samples to draw

        Returns:
            delta_weight and delta_bias
        """
        if self.is_frozen:
            eps_weight = self.eps_weight
            bias_eps = self.eps_bias
        else:
            eps_weight = self.eps_weight.data.normal_()
            if self.mu_bias is not None:
                bias_eps = self.eps_bias.data.normal_()

        # select from max_samples
        eps_weight = eps_weight[:n_samples]

        # select first sample if not batched to keep consistent shape

        # sample weight with reparameterization trick
        sigma_weight = F.softplus(self.rho_weight)
        delta_weight = eps_weight * sigma_weight

        delta_bias = torch.zeros(1).to(self.rho_weight.device)

        if self.mu_bias is not None:
            bias_eps = bias_eps[:n_samples]

            # sample bias with reparameterization trick
            sigma_bias = F.softplus(self.rho_bias)
            delta_bias = bias_eps * sigma_bias
        return delta_weight, delta_bias

    def freeze_layer(self, n_samples: int | None = None) -> None:
        """Freeze Variational Layers.

        This is useful when using BNN+LV to fix the BNN parameters
        to sample the Latent Variables to estimate aleatoric uncertainy.

        Args:
            n_samples: number of samples to fix for batched approach
        """
        self.is_frozen = True
        if n_samples is not None:
            if self.max_n_samples < n_samples:
                self.max_n_samples = n_samples

        setattr(
            self,
            "eps_weight",
            torch.randn(self.max_n_samples, self.out_features, self.in_features),
        )
        setattr(self, "eps_bias", torch.randn(self.max_n_samples, self.out_features))

    def extra_repr(self) -> str:
        """Representation when printing out Layer."""
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, is_frozen={self.is_frozen}"