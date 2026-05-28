import gpytorch
from gpytorch.distributions import MultivariateNormal
from gpytorch.models import ApproximateGP
from gpytorch.likelihoods import Likelihood
from torch.distributions import Normal
import torch


class HeteroscedasticApproximateGP(ApproximateGP):
    """
    A two-output approximate GP: batch dimension = [2].
    The first batch is f(x), the second is log_sigma^2(x).
    """

    def __init__(
        self,
        input_dim: int = 1,
        num_inducing: int = 256,
        min_x: float = 0.0,
        max_x: float = 1.0,
        kernel: str = "rbf",
        **kwargs,
    ):
        """
        Parameters
        ----------
        input_dim : int, optional
            dimension of input, by default 1
        num_inducing : int, optional
            number of inducing points, by default 256
        min_x : float, optional
            lower interval boundary of inducing points, by default 0.0
        max_x : float, optional
            upper interval boundary of inducing points, by default 1.0
        """
        batch_shape = torch.Size([2])
        lin = torch.linspace(min_x, max_x, num_inducing).unsqueeze(-1)
        if input_dim == 1:
            inducing_points = lin.repeat(batch_shape.numel(), 1, 1)
        else:
            inducing_points = torch.rand(batch_shape.numel(), num_inducing, input_dim)

        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            num_inducing_points=num_inducing, batch_shape=batch_shape
        )
        variational_strategy = gpytorch.variational.VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=True,
        )
        super().__init__(variational_strategy)

        self.mean_module = gpytorch.means.ZeroMean(batch_shape=batch_shape)
        if kernel == "rbf":
            kernel_fct = gpytorch.kernels.RBFKernel(
                batch_shape=batch_shape, ard_num_dims=13,#input_dim,
            )
        elif kernel == "poly":
            kernel_fct = gpytorch.kernels.PolynomialKernel(power=3, batch_shape=batch_shape)
        elif kernel == "normalized_poly":
            kernel_fct = NormalizedPolynomialKernel(
                degree=3, bias=1.0, eps=1e-6, batch_shape=batch_shape
            )
        else:
            raise ValueError(f"Unknown kernel: {kernel}")
        self.covar_module = gpytorch.kernels.ScaleKernel(
            kernel_fct, batch_shape=batch_shape
        )

    def forward(self, x: torch.Tensor) -> MultivariateNormal:
        mean_x = self.mean_module(x)  # shape => [2, N]
        covar_x = self.covar_module(x)  # shape => [2, N, N]
        return MultivariateNormal(mean_x, covar_x)


class HeteroscedasticLikelihood(Likelihood):
    """
    Interprets first batch dimension as f(x) and second as log_sigma^2(x).
    => y ~ Normal(f, exp(0.5 * log_sigma^2)).
    """

    def forward(self, function_samples: torch.Tensor, **kwargs) -> Normal:
        # function_samples shape => [..., 2, N] or [2, N]
        f = function_samples[..., 0, :]
        log_noise = function_samples[..., 1, :]
        return Normal(f, torch.exp(0.5 * log_noise))

    def log_marginal(
        self, y: torch.Tensor, function_dist: MultivariateNormal, **kwargs
    ) -> torch.Tensor:
        samples = function_dist.rsample()  # shape => e.g. [num_samples, 2, N]
        dist = self.forward(samples)
        return dist.log_prob(y)


class PolynomialKernel(gpytorch.kernels.Kernel):
    """
    A simple polynomial kernel:
      k(x, x') = (x^T x' + bias)^degree

    Parameters
    ----------
    degree : int
        The degree of the polynomial.
    bias : float
        The bias term added inside the parentheses.
    """

    def __init__(self, degree: int = 3, bias: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.degree = degree
        self.bias = bias

    def forward(self, x1, x2, diag=False, **params):
        # x1 shape: [*, N, D] and x2 shape: [*, M, D]
        inner_prod = x1.matmul(x2.transpose(-1, -2))
        covar = (inner_prod + self.bias) ** self.degree
        if diag:
            return covar.diagonal(dim1=-2, dim2=-1)
        return covar


class NormalizedPolynomialKernel(gpytorch.kernels.Kernel):
    """
    A normalized polynomial kernel:
      k(x,x') = ((x^T x' / (||x|| ||x'|| + eps)) + bias)^degree

    This kernel first normalizes each input so that the inner product is essentially a cosine similarity.

    Parameters
    ----------
    degree : int
        The degree of the polynomial.
    bias : float
        A bias (offset) added to the normalized inner product.
    eps : float
        A small constant to avoid division by zero.
    """

    def __init__(self, degree: int = 3, bias: float = 1.0, eps: float = 1e-6, **kwargs):
        super().__init__(**kwargs)
        self.degree = degree
        self.bias = bias
        self.eps = eps

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor, diag: bool = False, **params
    ) -> torch.Tensor:
        # x1 shape: [*, N, D], x2 shape: [*, M, D]
        # Normalize along the last dimension
        x1_norm = x1 / (x1.norm(dim=-1, keepdim=True) + self.eps)
        x2_norm = x2 / (x2.norm(dim=-1, keepdim=True) + self.eps)
        # Compute the cosine similarity (dot product of normalized inputs)
        inner_prod = x1_norm.matmul(x2_norm.transpose(-1, -2))
        # Apply the polynomial transformation
        covar = (inner_prod + self.bias) ** self.degree
        if diag:
            return covar.diagonal(dim1=-2, dim2=-1)
        return covar