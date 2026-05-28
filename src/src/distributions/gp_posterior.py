from typing import Optional
import torch

from src.distributions._base import SecondOrderPosterior


class HeteroscedasticGPPosterior(SecondOrderPosterior):
    """
    A second-order posterior for a heteroscedastic GP that, for each instance i,
    yields:
      - f_mean[i]
      - f_var[i]
      - noise_var[i]
    """

    def __init__(
        self, f_mean: torch.Tensor, f_var: torch.Tensor, noise_var: torch.Tensor
    ):
        """
        Parameters
        ----------
        f_mean : torch.Tensor
            shape [N], the mean of the latent function f for each instance
        f_var : torch.Tensor
            shape [N], the epistemic variance of f for each instance
        noise_var : torch.Tensor
            shape [N], the aleatoric variance.
        """
        super().__init__()
        if not (f_mean.shape == f_var.shape == noise_var.shape):
            raise ValueError(
                f"f_mean, f_var, and noise_var must have the same shape, got "
                f"{f_mean.shape}, {f_var.shape}, {noise_var.shape}"
            )
        self.f_mean = f_mean
        self.f_var = f_var
        self.noise_var = noise_var

        # placeholders
        self.aleatoric_uncertainties_vb: Optional[torch.Tensor] = None
        self.epistemic_uncertainties_vb: Optional[torch.Tensor] = None

        self.aleatoric_uncertainties_db: Optional[torch.Tensor] = None
        self.epistemic_uncertainties_db: Optional[torch.Tensor] = None

        self.aleatoric_uncertainties_lb: Optional[torch.Tensor] = None
        self.epistemic_uncertainties_lb: Optional[torch.Tensor] = None

    def mean(self):
        """
        Return shape [N, 2], e.g. [f_mean, total_var]
        The total variance is (f_var + noise_var).
        """
        total_var = self.f_var + self.noise_var
        return torch.stack([self.f_mean, total_var], dim=-1)

    def entropy(self):
        raise NotImplementedError("Not sure how to do that yet")

    def maximum_a_posteriori(self):
        raise NotImplementedError("Not sure how to do that yet")

    def expected_log_likelihood(self):
        raise NotImplementedError("Not sure how to do that yet")
    
    def posterior_predictive(self):
        raise NotImplementedError("Not sure how to do that yet")

    def num_instances(self) -> int:
        return self.f_mean.size(0)

    def uncertainty_variance_decomp(self):
        """
        For a heteroscedastic GP, the 'variance-based' approach is:
          epistemic = f_var
          aleatoric = noise_var
        We'll store them so you can retrieve them similarly to your other second-order classes.
        """
        self.epistemic_uncertainties_vb = self.f_var
        self.aleatoric_uncertainties_vb = self.noise_var

    def uncertainty_distance_decomp(self):

        raise NotImplementedError("Not sure how to do that yet")

    def uncertainty_loss_decomp(self, loss: callable = None):
        """
        loss based uncertainty decomposition
        """
        raise NotImplementedError("Not sure how to do that yet")

    def empirical_distribution(self):
        """
        We might not have an 'empirical' distribution (since it's parametric).
        If you want, return None or just return the 3 Tensors as is.
        """
        return (self.f_mean, self.f_var, self.noise_var)
