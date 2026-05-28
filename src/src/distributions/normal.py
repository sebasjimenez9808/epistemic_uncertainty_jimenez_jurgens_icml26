"""
code inspired by the following paper:
Natural Posterior Network, Charpentier et al, 2021.
Contains classes for different (prior/posterior) distributions and likelihoods.
"""

import torch
from torch.distributions import Gamma
import math
from src.utils.useful_operations import chunk_squeeze_last
from ._base import (
    Likelihood,
    SecondOrderPosterior,
    PosteriorPredictive,
    SecondOrderPrior,
    PosteriorUpdate,
)
from src.losses.nll import negative_log_likelihood


class EmpiricalSecondOrderPosterior(SecondOrderPosterior):

    def __init__(self, samples: tuple[torch.Tensor, torch.Tensor]):
        super().__init__()
        self.samples = samples
        self.mus = samples[0]
        self.sigmas = samples[1]

    def empirical_distribution(self):
        # calculate empirical distribution function for both mu and sigma based on the samples
        # it is a two-dim. empirical distribution function
        pass


class Normal(Likelihood):
    """
    normal distribution for the regression case
    """

    def __init__(self, mu: torch.Tensor, precision: torch.Tensor):
        """initialize a normal distribution with mean mu and inverse variance precision

        Parameters
        ----------
        mu : torch.Tensor
            mean of the normal distribution
        precision : torch.Tensor
            inverse variance of the normal distribution
        """
        super().__init__()
        self.mu = mu
        self.precision = precision

    def mean(self):
        return self.mu

    def uncertainty(self) -> torch.Tensor:
        # CHECK: changed this part a bit so that it represents the entropy of the normal distribution
        return 0.5 + 0.5 * math.log(2 * math.pi) + 0.5 * torch.log(1 / self.precision)

    def expected_sufficient_statistics(self):
        # sufficient statistics of the normal distribution:
        # mean and mean squared + 1/precision
        return torch.stack([self.mu, self.mu ** 2 + 1 / self.precision], dim=-1)


class InverseGamma(Likelihood):
    """Inverse Gamma distribution for the regression case. It represents the distribution
    of the inverse precision parameter sigma^2 modeled by the second order normal inverse
    gamma distribution.
    """

    def __init__(self, alpha: torch.Tensor, beta: torch.Tensor):
        super().__init__()

        self.alpha = alpha
        self.beta = beta

    def mean(self):
        return self.beta / (self.alpha - 1)

    def variance(self):
        return self.beta ** 2 / ((self.alpha - 1) ** 2 * (self.alpha - 2))

    def uncertainty(self) -> torch.Tensor:
        # entropy of the inverse gamma distribution
        return (
                self.alpha
                + torch.log(self.beta)
                + torch.lgamma(self.alpha)
                - (self.alpha + 1) * torch.digamma(self.alpha)
        )


class StudentT(PosteriorPredictive):
    """Student's t distribution which is the posterior predictive distribution
    when using a normal-inverse-gamma prior and a normal likelihood.
    """

    def __init__(self, df: torch.Tensor, loc: torch.Tensor, precision: torch.Tensor):
        """Student's t distribution with df degrees of freedom, loc location and precision scale.

        Parameters
        ----------
        df : torch.Tensor
            number of degrees of freedom
        loc : torch.Tensor
            location of the distribution
        precision : torch.Tensor
            precision (inverse scale) of the distribution
        """
        super().__init__()
        self.df = df
        self.loc = loc
        self.precision = precision

    def mean(self):
        return self.loc

    def uncertainty(self) -> torch.Tensor:
        """calculate the entropy of the student's t distribution
        (up to a constant)

        Returns
        -------
        torch.Tensor
            entropy of the student's t distribution
        """
        lbeta = (
                torch.lgamma(0.5 * self.df)
                + math.lgamma(0.5)
                - torch.lgamma(0.5 * (self.df + 1))
        )
        dfp1 = 0.5 * (self.df + 1)

        t1 = 0.5 * self.df.log() + lbeta - 0.5 * self.precision.log()
        t2 = dfp1 * (torch.digamma(dfp1) - torch.digamma(0.5 * self.df))
        return t1 + t2


class NormalInverseGammaPrior(SecondOrderPrior):
    """Normal-Inverse-Gamma prior distribution for the normal likelihood."""

    def __init__(self, mean: float, scale: float, evidence: float):
        """
        Args:
            mean: The expected mean of the outputs.
            scale: The expected scale of the outputs.
            evidence: The certainty for the expectationon mean and scale.
        """
        super().__init__(
            torch.as_tensor([mean, mean ** 2 + scale ** 2]), torch.as_tensor(evidence)
        )

    def update(self, update: PosteriorUpdate):
        prior_z1, prior_z2 = self.sufficient_statistics
        z1, z2 = chunk_squeeze_last(update.sufficient_statistics)

        prior_evidence = self.evidence
        evidence = update.log_evidence.exp()

        # Initialize Normal Gamma parameters
        posterior_evidence = evidence + prior_evidence
        posterior_z1 = (z1 * evidence + prior_z1 * prior_evidence) / posterior_evidence
        posterior_z2 = (z2 * evidence + prior_z2 * prior_evidence) / posterior_evidence

        mu = posterior_z1
        lambd = posterior_evidence
        alpha = 0.5 * posterior_evidence
        beta = 0.5 * posterior_evidence * (posterior_z2 - posterior_z1 ** 2)

        return NormalInverseGammaPosterior(mu, lambd, alpha, beta)


class NormalInverseGammaPosterior(SecondOrderPosterior):
    """Normal-Inverse-Gamma posterior distribution for the normal likelihood"""

    def __init__(
            self,
            mu: torch.Tensor,
            lambd: torch.Tensor,
            alpha: torch.Tensor,
            beta: torch.Tensor,
    ):
        super().__init__()
        self.mu = mu
        self.lambd = lambd
        self.alpha = alpha
        self.beta = beta

        # placeholders for the 3 approaches
        self.aleatoric_uncertainties_vb = None
        self.epistemic_uncertainties_vb = None

        self.aleatoric_uncertainties_db = None
        self.epistemic_uncertainties_db = None

        self.aleatoric_uncertainties_lb = None
        self.epistemic_uncertainties_lb = None

    def mean(self):
        # mu, beta/(alpha-1)
        # yields the mean predicted normal distribution with mean gamma (mu) and variance beta/(alpha-1)
        return torch.stack([self.mu, self.beta / (self.alpha - 1)])

    def dist_mu(self):
        return Normal(self.mu, self.beta / (self.alpha - 1) * self.lambd)

    def dist_sigma2(self):
        return InverseGamma(self.alpha, self.beta)

    def entropy(self):
        # entropy of the normal-inverse-gamma distribution
        t1 = 0.5 + 0.5 * math.log(2 * math.pi)
        t2_exact = (
                self.alpha.lgamma() + self.alpha - (self.alpha + 1.5) * self.alpha.digamma()
        )
        t2_approx = t1 - 2 * self.alpha.log()
        t2 = torch.where(self.alpha >= 10000, t2_approx, t2_exact)
        t3 = 1.5 * self.beta.log() - 0.5 * self.lambd.log()
        return t1 + t2 + t3

    def posterior_predictive(self):
        precision = (self.alpha * self.lambd) / (self.beta * (self.lambd + 1))
        return StudentT(2 * self.alpha, self.mu, precision)

    def maximum_a_posteriori(self):
        return Normal(
            self.mu, self.alpha / self.beta
        )  # check: is second term not (self.alpha-1)/self.beta?

    def sample(self, n_samples: int):
        N = self.mu.size(0)

        # Expand or rely on broadcasting
        alpha_expand = self.alpha.view(N, 1)  # shape => [N, 1]
        beta_expand = self.beta.view(N, 1)
        lambd_expand = self.lambd.view(N, 1)
        mu_expand = self.mu.view(N, 1)

        with torch.no_grad():
            # 1) sample gamma ~ Gamma(alpha, rate=1/beta) => shape [N, n_samples]
            gamma_dist = Gamma(concentration=alpha_expand, rate=1.0 / beta_expand)
            gamma_samples = gamma_dist.sample(sample_shape=torch.Size([n_samples]))
            # shape => [n_samples, N, 1]

            # Let's transpose so final shape is [N, n_samples]
            gamma_samples = gamma_samples.squeeze(-1).transpose(0, 1)
            # now [N, n_samples]
            sigma2_samples = 1.0 / gamma_samples

            # 2) sample mu ~ Normal(mu, sigma^2 / lambda)
            var_expand = sigma2_samples / lambd_expand  # => [N, n_samples]
            std_expand = torch.sqrt(var_expand)
            eps = torch.randn_like(std_expand)

            mu_samples = mu_expand + eps * std_expand

        return mu_samples, sigma2_samples

    def expected_log_likelihood(self, data: torch.Tensor) -> torch.Tensor:
        const = -math.log(2 * math.pi)
        scaled_mse = self.alpha / self.beta * (self.mu - data) ** 2
        diff = self.alpha.digamma() - self.beta.log() - self.lambd.reciprocal()
        return 0.5 * (const - scaled_mse + diff)

    def uncertainty_variance_decomp(self):
        """calculate aleatoric and epistemic uncertainty the "standard" way,
        i.e. based on the variance decomposition.
        """
        eps = 1e-6
        # epistemic uncertainty: variance of mu
        ep = self.beta / ((self.alpha - 1 + eps) * (self.lambd + eps))
        self.epistemic_uncertainties_vb = ep
        # aleatoric uncertainty: mean of sigma^2
        al = self.beta / (self.alpha - 1 + eps)
        self.aleatoric_uncertainties_vb = al

    def uncertainty_distance_decomp(self):
        # for aleatoric uncertainty, take expected sigma
        std = torch.sqrt(self.beta / (self.alpha - 1))
        # for epistemic uncertainty, we need to use the sample based approach

    def uncertainty_loss_decomp(
            self, loss: callable = negative_log_likelihood
    ) -> torch.Tensor:
        raise NotImplementedError("This function is not implemented yet.")