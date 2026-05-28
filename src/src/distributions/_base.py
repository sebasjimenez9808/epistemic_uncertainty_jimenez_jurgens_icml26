from abc import ABC, abstractmethod
from typing import NamedTuple
import torch
import torch.nn as nn


class Distribution(ABC):
    @ abstractmethod
    def mean(self):
        pass

class Likelihood(Distribution):
    @ abstractmethod
    def expected_sufficient_statistics(self):
        pass
"""
The following code is according to the following paper:
Natural Posterior Network, Charepentier et al, 2021.
"""


class PosteriorUpdate(NamedTuple):
    """
    The information for a posterior update.
    """

    #: The sufficient statistics of the likelihood, of shape ``[batch_shape, statistics_shape]``.
    sufficient_statistics: torch.Tensor
    #: The log-evidence of the likelihood's sufficient statistics, of shape ``[batch_shape]``.
    log_evidence: torch.Tensor

class SecondOrderPrior(nn.Module, ABC):
    """class for second-order prior distributions."""

    sufficient_statistics: torch.Tensor
    evidence: torch.Tensor

    def __init__(self, sufficient_statistics: torch.Tensor, evidence: torch.Tensor):
        super().__init__()
        self.register_buffer("sufficient_statistics", sufficient_statistics)
        self.register_buffer("evidence", evidence)

    @abstractmethod
    def update(self, update: PosteriorUpdate):
        """applies a Bayesian update to the prior distribution in order to
        obtain the posterior distribution."""
        pass

class SecondOrderPosterior(Distribution):
    """class for all second order (posterior) distributions
    """
    @ abstractmethod
    def posterior_predictive(self):
        """computes the posterior predictive distribution
        of the data, i.e. the integral over the second order distribution
        Example:
        Having a distribution characterised by first-order
        parameters theta, and a (second order) distribution p(theta|D),
        the posterior predictive distribution is the integral over
        p(y|theta)p(theta|D)dtheta.

        """
        pass

    @abstractmethod
    def entropy(self):
        """computes the entropy of the second order distribution
        """
        pass

    @ abstractmethod
    def maximum_a_posteriori(self):
        """computes the maximum a posteriori estimate of the
        second order distribution, i.e. the paraemters of the first order
        distribution that maximise the second order distribution.
        argmax_theta p(theta|D)
        """
        pass

    @ abstractmethod
    def expected_log_likelihood(self):
        """
        computes the expected log likelihood of the data
        under the second order distribution, i.e. the integral over
        log(p(y|theta))p(theta|D)dtheta.
        """
        pass

class PosteriorPredictive(Distribution):
    """class for the posterior predictive distribution
    """
    @ abstractmethod
    def mean(self):
        """computes the mean of the posterior predictive distribution
        """
        pass

    @ abstractmethod
    def uncertainty(self):
        """computes the uncertainty of the posterior predictive distribution
        """
        pass